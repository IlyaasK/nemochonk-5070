//! VMM 2 MB Physical Page L2 Set-Coloring Arena (`L2ColoredArena`).
//!
//! Ported from Opus 5.6's GB202 `Sorter` / `k_scan` (`03_megaqwen_decode`).
//! On Blackwell SM120, each physical 2 MB page maps to one L2 set "color"
//! (`1/C` of L2 sets; 4 colors on GB202 128 MiB L2, auto-detected at runtime
//! for GB205 RTX 5070 48 MiB L2!). Uncolored allocations suffer random
//! +20–60% slowdowns when hot working sets approach 75–90% of L2 capacity.
//!
//! Controlled by `NEMOCHONK_L2_COLOR`:
//! - default (unset or `!= "1"`): opt-in off on GB205 (no strong 2 MiB color cliff measured;
//!   10/10 `cudaMalloc(46 MiB)` = 0.000 miss). Uses standard `DeviceBuf` (`cuMemAlloc_v2`).
//! - `"1"`: enables VMM 2 MiB page set-coloring probe & alternating remap when VRAM permits.
//!
//! Any VMM symbol absence, VRAM pressure, or clustering failure falls back
//! safely to `DeviceBuf::alloc`.

use crate::{
    check_vram_floor, driver, error_message, CUdevice, CUdeviceptr, CUresult, CudaError,
    DeviceBuf, Function, Result, Stream, CUDA_SUCCESS,
};
use std::ffi::{c_int, c_uint, c_void, CString};
use std::sync::LazyLock;

/// 2 MiB physical page granularity used for L2 set-coloring on SM120.
pub const L2_COLOR_PAGE_BYTES: usize = 2 << 20;
/// 1 MiB alignment requirement for XOR-indexed accumulator slices (`RSB` rule).
pub const L2_COLOR_XOR_ALIGN: usize = 1 << 20;
/// Maximum pages passed to a single `sm120_l2_color_scan_kernel` probe launch.
pub const L2_COLOR_MAX_PROBE_PAGES: usize = 96;

type CUmemGenericAllocationHandle = u64;

#[repr(C)]
#[derive(Clone, Copy)]
struct CUmemLocation {
    loc_type: c_int,
    id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CUmemAllocationProp {
    alloc_type: c_int,
    requested_handle_types: c_int,
    location: CUmemLocation,
    win32_handle_meta_data: *mut c_void,
    alloc_flags_compression_type: u8,
    alloc_flags_gpu_direct_rdma_capable: u8,
    alloc_flags_usage: u16,
    alloc_flags_reserved: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CUmemAccessDesc {
    location: CUmemLocation,
    flags: c_int,
}

const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;

type FnMemCreate = unsafe extern "C" fn(
    *mut CUmemGenericAllocationHandle,
    usize,
    *const CUmemAllocationProp,
    u64,
) -> CUresult;
type FnMemAddressReserve =
    unsafe extern "C" fn(*mut CUdeviceptr, usize, usize, CUdeviceptr, u64) -> CUresult;
type FnMemMap =
    unsafe extern "C" fn(CUdeviceptr, usize, usize, CUmemGenericAllocationHandle, u64) -> CUresult;
type FnMemSetAccess = unsafe extern "C" fn(CUdeviceptr, usize, *const CUmemAccessDesc, usize) -> CUresult;
type FnMemUnmap = unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult;
type FnMemAddressFree = unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult;
type FnMemRelease = unsafe extern "C" fn(CUmemGenericAllocationHandle) -> CUresult;
type FnMemsetD32 = unsafe extern "C" fn(CUdeviceptr, c_uint, usize) -> CUresult;
type FnMemsetD8 = unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult;

struct VmmDriver {
    create: FnMemCreate,
    reserve: FnMemAddressReserve,
    map: FnMemMap,
    access: FnMemSetAccess,
    unmap: FnMemUnmap,
    vfree: FnMemAddressFree,
    release: FnMemRelease,
    memset_d32: FnMemsetD32,
    memset_d8: FnMemsetD8,
}

unsafe impl Send for VmmDriver {}
unsafe impl Sync for VmmDriver {}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const std::ffi::c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
}

static VMM: LazyLock<Option<VmmDriver>> = LazyLock::new(|| unsafe {
    let lib_name = CString::new("libcuda.so.1").ok()?;
    let handle = dlopen(lib_name.as_ptr(), 2);
    if handle.is_null() {
        return None;
    }
    macro_rules! sym {
        ($name:literal) => {{
            let cname = CString::new($name).ok()?;
            let p = dlsym(handle, cname.as_ptr());
            if p.is_null() {
                return None;
            }
            #[allow(clippy::missing_transmute_annotations)]
            std::mem::transmute::<*mut c_void, _>(p)
        }};
    }
    Some(VmmDriver {
        create: sym!("cuMemCreate"),
        reserve: sym!("cuMemAddressReserve"),
        map: sym!("cuMemMap"),
        access: sym!("cuMemSetAccess"),
        unmap: sym!("cuMemUnmap"),
        vfree: sym!("cuMemAddressFree"),
        release: sym!("cuMemRelease"),
        memset_d32: sym!("cuMemsetD32_v2"),
        memset_d8: sym!("cuMemsetD8_v2"),
    })
});

fn check_vmm(func: &'static str, rc: CUresult) -> Result<()> {
    if rc == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError::Api {
            func,
            code: rc,
            message: error_message(rc),
        })
    }
}

/// Configuration for `L2ColoredArena` probing. Defaults are auto-scaling and
/// will be updated once `gb205_silicon_truth.md` calibrates GB205 L2 color count
/// and way capacity.
#[derive(Debug, Clone, Copy)]
pub struct L2ColorConfig {
    /// Expected L2 cache size in bytes (used to pick random probe subset sizes).
    /// On RTX 5070 GB205 this is `48 << 20` (24 pages of 2 MiB); on GB202 `128 << 20`.
    pub l2_bytes: usize,
    /// Number of SMs to launch `k_scan` with.
    pub num_sms: u32,
    /// Optional explicit color count override (`0` = auto-detect from clusters `2..=8`).
    pub force_colors: usize,
    /// Slow-load threshold in nanoseconds for `k_scan` (Opus 5.6 GB202 value = `320`).
    pub slow_ns: u32,
    /// Number of random subset probes for initial color clustering.
    pub cluster_trials: usize,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Extra probe handles allocated beyond `n` pages (capped by VRAM floor).
    pub extra_pool_cap: usize,
}

impl Default for L2ColorConfig {
    fn default() -> Self {
        Self {
            l2_bytes: 48 << 20,
            num_sms: 48,
            force_colors: 0,
            slow_ns: 320,
            cluster_trials: 120,
            seed: 1,
            extra_pool_cap: 64,
        }
    }
}

/// Simple deterministic xorshift64 PRNG (zero extra crate dependencies).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Returns true only when `NEMOCHONK_L2_COLOR=1` is explicitly set
/// (opt-in on GB205 RTX 5070 where no strong 2 MiB page color cliff was detected).
pub fn l2_color_enabled_env() -> bool {
    matches!(std::env::var("NEMOCHONK_L2_COLOR").ok().as_deref().map(str::trim), Some("1"))
}

enum ArenaBacking {
    Colored {
        va: CUdeviceptr,
        mapped_bytes: usize,
        handles: Vec<CUmemGenericAllocationHandle>,
        num_colors: usize,
    },
    Plain(DeviceBuf),
}

/// Contiguous VRAM arena mapped from 2 MiB physical pages ordered in strictly
/// alternating L2 set colors (or safe `DeviceBuf` fallback).
pub struct L2ColoredArena {
    backing: ArenaBacking,
    requested_bytes: usize,
}

// Handles and virtual addresses are valid across threads once mapped for the device context.
unsafe impl Send for L2ColoredArena {}

impl L2ColoredArena {
    /// Allocate a plain fallback `DeviceBuf` (no probing required).
    pub fn alloc_plain(bytes: usize) -> Result<Self> {
        let buf = DeviceBuf::alloc(bytes)?;
        Ok(Self {
            backing: ArenaBacking::Plain(buf),
            requested_bytes: bytes,
        })
    }

    /// Allocate a 2 MiB-page L2-set-colored arena using a caller-provided
    /// `sm120_l2_color_scan_kernel` function handle (from `engine_ops.cubin`).
    ///
    /// Automatically falls back to `DeviceBuf::alloc` if:
    /// - `NEMOCHONK_L2_COLOR=0`
    /// - VMM driver symbols are unavailable
    /// - requested size is `< 2 * 2 MiB` (coloring single page is pointless)
    /// - VRAM headroom cannot hold the extra probe pool above `MIN_FREE_VRAM`
    /// - color clustering cannot cleanly separate colors on this GPU
    pub fn alloc_with_scan(
        bytes: usize,
        device_ordinal: CUdevice,
        scan_fn: &Function,
        init_fn: Option<&Function>,
        stream: &Stream,
        cfg: L2ColorConfig,
    ) -> Result<Self> {
        if bytes == 0 {
            return Err(CudaError::Invalid("L2ColoredArena::alloc(0)".into()));
        }
        if !l2_color_enabled_env() || bytes < 2 * L2_COLOR_PAGE_BYTES {
            return Self::alloc_plain(bytes);
        }
        let Some(vmm) = &*VMM else {
            return Self::alloc_plain(bytes);
        };
        let n_pages = bytes.div_ceil(L2_COLOR_PAGE_BYTES);
        let mapped_bytes = n_pages * L2_COLOR_PAGE_BYTES;
        let (free_vram, _) = crate::mem_get_info()?;
        let min_needed = mapped_bytes.saturating_add(crate::MIN_FREE_VRAM);
        if free_vram < min_needed {
            return Self::alloc_plain(bytes);
        }
        // Only allocate extra probe pages if VRAM headroom comfortably permits.
        let headroom_pages = (free_vram - min_needed) / L2_COLOR_PAGE_BYTES;
        let l2_pages = (cfg.l2_bytes / L2_COLOR_PAGE_BYTES).max(16);
        let min_cluster_pages = (l2_pages + l2_pages / 2).min(L2_COLOR_MAX_PROBE_PAGES);
        let extra = (n_pages / 2 + 16)
            .min(cfg.extra_pool_cap)
            .min(headroom_pages);
        let most_pages = n_pages + extra;
        if most_pages < min_cluster_pages.min(n_pages + extra) {
            return Self::alloc_plain(bytes);
        }

        match Self::try_alloc_colored(
            vmm,
            n_pages,
            most_pages,
            bytes,
            device_ordinal,
            scan_fn,
            init_fn,
            stream,
            cfg,
            l2_pages,
        ) {
            Ok(arena) => Ok(arena),
            Err(_) => Self::alloc_plain(bytes),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_alloc_colored(
        vmm: &VmmDriver,
        n_pages: usize,
        most_pages: usize,
        requested_bytes: usize,
        device_ordinal: CUdevice,
        scan_fn: &Function,
        init_fn: Option<&Function>,
        stream: &Stream,
        cfg: L2ColorConfig,
        l2_pages: usize,
    ) -> Result<Self> {
        let prop = CUmemAllocationProp {
            alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: 0,
            location: CUmemLocation {
                loc_type: CU_MEM_LOCATION_TYPE_DEVICE,
                id: device_ordinal,
            },
            win32_handle_meta_data: std::ptr::null_mut(),
            alloc_flags_compression_type: 0,
            alloc_flags_gpu_direct_rdma_capable: 0,
            alloc_flags_usage: 0,
            alloc_flags_reserved: [0; 4],
        };
        let access = CUmemAccessDesc {
            location: prop.location,
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };

        let mut staging_va: CUdeviceptr = 0;
        let mut final_va: CUdeviceptr = 0;
        // Reserve 1 MiB+ (2 MiB page-aligned naturally exceeds 1 MiB XOR alignment).
        check_vmm("cuMemAddressReserve(staging)", unsafe {
            (vmm.reserve)(
                &mut staging_va,
                most_pages * L2_COLOR_PAGE_BYTES,
                L2_COLOR_PAGE_BYTES,
                0,
                0,
            )
        })?;
        if let Err(e) = check_vmm("cuMemAddressReserve(final)", unsafe {
            (vmm.reserve)(
                &mut final_va,
                n_pages * L2_COLOR_PAGE_BYTES,
                L2_COLOR_PAGE_BYTES,
                0,
                0,
            )
        }) {
            unsafe {
                (vmm.vfree)(staging_va, most_pages * L2_COLOR_PAGE_BYTES);
            }
            return Err(e);
        }

        let mut handles: Vec<CUmemGenericAllocationHandle> = Vec::with_capacity(most_pages);
        let cleanup_all = |handles: &mut Vec<CUmemGenericAllocationHandle>| {
            if !handles.is_empty() {
                unsafe {
                    (vmm.unmap)(staging_va, handles.len() * L2_COLOR_PAGE_BYTES);
                }
            }
            unsafe {
                (vmm.vfree)(staging_va, most_pages * L2_COLOR_PAGE_BYTES);
                (vmm.vfree)(final_va, n_pages * L2_COLOR_PAGE_BYTES);
            }
            for h in handles.drain(..) {
                unsafe {
                    (vmm.release)(h);
                }
            }
        };

        let map_more = |target: usize, handles: &mut Vec<CUmemGenericAllocationHandle>| -> bool {
            let start = handles.len();
            while handles.len() < target {
                let mut h: CUmemGenericAllocationHandle = 0;
                if unsafe { (vmm.create)(&mut h, L2_COLOR_PAGE_BYTES, &prop, 0) } != CUDA_SUCCESS {
                    break;
                }
                let addr = staging_va + (handles.len() * L2_COLOR_PAGE_BYTES) as u64;
                if unsafe { (vmm.map)(addr, L2_COLOR_PAGE_BYTES, 0, h, 0) } != CUDA_SUCCESS {
                    unsafe {
                        (vmm.release)(h);
                    }
                    break;
                }
                handles.push(h);
            }
            let added = handles.len() - start;
            if added == 0 {
                return false;
            }
            let base = staging_va + (start * L2_COLOR_PAGE_BYTES) as u64;
            let span = added * L2_COLOR_PAGE_BYTES;
            if unsafe { (vmm.access)(base, span, &access, 1) } != CUDA_SUCCESS {
                return false;
            }
            // IMPORTANT (Opus 5.6 dossier 3): zero-filled buffers trigger anomalous L2
            // compression/dedup behavior on SM120! Fill with pseudo-random non-zero
            // words via init kernel when available, else non-zero byte pattern.
            if let Some(init) = init_fn {
                let mut p_base = base;
                let mut words = (span / 4) as u64;
                let mut seed = 0x9E37_79B9u32 ^ (start as u32);
                let mut params: [*mut c_void; 3] = [
                    (&mut p_base as *mut u64).cast(),
                    (&mut words as *mut u64).cast(),
                    (&mut seed as *mut u32).cast(),
                ];
                let grid_x = ((words.div_ceil(256)).min(4096)) as u32;
                let _ = init.launch((grid_x, 1, 1), (256, 1, 1), 0, Some(stream), &mut params);
                let _ = stream.synchronize();
            } else {
                let _ = unsafe { (vmm.memset_d32)(base, 0xA55A_3C69u32, span / 4) };
            }
            true
        };

        let init_target = most_pages.min(n_pages.max(l2_pages + l2_pages / 2).min(most_pages));
        if !map_more(init_target, &mut handles) || handles.len() < n_pages {
            cleanup_all(&mut handles);
            return Err(CudaError::Driver("VMM pool allocation failed".into()));
        }

        // Allocate small scratch buffers for k_scan page pointers and miss counts.
        let pg_buf = match DeviceBuf::alloc(L2_COLOR_MAX_PROBE_PAGES * 8) {
            Ok(b) => b,
            Err(e) => {
                cleanup_all(&mut handles);
                return Err(e);
            }
        };
        let miss_buf = match DeviceBuf::alloc((L2_COLOR_MAX_PROBE_PAGES + 1) * 4) {
            Ok(b) => b,
            Err(e) => {
                cleanup_all(&mut handles);
                return Err(e);
            }
        };

        let run_probe = |indices: &[usize]| -> Result<Vec<f32>> {
            let k = indices.len().min(L2_COLOR_MAX_PROBE_PAGES);
            let mut addrs = vec![0u64; k];
            for i in 0..k {
                addrs[i] = staging_va + (indices[i] * L2_COLOR_PAGE_BYTES) as u64;
            }
            let addr_bytes = unsafe {
                std::slice::from_raw_parts(addrs.as_ptr() as *const u8, k * 8)
            };
            pg_buf.copy_from_host(addr_bytes)?;
            unsafe {
                (vmm.memset_d8)(miss_buf.ptr(), 0, (L2_COLOR_MAX_PROBE_PAGES + 1) * 4);
            }
            let mut p_pg = pg_buf.ptr();
            let mut p_np = k as i32;
            let mut p_warm = 3i32;
            let mut p_meas = 2i32;
            let mut p_miss = miss_buf.ptr();
            let mut p_sms = cfg.num_sms as i32;
            let mut p_slow_ns = cfg.slow_ns;
            let mut params: [*mut c_void; 7] = [
                (&mut p_pg as *mut u64).cast(),
                (&mut p_np as *mut i32).cast(),
                (&mut p_warm as *mut i32).cast(),
                (&mut p_meas as *mut i32).cast(),
                (&mut p_miss as *mut u64).cast(),
                (&mut p_sms as *mut i32).cast(),
                (&mut p_slow_ns as *mut u32).cast(),
            ];
            scan_fn.launch(
                (cfg.num_sms.max(1), 1, 1),
                (256, 1, 1),
                0,
                Some(stream),
                &mut params,
            )?;
            stream.synchronize()?;
            let mut counts = vec![0u32; k];
            let count_bytes = unsafe {
                std::slice::from_raw_parts_mut(counts.as_mut_ptr() as *mut u8, k * 4)
            };
            miss_buf.copy_to_host(count_bytes)?;
            Ok(counts.into_iter().map(|c| c as f32 / 8192.0).collect())
        };

        let mut rng = Rng(cfg.seed);
        let pool_n = handles.len();
        let probe_m = pool_n.min(L2_COLOR_MAX_PROBE_PAGES);
        let mut perm: Vec<usize> = (0..probe_m).collect();
        let mut df = vec![0u32; probe_m * probe_m];
        let mut nn = vec![0u32; probe_m * probe_m];

        // Choose random subsets slightly above L2 page count so at least one color overflows!
        let lo_k = l2_pages.saturating_sub(2).max(4).min(probe_m);
        let hi_k = (l2_pages + l2_pages / 2).min(probe_m);
        let span_k = (hi_k - lo_k).max(1);
        let mut ok_probe = probe_m >= lo_k + 2;
        if ok_probe {
            for t in 0..cfg.cluster_trials {
                rng.shuffle(&mut perm);
                let k = (lo_k + (t % (span_k + 1))).min(probe_m);
                let subset = &perm[..k];
                let Ok(rates) = run_probe(subset) else {
                    ok_probe = false;
                    break;
                };
                for i in 0..k {
                    let si = rates[i] > 0.04;
                    let pi = subset[i];
                    for j in 0..k {
                        let pj = subset[j];
                        nn[pi * probe_m + pj] += 1;
                        if si != (rates[j] > 0.04) {
                            df[pi * probe_m + pj] += 1;
                        }
                    }
                }
            }
        }

        // Connected-component clustering auto-detects color count (2..=8).
        let mut color_of = vec![-1i32; pool_n];
        let mut detected_colors = 0usize;
        if ok_probe {
            let mut raw_c = vec![-1i32; probe_m];
            let mut nc = 0i32;
            for i in 0..probe_m {
                if raw_c[i] >= 0 {
                    continue;
                }
                for j in i..probe_m {
                    if raw_c[j] < 0 && df[i * probe_m + j] * 8 <= nn[i * probe_m + j] {
                        raw_c[j] = nc;
                    }
                }
                nc += 1;
            }
            let mut sizes = vec![0usize; nc as usize];
            for &c in &raw_c {
                sizes[c as usize] += 1;
            }
            let mut order: Vec<usize> = (0..nc as usize).collect();
            order.sort_by_key(|&k| std::cmp::Reverse(sizes[k]));
            let target_colors = if cfg.force_colors >= 2 {
                cfg.force_colors.min(nc as usize)
            } else {
                // Keep every cluster with at least 4 pages (bounded to 2..=8).
                order
                    .iter()
                    .take_while(|&&k| sizes[k] >= 4)
                    .count()
                    .clamp(0, 8)
            };
            if target_colors >= 2 {
                let mut remap = vec![-1i32; nc as usize];
                for (new_id, &old_id) in order.iter().take(target_colors).enumerate() {
                    remap[old_id] = new_id as i32;
                }
                let mut c: Vec<i32> = raw_c.iter().map(|&x| remap[x as usize]).collect();
                let mut clean = false;
                for _it in 0..5 {
                    let mut e = c.clone();
                    clean = true;
                    for i in 0..probe_m {
                        let mut lo = 9.0f64;
                        let mut l2 = 9.0f64;
                        let mut best_k = 0i32;
                        for k in 0..target_colors {
                            let mut x = 0u64;
                            let mut y = 1u64;
                            for j in 0..probe_m {
                                if j != i && c[j] == k as i32 {
                                    x += df[i * probe_m + j] as u64;
                                    y += nn[i * probe_m + j] as u64;
                                }
                            }
                            let b = x as f64 / y as f64;
                            if b < lo {
                                l2 = lo;
                                lo = b;
                                best_k = k as i32;
                            } else if b < l2 {
                                l2 = b;
                            }
                        }
                        e[i] = best_k;
                        clean &= (e[i] == c[i]) && lo < 0.04 && l2 > 0.06 + lo;
                    }
                    c = e;
                    if clean {
                        break;
                    }
                }
                if clean {
                    color_of[..probe_m].copy_from_slice(&c[..probe_m]);
                    detected_colors = target_colors;
                }
            }
        }

        if detected_colors < 2 {
            cleanup_all(&mut handles);
            return Err(CudaError::Driver(
                "L2 color clustering could not cleanly separate colors".into(),
            ));
        }

        // Build alternating color order from classified pages, then append any remaining.
        let mut by_color: Vec<Vec<usize>> = vec![Vec::new(); detected_colors];
        for (idx, &c) in color_of.iter().enumerate() {
            if c >= 0 {
                by_color[c as usize].push(idx);
            }
        }

        // Classify any remaining pages beyond probe_m using known pages per color.
        let ways_per_color = (l2_pages / detected_colors).max(1);
        for x in probe_m..pool_n {
            if by_color.iter().all(|b| b.len() >= n_pages.div_ceil(detected_colors)) {
                break;
            }
            let mut s = Vec::with_capacity(detected_colors * ways_per_color + 1);
            let mut owner = Vec::with_capacity(s.capacity());
            for (k, list) in by_color.iter().enumerate() {
                let take = list.len().min(ways_per_color);
                for &p in list.iter().take(take) {
                    s.push(p);
                    owner.push(k);
                }
            }
            if s.len() >= L2_COLOR_MAX_PROBE_PAGES {
                break;
            }
            s.push(x);
            if let Ok(rates) = run_probe(&s) {
                let mut votes = vec![0usize; detected_colors];
                for i in 0..owner.len() {
                    if rates[i] > 0.04 {
                        votes[owner[i]] += 1;
                    }
                }
                let mut hi = 0usize;
                let mut win = 0usize;
                for (k, &v) in votes.iter().enumerate() {
                    if v > 2 {
                        hi += 1;
                        win = k;
                    }
                }
                if hi == 1 && votes[win] >= (ways_per_color / 2).max(3) {
                    by_color[win].push(x);
                }
            }
        }

        let mut ordered = Vec::with_capacity(pool_n);
        let mut used = vec![false; pool_n];
        let mut round = 0usize;
        loop {
            let mut added = false;
            for b in &by_color {
                if round < b.len() {
                    ordered.push(b[round]);
                    used[b[round]] = true;
                    added = true;
                }
            }
            if !added {
                break;
            }
            round += 1;
        }
        for (i, &is_used) in used.iter().enumerate().take(pool_n) {
            if !is_used {
                ordered.push(i);
            }
        }

        // Unmap staging VA before remapping chosen handles into final contiguous VA.
        let _ = stream.synchronize();
        unsafe {
            (vmm.unmap)(staging_va, pool_n * L2_COLOR_PAGE_BYTES);
            (vmm.vfree)(staging_va, most_pages * L2_COLOR_PAGE_BYTES);
        }

        let mut kept_handles = Vec::with_capacity(n_pages);
        let mut kept_flag = vec![false; pool_n];
        let mut map_err: CUresult = CUDA_SUCCESS;
        for (i, &src_idx) in ordered.iter().take(n_pages).enumerate() {
            let h = handles[src_idx];
            let dst = final_va + (i * L2_COLOR_PAGE_BYTES) as u64;
            map_err = unsafe { (vmm.map)(dst, L2_COLOR_PAGE_BYTES, 0, h, 0) };
            if map_err != CUDA_SUCCESS {
                break;
            }
            kept_handles.push(h);
            kept_flag[src_idx] = true;
        }
        if map_err == CUDA_SUCCESS {
            map_err = unsafe { (vmm.access)(final_va, n_pages * L2_COLOR_PAGE_BYTES, &access, 1) };
        }
        if map_err != CUDA_SUCCESS {
            if !kept_handles.is_empty() {
                unsafe {
                    (vmm.unmap)(final_va, kept_handles.len() * L2_COLOR_PAGE_BYTES);
                }
            }
            unsafe {
                (vmm.vfree)(final_va, n_pages * L2_COLOR_PAGE_BYTES);
            }
            for h in handles {
                unsafe {
                    (vmm.release)(h);
                }
            }
            return Err(CudaError::Api {
                func: "cuMemMap(final)",
                code: map_err,
                message: error_message(map_err),
            });
        }
        for (idx, h) in handles.into_iter().enumerate() {
            if !kept_flag[idx] {
                unsafe {
                    (vmm.release)(h);
                }
            }
        }
        let _ = check_vram_floor(0);
        Ok(Self {
            backing: ArenaBacking::Colored {
                va: final_va,
                mapped_bytes: n_pages * L2_COLOR_PAGE_BYTES,
                handles: kept_handles,
                num_colors: detected_colors,
            },
            requested_bytes,
        })
    }

    pub fn ptr(&self) -> CUdeviceptr {
        match &self.backing {
            ArenaBacking::Colored { va, .. } => *va,
            ArenaBacking::Plain(buf) => buf.ptr(),
        }
    }

    pub fn len(&self) -> usize {
        self.requested_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.requested_bytes == 0
    }

    pub fn is_colored(&self) -> bool {
        matches!(self.backing, ArenaBacking::Colored { .. })
    }

    pub fn num_colors(&self) -> usize {
        match &self.backing {
            ArenaBacking::Colored { num_colors, .. } => *num_colors,
            ArenaBacking::Plain(_) => 1,
        }
    }

    pub fn is_1mb_aligned(&self) -> bool {
        self.ptr().is_multiple_of(L2_COLOR_XOR_ALIGN as u64)
    }

    pub fn copy_from_host(&self, src: &[u8]) -> Result<()> {
        if src.len() > self.requested_bytes {
            return Err(CudaError::Invalid("H2D size exceeds L2ColoredArena".into()));
        }
        let d = driver()?;
        check_vmm("cuMemcpyHtoD_v2", unsafe {
            (d.cuMemcpyHtoD_v2)(self.ptr(), src.as_ptr() as *const c_void, src.len())
        })?;
        check_vmm("cuCtxSynchronize", unsafe { (d.cuCtxSynchronize)() })
    }
}

impl Drop for L2ColoredArena {
    fn drop(&mut self) {
        if let ArenaBacking::Colored {
            va,
            mapped_bytes,
            ref mut handles,
            ..
        } = self.backing
        {
            if let Some(vmm) = &*VMM {
                unsafe {
                    (vmm.unmap)(va, mapped_bytes);
                    (vmm.vfree)(va, mapped_bytes);
                }
                for h in handles.drain(..) {
                    unsafe {
                        (vmm.release)(h);
                    }
                }
            }
        }
    }
}
