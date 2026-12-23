//! Persistent dynamic-work-stealing VEX-AVX2+FMA CPU split executor for Muse-Glimmer-1.5.
//!
//! Executes CPU-resident slices of ALL 4 RAM-resident layer matrices (`qkvg` gate rows,
//! `o_proj` output rows, and SwiGLU MLP `gate_up + down_proj`) directly from host DDR5
//! (reading the EXACT same `128x4`-swizzled NVFP4 scale layout used by Blackwell TMA
//! so zero duplicate weight RAM is needed!), in parallel with PCIe Gen5 H2D streaming.
//!
//! Design tuned for heterogeneous Intel Arrow Lake-S Ultra 9 285 (8 P-cores + 16 E-cores):
//! - Uses `N_cpus - 2` (22 on 24-core) workers so CUDA driver / DMA / OS never preempt workers.
//! - Lock-free `AtomicUsize` 32-row dynamic work-stealing so fast P-cores pull ~2x more chunks
//!   than E-cores with zero tail-latency stragglers.
//! - L1-tiled unpack-once VEX-AVX2+FMA microkernel (`K_TILE=256`, `2x4` & `1x8` FMA):
//!   unpacks NVFP4 weights STRICTLY ONCE per row across all `M = 1..32` tokens (2x-4x fewer
//!   DDR5 reads and unpack ops for DFlash2 `M=16..32`!).
//!
//! HARD SAFETY INVARIANT (Arrow Lake Core Ultra 9 285):
//! Strictly VEX-only `avx2` + `fma` — NEVER `avx512*` or `avxvnni` (zero EVEX / SIGILL).
//! Column-stable (`0 ULP` across `M = 1..32`): identical FP32 reduction tree per token!

use nemochonk_store::nvfp4_cpu::{E2M1_TO_F32, E4M3_TO_F32};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::thread::{self, JoinHandle};

#[cfg(target_arch = "x86_64")]
const E2M1_I8_X2: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

#[cfg(target_arch = "x86_64")]
static E4M3_HALF_F32: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut out = [0.0f32; 256];
    let src = &*E4M3_TO_F32;
    for i in 0..256 {
        out[i] = src[i] * 0.5f32;
    }
    out
});

#[inline(always)]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// Exact byte offset inside Blackwell `128x4` swizzled scale layout for `(row n, k-group g)`.
#[inline(always)]
fn swizzled_scale_byte(scales: *const u8, n: usize, g: usize, k_tiles: usize) -> u8 {
    let tile_off = ((n >> 7) * k_tiles + (g >> 2)) << 9;
    let in_tile = ((n & 31) << 4) + (((n >> 5) & 3) << 2) + (g & 3);
    unsafe { *scales.add(tile_off + in_tile) }
}

/// Base byte offset of `(row n, k_tile 0, group 0)` within the 512B tile;
/// stride per `k_tile` (`g >> 2`) is 512 bytes (4 consecutive scale bytes per `k_tile`).
#[inline(always)]
unsafe fn swizzled_scale_word_ptr(scales: *const u8, n: usize, k_tiles: usize) -> *const u8 {
    let tile_base = ((n >> 7) * k_tiles) << 9;
    let row_in_tile = ((n & 31) << 4) + (((n >> 5) & 3) << 2);
    scales.add(tile_base + row_in_tile)
}

#[repr(C, align(32))]
struct AlignedBuf<const N: usize>([f32; N]);

/// L1-tiled unpack-once VEX-AVX2+FMA NVFP4 matmul over output rows `n_start..n_end`.
///
/// For `M == 1`: single-pass streaming AVX2+FMA with zero overhead.
/// For `M >= 2`: unpacks `K_TILE = 256` weights for 2 rows at a time into L1D (2 KB),
/// then runs a `2x4` FMA microkernel across all `M` tokens — cutting DDR5 weight reads
/// and unpack instructions by `2x` at `M=16` and `4x` at `M=32`, AND halving `x` loads!
///
/// Column-stable (`0 ULP` across `M = 1..32`): every token `m` executes the exact same
/// 8-lane FP32 FMA accumulation order as `M == 1`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn nvfp4_swiz_range_avx2(
    x_f32: *const f32,
    w_codes: *const u8,
    w_scales_swiz: *const u8,
    alpha: f32,
    m_rows: usize,
    n_start: usize,
    n_end: usize,
    n_stride: usize,
    k: usize,
    out_f32: *mut f32,
) {
    use std::arch::x86_64::*;

    let k_half = k >> 1;
    let k_tiles = k >> 6; // k / 64 (each k_tile = 4 groups of 16)
    let e4m3_half = &*E4M3_HALF_F32;

    let lut = _mm_loadu_si128(E2M1_I8_X2.as_ptr().cast());
    let mask_lo = _mm_set1_epi8(0x0F);

    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1) * alpha
    };

    // Fast path for M == 1 (unspeculated decode): pure streaming DDR5 bandwidth!
    if m_rows == 1 {
        for n in n_start..n_end {
            let wc = w_codes.add(n * k_half);
            let mut ws_tile = swizzled_scale_word_ptr(w_scales_swiz, n, k_tiles);
            let mut a0 = _mm256_setzero_ps();
            for kt in 0..k_tiles {
                let s4 = *(ws_tile as *const u32);
                ws_tile = ws_tile.add(512);
                let base_g = kt << 2;
                for sub in 0..4usize {
                    let g = base_g + sub;
                    let sb = ((s4 >> (sub * 8)) & 0xFF) as usize;
                    let packed = _mm_loadl_epi64(wc.add(g * 8).cast());
                    let lo = _mm_and_si128(packed, mask_lo);
                    let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
                    let w_i8 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
                    let s = _mm256_set1_ps(*e4m3_half.get_unchecked(sb));
                    let w_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_i8)), s);
                    let w_hi = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_i8, 8))),
                        s,
                    );
                    let off = g * 16;
                    a0 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x_f32.add(off)), a0);
                    a0 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x_f32.add(off + 8)), a0);
                }
            }
            *out_f32.add(n) = hsum(a0);
        }
        return;
    }

    // Helper: unpack `kt_count` k_tiles (<= 4 -> <= 256 floats) of row `n` into L1 buffer `w_dst`.
    let unpack_row_chunk = |wc: *const u8,
                            ws_tile: *const u8,
                            kt_start: usize,
                            kt_count: usize,
                            w_dst: *mut f32| {
        let mut ws = ws_tile.add(kt_start * 512);
        let mut out_off = 0usize;
        for dt in 0..kt_count {
            let kt = kt_start + dt;
            let s4 = *(ws as *const u32);
            ws = ws.add(512);
            let base_g = kt << 2;
            for sub in 0..4usize {
                let g = base_g + sub;
                let sb = ((s4 >> (sub * 8)) & 0xFF) as usize;
                let packed = _mm_loadl_epi64(wc.add(g * 8).cast());
                let lo = _mm_and_si128(packed, mask_lo);
                let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
                let w_i8 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
                let s = _mm256_set1_ps(*e4m3_half.get_unchecked(sb));
                let w_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_i8)), s);
                let w_hi = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_i8, 8))),
                    s,
                );
                _mm256_store_ps(w_dst.add(out_off), w_lo);
                _mm256_store_ps(w_dst.add(out_off + 8), w_hi);
                out_off += 16;
            }
        }
    };

    // Batched L1-tiled unpack-once path (M = 2..32):
    // Process 2 rows of N at once x 4 tokens (`2x4 = 8` YMM accumulators, reusing each `x` load 2x!),
    // unpacking K in 256-float (1 KB/row) L1D tiles strictly ONCE for all M tokens!
    const KT_CHUNK: usize = 4; // 4 k_tiles = 256 floats = 1 KB per row
    let mut w_buf0 = AlignedBuf([0.0f32; 256]);
    let mut w_buf1 = AlignedBuf([0.0f32; 256]);
    let mut acc0 = AlignedBuf([0.0f32; 32 * 8]);
    let mut acc1 = AlignedBuf([0.0f32; 32 * 8]);

    let mut n = n_start;
    while n + 1 < n_end {
        let wc0 = w_codes.add(n * k_half);
        let wc1 = w_codes.add((n + 1) * k_half);
        let ws0 = swizzled_scale_word_ptr(w_scales_swiz, n, k_tiles);
        let ws1 = swizzled_scale_word_ptr(w_scales_swiz, n + 1, k_tiles);

        let a0_ptr = acc0.0.as_mut_ptr();
        let a1_ptr = acc1.0.as_mut_ptr();
        let zero = _mm256_setzero_ps();
        for m in 0..m_rows {
            _mm256_store_ps(a0_ptr.add(m * 8), zero);
            _mm256_store_ps(a1_ptr.add(m * 8), zero);
        }

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_cnt = (k_tiles - kt0).min(KT_CHUNK);
            let k_elems = kt_cnt * 64;
            let k_base = kt0 * 64;
            unpack_row_chunk(wc0, ws0, kt0, kt_cnt, w_buf0.0.as_mut_ptr());
            unpack_row_chunk(wc1, ws1, kt0, kt_cnt, w_buf1.0.as_mut_ptr());
            let wb0 = w_buf0.0.as_ptr();
            let wb1 = w_buf1.0.as_ptr();

            let mut m = 0usize;
            while m + 4 <= m_rows {
                let mut r00 = _mm256_load_ps(a0_ptr.add(m * 8));
                let mut r01 = _mm256_load_ps(a0_ptr.add((m + 1) * 8));
                let mut r02 = _mm256_load_ps(a0_ptr.add((m + 2) * 8));
                let mut r03 = _mm256_load_ps(a0_ptr.add((m + 3) * 8));
                let mut r10 = _mm256_load_ps(a1_ptr.add(m * 8));
                let mut r11 = _mm256_load_ps(a1_ptr.add((m + 1) * 8));
                let mut r12 = _mm256_load_ps(a1_ptr.add((m + 2) * 8));
                let mut r13 = _mm256_load_ps(a1_ptr.add((m + 3) * 8));

                let x0 = x_f32.add(m * k + k_base);
                let x1 = x_f32.add((m + 1) * k + k_base);
                let x2 = x_f32.add((m + 2) * k + k_base);
                let x3 = x_f32.add((m + 3) * k + k_base);

                let mut j = 0usize;
                while j < k_elems {
                    let w0 = _mm256_load_ps(wb0.add(j));
                    let w1 = _mm256_load_ps(wb1.add(j));
                    let xv0 = _mm256_loadu_ps(x0.add(j));
                    r00 = _mm256_fmadd_ps(w0, xv0, r00);
                    r10 = _mm256_fmadd_ps(w1, xv0, r10);
                    let xv1 = _mm256_loadu_ps(x1.add(j));
                    r01 = _mm256_fmadd_ps(w0, xv1, r01);
                    r11 = _mm256_fmadd_ps(w1, xv1, r11);
                    let xv2 = _mm256_loadu_ps(x2.add(j));
                    r02 = _mm256_fmadd_ps(w0, xv2, r02);
                    r12 = _mm256_fmadd_ps(w1, xv2, r12);
                    let xv3 = _mm256_loadu_ps(x3.add(j));
                    r03 = _mm256_fmadd_ps(w0, xv3, r03);
                    r13 = _mm256_fmadd_ps(w1, xv3, r13);
                    j += 8;
                }

                _mm256_store_ps(a0_ptr.add(m * 8), r00);
                _mm256_store_ps(a0_ptr.add((m + 1) * 8), r01);
                _mm256_store_ps(a0_ptr.add((m + 2) * 8), r02);
                _mm256_store_ps(a0_ptr.add((m + 3) * 8), r03);
                _mm256_store_ps(a1_ptr.add(m * 8), r10);
                _mm256_store_ps(a1_ptr.add((m + 1) * 8), r11);
                _mm256_store_ps(a1_ptr.add((m + 2) * 8), r12);
                _mm256_store_ps(a1_ptr.add((m + 3) * 8), r13);
                m += 4;
            }
            while m < m_rows {
                let mut r00 = _mm256_load_ps(a0_ptr.add(m * 8));
                let mut r10 = _mm256_load_ps(a1_ptr.add(m * 8));
                let x0 = x_f32.add(m * k + k_base);
                let mut j = 0usize;
                while j < k_elems {
                    let xv0 = _mm256_loadu_ps(x0.add(j));
                    r00 = _mm256_fmadd_ps(_mm256_load_ps(wb0.add(j)), xv0, r00);
                    r10 = _mm256_fmadd_ps(_mm256_load_ps(wb1.add(j)), xv0, r10);
                    j += 8;
                }
                _mm256_store_ps(a0_ptr.add(m * 8), r00);
                _mm256_store_ps(a1_ptr.add(m * 8), r10);
                m += 1;
            }
            kt0 += kt_cnt;
        }

        for m in 0..m_rows {
            *out_f32.add(m * n_stride + n) = hsum(_mm256_load_ps(a0_ptr.add(m * 8)));
            *out_f32.add(m * n_stride + n + 1) = hsum(_mm256_load_ps(a1_ptr.add(m * 8)));
        }
        n += 2;
    }

    // Odd row tail (rare, since N is always multiple of 128)
    while n < n_end {
        let wc0 = w_codes.add(n * k_half);
        let ws0 = swizzled_scale_word_ptr(w_scales_swiz, n, k_tiles);
        let a0_ptr = acc0.0.as_mut_ptr();
        let zero = _mm256_setzero_ps();
        for m in 0..m_rows {
            _mm256_store_ps(a0_ptr.add(m * 8), zero);
        }
        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_cnt = (k_tiles - kt0).min(KT_CHUNK);
            let k_elems = kt_cnt * 64;
            let k_base = kt0 * 64;
            unpack_row_chunk(wc0, ws0, kt0, kt_cnt, w_buf0.0.as_mut_ptr());
            let wb0 = w_buf0.0.as_ptr();
            for m in 0..m_rows {
                let mut r00 = _mm256_load_ps(a0_ptr.add(m * 8));
                let x0 = x_f32.add(m * k + k_base);
                let mut j = 0usize;
                while j < k_elems {
                    r00 = _mm256_fmadd_ps(_mm256_load_ps(wb0.add(j)), _mm256_loadu_ps(x0.add(j)), r00);
                    j += 8;
                }
                _mm256_store_ps(a0_ptr.add(m * 8), r00);
            }
            kt0 += kt_cnt;
        }
        for m in 0..m_rows {
            *out_f32.add(m * n_stride + n) = hsum(_mm256_load_ps(a0_ptr.add(m * 8)));
        }
        n += 1;
    }
}

/// Scalar fallback for non-AVX2 platforms.
unsafe fn nvfp4_swiz_range_scalar(
    x_f32: *const f32,
    w_codes: *const u8,
    w_scales_swiz: *const u8,
    alpha: f32,
    m_rows: usize,
    n_start: usize,
    n_end: usize,
    n_stride: usize,
    k: usize,
    out_f32: *mut f32,
) {
    let k_half = k >> 1;
    let k_groups = k >> 4;
    let k_tiles = k >> 6;
    let e4m3 = &*E4M3_TO_F32;
    for n in n_start..n_end {
        let wc = w_codes.add(n * k_half);
        for m in 0..m_rows {
            let xr = x_f32.add(m * k);
            let mut sum = 0.0f32;
            for g in 0..k_groups {
                let s = e4m3[swizzled_scale_byte(w_scales_swiz, n, g, k_tiles) as usize];
                let mut gsum = 0.0f32;
                let cb = wc.add(g * 8);
                let xb = xr.add(g * 16);
                for j in 0..8 {
                    let b = *cb.add(j);
                    gsum = E2M1_TO_F32[(b & 0x0F) as usize].mul_add(*xb.add(2 * j), gsum);
                    gsum = E2M1_TO_F32[(b >> 4) as usize].mul_add(*xb.add(2 * j + 1), gsum);
                }
                sum = gsum.mul_add(s, sum);
            }
            *out_f32.add(m * n_stride + n) = sum * alpha;
        }
    }
}

#[inline]
unsafe fn dispatch_nvfp4_swiz(
    x_f32: *const f32,
    w_codes: *const u8,
    w_scales_swiz: *const u8,
    alpha: f32,
    m_rows: usize,
    n_start: usize,
    n_end: usize,
    n_stride: usize,
    k: usize,
    out_f32: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        nvfp4_swiz_range_avx2(
            x_f32,
            w_codes,
            w_scales_swiz,
            alpha,
            m_rows,
            n_start,
            n_end,
            n_stride,
            k,
            out_f32,
        );
        return;
    }
    nvfp4_swiz_range_scalar(
        x_f32,
        w_codes,
        w_scales_swiz,
        alpha,
        m_rows,
        n_start,
        n_end,
        n_stride,
        k,
        out_f32,
    );
}

const WORK_CHUNK_ROWS: usize = 32;

#[derive(Clone, Copy)]
struct Job {
    write_bf16: bool,
    m: usize,
    total_n: usize,
    k: usize,
    x_ptr: usize,
    w_codes: usize,
    w_scales: usize,
    out_ptr: usize,
    bf16_out_ptr: usize,
    alpha: f32,
}

struct SharedPool {
    num_threads: usize,
    epoch: AtomicUsize,
    next_row: AtomicUsize,
    done: AtomicUsize,
    parked: AtomicUsize,
    shutdown: AtomicBool,
    wake_mu: Mutex<usize>,
    wake_cv: Condvar,
    job: std::cell::UnsafeCell<Job>,
}

unsafe impl Sync for SharedPool {}

/// Persistent dynamic-work-stealing VEX-AVX2 pool for zero-overhead per-layer CPU split execution
/// across ALL 4 RAM-layer matrices (`qkvg` gate, `o_proj`, `gate_up`, `down_proj`).
pub struct CpuFSplitPool {
    shared: Arc<SharedPool>,
    handles: Vec<JoinHandle<()>>,
    x_f32: Vec<f32>,
    gu_f32: Vec<f32>,
    mid_f32: Vec<f32>,
    z_f32: Vec<f32>,
}

impl CpuFSplitPool {
    pub fn new(max_m: usize, h: usize, f_cpu: usize) -> Self {
        let hw = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        // Leave 2 cores free on 24-core Arrow Lake for CUDA driver / DMA / OS!
        let n_cpus = if hw > 8 {
            (hw - 2).clamp(4, 22)
        } else {
            hw.max(1)
        };
        let shared = Arc::new(SharedPool {
            num_threads: n_cpus,
            epoch: AtomicUsize::new(0),
            next_row: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
            job: std::cell::UnsafeCell::new(Job {
                write_bf16: false,
                m: 0,
                total_n: 0,
                k: 0,
                x_ptr: 0,
                w_codes: 0,
                w_scales: 0,
                out_ptr: 0,
                bf16_out_ptr: 0,
                alpha: 1.0,
            }),
        });

        let mut handles = Vec::with_capacity(n_cpus.saturating_sub(1));
        for _ in 1..n_cpus {
            let sp = shared.clone();
            handles.push(thread::spawn(move || {
                let mut seen = 0usize;
                loop {
                    let mut cur = sp.epoch.load(Ordering::Acquire);
                    // Low-latency spin across consecutive layers (~300us), then sleep cleanly!
                    let mut spins = 0u32;
                    while cur == seen && spins < 8000 {
                        if sp.shutdown.load(Ordering::Relaxed) {
                            return;
                        }
                        std::hint::spin_loop();
                        spins += 1;
                        cur = sp.epoch.load(Ordering::Acquire);
                    }
                    if cur == seen {
                        sp.parked.fetch_add(1, Ordering::AcqRel);
                        let mut guard = sp.wake_mu.lock().unwrap();
                        while sp.epoch.load(Ordering::Acquire) == seen {
                            if sp.shutdown.load(Ordering::Relaxed) {
                                return;
                            }
                            guard = sp.wake_cv.wait(guard).unwrap();
                        }
                        drop(guard);
                        sp.parked.fetch_sub(1, Ordering::AcqRel);
                        cur = sp.epoch.load(Ordering::Acquire);
                    }
                    seen = cur;
                    let job = unsafe { *sp.job.get() };
                    run_dynamic(&sp, job);
                    sp.done.fetch_add(1, Ordering::Release);
                }
            }));
        }

        let max_out_n = (2 * f_cpu).max(h);
        CpuFSplitPool {
            shared,
            handles,
            x_f32: vec![0.0f32; max_m * h],
            gu_f32: vec![0.0f32; max_m * max_out_n],
            mid_f32: vec![0.0f32; max_m * f_cpu.max(1)],
            z_f32: vec![0.0f32; max_m * h],
        }
    }

    pub fn num_threads(&self) -> usize {
        self.shared.num_threads
    }

    fn dispatch(&self, job: Job) {
        unsafe { *self.shared.job.get() = job };
        self.shared.next_row.store(0, Ordering::Relaxed);
        self.shared.done.store(0, Ordering::Relaxed);
        let new_ep = self.shared.epoch.fetch_add(1, Ordering::Release) + 1;
        if self.shared.parked.load(Ordering::Acquire) > 0 {
            let mut g = self.shared.wake_mu.lock().unwrap();
            *g = new_ep;
            self.shared.wake_cv.notify_all();
        }
        run_dynamic(&self.shared, job);
        let workers = self.shared.num_threads - 1;
        while self.shared.done.load(Ordering::Acquire) < workers {
            std::hint::spin_loop();
        }
    }

    /// Execute any `128x4`-swizzled NVFP4 linear projection (`[n, k] @ [m, k]^T -> bf16 [m, n]`)
    /// directly from host DDR5 across all worker cores (used for `qkvg` Gate_cpu and `o_proj_cpu`!).
    #[allow(clippy::too_many_arguments)]
    pub fn run_linear_bf16(
        &mut self,
        x_bf16: &[u16],
        w_codes: &[u8],
        w_scales: &[u8],
        alpha: f32,
        m: usize,
        n: usize,
        k: usize,
        out_bf16: &mut [u16],
    ) {
        for (dst, &src) in self.x_f32.iter_mut().zip(x_bf16.iter()).take(m * k) {
            *dst = bf16_to_f32(src);
        }
        if self.z_f32.len() < m * n {
            self.z_f32.resize(m * n, 0.0);
        }
        let x_ptr = self.x_f32.as_ptr() as usize;
        let out_f32_ptr = self.z_f32.as_mut_ptr() as usize;
        let out_bf16_ptr = out_bf16.as_mut_ptr() as usize;
        self.dispatch(Job {
            write_bf16: true,
            m,
            total_n: n,
            k,
            x_ptr,
            w_codes: w_codes.as_ptr() as usize,
            w_scales: w_scales.as_ptr() as usize,
            out_ptr: out_f32_ptr,
            bf16_out_ptr: out_bf16_ptr,
            alpha,
        });
    }

    /// Compute `z_cpu[m, h] = bf16(W_down_cpu @ bf16(silu(bf16(W_gate_cpu @ h2)) * bf16(W_up_cpu @ h2)))`
    /// directly from host DDR5 pinned `128x4`-swizzled NVFP4 slabs across all worker cores!
    #[allow(clippy::too_many_arguments)]
    pub fn run_mlp_fsplit_bf16(
        &mut self,
        h2_bf16: &[u16],
        gu_codes: &[u8],
        gu_scales: &[u8],
        gu_s2: f32,
        down_codes: &[u8],
        down_scales: &[u8],
        down_s2: f32,
        m: usize,
        h: usize,
        f_cpu: usize,
        z_out_bf16: &mut [u16],
    ) {
        for (dst, &src) in self.x_f32.iter_mut().zip(h2_bf16.iter()).take(m * h) {
            *dst = bf16_to_f32(src);
        }

        // Phase 0: stacked [gate_cpu (f_cpu), up_cpu (f_cpu)] -> gu_f32 [m, 2 * f_cpu]
        let x_ptr = self.x_f32.as_ptr() as usize;
        let gu_ptr = self.gu_f32.as_mut_ptr() as usize;
        self.dispatch(Job {
            write_bf16: false,
            m,
            total_n: 2 * f_cpu,
            k: h,
            x_ptr,
            w_codes: gu_codes.as_ptr() as usize,
            w_scales: gu_scales.as_ptr() as usize,
            out_ptr: gu_ptr,
            bf16_out_ptr: 0,
            alpha: gu_s2,
        });

        // SwiGLU with exact BF16 rounding points matching GPU path
        for r in 0..m {
            let g_row = &self.gu_f32[r * 2 * f_cpu..r * 2 * f_cpu + f_cpu];
            let u_row = &self.gu_f32[r * 2 * f_cpu + f_cpu..(r + 1) * 2 * f_cpu];
            let dst = &mut self.mid_f32[r * f_cpu..(r + 1) * f_cpu];
            for j in 0..f_cpu {
                let g = bf16_to_f32(f32_to_bf16_rn(g_row[j]));
                let u = bf16_to_f32(f32_to_bf16_rn(u_row[j]));
                let s = g / (1.0f32 + (-g).exp());
                dst[j] = bf16_to_f32(f32_to_bf16_rn(s * u));
            }
        }

        // Phase 1: down_cpu [h, f_cpu] @ mid_f32 -> z_out_bf16 [m, h]
        let mid_ptr = self.mid_f32.as_ptr() as usize;
        let z_f32_ptr = self.z_f32.as_mut_ptr() as usize;
        let z_bf16_ptr = z_out_bf16.as_mut_ptr() as usize;
        self.dispatch(Job {
            write_bf16: true,
            m,
            total_n: h,
            k: f_cpu,
            x_ptr: mid_ptr,
            w_codes: down_codes.as_ptr() as usize,
            w_scales: down_scales.as_ptr() as usize,
            out_ptr: z_f32_ptr,
            bf16_out_ptr: z_bf16_ptr,
            alpha: down_s2,
        });
    }
}

impl Drop for CpuFSplitPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut g = self.shared.wake_mu.lock().unwrap();
            *g = self.shared.epoch.fetch_add(1, Ordering::Release) + 1;
            self.shared.wake_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn run_dynamic(sp: &SharedPool, job: Job) {
    let total_n = job.total_n;
    let k = job.k;
    loop {
        let n0 = sp.next_row.fetch_add(WORK_CHUNK_ROWS, Ordering::Relaxed);
        if n0 >= total_n {
            break;
        }
        let n1 = (n0 + WORK_CHUNK_ROWS).min(total_n);
        unsafe {
            dispatch_nvfp4_swiz(
                job.x_ptr as *const f32,
                job.w_codes as *const u8,
                job.w_scales as *const u8,
                job.alpha,
                job.m,
                n0,
                n1,
                total_n,
                k,
                job.out_ptr as *mut f32,
            );
            if job.write_bf16 {
                let src = job.out_ptr as *const f32;
                let dst = job.bf16_out_ptr as *mut u16;
                for r in 0..job.m {
                    let row_off = r * total_n;
                    for n in n0..n1 {
                        *dst.add(row_off + n) = f32_to_bf16_rn(*src.add(row_off + n));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn column_stable_zero_ulp_and_scalar_parity() {
        let h = 256usize;
        let n = 128usize;
        let max_m = 32usize;
        let mut codes = vec![0u8; n * (h / 2)];
        let mut scales = vec![0u8; n * (h / 16)];
        for (i, b) in codes.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xFF) as u8;
        }
        for (i, s) in scales.iter_mut().enumerate() {
            // valid positive E4M3FN scales 0x20..0x48
            *s = (0x20 + (i % 40)) as u8;
        }
        let mut x = vec![0u16; max_m * h];
        for (i, v) in x.iter_mut().enumerate() {
            let f = (((i * 19 + 7) % 97) as f32 - 48.0) * 0.03;
            *v = f32_to_bf16_rn(f);
        }

        let mut pool = CpuFSplitPool::new(max_m, h, 128);
        let alpha = 0.0125f32;

        // Reference per-row M=1 outputs
        let mut ref_rows = vec![0u16; max_m * n];
        for r in 0..max_m {
            pool.run_linear_bf16(
                &x[r * h..(r + 1) * h],
                &codes,
                &scales,
                alpha,
                1,
                n,
                h,
                &mut ref_rows[r * n..(r + 1) * n],
            );
        }

        // Verify exact 0-ULP bit identity for M = 2, 3, 7, 8, 16, 24, 31, 32!
        for m in [2usize, 3, 7, 8, 16, 24, 31, 32] {
            let mut out = vec![0u16; m * n];
            pool.run_linear_bf16(&x[..m * h], &codes, &scales, alpha, m, n, h, &mut out);
            assert_eq!(
                out,
                ref_rows[..m * n],
                "column stability mismatch at M={m}"
            );
        }

        // Verify agreement with scalar reference
        let x_f32: Vec<f32> = x[..h].iter().map(|&b| bf16_to_f32(b)).collect();
        let mut out_scalar = vec![0.0f32; n];
        unsafe {
            nvfp4_swiz_range_scalar(
                x_f32.as_ptr(),
                codes.as_ptr(),
                scales.as_ptr(),
                alpha,
                1,
                0,
                n,
                n,
                h,
                out_scalar.as_mut_ptr(),
            );
        }
        for i in 0..n {
            let a = bf16_to_f32(ref_rows[i]);
            let b = out_scalar[i];
            let err = (a - b).abs();
            assert!(err < 5e-3, "scalar parity mismatch at {i}: avx2={a} scalar={b}");
        }
    }

    #[test]
    #[ignore]
    fn bench_cpu_split_offline() {
        let h = 6656usize;
        let f_cpu = 4096usize;
        let max_m = 32usize;
        let gu_codes = vec![0x2Au8; 2 * f_cpu * (h / 2)];
        let gu_scales = vec![0x38u8; 2 * f_cpu * (h / 16)];
        let dn_codes = vec![0x53u8; h * (f_cpu / 2)];
        let dn_scales = vec![0x38u8; h * (f_cpu / 16)];
        let x = vec![f32_to_bf16_rn(0.125); max_m * h];
        let mut z = vec![0u16; max_m * h];
        let mut pool = CpuFSplitPool::new(max_m, h, f_cpu);
        let bytes = gu_codes.len() + gu_scales.len() + dn_codes.len() + dn_scales.len();
        let weights = 3 * f_cpu * h;
        for m in [1usize, 8, 16, 24, 32] {
            // warmup
            pool.run_mlp_fsplit_bf16(
                &x[..m * h],
                &gu_codes,
                &gu_scales,
                0.01,
                &dn_codes,
                &dn_scales,
                0.01,
                m,
                h,
                f_cpu,
                &mut z[..m * h],
            );
            let iters = if m == 1 { 32 } else { 16 };
            let t0 = Instant::now();
            for _ in 0..iters {
                pool.run_mlp_fsplit_bf16(
                    &x[..m * h],
                    &gu_codes,
                    &gu_scales,
                    0.01,
                    &dn_codes,
                    &dn_scales,
                    0.01,
                    m,
                    h,
                    f_cpu,
                    &mut z[..m * h],
                );
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let bw = (bytes as f64 / 1e9) / (ms / 1e3);
            let gflops = (2.0 * m as f64 * weights as f64 / 1e9) / (ms / 1e3);
            println!(
                "CPU_FSPLIT [threads={}, f_cpu={f_cpu}, {:.1}MB] M={m:2}: {:.2} ms/layer ({:.1} ms x32) | {:.1} GB/s | {:.1} GFLOP/s",
                pool.num_threads(),
                bytes as f64 / 1e6,
                ms,
                ms * 32.0,
                bw,
                gflops,
            );
        }
    }
}
