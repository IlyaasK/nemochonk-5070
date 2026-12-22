//! Persistent dynamic-work-stealing VEX-AVX2+FMA CPU F-split MLP executor for Muse-Glimmer-1.5.
//!
//! Executes the CPU-resident slice `F_cpu` of a RAM-resident layer's SwiGLU MLP
//! directly from host DDR5 (reading the EXACT same `128x4`-swizzled NVFP4 scale layout
//! used by Blackwell TMA so zero duplicate weight RAM is needed!), in parallel with
//! PCIe Gen5 H2D streaming of the next layer.
//!
//! Design tuned for heterogeneous Arrow Lake (8 P-cores + 16 E-cores):
//! - Uses `N_cpus - 4` (20 on 24-core) workers so CUDA driver / DMA / OS never preempt workers.
//! - Lock-free `AtomicUsize` 32-row dynamic work-stealing so fast P-cores pull ~2x more chunks
//!   than E-cores with zero tail-latency stragglers.
//! - Hybrid spin + `Condvar` park (no `sched_yield()` storm when idle).
//! - 8-token (`mb=8`) AVX2 microkernel halves weight unpacks for DFlash2 `M=8..16`!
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

/// Precompute the base byte offset of `(row n, k_tile 0, group 0)` within the 512B tile,
/// plus the 512B stride per `k_tile` (`g >> 2`) — only 4 consecutive bytes per `k_tile`!
#[inline(always)]
unsafe fn swizzled_scale_word_ptr(scales: *const u8, n: usize, k_tiles: usize) -> *const u8 {
    let tile_base = ((n >> 7) * k_tiles) << 9;
    let row_in_tile = ((n & 31) << 4) + (((n >> 5) & 3) << 2);
    scales.add(tile_base + row_in_tile)
}

/// VEX-only AVX2+FMA NVFP4 matmul over output rows `n_start..n_end`, tiled in 8-token
/// batches (`mb=8` -> 1 weight pass for `K=7` `M=8`, 2 passes for `K=15` `M=16`, keeping
/// each 32-row weight tile hot in L2 cache).
/// Reads `128x4`-swizzled scales directly (zero copy, zero extra RAM!).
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

    // Fast path for M == 1 (unspeculated decode): zero inner branches!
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

    // Batched path (M = 2..32): tile 8 tokens per weight pass!
    let mut m0 = 0usize;
    while m0 < m_rows {
        let mb = (m_rows - m0).min(8);
        if mb == 8 {
            let x0 = x_f32.add(m0 * k);
            let x1 = x_f32.add((m0 + 1) * k);
            let x2 = x_f32.add((m0 + 2) * k);
            let x3 = x_f32.add((m0 + 3) * k);
            let x4 = x_f32.add((m0 + 4) * k);
            let x5 = x_f32.add((m0 + 5) * k);
            let x6 = x_f32.add((m0 + 6) * k);
            let x7 = x_f32.add((m0 + 7) * k);

            for n in n_start..n_end {
                let wc = w_codes.add(n * k_half);
                let mut ws_tile = swizzled_scale_word_ptr(w_scales_swiz, n, k_tiles);

                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut a4 = _mm256_setzero_ps();
                let mut a5 = _mm256_setzero_ps();
                let mut a6 = _mm256_setzero_ps();
                let mut a7 = _mm256_setzero_ps();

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
                        a0 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x0.add(off)), a0);
                        a0 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x0.add(off + 8)), a0);
                        a1 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x1.add(off)), a1);
                        a1 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x1.add(off + 8)), a1);
                        a2 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x2.add(off)), a2);
                        a2 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x2.add(off + 8)), a2);
                        a3 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x3.add(off)), a3);
                        a3 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x3.add(off + 8)), a3);
                        a4 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x4.add(off)), a4);
                        a4 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x4.add(off + 8)), a4);
                        a5 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x5.add(off)), a5);
                        a5 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x5.add(off + 8)), a5);
                        a6 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x6.add(off)), a6);
                        a6 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x6.add(off + 8)), a6);
                        a7 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x7.add(off)), a7);
                        a7 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x7.add(off + 8)), a7);
                    }
                }

                *out_f32.add(m0 * n_stride + n) = hsum(a0);
                *out_f32.add((m0 + 1) * n_stride + n) = hsum(a1);
                *out_f32.add((m0 + 2) * n_stride + n) = hsum(a2);
                *out_f32.add((m0 + 3) * n_stride + n) = hsum(a3);
                *out_f32.add((m0 + 4) * n_stride + n) = hsum(a4);
                *out_f32.add((m0 + 5) * n_stride + n) = hsum(a5);
                *out_f32.add((m0 + 6) * n_stride + n) = hsum(a6);
                *out_f32.add((m0 + 7) * n_stride + n) = hsum(a7);
            }
        } else {
            // Tail `1 <= mb <= 7`: step 4 then remainder
            let mut sub_m = 0usize;
            while sub_m < mb {
                let r_cnt = (mb - sub_m).min(4);
                let base_m = m0 + sub_m;
                let x0 = x_f32.add(base_m * k);
                let x1 = if r_cnt > 1 { x_f32.add((base_m + 1) * k) } else { x0 };
                let x2 = if r_cnt > 2 { x_f32.add((base_m + 2) * k) } else { x0 };
                let x3 = if r_cnt > 3 { x_f32.add((base_m + 3) * k) } else { x0 };

                for n in n_start..n_end {
                    let wc = w_codes.add(n * k_half);
                    let mut ws_tile = swizzled_scale_word_ptr(w_scales_swiz, n, k_tiles);
                    let mut a0 = _mm256_setzero_ps();
                    let mut a1 = _mm256_setzero_ps();
                    let mut a2 = _mm256_setzero_ps();
                    let mut a3 = _mm256_setzero_ps();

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
                            let w_lo =
                                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_i8)), s);
                            let w_hi = _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_i8, 8))),
                                s,
                            );
                            let off = g * 16;
                            a0 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x0.add(off)), a0);
                            a0 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x0.add(off + 8)), a0);
                            if r_cnt > 1 {
                                a1 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x1.add(off)), a1);
                                a1 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x1.add(off + 8)), a1);
                            }
                            if r_cnt > 2 {
                                a2 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x2.add(off)), a2);
                                a2 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x2.add(off + 8)), a2);
                            }
                            if r_cnt > 3 {
                                a3 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x3.add(off)), a3);
                                a3 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x3.add(off + 8)), a3);
                            }
                        }
                    }

                    *out_f32.add(base_m * n_stride + n) = hsum(a0);
                    if r_cnt > 1 {
                        *out_f32.add((base_m + 1) * n_stride + n) = hsum(a1);
                    }
                    if r_cnt > 2 {
                        *out_f32.add((base_m + 2) * n_stride + n) = hsum(a2);
                    }
                    if r_cnt > 3 {
                        *out_f32.add((base_m + 3) * n_stride + n) = hsum(a3);
                    }
                }
                sub_m += r_cnt;
            }
        }
        m0 += mb;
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
    phase: usize, // 0 = gate_up, 1 = down_proj -> bf16
    m: usize,
    h: usize,
    f_cpu: usize,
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

/// Persistent dynamic-work-stealing VEX-AVX2 pool for zero-overhead per-layer CPU F-split execution.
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
        // Leave 4 cores free on 24-core Arrow Lake so CUDA driver / DMA / OS never preempt workers.
        let n_cpus = if hw > 8 {
            (hw - 4).clamp(4, 20)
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
                phase: 0,
                m: 0,
                h: 0,
                f_cpu: 0,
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
                    // Short low-latency spin across consecutive layers (~300us), then sleep cleanly!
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

        CpuFSplitPool {
            shared,
            handles,
            x_f32: vec![0.0f32; max_m * h],
            gu_f32: vec![0.0f32; max_m * 2 * f_cpu],
            mid_f32: vec![0.0f32; max_m * f_cpu],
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
        // Convert h2 BF16 -> FP32 (tiny: 13..213 KB -> ~10 us)
        for (dst, &src) in self.x_f32.iter_mut().zip(h2_bf16.iter()).take(m * h) {
            *dst = bf16_to_f32(src);
        }

        // Phase 0: stacked [gate_cpu (f_cpu), up_cpu (f_cpu)] -> gu_f32 [m, 2 * f_cpu]
        let x_ptr = self.x_f32.as_ptr() as usize;
        let gu_ptr = self.gu_f32.as_mut_ptr() as usize;
        self.dispatch(Job {
            phase: 0,
            m,
            h,
            f_cpu,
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
            phase: 1,
            m,
            h,
            f_cpu,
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
    let total_n = if job.phase == 0 {
        2 * job.f_cpu
    } else {
        job.h
    };
    let k = if job.phase == 0 { job.h } else { job.f_cpu };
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
            if job.phase == 1 {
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
