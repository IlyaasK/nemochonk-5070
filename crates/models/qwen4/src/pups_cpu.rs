//! Strictly VEX AVX2+FMA+F16C (`EVEX_COUNT=0`) CPU thread pool for `LoyalAI/Pack-of-Pups`
//! direct-ternary cold RAM experts (`856,064 B` row-aligned layout).
//!
//! Enables simultaneous hybrid DDR5 CPU + PCIe Gen5 H2D GPU execution on desktop 12 GB hosts
//! (`vram_e=8,140`, `ram_e=2,100`), computing a subset of cold RAM experts on CPU cores in
//! parallel with GPU `vram_batch` and DMA transfers of the remaining cold experts.

use crate::pups_weights::Qwen4PupsExpertLayout;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

#[inline]
fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn f16_to_f32_scalar(h: u16) -> f32 {
    nemochonk_quant_lowbit::lamq::f16_bits_to_f32(h)
}

/// Const base-3 decode table: 4 signed `f32` digits (`-1, 0, +1`) + 5th digit matching `init_pups_trit_lut`.
const fn build_trit_lut_i8() -> ([[i8; 4]; 256], [i8; 256]) {
    let mut lo = [[0i8; 4]; 256];
    let mut d4 = [0i8; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut v = if b < 243 { b as i32 } else { 0 };
        lo[b][0] = (v % 3 - 1) as i8;
        v /= 3;
        lo[b][1] = (v % 3 - 1) as i8;
        v /= 3;
        lo[b][2] = (v % 3 - 1) as i8;
        v /= 3;
        lo[b][3] = (v % 3 - 1) as i8;
        v /= 3;
        d4[b] = (v % 3 - 1) as i8;
        b += 1;
    }
    (lo, d4)
}

const fn build_trit_lut_f32() -> ([[f32; 4]; 256], [f32; 256]) {
    let (lo_i, d4_i) = build_trit_lut_i8();
    let mut lo = [[0.0f32; 4]; 256];
    let mut d4 = [0.0f32; 256];
    let mut b = 0usize;
    while b < 256 {
        lo[b][0] = lo_i[b][0] as f32;
        lo[b][1] = lo_i[b][1] as f32;
        lo[b][2] = lo_i[b][2] as f32;
        lo[b][3] = lo_i[b][3] as f32;
        d4[b] = d4_i[b] as f32;
        b += 1;
    }
    (lo, d4)
}

const fn build_nz5_lut() -> [u32; 256] {
    let (lo_i, d4_i) = build_trit_lut_i8();
    let mut nz = [0u32; 256];
    let mut b = 0usize;
    while b < 256 {
        let m = ((lo_i[b][0] != 0) as u32)
            | (((lo_i[b][1] != 0) as u32) << 1)
            | (((lo_i[b][2] != 0) as u32) << 2)
            | (((lo_i[b][3] != 0) as u32) << 3)
            | (((d4_i[b] != 0) as u32) << 4);
        nz[b] = m;
        b += 1;
    }
    nz
}

#[repr(align(16))]
struct Align16F32([[f32; 4]; 256]);

static TRIT_LUT_I8: ([[i8; 4]; 256], [i8; 256]) = build_trit_lut_i8();
static TRIT_LUT_F32: Align16F32 = Align16F32(build_trit_lut_f32().0);
static TRIT_LUT_D4: [f32; 256] = build_trit_lut_f32().1;
static TRIT_NZ5_LUT: [u32; 256] = build_nz5_lut();

/// Exact Sylvester FWHT-512 + post-rotation sign multiply (`H_512 / sqrt(512) * signs`).
/// Matches `qwen4_pups_fwht512_sign_kernel` in `qwen4_sm120.cu`.
pub fn fwht512_sign_cpu(x_bf16: &[u16], signs: &[f32], out_f32: &mut [f32]) {
    let n = x_bf16.len();
    debug_assert!(n.is_multiple_of(512) && signs.len() == n && out_f32.len() == n);
    let inv_sqrt = 1.0f32 / (512.0f32).sqrt();
    let mut blk = 0usize;
    while blk < n {
        let dst = &mut out_f32[blk..blk + 512];
        for j in 0..512 {
            dst[j] = bf16_to_f32(x_bf16[blk + j]);
        }
        let mut h = 1usize;
        while h < 512 {
            let step = h << 1;
            let mut i = 0usize;
            while i < 512 {
                for j in 0..h {
                    let a = dst[i + j];
                    let b = dst[i + j + h];
                    dst[i + j] = a + b;
                    dst[i + j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for j in 0..512 {
            dst[j] *= inv_sqrt * signs[blk + j];
        }
        blk += 512;
    }
}

/// Scalar reference dot product matching `pups_dot_ternary_row_f32` in `qwen4_sm120.cu`.
pub fn dot_ternary_row_scalar(
    xr: &[f32],
    trits_row: &[u8],
    ratio_row: &[u8],
    scale_row: &[u16],
    step_lut: &[f32; 20],
    k_dim: usize,
) -> f32 {
    let (lut_lo, lut_d4) = &TRIT_LUT_I8;
    let n_chunks = k_dim.div_ceil(20);
    let rat_b = ratio_row.len();
    let mut acc = 0.0f32;
    let mut tr = [0i8; 20];
    for c in 0..n_chunks {
        let tb = u32::from_le_bytes([
            trits_row[c * 4],
            trits_row[c * 4 + 1],
            trits_row[c * 4 + 2],
            trits_row[c * 4 + 3],
        ]);
        let byte_pos = (c * 10) >> 3;
        let bit_shift = (c * 10) & 7;
        let r_lo = ratio_row[byte_pos] as u32;
        let r_hi = if byte_pos + 1 < rat_b {
            ratio_row[byte_pos + 1] as u32
        } else {
            0
        };
        let r10 = ((r_lo | (r_hi << 8)) >> bit_shift) & 0x3FF;

        for bi in 0..4usize {
            let b = ((tb >> (bi * 8)) & 0xFF) as usize;
            tr[bi * 5] = lut_lo[b][0];
            tr[bi * 5 + 1] = lut_lo[b][1];
            tr[bi * 5 + 2] = lut_lo[b][2];
            tr[bi * 5 + 3] = lut_lo[b][3];
            tr[bi * 5 + 4] = lut_d4[b];
        }
        let j0 = c * 20;
        for sg in 0..5usize {
            let j = j0 + sg * 4;
            if j >= k_dim {
                break;
            }
            let t0 = tr[sg * 4];
            let t1 = tr[sg * 4 + 1];
            let t2 = tr[sg * 4 + 2];
            let t3 = tr[sg * 4 + 3];
            let nnz = (t0 != 0) as usize
                + (t1 != 0) as usize
                + (t2 != 0) as usize
                + (t3 != 0) as usize;
            let code = ((r10 >> (sg * 2)) & 3) as usize;
            let step = step_lut[nnz * 4 + code];
            let sc = f16_to_f32_scalar(scale_row[j >> 8]) * step;
            let d4 = (t0 as f32) * xr[j]
                + (t1 as f32) * xr[j + 1]
                + (t2 as f32) * xr[j + 2]
                + (t3 as f32) * xr[j + 3];
            acc = d4.mul_add(sc, acc);
        }
    }
    acc
}

/// Strictly VEX AVX2+FMA+F16C (`EVEX_COUNT=0`) register-only row dot product.
/// Zero stack scratch buffers, zero store-to-load stalls, `POPCNT` `nnz20` + 100% XMM shuffle packing!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_ternary_row_avx2(
    xr: *const f32,
    trits_row: *const u8,
    ratio_row: *const u8,
    scale_row: *const u16,
    step_lut: *const f32,
    k_dim: usize,
    rat_b: usize,
) -> f32 {
    use std::arch::x86_64::*;

    let lut_lo_f = TRIT_LUT_F32.0.as_ptr();
    let lut_d4_f = TRIT_LUT_D4.as_ptr();
    let lut_nz = TRIT_NZ5_LUT.as_ptr();

    // Hoist per-256 F16 scales (8 for K=2048, 2 for K=512) out of the inner loop!
    let n_sc = k_dim >> 8;
    let mut sc_f = [0.0f32; 16];
    let mut si = 0usize;
    while si < n_sc && si < 16 {
        let sh = *scale_row.add(si);
        sc_f[si] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(sh as i16)));
        si += 1;
    }

    let n_full_chunks = k_dim / 20;
    let n_chunks = k_dim.div_ceil(20);
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut acc2 = _mm_setzero_ps();

    #[inline(always)]
    unsafe fn eval_grp(
        tv: __m128,
        xp: *const f32,
        sc_val: f32,
        nz20: u32,
        r10: u32,
        shift_nz: u32,
        shift_r: u32,
        step_lut: *const f32,
        acc: __m128,
    ) -> __m128 {
        let nnz = ((nz20 >> shift_nz) & 0xFu32).count_ones() as usize;
        let code = ((r10 >> shift_r) & 3u32) as usize;
        let sc = sc_val * *step_lut.add(nnz * 4 + code);
        _mm_fmadd_ps(_mm_mul_ps(tv, _mm_loadu_ps(xp)), _mm_set1_ps(sc), acc)
    }

    // Fast branchless loop over all full 20-weight chunks (102 chunks for K=2048, 25 for K=512).
    // Even better: groups 0..4 lie inside ONE 256-elem scale block except when `j0 / 256 != (j0+16)/256`.
    let mut c = 0usize;
    while c < n_full_chunks {
        let j0 = c * 20;
        let tb = u32::from_le_bytes([
            *trits_row.add(c * 4),
            *trits_row.add(c * 4 + 1),
            *trits_row.add(c * 4 + 2),
            *trits_row.add(c * 4 + 3),
        ]);
        let byte_pos = (c * 10) >> 3;
        let bit_shift = (c * 10) & 7;
        let r_lo = *ratio_row.add(byte_pos) as u32;
        let r_hi = if byte_pos + 1 < rat_b {
            *ratio_row.add(byte_pos + 1) as u32
        } else {
            0
        };
        let r10 = ((r_lo | (r_hi << 8)) >> bit_shift) & 0x3FF;

        let b0 = (tb & 0xFF) as usize;
        let b1 = ((tb >> 8) & 0xFF) as usize;
        let b2 = ((tb >> 16) & 0xFF) as usize;
        let b3 = ((tb >> 24) & 0xFF) as usize;

        let nz20 = *lut_nz.add(b0)
            | (*lut_nz.add(b1) << 5)
            | (*lut_nz.add(b2) << 10)
            | (*lut_nz.add(b3) << 15);

        let v0 = _mm_load_ps((*lut_lo_f.add(b0)).as_ptr());
        let v1 = _mm_load_ps((*lut_lo_f.add(b1)).as_ptr());
        let v2 = _mm_load_ps((*lut_lo_f.add(b2)).as_ptr());
        let v3 = _mm_load_ps((*lut_lo_f.add(b3)).as_ptr());
        let d0 = _mm_set_ss(*lut_d4_f.add(b0));
        let d1 = _mm_set_ss(*lut_d4_f.add(b1));
        let d2 = _mm_set_ss(*lut_d4_f.add(b2));
        let d3 = _mm_set_ss(*lut_d4_f.add(b3));

        // Pack 5 aligned 4-float groups strictly in XMM registers!
        // g0 = [v0.0, v0.1, v0.2, v0.3]
        let g0 = v0;
        // g1 = [d0.0, v1.0, v1.1, v1.2]
        let g1 = _mm_shuffle_ps(_mm_unpacklo_ps(d0, v1), _mm_shuffle_ps(v1, v1, 0x90), 0xE4);
        // g2 = [v1.3, d1.0, v2.0, v2.1]
        let g2 = _mm_shuffle_ps(_mm_shuffle_ps(v1, d1, 0x03), v2, 0x48);
        // g3 = [v2.2, v2.3, d2.0, v3.0]
        let g3 = _mm_shuffle_ps(v2, _mm_unpacklo_ps(d2, v3), 0x4E);
        // g4 = [v3.1, v3.2, v3.3, d3.0]
        let g4 = _mm_shuffle_ps(_mm_shuffle_ps(v3, v3, 0xA9), _mm_shuffle_ps(v3, d3, 0x03), 0x84);

        let xp = xr.add(j0);
        let sc0 = sc_f[j0 >> 8];
        let sc1 = sc_f[(j0 + 4) >> 8];
        let sc2 = sc_f[(j0 + 8) >> 8];
        let sc3 = sc_f[(j0 + 12) >> 8];
        let sc4 = sc_f[(j0 + 16) >> 8];

        // Compute weighted dot into 3 independent accumulators (hides FMA latency!)
        acc0 = eval_grp(g0, xp, sc0, nz20, r10, 0, 0, step_lut, acc0);
        acc1 = eval_grp(g1, xp.add(4), sc1, nz20, r10, 4, 2, step_lut, acc1);
        acc2 = eval_grp(g2, xp.add(8), sc2, nz20, r10, 8, 4, step_lut, acc2);
        acc0 = eval_grp(g3, xp.add(12), sc3, nz20, r10, 12, 6, step_lut, acc0);
        acc1 = eval_grp(g4, xp.add(16), sc4, nz20, r10, 16, 8, step_lut, acc1);
        c += 1;
    }

    // Tail chunk (e.g., 8 weights for K=2048, 12 weights for K=512).
    if c < n_chunks {
        let j0 = c * 20;
        let tb = u32::from_le_bytes([
            *trits_row.add(c * 4),
            *trits_row.add(c * 4 + 1),
            *trits_row.add(c * 4 + 2),
            *trits_row.add(c * 4 + 3),
        ]);
        let byte_pos = (c * 10) >> 3;
        let bit_shift = (c * 10) & 7;
        let r_lo = *ratio_row.add(byte_pos) as u32;
        let r_hi = if byte_pos + 1 < rat_b {
            *ratio_row.add(byte_pos + 1) as u32
        } else {
            0
        };
        let r10 = ((r_lo | (r_hi << 8)) >> bit_shift) & 0x3FF;
        let b0 = (tb & 0xFF) as usize;
        let b1 = ((tb >> 8) & 0xFF) as usize;
        let b2 = ((tb >> 16) & 0xFF) as usize;
        let b3 = ((tb >> 24) & 0xFF) as usize;
        let nz20 = *lut_nz.add(b0)
            | (*lut_nz.add(b1) << 5)
            | (*lut_nz.add(b2) << 10)
            | (*lut_nz.add(b3) << 15);
        let v0 = _mm_load_ps((*lut_lo_f.add(b0)).as_ptr());
        let v1 = _mm_load_ps((*lut_lo_f.add(b1)).as_ptr());
        let v2 = _mm_load_ps((*lut_lo_f.add(b2)).as_ptr());
        let v3 = _mm_load_ps((*lut_lo_f.add(b3)).as_ptr());
        let d0 = _mm_set_ss(*lut_d4_f.add(b0));
        let d1 = _mm_set_ss(*lut_d4_f.add(b1));
        let d2 = _mm_set_ss(*lut_d4_f.add(b2));
        let d3 = _mm_set_ss(*lut_d4_f.add(b3));
        let grps = [
            v0,
            _mm_shuffle_ps(_mm_unpacklo_ps(d0, v1), _mm_shuffle_ps(v1, v1, 0x90), 0xE4),
            _mm_shuffle_ps(_mm_shuffle_ps(v1, d1, 0x03), v2, 0x48),
            _mm_shuffle_ps(v2, _mm_unpacklo_ps(d2, v3), 0x4E),
            _mm_shuffle_ps(_mm_shuffle_ps(v3, v3, 0xA9), _mm_shuffle_ps(v3, d3, 0x03), 0x84),
        ];
        for (sg, g) in grps.into_iter().enumerate() {
            let j = j0 + sg * 4;
            if j >= k_dim {
                break;
            }
            acc2 = eval_grp(
                g,
                xr.add(j),
                sc_f[j >> 8],
                nz20,
                r10,
                (sg * 4) as u32,
                (sg * 2) as u32,
                step_lut,
                acc2,
            );
        }
    }

    let sum = _mm_add_ps(_mm_add_ps(acc0, acc1), acc2);
    let sh1 = _mm_movehdup_ps(sum);
    let s1 = _mm_add_ps(sum, sh1);
    let sh2 = _mm_movehl_ps(s1, s1);
    _mm_cvtss_f32(_mm_add_ss(s1, sh2))
}

#[inline]
fn dot_ternary_row(
    xr: &[f32],
    trits_row: &[u8],
    ratio_row: &[u8],
    scale_row: &[u16],
    step_lut: &[f32; 20],
    k_dim: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            return unsafe {
                dot_ternary_row_avx2(
                    xr.as_ptr(),
                    trits_row.as_ptr(),
                    ratio_row.as_ptr(),
                    scale_row.as_ptr(),
                    step_lut.as_ptr(),
                    k_dim,
                    ratio_row.len(),
                )
            };
        }
    }
    dot_ternary_row_scalar(xr, trits_row, ratio_row, scale_row, step_lut, k_dim)
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[derive(Clone, Copy)]
enum Phase {
    GateUp,
    Down,
}

#[derive(Clone, Copy)]
pub struct PupsCpuSlotDesc {
    pub rec_ptr: usize,
    pub tok_idx: usize,
    pub out_row_idx: usize,
    pub weight: f32,
}

#[derive(Clone, Copy)]
struct Job {
    phase: Phase,
    n_slots: usize,
    total_units: usize,
    chunk_rows: usize,
    n_dim: usize,
    slots_ptr: usize,
    x_rot_ptr: usize,
    mid_rot_ptr: usize,
    out_ptr: usize,
    layout: Qwen4PupsExpertLayout,
    step_lut: [f32; 20],
}

struct SharedPool {
    num_threads: usize,
    epoch: AtomicUsize,
    next_unit: AtomicUsize,
    done: AtomicUsize,
    parked: AtomicUsize,
    shutdown: AtomicBool,
    wake_mu: Mutex<usize>,
    wake_cv: Condvar,
    job: UnsafeCell<Job>,
}

unsafe impl Sync for SharedPool {}

/// Persistent spin-wait VEX AVX2+FMA+F16C pool for cold Pack-of-Pups experts.
pub struct PupsCpuPool {
    shared: Arc<SharedPool>,
    handles: Vec<JoinHandle<()>>,
    step_lut: [f32; 20],
    signs_2048: Vec<f32>,
    signs_512: Vec<f32>,
    x_rot: Vec<f32>,
    mid_rot: Vec<f32>,
    slots_buf: Vec<PupsCpuSlotDesc>,
}

impl PupsCpuPool {
    pub fn new(
        max_tokens: usize,
        max_slots: usize,
        step_lut: [f32; 20],
        signs_2048: Vec<f32>,
        signs_512: Vec<f32>,
    ) -> Self {
        let hw = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        let default_cpus = if hw > 8 {
            (hw - 2).clamp(4, 22)
        } else {
            hw.max(1)
        };
        let n_cpus = std::env::var("PUPS_CPU_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(1, hw.max(1)))
            .unwrap_or(default_cpus);
        let spin_limit = std::env::var("PUPS_CPU_SPIN")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(10_000);

        let dummy_layout = Qwen4PupsExpertLayout {
            gate_trits: 0,
            gate_ratio: 0,
            gate_scale: 0,
            up_trits: 0,
            up_ratio: 0,
            up_scale: 0,
            down_trits: 0,
            down_ratio: 0,
            down_scale: 0,
            gu_trits_row_bytes: 0,
            gu_ratio_row_bytes: 0,
            gu_scale_row_elems: 0,
            dn_trits_row_bytes: 0,
            dn_ratio_row_bytes: 0,
            dn_scale_row_elems: 0,
            total_bytes: 0,
            h_dim: 2048,
            i_dim: 512,
        };

        let shared = Arc::new(SharedPool {
            num_threads: n_cpus,
            epoch: AtomicUsize::new(0),
            next_unit: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
            job: UnsafeCell::new(Job {
                phase: Phase::GateUp,
                n_slots: 0,
                total_units: 0,
                chunk_rows: 16,
                n_dim: 512,
                slots_ptr: 0,
                x_rot_ptr: 0,
                mid_rot_ptr: 0,
                out_ptr: 0,
                layout: dummy_layout,
                step_lut,
            }),
        });

        let mut handles = Vec::with_capacity(n_cpus.saturating_sub(1));
        for _ in 1..n_cpus {
            let sp = shared.clone();
            handles.push(thread::spawn(move || {
                let mut seen = 0usize;
                loop {
                    let mut cur = sp.epoch.load(Ordering::Acquire);
                    let mut spins = 0u32;
                    while cur == seen && spins < spin_limit {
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
                    run_job(&sp, job);
                    sp.done.fetch_add(1, Ordering::Release);
                }
            }));
        }

        let h_dim = signs_2048.len();
        let i_dim = signs_512.len();
        PupsCpuPool {
            shared,
            handles,
            step_lut,
            signs_2048,
            signs_512,
            x_rot: vec![0.0f32; max_tokens * h_dim],
            mid_rot: vec![0.0f32; max_slots * i_dim],
            slots_buf: Vec::with_capacity(max_slots),
        }
    }

    pub fn num_threads(&self) -> usize {
        self.shared.num_threads
    }

    fn dispatch(&self, job: Job) {
        if self.shared.num_threads <= 1 {
            run_job(&self.shared, job);
            return;
        }
        unsafe { *self.shared.job.get() = job };
        self.shared.next_unit.store(0, Ordering::Relaxed);
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        if self.shared.parked.load(Ordering::Acquire) > 0 {
            let _g = self.shared.wake_mu.lock().unwrap();
            self.shared.wake_cv.notify_all();
        }
        run_job(&self.shared, job);
        let need = self.shared.num_threads - 1;
        while self.shared.done.load(Ordering::Acquire) < need {
            std::hint::spin_loop();
        }
    }

    /// Evaluate `slots` cold Pack-of-Pups experts concurrently across CPU threads!
    /// Writes weighted `[slots.len(), H]` FP32 rows consecutively into `out_f32` (`out_row_idx` index).
    pub fn eval_cold_experts_f32(
        &mut self,
        x_bf16: &[u16],
        m: usize,
        layout: Qwen4PupsExpertLayout,
        slots: &[PupsCpuSlotDesc],
        out_f32: &mut [f32],
    ) {
        let n_slots = slots.len();
        if n_slots == 0 {
            return;
        }
        let h = layout.h_dim;
        let i = layout.i_dim;
        debug_assert_eq!(x_bf16.len(), m * h);
        debug_assert!(out_f32.len() >= n_slots * h);

        for tok in 0..m {
            fwht512_sign_cpu(
                &x_bf16[tok * h..(tok + 1) * h],
                &self.signs_2048,
                &mut self.x_rot[tok * h..(tok + 1) * h],
            );
        }

        self.slots_buf.clear();
        self.slots_buf.extend_from_slice(slots);

        let gu_chunk = if n_slots * i >= 2048 {
            32
        } else if n_slots * i >= 1024 {
            16
        } else {
            8
        };
        let dn_chunk = if n_slots * h >= 4096 {
            64
        } else if n_slots * h >= 2048 {
            32
        } else {
            16
        };
        let slots_ptr = self.slots_buf.as_ptr() as usize;
        let x_rot_ptr = self.x_rot.as_ptr() as usize;
        let mid_rot_ptr = self.mid_rot.as_mut_ptr() as usize;
        let out_ptr = out_f32.as_mut_ptr() as usize;

        self.dispatch(Job {
            phase: Phase::GateUp,
            n_slots,
            total_units: n_slots * i,
            chunk_rows: gu_chunk,
            n_dim: i,
            slots_ptr,
            x_rot_ptr,
            mid_rot_ptr,
            out_ptr,
            layout,
            step_lut: self.step_lut,
        });

        // Apply FWHT-512 + signs_512 on each slot's mid_rot (only 512 floats/slot = 2 KiB!).
        for s in 0..n_slots {
            let row = &mut self.mid_rot[s * i..(s + 1) * i];
            let inv_sqrt = 1.0f32 / (512.0f32).sqrt();
            let mut h_step = 1usize;
            while h_step < 512 {
                let step = h_step << 1;
                let mut idx = 0usize;
                while idx < 512 {
                    for j in 0..h_step {
                        let a = row[idx + j];
                        let b = row[idx + j + h_step];
                        row[idx + j] = a + b;
                        row[idx + j + h_step] = a - b;
                    }
                    idx += step;
                }
                h_step = step;
            }
            for (j, slot) in row.iter_mut().enumerate().take(i) {
                *slot *= inv_sqrt * self.signs_512[j];
            }
        }

        let mid_rot_ro_ptr = self.mid_rot.as_ptr() as usize;
        self.dispatch(Job {
            phase: Phase::Down,
            n_slots,
            total_units: n_slots * h,
            chunk_rows: dn_chunk,
            n_dim: h,
            slots_ptr,
            x_rot_ptr,
            mid_rot_ptr: mid_rot_ro_ptr,
            out_ptr,
            layout,
            step_lut: self.step_lut,
        });
    }
}

impl Drop for PupsCpuPool {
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

fn run_job(sp: &SharedPool, job: Job) {
    let lay = job.layout;
    let h = lay.h_dim;
    let i = lay.i_dim;
    let chunk = job.chunk_rows;
    let slots = unsafe { std::slice::from_raw_parts(job.slots_ptr as *const PupsCpuSlotDesc, job.n_slots) };

    loop {
        let u0 = sp.next_unit.fetch_add(chunk, Ordering::Relaxed);
        if u0 >= job.total_units {
            break;
        }
        let u1 = (u0 + chunk).min(job.total_units);
        let mut u = u0;
        while u < u1 {
            let s = u / job.n_dim;
            let row0 = u - s * job.n_dim;
            let row1 = (u1 - s * job.n_dim).min(job.n_dim);
            let sd = slots[s];
            let base = sd.rec_ptr as *const u8;

            match job.phase {
                Phase::GateUp => {
                    let xr = unsafe {
                        std::slice::from_raw_parts(
                            (job.x_rot_ptr as *const f32).add(sd.tok_idx * h),
                            h,
                        )
                    };
                    let mid = unsafe {
                        std::slice::from_raw_parts_mut(
                            (job.mid_rot_ptr as *mut f32).add(s * i),
                            i,
                        )
                    };
                    unsafe {
                        let g_tr = base.add(lay.gate_trits);
                        let g_rat = base.add(lay.gate_ratio);
                        let g_sc = base.add(lay.gate_scale) as *const u16;
                        let u_tr = base.add(lay.up_trits);
                        let u_rat = base.add(lay.up_ratio);
                        let u_sc = base.add(lay.up_scale) as *const u16;
                        for (r, slot) in mid.iter_mut().enumerate().take(row1).skip(row0) {
                            let gv = dot_ternary_row(
                                xr,
                                std::slice::from_raw_parts(
                                    g_tr.add(r * lay.gu_trits_row_bytes),
                                    lay.gu_trits_row_bytes,
                                ),
                                std::slice::from_raw_parts(
                                    g_rat.add(r * lay.gu_ratio_row_bytes),
                                    lay.gu_ratio_row_bytes,
                                ),
                                std::slice::from_raw_parts(
                                    g_sc.add(r * lay.gu_scale_row_elems),
                                    lay.gu_scale_row_elems,
                                ),
                                &job.step_lut,
                                h,
                            );
                            let uv = dot_ternary_row(
                                xr,
                                std::slice::from_raw_parts(
                                    u_tr.add(r * lay.gu_trits_row_bytes),
                                    lay.gu_trits_row_bytes,
                                ),
                                std::slice::from_raw_parts(
                                    u_rat.add(r * lay.gu_ratio_row_bytes),
                                    lay.gu_ratio_row_bytes,
                                ),
                                std::slice::from_raw_parts(
                                    u_sc.add(r * lay.gu_scale_row_elems),
                                    lay.gu_scale_row_elems,
                                ),
                                &job.step_lut,
                                h,
                            );
                            // Round through BF16 exactly like GPU `mid_out`!
                            *slot = bf16_to_f32(f32_to_bf16_rn(silu(gv) * uv));
                        }
                    }
                }
                Phase::Down => {
                    let mr = unsafe {
                        std::slice::from_raw_parts(
                            (job.mid_rot_ptr as *const f32).add(s * i),
                            i,
                        )
                    };
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (job.out_ptr as *mut f32).add(sd.out_row_idx * h),
                            h,
                        )
                    };
                    unsafe {
                        let d_tr = base.add(lay.down_trits);
                        let d_rat = base.add(lay.down_ratio);
                        let d_sc = base.add(lay.down_scale) as *const u16;
                        for (r, slot) in dst.iter_mut().enumerate().take(row1).skip(row0) {
                            let v = dot_ternary_row(
                                mr,
                                std::slice::from_raw_parts(
                                    d_tr.add(r * lay.dn_trits_row_bytes),
                                    lay.dn_trits_row_bytes,
                                ),
                                std::slice::from_raw_parts(
                                    d_rat.add(r * lay.dn_ratio_row_bytes),
                                    lay.dn_ratio_row_bytes,
                                ),
                                std::slice::from_raw_parts(
                                    d_sc.add(r * lay.dn_scale_row_elems),
                                    lay.dn_scale_row_elems,
                                ),
                                &job.step_lut,
                                i,
                            );
                            *slot = v * sd.weight;
                        }
                    }
                }
            }
            u += row1 - row0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Qwen4Config;
    use std::time::Instant;

    fn make_synthetic_layout() -> Qwen4PupsExpertLayout {
        let h = 2048usize;
        let i = 512usize;
        let gu_tr_b = h.div_ceil(5).next_multiple_of(4);
        let gu_rat_b = h / 16;
        let gu_sc_e = h / 256;
        let dn_tr_b = i.div_ceil(5).next_multiple_of(8);
        let dn_rat_b = i / 16;
        let dn_sc_e = i / 256;
        let gate_trits = 0;
        let gate_ratio = gate_trits + i * gu_tr_b;
        let gate_scale = gate_ratio + i * gu_rat_b;
        let up_trits = gate_scale + i * gu_sc_e * 2;
        let up_ratio = up_trits + i * gu_tr_b;
        let up_scale = up_ratio + i * gu_rat_b;
        let down_trits = up_scale + i * gu_sc_e * 2;
        let down_ratio = down_trits + h * dn_tr_b;
        let down_scale = down_ratio + h * dn_rat_b;
        let total_bytes = (down_scale + h * dn_sc_e * 2).next_multiple_of(256);
        Qwen4PupsExpertLayout {
            gate_trits,
            gate_ratio,
            gate_scale,
            up_trits,
            up_ratio,
            up_scale,
            down_trits,
            down_ratio,
            down_scale,
            gu_trits_row_bytes: gu_tr_b,
            gu_ratio_row_bytes: gu_rat_b,
            gu_scale_row_elems: gu_sc_e,
            dn_trits_row_bytes: dn_tr_b,
            dn_ratio_row_bytes: dn_rat_b,
            dn_scale_row_elems: dn_sc_e,
            total_bytes,
            h_dim: h,
            i_dim: i,
        }
    }

    fn fill_synthetic_expert(buf: &mut [u8], lay: Qwen4PupsExpertLayout, seed: u32) {
        let mut st = seed.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_1234;
        let mut next = || -> u32 {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            st
        };
        for b in buf.iter_mut() {
            *b = ((next() >> 16) % 243) as u8;
        }
        let mut fill_scales = |off: usize, count: usize| {
            for k in 0..count {
                // small valid FP16: 0x2C00 (0.0625) or 0xAC00 (-0.0625) or 0x3000 (0.125)
                let v: u16 = match next() & 3 {
                    0 => 0x2C00,
                    1 => 0xAC00,
                    2 => 0x3000,
                    _ => 0xB000,
                };
                buf[off + k * 2..off + k * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
        };
        fill_scales(lay.gate_scale, lay.i_dim * lay.gu_scale_row_elems);
        fill_scales(lay.up_scale, lay.i_dim * lay.gu_scale_row_elems);
        fill_scales(lay.down_scale, lay.h_dim * lay.dn_scale_row_elems);
    }

    #[test]
    fn pups_cpu_matches_scalar_reference() {
        let lay = make_synthetic_layout();
        let mut e0 = vec![0u8; lay.total_bytes];
        let mut e1 = vec![0u8; lay.total_bytes];
        fill_synthetic_expert(&mut e0, lay, 1);
        fill_synthetic_expert(&mut e1, lay, 2);

        let mut step_lut = [1.0f32; 20];
        for nnz in 0..5 {
            let u = (nnz.max(1) as f32).sqrt();
            let lv = [-0.4f32, -0.1, 0.15, 0.45];
            for c in 0..4 {
                step_lut[nnz * 4 + c] = (1.0 + lv[c] / u).clamp(0.125, 2.0);
            }
        }
        let s2048: Vec<f32> = (0..2048).map(|k| if (k * 7) % 3 == 0 { -1.0 } else { 1.0 }).collect();
        let s512: Vec<f32> = (0..512).map(|k| if (k * 5) % 2 == 0 { -1.0 } else { 1.0 }).collect();

        let x_bf16: Vec<u16> = (0..2048)
            .map(|k| f32_to_bf16_rn((((k * 13) % 29) as f32 - 14.0) * 0.03))
            .collect();

        let mut pool = PupsCpuPool::new(2, 4, step_lut, s2048.clone(), s512.clone());
        let slots = [
            PupsCpuSlotDesc {
                rec_ptr: e0.as_ptr() as usize,
                tok_idx: 0,
                out_row_idx: 0,
                weight: 0.35,
            },
            PupsCpuSlotDesc {
                rec_ptr: e1.as_ptr() as usize,
                tok_idx: 0,
                out_row_idx: 1,
                weight: 0.65,
            },
        ];
        let mut out_pool = vec![0.0f32; 2 * lay.h_dim];
        pool.eval_cold_experts_f32(&x_bf16, 1, lay, &slots, &mut out_pool);

        // Scalar reference
        let mut x_rot = vec![0.0f32; lay.h_dim];
        fwht512_sign_cpu(&x_bf16, &s2048, &mut x_rot);
        let mut max_diff = 0.0f32;
        for (si, (rec, wt)) in [(&e0, 0.35f32), (&e1, 0.65f32)].into_iter().enumerate() {
            let mut mid_bf16 = vec![0u16; lay.i_dim];
            for r in 0..lay.i_dim {
                let gv = dot_ternary_row_scalar(
                    &x_rot,
                    &rec[lay.gate_trits + r * lay.gu_trits_row_bytes
                        ..lay.gate_trits + (r + 1) * lay.gu_trits_row_bytes],
                    &rec[lay.gate_ratio + r * lay.gu_ratio_row_bytes
                        ..lay.gate_ratio + (r + 1) * lay.gu_ratio_row_bytes],
                    unsafe {
                        std::slice::from_raw_parts(
                            rec[lay.gate_scale..].as_ptr().cast::<u16>().add(r * lay.gu_scale_row_elems),
                            lay.gu_scale_row_elems,
                        )
                    },
                    &step_lut,
                    lay.h_dim,
                );
                let uv = dot_ternary_row_scalar(
                    &x_rot,
                    &rec[lay.up_trits + r * lay.gu_trits_row_bytes
                        ..lay.up_trits + (r + 1) * lay.gu_trits_row_bytes],
                    &rec[lay.up_ratio + r * lay.gu_ratio_row_bytes
                        ..lay.up_ratio + (r + 1) * lay.gu_ratio_row_bytes],
                    unsafe {
                        std::slice::from_raw_parts(
                            rec[lay.up_scale..].as_ptr().cast::<u16>().add(r * lay.gu_scale_row_elems),
                            lay.gu_scale_row_elems,
                        )
                    },
                    &step_lut,
                    lay.h_dim,
                );
                mid_bf16[r] = f32_to_bf16_rn(silu(gv) * uv);
            }
            let mut mid_rot = vec![0.0f32; lay.i_dim];
            fwht512_sign_cpu(&mid_bf16, &s512, &mut mid_rot);
            for r in 0..lay.h_dim {
                let v = dot_ternary_row_scalar(
                    &mid_rot,
                    &rec[lay.down_trits + r * lay.dn_trits_row_bytes
                        ..lay.down_trits + (r + 1) * lay.dn_trits_row_bytes],
                    &rec[lay.down_ratio + r * lay.dn_ratio_row_bytes
                        ..lay.down_ratio + (r + 1) * lay.dn_ratio_row_bytes],
                    unsafe {
                        std::slice::from_raw_parts(
                            rec[lay.down_scale..].as_ptr().cast::<u16>().add(r * lay.dn_scale_row_elems),
                            lay.dn_scale_row_elems,
                        )
                    },
                    &step_lut,
                    lay.i_dim,
                ) * wt;
                max_diff = max_diff.max((out_pool[si * lay.h_dim + r] - v).abs());
            }
        }
        eprintln!("pups_cpu max_diff={max_diff:.6e}");
        assert!(max_diff < 1e-4, "pups_cpu mismatch: {max_diff}");
    }

    #[test]
    #[ignore]
    fn bench_pups_cpu_offline() {
        let model_dir = std::path::Path::new("/home/ilyaas/models/Pack-of-Pups");
        let lay = if model_dir.join("config.json").exists() {
            let cfg = Qwen4Config::load(model_dir).unwrap();
            Qwen4PupsExpertLayout::for_config(&cfg)
        } else {
            make_synthetic_layout()
        };
        let n_slabs = 48usize;
        let mut slabs = vec![0u8; n_slabs * lay.total_bytes];
        for s in 0..n_slabs {
            fill_synthetic_expert(
                &mut slabs[s * lay.total_bytes..(s + 1) * lay.total_bytes],
                lay,
                (s + 1) as u32,
            );
        }
        let mut step_lut = [1.0f32; 20];
        for nnz in 0..5 {
            let u = (nnz.max(1) as f32).sqrt();
            let lv = [-0.4f32, -0.1, 0.15, 0.45];
            for c in 0..4 {
                step_lut[nnz * 4 + c] = (1.0 + lv[c] / u).clamp(0.125, 2.0);
            }
        }
        let s2048 = vec![1.0f32; lay.h_dim];
        let s512 = vec![1.0f32; lay.i_dim];
        let x_bf16 = vec![f32_to_bf16_rn(0.125); lay.h_dim];
        let mut pool = PupsCpuPool::new(1, 8, step_lut, s2048, s512);
        let mut out = vec![0.0f32; 8 * lay.h_dim];
        for &k in &[1usize, 2, 4, 8] {
            let iters = 64usize;
            let mut best_us = f64::INFINITY;
            for _ in 0..3 {
                let t0 = Instant::now();
                for it in 0..iters {
                    let mut slots = [PupsCpuSlotDesc {
                        rec_ptr: 0,
                        tok_idx: 0,
                        out_row_idx: 0,
                        weight: 0.125,
                    }; 8];
                    for (j, slot) in slots.iter_mut().enumerate().take(k) {
                        let s = (it * k + j) % n_slabs;
                        slot.rec_ptr = unsafe { slabs.as_ptr().add(s * lay.total_bytes) } as usize;
                        slot.out_row_idx = j;
                    }
                    pool.eval_cold_experts_f32(&x_bf16, 1, lay, &slots[..k], &mut out);
                }
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                if us < best_us {
                    best_us = us;
                }
            }
            let mb = (k * lay.total_bytes) as f64 / 1e6;
            let gbs = (k * lay.total_bytes) as f64 / (best_us * 1e3);
            eprintln!(
                "COLD_PUPS_CPU [threads={}, k={k}, {:.2}MB]: {:.1} us/call ({:.1} us/exp) | {:.1} GB/s",
                pool.num_threads(),
                mb,
                best_us,
                best_us / k as f64,
                gbs
            );
        }
    }
}
