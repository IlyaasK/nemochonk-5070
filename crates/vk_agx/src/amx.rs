#![allow(clippy::missing_safety_doc)]

//! Apple M1 AMX coprocessor (`corsix/amx` `.word` encodings) + NEON FP32/FP16 helpers.
//!
//! On Apple M1 Pro running Linux 7.3+ (Aurora kernel with `apple_amx`), user-space threads
//! on Firestorm P-cores and Icestorm E-cores can execute AMX instructions directly via
//! reserved ARM64 encoding space (`0x00201000 | (op << 5) | reg_or_imm`).
//!
//! Register file per AMX unit (shared per CPU cluster — 2 P-clusters on M1 Pro):
//! - X: 8 registers × 64 bytes (32 × FP16 or 16 × FP32 each)
//! - Y: 8 registers × 64 bytes (32 × FP16 or 16 × FP32 each)
//! - Z: 64 rows × 64 bytes (4 KiB total):
//!   - FP32 outer product: 16×16 matrix stored in Z rows `0, 4, 8, ..., 60` (or interleaved 4 lanes)
//!   - FP16 outer product: 32×32 matrix stored in Z rows `0, 2, 4, ..., 62` (or 2 interleaved tiles)

#[cfg(target_arch = "aarch64")]
use core::arch::asm;

/// Enable AMX state on the current thread (clears X, Y, Z to 0).
/// Must be paired with `amx_clr()` before returning to callers that assume AMX is idle.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_set() {
    // 3 NOPs + AMX_NOP_OP_IMM5(17, 0) = 0x00201220
    asm!(
        "nop",
        "nop",
        "nop",
        ".word 0x00201220",
        options(nostack, preserves_flags)
    );
}

/// Disable / release AMX state on the current thread.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_clr() {
    // AMX_NOP_OP_IMM5(17, 1) = 0x00201221
    asm!(
        "nop",
        "nop",
        "nop",
        ".word 0x00201221",
        options(nostack, preserves_flags)
    );
}

/// Load 64 bytes from `ptr` into AMX X register `reg` (0..7).
/// If `pair` is true, loads 128 bytes into `reg` and `reg+1`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_ldx(ptr: *const u8, reg: u64, pair: bool) {
    let gpr = (ptr as u64 & 0x00ff_ffff_ffff_ffff) | ((reg & 7) << 56) | ((pair as u64) << 62);
    // AMX_OP_GPR(0, x0) = 0x00201000
    asm!(
        ".word 0x00201000",
        in("x0") gpr,
        options(nostack, preserves_flags)
    );
}

/// Load 64 bytes from `ptr` into AMX Y register `reg` (0..7).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_ldy(ptr: *const u8, reg: u64, pair: bool) {
    let gpr = (ptr as u64 & 0x00ff_ffff_ffff_ffff) | ((reg & 7) << 56) | ((pair as u64) << 62);
    // AMX_OP_GPR(1, x0) = 0x00201020
    asm!(
        ".word 0x00201020",
        in("x0") gpr,
        options(nostack, preserves_flags)
    );
}

/// Store 64 bytes from AMX Z row `row` (0..63) to `ptr`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_stz(ptr: *mut u8, row: u64, pair: bool) {
    let gpr = (ptr as u64 & 0x00ff_ffff_ffff_ffff) | ((row & 63) << 56) | ((pair as u64) << 62);
    // AMX_OP_GPR(5, x0) = 0x002010a0
    asm!(
        ".word 0x002010a0",
        in("x0") gpr,
        options(nostack, preserves_flags)
    );
}

/// Load 64 bytes from `ptr` into AMX Z row `row` (0..63).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_ldz(ptr: *const u8, row: u64, pair: bool) {
    let gpr = (ptr as u64 & 0x00ff_ffff_ffff_ffff) | ((row & 63) << 56) | ((pair as u64) << 62);
    // AMX_OP_GPR(4, x0) = 0x00201080
    asm!(
        ".word 0x00201080",
        in("x0") gpr,
        options(nostack, preserves_flags)
    );
}

/// AMX FMA32 outer product: `Z[z_row + 4*i][j] += Y[y_off + i] * X[x_off + j]` (16×16 FP32).
/// `x_byte_off` and `y_byte_off` are byte offsets into X/Y register files (0..511, multiple of 64 for aligned regs).
/// `z_lane` selects which of the 4 interleaved 16×16 FP32 tiles in Z (0..3).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_fma32_mat(x_byte_off: u64, y_byte_off: u64, z_lane: u64, skip_z: bool) {
    let operand: u64 = (y_byte_off & 0x1ff)
        | ((x_byte_off & 0x1ff) << 10)
        | ((z_lane & 3) << 20)
        | ((skip_z as u64) << 27);
    // AMX_OP_GPR(12, x0) = 0x00201180
    asm!(
        ".word 0x00201180",
        in("x0") operand,
        options(nostack, preserves_flags)
    );
}

/// AMX FMA16 outer product: `Z[z_lane + 2*i][j] += Y[y_off + i] * X[x_off + j]` (32×32 FP16).
/// `z_lane` selects 0 or 1 (two 32×32 FP16 matrices fit in Z).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_fma16_mat(x_byte_off: u64, y_byte_off: u64, z_lane: u64, skip_z: bool) {
    let operand: u64 = (y_byte_off & 0x1ff)
        | ((x_byte_off & 0x1ff) << 10)
        | ((z_lane & 1) << 20)
        | ((skip_z as u64) << 27);
    // AMX_OP_GPR(15, x0) = 0x002011e0
    asm!(
        ".word 0x002011e0",
        in("x0") operand,
        options(nostack, preserves_flags)
    );
}

/// Exact 16×16×K FP32 GEMM microkernel using Apple AMX on aarch64 (scalar fallback on x86_64).
/// `a` is `[16, k]` stored column-major (`a_col[p][0..16]` = 16 f32s for step `p`),
/// `b` is `[k, 16]` stored row-major (`b_row[p][0..16]` = 16 f32s for step `p`),
/// `c` is `[16, 16]` row-major output (`c[i*16 + j] += sum_p a_col[p*16 + i] * b_row[p*16 + j]`).
pub fn gemm_16x16_f32_amx(a_col: &[f32], b_row: &[f32], c: &mut [f32; 256], k: usize) {
    assert!(a_col.len() >= 16 * k);
    assert!(b_row.len() >= 16 * k);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        amx_set();
        // Load initial C into Z rows 0, 4, 8, ..., 60
        for r in 0..16usize {
            amx_ldz(c.as_ptr().add(r * 16) as *const u8, (r * 4) as u64, false);
        }
        for p in 0..k {
            amx_ldy(a_col.as_ptr().add(p * 16) as *const u8, 0, false);
            amx_ldx(b_row.as_ptr().add(p * 16) as *const u8, 0, false);
            amx_fma32_mat(0, 0, 0, false);
        }
        for r in 0..16usize {
            amx_stz(c.as_mut_ptr().add(r * 16) as *mut u8, (r * 4) as u64, false);
        }
        amx_clr();
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for p in 0..k {
            for i in 0..16 {
                let av = a_col[p * 16 + i];
                for j in 0..16 {
                    c[i * 16 + j] += av * b_row[p * 16 + j];
                }
            }
        }
    }
}

/// Probe whether AMX works on this host by verifying a 16×16×4 FP32 matmul against scalar FP32.
pub fn verify_amx_self_test() -> Result<f32, String> {
    let k = 4usize;
    let mut a_col = vec![0.0f32; 16 * k];
    let mut b_row = vec![0.0f32; 16 * k];
    for p in 0..k {
        for i in 0..16 {
            a_col[p * 16 + i] = ((i + 1) as f32) * 0.25 + (p as f32) * 0.1;
            b_row[p * 16 + i] = ((i as f32) - 7.5) * 0.125 + (p as f32) * 0.05;
        }
    }
    let mut c_amx = [0.0f32; 256];
    gemm_16x16_f32_amx(&a_col, &b_row, &mut c_amx, k);

    let mut c_ref = [0.0f32; 256];
    for p in 0..k {
        for i in 0..16 {
            for j in 0..16 {
                c_ref[i * 16 + j] += a_col[p * 16 + i] * b_row[p * 16 + j];
            }
        }
    }
    let mut max_err = 0.0f32;
    for idx in 0..256 {
        let e = (c_amx[idx] - c_ref[idx]).abs();
        if e > max_err {
            max_err = e;
        }
    }
    if max_err < 1e-4 {
        Ok(max_err)
    } else {
        Err(format!("AMX self-test mismatch: max_err={max_err}"))
    }
}
