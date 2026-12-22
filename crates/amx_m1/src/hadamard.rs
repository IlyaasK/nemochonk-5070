//! Exact `prism.hadamard` blockwise normalized Sylvester Walsh-Hadamard transform (`H_1024`).
//!
//! Matches `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` specification bit-for-bit:
//! - Block size `B = 1024 = 2^10`, normalization factor `1 / sqrt(1024) = 1 / 32 = 0.03125f` (exact power of 2).
//! - Forward projection (`weight_names`): `x_rot = H_1024(signs_K * x)` (**signs first, FWHT second**).
//! - Inverse embedding (`token_embd.weight`): `h = signs_5120 * H_1024(z)` (**FWHT first, signs second**).
//! - GDN `ssm_out.weight` (`gdn_v_grouped = true`): permute tiled `[hd=128, nk=16, rep=3]` ->
//!   grouped `[hd=128, rep=3, nk=16]` before applying `signs_6144` and `H_1024`.

/// Hadamard block size for `prism.hadamard` v1.
pub const HADAMARD_BLOCK: usize = 1024;
/// Exact `1 / sqrt(1024) = 1 / 32`.
pub const HADAMARD_INV_SQRT_1024: f32 = 0.03125f32;

/// In-place normalized Sylvester Walsh-Hadamard transform on a contiguous 1024-element `f32` block.
#[inline]
pub fn fwht_1024_inplace(block: &mut [f32]) {
    debug_assert_eq!(block.len(), HADAMARD_BLOCK);

    // Stage 1: stride 1
    let mut i = 0;
    while i < HADAMARD_BLOCK {
        let a = block[i];
        let b = block[i + 1];
        block[i] = a + b;
        block[i + 1] = a - b;
        let c = block[i + 2];
        let d = block[i + 3];
        block[i + 2] = c + d;
        block[i + 3] = c - d;
        i += 4;
    }

    // Stage 2: stride 2
    let mut i = 0;
    while i < HADAMARD_BLOCK {
        let a0 = block[i];
        let a1 = block[i + 1];
        let b0 = block[i + 2];
        let b1 = block[i + 3];
        block[i] = a0 + b0;
        block[i + 1] = a1 + b1;
        block[i + 2] = a0 - b0;
        block[i + 3] = a1 - b1;
        i += 4;
    }

    // Stages 3..10: stride = 4, 8, 16, 32, 64, 128, 256, 512 (auto-vectorizes to NEON/AVX f32x4!)
    let mut h = 4usize;
    while h < HADAMARD_BLOCK {
        let step = h * 2;
        let mut base = 0usize;
        while base < HADAMARD_BLOCK {
            let (left, right) = block[base..base + step].split_at_mut(h);
            for j in 0..h {
                let u = left[j];
                let v = right[j];
                left[j] = u + v;
                right[j] = u - v;
            }
            base += step;
        }
        h = step;
    }

    // Exact power-of-two normalization: * 0.03125f (exact exponent decrement by 5, zero rounding error!)
    for x in block.iter_mut() {
        *x *= HADAMARD_INV_SQRT_1024;
    }
}

/// Forward `prism.hadamard` rotation on a vector of length `K` (`K % 1024 == 0`):
/// `out[i] = H_1024(signs[i] * x[i])` (signs first, FWHT second).
pub fn hadamard_forward_1024(x: &[f32], signs: &[i32], out: &mut [f32]) {
    let k = x.len();
    assert!(k.is_multiple_of(HADAMARD_BLOCK));
    assert_eq!(signs.len(), k);
    assert_eq!(out.len(), k);

    for i in 0..k {
        out[i] = x[i] * (signs[i] as f32);
    }
    for chunk in out.as_chunks_mut::<HADAMARD_BLOCK>().0 {
        fwht_1024_inplace(chunk);
    }
}

/// Inverse `prism.hadamard` rotation (used for `token_embd.weight`):
/// `out[i] = signs[i] * H_1024(z)[i]` (FWHT first, signs second).
pub fn hadamard_inverse_1024(z: &[f32], signs: &[i32], out: &mut [f32]) {
    let k = z.len();
    assert!(k.is_multiple_of(HADAMARD_BLOCK));
    assert_eq!(signs.len(), k);
    assert_eq!(out.len(), k);

    out.copy_from_slice(z);
    for chunk in out.as_chunks_mut::<HADAMARD_BLOCK>().0 {
        fwht_1024_inplace(chunk);
    }
    for i in 0..k {
        out[i] *= signs[i] as f32;
    }
}

/// Permute GDN `v` output (`6144` = `48 x 128`) from tiled `[rep=3, nk=16, hd=128]` to
/// grouped `[nk=16, rep=3, hd=128]` before `signs_6144` + `H_1024` for `blk.{il}.ssm_out.weight`.
pub fn gdn_v_perm_tiled_to_grouped(v_tiled: &[f32], v_grouped: &mut [f32]) {
    const NK: usize = 16;
    const REP: usize = 3;
    const HD: usize = 128;
    assert_eq!(v_tiled.len(), NK * REP * HD);
    assert_eq!(v_grouped.len(), NK * REP * HD);

    for k in 0..NK {
        for r in 0..REP {
            let src_off = (r * NK + k) * HD;
            let dst_off = (k * REP + r) * HD;
            v_grouped[dst_off..dst_off + HD].copy_from_slice(&v_tiled[src_off..src_off + HD]);
        }
    }
}
