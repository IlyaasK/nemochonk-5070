//! Fast IEEE-754 binary16 (`u16`) <-> binary32 (`f32`) conversion helpers.
//!
//! Uses AArch64 NEON FP16 hardware instructions when compiled with `fp16` or falls back
//! to branchless IEEE-754 bit conversion on all targets (including x86_64).

/// Convert an IEEE-754 binary16 bit pattern (`u16`) to `f32`.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalized f32
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        // Inf or NaN
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// Convert an `f32` to IEEE-754 binary16 bit pattern (`u16`) with round-to-nearest-even.
#[inline(always)]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf / NaN
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // overflow -> Inf
    }
    if unbiased < -24 {
        return sign; // underflow -> 0
    }
    if unbiased < -14 {
        // Subnormal f16
        let shift = (-14 - unbiased) as u32;
        let full_mant = 0x0080_0000 | mant;
        let rshift = 13 + shift;
        let half_bit = 1u32 << (rshift - 1);
        let rem = full_mant & ((1u32 << rshift) - 1);
        let mut res = full_mant >> rshift;
        if rem > half_bit || (rem == half_bit && (res & 1) != 0) {
            res += 1;
        }
        return sign | (res as u16);
    }

    // Normal f16, round-to-nearest-even
    let f16_exp = (unbiased + 15) as u32;
    let round_bit = 0x1000u32;
    let rem = mant & 0x1FFF;
    let mut f16_mant = mant >> 13;
    if rem > round_bit || (rem == round_bit && (f16_mant & 1) != 0) {
        f16_mant += 1;
        if f16_mant == 0x0400 {
            let new_exp = f16_exp + 1;
            if new_exp >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((new_exp as u16) << 10);
        }
    }
    sign | ((f16_exp as u16) << 10) | (f16_mant as u16)
}

/// Bulk convert `f32` slice -> `u16` (IEEE FP16) slice.
/// Uses AArch64 NEON `fcvtn` when running on aarch64.
#[inline]
pub fn f32_slice_to_f16(src: &[f32], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: All Apple Silicon AArch64 cores have NEON + FPHP (`fcvtn`).
        unsafe { f32_slice_to_f16_neon(src, dst) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = f32_to_f16(s);
        }
    }
}

/// Bulk convert `u16` (IEEE FP16) slice -> `f32` slice.
#[inline]
pub fn f16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: All Apple Silicon AArch64 cores have NEON + FPHP (`fcvtl`).
        unsafe { f16_slice_to_f32_neon(src, dst) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = f16_to_f32(s);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn f32_slice_to_f16_neon(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    let mut i = 0usize;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    while i + 8 <= n {
        core::arch::asm!(
            "ldp q0, q1, [{s}]",
            "fcvtn v2.4h, v0.4s",
            "fcvtn2 v2.8h, v1.4s",
            "str q2, [{d}]",
            s = in(reg) sp.add(i),
            d = in(reg) dp.add(i),
            out("v0") _,
            out("v1") _,
            out("v2") _,
            options(nostack),
        );
        i += 8;
    }
    while i < n {
        *dp.add(i) = f32_to_f16(*sp.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn f16_slice_to_f32_neon(src: &[u16], dst: &mut [f32]) {
    let n = src.len();
    let mut i = 0usize;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    while i + 8 <= n {
        core::arch::asm!(
            "ldr q0, [{s}]",
            "fcvtl v1.4s, v0.4h",
            "fcvtl2 v2.4s, v0.8h",
            "stp q1, q2, [{d}]",
            s = in(reg) sp.add(i),
            d = in(reg) dp.add(i),
            out("v0") _,
            out("v1") _,
            out("v2") _,
            options(nostack),
        );
        i += 8;
    }
    while i < n {
        *dp.add(i) = f16_to_f32(*sp.add(i));
        i += 1;
    }
}
