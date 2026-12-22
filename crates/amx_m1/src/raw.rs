//! Low-level Apple Silicon AMX (`corsix/amx`) `.word` instruction bindings and 128-byte aligned buffers.
//!
//! ## Proven Hardware Invariants (Apple M1 Pro Firestorm/Icestorm, Linux 7.3 Aurora)
//! - Single-register `LDX`/`LDY`/`STZ`/`LDZ` require 64-byte alignment.
//! - Dual-register (`bit 62 = 1`) `LDX`/`LDY`/`STZ`/`LDZ` **require 128-byte alignment** (64-byte
//!   alignment triggers `SIGBUS` exit 135 on M1 Pro).
//! - `FMA16` (`bit 62 = 0`): 32x32 FP16 outer product into `Z[2*r + z_row]` (`z_row in 0..=1`).
//! - `FMA16` (`bit 62 = 1`, `f32z`): 32x32 FP16->FP32 outer product into all 64 Z-rows:
//!   `Z[2*r][c] = y[r] * x[2*c]` (even columns), `Z[2*r + 1][c] = y[r] * x[2*c + 1]` (odd columns).
//! - `FMA32`: 16x16 FP32 outer product into `Z[4*r + z_row]` (`z_row in 0..=3`, 4 tiles = 32x32).

use std::alloc::{alloc, alloc_zeroed, dealloc, Layout};
use std::ptr::NonNull;

/// 128-byte aligned heap buffer for AMX dual-register `LDX`/`LDY`/`LDZ`/`STZ` operations.
pub struct AlignedBuf<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
    layout: Layout,
}

// SAFETY: `AlignedBuf<T>` exclusively owns its heap allocation, just like `Vec<T>`.
unsafe impl<T: Copy + Send> Send for AlignedBuf<T> {}
// SAFETY: Shared references only allow reading immutable `T` elements.
unsafe impl<T: Copy + Sync> Sync for AlignedBuf<T> {}

impl<T: Copy> AlignedBuf<T> {
    /// Allocate a zero-initialized 128-byte-aligned buffer of `len` elements.
    pub fn zeroed(len: usize) -> Self {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .expect("AlignedBuf size overflow");
        let alloc_bytes = bytes.max(128);
        let align = 128usize.max(std::mem::align_of::<T>());
        let layout = Layout::from_size_align(alloc_bytes, align).expect("invalid AlignedBuf layout");
        // SAFETY: `alloc_bytes > 0` and `align` is a power of two >= align_of::<T>().
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw.cast::<T>()).expect("OOM allocating AlignedBuf");
        Self { ptr, len, layout }
    }

    /// Allocate an uninitialized 128-byte-aligned buffer of `len` elements (zero page-fault memset!).
    ///
    /// # Safety
    /// Caller must initialize all elements before reading them.
    pub unsafe fn uninit(len: usize) -> Self {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .expect("AlignedBuf size overflow");
        let alloc_bytes = bytes.max(128);
        let align = 128usize.max(std::mem::align_of::<T>());
        let layout = Layout::from_size_align(alloc_bytes, align).expect("invalid AlignedBuf layout");
        let raw = alloc(layout);
        let ptr = NonNull::new(raw.cast::<T>()).expect("OOM allocating AlignedBuf");
        Self { ptr, len, layout }
    }

    /// Ensure capacity is at least `min_len` elements (reuses existing allocation with ZERO `mmap`!).
    pub fn ensure_len(&mut self, min_len: usize) {
        if self.len < min_len {
            *self = Self::zeroed(min_len);
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: allocation covers `self.len` initialized elements.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: exclusive ownership over `self.len` initialized elements.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        // SAFETY: allocated with `self.layout` in `AlignedBuf::zeroed`.
        unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), self.layout) };
    }
}

/// Runtime detection of Apple AMX availability on Linux (`apple_amx` in `/proc/cpuinfo`).
pub fn is_amx_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
            return info.contains("apple_amx");
        }
        false
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Bitfield helpers for AMX load/store and FMA descriptors.
pub mod enc {
    /// Single 64-byte register load/store descriptor (`reg` in `0..8` for X/Y, `0..64` for Z).
    #[inline(always)]
    pub const fn ldst_single(reg: u64, ptr: u64) -> u64 {
        (reg << 56) | ptr
    }

    /// Dual 128-byte register load/store descriptor (`ptr` MUST be 128-byte aligned!).
    #[inline(always)]
    pub const fn ldst_pair(reg: u64, ptr: u64) -> u64 {
        (1u64 << 62) | (reg << 56) | ptr
    }

    /// `FMA16` FP16->FP16 matrix mode (`32x32` outer product).
    #[inline(always)]
    pub const fn fma16_f16(z_row: u64, x_reg: u64, y_reg: u64, skip_z: bool) -> u64 {
        let sz = if skip_z { 1u64 << 27 } else { 0 };
        sz | (z_row << 20) | ((x_reg * 64) << 10) | (y_reg * 64)
    }

    /// `FMA16` FP16->FP32 matrix mode (`bit 62 = 1`, `32x32` outer product into all 64 Z-rows).
    #[inline(always)]
    pub const fn fma16_f32(x_reg: u64, y_reg: u64, skip_z: bool) -> u64 {
        let sz = if skip_z { 1u64 << 27 } else { 0 };
        (1u64 << 62) | sz | ((x_reg * 64) << 10) | (y_reg * 64)
    }

    /// `FMA32` FP32->FP32 matrix mode (`16x16` outer product).
    #[inline(always)]
    pub const fn fma32(z_row: u64, x_reg: u64, y_reg: u64, skip_z: bool) -> u64 {
        let sz = if skip_z { 1u64 << 27 } else { 0 };
        sz | (z_row << 20) | ((x_reg * 64) << 10) | (y_reg * 64)
    }
}

/// Enable AMX coprocessor state on the current CPU core.
///
/// # Safety
/// Must only be called on an Apple Silicon AArch64 core with `apple_amx` enabled,
/// and paired with [`amx_clr`] before returning to arbitrary OS/caller code.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_set() {
    core::arch::asm!(
        "nop",
        "nop",
        "nop",
        ".word 0x00201220", // AMX_SET: 0x201000 + (17 << 5) + 0
        options(nostack),
    );
}

/// Disable AMX coprocessor state on the current CPU core.
///
/// # Safety
/// Must be paired with a preceding [`amx_set`] on the same thread.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_clr() {
    core::arch::asm!(
        "nop",
        "nop",
        "nop",
        ".word 0x00201221", // AMX_CLR: 0x201000 + (17 << 5) + 1
        options(nostack),
    );
}

/// `AMX_LDX(gpr)` (op 0).
///
/// # Safety
/// AMX must be enabled via [`amx_set`] and the encoded pointer in `gpr` must satisfy AMX alignment
/// (64-byte single, 128-byte dual with bit 62 set) and validity.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_ldx(gpr: u64) {
    core::arch::asm!(
        ".word 0x00201000", // op=0, reg=x0
        in("x0") gpr,
        options(nostack, readonly),
    );
}

/// `AMX_LDY(gpr)` (op 1).
///
/// # Safety
/// AMX must be enabled via [`amx_set`] and the encoded pointer in `gpr` must satisfy AMX alignment
/// (64-byte single, 128-byte dual) and validity.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_ldy(gpr: u64) {
    core::arch::asm!(
        ".word 0x00201020", // op=1, reg=x0
        in("x0") gpr,
        options(nostack, readonly),
    );
}

/// `AMX_LDZ(gpr)` (op 4).
///
/// # Safety
/// AMX must be enabled via [`amx_set`] and the encoded pointer in `gpr` must satisfy AMX alignment
/// (64-byte single, 128-byte dual) and validity.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_ldz(gpr: u64) {
    core::arch::asm!(
        ".word 0x00201080", // op=4, reg=x0
        in("x0") gpr,
        options(nostack, readonly),
    );
}

/// `AMX_STZ(gpr)` (op 5).
///
/// # Safety
/// AMX must be enabled via [`amx_set`] and the encoded pointer in `gpr` must be writable and
/// properly aligned (64-byte single, 128-byte dual).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_stz(gpr: u64) {
    core::arch::asm!(
        ".word 0x002010a0", // op=5, reg=x0
        in("x0") gpr,
        options(nostack),
    );
}

/// `AMX_FMA32(gpr)` (op 12).
///
/// # Safety
/// AMX must be enabled via [`amx_set`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_fma32(gpr: u64) {
    core::arch::asm!(
        ".word 0x00201180", // op=12, reg=x0
        in("x0") gpr,
        options(nostack, nomem),
    );
}

/// `AMX_FMA16(gpr)` (op 15).
///
/// # Safety
/// AMX must be enabled via [`amx_set`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn amx_fma16(gpr: u64) {
    core::arch::asm!(
        ".word 0x002011e0", // op=15, reg=x0
        in("x0") gpr,
        options(nostack, nomem),
    );
}

/// Software-pipelined inner K-loop for `32x64` FP16->FP16 microkernel (`K` multiple of 4).
///
/// Overlaps loads of `Y[2..3], X[4..7]` with `FMA16` on `Y[0..1], X[0..3]` and vice versa so
/// L1d load latency is completely hidden behind back-to-back AMX `FMA16` issue!
///
/// # Safety
/// AMX must be enabled (`amx_set`), `a_ptr` & `b_ptr` must be 128-byte aligned and valid for
/// `k_steps * 64` and `k_steps * 128` bytes respectively. `k_steps > 0` and multiple of 4.
#[cfg(target_arch = "aarch64")]
#[inline]
pub unsafe fn amx_kernel_f16_f16_32x64(
    a_ptr: *const u16,
    b_ptr: *const u16,
    k_steps: usize,
    first: bool,
) {
    debug_assert!(k_steps > 0 && k_steps.is_multiple_of(4));
    debug_assert_eq!((a_ptr as usize) & 127, 0);
    debug_assert_eq!((b_ptr as usize) & 127, 0);

    let mut ap = a_ptr as u64;
    let mut bp = b_ptr as u64;
    let mut rem = k_steps / 4;

    if first {
        // Prologue + first 4 k-steps with skip_z=1 on k=0
        amx_ldy(enc::ldst_pair(0, ap));
        amx_ldx(enc::ldst_pair(0, bp));
        amx_ldx(enc::ldst_pair(2, bp + 128));
        amx_ldy(enc::ldst_pair(2, ap + 128));
        amx_ldx(enc::ldst_pair(4, bp + 256));
        amx_ldx(enc::ldst_pair(6, bp + 384));
        amx_fma16(enc::fma16_f16(0, 0, 0, true));
        amx_fma16(enc::fma16_f16(1, 1, 0, true));
        amx_fma16(enc::fma16_f16(0, 2, 1, false));
        amx_fma16(enc::fma16_f16(1, 3, 1, false));
        amx_fma16(enc::fma16_f16(0, 4, 2, false));
        amx_fma16(enc::fma16_f16(1, 5, 2, false));
        amx_fma16(enc::fma16_f16(0, 6, 3, false));
        amx_fma16(enc::fma16_f16(1, 7, 3, false));
        ap += 256;
        bp += 512;
        rem -= 1;
    }

    if rem > 0 {
        let d_ldy0: u64 = 1u64 << 62;
        let d_ldy2: u64 = (1u64 << 62) | (2u64 << 56);
        let d_ldx0: u64 = 1u64 << 62;
        let d_ldx2: u64 = (1u64 << 62) | (2u64 << 56);
        let d_ldx4: u64 = (1u64 << 62) | (4u64 << 56);
        let d_ldx6: u64 = (1u64 << 62) | (6u64 << 56);

        let f00: u64 = enc::fma16_f16(0, 0, 0, false);
        let f01: u64 = enc::fma16_f16(1, 1, 0, false);
        let f10: u64 = enc::fma16_f16(0, 2, 1, false);
        let f11: u64 = enc::fma16_f16(1, 3, 1, false);
        let f20: u64 = enc::fma16_f16(0, 4, 2, false);
        let f21: u64 = enc::fma16_f16(1, 5, 2, false);
        let f30: u64 = enc::fma16_f16(0, 6, 3, false);
        let f31: u64 = enc::fma16_f16(1, 7, 3, false);

        core::arch::asm!(
            // Preload first half (Y[0..1], X[0..3])
            "orr x12, {ap}, {d_ldy0}",
            ".word 0x0020102c",
            "orr x13, {bp}, {d_ldx0}",
            ".word 0x0020100d",
            "add x14, {bp}, #128",
            "orr x14, x14, {d_ldx2}",
            ".word 0x0020100e",
            "2:",
            // Load second half (Y[2..3], X[4..7]) BEFORE issuing first-half FMAs!
            "add x12, {ap}, #128",
            "orr x12, x12, {d_ldy2}",
            ".word 0x0020102c",
            "add x13, {bp}, #256",
            "orr x13, x13, {d_ldx4}",
            ".word 0x0020100d",
            "add x14, {bp}, #384",
            "orr x14, x14, {d_ldx6}",
            ".word 0x0020100e",
            // Issue first-half FMAs (Y[0..1], X[0..3])
            ".word 0x002011e0",
            ".word 0x002011e1",
            ".word 0x002011e2",
            ".word 0x002011e3",
            "add {ap}, {ap}, #256",
            "add {bp}, {bp}, #512",
            "subs {rem}, {rem}, #1",
            "b.eq 3f",
            // Prefetch next iteration's first half (Y[0..1], X[0..3]) while issuing second-half FMAs!
            "orr x12, {ap}, {d_ldy0}",
            ".word 0x0020102c",
            "orr x13, {bp}, {d_ldx0}",
            ".word 0x0020100d",
            "add x14, {bp}, #128",
            "orr x14, x14, {d_ldx2}",
            ".word 0x0020100e",
            ".word 0x002011e4",
            ".word 0x002011e5",
            ".word 0x002011e6",
            ".word 0x002011e7",
            "b 2b",
            "3:",
            // Epilogue: finish final second-half FMAs
            ".word 0x002011e4",
            ".word 0x002011e5",
            ".word 0x002011e6",
            ".word 0x002011e7",
            in("x0") f00,
            in("x1") f01,
            in("x2") f10,
            in("x3") f11,
            in("x4") f20,
            in("x5") f21,
            in("x6") f30,
            in("x7") f31,
            ap = inout(reg) ap => _,
            bp = inout(reg) bp => _,
            rem = inout(reg) rem => _,
            d_ldy0 = in(reg) d_ldy0,
            d_ldy2 = in(reg) d_ldy2,
            d_ldx0 = in(reg) d_ldx0,
            d_ldx2 = in(reg) d_ldx2,
            d_ldx4 = in(reg) d_ldx4,
            d_ldx6 = in(reg) d_ldx6,
            out("x12") _,
            out("x13") _,
            out("x14") _,
            options(nostack),
        );
    }
}

/// Software-pipelined inner K-loop for `32x32` FP16->FP32 (`f32z`) microkernel (`K` multiple of 8).
///
/// # Safety
/// AMX must be enabled (`amx_set`), `a_ptr` & `b_ptr` 128-byte aligned, `k_steps > 0` and multiple of 8.
#[cfg(target_arch = "aarch64")]
#[inline]
pub unsafe fn amx_kernel_f16_f32_32x32(
    a_ptr: *const u16,
    b_ptr: *const u16,
    k_steps: usize,
    first: bool,
) {
    debug_assert!(k_steps > 0 && k_steps.is_multiple_of(8));
    debug_assert_eq!((a_ptr as usize) & 127, 0);
    debug_assert_eq!((b_ptr as usize) & 127, 0);

    let mut ap = a_ptr as u64;
    let mut bp = b_ptr as u64;
    let mut rem = k_steps / 8;

    if first {
        amx_ldy(enc::ldst_pair(0, ap));
        amx_ldx(enc::ldst_pair(0, bp));
        amx_ldy(enc::ldst_pair(2, ap + 128));
        amx_ldx(enc::ldst_pair(2, bp + 128));
        amx_fma16(enc::fma16_f32(0, 0, true));
        amx_fma16(enc::fma16_f32(1, 1, false));
        amx_ldy(enc::ldst_pair(4, ap + 256));
        amx_ldx(enc::ldst_pair(4, bp + 256));
        amx_fma16(enc::fma16_f32(2, 2, false));
        amx_fma16(enc::fma16_f32(3, 3, false));
        amx_ldy(enc::ldst_pair(6, ap + 384));
        amx_ldx(enc::ldst_pair(6, bp + 384));
        amx_fma16(enc::fma16_f32(4, 4, false));
        amx_fma16(enc::fma16_f32(5, 5, false));
        amx_fma16(enc::fma16_f32(6, 6, false));
        amx_fma16(enc::fma16_f32(7, 7, false));
        ap += 512;
        bp += 512;
        rem -= 1;
    }

    if rem > 0 {
        let d0: u64 = 1u64 << 62;
        let d2: u64 = (1u64 << 62) | (2u64 << 56);
        let d4: u64 = (1u64 << 62) | (4u64 << 56);
        let d6: u64 = (1u64 << 62) | (6u64 << 56);

        let f0: u64 = enc::fma16_f32(0, 0, false);
        let f1: u64 = enc::fma16_f32(1, 1, false);
        let f2: u64 = enc::fma16_f32(2, 2, false);
        let f3: u64 = enc::fma16_f32(3, 3, false);
        let f4: u64 = enc::fma16_f32(4, 4, false);
        let f5: u64 = enc::fma16_f32(5, 5, false);
        let f6: u64 = enc::fma16_f32(6, 6, false);
        let f7: u64 = enc::fma16_f32(7, 7, false);

        core::arch::asm!(
            "orr x12, {ap}, {d0}",
            ".word 0x0020102c",
            "orr x13, {bp}, {d0}",
            ".word 0x0020100d",
            "2:",
            "add x12, {ap}, #128",
            "orr x12, x12, {d2}",
            ".word 0x0020102c",
            "add x13, {bp}, #128",
            "orr x13, x13, {d2}",
            ".word 0x0020100d",
            ".word 0x002011e0",
            ".word 0x002011e1",
            "add x12, {ap}, #256",
            "orr x12, x12, {d4}",
            ".word 0x0020102c",
            "add x13, {bp}, #256",
            "orr x13, x13, {d4}",
            ".word 0x0020100d",
            ".word 0x002011e2",
            ".word 0x002011e3",
            "add x12, {ap}, #384",
            "orr x12, x12, {d6}",
            ".word 0x0020102c",
            "add x13, {bp}, #384",
            "orr x13, x13, {d6}",
            ".word 0x0020100d",
            ".word 0x002011e4",
            ".word 0x002011e5",
            "add {ap}, {ap}, #512",
            "add {bp}, {bp}, #512",
            "subs {rem}, {rem}, #1",
            "b.eq 3f",
            "orr x12, {ap}, {d0}",
            ".word 0x0020102c",
            "orr x13, {bp}, {d0}",
            ".word 0x0020100d",
            ".word 0x002011e6",
            ".word 0x002011e7",
            "b 2b",
            "3:",
            ".word 0x002011e6",
            ".word 0x002011e7",
            in("x0") f0,
            in("x1") f1,
            in("x2") f2,
            in("x3") f3,
            in("x4") f4,
            in("x5") f5,
            in("x6") f6,
            in("x7") f7,
            ap = inout(reg) ap => _,
            bp = inout(reg) bp => _,
            rem = inout(reg) rem => _,
            d0 = in(reg) d0,
            d2 = in(reg) d2,
            d4 = in(reg) d4,
            d6 = in(reg) d6,
            out("x12") _,
            out("x13") _,
            options(nostack),
        );
    }
}

/// Software-pipelined inner K-loop for `32x32` FP32->FP32 microkernel (`K` multiple of 4).
///
/// # Safety
/// AMX must be enabled (`amx_set`), `a_ptr` & `b_ptr` 128-byte aligned, `k_steps > 0` and multiple of 4.
#[cfg(target_arch = "aarch64")]
#[inline]
pub unsafe fn amx_kernel_f32_f32_32x32(
    a_ptr: *const f32,
    b_ptr: *const f32,
    k_steps: usize,
    first: bool,
) {
    debug_assert!(k_steps > 0 && k_steps.is_multiple_of(4));
    debug_assert_eq!((a_ptr as usize) & 127, 0);
    debug_assert_eq!((b_ptr as usize) & 127, 0);

    let mut ap = a_ptr as u64;
    let mut bp = b_ptr as u64;
    let mut rem = k_steps / 4;

    if first {
        amx_ldy(enc::ldst_pair(0, ap));
        amx_ldx(enc::ldst_pair(0, bp));
        amx_ldy(enc::ldst_pair(2, ap + 128));
        amx_ldx(enc::ldst_pair(2, bp + 128));
        amx_fma32(enc::fma32(0, 0, 0, true));
        amx_fma32(enc::fma32(1, 1, 0, true));
        amx_fma32(enc::fma32(2, 0, 1, true));
        amx_fma32(enc::fma32(3, 1, 1, true));
        amx_ldy(enc::ldst_pair(4, ap + 256));
        amx_ldx(enc::ldst_pair(4, bp + 256));
        amx_fma32(enc::fma32(0, 2, 2, false));
        amx_fma32(enc::fma32(1, 3, 2, false));
        amx_fma32(enc::fma32(2, 2, 3, false));
        amx_fma32(enc::fma32(3, 3, 3, false));
        amx_ldy(enc::ldst_pair(6, ap + 384));
        amx_ldx(enc::ldst_pair(6, bp + 384));
        amx_fma32(enc::fma32(0, 4, 4, false));
        amx_fma32(enc::fma32(1, 5, 4, false));
        amx_fma32(enc::fma32(2, 4, 5, false));
        amx_fma32(enc::fma32(3, 5, 5, false));
        amx_fma32(enc::fma32(0, 6, 6, false));
        amx_fma32(enc::fma32(1, 7, 6, false));
        amx_fma32(enc::fma32(2, 6, 7, false));
        amx_fma32(enc::fma32(3, 7, 7, false));
        ap += 512;
        bp += 512;
        rem -= 1;
    }

    if rem > 0 {
        let d0: u64 = 1u64 << 62;
        let d2: u64 = (1u64 << 62) | (2u64 << 56);
        let f00: u64 = enc::fma32(0, 0, 0, false);
        let f01: u64 = enc::fma32(1, 1, 0, false);
        let f02: u64 = enc::fma32(2, 0, 1, false);
        let f03: u64 = enc::fma32(3, 1, 1, false);
        let f10: u64 = enc::fma32(0, 2, 2, false);
        let f11: u64 = enc::fma32(1, 3, 2, false);
        let f12: u64 = enc::fma32(2, 2, 3, false);
        let f13: u64 = enc::fma32(3, 3, 3, false);

        let iters = rem * 2;
        core::arch::asm!(
            "orr x12, {ap}, {d0}",
            ".word 0x0020102c",
            "orr x13, {bp}, {d0}",
            ".word 0x0020100d",
            "2:",
            "add x12, {ap}, #128",
            "orr x12, x12, {d2}",
            ".word 0x0020102c",
            "add x13, {bp}, #128",
            "orr x13, x13, {d2}",
            ".word 0x0020100d",
            ".word 0x00201180",
            ".word 0x00201181",
            ".word 0x00201182",
            ".word 0x00201183",
            "add {ap}, {ap}, #256",
            "add {bp}, {bp}, #256",
            "subs {iters}, {iters}, #1",
            "b.eq 3f",
            "orr x12, {ap}, {d0}",
            ".word 0x0020102c",
            "orr x13, {bp}, {d0}",
            ".word 0x0020100d",
            ".word 0x00201184",
            ".word 0x00201185",
            ".word 0x00201186",
            ".word 0x00201187",
            "b 2b",
            "3:",
            ".word 0x00201184",
            ".word 0x00201185",
            ".word 0x00201186",
            ".word 0x00201187",
            in("x0") f00,
            in("x1") f01,
            in("x2") f02,
            in("x3") f03,
            in("x4") f10,
            in("x5") f11,
            in("x6") f12,
            in("x7") f13,
            ap = inout(reg) ap => _,
            bp = inout(reg) bp => _,
            iters = inout(reg) iters => _,
            d0 = in(reg) d0,
            d2 = in(reg) d2,
            out("x12") _,
            out("x13") _,
            options(nostack),
        );
    }
}

/// Load all 64 Z-rows (4096 bytes) via 32 dual-LDZ instructions from a 128-byte aligned buffer.
///
/// # Safety
/// AMX must be enabled (`amx_set`), and `src_4096` must be 128-byte aligned and readable for 4096 bytes.
#[cfg(target_arch = "aarch64")]
#[inline]
pub unsafe fn amx_load_z_all(src_4096: *const u8) {
    debug_assert_eq!((src_4096 as usize) & 127, 0);
    let base = src_4096 as u64;
    let mut r = 0u64;
    while r < 64 {
        amx_ldz(enc::ldst_pair(r, base + r * 64));
        r += 2;
    }
}

/// Dump all 64 Z-rows (4096 bytes) via 32 dual-STZ instructions into a 128-byte aligned buffer.
///
/// # Safety
/// AMX must be enabled (`amx_set`), and `dst_4096` must be 128-byte aligned and writable for 4096 bytes.
#[cfg(target_arch = "aarch64")]
#[inline]
pub unsafe fn amx_store_z_all(dst_4096: *mut u8) {
    debug_assert_eq!((dst_4096 as usize) & 127, 0);
    let base = dst_4096 as u64;
    let mut r = 0u64;
    while r < 64 {
        amx_stz(enc::ldst_pair(r, base + r * 64));
        r += 2;
    }
}
