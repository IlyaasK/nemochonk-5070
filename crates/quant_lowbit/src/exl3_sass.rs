//! Embedded SM120 (`sm_120a`) pure-SASS `cubit` EXL3 `mul1` K=5/K=6 dense kernels.
//!
//! Apache-2.0 licensed binaries & generator vendored under `sass/exl3_dense_k56/`
//! (adapted from `kacper-daftcode/vLLM-Moet` `gen_exl3_dense_k7.py`; see `LICENSE`/`NOTICE`).
//! All 6 cubins use `REG:64`, `STACK:0`, `LOCAL:0`, static shared memory (`smem = 0` at launch),
//! and `LDGSTS.E.BYPASS.128` (`L2::evict_first`).

use crate::exl3::Exl3Codebook;
use nemochonk_cuda::{Function, Module, Stream};
use nemochonk_kernels::{EResult, KernelArgs};

pub const EXL3_DENSE_K5_M8_K512_CUBIN: &[u8] =
    include_bytes!("../sass/exl3_dense_k56/exl3_dense_k5_m8_k512.cubin");
pub const EXL3_DENSE_K5_M8_K2048_CUBIN: &[u8] =
    include_bytes!("../sass/exl3_dense_k56/exl3_dense_k5_m8_k2048.cubin");
pub const EXL3_DENSE_K5_M16_K2048_CUBIN: &[u8] =
    include_bytes!("../sass/exl3_dense_k56/exl3_dense_k5_m16_k2048.cubin");
pub const EXL3_DENSE_K5_M8_K4096_CUBIN: &[u8] =
    include_bytes!("../sass/exl3_dense_k56/exl3_dense_k5_m8_k4096.cubin");
pub const EXL3_DENSE_K6_M8_K2048_CUBIN: &[u8] =
    include_bytes!("../sass/exl3_dense_k56/exl3_dense_k6_m8_k2048.cubin");
pub const EXL3_DENSE_K6_M16_K2048_CUBIN: &[u8] =
    include_bytes!("../sass/exl3_dense_k56/exl3_dense_k6_m16_k2048.cubin");

/// 32-byte per-CTA descriptor matching `exl3_dense_k{5,6}_m{8,16}_k{512,2048,4096}` ABI:
/// - `+0x00`: `tr_group_ptr` (`shard.trellis + local_group * 2 * TWORDS * 4`)
/// - `+0x08`: `a_ptr` (`[8, K]` FP16 row-major for `M=8`, or `[8, K/2, 2]` interleaved `half2` for `M=16`)
/// - `+0x10`: `c_group_ptr` (`c_out + local_group * 32 * 2`, FP16)
/// - `+0x18`: `slice_gb` (`(shard.n_dim / 16) * TWORDS * 4`)
/// - `+0x1c`: `out_stride` (`shard.out_stride_bytes`)
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DenseCtaDesc {
    pub tr_group_ptr: u64,
    pub a_ptr: u64,
    pub c_group_ptr: u64,
    pub slice_gb: u32,
    pub out_stride: u32,
}

const _: () = {
    assert!(std::mem::size_of::<DenseCtaDesc>() == 32);
    assert!(std::mem::align_of::<DenseCtaDesc>() == 16);
    assert!(std::mem::offset_of!(DenseCtaDesc, tr_group_ptr) == 0x00);
    assert!(std::mem::offset_of!(DenseCtaDesc, a_ptr) == 0x08);
    assert!(std::mem::offset_of!(DenseCtaDesc, c_group_ptr) == 0x10);
    assert!(std::mem::offset_of!(DenseCtaDesc, slice_gb) == 0x18);
    assert!(std::mem::offset_of!(DenseCtaDesc, out_stride) == 0x1c);
};

/// One shard fused into a `DenseCtaDesc` array (each shard may have its own `a_ptr`, `c_ptr`, `n_dim`).
#[derive(Debug, Clone, Copy)]
pub struct Exl3SassShard {
    pub trellis: u64,
    pub a_ptr: u64,
    pub c_ptr: u64,
    pub n_dim: usize,
}

/// Build contiguous `DenseCtaDesc` entries (1 CTA per 32 output columns) for one or more shards.
pub fn build_dense_cta_descs(
    bits_x2: usize,
    m_tile: usize,
    shards: &[Exl3SassShard],
    out: &mut Vec<DenseCtaDesc>,
) -> EResult<()> {
    let bits = match bits_x2 {
        10 => 5usize,
        12 => 6usize,
        _ => return Err(format!("unsupported EXL3 SASS bits_x2={bits_x2}").into()),
    };
    if m_tile != 8 && m_tile != 16 {
        return Err(format!("unsupported EXL3 SASS m_tile={m_tile}").into());
    }
    let tw_bytes = 8 * bits * 4; // 160 B (K=5) or 192 B (K=6)
    let group_bytes = 2 * tw_bytes; // 320 B (K=5) or 384 B (K=6)
    let a_align = if m_tile == 16 { 8 } else { 4 };
    for s in shards {
        if s.n_dim == 0 || !s.n_dim.is_multiple_of(32) {
            return Err(format!("EXL3 SASS n_dim={} must be a positive multiple of 32", s.n_dim).into());
        }
        if !s.trellis.is_multiple_of(16) || !s.a_ptr.is_multiple_of(a_align) || !s.c_ptr.is_multiple_of(2) {
            return Err("EXL3 SASS pointer alignment violated".into());
        }
        let n_groups = s.n_dim / 32;
        let slice_gb = ((s.n_dim / 16) * tw_bytes) as u32;
        let out_stride = (s.n_dim * 2) as u32;
        for g in 0..n_groups {
            out.push(DenseCtaDesc {
                tr_group_ptr: s.trellis + (g * group_bytes) as u64,
                a_ptr: s.a_ptr,
                c_group_ptr: s.c_ptr + (g * 32 * 2) as u64,
                slice_gb,
                out_stride,
            });
        }
    }
    Ok(())
}

/// Loaded SM120 pure-SASS EXL3 `mul1` K=5/K=6 dense kernel bundle (zero runtime file dependencies).
pub struct Exl3SassKernels {
    _mod_k5_m8_k512: Module,
    _mod_k5_m8_k2048: Module,
    _mod_k5_m16_k2048: Module,
    _mod_k5_m8_k4096: Module,
    _mod_k6_m8_k2048: Module,
    _mod_k6_m16_k2048: Module,
    fn_k5_m8_k512: Function,
    fn_k5_m8_k2048: Function,
    fn_k5_m16_k2048: Function,
    fn_k5_m8_k4096: Function,
    fn_k6_m8_k2048: Function,
    fn_k6_m16_k2048: Function,
}

impl Exl3SassKernels {
    pub fn load() -> EResult<Self> {
        let mod_k5_m8_k512 = Module::load_data(EXL3_DENSE_K5_M8_K512_CUBIN)?;
        let mod_k5_m8_k2048 = Module::load_data(EXL3_DENSE_K5_M8_K2048_CUBIN)?;
        let mod_k5_m16_k2048 = Module::load_data(EXL3_DENSE_K5_M16_K2048_CUBIN)?;
        let mod_k5_m8_k4096 = Module::load_data(EXL3_DENSE_K5_M8_K4096_CUBIN)?;
        let mod_k6_m8_k2048 = Module::load_data(EXL3_DENSE_K6_M8_K2048_CUBIN)?;
        let mod_k6_m16_k2048 = Module::load_data(EXL3_DENSE_K6_M16_K2048_CUBIN)?;

        let fn_k5_m8_k512 = mod_k5_m8_k512.function("exl3_dense_k5_m8_k512")?;
        let fn_k5_m8_k2048 = mod_k5_m8_k2048.function("exl3_dense_k5_m8_k2048")?;
        let fn_k5_m16_k2048 = mod_k5_m16_k2048.function("exl3_dense_k5_m16_k2048")?;
        let fn_k5_m8_k4096 = mod_k5_m8_k4096.function("exl3_dense_k5_m8_k4096")?;
        let fn_k6_m8_k2048 = mod_k6_m8_k2048.function("exl3_dense_k6_m8_k2048")?;
        let fn_k6_m16_k2048 = mod_k6_m16_k2048.function("exl3_dense_k6_m16_k2048")?;

        Ok(Exl3SassKernels {
            _mod_k5_m8_k512: mod_k5_m8_k512,
            _mod_k5_m8_k2048: mod_k5_m8_k2048,
            _mod_k5_m16_k2048: mod_k5_m16_k2048,
            _mod_k5_m8_k4096: mod_k5_m8_k4096,
            _mod_k6_m8_k2048: mod_k6_m8_k2048,
            _mod_k6_m16_k2048: mod_k6_m16_k2048,
            fn_k5_m8_k512,
            fn_k5_m8_k2048,
            fn_k5_m16_k2048,
            fn_k5_m8_k4096,
            fn_k6_m8_k2048,
            fn_k6_m16_k2048,
        })
    }

    #[inline]
    pub const fn supports(bits_x2: usize, cb: Exl3Codebook, k_dim: usize, n_dim: usize) -> bool {
        if !matches!(cb, Exl3Codebook::Mul1) || n_dim == 0 || (n_dim & 31) != 0 {
            return false;
        }
        (bits_x2 == 10 && matches!(k_dim, 512 | 2048 | 4096))
            || (bits_x2 == 12 && k_dim == 2048)
    }

    #[inline]
    pub const fn has_m16(bits_x2: usize, k_dim: usize) -> bool {
        k_dim == 2048 && (bits_x2 == 10 || bits_x2 == 12)
    }

    /// Launch one embedded pure-SASS dense kernel with a prebuilt `DenseCtaDesc` device array.
    pub fn launch_dense_k56(
        &self,
        stream: &Stream,
        bits_x2: usize,
        m_tile: usize,
        k_dim: usize,
        d_desc: u64,
        num_groups: usize,
    ) -> EResult<()> {
        if num_groups == 0 {
            return Ok(());
        }
        let (func, block_x) = match (bits_x2, m_tile, k_dim) {
            (10, 8, 512) => (&self.fn_k5_m8_k512, 256u32),
            (10, 8, 2048) => (&self.fn_k5_m8_k2048, 256u32),
            (10, 16, 2048) => (&self.fn_k5_m16_k2048, 256u32),
            (10, 8, 4096) => (&self.fn_k5_m8_k4096, 512u32),
            (12, 8, 2048) => (&self.fn_k6_m8_k2048, 256u32),
            (12, 16, 2048) => (&self.fn_k6_m16_k2048, 256u32),
            _ => {
                return Err(format!(
                    "no embedded EXL3 SASS cubin for bits_x2={bits_x2} m_tile={m_tile} k_dim={k_dim}"
                )
                .into());
            }
        };
        KernelArgs::new()
            .p(d_desc)
            .launch(func, (num_groups as u32, 1, 1), (block_x, 1, 1), 0, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_cubins_are_valid_elf_images() {
        for (name, bytes) in [
            ("k5_m8_k512", EXL3_DENSE_K5_M8_K512_CUBIN),
            ("k5_m8_k2048", EXL3_DENSE_K5_M8_K2048_CUBIN),
            ("k5_m16_k2048", EXL3_DENSE_K5_M16_K2048_CUBIN),
            ("k5_m8_k4096", EXL3_DENSE_K5_M8_K4096_CUBIN),
            ("k6_m8_k2048", EXL3_DENSE_K6_M8_K2048_CUBIN),
            ("k6_m16_k2048", EXL3_DENSE_K6_M16_K2048_CUBIN),
        ] {
            assert!(bytes.len() > 10_000, "{name} too small: {}", bytes.len());
            assert_eq!(&bytes[..4], b"\x7fELF", "{name} missing ELF magic");
        }
    }

    #[test]
    fn supports_and_has_m16_cover_qwen4_exl3_shapes() {
        // K=5 dense shapes
        assert!(Exl3SassKernels::supports(10, Exl3Codebook::Mul1, 512, 2048));
        assert!(!Exl3SassKernels::has_m16(10, 512));
        assert!(Exl3SassKernels::supports(10, Exl3Codebook::Mul1, 2048, 512));
        assert!(Exl3SassKernels::supports(10, Exl3Codebook::Mul1, 2048, 4096));
        assert!(Exl3SassKernels::supports(10, Exl3Codebook::Mul1, 2048, 8192));
        assert!(Exl3SassKernels::has_m16(10, 2048));
        assert!(Exl3SassKernels::supports(10, Exl3Codebook::Mul1, 4096, 2048));
        assert!(!Exl3SassKernels::has_m16(10, 4096));
        // K=6 dense shapes
        assert!(Exl3SassKernels::supports(12, Exl3Codebook::Mul1, 2048, 640));
        assert!(Exl3SassKernels::supports(12, Exl3Codebook::Mul1, 2048, 248_320));
        assert!(Exl3SassKernels::has_m16(12, 2048));
        // Rejections (fallback cleanly)
        assert!(!Exl3SassKernels::supports(10, Exl3Codebook::Mcg, 2048, 512));
        assert!(!Exl3SassKernels::supports(12, Exl3Codebook::Mul1, 4096, 2048));
        assert!(!Exl3SassKernels::supports(4, Exl3Codebook::Mul1, 2048, 512));
        assert!(!Exl3SassKernels::supports(10, Exl3Codebook::Mul1, 2048, 500));
        assert!(!Exl3SassKernels::supports(10, Exl3Codebook::Mul1, 2048, 0));
    }

    #[test]
    fn dense_cta_desc_builds_exact_multi_shard_offsets() {
        let mut descs = Vec::new();
        // Simulated Q(8192) + K(512) + V(512) fused K=5 launch at m_tile=16
        let shards = [
            Exl3SassShard { trellis: 0x1000, a_ptr: 0x1_0000, c_ptr: 0x20_0000, n_dim: 8192 },
            Exl3SassShard { trellis: 0x50_0000, a_ptr: 0x2_0000, c_ptr: 0x24_0000, n_dim: 512 },
            Exl3SassShard { trellis: 0x60_0000, a_ptr: 0x3_0000, c_ptr: 0x24_4000, n_dim: 512 },
        ];
        build_dense_cta_descs(10, 16, &shards, &mut descs).unwrap();
        assert_eq!(descs.len(), (8192 + 512 + 512) / 32);
        assert_eq!(descs[0].tr_group_ptr, 0x1000);
        assert_eq!(descs[0].slice_gb, (8192 / 16) * 40 * 4);
        assert_eq!(descs[0].out_stride, 8192 * 2);
        assert_eq!(descs[1].tr_group_ptr, 0x1000 + 320);
        assert_eq!(descs[1].c_group_ptr, 0x20_0000 + 64);
        assert_eq!(descs[256].tr_group_ptr, 0x50_0000);
        assert_eq!(descs[256].a_ptr, 0x2_0000);
        assert_eq!(descs[256].c_group_ptr, 0x24_0000);
        assert_eq!(descs[256].slice_gb, (512 / 16) * 40 * 4);
        assert_eq!(descs[256].out_stride, 512 * 2);
        assert_eq!(descs[272].tr_group_ptr, 0x60_0000);
        assert_eq!(descs[272].a_ptr, 0x3_0000);

        // K=6 lm_head (248320 -> 7760 groups, 384 B/group)
        descs.clear();
        build_dense_cta_descs(
            12,
            8,
            &[Exl3SassShard { trellis: 0x100_0000, a_ptr: 0x1_0000, c_ptr: 0x200_0000, n_dim: 248_320 }],
            &mut descs,
        )
        .unwrap();
        assert_eq!(descs.len(), 7760);
        assert_eq!(descs[7759].tr_group_ptr, 0x100_0000 + 7759 * 384);
        assert_eq!(descs[7759].c_group_ptr, 0x200_0000 + 7759 * 64);
        assert_eq!(descs[7759].slice_gb, (248_320 / 16) * 48 * 4);
        assert_eq!(descs[7759].out_stride, 248_320 * 2);

        // Alignment & invalid shape checks
        assert!(build_dense_cta_descs(
            10,
            16,
            &[Exl3SassShard { trellis: 0x1000, a_ptr: 0x1_0004, c_ptr: 0x20_0000, n_dim: 512 }],
            &mut descs
        )
        .is_err());
        assert!(build_dense_cta_descs(
            10,
            8,
            &[Exl3SassShard { trellis: 0x1000, a_ptr: 0x1_0000, c_ptr: 0x20_0000, n_dim: 500 }],
            &mut descs
        )
        .is_err());
    }
}
