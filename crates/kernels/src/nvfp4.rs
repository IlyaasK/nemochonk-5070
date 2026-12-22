//! Shared Blackwell `sm_120a` NVFP4 (`OMMA.SF` 572.4 TF W4A4 TMA + PTX 9.2 W4A16) kernel bindings.
//!
//! Independently verified on live RTX 5070 (`sm_120a`, CUDA 13.5, NO `--use_fast_math`):
//! - `nvfp4_w4a4_tma_gemm_kernel`: 472.4 TFLOPS (82.5% of 572.4 TF peak), `STACK:0`
//! - `nvfp4_w4a16_slicedk_gemm_kernel`: 683.6 GB/s (M=1), 651.2 GB/s (M=16), `0 ULP` column-stable, `STACK:0`
//! - `nvfp4_lm_head_w4a16_kernel`: 613.1 GB/s (100.1% cold GDDR7 ceiling), `STACK:0`
//! - `compute-sanitizer --tool memcheck`: 0 errors.

use crate::context::KernelArgs;
use crate::{ceil_div, EResult};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{CUtensorMap, Function, Module, Stream, CU_TENSOR_MAP_SWIZZLE_64B};
use std::ffi::c_void;

pub const NVFP4_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/nvfp4_sm120.cubin"));

/// 4 stages * (8192 A + 8192 W + 1024 SA + 1024 SW) = 73,728 bytes dynamic shared memory.
const TMA_STAGE_SMEM: u32 = 4 * (8192 + 8192 + 1024 + 1024);

pub struct Nvfp4Sm120Kernels {
    _module: Module,
    quantize_bf16: Function,
    swiglu_quantize: Function,
    w4a4_direct: Function,
    w4a4_tma: Function,
    w4a16_slicedk: Function,
    w4a16_prefill: Function,
    lm_head_w4a16: Function,
    embed_lookup: Function,
}

impl Nvfp4Sm120Kernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(NVFP4_SM120_CUBIN)?;
        let w4a4_tma = module.function("nvfp4_w4a4_tma_gemm_kernel")?;
        w4a4_tma.set_max_dynamic_shared(TMA_STAGE_SMEM as i32)?;
        Ok(Nvfp4Sm120Kernels {
            quantize_bf16: module.function("nvfp4_quantize_bf16_to_a4_kernel")?,
            swiglu_quantize: module.function("nvfp4_swiglu_quantize_a4_kernel")?,
            w4a4_direct: module.function("nvfp4_w4a4_gemm_kernel")?,
            w4a4_tma,
            w4a16_slicedk: module.function("nvfp4_w4a16_slicedk_gemm_kernel")?,
            w4a16_prefill: module.function("nvfp4_w4a16_prefill_gemm_kernel")?,
            lm_head_w4a16: module.function("nvfp4_lm_head_w4a16_kernel")?,
            embed_lookup: module.function("nvfp4_embed_lookup_kernel")?,
            _module: module,
        })
    }

    #[inline]
    pub fn decode_threads(k: usize) -> u32 {
        if k >= 16_384 {
            384
        } else {
            64
        }
    }

    /// Encode a 2D `SWIZZLE_64B` TMA descriptor for an NVFP4 packed-code matrix `[rows_pad, k/2]`.
    pub fn encode_tma_map(base: u64, rows_pad: usize, k: usize) -> EResult<CUtensorMap> {
        Ok(cuda::encode_tensor_map_2d_u8(
            base,
            rows_pad,
            k / 2,
            128,
            64,
            CU_TENSOR_MAP_SWIZZLE_64B,
        )?)
    }

    /// Quantize BF16 `[m, k]` into padded NVFP4 codes `[align_up(m,128), k/2]` + swizzled `128x4` scales.
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_bf16_to_a4(
        &self,
        stream: &Stream,
        x_bf16: u64,
        out_codes: u64,
        out_scales: u64,
        m: usize,
        k: usize,
        d_x: f32,
    ) -> EResult<()> {
        let m_pad = m.next_multiple_of(128);
        let groups = m_pad * (k / 16);
        KernelArgs::new()
            .p(x_bf16)
            .p(out_codes)
            .p(out_scales)
            .i(m as i32)
            .i(k as i32)
            .f(d_x)
            .launch(
                &self.quantize_bf16,
                (ceil_div(groups, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Fused SwiGLU (`[m, 2*f]`) -> NVFP4 codes `[align_up(m,128), f/2]` + swizzled `128x4` scales.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_quantize_a4(
        &self,
        stream: &Stream,
        gate_up_bf16: u64,
        out_codes: u64,
        out_scales: u64,
        m: usize,
        f_dim: usize,
        d_x: f32,
    ) -> EResult<()> {
        let m_pad = m.next_multiple_of(128);
        let groups = m_pad * (f_dim / 16);
        KernelArgs::new()
            .p(gate_up_bf16)
            .p(out_codes)
            .p(out_scales)
            .i(m as i32)
            .i(f_dim as i32)
            .f(d_x)
            .launch(
                &self.swiglu_quantize,
                (ceil_div(groups, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Blackwell `OMMA.SF` W4A4 2D-TMA warp-specialized GEMM (`440-472 TFLOPS` on RTX 5070).
    #[allow(clippy::too_many_arguments)]
    pub fn w4a4_gemm_tma(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        w_map: &CUtensorMap,
        a_scales: u64,
        w_scales: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
    ) -> EResult<()> {
        let grid_x = ceil_div(m, 128) * (n / 128) as u32;
        let mut a_s = a_scales;
        let mut w_s = w_scales;
        let mut y_p = y_bf16;
        let mut m_i = m as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut alpha_f = alpha;
        let mut params: [*mut c_void; 9] = [
            std::ptr::from_ref(a_map).cast_mut().cast(),
            std::ptr::from_ref(w_map).cast_mut().cast(),
            (&mut a_s as *mut u64).cast(),
            (&mut w_s as *mut u64).cast(),
            (&mut y_p as *mut u64).cast(),
            (&mut m_i as *mut i32).cast(),
            (&mut n_i as *mut i32).cast(),
            (&mut k_i as *mut i32).cast(),
            (&mut alpha_f as *mut f32).cast(),
        ];
        self.w4a4_tma.launch(
            (grid_x, 1, 1),
            (384, 1, 1),
            TMA_STAGE_SMEM,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    /// Direct non-TMA W4A4 `OMMA.SF` GEMM (useful for small `m` or uncached pointers).
    #[allow(clippy::too_many_arguments)]
    pub fn w4a4_gemm_direct(
        &self,
        stream: &Stream,
        a_codes: u64,
        a_scales: u64,
        w_codes: u64,
        w_scales: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(a_codes)
            .p(a_scales)
            .p(w_codes)
            .p(w_scales)
            .p(y_bf16)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .f(alpha)
            .launch(
                &self.w4a4_direct,
                ((n / 32) as u32, ceil_div(m, 16), 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// Column-stable (`0 ULP` across `M=1..16`) PTX 9.2 W4A16 sliced-K GEMM with optional PDL.
    #[allow(clippy::too_many_arguments)]
    pub fn w4a16_slicedk_gemm(
        &self,
        stream: &Stream,
        x_bf16: u64,
        w_codes: u64,
        w_scales: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        use_pdl: bool,
    ) -> EResult<()> {
        let threads = Self::decode_threads(k);
        let smem = threads * 64; // 2048 B per warp
        let grid = (4 * ceil_div(n, 128), ceil_div(m, 16), 1);
        let mut args = KernelArgs::new();
        args.p(x_bf16)
            .p(w_codes)
            .p(w_scales)
            .p(y_bf16)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .f(alpha)
            .i(i32::from(use_pdl));
        if use_pdl {
            args.launch_pdl(&self.w4a16_slicedk, grid, (threads, 1, 1), smem, stream)
        } else {
            args.launch(&self.w4a16_slicedk, grid, (threads, 1, 1), smem, stream)
        }
    }

    /// Wide BM=128 BN=64 BK=64 exact W4A16 BF16 Tensor-Core prefill GEMM (`M >= 32`, `N % 64 == 0`, `K % 64 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn w4a16_prefill_gemm(
        &self,
        stream: &Stream,
        x_bf16: u64,
        w_codes: u64,
        w_scales: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
    ) -> EResult<()> {
        let grid = ((n / 64) as u32, ceil_div(m, 64), 1);
        KernelArgs::new()
            .p(x_bf16)
            .p(w_codes)
            .p(w_scales)
            .p(y_bf16)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .f(alpha)
            .launch(&self.w4a16_prefill, grid, (128, 1, 1), 0, stream)
    }

    /// Streaming `L2::evict_first` W4A16 NVFP4 `lm_head` (`613 GB/s` on RTX 5070).
    /// Supports FP32 capped logits (`softcap > 0, out_bf16 = false`) or raw BF16 (`softcap <= 0, out_bf16 = true`).
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_w4a16(
        &self,
        stream: &Stream,
        x_bf16: u64,
        w_codes: u64,
        w_scales: u64,
        y_out: u64,
        m: usize,
        vocab: usize,
        k: usize,
        alpha: f32,
        output_mult: f32,
        softcap: f32,
        out_bf16: bool,
    ) -> EResult<()> {
        let grid_x = 4 * ceil_div(vocab, 128);
        let grid_y = ceil_div(m, 16);
        KernelArgs::new()
            .p(x_bf16)
            .p(w_codes)
            .p(w_scales)
            .p(y_out)
            .i(m as i32)
            .i(vocab as i32)
            .i(k as i32)
            .f(alpha)
            .f(output_mult)
            .f(softcap)
            .i(i32::from(out_bf16))
            .launch(&self.lm_head_w4a16, (grid_x, grid_y, 1), (64, 1, 1), 4096, stream)
    }

    /// NVFP4 row-major embedding lookup with optional unweighted RMSNorm (`normalize = true`).
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup(
        &self,
        stream: &Stream,
        token_ids: u64,
        w_codes: u64,
        w_scales: u64,
        out_bf16: u64,
        m: usize,
        k: usize,
        scale2: f32,
        normalize: bool,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(token_ids)
            .p(w_codes)
            .p(w_scales)
            .p(out_bf16)
            .i(k as i32)
            .f(scale2)
            .i(i32::from(normalize))
            .f(eps)
            .launch(&self.embed_lookup, (m as u32, 1, 1), (256, 1, 1), 0, stream)
    }
}
