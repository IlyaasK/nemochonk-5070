//! Blackwell `sm_120a` Low-Bit Trellis CUDA kernel loader & typed safe wrappers
//! (`LookAtMyQuant` `lamq_trellis` v4 + `EXL3` `mul1`/`mcg`/`3inst`).

use crate::exl3::Exl3Codebook;
use crate::lamq::{HtSpec, RtrSpec};
use nemochonk_cuda::{Function, Module, Stream};
use nemochonk_kernels::{EResult, KernelArgs};

pub const LOWBIT_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/lowbit_sm120.cubin"));

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Exl3MoeTile {
    pub rec_ptr: u64,
    pub tile_start: i32,
    pub tile_len: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamqTmaMoeTile {
    pub a_row_off: i32,
    pub w_row_off: i32,
    pub m_len: i32,
    pub n_len: i32,
    pub dst_off: i32,
    pub _pad: i32,
    pub w_scales: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamqWaveUnpackItem {
    pub codes_ptr: u64,
    pub lut_e4m3_ptr: u64,
    pub dst_fp8_ptr: u64,
    pub wpr: i32,
    pub period_len: i32,
    pub bits_per_period: i32,
    pub period_offs: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamqFusedRtrMoeTile {
    pub codes_ptr: u64,
    pub w_scales: u64,
    pub lut_e4m3_ptr: u64,
    pub a_row_off: i32,
    pub m_len: i32,
    pub n_len: i32,
    pub dst_off: i32,
    pub wpr: i32,
    pub period_len: i32,
    pub bits_per_period: i32,
    pub period_offs: u32,
}

pub const LAMQ_TMA_128X128_3S_SMEM: usize = 3 * (128 * 128 + 128 * 128);
pub const LAMQ_TMA_64X128_3S_SMEM: usize = 3 * (64 * 128 + 128 * 128);
pub const LAMQ_FUSED_RTR_128X128_2S_SMEM: usize = 2 * (128 * 128 + 128 * 128);
pub const LAMQ_FUSED_RTR_128X64_3S_SMEM: usize = 3 * (128 * 128 + 64 * 128);
pub const LAMQ_FUSED_RTR_64X128_3S_SMEM: usize = 3 * (64 * 128 + 128 * 128);

pub struct LowbitSm120Kernels {
    _module: Module,
    lamq_rht_sylvester: Function,
    lamq_rht_kronecker: Function,
    lamq_rtr_gemv: Function,
    lamq_rtr_gemm_tc: Function,
    lamq_ht_gemv: Function,
    lamq_lm_gemv: Function,
    lamq_lm_gemm_tc: Function,
    lamq_q4_g64_gemv: Function,
    lamq_nvfp4_passthrough: Function,
    lamq_nvfp4_passthrough_gemm_tc: Function,
    exl3_had128: Function,
    exl3_had128_bf16_to_f16_multi3: Function,
    exl3_had128_f16_to_bf16_multi3: Function,
    exl3_reconstruct_f16: Function,
    exl3_reconstruct_i8: Function,
    exl3_gemv: Function,
    exl3_gemv_5bpw: Function,
    exl3_gemv_6bpw: Function,
    exl3_gemm_f16_tc: Function,
    exl3_gemm_f16_tc_5bpw: Function,
    exl3_gemm_f16_tc_6bpw: Function,
    exl3_moe_2bpw_gate_up_swiglu: Function,
    exl3_moe_2bpw_down_accum: Function,
    exl3_moe_2bpw_gate_up_swiglu_v2: Function,
    exl3_moe_2bpw_gate_up_swiglu_sk2: Function,
    exl3_moe_2bpw_gate_up_swiglu_sk4: Function,
    exl3_moe_2bpw_gate_up_swiglu_sk8: Function,
    exl3_moe_2bpw_down_accum_v2: Function,
    exl3_moe_2bpw_grouped_tc_gate_up_swiglu: Function,
    exl3_moe_2bpw_grouped_tc_down_accum: Function,
    exl3_ngram_decode: Function,
    // R2 LAMQ superhuman sm_120a kernels (backwards-compatible additions!)
    lamq_rtr_gemv_r2: Function,
    lamq_rtr_gemv_pow2: Function,
    lamq_lm_gemv_r2: Function,
    lamq_f16_lut_to_e4m3: Function,
    lamq_unpack_rtr_to_e4m3: Function,
    lamq_unpack_lm_to_e4m3: Function,
    lamq_mxfp8_quant_bf16: Function,
    lamq_mxfp8_gemm_qmma: Function,
    lamq_discard_l2: Function,
    lamq_rht_kronecker_p72: Function,
    // R3 SM120 BK=128 3-stage TMA warp-spec QMMA.SF + batched R7 wave unpack + fused gather-quant!
    lamq_mxfp8_tma_128x128_3s_bf16: Function,
    lamq_mxfp8_tma_64x128_3s_bf16: Function,
    lamq_mxfp8_tma_moe_64x128_3s: Function,
    lamq_mxfp8_tma_moe_128x128_3s: Function,
    lamq_unpack_wave_rtr_to_e4m3: Function,
    lamq_mxfp8_quant_gather_bf16: Function,
    // Wall #2A/2B fused RTR->E4M3 QMMA.SF MoE + V3 zero-IDIV / L1-LUT / multi-row GEMVs
    lamq_mxfp8_fused_rtr_moe_128x128_2s: Function,
    lamq_mxfp8_fused_rtr_moe_128x64_3s: Function,
    lamq_mxfp8_fused_rtr_moe_64x128_3s: Function,
    lamq_rtr_gemv_v3_f32_smem: Function,
    lamq_rtr_gemv_v3_ldg_f16: Function,
    lamq_rtr_gemv_v3_ldg_f32: Function,
    lamq_rtr_gemv_mr: Function,
    lamq_rtr_gemv_mr4: Function,
    lamq_rtr2_gemv_mr4: Function,
    lamq_rtr_gemv_mr4_rpw6: Function,
    lamq_lm_gemv_mr: Function,
    lamq_lm_gemv_mr4: Function,
    lamq_lm8_gemv_mr4: Function,
}

impl LowbitSm120Kernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(LOWBIT_SM120_CUBIN)?;
        let lamq_rht_sylvester = module.function("lamq_rht_sylvester_bf16_kernel")?;
        lamq_rht_sylvester.set_max_dynamic_shared(65_536)?;
        let lamq_rht_kronecker = module.function("lamq_rht_kronecker_bf16_kernel")?;
        // Up to N=6144 * 2 * 4B = 49,152 B dynamic shared memory (opt-in on sm_120a for >48 KiB)
        lamq_rht_kronecker.set_max_dynamic_shared(65_536)?;
        let lamq_rht_kronecker_p72 = module.function("lamq_rht_kronecker_p72_bf16_kernel")?;
        lamq_rht_kronecker_p72.set_max_dynamic_shared(65_536)?;
        let lamq_mxfp8_tma_128x128_3s_bf16 =
            module.function("lamq_mxfp8_tma_128x128x128_3s_bf16_kernel")?;
        lamq_mxfp8_tma_128x128_3s_bf16.set_max_dynamic_shared(LAMQ_TMA_128X128_3S_SMEM as i32)?;
        let lamq_mxfp8_tma_64x128_3s_bf16 =
            module.function("lamq_mxfp8_tma_64x128x128_3s_bf16_kernel")?;
        lamq_mxfp8_tma_64x128_3s_bf16.set_max_dynamic_shared(LAMQ_TMA_64X128_3S_SMEM as i32)?;
        let lamq_mxfp8_tma_moe_64x128_3s =
            module.function("lamq_mxfp8_tma_moe_64x128x128_3s_kernel")?;
        lamq_mxfp8_tma_moe_64x128_3s.set_max_dynamic_shared(LAMQ_TMA_64X128_3S_SMEM as i32)?;
        let lamq_mxfp8_tma_moe_128x128_3s =
            module.function("lamq_mxfp8_tma_moe_128x128x128_3s_kernel")?;
        lamq_mxfp8_tma_moe_128x128_3s.set_max_dynamic_shared(LAMQ_TMA_128X128_3S_SMEM as i32)?;
        let lamq_mxfp8_fused_rtr_moe_128x128_2s =
            module.function("lamq_mxfp8_fused_rtr_moe_128x128x128_2s_kernel")?;
        lamq_mxfp8_fused_rtr_moe_128x128_2s
            .set_max_dynamic_shared(LAMQ_FUSED_RTR_128X128_2S_SMEM as i32)?;
        let lamq_mxfp8_fused_rtr_moe_128x64_3s =
            module.function("lamq_mxfp8_fused_rtr_moe_128x64x128_3s_kernel")?;
        lamq_mxfp8_fused_rtr_moe_128x64_3s
            .set_max_dynamic_shared(LAMQ_FUSED_RTR_128X64_3S_SMEM as i32)?;
        let lamq_mxfp8_fused_rtr_moe_64x128_3s =
            module.function("lamq_mxfp8_fused_rtr_moe_64x128x128_3s_kernel")?;
        lamq_mxfp8_fused_rtr_moe_64x128_3s
            .set_max_dynamic_shared(LAMQ_FUSED_RTR_64X128_3S_SMEM as i32)?;
        let lamq_rtr_gemv_mr = module.function("lamq_rtr_gemv_mr_bf16_kernel")?;
        lamq_rtr_gemv_mr.set_max_dynamic_shared(50_176)?;
        let lamq_rtr_gemv_mr4 = module.function("lamq_rtr_gemv_mr4_bf16_kernel")?;
        let lamq_rtr2_gemv_mr4 = module.function("lamq_rtr2_gemv_mr4_bf16_kernel")?;
        let lamq_rtr_gemv_mr4_rpw6 = module.function("lamq_rtr_gemv_mr4_rpw6_bf16_kernel")?;
        let lamq_lm_gemv_mr = module.function("lamq_lm_gemv_mr_bf16_kernel")?;
        lamq_lm_gemv_mr.set_max_dynamic_shared(50_176)?;
        let lamq_lm_gemv_mr4 = module.function("lamq_lm_gemv_mr4_bf16_kernel")?;
        let lamq_lm8_gemv_mr4 = module.function("lamq_lm8_gemv_mr4_bf16_kernel")?;
        Ok(LowbitSm120Kernels {
            lamq_rht_sylvester,
            lamq_rht_kronecker,
            lamq_rtr_gemv: module.function("lamq_rtr_gemv_bf16_kernel")?,
            lamq_rtr_gemm_tc: module.function("lamq_rtr_gemm_bf16_tc_kernel")?,
            lamq_ht_gemv: module.function("lamq_ht_gemv_bf16_kernel")?,
            lamq_lm_gemv: module.function("lamq_lm_gemv_bf16_kernel")?,
            lamq_lm_gemm_tc: module.function("lamq_lm_gemm_bf16_tc_kernel")?,
            lamq_q4_g64_gemv: module.function("lamq_q4_g64_gemv_bf16_kernel")?,
            lamq_nvfp4_passthrough: module.function("lamq_nvfp4_passthrough_gemv_bf16_kernel")?,
            lamq_nvfp4_passthrough_gemm_tc: module
                .function("lamq_nvfp4_passthrough_gemm_tc_kernel")?,
            exl3_had128: module.function("exl3_had128_bf16_kernel")?,
            exl3_had128_bf16_to_f16_multi3: module
                .function("exl3_had128_bf16_to_f16_multi3_kernel")?,
            exl3_had128_f16_to_bf16_multi3: module
                .function("exl3_had128_f16_to_bf16_multi3_kernel")?,
            exl3_reconstruct_f16: module.function("exl3_reconstruct_tiles_f16_kernel")?,
            exl3_reconstruct_i8: module.function("exl3_reconstruct_int8_tiles_kernel")?,
            exl3_gemv: module.function("exl3_gemv_bf16_kernel")?,
            exl3_gemv_5bpw: module.function("exl3_gemv_bf16_5bpw_kernel")?,
            exl3_gemv_6bpw: module.function("exl3_gemv_bf16_6bpw_kernel")?,
            exl3_gemm_f16_tc: module.function("exl3_gemm_f16_tc_kernel")?,
            exl3_gemm_f16_tc_5bpw: module.function("exl3_gemm_f16_tc_5bpw_kernel")?,
            exl3_gemm_f16_tc_6bpw: module.function("exl3_gemm_f16_tc_6bpw_kernel")?,
            exl3_moe_2bpw_gate_up_swiglu: module.function("exl3_moe_2bpw_gate_up_swiglu_kernel")?,
            exl3_moe_2bpw_down_accum: module.function("exl3_moe_2bpw_down_accum_kernel")?,
            exl3_moe_2bpw_gate_up_swiglu_v2: module
                .function("exl3_moe_2bpw_gate_up_swiglu_v2_kernel")?,
            exl3_moe_2bpw_gate_up_swiglu_sk2: module
                .function("exl3_moe_2bpw_gate_up_swiglu_sk2_kernel")?,
            exl3_moe_2bpw_gate_up_swiglu_sk4: module
                .function("exl3_moe_2bpw_gate_up_swiglu_sk4_kernel")?,
            exl3_moe_2bpw_gate_up_swiglu_sk8: module
                .function("exl3_moe_2bpw_gate_up_swiglu_sk8_kernel")?,
            exl3_moe_2bpw_down_accum_v2: module
                .function("exl3_moe_2bpw_down_accum_v2_kernel")?,
            exl3_moe_2bpw_grouped_tc_gate_up_swiglu: module
                .function("exl3_moe_2bpw_grouped_tc_gate_up_swiglu_kernel")?,
            exl3_moe_2bpw_grouped_tc_down_accum: module
                .function("exl3_moe_2bpw_grouped_tc_down_accum_kernel")?,
            exl3_ngram_decode: module.function("exl3_ngram_trellis_decode_kernel")?,
            lamq_rtr_gemv_r2: module.function("lamq_rtr_gemv_r2_bf16_kernel")?,
            lamq_rtr_gemv_pow2: module.function("lamq_rtr_gemv_pow2_bf16_kernel")?,
            lamq_lm_gemv_r2: module.function("lamq_lm_gemv_r2_bf16_kernel")?,
            lamq_f16_lut_to_e4m3: module.function("lamq_f16_lut_to_e4m3_kernel")?,
            lamq_unpack_rtr_to_e4m3: module.function("lamq_unpack_rtr_to_e4m3_kernel")?,
            lamq_unpack_lm_to_e4m3: module.function("lamq_unpack_lm_to_e4m3_kernel")?,
            lamq_mxfp8_quant_bf16: module.function("lamq_mxfp8_quant_bf16_kernel")?,
            lamq_mxfp8_gemm_qmma: module.function("lamq_mxfp8_gemm_qmma_kernel")?,
            lamq_discard_l2: module.function("lamq_discard_l2_kernel")?,
            lamq_rht_kronecker_p72,
            lamq_mxfp8_tma_128x128_3s_bf16,
            lamq_mxfp8_tma_64x128_3s_bf16,
            lamq_mxfp8_tma_moe_64x128_3s,
            lamq_mxfp8_tma_moe_128x128_3s,
            lamq_unpack_wave_rtr_to_e4m3: module
                .function("lamq_unpack_wave_rtr_to_e4m3_kernel")?,
            lamq_mxfp8_quant_gather_bf16: module
                .function("lamq_mxfp8_quant_gather_bf16_kernel")?,
            lamq_mxfp8_fused_rtr_moe_128x128_2s,
            lamq_mxfp8_fused_rtr_moe_128x64_3s,
            lamq_mxfp8_fused_rtr_moe_64x128_3s,
            lamq_rtr_gemv_v3_f32_smem: module.function("lamq_rtr_gemv_v3_f32_smem_bf16_kernel")?,
            lamq_rtr_gemv_v3_ldg_f16: module.function("lamq_rtr_gemv_v3_ldg_f16_bf16_kernel")?,
            lamq_rtr_gemv_v3_ldg_f32: module.function("lamq_rtr_gemv_v3_ldg_f32_bf16_kernel")?,
            lamq_rtr_gemv_mr,
            lamq_rtr_gemv_mr4,
            lamq_rtr2_gemv_mr4,
            lamq_rtr_gemv_mr4_rpw6,
            lamq_lm_gemv_mr,
            lamq_lm_gemv_mr4,
            lamq_lm8_gemv_mr4,
            _module: module,
        })
    }

    pub fn lamq_rht_sylvester(
        &self,
        stream: &Stream,
        x: u64,
        signs: u64,
        out: u64,
        rows: usize,
        n: usize,
        apply_pre_sign: bool,
    ) -> EResult<()> {
        debug_assert!(n.is_power_of_two());
        KernelArgs::new()
            .p(x)
            .p(signs)
            .p(out)
            .i(rows as i32)
            .i(n as i32)
            .i(i32::from(apply_pre_sign))
            .launch(
                &self.lamq_rht_sylvester,
                (rows as u32, 1, 1),
                (256, 1, 1),
                (n * 4) as u32,
                stream,
            )
    }

    pub fn lamq_rht_kronecker(
        &self,
        stream: &Stream,
        x: u64,
        signs: u64,
        paley: u64,
        out: u64,
        rows: usize,
        a: usize,
        b: usize,
        is_output: bool,
    ) -> EResult<()> {
        let smem = (2 * a * b * 4) as u32;
        let grid = rows as u32;
        KernelArgs::new()
            .p(x)
            .p(signs)
            .p(paley)
            .p(out)
            .i(rows as i32)
            .i(a as i32)
            .i(b as i32)
            .i(i32::from(is_output))
            .launch(
                &self.lamq_rht_kronecker,
                (grid, 1, 1),
                (256, 1, 1),
                smem,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_rtr_gemv(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        lut: u64,
        y: u64,
        t_rows: usize,
        m_out: usize,
        n_in: usize,
        spec: RtrSpec,
        lut_is_f16: bool,
    ) -> EResult<()> {
        if t_rows >= 8 && n_in.is_multiple_of(64) {
            return KernelArgs::new()
                .p(x)
                .p(codes)
                .p(scales)
                .p(lut)
                .p(y)
                .i(t_rows as i32)
                .i(m_out as i32)
                .i(n_in as i32)
                .i(spec.wpr(n_in) as i32)
                .i(spec.period_len as i32)
                .i(spec.bits_per_period as i32)
                .u(spec.packed_period_offs())
                .i(i32::from(lut_is_f16))
                .launch(
                    &self.lamq_rtr_gemm_tc,
                    (ceil_div(m_out, 64), ceil_div(t_rows, 64), 1),
                    (256, 1, 1),
                    0,
                    stream,
                );
        }
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(lut)
            .p(y)
            .i(t_rows as i32)
            .i(m_out as i32)
            .i(n_in as i32)
            .i(spec.wpr(n_in) as i32)
            .i(spec.period_len as i32)
            .i(spec.bits_per_period as i32)
            .u(spec.packed_period_offs())
            .i(i32::from(lut_is_f16))
            .launch(
                &self.lamq_rtr_gemv,
                (ceil_div(m_out, 32), ceil_div(t_rows, 4), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn lamq_ht_gemv(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        lut: u64,
        y: u64,
        t_rows: usize,
        m_out: usize,
        n_in: usize,
        spec: HtSpec,
    ) -> EResult<()> {
        let wpr = (n_in * spec.k_bits).div_ceil(32);
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(lut)
            .p(y)
            .i(t_rows as i32)
            .i(m_out as i32)
            .i(n_in as i32)
            .i(wpr as i32)
            .i(spec.k_bits as i32)
            .i(spec.g_size as i32)
            .i(spec.log2_k as i32)
            .launch(
                &self.lamq_ht_gemv,
                (ceil_div(m_out, 4), t_rows as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_lm_gemv(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        levels: u64,
        y: u64,
        t_rows: usize,
        m_out: usize,
        n_in: usize,
        row_bytes: usize,
        bits: usize,
    ) -> EResult<()> {
        if t_rows >= 8 && n_in.is_multiple_of(64) && m_out.is_multiple_of(2) {
            return KernelArgs::new()
                .p(x)
                .p(codes)
                .p(scales)
                .p(levels)
                .p(y)
                .i(t_rows as i32)
                .i(m_out as i32)
                .i(n_in as i32)
                .i(row_bytes as i32)
                .i(bits as i32)
                .launch(
                    &self.lamq_lm_gemm_tc,
                    (ceil_div(m_out, 64), ceil_div(t_rows, 64), 1),
                    (128, 1, 1),
                    0,
                    stream,
                );
        }
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(levels)
            .p(y)
            .i(t_rows as i32)
            .i(m_out as i32)
            .i(n_in as i32)
            .i(row_bytes as i32)
            .i(bits as i32)
            .launch(
                &self.lamq_lm_gemv,
                (ceil_div(m_out, 8), ceil_div(t_rows, 4), 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    pub fn lamq_q4_g64_gemv(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        biases: u64,
        y: u64,
        t_rows: usize,
        m_out: usize,
        n_in: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(biases)
            .p(y)
            .i(t_rows as i32)
            .i(m_out as i32)
            .i(n_in as i32)
            .launch(
                &self.lamq_q4_g64_gemv,
                (ceil_div(m_out, 4), t_rows as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_nvfp4_passthrough(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        outer_scale: f32,
        y: u64,
        t_rows: usize,
        m_out: usize,
        n_in: usize,
    ) -> EResult<()> {
        if t_rows >= 8 && n_in.is_multiple_of(64) && m_out.is_multiple_of(2) {
            return KernelArgs::new()
                .p(x)
                .p(codes)
                .p(scales)
                .f(outer_scale)
                .p(y)
                .i(t_rows as i32)
                .i(m_out as i32)
                .i(n_in as i32)
                .launch(
                    &self.lamq_nvfp4_passthrough_gemm_tc,
                    (ceil_div(m_out, 64), ceil_div(t_rows, 64), 1),
                    (128, 1, 1),
                    0,
                    stream,
                );
        }
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .f(outer_scale)
            .p(y)
            .i(t_rows as i32)
            .i(m_out as i32)
            .i(n_in as i32)
            .launch(
                &self.lamq_nvfp4_passthrough,
                (ceil_div(m_out, 16), ceil_div(t_rows, 4), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn exl3_had128(
        &self,
        stream: &Stream,
        x: u64,
        sv: u64,
        out: u64,
        rows: usize,
        dim: usize,
        pre_mul: bool,
    ) -> EResult<()> {
        debug_assert!(dim.is_multiple_of(128));
        KernelArgs::new()
            .p(x)
            .p(sv)
            .p(out)
            .i(rows as i32)
            .i(dim as i32)
            .i(i32::from(pre_mul))
            .launch(
                &self.exl3_had128,
                ((dim / 128) as u32, rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    /// Fused EXL3 pre-H_128 (`BF16 -> * suh -> H_128 -> FP16`) for 1..=3 shards sharing `x`.
    /// When `interleave_m16` is true, writes interleaved `half2` `(g, g+8)` layout for `m16` SASS cubins.
    pub fn exl3_had128_bf16_to_f16_multi3(
        &self,
        stream: &Stream,
        x: u64,
        dim: usize,
        rows: usize,
        interleave_m16: bool,
        shards: &[(u64, u64); 3],
        n_shards: usize,
    ) -> EResult<()> {
        debug_assert!(dim.is_multiple_of(128) && (1..=3).contains(&n_shards));
        if rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x)
            .p(shards[0].0)
            .p(shards[0].1)
            .p(shards[1].0)
            .p(shards[1].1)
            .p(shards[2].0)
            .p(shards[2].1)
            .i(rows as i32)
            .i(dim as i32)
            .i(i32::from(interleave_m16))
            .launch(
                &self.exl3_had128_bf16_to_f16_multi3,
                ((dim / 128) as u32, 8, n_shards as u32),
                (32, 1, 1),
                0,
                stream,
            )
    }

    /// Fused EXL3 post-H_128 (`FP16 -> H_128 -> * svh -> BF16`) for 1..=3 shards.
    /// Each shard tuple is `(yh_f16, svh_f16, out_bf16, n_dim)`.
    pub fn exl3_had128_f16_to_bf16_multi3(
        &self,
        stream: &Stream,
        rows: usize,
        shards: &[(u64, u64, u64, usize); 3],
        n_shards: usize,
    ) -> EResult<()> {
        debug_assert!((1..=3).contains(&n_shards));
        if rows == 0 {
            return Ok(());
        }
        let max_n = shards[..n_shards]
            .iter()
            .map(|s| s.3)
            .max()
            .unwrap_or(0);
        debug_assert!(max_n > 0 && max_n.is_multiple_of(128));
        KernelArgs::new()
            .p(shards[0].0)
            .p(shards[0].1)
            .p(shards[0].2)
            .i(shards[0].3 as i32)
            .p(shards[1].0)
            .p(shards[1].1)
            .p(shards[1].2)
            .i(shards[1].3 as i32)
            .p(shards[2].0)
            .p(shards[2].1)
            .p(shards[2].2)
            .i(shards[2].3 as i32)
            .i(rows as i32)
            .launch(
                &self.exl3_had128_f16_to_bf16_multi3,
                ((max_n / 128) as u32, rows as u32, n_shards as u32),
                (32, 1, 1),
                0,
                stream,
            )
    }

    pub fn exl3_reconstruct_tiles_f16(
        &self,
        stream: &Stream,
        trellis: u64,
        out_f16: u64,
        k_dim: usize,
        n_dim: usize,
        bits_x2: usize,
        cb: Exl3Codebook,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(trellis)
            .p(out_f16)
            .i(k_dim as i32)
            .i(n_dim as i32)
            .i(bits_x2 as i32)
            .i(cb as i32)
            .launch(
                &self.exl3_reconstruct_f16,
                ((n_dim / 16) as u32, (k_dim / 16) as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    pub fn exl3_reconstruct_int8_tiles(
        &self,
        stream: &Stream,
        trellis: u64,
        out_i8: u64,
        k_dim: usize,
        n_dim: usize,
        bits_x2: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(trellis)
            .p(out_i8)
            .i(k_dim as i32)
            .i(n_dim as i32)
            .i(bits_x2 as i32)
            .launch(
                &self.exl3_reconstruct_i8,
                ((n_dim / 16) as u32, (k_dim / 16) as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_gemv(
        &self,
        stream: &Stream,
        xh: u64,
        trellis: u64,
        yh: u64,
        t_rows: usize,
        k_dim: usize,
        n_dim: usize,
        bits_x2: usize,
        cb: Exl3Codebook,
    ) -> EResult<()> {
        if t_rows >= 8 && n_dim.is_multiple_of(64) && k_dim.is_multiple_of(16) {
            let grid = ((n_dim / 64) as u32, ceil_div(t_rows, 64), 1);
            if cb == Exl3Codebook::Mul1 && bits_x2 == 10 {
                return KernelArgs::new()
                    .p(xh)
                    .p(trellis)
                    .p(yh)
                    .i(t_rows as i32)
                    .i(k_dim as i32)
                    .i(n_dim as i32)
                    .launch(&self.exl3_gemm_f16_tc_5bpw, grid, (128, 1, 1), 0, stream);
            }
            if cb == Exl3Codebook::Mul1 && bits_x2 == 12 {
                return KernelArgs::new()
                    .p(xh)
                    .p(trellis)
                    .p(yh)
                    .i(t_rows as i32)
                    .i(k_dim as i32)
                    .i(n_dim as i32)
                    .launch(&self.exl3_gemm_f16_tc_6bpw, grid, (128, 1, 1), 0, stream);
            }
            return KernelArgs::new()
                .p(xh)
                .p(trellis)
                .p(yh)
                .i(t_rows as i32)
                .i(k_dim as i32)
                .i(n_dim as i32)
                .i(bits_x2 as i32)
                .i(cb as i32)
                .launch(&self.exl3_gemm_f16_tc, grid, (128, 1, 1), 0, stream);
        }
        let grid = ((n_dim / 16) as u32, t_rows as u32, 1);
        if cb == Exl3Codebook::Mul1 && bits_x2 == 10 {
            return KernelArgs::new()
                .p(xh)
                .p(trellis)
                .p(yh)
                .i(t_rows as i32)
                .i(k_dim as i32)
                .i(n_dim as i32)
                .launch(&self.exl3_gemv_5bpw, grid, (128, 1, 1), 0, stream);
        }
        if cb == Exl3Codebook::Mul1 && bits_x2 == 12 {
            return KernelArgs::new()
                .p(xh)
                .p(trellis)
                .p(yh)
                .i(t_rows as i32)
                .i(k_dim as i32)
                .i(n_dim as i32)
                .launch(&self.exl3_gemv_6bpw, grid, (128, 1, 1), 0, stream);
        }
        KernelArgs::new()
            .p(xh)
            .p(trellis)
            .p(yh)
            .i(t_rows as i32)
            .i(k_dim as i32)
            .i(n_dim as i32)
            .i(bits_x2 as i32)
            .i(cb as i32)
            .launch(&self.exl3_gemv, grid, (128, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_moe_2bpw_gate_up_swiglu(
        &self,
        stream: &Stream,
        x: u64,
        rec_ptrs: u64,
        tok_ids: u64,
        mid_out: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x)
            .p(rec_ptrs)
            .p(tok_ids)
            .p(mid_out)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .launch(
                &self.exl3_moe_2bpw_gate_up_swiglu,
                ((i_dim / 128) as u32, num_slots as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_moe_2bpw_down_accum(
        &self,
        stream: &Stream,
        mid_in: u64,
        rec_ptrs: u64,
        weights: u64,
        tok_ids: u64,
        out_f32: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(mid_in)
            .p(rec_ptrs)
            .p(weights)
            .p(tok_ids)
            .p(out_f32)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .launch(
                &self.exl3_moe_2bpw_down_accum,
                ((h_dim / 128) as u32, num_slots as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_moe_2bpw_gate_up_swiglu_v2(
        &self,
        stream: &Stream,
        x: u64,
        rec_ptrs: u64,
        tok_ids: u64,
        mid_out: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        debug_assert!(h_dim <= 2048 && h_dim.is_multiple_of(128) && i_dim.is_multiple_of(128));
        KernelArgs::new()
            .p(x)
            .p(rec_ptrs)
            .p(tok_ids)
            .p(mid_out)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .launch(
                &self.exl3_moe_2bpw_gate_up_swiglu_v2,
                ((i_dim / 128) as u32, num_slots as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_moe_2bpw_gate_up_swiglu_sk(
        &self,
        stream: &Stream,
        x: u64,
        rec_ptrs: u64,
        tok_ids: u64,
        mid_out: u64,
        partial_gu: u64,
        barriers: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
        split_k: usize,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        let func = match split_k {
            2 => &self.exl3_moe_2bpw_gate_up_swiglu_sk2,
            4 => &self.exl3_moe_2bpw_gate_up_swiglu_sk4,
            8 => &self.exl3_moe_2bpw_gate_up_swiglu_sk8,
            _ => panic!("unsupported split_k={split_k}"),
        };
        debug_assert!(
            h_dim <= 2048
                && h_dim.is_multiple_of(128 * split_k)
                && i_dim.is_multiple_of(128)
        );
        KernelArgs::new()
            .p(x)
            .p(rec_ptrs)
            .p(tok_ids)
            .p(mid_out)
            .p(partial_gu)
            .p(barriers)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .launch(
                func,
                ((i_dim / 128) as u32, num_slots as u32, split_k as u32),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_moe_2bpw_gate_up_swiglu_sk2(
        &self,
        stream: &Stream,
        x: u64,
        rec_ptrs: u64,
        tok_ids: u64,
        mid_out: u64,
        partial_gu: u64,
        barriers: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
    ) -> EResult<()> {
        self.exl3_moe_2bpw_gate_up_swiglu_sk(
            stream, x, rec_ptrs, tok_ids, mid_out, partial_gu, barriers, num_slots, h_dim, i_dim, 2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_moe_2bpw_down_accum_v2(
        &self,
        stream: &Stream,
        mid_in: u64,
        rec_ptrs: u64,
        weights: u64,
        out_ids: u64,
        out_f32: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
        det_slots: bool,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        debug_assert!(i_dim <= 512 && h_dim.is_multiple_of(128) && i_dim.is_multiple_of(128));
        KernelArgs::new()
            .p(mid_in)
            .p(rec_ptrs)
            .p(weights)
            .p(out_ids)
            .p(out_f32)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .i(i32::from(det_slots))
            .launch(
                &self.exl3_moe_2bpw_down_accum_v2,
                ((h_dim / 128) as u32, num_slots as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_moe_2bpw_grouped_tc_gate_up_swiglu(
        &self,
        stream: &Stream,
        x: u64,
        tiles: u64,
        src_toks: u64,
        dst_rows: u64,
        mid_out: u64,
        num_tiles: usize,
        h_dim: usize,
        i_dim: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x)
            .p(tiles)
            .p(src_toks)
            .p(dst_rows)
            .p(mid_out)
            .i(num_tiles as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .launch(
                &self.exl3_moe_2bpw_grouped_tc_gate_up_swiglu,
                ((i_dim / 128) as u32, num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_moe_2bpw_grouped_tc_down_accum(
        &self,
        stream: &Stream,
        mid_in: u64,
        tiles: u64,
        src_rows: u64,
        dst_toks: u64,
        route_weights: u64,
        out_f32: u64,
        num_tiles: usize,
        h_dim: usize,
        i_dim: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(mid_in)
            .p(tiles)
            .p(src_rows)
            .p(dst_toks)
            .p(route_weights)
            .p(out_f32)
            .i(num_tiles as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .launch(
                &self.exl3_moe_2bpw_grouped_tc_down_accum,
                ((h_dim / 128) as u32, num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_ngram_trellis_decode(
        &self,
        stream: &Stream,
        packed_rows: u64,
        head_bias_f16: u64,
        out_bf16: u64,
        num_rows: usize,
        row_dim: usize,
        k_bits: usize,
        bias_per_row: bool,
    ) -> EResult<()> {
        debug_assert!(row_dim.is_multiple_of(16) && row_dim <= 256);
        let stride = 1 + (row_dim * k_bits) / 16;
        KernelArgs::new()
            .p(packed_rows)
            .p(head_bias_f16)
            .p(out_bf16)
            .i(num_rows as i32)
            .i(row_dim as i32)
            .i(stride as i32)
            .i(k_bits as i32)
            .i(i32::from(bias_per_row))
            .launch(
                &self.exl3_ngram_decode,
                (num_rows as u32, 1, 1),
                (row_dim as u32, 1, 1),
                0,
                stream,
            )
    }

    // ------------------------------------------------------------------------
    // R2 LAMQ Superhuman sm_120a Launchers (all backwards-compatible additions)
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_rtr_gemv_r2(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        lut_f16: u64,
        y: u64,
        order_ptr: u64,
        out_f32: u64,
        softcap: f32,
        m_out: usize,
        n_in: usize,
        spec: RtrSpec,
        rows_per_cta: usize,
        x_rep_stride: usize,
    ) -> EResult<()> {
        let wpr = spec.wpr(n_in);
        debug_assert!(wpr >= 36 && n_in <= 3072 && codes.is_multiple_of(32));
        let rpc = if rows_per_cta >= 32 {
            32usize
        } else if rows_per_cta >= 16 {
            16usize
        } else {
            8usize
        };
        let warps = 8u32;
        let is_pow2_fast = (spec.period_len == 1 && spec.bits_per_period == 2 && n_in.is_multiple_of(16))
            || (spec.period_len == 1 && spec.bits_per_period == 4 && n_in.is_multiple_of(8));
        let (func, smem) = if is_pow2_fast {
            (&self.lamq_rtr_gemv_pow2, 0u32)
        } else {
            (
                &self.lamq_rtr_gemv_r2,
                ((n_in + (n_in >> 6) + 1) * 4).next_multiple_of(16) as u32,
            )
        };
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(lut_f16)
            .p(y)
            .p(order_ptr)
            .p(out_f32)
            .f(softcap)
            .i(m_out as i32)
            .i(n_in as i32)
            .i(wpr as i32)
            .i(spec.period_len as i32)
            .i(spec.bits_per_period as i32)
            .u(spec.packed_period_offs())
            .i(rpc as i32)
            .i(x_rep_stride as i32)
            .u(0u32)
            .launch(
                func,
                (ceil_div(m_out, rpc), 1, 1),
                (warps * 32, 1, 1),
                smem,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_lm_gemv_r2(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        levels: u64,
        y: u64,
        order_ptr: u64,
        out_f32: u64,
        softcap: f32,
        m_out: usize,
        n_in: usize,
        row_bytes: usize,
        bits: usize,
        rows_per_cta: usize,
        x_rep_stride: usize,
    ) -> EResult<()> {
        let rpc = rows_per_cta.max(8);
        let warps = if m_out <= 1024 && rpc <= 16 {
            8u32
        } else {
            (rpc / 4).clamp(2, 8) as u32
        };
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(levels)
            .p(y)
            .p(order_ptr)
            .p(out_f32)
            .f(softcap)
            .i(m_out as i32)
            .i(n_in as i32)
            .i(row_bytes as i32)
            .i(bits as i32)
            .i(rpc as i32)
            .i(x_rep_stride as i32)
            .u(0u32)
            .launch(
                &self.lamq_lm_gemv_r2,
                (ceil_div(m_out, rpc), 1, 1),
                (warps * 32, 1, 1),
                0,
                stream,
            )
    }

    pub fn lamq_f16_lut_to_e4m3(
        &self,
        stream: &Stream,
        lut_f16: u64,
        lut_e4m3: u64,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(lut_f16)
            .p(lut_e4m3)
            .launch(&self.lamq_f16_lut_to_e4m3, (16, 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_unpack_rtr_to_e4m3(
        &self,
        stream: &Stream,
        codes: u64,
        lut_e4m3: u64,
        out_fp8: u64,
        m_out: usize,
        n_in: usize,
        spec: RtrSpec,
    ) -> EResult<()> {
        debug_assert!(n_in.is_multiple_of(16));
        let total_groups = m_out * (n_in / 16);
        KernelArgs::new()
            .p(codes)
            .p(lut_e4m3)
            .p(out_fp8)
            .i(m_out as i32)
            .i(n_in as i32)
            .i(spec.wpr(n_in) as i32)
            .i(spec.period_len as i32)
            .i(spec.bits_per_period as i32)
            .u(spec.packed_period_offs())
            .launch(
                &self.lamq_unpack_rtr_to_e4m3,
                (ceil_div(total_groups, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_unpack_lm_to_e4m3(
        &self,
        stream: &Stream,
        codes: u64,
        levels: u64,
        out_fp8: u64,
        m_out: usize,
        n_in: usize,
        row_bytes: usize,
        bits: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(codes)
            .p(levels)
            .p(out_fp8)
            .i(m_out as i32)
            .i(n_in as i32)
            .i(row_bytes as i32)
            .i(bits as i32)
            .launch(
                &self.lamq_unpack_lm_to_e4m3,
                (ceil_div(m_out, 8), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn lamq_mxfp8_quant_bf16(
        &self,
        stream: &Stream,
        x: u64,
        out_fp8: u64,
        out_scales: u64,
        rows: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(out_fp8)
            .p(out_scales)
            .i(rows as i32)
            .i(k as i32)
            .launch(
                &self.lamq_mxfp8_quant_bf16,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_mxfp8_quant_gather_bf16(
        &self,
        stream: &Stream,
        x: u64,
        src_rows: u64,
        out_fp8: u64,
        out_scales: u64,
        rows_out: usize,
        k: usize,
    ) -> EResult<()> {
        if rows_out == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x)
            .p(src_rows)
            .p(out_fp8)
            .p(out_scales)
            .i(rows_out as i32)
            .i(k as i32)
            .launch(
                &self.lamq_mxfp8_quant_gather_bf16,
                (rows_out as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    pub fn lamq_unpack_wave_rtr_to_e4m3(
        &self,
        stream: &Stream,
        items_ptr: u64,
        m_out: usize,
        n_in: usize,
        num_items: usize,
    ) -> EResult<()> {
        if num_items == 0 {
            return Ok(());
        }
        debug_assert!(n_in.is_multiple_of(128));
        KernelArgs::new()
            .p(items_ptr)
            .i(m_out as i32)
            .i(n_in as i32)
            .i(num_items as i32)
            .launch(
                &self.lamq_unpack_wave_rtr_to_e4m3,
                ((n_in / 128) as u32, ceil_div(m_out, 128), num_items as u32),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_mxfp8_tma_bf16(
        &self,
        stream: &Stream,
        a_fp8: u64,
        a_scales: u64,
        b_fp8: u64,
        w_row_scales: u64,
        out_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        debug_assert!(k.is_multiple_of(128) && n.is_multiple_of(128));
        let use_128 = m >= 128;
        let bm = if use_128 { 128u32 } else { 64u32 };
        let a_map = nemochonk_cuda::encode_tensor_map_2d_u8(
            a_fp8,
            m,
            k,
            bm,
            128,
            nemochonk_cuda::CU_TENSOR_MAP_SWIZZLE_128B,
        )?;
        let b_map = nemochonk_cuda::encode_tensor_map_2d_u8(
            b_fp8,
            n,
            k,
            128,
            128,
            nemochonk_cuda::CU_TENSOR_MAP_SWIZZLE_128B,
        )?;
        let total_tiles = m.div_ceil(bm as usize) * n.div_ceil(128);
        let grid_x = total_tiles.min(48) as u32;
        let (func, smem) = if use_128 {
            (&self.lamq_mxfp8_tma_128x128_3s_bf16, LAMQ_TMA_128X128_3S_SMEM as u32)
        } else {
            (&self.lamq_mxfp8_tma_64x128_3s_bf16, LAMQ_TMA_64X128_3S_SMEM as u32)
        };
        let mut m_i = m as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut a_map = a_map;
        let mut b_map = b_map;
        let mut a_scales = a_scales;
        let mut w_row_scales = w_row_scales;
        let mut out_bf16 = out_bf16;
        let mut params: [*mut std::ffi::c_void; 8] = [
            (&mut a_map as *mut nemochonk_cuda::CUtensorMap).cast(),
            (&mut b_map as *mut nemochonk_cuda::CUtensorMap).cast(),
            (&mut a_scales as *mut u64).cast(),
            (&mut w_row_scales as *mut u64).cast(),
            (&mut out_bf16 as *mut u64).cast(),
            (&mut m_i as *mut i32).cast(),
            (&mut n_i as *mut i32).cast(),
            (&mut k_i as *mut i32).cast(),
        ];
        func.launch((grid_x, 1, 1), (384, 1, 1), smem, Some(stream), &mut params)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_mxfp8_tma_moe(
        &self,
        stream: &Stream,
        a_wave_fp8: u64,
        a_wave_scales: u64,
        a_wave_rows: usize,
        w_wave_fp8: u64,
        w_wave_rows: usize,
        tiles_ptr: u64,
        dst_rows_ptr: u64,
        out_bf16: u64,
        num_tiles: usize,
        n_out: usize,
        k: usize,
        use_bm128: bool,
    ) -> EResult<()> {
        if num_tiles == 0 || a_wave_rows == 0 || w_wave_rows == 0 {
            return Ok(());
        }
        debug_assert!(k.is_multiple_of(128) && n_out.is_multiple_of(128));
        let bm = if use_bm128 { 128u32 } else { 64u32 };
        let mut a_map = nemochonk_cuda::encode_tensor_map_2d_u8(
            a_wave_fp8,
            a_wave_rows,
            k,
            bm,
            128,
            nemochonk_cuda::CU_TENSOR_MAP_SWIZZLE_128B,
        )?;
        let mut b_map = nemochonk_cuda::encode_tensor_map_2d_u8(
            w_wave_fp8,
            w_wave_rows,
            k,
            128,
            128,
            nemochonk_cuda::CU_TENSOR_MAP_SWIZZLE_128B,
        )?;
        let grid_n = n_out.div_ceil(128);
        let grid_x = (num_tiles * grid_n).min(48) as u32;
        let (func, smem) = if use_bm128 {
            (&self.lamq_mxfp8_tma_moe_128x128_3s, LAMQ_TMA_128X128_3S_SMEM as u32)
        } else {
            (&self.lamq_mxfp8_tma_moe_64x128_3s, LAMQ_TMA_64X128_3S_SMEM as u32)
        };
        let mut a_rows_i = a_wave_rows as i32;
        let mut num_tiles_i = num_tiles as i32;
        let mut n_out_i = n_out as i32;
        let mut k_i = k as i32;
        let mut a_wave_scales = a_wave_scales;
        let mut tiles_ptr = tiles_ptr;
        let mut dst_rows_ptr = dst_rows_ptr;
        let mut out_bf16 = out_bf16;
        let mut params: [*mut std::ffi::c_void; 10] = [
            (&mut a_map as *mut nemochonk_cuda::CUtensorMap).cast(),
            (&mut b_map as *mut nemochonk_cuda::CUtensorMap).cast(),
            (&mut a_wave_scales as *mut u64).cast(),
            (&mut tiles_ptr as *mut u64).cast(),
            (&mut dst_rows_ptr as *mut u64).cast(),
            (&mut out_bf16 as *mut u64).cast(),
            (&mut a_rows_i as *mut i32).cast(),
            (&mut num_tiles_i as *mut i32).cast(),
            (&mut n_out_i as *mut i32).cast(),
            (&mut k_i as *mut i32).cast(),
        ];
        func.launch((grid_x, 1, 1), (384, 1, 1), smem, Some(stream), &mut params)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_mxfp8_gemm_qmma(
        &self,
        stream: &Stream,
        x_fp8: u64,
        x_scales: u64,
        w_fp8: u64,
        w_row_scales: u64,
        y: u64,
        order_ptr: u64,
        out_f32: u64,
        vocab_stride: usize,
        softcap: f32,
        t_rows: usize,
        m_out: usize,
        n_in: usize,
    ) -> EResult<()> {
        debug_assert!(n_in.is_multiple_of(128));
        KernelArgs::new()
            .p(x_fp8)
            .p(x_scales)
            .p(w_fp8)
            .p(w_row_scales)
            .p(y)
            .p(order_ptr)
            .p(out_f32)
            .i(vocab_stride as i32)
            .f(softcap)
            .i(t_rows as i32)
            .i(m_out as i32)
            .i(n_in as i32)
            .launch(
                &self.lamq_mxfp8_gemm_qmma,
                (ceil_div(m_out, 64), ceil_div(t_rows, 64), 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    pub fn lamq_discard_l2(&self, stream: &Stream, ptr: u64, n_bytes: usize) -> EResult<()> {
        let lines = n_bytes.div_ceil(128);
        if lines == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(ptr)
            .u(lines as u32)
            .launch(
                &self.lamq_discard_l2,
                (ceil_div(lines, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_rht_kronecker_p72(
        &self,
        stream: &Stream,
        x: u64,
        signs: u64,
        p72_bf16: u64,
        out: u64,
        rows: usize,
        a: usize,
        is_output: bool,
    ) -> EResult<()> {
        debug_assert!(a == 16 || a == 32);
        let smem = (2 * a * 72 * 4) as u32;
        KernelArgs::new()
            .p(x)
            .p(signs)
            .p(p72_bf16)
            .p(out)
            .i(rows as i32)
            .i(a as i32)
            .i(i32::from(is_output))
            .launch(
                &self.lamq_rht_kronecker_p72,
                (rows.min(144) as u32, 1, 1),
                (256, 1, 1),
                smem,
                stream,
            )
    }

    /// Wall #2A: In-kernel fused RTR->E4M3 `SWIZZLE_128B` warp-specialized `QMMA.SF` MoE.
    /// `mode`: `1` = `128x128x128_2s`, `2` = `128x64x128_3s`, `3` = `64x128x128_3s`.
    #[allow(clippy::too_many_arguments)]
    pub fn lamq_mxfp8_fused_rtr_moe(
        &self,
        stream: &Stream,
        a_wave_fp8: u64,
        a_wave_scales: u64,
        a_wave_rows: usize,
        tiles_ptr: u64,
        dst_rows_ptr: u64,
        out_bf16: u64,
        num_tiles: usize,
        n_out: usize,
        k: usize,
        mode: u8,
    ) -> EResult<()> {
        if num_tiles == 0 || a_wave_rows == 0 {
            return Ok(());
        }
        debug_assert!(k.is_multiple_of(128) && n_out.is_multiple_of(128));
        let (bm, bn, func, smem) = match mode {
            1 => (
                128u32,
                128usize,
                &self.lamq_mxfp8_fused_rtr_moe_128x128_2s,
                LAMQ_FUSED_RTR_128X128_2S_SMEM as u32,
            ),
            2 => (
                128u32,
                64usize,
                &self.lamq_mxfp8_fused_rtr_moe_128x64_3s,
                LAMQ_FUSED_RTR_128X64_3S_SMEM as u32,
            ),
            _ => (
                64u32,
                128usize,
                &self.lamq_mxfp8_fused_rtr_moe_64x128_3s,
                LAMQ_FUSED_RTR_64X128_3S_SMEM as u32,
            ),
        };
        let mut a_map = nemochonk_cuda::encode_tensor_map_2d_u8(
            a_wave_fp8,
            a_wave_rows,
            k,
            bm,
            128,
            nemochonk_cuda::CU_TENSOR_MAP_SWIZZLE_128B,
        )?;
        let grid_n = n_out.div_ceil(bn);
        let grid_x = (num_tiles * grid_n).min(48) as u32;
        let mut a_wave_scales = a_wave_scales;
        let mut tiles_ptr = tiles_ptr;
        let mut dst_rows_ptr = dst_rows_ptr;
        let mut out_bf16 = out_bf16;
        let mut a_rows_i = a_wave_rows as i32;
        let mut num_tiles_i = num_tiles as i32;
        let mut n_out_i = n_out as i32;
        let mut k_i = k as i32;
        let mut params: [*mut std::ffi::c_void; 9] = [
            (&mut a_map as *mut nemochonk_cuda::CUtensorMap).cast(),
            (&mut a_wave_scales as *mut u64).cast(),
            (&mut tiles_ptr as *mut u64).cast(),
            (&mut dst_rows_ptr as *mut u64).cast(),
            (&mut out_bf16 as *mut u64).cast(),
            (&mut a_rows_i as *mut i32).cast(),
            (&mut num_tiles_i as *mut i32).cast(),
            (&mut n_out_i as *mut i32).cast(),
            (&mut k_i as *mut i32).cast(),
        ];
        func.launch((grid_x, 1, 1), (384, 1, 1), smem, Some(stream), &mut params)?;
        Ok(())
    }

    /// Wall #2B: V3 zero-IDIV RTR GEMV (`lut_mode`: `1` = `float s_lut`, `2` = `__ldg half`, `3` = `__ldg float`).
    #[allow(clippy::too_many_arguments)]
    pub fn lamq_rtr_gemv_v3(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        lut_f16: u64,
        lut_f32: u64,
        y: u64,
        order_ptr: u64,
        out_f32: u64,
        softcap: f32,
        m: usize,
        n: usize,
        spec: RtrSpec,
        rows_per_cta: usize,
        lut_mode: u8,
    ) -> EResult<()> {
        let func = match lut_mode {
            1 => &self.lamq_rtr_gemv_v3_f32_smem,
            2 => &self.lamq_rtr_gemv_v3_ldg_f16,
            _ => &self.lamq_rtr_gemv_v3_ldg_f32,
        };
        let rpc = rows_per_cta.max(1);
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(lut_f16)
            .p(lut_f32)
            .p(y)
            .p(order_ptr)
            .p(out_f32)
            .f(softcap)
            .i(m as i32)
            .i(n as i32)
            .i(spec.wpr(n) as i32)
            .i(spec.period_len as i32)
            .i(spec.bits_per_period as i32)
            .u(spec.packed_period_offs())
            .i(rpc as i32)
            .launch(func, (ceil_div(m, rpc), 1, 1), (256, 1, 1), 0, stream)
    }

    /// Wall #2B: Multi-row (`1..=8`) RTR GEMV decoding each weight & LUT once across all `t` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn lamq_rtr_gemv_mr(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        lut_f32: u64,
        y: u64,
        order_ptr: u64,
        out_f32: u64,
        vocab_stride: usize,
        softcap: f32,
        t_rows: usize,
        m: usize,
        n: usize,
        spec: RtrSpec,
    ) -> EResult<()> {
        debug_assert!((1..=8).contains(&t_rows) && n <= 3072);
        if t_rows <= 4 {
            if spec.period_len == 1
                && spec.bits_per_period == 2
                && n.is_multiple_of(16)
                && x.is_multiple_of(16)
                && m > 512
            {
                return KernelArgs::new()
                    .p(x)
                    .p(codes)
                    .p(scales)
                    .p(lut_f32)
                    .p(y)
                    .p(order_ptr)
                    .p(out_f32)
                    .i(vocab_stride as i32)
                    .f(softcap)
                    .i(t_rows as i32)
                    .i(m as i32)
                    .i(n as i32)
                    .i(spec.wpr(n) as i32)
                    .launch(
                        &self.lamq_rtr2_gemv_mr4,
                        (ceil_div(m, 48), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                    );
            }
            let rpw6_ok = m > 512
                && matches!(
                    (spec.period_len, spec.bits_per_period),
                    (2, 7) | (1, 3) | (2, 5) | (2, 3) | (4, 9) | (4, 11) | (1, 4) | (1, 5) | (1, 1)
                );
            let (func, rpc) = if rpw6_ok {
                (&self.lamq_rtr_gemv_mr4_rpw6, 48)
            } else {
                (&self.lamq_rtr_gemv_mr4, if m <= 512 { 8 } else { 16 })
            };
            let smem = (n * 8).next_multiple_of(16) as u32;
            return KernelArgs::new()
                .p(x)
                .p(codes)
                .p(scales)
                .p(lut_f32)
                .p(y)
                .p(order_ptr)
                .p(out_f32)
                .i(vocab_stride as i32)
                .f(softcap)
                .i(t_rows as i32)
                .i(m as i32)
                .i(n as i32)
                .i(spec.wpr(n) as i32)
                .i(spec.period_len as i32)
                .i(spec.bits_per_period as i32)
                .u(spec.packed_period_offs())
                .launch(
                    func,
                    (ceil_div(m, rpc), 1, 1),
                    (256, 1, 1),
                    smem,
                    stream,
                );
        }
        let smem = (n * 16).next_multiple_of(16) as u32;
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(lut_f32)
            .p(y)
            .p(order_ptr)
            .p(out_f32)
            .i(vocab_stride as i32)
            .f(softcap)
            .i(t_rows as i32)
            .i(m as i32)
            .i(n as i32)
            .i(spec.wpr(n) as i32)
            .i(spec.period_len as i32)
            .i(spec.bits_per_period as i32)
            .u(spec.packed_period_offs())
            .launch(
                &self.lamq_rtr_gemv_mr,
                (ceil_div(m, 16), 1, 1),
                (256, 1, 1),
                smem,
                stream,
            )
    }

    /// Wall #2B: Multi-row (`1..=8`) Lloyd-Max GEMV decoding each weight once across all `t` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn lamq_lm_gemv_mr(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        levels: u64,
        y: u64,
        order_ptr: u64,
        out_f32: u64,
        vocab_stride: usize,
        softcap: f32,
        t_rows: usize,
        m: usize,
        n: usize,
        row_bytes: usize,
        bits: usize,
    ) -> EResult<()> {
        debug_assert!((1..=8).contains(&t_rows) && n <= 3072);
        if t_rows <= 4 {
            if bits == 8
                && row_bytes == n
                && n.is_multiple_of(16)
                && codes.is_multiple_of(16)
                && x.is_multiple_of(16)
            {
                return KernelArgs::new()
                    .p(x)
                    .p(codes)
                    .p(scales)
                    .p(levels)
                    .p(y)
                    .p(order_ptr)
                    .p(out_f32)
                    .i(vocab_stride as i32)
                    .f(softcap)
                    .i(t_rows as i32)
                    .i(m as i32)
                    .i(n as i32)
                    .launch(
                        &self.lamq_lm8_gemv_mr4,
                        (ceil_div(m, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                    );
            }
            let smem = (n * 8).next_multiple_of(16) as u32;
            return KernelArgs::new()
                .p(x)
                .p(codes)
                .p(scales)
                .p(levels)
                .p(y)
                .p(order_ptr)
                .p(out_f32)
                .i(vocab_stride as i32)
                .f(softcap)
                .i(t_rows as i32)
                .i(m as i32)
                .i(n as i32)
                .i(row_bytes as i32)
                .i(bits as i32)
                .launch(
                    &self.lamq_lm_gemv_mr4,
                    (ceil_div(m, 16), 1, 1),
                    (256, 1, 1),
                    smem,
                    stream,
                );
        }
        let smem = (t_rows * n * 2).next_multiple_of(16) as u32;
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(levels)
            .p(y)
            .p(order_ptr)
            .p(out_f32)
            .i(vocab_stride as i32)
            .f(softcap)
            .i(t_rows as i32)
            .i(m as i32)
            .i(n as i32)
            .i(row_bytes as i32)
            .i(bits as i32)
            .launch(
                &self.lamq_lm_gemv_mr,
                (ceil_div(m, 16), 1, 1),
                (256, 1, 1),
                smem,
                stream,
            )
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use nemochonk_cuda::DeviceBuf;
    use nemochonk_kernels::GpuContext;

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    #[test]
    fn exl3_moe_2bpw_grouped_tc_matches_scalar() {
        let gpu = GpuContext::new().unwrap();
        let stream = &gpu.compute;
        let lb = LowbitSm120Kernels::load().unwrap();

        let t_rows = 20usize;
        let h = 2048usize;
        let i = 512usize;
        let gu_t_bytes = (h / 16) * (i / 16) * 64;
        let dn_t_bytes = (i / 16) * (h / 16) * 64;
        let rec_bytes = 2 * (gu_t_bytes + h * 2 + i * 2) + dn_t_bytes + i * 2 + h * 2;

        // Deterministic synthetic 2-bpw expert record (with realistic FP16 suh/svh ~ 0.1)
        let mut rec = vec![0u8; rec_bytes];
        for (idx, chunk) in rec.chunks_exact_mut(4).enumerate() {
            let v = (idx as u32).wrapping_mul(0x9E37_79B9) ^ 0x5A3C_A5C3;
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        // Overwrite suh/svh with valid small FP16 values (0x3400 = 0.25, 0xB400 = -0.25)
        let mut fill_f16 = |off: usize, count: usize, seed: usize| {
            for k in 0..count {
                let bits: u16 = if (k + seed).is_multiple_of(3) { 0xB400 } else { 0x3400 };
                rec[off + k * 2..off + k * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            }
        };
        let gu_rec = gu_t_bytes + h * 2 + i * 2;
        fill_f16(gu_t_bytes, h, 1);
        fill_f16(gu_t_bytes + h * 2, i, 2);
        fill_f16(gu_rec + gu_t_bytes, h, 3);
        fill_f16(gu_rec + gu_t_bytes + h * 2, i, 4);
        fill_f16(2 * gu_rec + dn_t_bytes, i, 5);
        fill_f16(2 * gu_rec + dn_t_bytes + i * 2, h, 6);

        let d_rec = DeviceBuf::alloc(rec_bytes).unwrap();
        d_rec.copy_from_host(&rec).unwrap();

        let mut x_bf16 = vec![0u16; t_rows * h];
        for r in 0..t_rows {
            for c in 0..h {
                let v = (((r * 31 + c * 17) % 23) as f32 - 11.0) * 0.05;
                x_bf16[r * h + c] = f32_to_bf16(v);
            }
        }
        let d_x = DeviceBuf::alloc(t_rows * h * 2).unwrap();
        d_x.copy_from_host(unsafe {
            std::slice::from_raw_parts(x_bf16.as_ptr() as *const u8, t_rows * h * 2)
        })
        .unwrap();

        let rec_ptrs = vec![d_rec.ptr(); t_rows];
        let tok_ids: Vec<i32> = (0..t_rows as i32).collect();
        let wts: Vec<f32> = (0..t_rows).map(|r| 0.1 + 0.02 * (r as f32)).collect();
        let d_ptrs = DeviceBuf::alloc(t_rows * 8).unwrap();
        let d_tids = DeviceBuf::alloc(t_rows * 4).unwrap();
        let d_wts = DeviceBuf::alloc(t_rows * 4).unwrap();
        d_ptrs
            .copy_from_host(unsafe {
                std::slice::from_raw_parts(rec_ptrs.as_ptr() as *const u8, t_rows * 8)
            })
            .unwrap();
        d_tids
            .copy_from_host(unsafe {
                std::slice::from_raw_parts(tok_ids.as_ptr() as *const u8, t_rows * 4)
            })
            .unwrap();
        d_wts
            .copy_from_host(unsafe {
                std::slice::from_raw_parts(wts.as_ptr() as *const u8, t_rows * 4)
            })
            .unwrap();

        let d_mid_ref = DeviceBuf::alloc(t_rows * i * 2).unwrap();
        let d_out_ref = DeviceBuf::alloc(t_rows * h * 4).unwrap();
        d_out_ref.copy_from_host(&vec![0u8; t_rows * h * 4]).unwrap();

        lb.exl3_moe_2bpw_gate_up_swiglu(
            stream, d_x.ptr(), d_ptrs.ptr(), d_tids.ptr(), d_mid_ref.ptr(), t_rows, h, i,
        )
        .unwrap();
        lb.exl3_moe_2bpw_down_accum(
            stream, d_mid_ref.ptr(), d_ptrs.ptr(), d_wts.ptr(), d_tids.ptr(), d_out_ref.ptr(),
            t_rows, h, i,
        )
        .unwrap();

        let tile = Exl3MoeTile {
            rec_ptr: d_rec.ptr(),
            tile_start: 0,
            tile_len: t_rows as i32,
        };
        let d_tiles = DeviceBuf::alloc(std::mem::size_of::<Exl3MoeTile>()).unwrap();
        d_tiles
            .copy_from_host(unsafe {
                std::slice::from_raw_parts(
                    &tile as *const Exl3MoeTile as *const u8,
                    std::mem::size_of::<Exl3MoeTile>(),
                )
            })
            .unwrap();
        let d_mid_tc = DeviceBuf::alloc(t_rows * i * 2).unwrap();
        let d_out_tc = DeviceBuf::alloc(t_rows * h * 4).unwrap();
        d_out_tc.copy_from_host(&vec![0u8; t_rows * h * 4]).unwrap();

        lb.exl3_moe_2bpw_grouped_tc_gate_up_swiglu(
            stream, d_x.ptr(), d_tiles.ptr(), d_tids.ptr(), d_tids.ptr(), d_mid_tc.ptr(), 1, h, i,
        )
        .unwrap();
        lb.exl3_moe_2bpw_grouped_tc_down_accum(
            stream, d_mid_tc.ptr(), d_tiles.ptr(), d_tids.ptr(), d_tids.ptr(), d_wts.ptr(),
            d_out_tc.ptr(), 1, h, i,
        )
        .unwrap();
        stream.synchronize().unwrap();

        let mut mid_ref = vec![0u16; t_rows * i];
        let mut mid_tc = vec![0u16; t_rows * i];
        d_mid_ref
            .copy_to_host(unsafe {
                std::slice::from_raw_parts_mut(mid_ref.as_mut_ptr() as *mut u8, t_rows * i * 2)
            })
            .unwrap();
        d_mid_tc
            .copy_to_host(unsafe {
                std::slice::from_raw_parts_mut(mid_tc.as_mut_ptr() as *mut u8, t_rows * i * 2)
            })
            .unwrap();
        let mut max_mid_diff = 0.0f32;
        for idx in 0..t_rows * i {
            let d = (bf16_to_f32(mid_ref[idx]) - bf16_to_f32(mid_tc[idx])).abs();
            if d > max_mid_diff {
                max_mid_diff = d;
            }
        }

        let mut out_ref = vec![0.0f32; t_rows * h];
        let mut out_tc = vec![0.0f32; t_rows * h];
        d_out_ref
            .copy_to_host(unsafe {
                std::slice::from_raw_parts_mut(out_ref.as_mut_ptr() as *mut u8, t_rows * h * 4)
            })
            .unwrap();
        d_out_tc
            .copy_to_host(unsafe {
                std::slice::from_raw_parts_mut(out_tc.as_mut_ptr() as *mut u8, t_rows * h * 4)
            })
            .unwrap();
        let mut max_out_diff = 0.0f32;
        for idx in 0..t_rows * h {
            let d = (out_ref[idx] - out_tc[idx]).abs();
            if d > max_out_diff {
                max_out_diff = d;
            }
        }
        eprintln!("max_mid_diff={max_mid_diff:.6} max_out_diff={max_out_diff:.6}");
        assert!(max_mid_diff < 0.05, "mid mismatch: {max_mid_diff}");
        assert!(max_out_diff < 0.05, "out mismatch: {max_out_diff}");

        // Also verify exl3_gemm_f16_tc (BM=128, BN=64) vs exl3_gemv for T=20 and bits_x2 in {4, 10, 12}
        for &bits_x2 in &[4usize, 10, 12] {
            let k_dim = 2048usize;
            let n_dim = 512usize;
            let words = 4 * bits_x2;
            let n_tiles = (k_dim / 16) * (n_dim / 16);
            let trellis: Vec<u32> = (0..n_tiles * words)
                .map(|j| (j as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_1234)
                .collect();
            let d_t = DeviceBuf::alloc(trellis.len() * 4).unwrap();
            d_t.copy_from_host(unsafe {
                std::slice::from_raw_parts(trellis.as_ptr() as *const u8, trellis.len() * 4)
            })
            .unwrap();
            let d_y_tc = DeviceBuf::alloc(t_rows * n_dim * 2).unwrap();
            let d_y_gv = DeviceBuf::alloc(t_rows * n_dim * 2).unwrap();
            // TC path (t_rows = 20 >= 8)
            lb.exl3_gemv(stream, d_x.ptr(), d_t.ptr(), d_y_tc.ptr(), t_rows, k_dim, n_dim, bits_x2, Exl3Codebook::Mul1).unwrap();
            // Scalar GEMV path (1 row at a time, t_rows = 1 < 8)
            for r in 0..t_rows {
                lb.exl3_gemv(
                    stream,
                    d_x.ptr() + (r * k_dim * 2) as u64,
                    d_t.ptr(),
                    d_y_gv.ptr() + (r * n_dim * 2) as u64,
                    1,
                    k_dim,
                    n_dim,
                    bits_x2,
                    Exl3Codebook::Mul1,
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let mut y_tc = vec![0u16; t_rows * n_dim];
            let mut y_gv = vec![0u16; t_rows * n_dim];
            d_y_tc.copy_to_host(unsafe {
                std::slice::from_raw_parts_mut(y_tc.as_mut_ptr() as *mut u8, y_tc.len() * 2)
            }).unwrap();
            d_y_gv.copy_to_host(unsafe {
                std::slice::from_raw_parts_mut(y_gv.as_mut_ptr() as *mut u8, y_gv.len() * 2)
            }).unwrap();
            let mut mdiff = 0.0f32;
            for idx in 0..y_tc.len() {
                mdiff = mdiff.max((bf16_to_f32(y_tc[idx]) - bf16_to_f32(y_gv[idx])).abs());
            }
            eprintln!("exl3_gemm_f16_tc bits_x2={bits_x2}: max_diff={mdiff:.6}");
            assert!(mdiff < 0.30, "exl3_gemm_f16_tc mismatch bits_x2={bits_x2}: {mdiff}");
        }
    }

    #[test]
    fn exl3_moe_2bpw_v2_and_sk2_match_v1() {
        let gpu = GpuContext::new().unwrap();
        let stream = &gpu.compute;
        let lb = LowbitSm120Kernels::load().unwrap();

        let h = 2048usize;
        let i = 512usize;
        let gu_t_bytes = (h / 16) * (i / 16) * 64;
        let dn_t_bytes = (i / 16) * (h / 16) * 64;
        let gu_rec = gu_t_bytes + h * 2 + i * 2;
        let rec_bytes = 2 * gu_rec + dn_t_bytes + i * 2 + h * 2;

        let mut rec = vec![0u8; rec_bytes];
        for (idx, chunk) in rec.chunks_exact_mut(4).enumerate() {
            let v = (idx as u32).wrapping_mul(0x9E37_79B9) ^ 0x5A3C_A5C3;
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        let mut fill_f16 = |off: usize, count: usize, seed: usize| {
            for k in 0..count {
                let bits: u16 = if (k + seed).is_multiple_of(3) { 0xB400 } else { 0x3400 };
                rec[off + k * 2..off + k * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            }
        };
        fill_f16(gu_t_bytes, h, 1);
        fill_f16(gu_t_bytes + h * 2, i, 2);
        fill_f16(gu_rec + gu_t_bytes, h, 3);
        fill_f16(gu_rec + gu_t_bytes + h * 2, i, 4);
        fill_f16(2 * gu_rec + dn_t_bytes, i, 5);
        fill_f16(2 * gu_rec + dn_t_bytes + i * 2, h, 6);
        let d_rec = DeviceBuf::alloc(rec_bytes).unwrap();
        d_rec.copy_from_host(&rec).unwrap();

        for &num_slots in &[8usize, 32usize] {
            let t_rows = num_slots / 8;
            let mut x_bf16 = vec![0u16; t_rows * h];
            for r in 0..t_rows {
                for c in 0..h {
                    let v = (((r * 31 + c * 17) % 23) as f32 - 11.0) * 0.05;
                    x_bf16[r * h + c] = f32_to_bf16(v);
                }
            }
            let d_x = DeviceBuf::alloc(t_rows * h * 2).unwrap();
            d_x.copy_from_host(unsafe {
                std::slice::from_raw_parts(x_bf16.as_ptr() as *const u8, x_bf16.len() * 2)
            })
            .unwrap();
            let rec_ptrs = vec![d_rec.ptr(); num_slots];
            let tok_ids: Vec<i32> = (0..num_slots).map(|s| (s / 8) as i32).collect();
            let out_ids: Vec<i32> = (0..num_slots as i32).collect();
            let wts: Vec<f32> = (0..num_slots).map(|s| 0.08 + 0.015 * (s as f32)).collect();
            let d_ptrs = DeviceBuf::alloc(num_slots * 8).unwrap();
            let d_tids = DeviceBuf::alloc(num_slots * 4).unwrap();
            let d_oids = DeviceBuf::alloc(num_slots * 4).unwrap();
            let d_wts = DeviceBuf::alloc(num_slots * 4).unwrap();
            d_ptrs.copy_from_host(unsafe {
                std::slice::from_raw_parts(rec_ptrs.as_ptr() as *const u8, num_slots * 8)
            }).unwrap();
            d_tids.copy_from_host(unsafe {
                std::slice::from_raw_parts(tok_ids.as_ptr() as *const u8, num_slots * 4)
            }).unwrap();
            d_oids.copy_from_host(unsafe {
                std::slice::from_raw_parts(out_ids.as_ptr() as *const u8, num_slots * 4)
            }).unwrap();
            d_wts.copy_from_host(unsafe {
                std::slice::from_raw_parts(wts.as_ptr() as *const u8, num_slots * 4)
            }).unwrap();

            let d_mid_v1 = DeviceBuf::alloc(num_slots * i * 2).unwrap();
            let d_mid_v2 = DeviceBuf::alloc(num_slots * i * 2).unwrap();
            let d_mid_sk2 = DeviceBuf::alloc(num_slots * i * 2).unwrap();
            let d_out_v1 = DeviceBuf::alloc(t_rows * h * 4).unwrap();
            let d_out_v2 = DeviceBuf::alloc(t_rows * h * 4).unwrap();
            let d_out_det = DeviceBuf::alloc(num_slots * h * 4).unwrap();
            d_out_v1.copy_from_host(&vec![0u8; t_rows * h * 4]).unwrap();
            d_out_v2.copy_from_host(&vec![0u8; t_rows * h * 4]).unwrap();

            let d_partial = DeviceBuf::alloc(num_slots * (i / 128) * 8 * 256 * 4).unwrap();
            let d_bar = DeviceBuf::alloc(num_slots * (i / 128) * 4).unwrap();
            d_bar.copy_from_host(&vec![0u8; num_slots * (i / 128) * 4]).unwrap();

            lb.exl3_moe_2bpw_gate_up_swiglu(
                stream, d_x.ptr(), d_ptrs.ptr(), d_tids.ptr(), d_mid_v1.ptr(), num_slots, h, i,
            ).unwrap();
            lb.exl3_moe_2bpw_down_accum(
                stream, d_mid_v1.ptr(), d_ptrs.ptr(), d_wts.ptr(), d_tids.ptr(), d_out_v1.ptr(),
                num_slots, h, i,
            ).unwrap();
            lb.exl3_moe_2bpw_gate_up_swiglu_v2(
                stream, d_x.ptr(), d_ptrs.ptr(), d_tids.ptr(), d_mid_v2.ptr(), num_slots, h, i,
            ).unwrap();
            lb.exl3_moe_2bpw_down_accum_v2(
                stream, d_mid_v2.ptr(), d_ptrs.ptr(), d_wts.ptr(), d_tids.ptr(), d_out_v2.ptr(),
                num_slots, h, i, false,
            ).unwrap();
            for &sk in &[2usize, 4, 8] {
                lb.exl3_moe_2bpw_gate_up_swiglu_sk(
                    stream, d_x.ptr(), d_ptrs.ptr(), d_tids.ptr(), d_mid_sk2.ptr(),
                    d_partial.ptr(), d_bar.ptr(), num_slots, h, i, sk,
                ).unwrap();
                lb.exl3_moe_2bpw_gate_up_swiglu_sk(
                    stream, d_x.ptr(), d_ptrs.ptr(), d_tids.ptr(), d_mid_sk2.ptr(),
                    d_partial.ptr(), d_bar.ptr(), num_slots, h, i, sk,
                ).unwrap();
                stream.synchronize().unwrap();
                let mut bar_after = vec![0u32; num_slots * (i / 128)];
                d_bar.copy_to_host(unsafe {
                    std::slice::from_raw_parts_mut(bar_after.as_mut_ptr() as *mut u8, bar_after.len() * 4)
                }).unwrap();
                assert!(bar_after.iter().all(|&b| b == 0), "sk{sk} barrier did not self-reset");
                let mut ms = vec![0u16; num_slots * i];
                let mut m1 = vec![0u16; num_slots * i];
                d_mid_sk2.copy_to_host(unsafe {
                    std::slice::from_raw_parts_mut(ms.as_mut_ptr() as *mut u8, ms.len() * 2)
                }).unwrap();
                d_mid_v1.copy_to_host(unsafe {
                    std::slice::from_raw_parts_mut(m1.as_mut_ptr() as *mut u8, m1.len() * 2)
                }).unwrap();
                let dms = m1.iter().zip(ms.iter()).fold(0.0f32, |acc, (&a, &b)| acc.max((bf16_to_f32(a) - bf16_to_f32(b)).abs()));
                eprintln!("slots={num_slots} sk={sk}: mid_diff={dms:.6}");
                assert!(dms < 0.02, "mid sk{sk} mismatch: {dms}");
            }
            lb.exl3_moe_2bpw_down_accum_v2(
                stream, d_mid_sk2.ptr(), d_ptrs.ptr(), d_wts.ptr(), d_oids.ptr(), d_out_det.ptr(),
                num_slots, h, i, true,
            ).unwrap();
            stream.synchronize().unwrap();

            let read_bf16 = |buf: &DeviceBuf, n: usize| {
                let mut v = vec![0u16; n];
                buf.copy_to_host(unsafe {
                    std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 2)
                }).unwrap();
                v
            };
            let read_f32 = |buf: &DeviceBuf, n: usize| {
                let mut v = vec![0.0f32; n];
                buf.copy_to_host(unsafe {
                    std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4)
                }).unwrap();
                v
            };
            let m1 = read_bf16(&d_mid_v1, num_slots * i);
            let m2 = read_bf16(&d_mid_v2, num_slots * i);
            let ms = read_bf16(&d_mid_sk2, num_slots * i);
            let o1 = read_f32(&d_out_v1, t_rows * h);
            let o2 = read_f32(&d_out_v2, t_rows * h);
            let od = read_f32(&d_out_det, num_slots * h);
            let bar_after = {
                let mut v = vec![0u32; num_slots * (i / 128)];
                d_bar.copy_to_host(unsafe {
                    std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4)
                }).unwrap();
                v
            };
            assert!(bar_after.iter().all(|&b| b == 0), "sk2 barrier did not self-reset: {bar_after:?}");

            let mut dm2 = 0.0f32;
            let mut dms = 0.0f32;
            for k in 0..m1.len() {
                dm2 = dm2.max((bf16_to_f32(m1[k]) - bf16_to_f32(m2[k])).abs());
                dms = dms.max((bf16_to_f32(m1[k]) - bf16_to_f32(ms[k])).abs());
            }
            let mut do2 = 0.0f32;
            let mut dod = 0.0f32;
            for r in 0..t_rows {
                for c in 0..h {
                    do2 = do2.max((o1[r * h + c] - o2[r * h + c]).abs());
                    let mut sum = 0.0f32;
                    for s in 0..8 {
                        sum += od[(r * 8 + s) * h + c];
                    }
                    dod = dod.max((o1[r * h + c] - sum).abs());
                }
            }
            eprintln!("slots={num_slots}: mid_v2={dm2:.6} mid_sk2={dms:.6} out_v2={do2:.6} out_det={dod:.6}");
            assert!(dm2 < 0.02, "mid v2 mismatch: {dm2}");
            assert!(dms < 0.02, "mid sk2 mismatch: {dms}");
            assert!(do2 < 0.05, "out v2 mismatch: {do2}");
            assert!(dod < 0.05, "out det mismatch: {dod}");
        }
    }

    #[test]
    #[ignore]
    fn bench_exl3_moe_2bpw_v1_vs_v2() {
        let gpu = GpuContext::new().unwrap();
        let stream = &gpu.compute;
        let lb = LowbitSm120Kernels::load().unwrap();

        let h = 2048usize;
        let i = 512usize;
        let gu_t_bytes = (h / 16) * (i / 16) * 64;
        let dn_t_bytes = (i / 16) * (h / 16) * 64;
        let gu_rec = gu_t_bytes + h * 2 + i * 2;
        let rec_bytes = 2 * gu_rec + dn_t_bytes + i * 2 + h * 2;
        let n_exp = 96usize; // ~77 MB > 48 MB RTX 5070 L2 -> true cold GDDR7!
        let mut recs = vec![0u8; n_exp * rec_bytes];
        for (idx, chunk) in recs.chunks_exact_mut(4).enumerate() {
            let v = (idx as u32).wrapping_mul(0x9E37_79B9) ^ 0x5A3C_A5C3;
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        let d_recs = DeviceBuf::alloc(recs.len()).unwrap();
        d_recs.copy_from_host(&recs).unwrap();

        for &num_slots in &[8usize, 32usize] {
            let t_rows = num_slots / 8;
            let d_x = DeviceBuf::alloc(t_rows * h * 2).unwrap();
            let d_mid = DeviceBuf::alloc(num_slots * i * 2).unwrap();
            let d_out = DeviceBuf::alloc(num_slots * h * 4).unwrap();
            let x_init = vec![0x3F80u16; t_rows * h];
            d_x.copy_from_host(unsafe {
                std::slice::from_raw_parts(x_init.as_ptr() as *const u8, x_init.len() * 2)
            }).unwrap();
            d_out.copy_from_host(&vec![0u8; num_slots * h * 4]).unwrap();

            let n_sets = n_exp / num_slots;
            let mut d_ptrs_sets = Vec::with_capacity(n_sets);
            for s in 0..n_sets {
                let ptrs: Vec<u64> = (0..num_slots)
                    .map(|k| d_recs.ptr() + ((s * num_slots + k) * rec_bytes) as u64)
                    .collect();
                let b = DeviceBuf::alloc(num_slots * 8).unwrap();
                b.copy_from_host(unsafe {
                    std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, num_slots * 8)
                }).unwrap();
                d_ptrs_sets.push(b);
            }
            let tids: Vec<i32> = (0..num_slots).map(|k| (k / 8) as i32).collect();
            let oids: Vec<i32> = (0..num_slots as i32).collect();
            let wts = vec![0.125f32; num_slots];
            let d_tids = DeviceBuf::alloc(num_slots * 4).unwrap();
            let d_oids = DeviceBuf::alloc(num_slots * 4).unwrap();
            let d_wts = DeviceBuf::alloc(num_slots * 4).unwrap();
            d_tids.copy_from_host(unsafe {
                std::slice::from_raw_parts(tids.as_ptr() as *const u8, num_slots * 4)
            }).unwrap();
            d_oids.copy_from_host(unsafe {
                std::slice::from_raw_parts(oids.as_ptr() as *const u8, num_slots * 4)
            }).unwrap();
            d_wts.copy_from_host(unsafe {
                std::slice::from_raw_parts(wts.as_ptr() as *const u8, num_slots * 4)
            }).unwrap();

            let d_partial = DeviceBuf::alloc(num_slots * (i / 128) * 8 * 256 * 4).unwrap();
            let d_bar = DeviceBuf::alloc(num_slots * (i / 128) * 4).unwrap();
            d_bar.copy_from_host(&vec![0u8; num_slots * (i / 128) * 4]).unwrap();

            let iters = 160usize;
            let bench = |name: &str, f: &dyn Fn(u64)| {
                for w in 0..16 {
                    f(d_ptrs_sets[w % n_sets].ptr());
                }
                stream.synchronize().unwrap();
                let mut best_us = f64::INFINITY;
                for _ in 0..4 {
                    let t0 = std::time::Instant::now();
                    for k in 0..iters {
                        f(d_ptrs_sets[k % n_sets].ptr());
                    }
                    stream.synchronize().unwrap();
                    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    best_us = best_us.min(us);
                }
                eprintln!("EXL3_MOE_BENCH slots={num_slots:2} {name:18}: {best_us:6.2} us");
            };

            let gu_bytes = (num_slots * 2 * gu_t_bytes) as f64;
            let dn_bytes = (num_slots * dn_t_bytes) as f64;
            let _ = (gu_bytes, dn_bytes);
            bench("gu_v1", &|p| lb.exl3_moe_2bpw_gate_up_swiglu(stream, d_x.ptr(), p, d_tids.ptr(), d_mid.ptr(), num_slots, h, i).unwrap());
            bench("gu_v2", &|p| lb.exl3_moe_2bpw_gate_up_swiglu_v2(stream, d_x.ptr(), p, d_tids.ptr(), d_mid.ptr(), num_slots, h, i).unwrap());
            bench("gu_sk2", &|p| lb.exl3_moe_2bpw_gate_up_swiglu_sk(stream, d_x.ptr(), p, d_tids.ptr(), d_mid.ptr(), d_partial.ptr(), d_bar.ptr(), num_slots, h, i, 2).unwrap());
            bench("gu_sk4", &|p| lb.exl3_moe_2bpw_gate_up_swiglu_sk(stream, d_x.ptr(), p, d_tids.ptr(), d_mid.ptr(), d_partial.ptr(), d_bar.ptr(), num_slots, h, i, 4).unwrap());
            bench("gu_sk8", &|p| lb.exl3_moe_2bpw_gate_up_swiglu_sk(stream, d_x.ptr(), p, d_tids.ptr(), d_mid.ptr(), d_partial.ptr(), d_bar.ptr(), num_slots, h, i, 8).unwrap());
            bench("dn_v1", &|p| lb.exl3_moe_2bpw_down_accum(stream, d_mid.ptr(), p, d_wts.ptr(), d_tids.ptr(), d_out.ptr(), num_slots, h, i).unwrap());
            bench("dn_v2_red", &|p| lb.exl3_moe_2bpw_down_accum_v2(stream, d_mid.ptr(), p, d_wts.ptr(), d_tids.ptr(), d_out.ptr(), num_slots, h, i, false).unwrap());
            bench("dn_v2_det", &|p| lb.exl3_moe_2bpw_down_accum_v2(stream, d_mid.ptr(), p, d_wts.ptr(), d_oids.ptr(), d_out.ptr(), num_slots, h, i, true).unwrap());
            bench("pair_v1", &|p| {
                lb.exl3_moe_2bpw_gate_up_swiglu(stream, d_x.ptr(), p, d_tids.ptr(), d_mid.ptr(), num_slots, h, i).unwrap();
                lb.exl3_moe_2bpw_down_accum(stream, d_mid.ptr(), p, d_wts.ptr(), d_tids.ptr(), d_out.ptr(), num_slots, h, i).unwrap();
            });
            bench("pair_v2_det", &|p| {
                lb.exl3_moe_2bpw_gate_up_swiglu_v2(stream, d_x.ptr(), p, d_tids.ptr(), d_mid.ptr(), num_slots, h, i).unwrap();
                lb.exl3_moe_2bpw_down_accum_v2(stream, d_mid.ptr(), p, d_wts.ptr(), d_oids.ptr(), d_out.ptr(), num_slots, h, i, true).unwrap();
            });
            bench("pair_sk2_det", &|p| {
                lb.exl3_moe_2bpw_gate_up_swiglu_sk(stream, d_x.ptr(), p, d_tids.ptr(), d_mid.ptr(), d_partial.ptr(), d_bar.ptr(), num_slots, h, i, 2).unwrap();
                lb.exl3_moe_2bpw_down_accum_v2(stream, d_mid.ptr(), p, d_wts.ptr(), d_oids.ptr(), d_out.ptr(), num_slots, h, i, true).unwrap();
            });
            bench("pair_sk4_det", &|p| {
                lb.exl3_moe_2bpw_gate_up_swiglu_sk(stream, d_x.ptr(), p, d_tids.ptr(), d_mid.ptr(), d_partial.ptr(), d_bar.ptr(), num_slots, h, i, 4).unwrap();
                lb.exl3_moe_2bpw_down_accum_v2(stream, d_mid.ptr(), p, d_wts.ptr(), d_oids.ptr(), d_out.ptr(), num_slots, h, i, true).unwrap();
            });
            bench("pair_sk8_det", &|p| {
                lb.exl3_moe_2bpw_gate_up_swiglu_sk(stream, d_x.ptr(), p, d_tids.ptr(), d_mid.ptr(), d_partial.ptr(), d_bar.ptr(), num_slots, h, i, 8).unwrap();
                lb.exl3_moe_2bpw_down_accum_v2(stream, d_mid.ptr(), p, d_wts.ptr(), d_oids.ptr(), d_out.ptr(), num_slots, h, i, true).unwrap();
            });
        }
    }
}
