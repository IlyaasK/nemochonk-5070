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

pub struct LowbitSm120Kernels {
    _module: Module,
    lamq_rht_sylvester: Function,
    lamq_rht_kronecker: Function,
    lamq_rtr_gemv: Function,
    lamq_ht_gemv: Function,
    lamq_lm_gemv: Function,
    lamq_q4_g64_gemv: Function,
    lamq_nvfp4_passthrough: Function,
    exl3_had128: Function,
    exl3_reconstruct_f16: Function,
    exl3_reconstruct_i8: Function,
    exl3_gemv: Function,
    exl3_ngram_decode: Function,
}

impl LowbitSm120Kernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(LOWBIT_SM120_CUBIN)?;
        let lamq_rht_sylvester = module.function("lamq_rht_sylvester_bf16_kernel")?;
        lamq_rht_sylvester.set_max_dynamic_shared(65_536)?;
        let lamq_rht_kronecker = module.function("lamq_rht_kronecker_bf16_kernel")?;
        // Up to N=6144 * 2 * 4B = 49,152 B dynamic shared memory (opt-in on sm_120a for >48 KiB)
        lamq_rht_kronecker.set_max_dynamic_shared(65_536)?;
        Ok(LowbitSm120Kernels {
            lamq_rht_sylvester,
            lamq_rht_kronecker,
            lamq_rtr_gemv: module.function("lamq_rtr_gemv_bf16_kernel")?,
            lamq_ht_gemv: module.function("lamq_ht_gemv_bf16_kernel")?,
            lamq_lm_gemv: module.function("lamq_lm_gemv_bf16_kernel")?,
            lamq_q4_g64_gemv: module.function("lamq_q4_g64_gemv_bf16_kernel")?,
            lamq_nvfp4_passthrough: module.function("lamq_nvfp4_passthrough_gemv_bf16_kernel")?,
            exl3_had128: module.function("exl3_had128_bf16_kernel")?,
            exl3_reconstruct_f16: module.function("exl3_reconstruct_tiles_f16_kernel")?,
            exl3_reconstruct_i8: module.function("exl3_reconstruct_int8_tiles_kernel")?,
            exl3_gemv: module.function("exl3_gemv_bf16_kernel")?,
            exl3_ngram_decode: module.function("exl3_ngram_trellis_decode_kernel")?,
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
                (rows as u32, 1, 1),
                (256, 1, 1),
                smem,
                stream,
            )
    }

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
                (ceil_div(m_out, 16), ceil_div(t_rows, 4), 1),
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
        KernelArgs::new()
            .p(xh)
            .p(trellis)
            .p(yh)
            .i(t_rows as i32)
            .i(k_dim as i32)
            .i(n_dim as i32)
            .i(bits_x2 as i32)
            .i(cb as i32)
            .launch(
                &self.exl3_gemv,
                ((n_dim / 16) as u32, t_rows as u32, 1),
                (32, 1, 1),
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
}
