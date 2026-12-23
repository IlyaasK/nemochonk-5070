//! Typed safe CUDA Driver API wrappers for `csrc/bark_sm120.cu`.

use nemochonk_cuda::{Function, Module, Stream, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, Device};
use nemochonk_kernels::{EResult, KernelArgs};

pub const BARK_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/bark_sm120.cubin"));

pub const BF16_GEMM_128_SMEM: u32 = 3 * (128 * 4 + 128 * 4) * 16; // 49,152 B
pub const MXFP8_GEMM_128_SMEM: u32 = 2 * ((128 * 4 + 128 * 4) * 16 + (128 + 128) * 4); // 34,816 B (2 CTAs/SM!)
pub const MXFP8_GEMM_128X128X128_SMEM: u32 = 2 * ((128 * 8 + 128 * 8) * 16 + (128 + 128) * 4); // 67,584 B
pub const MXFP8_GEMM_64_SMEM: u32 = 3 * ((64 * 4 + 64 * 4) * 16 + (64 + 64) * 4); // 26,112 B
pub const FLASH_ATTN_SMEM: u32 = (64 * 16 + 64 * 16 + 64 * 16) * 16; // 49,152 B

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TdtFp8Ptrs {
    pub emb: u64,
    pub w_ih0: u64,
    pub s_ih0: u64,
    pub w_hh0: u64,
    pub s_hh0: u64,
    pub b0: u64,
    pub w_ih1: u64,
    pub s_ih1: u64,
    pub w_hh1: u64,
    pub s_hh1: u64,
    pub b1: u64,
    pub proj_w: u64,
    pub proj_s: u64,
    pub proj_b: u64,
    pub joint_w: u64,
    pub joint_s: u64,
    pub joint_b: u64,
}

pub const ACT_NONE: i32 = 0;
pub const ACT_SILU: i32 = 1;
pub const ACT_BIAS: i32 = 2;
pub const ACT_BIAS_SILU: i32 = 3;

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

pub struct BarkSm120Kernels {
    _module: Module,
    stft_mel: Function,
    mel_norm: Function,
    sub_conv0: Function,
    sub_dw: Function,
    sub_pw: Function,
    tcf_to_tfc: Function,
    tfc_to_tcf_bias_relu: Function,
    rel_pos_embed: Function,
    layernorm: Function,
    residual_scale_ln: Function,
    residual_scale_add: Function,
    glu_mask: Function,
    conv_dw_bn_silu: Function,
    bf16_gemm_128: Function,
    bf16_gemm_64: Function,
    levels2_gemm_64: Function,
    levels2_gemm_128: Function,
    mxfp8_quant: Function,
    mxfp8_gemm_128: Function,
    mxfp8_gemm_128x128x128: Function,
    mxfp8_gemm_64: Function,
    rel_bd_hmma: Function,
    rel_flash_attn: Function,
    tdt_greedy_decode: Function,
    quant_bf16_row_fp8: Function,
    tdt_greedy_decode_fp8: Function,
    quant_bf16_row_i8: Function,
    tdt_greedy_decode_i8_dp4a: Function,
    pub max_tdt_ctas: u32,
}

impl BarkSm120Kernels {
    pub fn load(dev: &Device) -> EResult<Self> {
        let module = Module::load_data(BARK_SM120_CUBIN)?;
        let bf16_gemm_128 = module.function("bark_bf16_gemm_128x128_kernel")?;
        bf16_gemm_128.set_max_dynamic_shared(BF16_GEMM_128_SMEM as i32)?;
        let mxfp8_gemm_128 = module.function("bark_mxfp8_gemm_128x128_kernel")?;
        mxfp8_gemm_128.set_max_dynamic_shared(MXFP8_GEMM_128_SMEM as i32)?;
        let mxfp8_gemm_128x128x128 = module.function("bark_mxfp8_gemm_128x128x128_kernel")?;
        mxfp8_gemm_128x128x128.set_max_dynamic_shared(MXFP8_GEMM_128X128X128_SMEM as i32)?;
        let mxfp8_gemm_64 = module.function("bark_mxfp8_gemm_64x64_kernel")?;
        mxfp8_gemm_64.set_max_dynamic_shared(MXFP8_GEMM_64_SMEM as i32)?;
        let rel_flash_attn = module.function("bark_rel_flash_attn_hmma_kernel")?;
        rel_flash_attn.set_max_dynamic_shared(FLASH_ATTN_SMEM as i32)?;
        let sm_count = dev.attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let max_tdt_ctas = (sm_count.max(1) as u32).min(48);

        Ok(Self {
            stft_mel: module.function("bark_stft_mel_kernel")?,
            mel_norm: module.function("bark_mel_norm_kernel")?,
            sub_conv0: module.function("bark_subsampling_conv0_relu_kernel")?,
            sub_dw: module.function("bark_subsampling_dw_conv_kernel")?,
            sub_pw: module.function("bark_subsampling_pw_relu_kernel")?,
            tcf_to_tfc: module.function("bark_tcf_to_tfc_bf16_kernel")?,
            tfc_to_tcf_bias_relu: module.function("bark_tfc_to_tcf_bias_relu_bf16_kernel")?,
            rel_pos_embed: module.function("bark_rel_pos_embed_kernel")?,
            layernorm: module.function("bark_layernorm_bf16_kernel")?,
            residual_scale_ln: module.function("bark_residual_scale_layernorm_bf16_kernel")?,
            residual_scale_add: module.function("bark_residual_scale_add_bf16_kernel")?,
            glu_mask: module.function("bark_glu_mask_bf16_kernel")?,
            conv_dw_bn_silu: module.function("bark_conv_dw_bn_silu_bf16_kernel")?,
            bf16_gemm_128,
            bf16_gemm_64: module.function("bark_bf16_gemm_64x64_kernel")?,
            levels2_gemm_64: module.function("bark_levels2_gemm_64x64_kernel")?,
            levels2_gemm_128: module.function("bark_levels2_gemm_128x128_kernel")?,
            mxfp8_quant: module.function("bark_mxfp8_quant_bf16_kernel")?,
            mxfp8_gemm_128,
            mxfp8_gemm_128x128x128,
            mxfp8_gemm_64,
            rel_bd_hmma: module.function("bark_rel_bd_hmma_kernel")?,
            rel_flash_attn,
            tdt_greedy_decode: module.function("bark_tdt_greedy_decode_kernel")?,
            quant_bf16_row_fp8: module.function("bark_quant_bf16_row_to_fp8_kernel")?,
            tdt_greedy_decode_fp8: module.function("bark_tdt_greedy_decode_fp8_kernel")?,
            quant_bf16_row_i8: module.function("bark_quant_bf16_row_to_i8_kernel")?,
            tdt_greedy_decode_i8_dp4a: module.function("bark_tdt_greedy_decode_i8_dp4a_kernel")?,
            max_tdt_ctas,
            _module: module,
        })
    }

    pub fn stft_mel(
        &self,
        stream: &Stream,
        pcm: u64,
        raw_samples: usize,
        pad_leading: usize,
        window: u64,
        tw_re: u64,
        tw_im: u64,
        mel_filters: u64,
        out_mel: u64,
        n_frames: usize,
        valid_frames: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(pcm)
            .i(raw_samples as i32)
            .i(pad_leading as i32)
            .p(window)
            .p(tw_re)
            .p(tw_im)
            .p(mel_filters)
            .p(out_mel)
            .i(n_frames as i32)
            .i(valid_frames as i32)
            .launch(&self.stft_mel, (n_frames as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn mel_norm(&self, stream: &Stream, mel: u64, valid_frames: usize) -> EResult<()> {
        KernelArgs::new()
            .p(mel)
            .i(valid_frames as i32)
            .launch(&self.mel_norm, (128, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn subsampling_conv0_relu(
        &self,
        stream: &Stream,
        mel: u64,
        weight: u64,
        bias: u64,
        out: u64,
        t_mel: usize,
        valid_mel: usize,
        t1: usize,
        valid_t1: usize,
    ) -> EResult<()> {
        self.subsampling_conv0_relu_b(stream, mel, weight, bias, out, t_mel, valid_mel, t1, valid_t1, 1)
    }

    pub fn subsampling_conv0_relu_b(
        &self,
        stream: &Stream,
        mel: u64,
        weight: u64,
        bias: u64,
        out: u64,
        t_mel: usize,
        valid_mel: usize,
        t1: usize,
        valid_t1: usize,
        batch: usize,
    ) -> EResult<()> {
        let total = t1 * 256 * 64;
        KernelArgs::new()
            .p(mel)
            .p(weight)
            .p(bias)
            .p(out)
            .i(t_mel as i32)
            .i(valid_mel as i32)
            .i(t1 as i32)
            .i(valid_t1 as i32)
            .launch(&self.sub_conv0, (ceil_div(total, 256), batch as u32, 1), (256, 1, 1), 0, stream)
    }

    pub fn subsampling_dw_conv(
        &self,
        stream: &Stream,
        inp: u64,
        weight: u64,
        bias: u64,
        out: u64,
        c: usize,
        t_in: usize,
        valid_in: usize,
        f_in: usize,
        t_out: usize,
        valid_out: usize,
        f_out: usize,
    ) -> EResult<()> {
        self.subsampling_dw_conv_b(stream, inp, weight, bias, out, c, t_in, valid_in, f_in, t_out, valid_out, f_out, 1)
    }

    pub fn subsampling_dw_conv_b(
        &self,
        stream: &Stream,
        inp: u64,
        weight: u64,
        bias: u64,
        out: u64,
        c: usize,
        t_in: usize,
        valid_in: usize,
        f_in: usize,
        t_out: usize,
        valid_out: usize,
        f_out: usize,
        batch: usize,
    ) -> EResult<()> {
        let total = t_out * c * f_out;
        KernelArgs::new()
            .p(inp)
            .p(weight)
            .p(bias)
            .p(out)
            .i(c as i32)
            .i(t_in as i32)
            .i(valid_in as i32)
            .i(f_in as i32)
            .i(t_out as i32)
            .i(valid_out as i32)
            .i(f_out as i32)
            .launch(&self.sub_dw, (ceil_div(total, 256), batch as u32, 1), (256, 1, 1), 0, stream)
    }

    pub fn subsampling_pw_relu(
        &self,
        stream: &Stream,
        inp: u64,
        weight: u64,
        bias: u64,
        out: u64,
        c: usize,
        t: usize,
        valid_t: usize,
        f: usize,
    ) -> EResult<()> {
        let total = t * c * f;
        KernelArgs::new()
            .p(inp)
            .p(weight)
            .p(bias)
            .p(out)
            .i(c as i32)
            .i(t as i32)
            .i(valid_t as i32)
            .i(f as i32)
            .launch(&self.sub_pw, (ceil_div(total, 256), 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn tcf_to_tfc(
        &self,
        stream: &Stream,
        inp: u64,
        out: u64,
        t: usize,
        c: usize,
        f: usize,
    ) -> EResult<()> {
        let total = t * c * f;
        KernelArgs::new()
            .p(inp)
            .p(out)
            .i(t as i32)
            .i(c as i32)
            .i(f as i32)
            .launch(&self.tcf_to_tfc, (ceil_div(total, 256), 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn tfc_to_tcf_bias_relu(
        &self,
        stream: &Stream,
        inp: u64,
        bias: u64,
        out: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        f: usize,
    ) -> EResult<()> {
        self.tfc_to_tcf_bias_relu_b(stream, inp, bias, out, t, valid_t, c, f, 1)
    }

    pub fn tfc_to_tcf_bias_relu_b(
        &self,
        stream: &Stream,
        inp: u64,
        bias: u64,
        out: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        f: usize,
        batch: usize,
    ) -> EResult<()> {
        let total = t * c * f;
        KernelArgs::new()
            .p(inp)
            .p(bias)
            .p(out)
            .i(t as i32)
            .i(valid_t as i32)
            .i(c as i32)
            .i(f as i32)
            .launch(&self.tfc_to_tcf_bias_relu, (ceil_div(total, 256), batch as u32, 1), (256, 1, 1), 0, stream)
    }

    pub fn rel_pos_embed(
        &self,
        stream: &Stream,
        inv_freq: u64,
        out: u64,
        t: usize,
        d: usize,
    ) -> EResult<()> {
        let total = (2 * t - 1) * (d / 2);
        KernelArgs::new()
            .p(inv_freq)
            .p(out)
            .i(t as i32)
            .i(d as i32)
            .launch(&self.rel_pos_embed, (ceil_div(total, 256), 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn layernorm(
        &self,
        stream: &Stream,
        x: u64,
        gamma: u64,
        beta: u64,
        out: u64,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(gamma)
            .p(beta)
            .p(out)
            .i(rows as i32)
            .i(d as i32)
            .f(eps)
            .launch(&self.layernorm, (rows as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn residual_scale_layernorm(
        &self,
        stream: &Stream,
        x: u64,
        y: u64,
        gamma: u64,
        beta: u64,
        norm_out: u64,
        rows: usize,
        d: usize,
        scale: f32,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(y)
            .p(gamma)
            .p(beta)
            .p(norm_out)
            .i(rows as i32)
            .i(d as i32)
            .f(scale)
            .f(eps)
            .launch(&self.residual_scale_ln, (rows as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn residual_scale_add(
        &self,
        stream: &Stream,
        x: u64,
        y: u64,
        n: usize,
        scale: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(y)
            .i(n as i32)
            .f(scale)
            .launch(&self.residual_scale_add, (ceil_div(n, 256), 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn glu_mask(
        &self,
        stream: &Stream,
        u: u64,
        g: u64,
        t: usize,
        valid_t: usize,
        c: usize,
    ) -> EResult<()> {
        self.glu_mask_b(stream, u, g, t, valid_t, c, 1)
    }

    pub fn glu_mask_b(
        &self,
        stream: &Stream,
        u: u64,
        g: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        batch: usize,
    ) -> EResult<()> {
        let total = t * c;
        KernelArgs::new()
            .p(u)
            .p(g)
            .i(t as i32)
            .i(valid_t as i32)
            .i(c as i32)
            .launch(&self.glu_mask, (ceil_div(total, 256), batch as u32, 1), (256, 1, 1), 0, stream)
    }

    pub fn conv_dw_bn_silu(
        &self,
        stream: &Stream,
        inp: u64,
        dw_w: u64,
        bn_scale: u64,
        bn_bias: u64,
        out: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        k: usize,
    ) -> EResult<()> {
        self.conv_dw_bn_silu_b(stream, inp, dw_w, bn_scale, bn_bias, out, t, valid_t, c, k, 1)
    }

    pub fn conv_dw_bn_silu_b(
        &self,
        stream: &Stream,
        inp: u64,
        dw_w: u64,
        bn_scale: u64,
        bn_bias: u64,
        out: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        k: usize,
        batch: usize,
    ) -> EResult<()> {
        let total = t * c;
        KernelArgs::new()
            .p(inp)
            .p(dw_w)
            .p(bn_scale)
            .p(bn_bias)
            .p(out)
            .i(t as i32)
            .i(valid_t as i32)
            .i(c as i32)
            .i(k as i32)
            .launch(&self.conv_dw_bn_silu, (ceil_div(total, 256), batch as u32, 1), (256, 1, 1), 0, stream)
    }

    /// Adaptive BF16 HMMA GEMM: `C[M, N] = act(A[M, K] @ B[N, K]^T + bias[N])`.
    /// Uses `64x64` for small `M`/`N` to saturate all 48 RTX 5070 SMs, `128x128` otherwise.
    pub fn bf16_gemm(
        &self,
        stream: &Stream,
        a: u64,
        b: u64,
        bias: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        act: i32,
    ) -> EResult<()> {
        let gm128 = m.div_ceil(128);
        let gn128 = n.div_ceil(128);
        let use_128 = gm128 * gn128 >= 48 || (m >= 256 && n >= 1024);
        if use_128 {
            let grid = if gm128 >= 2 && gn128 >= 8 {
                ((gm128 * gn128) as u32, 1, 1)
            } else {
                (gn128 as u32, gm128 as u32, 1)
            };
            KernelArgs::new()
                .p(a)
                .p(b)
                .p(bias)
                .p(c)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .i(act)
                .launch(&self.bf16_gemm_128, grid, (256, 1, 1), BF16_GEMM_128_SMEM, stream)
        } else {
            let gm64 = m.div_ceil(64) as u32;
            let gn64 = n.div_ceil(64) as u32;
            let grid = if gm64 >= 2 && gn64 >= 8 {
                (gm64 * gn64, 1, 1)
            } else {
                (gn64, gm64, 1)
            };
            KernelArgs::new()
                .p(a)
                .p(b)
                .p(bias)
                .p(c)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .i(act)
                .launch(&self.bf16_gemm_64, grid, (128, 1, 1), 0, stream)
        }
    }

    pub fn levels2_gemm(
        &self,
        stream: &Stream,
        a: u64,
        w_codes: u64,
        w_lut8: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        act: i32,
    ) -> EResult<()> {
        if m >= 256 && n >= 1024 {
            let gm = ceil_div(m, 128);
            let gn = ceil_div(n, 128);
            let grid = if gm >= 2 && gn >= 8 {
                (gm * gn, 1, 1)
            } else {
                (gn, gm, 1)
            };
            KernelArgs::new()
                .p(a)
                .p(w_codes)
                .p(w_lut8)
                .p(c)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .i(act)
                .launch(&self.levels2_gemm_128, grid, (256, 1, 1), 0, stream)
        } else {
            let gm = ceil_div(m, 64);
            let gn = ceil_div(n, 64);
            let grid = if gm >= 2 && gn >= 8 {
                (gm * gn, 1, 1)
            } else {
                (gn, gm, 1)
            };
            KernelArgs::new()
                .p(a)
                .p(w_codes)
                .p(w_lut8)
                .p(c)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .i(act)
                .launch(&self.levels2_gemm_64, grid, (128, 1, 1), 0, stream)
        }
    }

    pub fn mxfp8_quant(
        &self,
        stream: &Stream,
        inp: u64,
        q_out: u64,
        s_out: u64,
        m: usize,
        k: usize,
    ) -> EResult<()> {
        let blocks = m * (k / 32);
        // 4 threads/block -> 64 blocks per 256-thread CTA!
        KernelArgs::new()
            .p(inp)
            .p(q_out)
            .p(s_out)
            .i(m as i32)
            .i(k as i32)
            .launch(&self.mxfp8_quant, (ceil_div(blocks, 64), 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn quant_bf16_row_to_fp8(
        &self,
        stream: &Stream,
        inp: u64,
        q_out: u64,
        s_out: u64,
        rows: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(inp)
            .p(q_out)
            .p(s_out)
            .i(rows as i32)
            .i(k as i32)
            .launch(&self.quant_bf16_row_fp8, (rows as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn quant_bf16_row_to_i8(
        &self,
        stream: &Stream,
        inp: u64,
        q_out: u64,
        s_out: u64,
        rows: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(inp)
            .p(q_out)
            .p(s_out)
            .i(rows as i32)
            .i(k as i32)
            .launch(&self.quant_bf16_row_i8, (rows as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn tdt_greedy_decode_i8_dp4a(
        &self,
        stream: &Stream,
        enc_proj: u64,
        t_enc: usize,
        h_dim: usize,
        vocab_size: usize,
        blank_id: usize,
        durations: &[u32],
        max_sym: usize,
        max_out_tokens: usize,
        ptrs_dev: u64,
        workspace: u64,
        out_tokens: u64,
        out_frames: u64,
        out_durs: u64,
        out_count: u64,
        num_ctas: u32,
    ) -> EResult<()> {
        let mut dur_packed = 0u64;
        for (i, &d) in durations.iter().take(8).enumerate() {
            dur_packed |= (d as u64 & 0xFF) << (i * 8);
        }
        KernelArgs::new()
            .p(enc_proj)
            .i(t_enc as i32)
            .i(h_dim as i32)
            .i(vocab_size as i32)
            .i(blank_id as i32)
            .i(durations.len() as i32)
            .p(dur_packed)
            .i(max_sym as i32)
            .i(max_out_tokens as i32)
            .p(ptrs_dev)
            .p(workspace)
            .p(out_tokens)
            .p(out_frames)
            .p(out_durs)
            .p(out_count)
            .launch(
                &self.tdt_greedy_decode_i8_dp4a,
                (num_ctas.clamp(1, self.max_tdt_ctas), 1, 1),
                (512, 1, 1),
                0,
                stream,
            )
    }

    pub fn tdt_greedy_decode_fp8(
        &self,
        stream: &Stream,
        enc_proj: u64,
        t_enc: usize,
        h_dim: usize,
        vocab_size: usize,
        blank_id: usize,
        durations: &[u32],
        max_sym: usize,
        max_out_tokens: usize,
        ptrs_dev: u64,
        workspace: u64,
        out_tokens: u64,
        out_frames: u64,
        out_durs: u64,
        out_count: u64,
        num_ctas: u32,
    ) -> EResult<()> {
        let mut dur_packed = 0u64;
        for (i, &d) in durations.iter().take(8).enumerate() {
            dur_packed |= (d as u64 & 0xFF) << (i * 8);
        }
        KernelArgs::new()
            .p(enc_proj)
            .i(t_enc as i32)
            .i(h_dim as i32)
            .i(vocab_size as i32)
            .i(blank_id as i32)
            .i(durations.len() as i32)
            .p(dur_packed)
            .i(max_sym as i32)
            .i(max_out_tokens as i32)
            .p(ptrs_dev)
            .p(workspace)
            .p(out_tokens)
            .p(out_frames)
            .p(out_durs)
            .p(out_count)
            .launch(
                &self.tdt_greedy_decode_fp8,
                (num_ctas.clamp(1, self.max_tdt_ctas), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn mxfp8_gemm(
        &self,
        stream: &Stream,
        a_q: u64,
        a_s: u64,
        b_q: u64,
        b_s: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        act: i32,
    ) -> EResult<()> {
        let gm128 = m.div_ceil(128);
        let gn128 = n.div_ceil(128);
        let use_128 = m >= 256 || (gm128 * gn128 >= 48);
        if use_128 {
            let grid = if gm128 >= 2 && gn128 >= 8 {
                ((gm128 * gn128) as u32, 1, 1)
            } else {
                (gn128 as u32, gm128 as u32, 1)
            };
            KernelArgs::new()
                .p(a_q)
                .p(a_s)
                .p(b_q)
                .p(b_s)
                .p(c)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .i(act)
                .launch(
                    &self.mxfp8_gemm_128,
                    grid,
                    (256, 1, 1),
                    MXFP8_GEMM_128_SMEM,
                    stream,
                )
        } else if false {
            let grid = if gm128 >= 2 && gn128 >= 8 {
                ((gm128 * gn128) as u32, 1, 1)
            } else {
                (gn128 as u32, gm128 as u32, 1)
            };
            KernelArgs::new()
                .p(a_q)
                .p(a_s)
                .p(b_q)
                .p(b_s)
                .p(c)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .i(act)
                .launch(
                    &self.mxfp8_gemm_128x128x128,
                    grid,
                    (256, 1, 1),
                    MXFP8_GEMM_128X128X128_SMEM,
                    stream,
                )
        } else {
            let gm = ceil_div(m, 64);
            let gn = ceil_div(n, 64);
            let grid = if gm >= 2 && gn >= 8 {
                (gm * gn, 1, 1)
            } else {
                (gn, gm, 1)
            };
            KernelArgs::new()
                .p(a_q)
                .p(a_s)
                .p(b_q)
                .p(b_s)
                .p(c)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .i(act)
                .launch(&self.mxfp8_gemm_64, grid, (128, 1, 1), MXFP8_GEMM_64_SMEM, stream)
        }
    }

    pub fn rel_bd_hmma(
        &self,
        stream: &Stream,
        q: u64,
        bias_v: u64,
        r: u64,
        bd_raw: u64,
        t: usize,
        valid_t: usize,
        h: usize,
    ) -> EResult<()> {
        self.rel_bd_hmma_b(stream, q, bias_v, r, bd_raw, t, valid_t, h, 1)
    }

    pub fn rel_bd_hmma_b(
        &self,
        stream: &Stream,
        q: u64,
        bias_v: u64,
        r: u64,
        bd_raw: u64,
        t: usize,
        valid_t: usize,
        h: usize,
        batch: usize,
    ) -> EResult<()> {
        let n_pos = 2 * t - 1;
        KernelArgs::new()
            .p(q)
            .p(bias_v)
            .p(r)
            .p(bd_raw)
            .i(t as i32)
            .i(valid_t as i32)
            .i(h as i32)
            .launch(
                &self.rel_bd_hmma,
                (ceil_div(n_pos, 64), ceil_div(valid_t, 64), (batch * h) as u32),
                (128, 1, 1),
                0,
                stream,
            )
    }

    pub fn rel_flash_attn(
        &self,
        stream: &Stream,
        q: u64,
        k: u64,
        v: u64,
        bias_u: u64,
        bd_raw: u64,
        out: u64,
        t: usize,
        valid_t: usize,
        h: usize,
        scale_log2e: f32,
    ) -> EResult<()> {
        self.rel_flash_attn_b(stream, q, k, v, bias_u, bd_raw, out, t, valid_t, h, scale_log2e, 1)
    }

    pub fn rel_flash_attn_b(
        &self,
        stream: &Stream,
        q: u64,
        k: u64,
        v: u64,
        bias_u: u64,
        bd_raw: u64,
        out: u64,
        t: usize,
        valid_t: usize,
        h: usize,
        scale_log2e: f32,
        batch: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q)
            .p(k)
            .p(v)
            .p(bias_u)
            .p(bd_raw)
            .p(out)
            .i(t as i32)
            .i(valid_t as i32)
            .i(h as i32)
            .f(scale_log2e)
            .launch(
                &self.rel_flash_attn,
                (ceil_div(valid_t, 64), h as u32, batch as u32),
                (128, 1, 1),
                FLASH_ATTN_SMEM,
                stream,
            )
    }

    pub fn tdt_greedy_decode(
        &self,
        stream: &Stream,
        enc_proj: u64,
        t_enc: usize,
        h_dim: usize,
        vocab_size: usize,
        blank_id: usize,
        durations: &[u32],
        max_sym: usize,
        max_out_tokens: usize,
        emb: u64,
        w_ih0: u64,
        w_hh0: u64,
        b0: u64,
        w_ih1: u64,
        w_hh1: u64,
        b1: u64,
        proj_w: u64,
        proj_b: u64,
        joint_w: u64,
        joint_b: u64,
        workspace: u64,
        out_tokens: u64,
        out_frames: u64,
        out_durs: u64,
        out_count: u64,
        num_ctas: u32,
    ) -> EResult<()> {
        let mut dur_packed = 0u64;
        for (i, &d) in durations.iter().take(8).enumerate() {
            dur_packed |= (d as u64 & 0xFF) << (i * 8);
        }
        // Kernel takes 25 arguments (> KernelArgs' 24-slot cap), so pass directly to Function::launch.
        let mut p_enc = enc_proj;
        let mut a_t = t_enc as i32;
        let mut a_h = h_dim as i32;
        let mut a_v = vocab_size as i32;
        let mut a_blank = blank_id as i32;
        let mut a_nd = durations.len() as i32;
        let mut a_dp = dur_packed;
        let mut a_ms = max_sym as i32;
        let mut a_mo = max_out_tokens as i32;
        let mut p_emb = emb;
        let mut p_wih0 = w_ih0;
        let mut p_whh0 = w_hh0;
        let mut p_b0 = b0;
        let mut p_wih1 = w_ih1;
        let mut p_whh1 = w_hh1;
        let mut p_b1 = b1;
        let mut p_pw = proj_w;
        let mut p_pb = proj_b;
        let mut p_jw = joint_w;
        let mut p_jb = joint_b;
        let mut p_ws = workspace;
        let mut p_ot = out_tokens;
        let mut p_of = out_frames;
        let mut p_od = out_durs;
        let mut p_oc = out_count;
        let mut params: [*mut std::ffi::c_void; 25] = [
            (&mut p_enc as *mut u64).cast(),
            (&mut a_t as *mut i32).cast(),
            (&mut a_h as *mut i32).cast(),
            (&mut a_v as *mut i32).cast(),
            (&mut a_blank as *mut i32).cast(),
            (&mut a_nd as *mut i32).cast(),
            (&mut a_dp as *mut u64).cast(),
            (&mut a_ms as *mut i32).cast(),
            (&mut a_mo as *mut i32).cast(),
            (&mut p_emb as *mut u64).cast(),
            (&mut p_wih0 as *mut u64).cast(),
            (&mut p_whh0 as *mut u64).cast(),
            (&mut p_b0 as *mut u64).cast(),
            (&mut p_wih1 as *mut u64).cast(),
            (&mut p_whh1 as *mut u64).cast(),
            (&mut p_b1 as *mut u64).cast(),
            (&mut p_pw as *mut u64).cast(),
            (&mut p_pb as *mut u64).cast(),
            (&mut p_jw as *mut u64).cast(),
            (&mut p_jb as *mut u64).cast(),
            (&mut p_ws as *mut u64).cast(),
            (&mut p_ot as *mut u64).cast(),
            (&mut p_of as *mut u64).cast(),
            (&mut p_od as *mut u64).cast(),
            (&mut p_oc as *mut u64).cast(),
        ];
        self.tdt_greedy_decode.launch(
            (num_ctas.clamp(1, self.max_tdt_ctas), 1, 1),
            (256, 1, 1),
            0,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }
}
