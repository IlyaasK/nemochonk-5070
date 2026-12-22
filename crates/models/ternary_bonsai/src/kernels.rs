//! Safe Blackwell `sm_120a` kernel bindings for Ternary-Bonsai-2.5-27B
//! + exact CPU reference implementations for unit tests.

use nemochonk_cuda::{Function, Module, Stream};
use nemochonk_kernels::{EResult, KernelArgs};

pub const TERNARY_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ternary_sm120.cubin"));

/// Byte size of `BonsaiQ8Block` in `csrc/ternary_sm120.cu` (`32 i8 + f32 d + i32 isum`).
pub const Q8_BLOCK_BYTES: usize = 40;
/// Elements per `BonsaiQ8Block`.
pub const Q8_BLOCK_ELEMS: usize = 32;
/// Byte size of `ArgmaxProbPart` in `csrc/ternary_sm120.cu`.
pub const ARGMAX_PROB_PARTS: usize = 64;
pub const ARGMAX_PROB_PART_BYTES: usize = 16;

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// All 31 `sm_120a` kernels from `csrc/ternary_sm120.cu` (verified `STACK:0`, 0 spills).
pub struct TernarySm120Kernels {
    _module: Module,
    embed_ptq1_0: Function,
    fwht1024_nvfp4: Function,
    swiglu_fwht1024_nvfp4: Function,
    add_rmsnorm_fwht1024_nvfp4: Function,
    fwht1024_q8_1: Function,
    quantize_bf16_to_q8_1: Function,
    ptq1_0_decode_ommasf: Function,
    ptq1_0_gemv_m1: Function,
    ptq1_0_lm_head_m1: Function,
    ptq1_0_prefill_ommasf: Function,
    q4_0_gemv: [Function; 6],
    q4_0_prefill_mma: Function,
    f32_linear_dual: Function,
    rmsnorm_f32w: Function,
    mtp_concat_norm: Function,
    swiglu_sep_bf16: Function,
    add_inplace_bf16: Function,
    gdn_conv1d_silu: Function,
    gdn_prep_qkd: Function,
    gdn_recurrence: Function,
    gdn_silu_norm: Function,
    qk_prep_kv_store_d256: Function,
    gqa_decode_split_d256: Function,
    gqa_decode_merge_gate_d256: Function,
    gqa_prefill_d256: Function,
    argmax_prob_part: Function,
    argmax_prob_merge: Function,
}

impl TernarySm120Kernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(TERNARY_SM120_CUBIN)?;
        Ok(TernarySm120Kernels {
            embed_ptq1_0: module.function("bonsai_embed_ptq1_0_kernel")?,
            fwht1024_nvfp4: module.function("bonsai_fwht1024_nvfp4_kernel")?,
            swiglu_fwht1024_nvfp4: module.function("bonsai_swiglu_fwht1024_nvfp4_kernel")?,
            add_rmsnorm_fwht1024_nvfp4: module
                .function("bonsai_add_rmsnorm_fwht1024_nvfp4_kernel")?,
            fwht1024_q8_1: module.function("bonsai_fwht1024_q8_1_kernel")?,
            quantize_bf16_to_q8_1: module.function("bonsai_quantize_bf16_to_q8_1_kernel")?,
            ptq1_0_decode_ommasf: module.function("bonsai_ptq1_0_decode_ommasf_kernel")?,
            ptq1_0_gemv_m1: module.function("bonsai_ptq1_0_gemv_m1_bf16_kernel")?,
            ptq1_0_lm_head_m1: module.function("bonsai_ptq1_0_lm_head_m1_f32_kernel")?,
            ptq1_0_prefill_ommasf: module.function("bonsai_ptq1_0_prefill_ommasf_kernel")?,
            q4_0_gemv: [
                module.function("bonsai_q4_0_gemv_m1_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m2_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m3_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m4_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m5_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m6_bf16_kernel")?,
            ],
            q4_0_prefill_mma: module.function("bonsai_q4_0_prefill_mma_bf16_kernel")?,
            f32_linear_dual: module.function("bonsai_f32_linear_dual_kernel")?,
            rmsnorm_f32w: module.function("bonsai_rmsnorm_f32w_kernel")?,
            mtp_concat_norm: module.function("bonsai_mtp_concat_norm_kernel")?,
            swiglu_sep_bf16: module.function("bonsai_swiglu_sep_bf16_kernel")?,
            add_inplace_bf16: module.function("bonsai_add_inplace_bf16_kernel")?,
            gdn_conv1d_silu: module.function("bonsai_gdn_conv1d_silu_kernel")?,
            gdn_prep_qkd: module.function("bonsai_gdn_prep_qkd_kernel")?,
            gdn_recurrence: module.function("bonsai_gdn_recurrence_kernel")?,
            gdn_silu_norm: module.function("bonsai_gdn_silu_norm_kernel")?,
            qk_prep_kv_store_d256: module.function("bonsai_qk_prep_kv_store_d256_kernel")?,
            gqa_decode_split_d256: module.function("bonsai_gqa_decode_split_d256_kernel")?,
            gqa_decode_merge_gate_d256: module
                .function("bonsai_gqa_decode_merge_gate_d256_kernel")?,
            gqa_prefill_d256: module.function("bonsai_gqa_prefill_d256_kernel")?,
            argmax_prob_part: module.function("bonsai_argmax_prob_part_kernel")?,
            argmax_prob_merge: module.function("bonsai_argmax_prob_merge_kernel")?,
            _module: module,
        })
    }

    pub fn embed_ptq1_0(
        &self,
        stream: &Stream,
        token_ids: u64,
        emb_ptq1_0: u64,
        signs: u64,
        out_bf16: u64,
        m: usize,
        k: usize,
    ) -> EResult<()> {
        debug_assert_eq!(k % 1024, 0);
        KernelArgs::new()
            .p(token_ids)
            .p(emb_ptq1_0)
            .p(signs)
            .p(out_bf16)
            .i(k as i32)
            .launch(
                &self.embed_ptq1_0,
                ((k / 1024) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn fwht1024_q8_1(
        &self,
        stream: &Stream,
        x_bf16: u64,
        signs: u64,
        out_q8: u64,
        m: usize,
        k: usize,
        gdn_v_perm: bool,
    ) -> EResult<()> {
        debug_assert_eq!(k % 1024, 0);
        KernelArgs::new()
            .p(x_bf16)
            .p(signs)
            .p(out_q8)
            .i(k as i32)
            .i(i32::from(gdn_v_perm))
            .launch(
                &self.fwht1024_q8_1,
                ((k / 1024) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn quantize_bf16_to_q8_1(
        &self,
        stream: &Stream,
        x_bf16: u64,
        out_q8: u64,
        m: usize,
        k: usize,
    ) -> EResult<()> {
        debug_assert_eq!(k % 1024, 0);
        KernelArgs::new()
            .p(x_bf16)
            .p(out_q8)
            .i(k as i32)
            .launch(
                &self.quantize_bf16_to_q8_1,
                ((k / 1024) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Fused 1-pass: BF16 -> (optional gdn_v_perm) -> *signs -> FWHT_1024 -> NVFP4.
    pub fn fwht1024_nvfp4(
        &self,
        stream: &Stream,
        x_bf16: u64,
        signs: u64,
        out_codes: u64,
        out_scales: u64,
        m: usize,
        k: usize,
        gdn_v_perm: bool,
    ) -> EResult<()> {
        debug_assert_eq!(k % 1024, 0);
        KernelArgs::new()
            .p(x_bf16)
            .p(signs)
            .p(out_codes)
            .p(out_scales)
            .i(k as i32)
            .i(i32::from(gdn_v_perm))
            .launch(
                &self.fwht1024_nvfp4,
                ((k / 1024) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Fused 1-pass: SwiGLU(gate, up) -> *signs -> FWHT_1024 -> NVFP4.
    pub fn swiglu_fwht1024_nvfp4(
        &self,
        stream: &Stream,
        gate_bf16: u64,
        up_bf16: u64,
        signs: u64,
        out_codes: u64,
        out_scales: u64,
        m: usize,
        k: usize,
    ) -> EResult<()> {
        debug_assert_eq!(k % 1024, 0);
        KernelArgs::new()
            .p(gate_bf16)
            .p(up_bf16)
            .p(signs)
            .p(out_codes)
            .p(out_scales)
            .i(k as i32)
            .launch(
                &self.swiglu_fwht1024_nvfp4,
                ((k / 1024) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Fused 1-pass: (optional h += sub_in) -> RMSNorm -> *signs -> FWHT_1024 -> NVFP4!
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_fwht1024_nvfp4(
        &self,
        stream: &Stream,
        h_io: u64,
        sub_in: u64,
        w_f32: u64,
        signs: u64,
        out_codes: u64,
        out_scales: u64,
        m: usize,
        d: usize,
        eps: f32,
    ) -> EResult<()> {
        debug_assert_eq!(d % 1024, 0);
        KernelArgs::new()
            .p(h_io)
            .p(sub_in)
            .p(w_f32)
            .p(signs)
            .p(out_codes)
            .p(out_scales)
            .i(d as i32)
            .f(eps)
            .launch(
                &self.add_rmsnorm_fwht1024_nvfp4,
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Unified Split-K `OMMA.SF` decode/verify `PTQ1_0` GEMV for `m in 1..=8` (both BF16 hidden & F32 LM head!).
    pub fn ptq1_0_decode_ommasf(
        &self,
        stream: &Stream,
        w_ptq: u64,
        x_codes: u64,
        x_scales: u64,
        y_out: u64,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> EResult<()> {
        if !(1..=8).contains(&m) {
            return Err(format!("ptq1_0_decode_ommasf supports m in 1..=8, got {m}").into());
        }
        KernelArgs::new()
            .p(w_ptq)
            .p(x_codes)
            .p(x_scales)
            .p(y_out)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .i(i32::from(out_f32))
            .launch(
                &self.ptq1_0_decode_ommasf,
                (ceil_div(n, 16), 1, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// Barrier-free `Q8_1` `dp4a.u32.s32` `PTQ1_0` GEMV for `m == 1` (reference precision probe).
    pub fn ptq1_0_gemv_m1_q8(
        &self,
        stream: &Stream,
        w_ptq: u64,
        x_q8: u64,
        y_bf16: u64,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(w_ptq)
            .p(x_q8)
            .p(y_bf16)
            .i(n as i32)
            .i(k as i32)
            .launch(
                &self.ptq1_0_gemv_m1,
                (ceil_div(n, 16), 1, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// Barrier-free `Q8_1` `dp4a.u32.s32` `PTQ1_0` LM head for `m == 1`.
    pub fn ptq1_0_lm_head_m1_q8(
        &self,
        stream: &Stream,
        w_ptq: u64,
        x_q8: u64,
        y_f32: u64,
        vocab: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(w_ptq)
            .p(x_q8)
            .p(y_f32)
            .i(vocab as i32)
            .i(k as i32)
            .launch(
                &self.ptq1_0_lm_head_m1,
                (ceil_div(vocab, 16), 1, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// High-intensity double-buffered `64 N x 128 M` `PTQ1_0` GEMM feeding Blackwell 572.4 TF `OMMA.SF`.
    pub fn ptq1_0_prefill_ommasf(
        &self,
        stream: &Stream,
        w_ptq: u64,
        x_codes: u64,
        x_scales: u64,
        y_out: u64,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(w_ptq)
            .p(x_codes)
            .p(x_scales)
            .p(y_out)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .i(i32::from(out_f32))
            .launch(
                &self.ptq1_0_prefill_ommasf,
                (ceil_div(n, 128), ceil_div(m, 128), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Vectorized `dp4a.u32.s32` `Q4_0` decode GEMV (`m in 1..=6`, MTP `blk.64.*`).
    pub fn q4_0_gemv_q8(
        &self,
        stream: &Stream,
        w_q4: u64,
        x_q8: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        if !(1..=6).contains(&m) {
            return Err(format!("q4_0_gemv_q8 supports m in 1..=6, got {m}").into());
        }
        KernelArgs::new()
            .p(w_q4)
            .p(x_q8)
            .p(y_bf16)
            .i(n as i32)
            .i(k as i32)
            .launch(
                &self.q4_0_gemv[m - 1],
                (ceil_div(n, 16), 1, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// Tiled BF16 Tensor Core MMA (`64 N x 64 M`) `Q4_0` prefill GEMM (MTP `blk.64.*`).
    pub fn q4_0_prefill_mma_bf16(
        &self,
        stream: &Stream,
        w_q4: u64,
        x_bf16: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(w_q4)
            .p(x_bf16)
            .p(y_bf16)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .launch(
                &self.q4_0_prefill_mma,
                (ceil_div(n, 64), ceil_div(m, 64), 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// Tiled dual F32 linear projection for GDN `ssm_alpha` and `ssm_beta` in 1 launch (16 toks/CTA!).
    pub fn f32_linear_dual(
        &self,
        stream: &Stream,
        w_a: u64,
        w_b: u64,
        x_bf16: u64,
        y_a: u64,
        y_b: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(w_a)
            .p(w_b)
            .p(x_bf16)
            .p(y_a)
            .p(y_b)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .launch(
                &self.f32_linear_dual,
                (n as u32, ceil_div(m, 32), 2),
                (128, 1, 1),
                0,
                stream,
            )
    }

    pub fn rmsnorm_f32w(
        &self,
        stream: &Stream,
        x: u64,
        w_f32: u64,
        out: u64,
        m: usize,
        d: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(w_f32)
            .p(out)
            .i(d as i32)
            .f(eps)
            .launch(&self.rmsnorm_f32w, (m as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn mtp_concat_norm(
        &self,
        stream: &Stream,
        e: u64,
        h: u64,
        w_e: u64,
        w_h: u64,
        out: u64,
        m: usize,
        d: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(e)
            .p(h)
            .p(w_e)
            .p(w_h)
            .p(out)
            .i(d as i32)
            .f(eps)
            .launch(
                &self.mtp_concat_norm,
                (m as u32, 2, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn swiglu_sep_bf16(
        &self,
        stream: &Stream,
        gate: u64,
        up: u64,
        out: u64,
        total_elems: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(gate)
            .p(up)
            .p(out)
            .i(total_elems as i32)
            .launch(
                &self.swiglu_sep_bf16,
                (ceil_div(total_elems, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn add_inplace_bf16(
        &self,
        stream: &Stream,
        dst: u64,
        src: u64,
        total_elems: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(dst)
            .p(src)
            .i(total_elems as i32)
            .launch(
                &self.add_inplace_bf16,
                (ceil_div(total_elems / 2, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn gdn_conv1d_silu(
        &self,
        stream: &Stream,
        qkv_in: u64,
        weight_f32: u64,
        conv_state: u64,
        snap_conv: u64,
        out_bf16: u64,
        t_rows: usize,
        conv_dim: usize,
        save_snaps: bool,
        snap_stride_elems: u64,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv_in)
            .p(weight_f32)
            .p(conv_state)
            .p(snap_conv)
            .p(out_bf16)
            .i(t_rows as i32)
            .i(conv_dim as i32)
            .i(i32::from(save_snaps))
            .p(snap_stride_elems)
            .launch(
                &self.gdn_conv1d_silu,
                (ceil_div(conv_dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn gdn_prep_qkd(
        &self,
        stream: &Stream,
        qkv_conv: u64,
        alpha_in: u64,
        beta_in: u64,
        ssm_a: u64,
        dt_bias: u64,
        qk_norm: u64,
        decay_out: u64,
        beta_out: u64,
        t_rows: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv_conv)
            .p(alpha_in)
            .p(beta_in)
            .p(ssm_a)
            .p(dt_bias)
            .p(qk_norm)
            .p(decay_out)
            .p(beta_out)
            .launch(&self.gdn_prep_qkd, (33, t_rows as u32, 1), (32, 1, 1), 0, stream)
    }

    pub fn gdn_recurrence(
        &self,
        stream: &Stream,
        qkv_conv: u64,
        qk_norm: u64,
        decay_in: u64,
        beta_in: u64,
        state: u64,
        snap_st: u64,
        out_bf16: u64,
        t_rows: usize,
        save_snaps: bool,
        snap_stride_elems: u64,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv_conv)
            .p(qk_norm)
            .p(decay_in)
            .p(beta_in)
            .p(state)
            .p(snap_st)
            .p(out_bf16)
            .i(t_rows as i32)
            .i(i32::from(save_snaps))
            .p(snap_stride_elems)
            .launch(&self.gdn_recurrence, (48, 8, 1), (128, 1, 1), 0, stream)
    }

    pub fn gdn_silu_norm(
        &self,
        stream: &Stream,
        o: u64,
        z: u64,
        w_f32: u64,
        out: u64,
        t_rows: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(o)
            .p(z)
            .p(w_f32)
            .p(out)
            .f(eps)
            .launch(
                &self.gdn_silu_norm,
                (48, t_rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    pub fn qk_prep_kv_store_d256(
        &self,
        stream: &Stream,
        qg: u64,
        k_in: u64,
        v_in: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        q_out: u64,
        k_cache: u64,
        v_cache: u64,
        rows: usize,
        pos_ptr: u64,
        start_pos: usize,
        eps: f32,
        rope_theta: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qg)
            .p(k_in)
            .p(v_in)
            .p(q_norm_w)
            .p(k_norm_w)
            .p(q_out)
            .p(k_cache)
            .p(v_cache)
            .p(pos_ptr)
            .i(start_pos as i32)
            .f(eps)
            .f(rope_theta)
            .launch(
                &self.qk_prep_kv_store_d256,
                (28, rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    pub fn gqa_decode_split_merge_d256(
        &self,
        stream: &Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        qg: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        out_bf16: u64,
        rows: usize,
        pos_ptr: u64,
        start_pos: usize,
        num_splits: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q)
            .p(k_cache)
            .p(v_cache)
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(pos_ptr)
            .i(start_pos as i32)
            .i(num_splits as i32)
            .launch(
                &self.gqa_decode_split_d256,
                (num_splits as u32, 4, rows as u32),
                (192, 1, 1),
                0,
                stream,
            )?;
        KernelArgs::new()
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(qg)
            .p(out_bf16)
            .i(num_splits as i32)
            .launch(
                &self.gqa_decode_merge_gate_d256,
                (24, rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    /// BF16 Tensor Core MMA FlashAttention-2 Prefill (`D = 256`, `24 Q / 4 KV`).
    pub fn gqa_prefill_d256(
        &self,
        stream: &Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        qg: u64,
        out_bf16: u64,
        rows: usize,
        start_pos: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q)
            .p(k_cache)
            .p(v_cache)
            .p(qg)
            .p(out_bf16)
            .i(rows as i32)
            .i(start_pos as i32)
            .launch(
                &self.gqa_prefill_d256,
                (ceil_div(rows, 16), 4, 1),
                (384, 1, 1),
                0,
                stream,
            )
    }

    pub fn argmax_prob_f32(
        &self,
        stream: &Stream,
        logits: u64,
        parts_buf: u64,
        out_id: u64,
        out_prob: u64,
        vocab: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(logits)
            .p(parts_buf)
            .i(vocab as i32)
            .launch(
                &self.argmax_prob_part,
                (ARGMAX_PROB_PARTS as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )?;
        KernelArgs::new()
            .p(parts_buf)
            .p(out_id)
            .p(out_prob)
            .launch(&self.argmax_prob_merge, (1, 1, 1), (64, 1, 1), 0, stream)
    }
}

// ============================================================================
// Pure-CPU Reference Helpers (for bit-exact unit testing & offline verification)
// ============================================================================

/// IEEE 754 binary16 (f16) bits -> f32.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let val = (mant as f32) * 2.0f32.powi(-24);
            if sign != 0 { -val } else { val }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let f_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

/// Decode one trit (`{-1, 0, +1}`) at position `n in 0..5` from packed byte `b`.
#[inline]
pub fn ptq1_0_decode_trit(b: u8, n: usize) -> i8 {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let q = b.wrapping_mul(POW3[n]);
    (((q as u16 * 3) >> 8) as i8) - 1
}

/// Dequantize a single 28-byte `PTQ1_0` block into 128 FP32 weights + 128 raw trits `{-1,0,+1}`.
pub fn dequant_ptq1_0_block(block: &[u8]) -> ([f32; 128], [i8; 128], f32) {
    assert_eq!(block.len(), 28);
    let d_bits = u16::from_le_bytes([block[26], block[27]]);
    let d = f16_bits_to_f32(d_bits);
    let mut trits = [0i8; 128];
    let mut vals = [0.0f32; 128];

    for n in 0..5 {
        for (m, &byte) in block[0..16].iter().enumerate() {
            let t = ptq1_0_decode_trit(byte, n);
            let idx = 16 * n + m;
            trits[idx] = t;
            vals[idx] = (t as f32) * d;
        }
    }
    for n in 0..5 {
        for (m, &byte) in block[16..24].iter().enumerate() {
            let t = ptq1_0_decode_trit(byte, n);
            let idx = 80 + 8 * n + m;
            trits[idx] = t;
            vals[idx] = (t as f32) * d;
        }
    }
    for n in 0..4 {
        for (h, &byte) in block[24..26].iter().enumerate() {
            let t = ptq1_0_decode_trit(byte, n);
            let idx = 120 + 2 * n + h;
            trits[idx] = t;
            vals[idx] = (t as f32) * d;
        }
    }
    (vals, trits, d)
}

/// Dequantize a single 18-byte `Q4_0` block into 32 FP32 weights.
pub fn dequant_q4_0_block(block: &[u8]) -> [f32; 32] {
    assert_eq!(block.len(), 18);
    let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut out = [0.0f32; 32];
    for j in 0..16 {
        let byte = block[2 + j];
        out[j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
        out[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
    }
    out
}

/// In-place blockwise normalized Sylvester Walsh-Hadamard transform (`B = 1024`, `* 1/32`).
pub fn fwht_1024_inplace(data: &mut [f32]) {
    assert_eq!(data.len() % 1024, 0);
    for chunk in data.chunks_exact_mut(1024) {
        let mut h = 1usize;
        while h < 1024 {
            for i in (0..1024).step_by(h * 2) {
                for j in i..i + h {
                    let x = chunk[j];
                    let y = chunk[j + h];
                    chunk[j] = x + y;
                    chunk[j + h] = x - y;
                }
            }
            h <<= 1;
        }
        for v in chunk.iter_mut() {
            *v *= 0.03125f32;
        }
    }
}

/// Permute GDN tiled value heads `[128, 16, 3]` -> grouped `[128, 3, 16]`.
pub fn gdn_v_perm_cpu(v_tiled: &[f32]) -> Vec<f32> {
    assert_eq!(v_tiled.len(), 6144);
    let mut out = vec![0.0f32; 6144];
    for k in 0..16 {
        for r in 0..3 {
            let src_head = r * 16 + k;
            let dst_head = k * 3 + r;
            out[dst_head * 128..(dst_head + 1) * 128]
                .copy_from_slice(&v_tiled[src_head * 128..(src_head + 1) * 128]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BonsaiConfig;
    use crate::gguf::GgufFile;
    use std::path::Path;

    #[test]
    fn ptq1_0_ks_formula_matches_pow3_for_all_256_bytes() {
        for b in 0u16..=255 {
            let f1 = (b * 3) >> 8;
            let f2 = (b * 9) >> 8;
            let f3 = (b * 27) >> 8;
            let f4 = (b * 81) >> 8;
            let f5 = (b * 243) >> 8;
            let ds = [
                f1 as i8 - 1,
                (f2 - 3 * f1) as i8 - 1,
                (f3 - 3 * f2) as i8 - 1,
                (f4 - 3 * f3) as i8 - 1,
                (f5 - 3 * f4) as i8 - 1,
            ];
            for (n, &got) in ds.iter().enumerate() {
                let ref_t = ptq1_0_decode_trit(b as u8, n);
                assert_eq!(got, ref_t, "mismatch at byte {b}, n={n}");
                assert!((-1..=1).contains(&ref_t));
            }
        }
    }

    #[test]
    fn digits4_to_e2m1_matches_fp4_encodings() {
        let expected = [0x0Au8, 0x00u8, 0x02u8];
        for d0 in 0u32..3 {
            for d1 in 0u32..3 {
                for d2 in 0u32..3 {
                    for d3 in 0u32..3 {
                        let d = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
                        let nz = d ^ 0x0101_0101u32;
                        let bit1 = ((nz | (nz >> 1)) & 0x0101_0101u32) << 1;
                        let bit3 = ((!d & !(d >> 1)) & 0x0101_0101u32) << 3;
                        let nibs = bit1 | bit3;
                        let pairs = (nibs & 0x000F_000Fu32) | ((nibs >> 4) & 0x00F0_00F0u32);
                        let b0 = (pairs & 0xFF) as u8;
                        let b2 = ((pairs >> 16) & 0xFF) as u8;
                        assert_eq!(b0, (expected[d1 as usize] << 4) | expected[d0 as usize]);
                        assert_eq!(b2, (expected[d3 as usize] << 4) | expected[d2 as usize]);
                    }
                }
            }
        }
    }

    #[test]
    fn fwht_1024_is_involution_and_preserves_inner_product() {
        let mut x: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut y: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.29).cos()).collect();
        let dot_orig: f32 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        let x_orig = x.clone();

        fwht_1024_inplace(&mut x);
        fwht_1024_inplace(&mut y);
        let dot_rot: f32 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        assert!((dot_orig - dot_rot).abs() < 1e-3, "dot {dot_orig} vs {dot_rot}");

        fwht_1024_inplace(&mut x);
        for (a, b) in x.iter().zip(x_orig.iter()) {
            assert!((a - b).abs() < 1e-4, "involution mismatch {a} vs {b}");
        }
    }

    #[test]
    fn real_gguf_blk0_ffn_gate_matches_verified_spec_histogram() {
        let dir = Path::new("/home/ilyaas/models/Ternary-Bonsai-2.5-27B-GGUF");
        let Ok(path) = BonsaiConfig::resolve_gguf_path(dir) else {
            return;
        };
        let gguf = GgufFile::open(&path).unwrap();
        let bytes = gguf.tensor_bytes("blk.0.ffn_gate.weight").unwrap();
        let (_, trits0, d0) = dequant_ptq1_0_block(&bytes[0..28]);
        let (_, trits1, d1) = dequant_ptq1_0_block(&bytes[28..56]);
        assert!((d0 - 0.011_429).abs() < 1e-4, "d0={d0}");
        assert!((d1 - 0.012_444).abs() < 1e-4, "d1={d1}");

        let hist = |ts: &[i8; 128]| {
            let mut c = [0usize; 3];
            for &t in ts {
                c[(t + 1) as usize] += 1;
            }
            c
        };
        assert_eq!(hist(&trits0), [44, 42, 42]);
        assert_eq!(hist(&trits1), [41, 42, 45]);
    }
}
