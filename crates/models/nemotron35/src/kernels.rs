//! Blackwell `sm_120a` kernel bindings for `nemotron35_sm120.cubin`.

use nemochonk_cuda::{Function, Module, Stream};
use nemochonk_kernels::{EResult, KernelArgs};

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

pub const NEMOTRON35_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/nemotron35_sm120.cubin"));

/// 16-byte POD tile descriptor matching `struct GroupedTileDesc` in `nemotron35_sm120.cu`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GroupedTileDesc {
    pub slot: i32,
    pub tok_off: i32,
    pub tok_cnt: i32,
    pub s2: f32,
}

const _: () = {
    assert!(std::mem::size_of::<GroupedTileDesc>() == 16);
};

pub struct Nemotron35Kernels {
    _module: Module,
    fp8_linear_bf16: Function,
    fp8_qkv_bf16: Function,
    fp8_lm_head_f32: Function,
    quant_bf16_to_fp8_row: Function,
    fp8_qmma_gemm_bf16: Function,
    fp8_qmma_qkv_bf16: Function,
    bf16_gemm_hmma_bf16: Function,
    bf16_gemm_hmma_f32: Function,
    nope_fp8_kv_store: Function,
    fp8_gqa_split: Function,
    fp8_gqa_merge: Function,
    fp8_gqa_prefill: Function,
    fp8_gqa_prefill_qmma: Function,
    router_topk: Function,
    latent_moe_up_relu2: Function,
    latent_moe_down_accum: Function,
    quant_bf16_to_nvfp4_rowmajor: Function,
    latent_moe_grouped_up_omma: Function,
    latent_moe_grouped_down_omma: Function,
    latent_moe_grouped_up_w4a16: Function,
    latent_moe_grouped_down_w4a16: Function,
    latent_moe_decode_up: Function,
    latent_moe_decode_down: Function,
    shared_relu2_bf16: Function,
    f32_merge_to_bf16: Function,
    resid_add_norm_bf16: Function,
    mtp_embed_concat_norm: Function,
    lilicorr_topk8: Function,
    lilicorr_lattice_attn: Function,
    zero_u32: Function,
    lilicorr_build_lattice: Function,
    lilicorr_walk: Function,
    mamba2_ssm_recurrence_fast: Function,
    mamba2_ssm_ssd32: Function,
    mamba2_conv1d_silu_fast: Function,
}

impl Nemotron35Kernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(NEMOTRON35_SM120_CUBIN)?;
        Ok(Nemotron35Kernels {
            fp8_linear_bf16: module.function("nemotron35_fp8_linear_bf16_kernel")?,
            fp8_qkv_bf16: module.function("nemotron35_fp8_qkv_bf16_kernel")?,
            fp8_lm_head_f32: module.function("nemotron35_fp8_lm_head_f32_kernel")?,
            quant_bf16_to_fp8_row: module.function("nemotron35_quant_bf16_to_fp8_row_kernel")?,
            fp8_qmma_gemm_bf16: module.function("nemotron35_fp8_qmma_gemm_bf16_kernel")?,
            fp8_qmma_qkv_bf16: module.function("nemotron35_fp8_qmma_qkv_bf16_kernel")?,
            bf16_gemm_hmma_bf16: module.function("nemotron35_bf16_gemm_hmma_bf16_kernel")?,
            bf16_gemm_hmma_f32: module.function("nemotron35_bf16_gemm_hmma_f32_kernel")?,
            nope_fp8_kv_store: module.function("nemotron35_nope_fp8_kv_store_kernel")?,
            fp8_gqa_split: module.function("nemotron35_fp8_gqa_split_kernel")?,
            fp8_gqa_merge: module.function("nemotron35_fp8_gqa_merge_kernel")?,
            fp8_gqa_prefill: module.function("nemotron35_fp8_gqa_prefill_kernel")?,
            fp8_gqa_prefill_qmma: module.function("nemotron35_fp8_gqa_prefill_qmma_kernel")?,
            router_topk: module.function("nemotron35_router_topk_kernel")?,
            latent_moe_up_relu2: module.function("nemotron35_latent_moe_up_relu2_kernel")?,
            latent_moe_down_accum: module.function("nemotron35_latent_moe_down_accum_kernel")?,
            quant_bf16_to_nvfp4_rowmajor: module
                .function("nemotron35_quant_bf16_to_nvfp4_rowmajor_kernel")?,
            latent_moe_grouped_up_omma: module
                .function("nemotron35_latent_moe_grouped_up_omma_kernel")?,
            latent_moe_grouped_down_omma: module
                .function("nemotron35_latent_moe_grouped_down_omma_kernel")?,
            latent_moe_grouped_up_w4a16: module
                .function("nemotron35_latent_moe_grouped_up_w4a16_kernel")?,
            latent_moe_grouped_down_w4a16: module
                .function("nemotron35_latent_moe_grouped_down_w4a16_kernel")?,
            latent_moe_decode_up: module.function("nemotron35_latent_moe_decode_up_kernel")?,
            latent_moe_decode_down: module.function("nemotron35_latent_moe_decode_down_kernel")?,
            shared_relu2_bf16: module.function("nemotron35_shared_relu2_bf16_kernel")?,
            f32_merge_to_bf16: module.function("nemotron35_f32_merge_to_bf16_kernel")?,
            resid_add_norm_bf16: module.function("nemotron35_resid_add_norm_bf16_kernel")?,
            mtp_embed_concat_norm: module.function("nemotron35_mtp_embed_concat_norm_kernel")?,
            lilicorr_topk8: module.function("nemotron35_lilicorr_topk8_bf16_kernel")?,
            lilicorr_lattice_attn: module.function("nemotron35_lilicorr_lattice_attn_kernel")?,
            zero_u32: module.function("nemotron35_zero_u32_kernel")?,
            lilicorr_build_lattice: module.function("nemotron35_lilicorr_build_lattice_kernel")?,
            lilicorr_walk: module.function("nemotron35_lilicorr_walk_kernel")?,
            mamba2_ssm_recurrence_fast: module
                .function("nemotron35_mamba2_ssm_recurrence_fast_kernel")?,
            mamba2_ssm_ssd32: module.function("nemotron35_mamba2_ssm_ssd32_kernel")?,
            mamba2_conv1d_silu_fast: module
                .function("nemotron35_mamba2_conv1d_silu_fast_kernel")?,
            _module: module,
        })
    }

    /// FP8 E4M3FN W8A16 GEMV/GEMM: `y[m, n] = x[m, k] @ w[n, k]^T * w_scale` (BF16).
    pub fn fp8_linear_bf16(
        &self,
        stream: &Stream,
        x: u64,
        w: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        w_scale: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(w)
            .p(y)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .f(w_scale)
            .launch(
                &self.fp8_linear_bf16,
                (ceil_div(n, 8), ceil_div(m, 4), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Lossless fused FP8 QKV projection `[4608, 4096]` with independent `(q, k, v)` weight scales.
    pub fn fp8_qkv_bf16(
        &self,
        stream: &Stream,
        x: u64,
        w: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        q_dim: usize,
        kv_dim: usize,
        q_scale: f32,
        k_scale: f32,
        v_scale: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(w)
            .p(y)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .i(q_dim as i32)
            .i(kv_dim as i32)
            .f(q_scale)
            .f(k_scale)
            .f(v_scale)
            .launch(
                &self.fp8_qkv_bf16,
                (ceil_div(n, 8), ceil_div(m, 4), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Streaming `L2::evict_first` FP8 E4M3FN `lm_head` -> FP32 logits `[m, vocab]`.
    pub fn fp8_lm_head_f32(
        &self,
        stream: &Stream,
        x: u64,
        w: u64,
        logits: u64,
        m: usize,
        vocab: usize,
        k: usize,
        w_scale: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(w)
            .p(logits)
            .i(m as i32)
            .i(vocab as i32)
            .i(k as i32)
            .f(w_scale)
            .launch(
                &self.fp8_lm_head_f32,
                (ceil_div(vocab, 8), ceil_div(m, 4), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Store NoPE K & V from fused `qkv` into FP8 E4M3FN caches (`4 KiB/tok` across 8 layers).
    pub fn nope_fp8_kv_store(
        &self,
        stream: &Stream,
        qkv: u64,
        k_cache: u64,
        v_cache: u64,
        t_rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        qkv_stride: usize,
        k_scale: f32,
        v_scale: f32,
    ) -> EResult<()> {
        let inv_k = if k_scale > 0.0 { 1.0 / k_scale } else { 1.0 };
        let inv_v = if v_scale > 0.0 { 1.0 / v_scale } else { 1.0 };
        KernelArgs::new()
            .p(qkv)
            .p(k_cache)
            .p(v_cache)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(qkv_stride as i32)
            .f(inv_k)
            .f(inv_v)
            .launch(
                &self.nope_fp8_kv_store,
                (n_kv as u32, t_rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    /// Split-KV FP8-KV NoPE GQA decode/verify (`T <= 16`).
    pub fn fp8_gqa_decode_split_merge(
        &self,
        stream: &Stream,
        qkv: u64,
        k_cache: u64,
        v_cache: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        qkv_stride: usize,
        num_splits: usize,
        k_scale: f32,
        v_scale: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv)
            .p(k_cache)
            .p(v_cache)
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(qkv_stride as i32)
            .i(num_splits as i32)
            .f(k_scale)
            .launch(
                &self.fp8_gqa_split,
                (num_splits as u32, n_kv as u32, ceil_div(t_rows, 4)),
                (128, 1, 1),
                0,
                stream,
            )?;
        KernelArgs::new()
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(out)
            .i(t_rows as i32)
            .i(n_q as i32)
            .i(num_splits as i32)
            .f(v_scale)
            .launch(
                &self.fp8_gqa_merge,
                (n_q as u32, t_rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    /// Tiled FP8-KV NoPE GQA prefill.
    pub fn fp8_gqa_prefill(
        &self,
        stream: &Stream,
        qkv: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        qkv_stride: usize,
        k_scale: f32,
        v_scale: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv)
            .p(k_cache)
            .p(v_cache)
            .p(out)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(qkv_stride as i32)
            .f(k_scale)
            .f(v_scale)
            .launch(
                &self.fp8_gqa_prefill,
                (ceil_div(t_rows, 4), n_kv as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// LatentMoE FP32 sigmoid + `e_score_correction_bias` top-22 / `--dynamic-topk` router.
    pub fn router_topk(
        &self,
        stream: &Stream,
        logits_f32: u64,
        bias_f32: u64,
        out_ids: u64,
        out_weights: u64,
        out_active_k: u64,
        t_rows: usize,
        n_experts: usize,
        top_k: usize,
        min_k: usize,
        mass_threshold: f32,
        routed_scaling_factor: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(logits_f32)
            .p(bias_f32)
            .p(out_ids)
            .p(out_weights)
            .p(out_active_k)
            .i(t_rows as i32)
            .i(n_experts as i32)
            .i(top_k as i32)
            .i(min_k as i32)
            .f(mass_threshold)
            .f(routed_scaling_factor)
            .launch(&self.router_topk, (t_rows as u32, 1, 1), (32, 1, 1), 0, stream)
    }

    /// Batched NVFP4 LatentMoE `up_proj` + non-gated `relu2`.
    pub fn latent_moe_up_relu2(
        &self,
        stream: &Stream,
        x_latent: u64,
        vram_pool: u64,
        task_tok: u64,
        task_slot: u64,
        task_up_s2: u64,
        inter_out: u64,
        num_tasks: usize,
        i_moe: usize,
        latent_dim: usize,
    ) -> EResult<()> {
        if num_tasks == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_latent)
            .p(vram_pool)
            .p(task_tok)
            .p(task_slot)
            .p(task_up_s2)
            .p(inter_out)
            .i(num_tasks as i32)
            .i(i_moe as i32)
            .i(latent_dim as i32)
            .launch(
                &self.latent_moe_up_relu2,
                (ceil_div(i_moe, 8), num_tasks as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Batched NVFP4 LatentMoE `down_proj` + weighted FP32 accumulate into `accum_f32`.
    pub fn latent_moe_down_accum(
        &self,
        stream: &Stream,
        inter_in: u64,
        vram_pool: u64,
        task_tok: u64,
        task_slot: u64,
        task_scale: u64,
        accum_f32: u64,
        num_tasks: usize,
        i_moe: usize,
        latent_dim: usize,
    ) -> EResult<()> {
        if num_tasks == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(inter_in)
            .p(vram_pool)
            .p(task_tok)
            .p(task_slot)
            .p(task_scale)
            .p(accum_f32)
            .i(num_tasks as i32)
            .i(i_moe as i32)
            .i(latent_dim as i32)
            .launch(
                &self.latent_moe_down_accum,
                (ceil_div(latent_dim, 8), num_tasks as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Vectorized BF16x2 shared-expert `relu2` in-place.
    pub fn shared_relu2_bf16(&self, stream: &Stream, x: u64, n: usize) -> EResult<()> {
        KernelArgs::new().p(x).i(n as i32).launch(
            &self.shared_relu2_bf16,
            (ceil_div(n / 2, 256), 1, 1),
            (256, 1, 1),
            0,
            stream,
        )
    }

    /// Merge GPU FP32 accumulator + optional CPU FP32 accumulator into BF16.
    pub fn f32_merge_to_bf16(
        &self,
        stream: &Stream,
        gpu_acc: u64,
        cpu_acc: u64,
        out_bf16: u64,
        n: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(gpu_acc)
            .p(cpu_acc)
            .p(out_bf16)
            .i(n as i32)
            .launch(
                &self.f32_merge_to_bf16,
                (ceil_div(n, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Fused residual add (+ optional second residual + optional tap write + optional next RMSNorm).
    pub fn resid_add_norm_bf16(
        &self,
        stream: &Stream,
        x_resid: u64,
        sub_out: u64,
        sub_out2: u64,
        w_next: u64,
        out_norm: u64,
        tap_out: u64,
        rows: usize,
        dim: usize,
        tap_stride: usize,
        tap_col_off: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x_resid)
            .p(sub_out)
            .p(sub_out2)
            .p(w_next)
            .p(out_norm)
            .p(tap_out)
            .i(rows as i32)
            .i(dim as i32)
            .i(tap_stride as i32)
            .i(tap_col_off as i32)
            .f(eps)
            .launch(
                &self.resid_add_norm_bf16,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Built-in MTP `[enorm(embed); hnorm(h_prev)]` -> `[rows, 2*H]`.
    pub fn mtp_embed_concat_norm(
        &self,
        stream: &Stream,
        embed: u64,
        h_prev: u64,
        w_e: u64,
        w_h: u64,
        out_concat: u64,
        rows: usize,
        h_dim: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(embed)
            .p(h_prev)
            .p(w_e)
            .p(w_h)
            .p(out_concat)
            .i(rows as i32)
            .i(h_dim as i32)
            .f(eps)
            .launch(
                &self.mtp_embed_concat_norm,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Zero a 4-byte-aligned device buffer on `stream`.
    pub fn zero_bytes(&self, stream: &Stream, dst: u64, bytes: usize) -> EResult<()> {
        debug_assert!(bytes.is_multiple_of(4));
        let n_u32 = bytes / 4;
        if n_u32 == 0 {
            return Ok(());
        }
        KernelArgs::new().p(dst).i(n_u32 as i32).launch(
            &self.zero_u32,
            (ceil_div(n_u32, 256), 1, 1),
            (256, 1, 1),
            0,
            stream,
        )
    }

    /// LiLiCorr top-8 candidate extraction from BF16 logits `[k_cols, vocab_stride]`.
    pub fn lilicorr_topk8(
        &self,
        stream: &Stream,
        logits_bf16: u64,
        out_ids: u64,
        out_vals: u64,
        k_cols: usize,
        vocab: usize,
        vocab_stride: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(logits_bf16)
            .p(out_ids)
            .p(out_vals)
            .i(k_cols as i32)
            .i(vocab as i32)
            .i(vocab_stride as i32)
            .launch(
                &self.lilicorr_topk8,
                (k_cols as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Build `[k_cols * topk, d]` LiLiCorr lattice embeddings.
    pub fn lilicorr_build_lattice(
        &self,
        stream: &Stream,
        hidden_proj: u64,
        tok_proj_table: u64,
        cand_ids: u64,
        out_lattice: u64,
        k_cols: usize,
        topk: usize,
        d: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(hidden_proj)
            .p(tok_proj_table)
            .p(cand_ids)
            .p(out_lattice)
            .i(k_cols as i32)
            .i(topk as i32)
            .i(d as i32)
            .launch(
                &self.lilicorr_build_lattice,
                ((k_cols * topk) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// LiLiCorr multi-head self-attention across `l_nodes` lattice nodes (`num_heads=8, D=128`)
    /// reading row-major packed `qkv [l_nodes, 3 * num_heads * 128]`.
    pub fn lilicorr_lattice_attn(
        &self,
        stream: &Stream,
        qkv: u64,
        out: u64,
        l_nodes: usize,
        num_heads: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv)
            .p(out)
            .i(l_nodes as i32)
            .i(num_heads as i32)
            .launch(
                &self.lilicorr_lattice_attn,
                (num_heads as u32, l_nodes as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    /// LiLiCorr walk producing `k_cols` drafts with lossless SplitMix64 Shared-Gumbel coupling.
    pub fn lilicorr_walk(
        &self,
        stream: &Stream,
        cand_ids: u64,
        cand_vals: u64,
        corr_logits: u64,
        out_drafts: u64,
        k_cols: usize,
        topk: usize,
        logit_scale: f32,
        frontier: u64,
        temperature: f32,
        seed: u64,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(cand_ids)
            .p(cand_vals)
            .p(corr_logits)
            .p(out_drafts)
            .i(k_cols as i32)
            .i(topk as i32)
            .f(logit_scale)
            .p(frontier)
            .f(temperature)
            .p(seed)
            .launch(&self.lilicorr_walk, (1, 1, 1), (32, 1, 1), 0, stream)
    }

    /// Dynamic per-row BF16 -> FP8 E4M3FN quantizer (`x_fp8 [m, k]`, `x_scale [m]`).
    pub fn quant_bf16_to_fp8_row(
        &self,
        stream: &Stream,
        x_bf16: u64,
        out_fp8: u64,
        out_scale: u64,
        m: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x_bf16)
            .p(out_fp8)
            .p(out_scale)
            .i(m as i32)
            .i(k as i32)
            .launch(&self.quant_bf16_to_fp8_row, (m as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    /// SM120 FP8 `QMMA` (`m16n8k32`, 144-247 TF) dense linear (`N % 128 == 0`, `K % 64 == 0`).
    pub fn fp8_qmma_gemm_bf16(
        &self,
        stream: &Stream,
        x_fp8: u64,
        x_scale: u64,
        w_fp8: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        w_scale: f32,
    ) -> EResult<()> {
        debug_assert!(n.is_multiple_of(128) && k.is_multiple_of(64));
        KernelArgs::new()
            .p(x_fp8)
            .p(x_scale)
            .p(w_fp8)
            .p(y)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .f(w_scale)
            .launch(
                &self.fp8_qmma_gemm_bf16,
                (ceil_div(m, 128), (n / 128) as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// SM120 BF16 HMMA (`m16n8k16`, 64x64x32 4-stage `cp.async`, 3 CTAs/SM).
    /// Requires `n % 64 == 0`, `k % 32 == 0`, and 16B-aligned pointers.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_hmma(
        &self,
        stream: &Stream,
        w: u64,
        x: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> EResult<()> {
        debug_assert!(n.is_multiple_of(64) && k.is_multiple_of(32));
        debug_assert!((w | x | y) & 15 == 0);
        let func = if out_f32 {
            &self.bf16_gemm_hmma_f32
        } else {
            &self.bf16_gemm_hmma_bf16
        };
        KernelArgs::new()
            .p(w)
            .p(x)
            .p(y)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .launch(
                func,
                (ceil_div(m, 64), (n / 64) as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// SM120 FP8 `QMMA` fused QKV projection (`q_dim, kv_dim % 128 == 0`, `K % 64 == 0`).
    pub fn fp8_qmma_qkv_bf16(
        &self,
        stream: &Stream,
        x_fp8: u64,
        x_scale: u64,
        w_fp8: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        q_dim: usize,
        kv_dim: usize,
        q_scale: f32,
        k_scale: f32,
        v_scale: f32,
    ) -> EResult<()> {
        debug_assert!(n.is_multiple_of(128) && k.is_multiple_of(64));
        KernelArgs::new()
            .p(x_fp8)
            .p(x_scale)
            .p(w_fp8)
            .p(y)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .i(q_dim as i32)
            .i(kv_dim as i32)
            .f(q_scale)
            .f(k_scale)
            .f(v_scale)
            .launch(
                &self.fp8_qmma_qkv_bf16,
                (ceil_div(m, 128), (n / 128) as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// SM120 FP8 `QMMA` FlashAttention-2 NoPE GQA prefill (`D = 128`, `Br = Bc = 64`).
    pub fn fp8_gqa_prefill_qmma(
        &self,
        stream: &Stream,
        qkv: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        qkv_stride: usize,
        k_scale: f32,
        v_scale: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv)
            .p(k_cache)
            .p(v_cache)
            .p(out)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(qkv_stride as i32)
            .f(k_scale)
            .f(v_scale)
            .launch(
                &self.fp8_gqa_prefill_qmma,
                (ceil_div(t_rows, 64), n_q as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// Per-row dynamic BF16 -> Row-Major NVFP4 (block-16 E2M1 + UE4M3 scales + `inv_dx`).
    pub fn quant_bf16_to_nvfp4_rowmajor(
        &self,
        stream: &Stream,
        x_bf16: u64,
        out_codes: u64,
        out_scales: u64,
        out_inv_dx: u64,
        m: usize,
        k: usize,
    ) -> EResult<()> {
        if m == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_bf16)
            .p(out_codes)
            .p(out_scales)
            .p(out_inv_dx)
            .i(m as i32)
            .i(k as i32)
            .launch(
                &self.quant_bf16_to_nvfp4_rowmajor,
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Grouped NVFP4 `OMMA.SF` (`m16n8k64`, 472-572 TF) LatentMoE Up-Proj + ReLU^2.
    pub fn latent_moe_grouped_up_omma(
        &self,
        stream: &Stream,
        x_fp4: u64,
        x_scales: u64,
        x_inv_dx: u64,
        pool: u64,
        tiles: u64,
        flat_tok_ids: u64,
        inter_out: u64,
        num_tiles: usize,
        i_moe: usize,
        latent_dim: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_fp4)
            .p(x_scales)
            .p(x_inv_dx)
            .p(pool)
            .p(tiles)
            .p(flat_tok_ids)
            .p(inter_out)
            .i(num_tiles as i32)
            .i(i_moe as i32)
            .i(latent_dim as i32)
            .launch(
                &self.latent_moe_grouped_up_omma,
                ((i_moe / 64) as u32, num_tiles as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// Grouped NVFP4 `OMMA.SF` (`m16n8k64`, 472-572 TF) LatentMoE Down-Proj + Weighted FP32 accum.
    pub fn latent_moe_grouped_down_omma(
        &self,
        stream: &Stream,
        inter_fp4: u64,
        inter_scales: u64,
        inter_inv_dx: u64,
        pool: u64,
        tiles: u64,
        flat_tok_ids: u64,
        flat_weights: u64,
        accum_f32: u64,
        num_tiles: usize,
        i_moe: usize,
        latent_dim: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(inter_fp4)
            .p(inter_scales)
            .p(inter_inv_dx)
            .p(pool)
            .p(tiles)
            .p(flat_tok_ids)
            .p(flat_weights)
            .p(accum_f32)
            .i(num_tiles as i32)
            .i(i_moe as i32)
            .i(latent_dim as i32)
            .launch(
                &self.latent_moe_grouped_down_omma,
                ((latent_dim / 64) as u32, num_tiles as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// Grouped Exact W4A16 (`m16n8k16`) LatentMoE Up-Proj + ReLU^2 (zero A4 quant loss).
    pub fn latent_moe_grouped_up_w4a16(
        &self,
        stream: &Stream,
        x_latent: u64,
        pool: u64,
        tiles: u64,
        flat_tok_ids: u64,
        inter_out: u64,
        num_tiles: usize,
        i_moe: usize,
        latent_dim: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_latent)
            .p(pool)
            .p(tiles)
            .p(flat_tok_ids)
            .p(inter_out)
            .i(num_tiles as i32)
            .i(i_moe as i32)
            .i(latent_dim as i32)
            .launch(
                &self.latent_moe_grouped_up_w4a16,
                ((i_moe / 64) as u32, num_tiles as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// Grouped Exact W4A16 (`m16n8k16`) LatentMoE Down-Proj + Weighted FP32 accum.
    pub fn latent_moe_grouped_down_w4a16(
        &self,
        stream: &Stream,
        inter_in: u64,
        pool: u64,
        tiles: u64,
        flat_tok_ids: u64,
        flat_weights: u64,
        accum_f32: u64,
        num_tiles: usize,
        i_moe: usize,
        latent_dim: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(inter_in)
            .p(pool)
            .p(tiles)
            .p(flat_tok_ids)
            .p(flat_weights)
            .p(accum_f32)
            .i(num_tiles as i32)
            .i(i_moe as i32)
            .i(latent_dim as i32)
            .launch(
                &self.latent_moe_grouped_down_w4a16,
                ((latent_dim / 64) as u32, num_tiles as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// Multi-token (`1..=4` tokens/tile) Grouped Decode/Verify NVFP4 Up-Proj + ReLU^2.
    pub fn latent_moe_decode_up(
        &self,
        stream: &Stream,
        x_latent: u64,
        pool: u64,
        tiles: u64,
        flat_tok_ids: u64,
        inter_out: u64,
        num_tiles: usize,
        i_moe: usize,
        latent_dim: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_latent)
            .p(pool)
            .p(tiles)
            .p(flat_tok_ids)
            .p(inter_out)
            .i(num_tiles as i32)
            .i(i_moe as i32)
            .i(latent_dim as i32)
            .launch(
                &self.latent_moe_decode_up,
                (ceil_div(i_moe, 8), num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Multi-token (`1..=4` tokens/tile) Grouped Decode/Verify NVFP4 Down-Proj + Weighted FP32 accum.
    pub fn latent_moe_decode_down(
        &self,
        stream: &Stream,
        inter_in: u64,
        pool: u64,
        tiles: u64,
        flat_tok_ids: u64,
        flat_weights: u64,
        accum_f32: u64,
        num_tiles: usize,
        i_moe: usize,
        latent_dim: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(inter_in)
            .p(pool)
            .p(tiles)
            .p(flat_tok_ids)
            .p(flat_weights)
            .p(accum_f32)
            .i(num_tiles as i32)
            .i(i_moe as i32)
            .i(latent_dim as i32)
            .launch(
                &self.latent_moe_decode_down,
                (ceil_div(latent_dim, 8), num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// SM120 streaming Mamba-2 SSM recurrence (`Grid=(128,2)`, 8-lane sub-warps,
    /// inline 256-bit `L1::no_allocate.L2::evict_first.v8.b32`, 8-token SMEM B/C/dt/dA
    /// staging, single-pass algebraic readout `y = dA*(s.C) + dtx*(B.C) + D*x`).
    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_ssm_recurrence_fast(
        &self,
        stream: &Stream,
        xbc: u64,
        in_proj: u64,
        a_log: u64,
        d_skip: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        t: usize,
    ) -> EResult<()> {
        if t == 0 {
            return Ok(());
        }
        static SCALAR_SSM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_scalar = *SCALAR_SSM.get_or_init(|| {
            std::env::var("NEMOTRON35_SSM_SCALAR").ok().as_deref() == Some("1")
        });
        let func = if t >= 32 && !use_scalar {
            &self.mamba2_ssm_ssd32
        } else {
            &self.mamba2_ssm_recurrence_fast
        };
        KernelArgs::new()
            .p(xbc)
            .p(in_proj)
            .p(a_log)
            .p(d_skip)
            .p(dt_bias)
            .p(state)
            .p(out)
            .i(t as i32)
            .launch(func, (128, 2, 1), (256, 1, 1), 0, stream)
    }

    /// Vectorized 4x-BF16 causal depthwise Conv1d (K=4, WITH bias) + SiLU (`ex2.approx.ftz`).
    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_conv1d_silu_fast(
        &self,
        stream: &Stream,
        in_proj: u64,
        weight: u64,
        bias: u64,
        conv_state: u64,
        xbc_out: u64,
        t: usize,
        conv_dim: usize,
        in_proj_stride: usize,
        xbc_offset: usize,
    ) -> EResult<()> {
        if t == 0 {
            return Ok(());
        }
        debug_assert!(conv_dim.is_multiple_of(4));
        KernelArgs::new()
            .p(in_proj)
            .p(weight)
            .p(bias)
            .p(conv_state)
            .p(xbc_out)
            .i(t as i32)
            .i(conv_dim as i32)
            .i(in_proj_stride as i32)
            .i(xbc_offset as i32)
            .launch(
                &self.mamba2_conv1d_silu_fast,
                (ceil_div(conv_dim / 4, 256), ceil_div(t, 64), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }
}
