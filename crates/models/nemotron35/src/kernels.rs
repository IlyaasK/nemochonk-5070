//! Blackwell `sm_120a` kernel bindings for `nemotron35_sm120.cubin`.

use nemochonk_cuda::{Function, Module, Stream};
use nemochonk_kernels::{EResult, KernelArgs};

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

pub const NEMOTRON35_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/nemotron35_sm120.cubin"));

pub struct Nemotron35Kernels {
    _module: Module,
    fp8_linear_bf16: Function,
    fp8_qkv_bf16: Function,
    fp8_lm_head_f32: Function,
    nope_fp8_kv_store: Function,
    fp8_gqa_split: Function,
    fp8_gqa_merge: Function,
    fp8_gqa_prefill: Function,
    router_topk: Function,
    latent_moe_up_relu2: Function,
    latent_moe_down_accum: Function,
    shared_relu2_bf16: Function,
    f32_merge_to_bf16: Function,
    resid_add_norm_bf16: Function,
    mtp_embed_concat_norm: Function,
    lilicorr_topk8: Function,
    lilicorr_lattice_attn: Function,
    zero_u32: Function,
    lilicorr_build_lattice: Function,
    lilicorr_walk: Function,
}

impl Nemotron35Kernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(NEMOTRON35_SM120_CUBIN)?;
        Ok(Nemotron35Kernels {
            fp8_linear_bf16: module.function("nemotron35_fp8_linear_bf16_kernel")?,
            fp8_qkv_bf16: module.function("nemotron35_fp8_qkv_bf16_kernel")?,
            fp8_lm_head_f32: module.function("nemotron35_fp8_lm_head_f32_kernel")?,
            nope_fp8_kv_store: module.function("nemotron35_nope_fp8_kv_store_kernel")?,
            fp8_gqa_split: module.function("nemotron35_fp8_gqa_split_kernel")?,
            fp8_gqa_merge: module.function("nemotron35_fp8_gqa_merge_kernel")?,
            fp8_gqa_prefill: module.function("nemotron35_fp8_gqa_prefill_kernel")?,
            router_topk: module.function("nemotron35_router_topk_kernel")?,
            latent_moe_up_relu2: module.function("nemotron35_latent_moe_up_relu2_kernel")?,
            latent_moe_down_accum: module.function("nemotron35_latent_moe_down_accum_kernel")?,
            shared_relu2_bf16: module.function("nemotron35_shared_relu2_bf16_kernel")?,
            f32_merge_to_bf16: module.function("nemotron35_f32_merge_to_bf16_kernel")?,
            resid_add_norm_bf16: module.function("nemotron35_resid_add_norm_bf16_kernel")?,
            mtp_embed_concat_norm: module.function("nemotron35_mtp_embed_concat_norm_kernel")?,
            lilicorr_topk8: module.function("nemotron35_lilicorr_topk8_bf16_kernel")?,
            lilicorr_lattice_attn: module.function("nemotron35_lilicorr_lattice_attn_kernel")?,
            zero_u32: module.function("nemotron35_zero_u32_kernel")?,
            lilicorr_build_lattice: module.function("nemotron35_lilicorr_build_lattice_kernel")?,
            lilicorr_walk: module.function("nemotron35_lilicorr_walk_kernel")?,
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
}
