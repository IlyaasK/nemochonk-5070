//! Blackwell `sm_120a` Qwen4 custom kernel loader & typed safe wrappers.

use nemochonk_cuda::{Function, Module, Stream};
use nemochonk_kernels::{EResult, KernelArgs};

pub const QWEN4_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_sm120.cubin"));

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

pub struct Qwen4Sm120Kernels {
    _module: Module,
    hc_broadcast_embed: Function,
    hc_grouped_norm: Function,
    silu_inplace: Function,
    hc_mix_split: Function,
    hc_merge: Function,
    ple_gate_expand: Function,
    ple_conv1d: Function,
    ple_residual_add: Function,
    qsa_qkv_prep_fp4_store: Function,
    qsa_indexer_prep: Function,
    qsa_indexer_scores: Function,
    qsa_select_top_blocks: Function,
    qsa_fp4_decode_split: Function,
    qsa_merge_gate: Function,
    moe_router_topk8: Function,
    moe_nvfp4_gate_up_swiglu: Function,
    moe_nvfp4_down_accum: Function,
    moe_combine_shared: Function,
    mtp_fuse_streams: Function,
}

impl Qwen4Sm120Kernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(QWEN4_SM120_CUBIN)?;
        Ok(Qwen4Sm120Kernels {
            hc_broadcast_embed: module.function("qwen4_hc_broadcast_embed_kernel")?,
            hc_grouped_norm: module.function("qwen4_hc_grouped_norm_kernel")?,
            silu_inplace: module.function("qwen4_silu_inplace_bf16_kernel")?,
            hc_mix_split: module.function("qwen4_hc_mix_split_kernel")?,
            hc_merge: module.function("qwen4_hc_merge_kernel")?,
            ple_gate_expand: module.function("qwen4_ple_gate_expand_kernel")?,
            ple_conv1d: module.function("qwen4_ple_conv1d_kernel")?,
            ple_residual_add: module.function("qwen4_ple_residual_add_kernel")?,
            qsa_qkv_prep_fp4_store: module.function("qwen4_qsa_qkv_prep_fp4_store_kernel")?,
            qsa_indexer_prep: module.function("qwen4_qsa_indexer_prep_kernel")?,
            qsa_indexer_scores: module.function("qwen4_qsa_indexer_scores_kernel")?,
            qsa_select_top_blocks: module.function("qwen4_qsa_select_top_blocks_kernel")?,
            qsa_fp4_decode_split: module.function("qwen4_qsa_fp4_decode_split_kernel")?,
            qsa_merge_gate: module.function("qwen4_qsa_merge_gate_kernel")?,
            moe_router_topk8: module.function("qwen4_moe_router_topk8_kernel")?,
            moe_nvfp4_gate_up_swiglu: module.function("qwen4_moe_nvfp4_gate_up_swiglu_kernel")?,
            moe_nvfp4_down_accum: module.function("qwen4_moe_nvfp4_down_accum_kernel")?,
            moe_combine_shared: module.function("qwen4_moe_combine_shared_kernel")?,
            mtp_fuse_streams: module.function("qwen4_mtp_fuse_streams_kernel")?,
            _module: module,
        })
    }

    pub fn hc_broadcast_embed(
        &self,
        stream: &Stream,
        embed: u64,
        streams: u64,
        t_rows: usize,
        h_dim: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(embed)
            .p(streams)
            .i(t_rows as i32)
            .i(h_dim as i32)
            .launch(
                &self.hc_broadcast_embed,
                (ceil_div(t_rows * h_dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn hc_grouped_norm(
        &self,
        stream: &Stream,
        x: u64,
        w: u64,
        out: u64,
        t_rows: usize,
        h_dim: usize,
        hc_count: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(w)
            .p(out)
            .i(t_rows as i32)
            .i(h_dim as i32)
            .i(hc_count as i32)
            .f(eps)
            .launch(
                &self.hc_grouped_norm,
                (t_rows as u32, hc_count as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn silu_scaled_inplace(
        &self,
        stream: &Stream,
        x: u64,
        n: usize,
        inv_scale: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .i(n as i32)
            .f(inv_scale)
            .launch(&self.silu_inplace, (ceil_div(n, 256), 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_split(
        &self,
        stream: &Stream,
        mix_logits: u64,
        norm_x: u64,
        inject_raw: u64,
        sub_in: u64,
        inject_gates: u64,
        t_rows: usize,
        h_dim: usize,
        hc_count: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(mix_logits)
            .p(norm_x)
            .p(inject_raw)
            .p(sub_in)
            .p(inject_gates)
            .i(t_rows as i32)
            .i(h_dim as i32)
            .i(hc_count as i32)
            .launch(
                &self.hc_mix_split,
                (ceil_div(t_rows * h_dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn hc_merge(
        &self,
        stream: &Stream,
        streams: u64,
        sub_out: u64,
        inject_gates: u64,
        t_rows: usize,
        h_dim: usize,
        hc_count: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(streams)
            .p(sub_out)
            .p(inject_gates)
            .i(t_rows as i32)
            .i(h_dim as i32)
            .i(hc_count as i32)
            .launch(
                &self.hc_merge,
                (ceil_div(t_rows * h_dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn ple_gate_expand(
        &self,
        stream: &Stream,
        q_norm: u64,
        k_norm: u64,
        v_in: u64,
        gated_v: u64,
        t_rows: usize,
        h_dim: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_norm)
            .p(k_norm)
            .p(v_in)
            .p(gated_v)
            .i(t_rows as i32)
            .i(h_dim as i32)
            .launch(&self.ple_gate_expand, (t_rows as u32, 4, 1), (256, 1, 1), 0, stream)
    }

    pub fn ple_conv1d(
        &self,
        stream: &Stream,
        x: u64,
        weight: u64,
        conv_state: u64,
        out: u64,
        t_rows: usize,
        d_dim: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(weight)
            .p(conv_state)
            .p(out)
            .i(t_rows as i32)
            .i(d_dim as i32)
            .launch(
                &self.ple_conv1d,
                (ceil_div(d_dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn ple_residual_add(
        &self,
        stream: &Stream,
        streams: u64,
        gated_v: u64,
        conv_out: u64,
        n: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(streams)
            .p(gated_v)
            .p(conv_out)
            .i(n as i32)
            .launch(&self.ple_residual_add, (ceil_div(n, 256), 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_qkv_prep_fp4_store(
        &self,
        stream: &Stream,
        q_proj_out: u64,
        k_in: u64,
        v_in: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        q_out: u64,
        gate_out: u64,
        k_codes: u64,
        k_scales: u64,
        v_codes: u64,
        v_scales: u64,
        t_rows: usize,
        start_pos: usize,
        eps: f32,
        rope_theta: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_proj_out)
            .p(k_in)
            .p(v_in)
            .p(q_norm_w)
            .p(k_norm_w)
            .p(q_out)
            .p(gate_out)
            .p(k_codes)
            .p(k_scales)
            .p(v_codes)
            .p(v_scales)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .f(eps)
            .f(rope_theta)
            .launch(
                &self.qsa_qkv_prep_fp4_store,
                (18, t_rows as u32, 1),
                (64, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexer_prep(
        &self,
        stream: &Stream,
        qk_in: u64,
        q_ln_w: u64,
        k_ln_w: u64,
        q_idx_out: u64,
        k_raw_tail: u64,
        k_block_cache: u64,
        t_rows: usize,
        start_pos: usize,
        eps: f32,
        rope_theta: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qk_in)
            .p(q_ln_w)
            .p(k_ln_w)
            .p(q_idx_out)
            .p(k_raw_tail)
            .p(k_block_cache)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .f(eps)
            .f(rope_theta)
            .launch(&self.qsa_indexer_prep, (5, t_rows as u32, 1), (32, 1, 1), 0, stream)
    }

    pub fn qsa_indexer_scores(
        &self,
        stream: &Stream,
        q_idx: u64,
        k_block_cache: u64,
        scores: u64,
        t_rows: usize,
        start_pos: usize,
        num_blocks: usize,
    ) -> EResult<()> {
        if num_blocks == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(q_idx)
            .p(k_block_cache)
            .p(scores)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(num_blocks as i32)
            .launch(
                &self.qsa_indexer_scores,
                (num_blocks as u32, t_rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    pub fn qsa_select_top_blocks(
        &self,
        stream: &Stream,
        scores: u64,
        out_blocks: u64,
        out_counts: u64,
        t_rows: usize,
        num_blocks: usize,
        top_k: usize,
    ) -> EResult<()> {
        if num_blocks == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(scores)
            .p(out_blocks)
            .p(out_counts)
            .i(t_rows as i32)
            .i(num_blocks as i32)
            .i(top_k as i32)
            .launch(
                &self.qsa_select_top_blocks,
                (t_rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_fp4_decode_and_gate(
        &self,
        stream: &Stream,
        q: u64,
        k_codes: u64,
        k_scales: u64,
        v_codes: u64,
        v_scales: u64,
        sel_blocks: u64,
        sel_counts: u64,
        gate_in: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
        num_full_blocks: usize,
        top_k_stride: usize,
        num_splits: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q)
            .p(k_codes)
            .p(k_scales)
            .p(v_codes)
            .p(v_scales)
            .p(sel_blocks)
            .p(sel_counts)
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(num_full_blocks as i32)
            .i(top_k_stride as i32)
            .i(num_splits as i32)
            .launch(
                &self.qsa_fp4_decode_split,
                (num_splits as u32, 16, t_rows as u32),
                (32, 1, 1),
                0,
                stream,
            )?;
        KernelArgs::new()
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(gate_in)
            .p(out)
            .i(t_rows as i32)
            .i(num_splits as i32)
            .launch(&self.qsa_merge_gate, (16, t_rows as u32, 1), (32, 1, 1), 0, stream)
    }

    pub fn moe_router_topk8(
        &self,
        stream: &Stream,
        logits: u64,
        top_ids: u64,
        top_weights: u64,
        t_rows: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(logits)
            .p(top_ids)
            .p(top_weights)
            .i(t_rows as i32)
            .launch(&self.moe_router_topk8, (t_rows as u32, 1, 1), (32, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_nvfp4_gate_up_swiglu(
        &self,
        stream: &Stream,
        x: u64,
        rec_ptrs: u64,
        gate_s2: u64,
        up_s2: u64,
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
            .p(gate_s2)
            .p(up_s2)
            .p(tok_ids)
            .p(mid_out)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .launch(
                &self.moe_nvfp4_gate_up_swiglu,
                (ceil_div(i_dim, 4), num_slots as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_nvfp4_down_accum(
        &self,
        stream: &Stream,
        mid_in: u64,
        rec_ptrs: u64,
        down_s2: u64,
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
            .p(down_s2)
            .p(weights)
            .p(tok_ids)
            .p(out_f32)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .launch(
                &self.moe_nvfp4_down_accum,
                (ceil_div(h_dim, 4), num_slots as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    pub fn moe_combine_shared(
        &self,
        stream: &Stream,
        routed_f32: u64,
        shared_bf16: u64,
        shared_gate_raw: u64,
        out_bf16: u64,
        t_rows: usize,
        h_dim: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(routed_f32)
            .p(shared_bf16)
            .p(shared_gate_raw)
            .p(out_bf16)
            .i(t_rows as i32)
            .i(h_dim as i32)
            .launch(
                &self.moe_combine_shared,
                (ceil_div(t_rows * h_dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn mtp_fuse_streams(
        &self,
        stream: &Stream,
        proj_emb: u64,
        proj_hid: u64,
        out_streams: u64,
        t_rows: usize,
        h_dim: usize,
    ) -> EResult<()> {
        let total = t_rows * 4 * h_dim;
        KernelArgs::new()
            .p(proj_emb)
            .p(proj_hid)
            .p(out_streams)
            .i(t_rows as i32)
            .i(h_dim as i32)
            .launch(
                &self.mtp_fuse_streams,
                (ceil_div(total, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }
}
