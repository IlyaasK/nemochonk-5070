//! Shared Blackwell `sm_120a` Attention, Norm, RoPE, and DFlash2 kernel bindings.

use crate::context::KernelArgs;
use crate::{ceil_div, EResult};
use nemochonk_cuda::{Function, Module, Stream};
use std::sync::OnceLock;

fn attn_opt_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("NEMOCHONK_ATTN_OPT").as_deref(),
            Ok("1" | "true" | "TRUE" | "yes" | "on")
        )
    })
}

pub const ATTN_SM120_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attn_sm120.cubin"));

pub struct AttnSm120Kernels {
    _module: Module,
    rms_norm: Function,
    norm_resid_norm: Function,
    qk_prep_kv_store: Function,
    gqa_split: Function,
    gqa_merge_gate: Function,
    gqa_prefill: Function,
    gqa_prefill_mma16: Function,
    gqa_prefill_mma16_opt: Function,
    kvc_encode_e4m7: Function,
    kvc_decode_e4m7: Function,
    kvc_encode_eg: Function,
    kvc_decode_eg: Function,
    swiglu: Function,
    add_inplace: Function,
    dflash2_dyn_conv: Function,
    dflash2_ctx_kv_store: Function,
    dflash2_noncausal_swa: Function,
    dflash2_topk16: Function,
    dflash2_topk16_stage1: Function,
    dflash2_topk16_stage2: Function,
    dflash2_selector_walk: Function,
    dflash2_blk_qk_prep_graph: Function,
    dflash2_noncausal_swa_graph: Function,
    dflash2_selector_walk_graph: Function,
    argmax_rows_f32: Function,
}

impl AttnSm120Kernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(ATTN_SM120_CUBIN)?;
        Ok(AttnSm120Kernels {
            rms_norm: module.function("glimmer_rms_norm_bf16_kernel")?,
            norm_resid_norm: module.function("glimmer_norm_resid_norm_bf16_kernel")?,
            qk_prep_kv_store: module.function("glimmer_qk_prep_kv_store_kernel")?,
            gqa_split: module.function("glimmer_gqa_split_bf16_kernel")?,
            gqa_merge_gate: module.function("glimmer_gqa_merge_gate_bf16_kernel")?,
            gqa_prefill: module.function("glimmer_gqa_prefill_bf16_kernel")?,
            gqa_prefill_mma16: module.function("glimmer_gqa_prefill_mma16_bf16_kernel")?,
            gqa_prefill_mma16_opt: module.function("glimmer_gqa_prefill_mma16_opt_bf16_kernel")?,
            kvc_encode_e4m7: module.function("kvc_encode_e4m7_kernel")?,
            kvc_decode_e4m7: module.function("kvc_decode_e4m7_kernel")?,
            kvc_encode_eg: module.function("kvc_encode_eg_kernel")?,
            kvc_decode_eg: module.function("kvc_decode_eg_kernel")?,
            swiglu: module.function("glimmer_swiglu_bf16_kernel")?,
            add_inplace: module.function("glimmer_add_inplace_bf16_kernel")?,
            dflash2_dyn_conv: module.function("dflash2_dynamic_conv_bf16_kernel")?,
            dflash2_ctx_kv_store: module.function("dflash2_ctx_kv_store_kernel")?,
            dflash2_noncausal_swa: module.function("dflash2_noncausal_swa_bf16_kernel")?,
            dflash2_topk16: module.function("dflash2_topk16_bf16_kernel")?,
            dflash2_topk16_stage1: module.function("dflash2_topk16_stage1_bf16_kernel")?,
            dflash2_topk16_stage2: module.function("dflash2_topk16_stage2_kernel")?,
            dflash2_selector_walk: module.function("dflash2_candidate_selector_walk_kernel")?,
            dflash2_blk_qk_prep_graph: module.function("dflash2_blk_qk_prep_graph_kernel")?,
            dflash2_noncausal_swa_graph: module.function("dflash2_noncausal_swa_graph_kernel")?,
            dflash2_selector_walk_graph: module.function("dflash2_candidate_selector_walk_graph_kernel")?,
            argmax_rows_f32: module.function("glimmer_argmax_rows_f32_kernel")?,
            _module: module,
        })
    }

    pub fn rms_norm(
        &self,
        stream: &Stream,
        x: u64,
        w: u64,
        out: u64,
        rows: usize,
        dim: usize,
        eps: f32,
        unit_offset: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(w)
            .p(out)
            .i(rows as i32)
            .i(dim as i32)
            .f(eps)
            .i(i32::from(unit_offset))
            .launch(&self.rms_norm, (rows as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn norm_resid_norm(
        &self,
        stream: &Stream,
        x_resid: u64,
        sub_out: u64,
        w_post: u64,
        w_pre: u64,
        out_normed: u64,
        tap_out: u64,
        rows: usize,
        dim: usize,
        eps_post: f32,
        eps_pre: f32,
        pre_unit_offset: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x_resid)
            .p(sub_out)
            .p(w_post)
            .p(w_pre)
            .p(out_normed)
            .p(tap_out)
            .i(rows as i32)
            .i(dim as i32)
            .f(eps_post)
            .f(eps_pre)
            .i(i32::from(pre_unit_offset))
            .launch(
                &self.norm_resid_norm,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_prep_kv_store(
        &self,
        stream: &Stream,
        qkvg: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        q_out: u64,
        k_cache: u64,
        v_cache: u64,
        rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        qkvg_stride: usize,
        q_scale: f32,
        eps: f32,
        rope_theta: f32,
        ring_cap: i32,
        norm_unit_offset: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkvg)
            .p(q_norm_w)
            .p(k_norm_w)
            .p(q_out)
            .p(k_cache)
            .p(v_cache)
            .i(rows as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(qkvg_stride as i32)
            .f(q_scale)
            .f(eps)
            .f(rope_theta)
            .i(ring_cap)
            .i(i32::from(norm_unit_offset))
            .launch(
                &self.qk_prep_kv_store,
                ((n_q + n_kv) as u32, rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_split_merge(
        &self,
        stream: &Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        gate_in: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        ring_cap: usize,
        num_splits: usize,
        split_len: usize,
        gate_stride: usize,
        gate_col_offset: usize,
    ) -> EResult<()> {
        let col_groups = ceil_div(t_rows, 4);
        KernelArgs::new()
            .p(q)
            .p(k_cache)
            .p(v_cache)
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(ring_cap as i32)
            .i(num_splits as i32)
            .i(split_len as i32)
            .launch(
                &self.gqa_split,
                (num_splits as u32, n_kv as u32, col_groups),
                (128, 1, 1),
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
            .i(n_q as i32)
            .i(num_splits as i32)
            .i(gate_stride as i32)
            .i(gate_col_offset as i32)
            .launch(
                &self.gqa_merge_gate,
                (n_q as u32, t_rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_prefill(
        &self,
        stream: &Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        gate_in: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        ring_cap: usize,
        gate_stride: usize,
        gate_col_offset: usize,
    ) -> EResult<()> {
        let col_groups = ceil_div(t_rows, 4);
        let func = if n_kv > 0 && n_q == n_kv * 16 {
            if attn_opt_enabled() {
                &self.gqa_prefill_mma16_opt
            } else {
                &self.gqa_prefill_mma16
            }
        } else {
            &self.gqa_prefill
        };
        KernelArgs::new()
            .p(q)
            .p(k_cache)
            .p(v_cache)
            .p(gate_in)
            .p(out)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(ring_cap as i32)
            .i(gate_stride as i32)
            .i(gate_col_offset as i32)
            .launch(func, (col_groups, n_kv as u32, 1), (128, 1, 1), 0, stream)
    }

    pub fn swiglu_bf16(
        &self,
        stream: &Stream,
        gate_up: u64,
        out: u64,
        t_rows: usize,
        f_dim: usize,
    ) -> EResult<()> {
        let total = t_rows * f_dim;
        KernelArgs::new()
            .p(gate_up)
            .p(out)
            .i(t_rows as i32)
            .i(f_dim as i32)
            .launch(&self.swiglu, (ceil_div(total, 256), 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn add_inplace_bf16(
        &self,
        stream: &Stream,
        dst: u64,
        src: u64,
        n_elems: usize,
    ) -> EResult<()> {
        let pairs = n_elems / 2;
        KernelArgs::new()
            .p(dst)
            .p(src)
            .i(n_elems as i32)
            .launch(
                &self.add_inplace,
                (ceil_div(pairs, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_dynamic_conv(
        &self,
        stream: &Stream,
        y: u64,
        delta: u64,
        base_kernel: u64,
        resid: u64,
        out: u64,
        w_cols: usize,
        h_dim: usize,
        group_size: usize,
        side: i32,
    ) -> EResult<()> {
        let total = w_cols * h_dim;
        KernelArgs::new()
            .p(y)
            .p(delta)
            .p(base_kernel)
            .p(resid)
            .p(out)
            .i(w_cols as i32)
            .i(h_dim as i32)
            .i(group_size as i32)
            .i(side)
            .launch(
                &self.dflash2_dyn_conv,
                (ceil_div(total, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_ctx_kv_store(
        &self,
        stream: &Stream,
        k_in: u64,
        v_in: u64,
        k_norm: u64,
        k_ring: u64,
        v_ring: u64,
        rows: usize,
        start_pos: usize,
        n_kv: usize,
        ring_cap: usize,
        eps: f32,
        rope_theta: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(k_in)
            .p(v_in)
            .p(k_norm)
            .p(k_ring)
            .p(v_ring)
            .i(rows as i32)
            .i(start_pos as i32)
            .i(n_kv as i32)
            .i(ring_cap as i32)
            .f(eps)
            .f(rope_theta)
            .launch(
                &self.dflash2_ctx_kv_store,
                (n_kv as u32, rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_noncausal_swa(
        &self,
        stream: &Stream,
        q_blk: u64,
        k_blk: u64,
        v_blk: u64,
        k_ctx: u64,
        v_ctx: u64,
        out: u64,
        w_cols: usize,
        frontier: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        ring_cap: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_blk)
            .p(k_blk)
            .p(v_blk)
            .p(k_ctx)
            .p(v_ctx)
            .p(out)
            .i(w_cols as i32)
            .i(frontier as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(ring_cap as i32)
            .launch(
                &self.dflash2_noncausal_swa,
                (n_q as u32, w_cols as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    pub fn dflash2_topk16(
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
                &self.dflash2_topk16,
                (k_cols as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_selector_walk(
        &self,
        stream: &Stream,
        cand_ids: u64,
        cand_vals: u64,
        g_proj: u64,
        w_pred: u64,
        w_succ: u64,
        out_drafts: u64,
        anchor_id: u32,
        k_cols: usize,
        frontier: u64,
        temperature: f32,
        seed: u64,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(cand_ids)
            .p(cand_vals)
            .p(g_proj)
            .p(w_pred)
            .p(w_succ)
            .p(out_drafts)
            .u(anchor_id)
            .i(k_cols as i32)
            .p(frontier)
            .f(temperature)
            .p(seed)
            .launch(&self.dflash2_selector_walk, (1, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn argmax_rows_f32(
        &self,
        stream: &Stream,
        logits: u64,
        out_ids: u64,
        rows: usize,
        vocab: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(logits)
            .p(out_ids)
            .i(rows as i32)
            .i(vocab as i32)
            .launch(&self.argmax_rows_f32, (rows as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_topk16_fast(
        &self,
        stream: &Stream,
        logits_bf16: u64,
        part_ids: u64,
        part_vals: u64,
        out_ids: u64,
        out_vals: u64,
        k_cols: usize,
        vocab: usize,
        vocab_stride: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(logits_bf16)
            .p(part_ids)
            .p(part_vals)
            .i(k_cols as i32)
            .i(vocab as i32)
            .i(vocab_stride as i32)
            .launch(&self.dflash2_topk16_stage1, (16, k_cols as u32, 1), (256, 1, 1), 0, stream)?;
        KernelArgs::new()
            .p(part_ids)
            .p(part_vals)
            .p(out_ids)
            .p(out_vals)
            .i(k_cols as i32)
            .launch(&self.dflash2_topk16_stage2, (k_cols as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_blk_qk_prep_graph(
        &self,
        stream: &Stream,
        qkvg: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        params_ptr: u64,
        rows: usize,
        n_q: usize,
        n_kv: usize,
        qkvg_stride: usize,
        eps: f32,
        rope_theta: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkvg)
            .p(q_norm_w)
            .p(k_norm_w)
            .p(q_out)
            .p(k_out)
            .p(v_out)
            .p(params_ptr)
            .i(rows as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(qkvg_stride as i32)
            .f(eps)
            .f(rope_theta)
            .launch(
                &self.dflash2_blk_qk_prep_graph,
                ((n_q + n_kv) as u32, rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_noncausal_swa_graph(
        &self,
        stream: &Stream,
        q_blk: u64,
        k_blk: u64,
        v_blk: u64,
        k_ctx: u64,
        v_ctx: u64,
        out: u64,
        params_ptr: u64,
        w_cols: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        ring_cap: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_blk)
            .p(k_blk)
            .p(v_blk)
            .p(k_ctx)
            .p(v_ctx)
            .p(out)
            .p(params_ptr)
            .i(w_cols as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(ring_cap as i32)
            .launch(
                &self.dflash2_noncausal_swa_graph,
                (n_q as u32, w_cols as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_selector_walk_graph(
        &self,
        stream: &Stream,
        cand_ids: u64,
        cand_vals: u64,
        g_proj: u64,
        w_pred: u64,
        w_succ: u64,
        out_drafts: u64,
        params_ptr: u64,
        k_cols: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(cand_ids)
            .p(cand_vals)
            .p(g_proj)
            .p(w_pred)
            .p(w_succ)
            .p(out_drafts)
            .p(params_ptr)
            .i(k_cols as i32)
            .launch(
                &self.dflash2_selector_walk_graph,
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_prefill_opt(
        &self,
        stream: &Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        gate_in: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        ring_cap: usize,
        gate_stride: usize,
        gate_col_offset: usize,
    ) -> EResult<()> {
        let col_groups = ceil_div(t_rows, 4);
        KernelArgs::new()
            .p(q)
            .p(k_cache)
            .p(v_cache)
            .p(gate_in)
            .p(out)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(ring_cap as i32)
            .i(gate_stride as i32)
            .i(gate_col_offset as i32)
            .launch(
                &self.gqa_prefill_mma16_opt,
                (col_groups, n_kv as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    pub fn kvc_encode_e4m7(
        &self,
        stream: &Stream,
        in_bf16x2: u64,
        out_e4m7: u64,
        n_tiles: usize,
        exp_bias_shift: i32,
    ) -> EResult<()> {
        if n_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(in_bf16x2)
            .p(out_e4m7)
            .i(n_tiles as i32)
            .i(exp_bias_shift)
            .launch(&self.kvc_encode_e4m7, (n_tiles as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn kvc_decode_e4m7(
        &self,
        stream: &Stream,
        in_e4m7: u64,
        out_bf16x2: u64,
        n_tiles: usize,
        exp_bias_shift: i32,
    ) -> EResult<()> {
        if n_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(in_e4m7)
            .p(out_bf16x2)
            .i(n_tiles as i32)
            .i(exp_bias_shift)
            .launch(&self.kvc_decode_e4m7, (n_tiles as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn kvc_encode_eg(
        &self,
        stream: &Stream,
        raw_tiles: u64,
        out_coded: u64,
        tab_ptr: u64,
        n_tiles: usize,
    ) -> EResult<()> {
        if n_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(raw_tiles)
            .p(out_coded)
            .p(tab_ptr)
            .i(n_tiles as i32)
            .launch(&self.kvc_encode_eg, (ceil_div(n_tiles, 64), 1, 1), (64, 1, 1), 0, stream)
    }

    pub fn kvc_decode_eg(
        &self,
        stream: &Stream,
        coded_tiles: u64,
        raw_fallback: u64,
        tab_ptr: u64,
        out_e4m7: u64,
        n_tiles: usize,
    ) -> EResult<()> {
        if n_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(coded_tiles)
            .p(raw_fallback)
            .p(tab_ptr)
            .p(out_e4m7)
            .i(n_tiles as i32)
            .launch(&self.kvc_decode_eg, (n_tiles as u32, 1, 1), (32, 1, 1), 0, stream)
    }
}

/// Crossover & rewind state for lossless 12-bit `e4m7` + bidirectional Exp-Golomb KV coding.
/// Always call [`KvCodecState::on_rewind`] when truncating/rewinding sequence position
/// so stale coded tiles past `pos >> 4` are invalidated (`03_megaqwen_decode` v124 bugfix!).
#[derive(Debug, Clone, Copy)]
pub struct KvCodecState {
    pub coded: usize,
    pub eg_crossover_tokens: usize,
}

impl Default for KvCodecState {
    fn default() -> Self {
        Self {
            coded: 0,
            eg_crossover_tokens: 13_312,
        }
    }
}

impl KvCodecState {
    #[inline]
    pub fn should_use_eg(&self, seq_len: usize) -> bool {
        seq_len >= self.eg_crossover_tokens
    }

    #[inline]
    pub fn on_rewind(&mut self, pos: usize) {
        self.coded = self.coded.min(pos >> 4);
    }
}

/// Default coded stride per 32-token × 64-dim K+V `e4m7` tile (`6,144 B -> 5,568 B = -9.4%`).
pub const KVC_DEFAULT_STRIDE: u32 = 5568;

/// Host/device ABI mirror of `KvcTab` in `csrc/attn_sm120.cu` (`2,568 B`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvcTab {
    pub pair: [[u32; 256]; 2],
    pub code: [[u8; 256]; 2],
    pub stride: u32,
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<KvcTab>() == 2568);

impl KvcTab {
    /// Build a symmetric exponent-pair ranking table ordered by distance from the
    /// mid-binade exponent (optimal for normalized Gaussian/Laplace BF16 KV tensors
    /// packed into `0..15` via per-head `max_exp - 15` scaling).
    pub fn default_normal(stride: u32) -> Self {
        let mut weights = [0.0f64; 16];
        for (e, w) in weights.iter_mut().enumerate() {
            let d = (e as f64) - 12.0;
            *w = (-0.35 * d * d).exp();
        }
        Self::from_hist(&weights, &weights, stride)
    }

    /// Build a `KvcTab` from 16-bin single-exponent histograms for K (`h=0`) and V (`h=1`).
    pub fn from_hist(hist_k: &[f64; 16], hist_v: &[f64; 16], stride: u32) -> Self {
        let mut tab = KvcTab {
            pair: [[0u32; 256]; 2],
            code: [[0u8; 256]; 2],
            stride,
            pad: 0,
        };
        for (h, hist) in [hist_k, hist_v].into_iter().enumerate() {
            let mut order: Vec<(f64, u32)> = (0..256u32)
                .map(|p| {
                    let e0 = (p & 15) as usize;
                    let e1 = (p >> 4) as usize;
                    (hist[e0] * hist[e1], p)
                })
                .collect();
            order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (rank, &(_, p)) in order.iter().enumerate() {
                let e0 = p & 15;
                let e1 = p >> 4;
                tab.pair[h][rank] = (e0 << 7) | (e1 << 23);
                tab.code[h][p as usize] = rank as u8;
            }
        }
        tab
    }
}
