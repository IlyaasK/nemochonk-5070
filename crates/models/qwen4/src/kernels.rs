//! Blackwell `sm_120a` Qwen4 custom kernel loader & typed safe wrappers.

use nemochonk_cuda::{Function, Module, Stream};
use nemochonk_kernels::{EResult, KernelArgs};

pub const QWEN4_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_sm120.cubin"));

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4OmmaTile {
    pub rec_ptr: u64,
    pub gate_s2: f32,
    pub up_s2: f32,
    pub down_s2: f32,
    pub tile_start: i32,
    pub tile_len: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4PupsMoeTile {
    pub rec_ptr: u64,
    pub tile_start: i32,
    pub tile_len: i32,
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
    qsa_fp4_prefill_tc: Function,
    gdn_wy_prefill: Function,
    gdn_decode_fused: Function,
    quant_bf16_to_nvfp4_rowmajor: Function,
    moe_router_topk8: Function,
    moe_nvfp4_gate_up_swiglu: Function,
    moe_nvfp4_down_accum: Function,
    moe_nvfp4_omma_gate_up_swiglu: Function,
    moe_nvfp4_omma_down_accum: Function,
    moe_combine_shared: Function,
    swiglu_split_bf16: Function,
    f32_weighted_accum: Function,
    mtp_fuse_streams: Function,
    bf16_gemm_tc: Function,
    pups_fwht512_sign: Function,
    pups_q8_gemv: Function,
    pups_q8_gemv_splitk: Function,
    pups_q8_gemv_splitk_v2: Function,
    pups_quant_to_s8_k128: Function,
    pups_q8_gemm_imma: Function,
    pups_q8_gemm_imma_bn32: Function,
    pups_moe_decode_gate_up_swiglu: Function,
    pups_moe_decode_down_accum: Function,
    pups_moe_grouped_gate_up_swiglu: Function,
    pups_moe_grouped_down_accum: Function,
    pups_qsa_qkv_prep_fp4_store_pos: Function,
    pups_qsa_fp4_decode_split_pos: Function,
    pups_gdn_conv1d_silu_tiled: Function,
    pups_gdn_wy_prefill: Function,
    pups_hc_mix_split_v2: Function,
    pups_hc_merge_v2: Function,
    pups_hc_block_inject: Function,
    pups_qsa_fp4_prefill_tc_v2: Function,
    pups_qsa_fp4_prefill_tc_sparse: Function,
    pups_qsa_indexer_prep: Function,
    // R2 Pack-of-Pups kernels
    pups_zero_f32: Function,
    pups_discard_l2: Function,
    pups_replicate_x4_bf16: Function,
    pups_hc_norm_quant_inject: Function,
    pups_hc_merge_norm_quant_inject: Function,
    pups_hc_mix_up_split: Function,
    pups_q8_gemm_imma_bm128: Function,
    pups_q8_gemm_imma_bm64_bn128_bk128: Function,
    pups_fwht512_sign_quant_s8: Function,
    pups_fwht512_sign_quant_nvfp4: Function,
    pups_unpack_experts_to_s8: Function,
    pups_moe_s8_grouped_gate_up_swiglu: Function,
    pups_moe_s8_grouped_down_accum: Function,
    pups_unpack_experts_to_nvfp4: Function,
    pups_unpack_experts_to_nvfp4_opt: Function,
    pups_q8_gemm_tma_128_bf16: Function,
    pups_q8_gemm_tma_128_f32: Function,
    pups_moe_omma_gu_v2: Function,
    pups_moe_omma_dn_v2: Function,
    pups_moe_omma_gu_v3: Function,
    pups_moe_omma_dn_v3: Function,
    pups_gdn_wy_prefill_v2: Function,
    pups_gdn_wy_prefill_v3: Function,
    pups_gdn_sigmoid_norm: Function,
    pups_gdn_decode_fused: Function,
    pups_qsa_fp4_prefill_tc_v3: Function,
    pups_qsa_fp4_prefill_tc_sparse_v2: Function,
    pups_qsa_fp4_prefill_gqa4_dense: Function,
    pups_qsa_fp4_prefill_gqa4_sparse: Function,
    pups_q8_gemv_stream_m1: Function,
    pups_q8_gemv_stream_m1_ld16: Function,
    pups_moe_decode_gate_up_swiglu_v2: Function,
    pups_moe_decode_down_accum_v2: Function,
    pups_moe_decode_gate_up_swiglu_v3: Function,
    pups_moe_decode_down_accum_v3: Function,
    pups_hc_merge_norm_inject_m1: Function,
    pups_hc_silu_mix_up_split_m1: Function,
    // Lock #27 Pups-Push kernels
    pups_unpack_experts_to_nvfp4_opt_v2: Function,
    pups_q8_gemm_tma_64x128_bf16: Function,
    pups_silu_scaled_quant_s8_k128: Function,
    pups_moe_decode_gate_up_swiglu_v4: Function,
    pups_moe_decode_down_accum_v4: Function,
    pups_q8_gemv_splitk_v3: Function,
    pups_hc_silu_mix_up_split_m1_v2: Function,
    pups_q8_gemv_stream_m1_nodep: Function,
    qsa_indexer_scores_tc: Function,
    pups_hc_merge_norm_inject_mix_down_m1: Function,
    pups_q8_gate_up_swiglu_m1: Function,
    pups_bf16_gemv_pair_m1: Function,
}

impl Qwen4Sm120Kernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(QWEN4_SM120_CUBIN)?;
        let pups_hc_mix_up_split = module.function("qwen4_pups_hc_mix_up_split_kernel")?;
        pups_hc_mix_up_split.set_max_dynamic_shared(50_176)?;
        let pups_q8_gemm_imma_bm128 = module.function("qwen4_pups_q8_gemm_imma_bm128_kernel")?;
        pups_q8_gemm_imma_bm128.set_max_dynamic_shared(99_840)?;
        let pups_q8_gemm_imma_bm64_bn128_bk128 =
            module.function("qwen4_pups_q8_gemm_imma_bm64_bn128_bk128_kernel")?;
        pups_q8_gemm_imma_bm64_bn128_bk128.set_max_dynamic_shared(50_176)?;
        let pups_q8_gemm_tma_128_bf16 =
            module.function("qwen4_pups_q8_gemm_tma_128x128x128_3s_bf16_kernel")?;
        pups_q8_gemm_tma_128_bf16.set_max_dynamic_shared(98_304)?;
        let pups_q8_gemm_tma_128_f32 =
            module.function("qwen4_pups_q8_gemm_tma_128x128x128_3s_f32_kernel")?;
        pups_q8_gemm_tma_128_f32.set_max_dynamic_shared(98_304)?;
        let pups_q8_gemm_tma_64x128_bf16 =
            module.function("qwen4_pups_q8_gemm_tma_64x128x128_4s_bf16_kernel")?;
        pups_q8_gemm_tma_64x128_bf16.set_max_dynamic_shared(98_304)?;
        let pups_moe_s8_grouped_gate_up_swiglu =
            module.function("qwen4_pups_moe_s8_grouped_gate_up_swiglu_kernel")?;
        pups_moe_s8_grouped_gate_up_swiglu.set_max_dynamic_shared(50_432)?;
        let pups_qsa_fp4_prefill_tc_v3 =
            module.function("qwen4_pups_qsa_fp4_prefill_tc_v3_kernel")?;
        pups_qsa_fp4_prefill_tc_v3.set_max_dynamic_shared(53_248)?;
        let pups_qsa_fp4_prefill_gqa4_dense =
            module.function("qwen4_pups_qsa_fp4_prefill_gqa4_dense_kernel")?;
        pups_qsa_fp4_prefill_gqa4_dense.set_max_dynamic_shared(47_616)?;
        let pups_qsa_fp4_prefill_gqa4_sparse =
            module.function("qwen4_pups_qsa_fp4_prefill_gqa4_sparse_kernel")?;
        pups_qsa_fp4_prefill_gqa4_sparse.set_max_dynamic_shared(49_696)?;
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
            qsa_fp4_prefill_tc: module.function("qwen4_qsa_fp4_prefill_tc_kernel")?,
            gdn_wy_prefill: module.function("qwen4_gdn_wy_prefill_kernel")?,
            gdn_decode_fused: module.function("qwen4_gdn_decode_fused_kernel")?,
            quant_bf16_to_nvfp4_rowmajor: module
                .function("qwen4_quant_bf16_to_nvfp4_rowmajor_kernel")?,
            moe_router_topk8: module.function("qwen4_moe_router_topk8_kernel")?,
            moe_nvfp4_gate_up_swiglu: module.function("qwen4_moe_nvfp4_gate_up_swiglu_kernel")?,
            moe_nvfp4_down_accum: module.function("qwen4_moe_nvfp4_down_accum_kernel")?,
            moe_nvfp4_omma_gate_up_swiglu: module
                .function("qwen4_moe_nvfp4_omma_gate_up_swiglu_kernel")?,
            moe_nvfp4_omma_down_accum: module
                .function("qwen4_moe_nvfp4_omma_down_accum_kernel")?,
            moe_combine_shared: module.function("qwen4_moe_combine_shared_kernel")?,
            swiglu_split_bf16: module.function("qwen4_swiglu_split_bf16_kernel")?,
            f32_weighted_accum: module.function("qwen4_f32_weighted_accum_kernel")?,
            mtp_fuse_streams: module.function("qwen4_mtp_fuse_streams_kernel")?,
            bf16_gemm_tc: module.function("qwen4_bf16_gemm_tc_kernel")?,
            pups_fwht512_sign: module.function("qwen4_pups_fwht512_sign_kernel")?,
            pups_q8_gemv: module.function("qwen4_pups_q8_gemv_kernel")?,
            pups_q8_gemv_splitk: module.function("qwen4_pups_q8_gemv_splitk_kernel")?,
            pups_q8_gemv_splitk_v2: module.function("qwen4_pups_q8_gemv_splitk_v2_kernel")?,
            pups_quant_to_s8_k128: module.function("qwen4_pups_quant_to_s8_k128_kernel")?,
            pups_q8_gemm_imma: module.function("qwen4_pups_q8_gemm_imma_kernel")?,
            pups_q8_gemm_imma_bn32: module.function("qwen4_pups_q8_gemm_imma_bn32_kernel")?,
            pups_moe_decode_gate_up_swiglu: module
                .function("qwen4_pups_moe_decode_gate_up_swiglu_kernel")?,
            pups_moe_decode_down_accum: module
                .function("qwen4_pups_moe_decode_down_accum_kernel")?,
            pups_moe_grouped_gate_up_swiglu: module
                .function("qwen4_pups_moe_grouped_gate_up_swiglu_kernel")?,
            pups_moe_grouped_down_accum: module
                .function("qwen4_pups_moe_grouped_down_accum_kernel")?,
            pups_qsa_qkv_prep_fp4_store_pos: module
                .function("qwen4_pups_qsa_qkv_prep_fp4_store_pos_kernel")?,
            pups_qsa_fp4_decode_split_pos: module
                .function("qwen4_pups_qsa_fp4_decode_split_pos_kernel")?,
            pups_gdn_conv1d_silu_tiled: module
                .function("qwen4_pups_gdn_conv1d_silu_tiled_kernel")?,
            pups_gdn_wy_prefill: module.function("qwen4_pups_gdn_wy_prefill_kernel")?,
            pups_hc_mix_split_v2: module.function("qwen4_pups_hc_mix_split_v2_kernel")?,
            pups_hc_merge_v2: module.function("qwen4_pups_hc_merge_v2_kernel")?,
            pups_hc_block_inject: module.function("qwen4_pups_hc_block_inject_kernel")?,
            pups_qsa_fp4_prefill_tc_v2: module
                .function("qwen4_pups_qsa_fp4_prefill_tc_v2_kernel")?,
            pups_qsa_fp4_prefill_tc_sparse: module
                .function("qwen4_pups_qsa_fp4_prefill_tc_sparse_kernel")?,
            pups_qsa_indexer_prep: module.function("qwen4_pups_qsa_indexer_prep_kernel")?,
            pups_zero_f32: module.function("qwen4_pups_zero_f32_kernel")?,
            pups_discard_l2: module.function("qwen4_pups_discard_l2_kernel")?,
            pups_replicate_x4_bf16: module.function("qwen4_pups_replicate_x4_bf16_kernel")?,
            pups_hc_norm_quant_inject: module.function("qwen4_pups_hc_norm_quant_inject_kernel")?,
            pups_hc_merge_norm_quant_inject: module
                .function("qwen4_pups_hc_merge_norm_quant_inject_kernel")?,
            pups_hc_mix_up_split,
            pups_q8_gemm_imma_bm128,
            pups_q8_gemm_imma_bm64_bn128_bk128,
            pups_fwht512_sign_quant_s8: module
                .function("qwen4_pups_fwht512_sign_quant_s8_kernel")?,
            pups_fwht512_sign_quant_nvfp4: module
                .function("qwen4_pups_fwht512_sign_quant_nvfp4_kernel")?,
            pups_unpack_experts_to_s8: module.function("qwen4_pups_unpack_experts_to_s8_kernel")?,
            pups_moe_s8_grouped_gate_up_swiglu,
            pups_moe_s8_grouped_down_accum: module
                .function("qwen4_pups_moe_s8_grouped_down_accum_kernel")?,
            pups_unpack_experts_to_nvfp4: module
                .function("qwen4_pups_unpack_experts_to_nvfp4_kernel")?,
            pups_unpack_experts_to_nvfp4_opt: module
                .function("qwen4_pups_unpack_experts_to_nvfp4_opt_kernel")?,
            pups_q8_gemm_tma_128_bf16,
            pups_q8_gemm_tma_128_f32,
            pups_moe_omma_gu_v2: module.function("qwen4_pups_moe_omma_gu_v2_kernel")?,
            pups_moe_omma_dn_v2: module.function("qwen4_pups_moe_omma_dn_v2_kernel")?,
            pups_moe_omma_gu_v3: module.function("qwen4_pups_moe_omma_gu_v3_kernel")?,
            pups_moe_omma_dn_v3: module.function("qwen4_pups_moe_omma_dn_v3_kernel")?,
            pups_gdn_wy_prefill_v2: module.function("qwen4_pups_gdn_wy_prefill_v2_kernel")?,
            pups_gdn_wy_prefill_v3: module.function("qwen4_pups_gdn_wy_prefill_v3_kernel")?,
            pups_gdn_sigmoid_norm: module.function("qwen4_pups_gdn_sigmoid_norm_kernel")?,
            pups_gdn_decode_fused: module.function("qwen4_pups_gdn_decode_fused_kernel")?,
            pups_qsa_fp4_prefill_tc_v3,
            pups_qsa_fp4_prefill_tc_sparse_v2: module
                .function("qwen4_pups_qsa_fp4_prefill_tc_sparse_v2_kernel")?,
            pups_qsa_fp4_prefill_gqa4_dense,
            pups_qsa_fp4_prefill_gqa4_sparse,
            pups_q8_gemv_stream_m1: module.function("qwen4_pups_q8_gemv_stream_m1_kernel")?,
            pups_q8_gemv_stream_m1_ld16: module
                .function("qwen4_pups_q8_gemv_stream_m1_ld16_kernel")?,
            pups_moe_decode_gate_up_swiglu_v2: module
                .function("qwen4_pups_moe_decode_gate_up_swiglu_v2_kernel")?,
            pups_moe_decode_down_accum_v2: module
                .function("qwen4_pups_moe_decode_down_accum_v2_kernel")?,
            pups_moe_decode_gate_up_swiglu_v3: module
                .function("qwen4_pups_moe_decode_gate_up_swiglu_v3_kernel")?,
            pups_moe_decode_down_accum_v3: module
                .function("qwen4_pups_moe_decode_down_accum_v3_kernel")?,
            pups_hc_merge_norm_inject_m1: module
                .function("qwen4_pups_hc_merge_norm_inject_m1_kernel")?,
            pups_hc_silu_mix_up_split_m1: module
                .function("qwen4_pups_hc_silu_mix_up_split_m1_kernel")?,
            pups_unpack_experts_to_nvfp4_opt_v2: module
                .function("qwen4_pups_unpack_experts_to_nvfp4_opt_v2_kernel")?,
            pups_q8_gemm_tma_64x128_bf16,
            pups_silu_scaled_quant_s8_k128: module
                .function("qwen4_pups_silu_scaled_quant_s8_k128_kernel")?,
            pups_moe_decode_gate_up_swiglu_v4: module
                .function("qwen4_pups_moe_decode_gate_up_swiglu_v4_kernel")?,
            pups_moe_decode_down_accum_v4: module
                .function("qwen4_pups_moe_decode_down_accum_v4_kernel")?,
            pups_q8_gemv_splitk_v3: module.function("qwen4_pups_q8_gemv_splitk_v3_kernel")?,
            pups_hc_silu_mix_up_split_m1_v2: module
                .function("qwen4_pups_hc_silu_mix_up_split_m1_v2_kernel")?,
            pups_q8_gemv_stream_m1_nodep: module
                .function("qwen4_pups_q8_gemv_stream_m1_nodep_kernel")?,
            qsa_indexer_scores_tc: module
                .function("qwen4_qsa_indexer_scores_tc_kernel")?,
            pups_hc_merge_norm_inject_mix_down_m1: module
                .function("qwen4_pups_hc_merge_norm_inject_mix_down_m1_kernel")?,
            pups_q8_gate_up_swiglu_m1: module
                .function("qwen4_pups_q8_gate_up_swiglu_m1_kernel")?,
            pups_bf16_gemv_pair_m1: module
                .function("qwen4_pups_bf16_gemv_pair_m1_kernel")?,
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

    pub fn qsa_indexer_scores_tc(
        &self,
        stream: &Stream,
        q_idx: u64,
        k_block_cache: u64,
        scores: u64,
        t_rows: usize,
        start_pos: usize,
        num_blocks: usize,
    ) -> EResult<()> {
        if num_blocks == 0 || t_rows == 0 {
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
                &self.qsa_indexer_scores_tc,
                (ceil_div(num_blocks, 64), ceil_div(t_rows, 16), 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_hc_merge_norm_inject_mix_down_m1(
        &self,
        stream: &Stream,
        q_w: u64,
        s_w: u64,
        streams_in: u64,
        streams_out: u64,
        sub_out: u64,
        prev_gates: u64,
        norm_w: u64,
        inj_w: u64,
        streams_norm: u64,
        inj_part: u64,
        out_lr: u64,
        n: usize,
        h: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_w)
            .p(s_w)
            .p(streams_in)
            .p(streams_out)
            .p(sub_out)
            .p(prev_gates)
            .p(norm_w)
            .p(inj_w)
            .p(streams_norm)
            .p(inj_part)
            .p(out_lr)
            .i(n as i32)
            .i(h as i32)
            .f(eps)
            .launch(
                &self.pups_hc_merge_norm_inject_mix_down_m1,
                (n as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_q8_gate_up_swiglu_m1(
        &self,
        stream: &Stream,
        g_q: u64,
        g_s: u64,
        u_q: u64,
        u_s: u64,
        sg_w: u64,
        x: u64,
        mid_out: u64,
        sg_out: u64,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let grid_x = (n + usize::from(sg_w != 0 && sg_out != 0)) as u32;
        KernelArgs::new()
            .p(g_q)
            .p(g_s)
            .p(u_q)
            .p(u_s)
            .p(sg_w)
            .p(x)
            .p(mid_out)
            .p(sg_out)
            .i(n as i32)
            .i(k as i32)
            .launch(
                &self.pups_q8_gate_up_swiglu_m1,
                (grid_x, 1, 1),
                (64, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_bf16_gemv_pair_m1(
        &self,
        stream: &Stream,
        wa: u64,
        wb: u64,
        x: u64,
        out_a: u64,
        out_b: u64,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(wa)
            .p(wb)
            .p(x)
            .p(out_a)
            .p(out_b)
            .i(n as i32)
            .i(k as i32)
            .launch(
                &self.pups_bf16_gemv_pair_m1,
                ((n * 2) as u32, 1, 1),
                (128, 1, 1),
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
        KernelArgs::new()
            .p(mid_in)
            .p(rec_ptrs)
            .p(down_s2)
            .p(weights)
            .p(out_ids)
            .p(out_f32)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .i(i32::from(det_slots))
            .launch(
                &self.moe_nvfp4_down_accum,
                (ceil_div(h_dim, 4), num_slots as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_shared(
        &self,
        stream: &Stream,
        routed_f32: u64,
        cpu_routed_f32: u64,
        shared_bf16: u64,
        shared_gate_raw: u64,
        out_bf16: u64,
        t_rows: usize,
        h_dim: usize,
        det_slots: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(routed_f32)
            .p(cpu_routed_f32)
            .p(shared_bf16)
            .p(shared_gate_raw)
            .p(out_bf16)
            .i(t_rows as i32)
            .i(h_dim as i32)
            .i(i32::from(det_slots))
            .launch(
                &self.moe_combine_shared,
                (ceil_div(t_rows * h_dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn swiglu_split_bf16(
        &self,
        stream: &Stream,
        gate: u64,
        up: u64,
        out: u64,
        n_elems: usize,
    ) -> EResult<()> {
        let n_pairs = n_elems.div_ceil(2);
        KernelArgs::new()
            .p(gate)
            .p(up)
            .p(out)
            .i(n_elems as i32)
            .launch(
                &self.swiglu_split_bf16,
                (ceil_div(n_pairs, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn f32_weighted_accum(
        &self,
        stream: &Stream,
        src_f32: u64,
        dst_f32: u64,
        weight: f32,
        n: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(src_f32)
            .p(dst_f32)
            .f(weight)
            .i(n as i32)
            .launch(
                &self.f32_weighted_accum,
                (ceil_div(n, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_wy_prefill(
        &self,
        stream: &Stream,
        qkv: u64,
        a_in: u64,
        b_in: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        t_rows: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv)
            .p(a_in)
            .p(b_in)
            .p(a_log)
            .p(dt_bias)
            .p(state)
            .p(out)
            .i(t_rows as i32)
            .launch(&self.gdn_wy_prefill, (32, 8, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_decode_fused(
        &self,
        stream: &Stream,
        qkv: u64,
        z_in: u64,
        norm_w: u64,
        a_in: u64,
        b_in: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        t_rows: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv)
            .p(z_in)
            .p(norm_w)
            .p(a_in)
            .p(b_in)
            .p(a_log)
            .p(dt_bias)
            .p(state)
            .p(out)
            .i(t_rows as i32)
            .f(eps)
            .launch(&self.gdn_decode_fused, (32, 1, 1), (512, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_fp4_prefill_tc(
        &self,
        stream: &Stream,
        q: u64,
        k_codes: u64,
        k_scales: u64,
        v_codes: u64,
        v_scales: u64,
        gate_in: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q)
            .p(k_codes)
            .p(k_scales)
            .p(v_codes)
            .p(v_scales)
            .p(gate_in)
            .p(out)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .launch(
                &self.qsa_fp4_prefill_tc,
                (ceil_div(t_rows, 32), 16, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    pub fn quant_bf16_to_nvfp4_rowmajor(
        &self,
        stream: &Stream,
        x: u64,
        out_codes: u64,
        out_scales: u64,
        out_s2: u64,
        rows: usize,
        k_dim: usize,
    ) -> EResult<()> {
        if rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x)
            .p(out_codes)
            .p(out_scales)
            .p(out_s2)
            .i(rows as i32)
            .i(k_dim as i32)
            .launch(
                &self.quant_bf16_to_nvfp4_rowmajor,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_nvfp4_omma_gate_up_swiglu(
        &self,
        stream: &Stream,
        x_codes: u64,
        x_scales: u64,
        x_s2: u64,
        tiles: u64,
        src_toks: u64,
        dst_rows: u64,
        mid_bf16: u64,
        num_tiles: usize,
        h_dim: usize,
        i_dim: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_codes)
            .p(x_scales)
            .p(x_s2)
            .p(tiles)
            .p(src_toks)
            .p(dst_rows)
            .p(mid_bf16)
            .i(num_tiles as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .launch(
                &self.moe_nvfp4_omma_gate_up_swiglu,
                ((i_dim / 64) as u32, num_tiles as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_nvfp4_omma_down_accum(
        &self,
        stream: &Stream,
        mid_codes: u64,
        mid_scales: u64,
        mid_s2: u64,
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
            .p(mid_codes)
            .p(mid_scales)
            .p(mid_s2)
            .p(tiles)
            .p(src_rows)
            .p(dst_toks)
            .p(route_weights)
            .p(out_f32)
            .i(num_tiles as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .launch(
                &self.moe_nvfp4_omma_down_accum,
                ((h_dim / 64) as u32, num_tiles as u32, 1),
                (128, 1, 1),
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

    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_tc(
        &self,
        stream: &Stream,
        w: u64,
        x: u64,
        out_bf16: u64,
        out_f32: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(w)
            .p(x)
            .p(out_bf16)
            .p(out_f32)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .launch(
                &self.bf16_gemm_tc,
                (ceil_div(n, 128), ceil_div(m, 128), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn pups_fwht512_sign(
        &self,
        stream: &Stream,
        x: u64,
        signs: u64,
        out_bf16: u64,
        out_f32: u64,
        m: usize,
        n: usize,
    ) -> EResult<()> {
        if m == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x)
            .p(signs)
            .p(out_bf16)
            .p(out_f32)
            .i(m as i32)
            .i(n as i32)
            .launch(
                &self.pups_fwht512_sign,
                ((n / 512) as u32, m as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_q8_gemv(
        &self,
        stream: &Stream,
        q_w: u64,
        s_w: u64,
        x: u64,
        out_bf16: u64,
        out_f32: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        if m == 1 && n <= 512 {
            return KernelArgs::new()
                .p(q_w)
                .p(s_w)
                .p(x)
                .p(out_bf16)
                .p(out_f32)
                .i(n as i32)
                .i(k as i32)
                .launch(&self.pups_q8_gemv_splitk, (n as u32, 1, 1), (128, 1, 1), 0, stream);
        }
        let rows_per_cta = if m == 1 && k == 256 {
            16
        } else if m == 1 && k == 512 {
            8
        } else {
            4
        };
        KernelArgs::new()
            .p(q_w)
            .p(s_w)
            .p(x)
            .p(out_bf16)
            .p(out_f32)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .launch(&self.pups_q8_gemv, (ceil_div(n, rows_per_cta), 1, 1), (128, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_q8_gemv_splitk_v2(
        &self,
        stream: &Stream,
        q_w: u64,
        s_w: u64,
        x: u64,
        out_bf16: u64,
        out_f32: u64,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_w)
            .p(s_w)
            .p(x)
            .p(out_bf16)
            .p(out_f32)
            .i(n as i32)
            .i(k as i32)
            .launch(&self.pups_q8_gemv_splitk_v2, (n as u32, 1, 1), (128, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_quant_to_s8_k128(
        &self,
        stream: &Stream,
        x_bf16: u64,
        x_f32: u64,
        out_s8: u64,
        out_sc: u64,
        out_sum: u64,
        rows: usize,
        k: usize,
    ) -> EResult<()> {
        if rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_bf16)
            .p(x_f32)
            .p(out_s8)
            .p(out_sc)
            .p(out_sum)
            .i(rows as i32)
            .i(k as i32)
            .launch(
                &self.pups_quant_to_s8_k128,
                (rows as u32, (k / 128) as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_q8_gemm_imma(
        &self,
        stream: &Stream,
        q_w: u64,
        s_w: u64,
        x_s8: u64,
        x_sc: u64,
        x_sum: u64,
        out_bf16: u64,
        out_f32: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        if n <= 512 && m >= 64 {
            return KernelArgs::new()
                .p(q_w)
                .p(s_w)
                .p(x_s8)
                .p(x_sc)
                .p(x_sum)
                .p(out_bf16)
                .p(out_f32)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .launch(
                    &self.pups_q8_gemm_imma_bn32,
                    (ceil_div(n, 32), ceil_div(m, 64), 1),
                    (128, 1, 1),
                    0,
                    stream,
                );
        }
        KernelArgs::new()
            .p(q_w)
            .p(s_w)
            .p(x_s8)
            .p(x_sc)
            .p(x_sum)
            .p(out_bf16)
            .p(out_f32)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .launch(
                &self.pups_q8_gemm_imma,
                (ceil_div(m, 64), ceil_div(n, 128), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_decode_gate_up_swiglu(
        &self,
        stream: &Stream,
        x_rot: u64,
        rec_ptrs: u64,
        tok_or_top_ids: u64,
        step_lut: u64,
        mid_out: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
        indirect_mode: bool,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_rot)
            .p(rec_ptrs)
            .p(tok_or_top_ids)
            .p(step_lut)
            .p(mid_out)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .i(i32::from(indirect_mode))
            .launch(
                &self.pups_moe_decode_gate_up_swiglu,
                (ceil_div(i_dim, 4), num_slots as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_decode_down_accum(
        &self,
        stream: &Stream,
        mid_rot: u64,
        rec_ptrs: u64,
        top_ids: u64,
        weights: u64,
        out_ids: u64,
        step_lut: u64,
        out_f32: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
        det_slots: bool,
        indirect_mode: bool,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(mid_rot)
            .p(rec_ptrs)
            .p(top_ids)
            .p(weights)
            .p(out_ids)
            .p(step_lut)
            .p(out_f32)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .i(i32::from(det_slots))
            .i(i32::from(indirect_mode))
            .launch(
                &self.pups_moe_decode_down_accum,
                (ceil_div(h_dim, 4), num_slots as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_grouped_gate_up_swiglu(
        &self,
        stream: &Stream,
        x_s8: u64,
        x_sc: u64,
        tiles: u64,
        src_toks: u64,
        dst_rows: u64,
        step_lut: u64,
        mid_bf16: u64,
        num_tiles: usize,
        h_dim: usize,
        i_dim: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_s8)
            .p(x_sc)
            .p(tiles)
            .p(src_toks)
            .p(dst_rows)
            .p(step_lut)
            .p(mid_bf16)
            .i(num_tiles as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .launch(
                &self.pups_moe_grouped_gate_up_swiglu,
                ((i_dim / 64) as u32, num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_grouped_down_accum(
        &self,
        stream: &Stream,
        mid_s8: u64,
        mid_sc: u64,
        tiles: u64,
        src_rows: u64,
        dst_toks: u64,
        route_weights: u64,
        step_lut: u64,
        out_f32: u64,
        num_tiles: usize,
        h_dim: usize,
        i_dim: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(mid_s8)
            .p(mid_sc)
            .p(tiles)
            .p(src_rows)
            .p(dst_toks)
            .p(route_weights)
            .p(step_lut)
            .p(out_f32)
            .i(num_tiles as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .launch(
                &self.pups_moe_grouped_down_accum,
                ((h_dim / 64) as u32, num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_qsa_qkv_prep_fp4_store_pos(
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
        d_pos: u64,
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
            .p(d_pos)
            .f(eps)
            .f(rope_theta)
            .launch(&self.pups_qsa_qkv_prep_fp4_store_pos, (18, 1, 1), (64, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_qsa_fp4_decode_and_gate_pos(
        &self,
        stream: &Stream,
        q: u64,
        k_codes: u64,
        k_scales: u64,
        v_codes: u64,
        v_scales: u64,
        gate_in: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        d_pos: u64,
        out: u64,
        num_splits: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q)
            .p(k_codes)
            .p(k_scales)
            .p(v_codes)
            .p(v_scales)
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(d_pos)
            .i(num_splits as i32)
            .launch(
                &self.pups_qsa_fp4_decode_split_pos,
                (num_splits as u32, 16, 1),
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
            .i(1)
            .i(num_splits as i32)
            .launch(&self.qsa_merge_gate, (16, 1, 1), (32, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_gdn_conv1d_silu_tiled(
        &self,
        stream: &Stream,
        x: u64,
        weight: u64,
        conv_state: u64,
        out: u64,
        t_rows: usize,
        d_dim: usize,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        debug_assert!(d_dim.is_multiple_of(4));
        let grid_x = ceil_div(d_dim / 4, 256);
        let grid_y = ceil_div(t_rows, 64);
        KernelArgs::new()
            .p(x)
            .p(weight)
            .p(conv_state)
            .p(out)
            .i(t_rows as i32)
            .i(d_dim as i32)
            .launch(
                &self.pups_gdn_conv1d_silu_tiled,
                (grid_x, grid_y, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_gdn_wy_prefill(
        &self,
        stream: &Stream,
        qkv: u64,
        a_in: u64,
        b_in: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        t_rows: usize,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(qkv)
            .p(a_in)
            .p(b_in)
            .p(a_log)
            .p(dt_bias)
            .p(state)
            .p(out)
            .i(t_rows as i32)
            .launch(&self.pups_gdn_wy_prefill, (32, 8, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_hc_mix_split_v2(
        &self,
        stream: &Stream,
        mix_logits: u64,
        norm_x: u64,
        inject_raw: u64,
        sub_in: u64,
        inject_gates: u64,
        t_rows: usize,
        h_dim: usize,
    ) -> EResult<()> {
        debug_assert!(h_dim.is_multiple_of(8));
        KernelArgs::new()
            .p(mix_logits)
            .p(norm_x)
            .p(inject_raw)
            .p(sub_in)
            .p(inject_gates)
            .i(t_rows as i32)
            .i(h_dim as i32)
            .launch(
                &self.pups_hc_mix_split_v2,
                (ceil_div(t_rows * (h_dim / 8), 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn pups_hc_merge_v2(
        &self,
        stream: &Stream,
        streams: u64,
        sub_out: u64,
        inject_gates: u64,
        t_rows: usize,
        h_dim: usize,
    ) -> EResult<()> {
        debug_assert!(h_dim.is_multiple_of(8));
        KernelArgs::new()
            .p(streams)
            .p(sub_out)
            .p(inject_gates)
            .i(t_rows as i32)
            .i(h_dim as i32)
            .launch(
                &self.pups_hc_merge_v2,
                (ceil_div(t_rows * (h_dim / 8), 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn pups_hc_block_inject(
        &self,
        stream: &Stream,
        norm_x: u64,
        inj_w: u64,
        inj_raw: u64,
        t_rows: usize,
        hc_dim: usize,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        debug_assert!(hc_dim.is_multiple_of(8));
        KernelArgs::new()
            .p(norm_x)
            .p(inj_w)
            .p(inj_raw)
            .i(t_rows as i32)
            .i(hc_dim as i32)
            .launch(
                &self.pups_hc_block_inject,
                (t_rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_qsa_fp4_prefill_tc_v2(
        &self,
        stream: &Stream,
        q: u64,
        k_codes: u64,
        k_scales: u64,
        v_codes: u64,
        v_scales: u64,
        gate_in: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(q)
            .p(k_codes)
            .p(k_scales)
            .p(v_codes)
            .p(v_scales)
            .p(gate_in)
            .p(out)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .launch(
                &self.pups_qsa_fp4_prefill_tc_v2,
                (ceil_div(t_rows, 32), 16, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_qsa_fp4_prefill_tc_sparse(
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
        out: u64,
        t_rows: usize,
        start_pos: usize,
        num_full_blocks: usize,
        top_k_blocks: usize,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(q)
            .p(k_codes)
            .p(k_scales)
            .p(v_codes)
            .p(v_scales)
            .p(sel_blocks)
            .p(sel_counts)
            .p(gate_in)
            .p(out)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(num_full_blocks as i32)
            .i(top_k_blocks as i32)
            .launch(
                &self.pups_qsa_fp4_prefill_tc_sparse,
                (ceil_div(t_rows, 32), 16, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_qsa_indexer_prep(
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
        if t_rows == 0 {
            return Ok(());
        }
        let first_blk = start_pos >> 2;
        let last_full_blk = ((start_pos + t_rows) >> 2).saturating_sub(1);
        let n_full = if (start_pos + t_rows) >= 4 && last_full_blk >= first_blk {
            last_full_blk - first_blk + 1
        } else {
            0
        };
        let grid_y = t_rows.max(n_full + 1) as u32;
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
            .launch(&self.pups_qsa_indexer_prep, (5, grid_y, 1), (32, 1, 1), 0, stream)
    }

    // ---- R2 Pack-of-Pups typed wrappers ----

    pub fn pups_zero_f32(&self, stream: &Stream, dst: u64, n_f32: usize) -> EResult<()> {
        if n_f32 == 0 {
            return Ok(());
        }
        let n4 = n_f32.div_ceil(4);
        KernelArgs::new()
            .p(dst)
            .i(n_f32 as i32)
            .launch(&self.pups_zero_f32, (ceil_div(n4, 256), 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn pups_discard_l2(&self, stream: &Stream, base: u64, bytes: usize) -> EResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        let lines = bytes.div_ceil(128);
        KernelArgs::new()
            .p(base)
            .i(bytes as i32)
            .launch(&self.pups_discard_l2, (ceil_div(lines, 256), 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn pups_replicate_x4_bf16(
        &self,
        stream: &Stream,
        src: u64,
        dst: u64,
        k: usize,
        stride_elems: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(src)
            .p(dst)
            .i(k as i32)
            .i(stride_elems as i32)
            .launch(&self.pups_replicate_x4_bf16, (4, 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_hc_norm_quant_inject(
        &self,
        stream: &Stream,
        streams: u64,
        norm_w: u64,
        inj_w: u64,
        out_s8: u64,
        out_sc: u64,
        out_sum: u64,
        inj_part: u64,
        t_rows: usize,
        h_dim: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(streams)
            .p(norm_w)
            .p(inj_w)
            .p(out_s8)
            .p(out_sc)
            .p(out_sum)
            .p(inj_part)
            .i(t_rows as i32)
            .i(h_dim as i32)
            .f(eps)
            .launch(
                &self.pups_hc_norm_quant_inject,
                (t_rows as u32, 4, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_hc_merge_norm_quant_inject(
        &self,
        stream: &Stream,
        streams: u64,
        sub_out: u64,
        inject_gates: u64,
        norm_w: u64,
        inj_w: u64,
        out_s8: u64,
        out_sc: u64,
        out_sum: u64,
        inj_part: u64,
        t_rows: usize,
        h_dim: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(streams)
            .p(sub_out)
            .p(inject_gates)
            .p(norm_w)
            .p(inj_w)
            .p(out_s8)
            .p(out_sc)
            .p(out_sum)
            .p(inj_part)
            .i(t_rows as i32)
            .i(h_dim as i32)
            .f(eps)
            .launch(
                &self.pups_hc_merge_norm_quant_inject,
                (t_rows as u32, 4, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_hc_mix_up_split(
        &self,
        stream: &Stream,
        q_w: u64,
        s_w: u64,
        x_s8: u64,
        x_sc: u64,
        x_sum: u64,
        norm_s8: u64,
        norm_sc: u64,
        inj_part: u64,
        sub_in: u64,
        inject_gates: u64,
        m: usize,
        h: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_w)
            .p(s_w)
            .p(x_s8)
            .p(x_sc)
            .p(x_sum)
            .p(norm_s8)
            .p(norm_sc)
            .p(inj_part)
            .p(sub_in)
            .p(inject_gates)
            .i(m as i32)
            .i(h as i32)
            .i(k as i32)
            .launch(
                &self.pups_hc_mix_up_split,
                (ceil_div(m, 64), (h / 32) as u32, 1),
                (256, 1, 1),
                50_176,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_q8_gemm_imma_bm64_128(
        &self,
        stream: &Stream,
        q_w: u64,
        s_w: u64,
        x_s8: u64,
        x_sc: u64,
        x_sum: u64,
        out_bf16: u64,
        out_f32: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        if m >= 64 && k.is_multiple_of(128) && n.is_multiple_of(128) {
            return KernelArgs::new()
                .p(q_w)
                .p(s_w)
                .p(x_s8)
                .p(x_sc)
                .p(x_sum)
                .p(out_bf16)
                .p(out_f32)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .launch(
                    &self.pups_q8_gemm_imma_bm64_bn128_bk128,
                    (ceil_div(m, 64), ceil_div(n, 128), 1),
                    (256, 1, 1),
                    50_176,
                    stream,
                );
        }
        self.pups_q8_gemm_imma(stream, q_w, s_w, x_s8, x_sc, x_sum, out_bf16, out_f32, m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_q8_gemm_imma_v2(
        &self,
        stream: &Stream,
        q_w: u64,
        s_w: u64,
        x_s8: u64,
        x_sc: u64,
        x_sum: u64,
        out_bf16: u64,
        out_f32: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        if m >= 128 && n >= 1024 && k.is_multiple_of(128) && m.is_multiple_of(128) && n.is_multiple_of(128) {
            return KernelArgs::new()
                .p(q_w)
                .p(s_w)
                .p(x_s8)
                .p(x_sc)
                .p(x_sum)
                .p(out_bf16)
                .p(out_f32)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .launch(
                    &self.pups_q8_gemm_imma_bm128,
                    (ceil_div(m, 128), ceil_div(n, 128), 1),
                    (512, 1, 1),
                    99_840,
                    stream,
                );
        }
        if m >= 64 && k.is_multiple_of(128) && n.is_multiple_of(128) && n <= 512 {
            return KernelArgs::new()
                .p(q_w)
                .p(s_w)
                .p(x_s8)
                .p(x_sc)
                .p(x_sum)
                .p(out_bf16)
                .p(out_f32)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .launch(
                    &self.pups_q8_gemm_imma_bm64_bn128_bk128,
                    (ceil_div(m, 64), ceil_div(n, 128), 1),
                    (256, 1, 1),
                    50_176,
                    stream,
                );
        }
        self.pups_q8_gemm_imma(stream, q_w, s_w, x_s8, x_sc, x_sum, out_bf16, out_f32, m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_fwht512_sign_quant_s8(
        &self,
        stream: &Stream,
        x: u64,
        signs: u64,
        out_s8: u64,
        out_sc: u64,
        m: usize,
        n: usize,
    ) -> EResult<()> {
        if m == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x)
            .p(signs)
            .p(out_s8)
            .p(out_sc)
            .i(m as i32)
            .i(n as i32)
            .launch(
                &self.pups_fwht512_sign_quant_s8,
                ((n / 512) as u32, m as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_fwht512_sign_quant_nvfp4(
        &self,
        stream: &Stream,
        x: u64,
        signs: u64,
        out_codes: u64,
        out_scales: u64,
        out_s2: u64,
        m: usize,
        n: usize,
    ) -> EResult<()> {
        if m == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x)
            .p(signs)
            .p(out_codes)
            .p(out_scales)
            .p(out_s2)
            .i(m as i32)
            .i(n as i32)
            .launch(
                &self.pups_fwht512_sign_quant_nvfp4,
                (m as u32, 1, 1),
                ((n / 16) as u32, 1, 1),
                0,
                stream,
            )
    }

    pub fn pups_unpack_experts_to_s8(
        &self,
        stream: &Stream,
        rec_ptrs: u64,
        wave_s8_buf: u64,
        step_lut: u64,
        num_wave_experts: usize,
        h: usize,
        i: usize,
    ) -> EResult<()> {
        if num_wave_experts == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(rec_ptrs)
            .p(wave_s8_buf)
            .p(step_lut)
            .i(num_wave_experts as i32)
            .i(h as i32)
            .i(i as i32)
            .launch(
                &self.pups_unpack_experts_to_s8,
                (1024, num_wave_experts as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_s8_grouped_gate_up_swiglu(
        &self,
        stream: &Stream,
        x_s8: u64,
        x_sc: u64,
        tiles: u64,
        src_toks: u64,
        dst_rows: u64,
        mid_bf16: u64,
        num_tiles: usize,
        h: usize,
        i: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_s8)
            .p(x_sc)
            .p(tiles)
            .p(src_toks)
            .p(dst_rows)
            .p(mid_bf16)
            .i(num_tiles as i32)
            .i(h as i32)
            .i(i as i32)
            .launch(
                &self.pups_moe_s8_grouped_gate_up_swiglu,
                ((i / 64) as u32, num_tiles as u32, 1),
                (256, 1, 1),
                50_432,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_s8_grouped_down_accum(
        &self,
        stream: &Stream,
        mid_s8: u64,
        mid_sc: u64,
        tiles: u64,
        src_rows: u64,
        dst_toks: u64,
        route_weights: u64,
        out_f32: u64,
        num_tiles: usize,
        h: usize,
        i: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(mid_s8)
            .p(mid_sc)
            .p(tiles)
            .p(src_rows)
            .p(dst_toks)
            .p(route_weights)
            .p(out_f32)
            .i(num_tiles as i32)
            .i(h as i32)
            .i(i as i32)
            .launch(
                &self.pups_moe_s8_grouped_down_accum,
                ((h / 64) as u32, num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn pups_unpack_experts_to_nvfp4(
        &self,
        stream: &Stream,
        rec_ptrs: u64,
        wave_nvfp4_buf: u64,
        step_lut: u64,
        num_wave_experts: usize,
        h: usize,
        i: usize,
    ) -> EResult<()> {
        if num_wave_experts == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(rec_ptrs)
            .p(wave_nvfp4_buf)
            .p(step_lut)
            .i(num_wave_experts as i32)
            .i(h as i32)
            .i(i as i32)
            .launch(
                &self.pups_unpack_experts_to_nvfp4,
                (64, num_wave_experts as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    pub fn pups_unpack_experts_to_nvfp4_opt(
        &self,
        stream: &Stream,
        rec_ptrs: u64,
        wave_nvfp4_buf: u64,
        step_lut: u64,
        num_wave_experts: usize,
        h: usize,
        i: usize,
    ) -> EResult<()> {
        if num_wave_experts == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(rec_ptrs)
            .p(wave_nvfp4_buf)
            .p(step_lut)
            .i(num_wave_experts as i32)
            .i(h as i32)
            .i(i as i32)
            .launch(
                &self.pups_unpack_experts_to_nvfp4_opt,
                (64, num_wave_experts as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_q8_gemm_tma_128_3s(
        &self,
        stream: &Stream,
        b_map: &nemochonk_cuda::CUtensorMap,
        s_w: u64,
        x_s8: u64,
        x_sc: u64,
        x_sum: u64,
        out_bf16: u64,
        out_f32: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let mut a_m = nemochonk_cuda::encode_tensor_map_2d_u8(
            x_s8,
            m,
            k,
            128,
            128,
            nemochonk_cuda::CU_TENSOR_MAP_SWIZZLE_128B,
        )?;
        let mut b_m = *b_map;
        let mut p_sw = s_w;
        let mut p_xs = x_sc;
        let mut p_xm = x_sum;
        let out_is_f32 = out_f32 != 0;
        let mut p_out = if out_is_f32 { out_f32 } else { out_bf16 };
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let func = if out_is_f32 {
            &self.pups_q8_gemm_tma_128_f32
        } else {
            &self.pups_q8_gemm_tma_128_bf16
        };
        let total_tiles = ceil_div(m, 128) * ceil_div(n, 128);
        let grid_x = total_tiles.min(48);
        let mut params: [*mut std::ffi::c_void; 9] = [
            (&mut a_m as *mut nemochonk_cuda::CUtensorMap).cast(),
            (&mut b_m as *mut nemochonk_cuda::CUtensorMap).cast(),
            (&mut p_sw as *mut u64).cast(),
            (&mut p_xs as *mut u64).cast(),
            (&mut p_xm as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut mi as *mut i32).cast(),
            (&mut ni as *mut i32).cast(),
            (&mut ki as *mut i32).cast(),
        ];
        func.launch((grid_x, 1, 1), (384, 1, 1), 98_304, Some(stream), &mut params)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_omma_gu_v3(
        &self,
        stream: &Stream,
        x_codes: u64,
        x_scales: u64,
        x_s2: u64,
        tiles: u64,
        src_toks: u64,
        dst_rows: u64,
        mid_bf16: u64,
        num_tiles: usize,
        h: usize,
        i: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_codes)
            .p(x_scales)
            .p(x_s2)
            .p(tiles)
            .p(src_toks)
            .p(dst_rows)
            .p(mid_bf16)
            .i(num_tiles as i32)
            .i(h as i32)
            .i(i as i32)
            .launch(
                &self.pups_moe_omma_gu_v3,
                ((i / 64) as u32, num_tiles as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_omma_dn_v3(
        &self,
        stream: &Stream,
        mid_codes: u64,
        mid_scales: u64,
        mid_s2: u64,
        tiles: u64,
        src_rows: u64,
        dst_toks: u64,
        route_weights: u64,
        out_f32: u64,
        num_tiles: usize,
        h: usize,
        i: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(mid_codes)
            .p(mid_scales)
            .p(mid_s2)
            .p(tiles)
            .p(src_rows)
            .p(dst_toks)
            .p(route_weights)
            .p(out_f32)
            .i(num_tiles as i32)
            .i(h as i32)
            .i(i as i32)
            .launch(
                &self.pups_moe_omma_dn_v3,
                ((h / 64) as u32, num_tiles as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_omma_gu_v2(
        &self,
        stream: &Stream,
        x_codes: u64,
        x_scales: u64,
        x_s2: u64,
        tiles: u64,
        src_toks: u64,
        dst_rows: u64,
        mid_bf16: u64,
        num_tiles: usize,
        h: usize,
        i: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_codes)
            .p(x_scales)
            .p(x_s2)
            .p(tiles)
            .p(src_toks)
            .p(dst_rows)
            .p(mid_bf16)
            .i(num_tiles as i32)
            .i(h as i32)
            .i(i as i32)
            .launch(
                &self.pups_moe_omma_gu_v2,
                ((i / 64) as u32, num_tiles as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_omma_dn_v2(
        &self,
        stream: &Stream,
        mid_codes: u64,
        mid_scales: u64,
        mid_s2: u64,
        tiles: u64,
        src_rows: u64,
        dst_toks: u64,
        route_weights: u64,
        out_f32: u64,
        num_tiles: usize,
        h: usize,
        i: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(mid_codes)
            .p(mid_scales)
            .p(mid_s2)
            .p(tiles)
            .p(src_rows)
            .p(dst_toks)
            .p(route_weights)
            .p(out_f32)
            .i(num_tiles as i32)
            .i(h as i32)
            .i(i as i32)
            .launch(
                &self.pups_moe_omma_dn_v2,
                ((h / 64) as u32, num_tiles as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_gdn_wy_prefill_v3(
        &self,
        stream: &Stream,
        qkv: u64,
        a_in: u64,
        b_in: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        t_rows: usize,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(qkv)
            .p(a_in)
            .p(b_in)
            .p(a_log)
            .p(dt_bias)
            .p(state)
            .p(out)
            .i(t_rows as i32)
            .launch(&self.pups_gdn_wy_prefill_v3, (32, 3, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_qsa_fp4_prefill_gqa4_dense(
        &self,
        stream: &Stream,
        q: u64,
        k_codes: u64,
        k_scales: u64,
        v_codes: u64,
        v_scales: u64,
        gate_in: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(q)
            .p(k_codes)
            .p(k_scales)
            .p(v_codes)
            .p(v_scales)
            .p(gate_in)
            .p(out)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .launch(
                &self.pups_qsa_fp4_prefill_gqa4_dense,
                (ceil_div(t_rows, 16), 4, 1),
                (256, 1, 1),
                47_616,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_qsa_fp4_prefill_gqa4_sparse(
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
        out: u64,
        t_rows: usize,
        start_pos: usize,
        num_full_blocks: usize,
        top_k_blocks: usize,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(q)
            .p(k_codes)
            .p(k_scales)
            .p(v_codes)
            .p(v_scales)
            .p(sel_blocks)
            .p(sel_counts)
            .p(gate_in)
            .p(out)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(num_full_blocks as i32)
            .i(top_k_blocks as i32)
            .launch(
                &self.pups_qsa_fp4_prefill_gqa4_sparse,
                (ceil_div(t_rows, 16), 4, 1),
                (256, 1, 1),
                49_696,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_gdn_wy_prefill_v2(
        &self,
        stream: &Stream,
        qkv: u64,
        a_in: u64,
        b_in: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        t_rows: usize,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(qkv)
            .p(a_in)
            .p(b_in)
            .p(a_log)
            .p(dt_bias)
            .p(state)
            .p(out)
            .i(t_rows as i32)
            .launch(&self.pups_gdn_wy_prefill_v2, (32, 4, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_gdn_sigmoid_norm(
        &self,
        stream: &Stream,
        o_in: u64,
        z_in: u64,
        norm_w: u64,
        out: u64,
        t_rows: usize,
        eps: f32,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(o_in)
            .p(z_in)
            .p(norm_w)
            .p(out)
            .i(t_rows as i32)
            .f(eps)
            .launch(&self.pups_gdn_sigmoid_norm, (t_rows as u32, 32, 1), (32, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_gdn_decode_fused(
        &self,
        stream: &Stream,
        qkv: u64,
        z_in: u64,
        norm_w: u64,
        a_in: u64,
        b_in: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        t_rows: usize,
        eps: f32,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(qkv)
            .p(z_in)
            .p(norm_w)
            .p(a_in)
            .p(b_in)
            .p(a_log)
            .p(dt_bias)
            .p(state)
            .p(out)
            .i(t_rows as i32)
            .f(eps)
            .launch(&self.pups_gdn_decode_fused, (32, 1, 1), (512, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_qsa_fp4_prefill_tc_v3(
        &self,
        stream: &Stream,
        q: u64,
        k_codes: u64,
        k_scales: u64,
        v_codes: u64,
        v_scales: u64,
        gate_in: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(q)
            .p(k_codes)
            .p(k_scales)
            .p(v_codes)
            .p(v_scales)
            .p(gate_in)
            .p(out)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .launch(
                &self.pups_qsa_fp4_prefill_tc_v3,
                (ceil_div(t_rows, 32), 8, 1),
                (256, 1, 1),
                53_248,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_qsa_fp4_prefill_tc_sparse_v2(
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
        out: u64,
        t_rows: usize,
        start_pos: usize,
        num_full_blocks: usize,
        top_k_blocks: usize,
    ) -> EResult<()> {
        if t_rows == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(q)
            .p(k_codes)
            .p(k_scales)
            .p(v_codes)
            .p(v_scales)
            .p(sel_blocks)
            .p(sel_counts)
            .p(gate_in)
            .p(out)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(num_full_blocks as i32)
            .i(top_k_blocks as i32)
            .launch(
                &self.pups_qsa_fp4_prefill_tc_sparse_v2,
                (ceil_div(t_rows, 32), 16, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_q8_gemv_stream_m1(
        &self,
        stream: &Stream,
        q_w: u64,
        s_w: u64,
        x_rep4: u64,
        out_bf16: u64,
        out_f32: u64,
        n: usize,
        k: usize,
        rep_stride: usize,
        use_ld16: bool,
    ) -> EResult<()> {
        let blocks = ceil_div(n, 8).min(384);
        let func = if use_ld16 {
            &self.pups_q8_gemv_stream_m1_ld16
        } else {
            &self.pups_q8_gemv_stream_m1
        };
        KernelArgs::new()
            .p(q_w)
            .p(s_w)
            .p(x_rep4)
            .p(out_bf16)
            .p(out_f32)
            .i(n as i32)
            .i(k as i32)
            .i(rep_stride as i32)
            .u(0u32)
            .launch(func, (blocks, 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_decode_gate_up_swiglu_v3(
        &self,
        stream: &Stream,
        x_rot: u64,
        rec_ptrs: u64,
        tok_or_top_ids: u64,
        step_lut: u64,
        mid_out: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
        indirect_mode: bool,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_rot)
            .p(rec_ptrs)
            .p(tok_or_top_ids)
            .p(step_lut)
            .p(mid_out)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .i(if indirect_mode { 1 } else { 0 })
            .launch(
                &self.pups_moe_decode_gate_up_swiglu_v3,
                (ceil_div(i_dim, 8), num_slots as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_decode_down_accum_v3(
        &self,
        stream: &Stream,
        mid_rot: u64,
        rec_ptrs: u64,
        top_ids: u64,
        weights: u64,
        out_ids: u64,
        step_lut: u64,
        out_f32: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
        det_slots: bool,
        indirect_mode: bool,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(mid_rot)
            .p(rec_ptrs)
            .p(top_ids)
            .p(weights)
            .p(out_ids)
            .p(step_lut)
            .p(out_f32)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .i(if det_slots { 1 } else { 0 })
            .i(if indirect_mode { 1 } else { 0 })
            .launch(
                &self.pups_moe_decode_down_accum_v3,
                (ceil_div(h_dim, 32), num_slots as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_hc_merge_norm_inject_m1(
        &self,
        stream: &Stream,
        streams: u64,
        sub_out: u64,
        prev_gates: u64,
        norm_w: u64,
        inj_w: u64,
        streams_norm: u64,
        inj_part: u64,
        h: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(streams)
            .p(sub_out)
            .p(prev_gates)
            .p(norm_w)
            .p(inj_w)
            .p(streams_norm)
            .p(inj_part)
            .i(h as i32)
            .f(eps)
            .launch(&self.pups_hc_merge_norm_inject_m1, (4, 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_hc_silu_mix_up_split_m1(
        &self,
        stream: &Stream,
        q_w: u64,
        s_w: u64,
        lowrank: u64,
        norm_x: u64,
        inj_part: u64,
        sub_in: u64,
        inject_gates: u64,
        h: usize,
        k: usize,
        lr_scale: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_w)
            .p(s_w)
            .p(lowrank)
            .p(norm_x)
            .p(inj_part)
            .p(sub_in)
            .p(inject_gates)
            .i(h as i32)
            .i(k as i32)
            .f(lr_scale)
            .launch(
                &self.pups_hc_silu_mix_up_split_m1,
                (ceil_div(h, 8), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn pups_unpack_experts_to_nvfp4_opt_v2(
        &self,
        stream: &Stream,
        rec_ptrs: u64,
        wave_nvfp4_buf: u64,
        step_lut: u64,
        num_wave_experts: usize,
        h: usize,
        i: usize,
    ) -> EResult<()> {
        if num_wave_experts == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(rec_ptrs)
            .p(wave_nvfp4_buf)
            .p(step_lut)
            .i(num_wave_experts as i32)
            .i(h as i32)
            .i(i as i32)
            .launch(
                &self.pups_unpack_experts_to_nvfp4_opt_v2,
                (64, num_wave_experts as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_q8_gemm_tma_64x128_4s(
        &self,
        stream: &Stream,
        b_map: &nemochonk_cuda::CUtensorMap,
        s_w: u64,
        x_s8: u64,
        x_sc: u64,
        x_sum: u64,
        out_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let mut a_m = nemochonk_cuda::encode_tensor_map_2d_u8(
            x_s8,
            m,
            k,
            64,
            128,
            nemochonk_cuda::CU_TENSOR_MAP_SWIZZLE_128B,
        )?;
        let mut b_m = *b_map;
        let mut p_sw = s_w;
        let mut p_xs = x_sc;
        let mut p_xm = x_sum;
        let mut p_out = out_bf16;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let total_tiles = ceil_div(m, 64) * ceil_div(n, 128);
        let grid_x = total_tiles.min(48);
        let mut params: [*mut std::ffi::c_void; 9] = [
            (&mut a_m as *mut nemochonk_cuda::CUtensorMap).cast(),
            (&mut b_m as *mut nemochonk_cuda::CUtensorMap).cast(),
            (&mut p_sw as *mut u64).cast(),
            (&mut p_xs as *mut u64).cast(),
            (&mut p_xm as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut mi as *mut i32).cast(),
            (&mut ni as *mut i32).cast(),
            (&mut ki as *mut i32).cast(),
        ];
        self.pups_q8_gemm_tma_64x128_bf16.launch(
            (grid_x, 1, 1),
            (384, 1, 1),
            98_304,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_silu_scaled_quant_s8_k128(
        &self,
        stream: &Stream,
        x_bf16: u64,
        out_s8: u64,
        out_sc: u64,
        out_sum: u64,
        rows: usize,
        k: usize,
        inv_scale: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x_bf16)
            .p(out_s8)
            .p(out_sc)
            .p(out_sum)
            .i(rows as i32)
            .i(k as i32)
            .f(inv_scale)
            .launch(
                &self.pups_silu_scaled_quant_s8_k128,
                (rows as u32, (k / 128) as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_decode_gate_up_swiglu_v4(
        &self,
        stream: &Stream,
        x_rot: u64,
        rec_ptrs: u64,
        tok_or_top_ids: u64,
        step_lut: u64,
        mid_out: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
        indirect_mode: bool,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_rot)
            .p(rec_ptrs)
            .p(tok_or_top_ids)
            .p(step_lut)
            .p(mid_out)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .i(if indirect_mode { 1 } else { 0 })
            .launch(
                &self.pups_moe_decode_gate_up_swiglu_v4,
                (ceil_div(i_dim, 16), num_slots as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_decode_down_accum_v4(
        &self,
        stream: &Stream,
        mid_rot: u64,
        rec_ptrs: u64,
        top_ids: u64,
        weights: u64,
        out_ids: u64,
        step_lut: u64,
        out_f32: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
        det_slots: bool,
        indirect_mode: bool,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(mid_rot)
            .p(rec_ptrs)
            .p(top_ids)
            .p(weights)
            .p(out_ids)
            .p(step_lut)
            .p(out_f32)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .i(if det_slots { 1 } else { 0 })
            .i(if indirect_mode { 1 } else { 0 })
            .launch(
                &self.pups_moe_decode_down_accum_v4,
                (ceil_div(h_dim, 32), num_slots as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_q8_gemv_splitk_v3(
        &self,
        stream: &Stream,
        q_w: u64,
        s_w: u64,
        x: u64,
        out_bf16: u64,
        out_f32: u64,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let threads: u32 = if k >= 8192 {
            256
        } else if k >= 4096 {
            128
        } else {
            64
        };
        KernelArgs::new()
            .p(q_w)
            .p(s_w)
            .p(x)
            .p(out_bf16)
            .p(out_f32)
            .i(n as i32)
            .i(k as i32)
            .launch(&self.pups_q8_gemv_splitk_v3, (n as u32, 1, 1), (threads, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_hc_silu_mix_up_split_m1_v2(
        &self,
        stream: &Stream,
        q_w: u64,
        s_w: u64,
        lowrank: u64,
        norm_x: u64,
        inj_part: u64,
        sub_in: u64,
        inject_gates: u64,
        h: usize,
        k: usize,
        lr_scale: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_w)
            .p(s_w)
            .p(lowrank)
            .p(norm_x)
            .p(inj_part)
            .p(sub_in)
            .p(inject_gates)
            .i(h as i32)
            .i(k as i32)
            .f(lr_scale)
            .launch(
                &self.pups_hc_silu_mix_up_split_m1_v2,
                (ceil_div(h, 16), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_q8_gemv_stream_m1_nodep(
        &self,
        stream: &Stream,
        q_w: u64,
        s_w: u64,
        x_or_rep4: u64,
        out_bf16: u64,
        out_f32: u64,
        n: usize,
        k: usize,
        rep_stride: usize,
        use_rep4: bool,
    ) -> EResult<()> {
        let blocks = ceil_div(n, 8).min(384);
        KernelArgs::new()
            .p(q_w)
            .p(s_w)
            .p(x_or_rep4)
            .p(out_bf16)
            .p(out_f32)
            .i(n as i32)
            .i(k as i32)
            .i(rep_stride as i32)
            .i(if use_rep4 { 1 } else { 0 })
            .launch(
                &self.pups_q8_gemv_stream_m1_nodep,
                (blocks, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_decode_gate_up_swiglu_v2(
        &self,
        stream: &Stream,
        x_rot: u64,
        rec_ptrs: u64,
        tok_or_top_ids: u64,
        step_lut: u64,
        mid_out: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
        indirect_mode: bool,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_rot)
            .p(rec_ptrs)
            .p(tok_or_top_ids)
            .p(step_lut)
            .p(mid_out)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .i(i32::from(indirect_mode))
            .u(0u32)
            .launch(
                &self.pups_moe_decode_gate_up_swiglu_v2,
                (ceil_div(i_dim, 8), num_slots as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pups_moe_decode_down_accum_v2(
        &self,
        stream: &Stream,
        mid_rot: u64,
        rec_ptrs: u64,
        top_ids: u64,
        weights: u64,
        out_ids: u64,
        step_lut: u64,
        out_f32: u64,
        num_slots: usize,
        h_dim: usize,
        i_dim: usize,
        det_slots: bool,
        indirect_mode: bool,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(mid_rot)
            .p(rec_ptrs)
            .p(top_ids)
            .p(weights)
            .p(out_ids)
            .p(step_lut)
            .p(out_f32)
            .i(num_slots as i32)
            .i(h_dim as i32)
            .i(i_dim as i32)
            .i(i32::from(det_slots))
            .i(i32::from(indirect_mode))
            .u(0u32)
            .launch(
                &self.pups_moe_decode_down_accum_v2,
                (ceil_div(h_dim, 8), num_slots as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use nemochonk_cuda::DeviceBuf;
    use nemochonk_kernels::{GpuContext, RecurrentSm120Kernels};

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    #[test]
    fn gdn_wy_and_qsa_tc_match_decode_t20() {
        let gpu = GpuContext::new().unwrap();
        let stream = &gpu.compute;
        let qk = Qwen4Sm120Kernels::load().unwrap();
        let rec = RecurrentSm120Kernels::load().unwrap();

        let t_rows = 20usize;
        // 1. Test GDN WY prefill vs GDN decode fused on T=20
        let qkv: Vec<u16> = (0..t_rows * 8192)
            .map(|i| f32_to_bf16((((i * 37 + 13) % 29) as f32 - 14.0) * 0.08))
            .collect();
        let z_in: Vec<u16> = (0..t_rows * 4096)
            .map(|i| f32_to_bf16((((i * 19 + 5) % 17) as f32 - 8.0) * 0.1))
            .collect();
        let norm_w: Vec<u16> = (0..128).map(|i| f32_to_bf16(0.8 + 0.003 * (i as f32))).collect();
        let a_in: Vec<u16> = (0..t_rows * 32)
            .map(|i| f32_to_bf16((((i * 7) % 11) as f32 - 5.0) * 0.2))
            .collect();
        let b_in: Vec<u16> = (0..t_rows * 32)
            .map(|i| f32_to_bf16((((i * 13) % 11) as f32 - 5.0) * 0.2))
            .collect();
        let a_log: Vec<u16> = (0..32).map(|i| f32_to_bf16(-1.5 + 0.05 * (i as f32))).collect();
        let dt_bias: Vec<u16> = (0..32).map(|i| f32_to_bf16(-0.5 + 0.03 * (i as f32))).collect();

        let to_dev = |v: &[u16]| -> DeviceBuf {
            let b = DeviceBuf::alloc(v.len() * 2).unwrap();
            b.copy_from_host(unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2)
            })
            .unwrap();
            b
        };
        let d_qkv = to_dev(&qkv);
        let d_z = to_dev(&z_in);
        let d_nw = to_dev(&norm_w);
        let d_a = to_dev(&a_in);
        let d_b = to_dev(&b_in);
        let d_al = to_dev(&a_log);
        let d_dt = to_dev(&dt_bias);

        let st_bytes = 32 * 128 * 128 * 4;
        let d_st_wy = DeviceBuf::alloc(st_bytes).unwrap();
        let d_st_seq = DeviceBuf::alloc(st_bytes).unwrap();
        d_st_wy.copy_from_host(&vec![0u8; st_bytes]).unwrap();
        d_st_seq.copy_from_host(&vec![0u8; st_bytes]).unwrap();
        let d_out_wy = DeviceBuf::alloc(t_rows * 4096 * 2).unwrap();
        let d_out_seq = DeviceBuf::alloc(t_rows * 4096 * 2).unwrap();

        qk.gdn_wy_prefill(
            stream, d_qkv.ptr(), d_a.ptr(), d_b.ptr(), d_al.ptr(), d_dt.ptr(),
            d_st_wy.ptr(), d_out_wy.ptr(), t_rows,
        )
        .unwrap();
        rec.qwen4_gdn_sigmoid_norm(
            stream, d_out_wy.ptr(), d_z.ptr(), d_nw.ptr(), d_out_wy.ptr(), t_rows, 1e-6,
        )
        .unwrap();

        for t in 0..t_rows {
            qk.gdn_decode_fused(
                stream,
                d_qkv.ptr() + (t * 8192 * 2) as u64,
                d_z.ptr() + (t * 4096 * 2) as u64,
                d_nw.ptr(),
                d_a.ptr() + (t * 32 * 2) as u64,
                d_b.ptr() + (t * 32 * 2) as u64,
                d_al.ptr(),
                d_dt.ptr(),
                d_st_seq.ptr(),
                d_out_seq.ptr() + (t * 4096 * 2) as u64,
                1,
                1e-6,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();

        let mut o_wy = vec![0u16; t_rows * 4096];
        let mut o_seq = vec![0u16; t_rows * 4096];
        d_out_wy.copy_to_host(unsafe {
            std::slice::from_raw_parts_mut(o_wy.as_mut_ptr() as *mut u8, o_wy.len() * 2)
        }).unwrap();
        d_out_seq.copy_to_host(unsafe {
            std::slice::from_raw_parts_mut(o_seq.as_mut_ptr() as *mut u8, o_seq.len() * 2)
        }).unwrap();
        let mut max_gdn_diff = 0.0f32;
        for i in 0..o_wy.len() {
            max_gdn_diff = max_gdn_diff.max((bf16_to_f32(o_wy[i]) - bf16_to_f32(o_seq[i])).abs());
        }

        // 2. Test QSA FP4 prefill TC vs decode split on T=20
        let d_q = to_dev(&z_in); // [20, 4096]
        let d_gate = to_dev(&z_in);
        let k_codes: Vec<u8> = (0..t_rows * 2 * 128).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let v_codes: Vec<u8> = (0..t_rows * 2 * 128).map(|i| ((i * 41 + 7) & 0xFF) as u8).collect();
        let k_scales: Vec<u8> = vec![0x38u8; t_rows * 2 * 16]; // 1.0 in E4M3FN
        let v_scales: Vec<u8> = vec![0x38u8; t_rows * 2 * 16];
        let d_kc = DeviceBuf::alloc(k_codes.len()).unwrap();
        let d_vc = DeviceBuf::alloc(v_codes.len()).unwrap();
        let d_ks = DeviceBuf::alloc(k_scales.len()).unwrap();
        let d_vs = DeviceBuf::alloc(v_scales.len()).unwrap();
        d_kc.copy_from_host(&k_codes).unwrap();
        d_vc.copy_from_host(&v_codes).unwrap();
        d_ks.copy_from_host(&k_scales).unwrap();
        d_vs.copy_from_host(&v_scales).unwrap();

        let d_po = DeviceBuf::alloc(t_rows * 16 * 256 * 4).unwrap();
        let d_pm = DeviceBuf::alloc(t_rows * 16 * 4).unwrap();
        let d_pl = DeviceBuf::alloc(t_rows * 16 * 4).unwrap();
        let d_qsa_tc = DeviceBuf::alloc(t_rows * 4096 * 2).unwrap();
        let d_qsa_ref = DeviceBuf::alloc(t_rows * 4096 * 2).unwrap();

        qk.qsa_fp4_prefill_tc(
            stream, d_q.ptr(), d_kc.ptr(), d_ks.ptr(), d_vc.ptr(), d_vs.ptr(),
            d_gate.ptr(), d_qsa_tc.ptr(), t_rows, 0,
        )
        .unwrap();
        qk.qsa_fp4_decode_and_gate(
            stream, d_q.ptr(), d_kc.ptr(), d_ks.ptr(), d_vc.ptr(), d_vs.ptr(),
            0, 0, d_gate.ptr(), d_po.ptr(), d_pm.ptr(), d_pl.ptr(), d_qsa_ref.ptr(),
            t_rows, 0, 0, 0, 1,
        )
        .unwrap();
        stream.synchronize().unwrap();

        let mut q_tc = vec![0u16; t_rows * 4096];
        let mut q_ref = vec![0u16; t_rows * 4096];
        d_qsa_tc.copy_to_host(unsafe {
            std::slice::from_raw_parts_mut(q_tc.as_mut_ptr() as *mut u8, q_tc.len() * 2)
        }).unwrap();
        d_qsa_ref.copy_to_host(unsafe {
            std::slice::from_raw_parts_mut(q_ref.as_mut_ptr() as *mut u8, q_ref.len() * 2)
        }).unwrap();
        let mut max_qsa_diff = 0.0f32;
        for i in 0..q_tc.len() {
            max_qsa_diff = max_qsa_diff.max((bf16_to_f32(q_tc[i]) - bf16_to_f32(q_ref[i])).abs());
        }
        eprintln!("max_gdn_diff={max_gdn_diff:.6} max_qsa_diff={max_qsa_diff:.6}");
        assert!(max_gdn_diff < 0.05, "gdn mismatch: {max_gdn_diff}");
        assert!(max_qsa_diff < 0.05, "qsa mismatch: {max_qsa_diff}");
    }
}
