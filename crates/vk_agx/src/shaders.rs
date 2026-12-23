//! Embedded SPIR-V 1.6 / Vulkan 1.4 compute shaders compiled at build time by `build.rs`.

pub const BENCH_BW_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/bench_bw.spv"));
pub const BENCH_COOPMAT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/bench_coopmat.spv"));
pub const RMSNORM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/rmsnorm.spv"));
pub const RMSNORM_FWHT_1024_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/rmsnorm_fwht_1024.spv"));
pub const GDN_NORM_FWHT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/gdn_norm_fwht.spv"));
pub const FWHT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/fwht.spv"));
pub const FWHT_1024_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/fwht_1024.spv"));
pub const NVFP4_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/nvfp4_gemv.spv"));
pub const PTQ1_0_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/ptq1_0_gemv.spv"));
pub const PQ2_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/pq2_gemv.spv"));
pub const PQ2_GEMM_CM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/pq2_gemm_cm.spv"));
pub const PQ2_GEMM_CM8_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/pq2_gemm_cm8.spv"));
pub const COPY_VEC4_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/copy_vec4.spv"));
pub const PTQ1_0_EMBED_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/ptq1_0_embed.spv"));
pub const Q4_0_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/q4_0_gemv.spv"));
pub const F32_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/f32_gemv.spv"));
pub const SWIGLU_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/swiglu.spv"));
pub const ROPE_QK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/rope_qk.spv"));
pub const QWEN35_QK_PREP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/qwen35_qk_prep.spv"));
pub const GQA_DECODE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/gqa_decode.spv"));
pub const GQA_PREFILL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/gqa_prefill.spv"));
pub const GDN_CONV1D_SILU_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/gdn_conv1d_silu.spv"));
pub const GDN_RECURRENCE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/gdn_recurrence.spv"));
pub const GDN_WY_PREP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/gdn_wy_prep.spv"));
pub const GDN_WY_STATE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/gdn_wy_state.spv"));
pub const GDN_GATED_NORM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/gdn_gated_norm.spv"));
pub const ADD_RESID_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/add_resid.spv"));
pub const HEAD_SOFTCAP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/head_softcap.spv"));
pub const BF16_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/bf16_gemv.spv"));
pub const LAMQ_RHT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/lamq_rht.spv"));
pub const LAMQ_RHT_P72_F16_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/lamq_rht_p72_f16.spv"));
pub const LAMQ_RTR_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/lamq_rtr_gemv.spv"));
pub const LAMQ_RTR_GEMM_CM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/lamq_rtr_gemm_cm.spv"));
pub const LAMQ_LM_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/lamq_lm_gemv.spv"));
pub const LAMQ_LM_GEMM_CM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/lamq_lm_gemm_cm.spv"));
pub const LAMQ_NVFP4_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/lamq_nvfp4_gemv.spv"));
pub const LAMQ_MOE_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/lamq_moe_gemv.spv"));
pub const LAMQ_MOE_NVFP4_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/lamq_moe_nvfp4.spv"));
pub const LAMQ_MOE_TILED_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/lamq_moe_tiled.spv"));
pub const LAMQ_MOE_TILED_CM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/lamq_moe_tiled_cm.spv"));
pub const LAMQ_MOE_NVFP4_TILED_CM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/lamq_moe_nvfp4_tiled_cm.spv"));
pub const INKLING2_MOE_GROUP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_moe_group.spv"));
pub const INKLING2_SCONV_COMMIT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_sconv_commit.spv"));
pub const DSPARK_MIX_RMSNORM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/dspark_mix_rmsnorm.spv"));
pub const DSPARK_ROPE_KV_STORE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/dspark_rope_kv_store.spv"));
pub const DSPARK_NONCAUSAL_ATTN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/dspark_noncausal_attn.spv"));
pub const DSPARK_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/dspark_ops.spv"));
pub const INKLING2_RMSNORM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_rmsnorm.spv"));
pub const INKLING2_ATTN_RES_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_attn_res.spv"));
pub const INKLING2_CTRL_NORM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_ctrl_norm.spv"));
pub const INKLING2_CTRL_MIX_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_ctrl_mix.spv"));
pub const INKLING2_SCONV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_sconv.spv"));
pub const INKLING2_ATTN_PREP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_attn_prep.spv"));
pub const INKLING2_REL_PROJ_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_rel_proj.spv"));
pub const INKLING2_ATTN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_attn.spv"));
pub const INKLING2_MOE_ROUTE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_moe_route.spv"));
pub const INKLING2_CAPPED_SWIGLU_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_capped_swiglu.spv"));
pub const INKLING2_MOE_MID_FUSED_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_moe_mid_fused.spv"));
pub const INKLING2_MOE_COMBINE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spv/inkling2_moe_combine.spv"));

pub fn all_audit_shaders() -> &'static [(&'static str, &'static [u8])] {
    &[
        ("bench_bw", BENCH_BW_SPV),
        ("bench_coopmat", BENCH_COOPMAT_SPV),
        ("rmsnorm", RMSNORM_SPV),
        ("rmsnorm_fwht_1024", RMSNORM_FWHT_1024_SPV),
        ("gdn_norm_fwht", GDN_NORM_FWHT_SPV),
        ("fwht", FWHT_SPV),
        ("fwht_1024", FWHT_1024_SPV),
        ("nvfp4_gemv", NVFP4_GEMV_SPV),
        ("ptq1_0_gemv", PTQ1_0_GEMV_SPV),
        ("pq2_gemv", PQ2_GEMV_SPV),
        ("pq2_gemm_cm", PQ2_GEMM_CM_SPV),
        ("pq2_gemm_cm8", PQ2_GEMM_CM8_SPV),
        ("copy_vec4", COPY_VEC4_SPV),
        ("ptq1_0_embed", PTQ1_0_EMBED_SPV),
        ("q4_0_gemv", Q4_0_GEMV_SPV),
        ("f32_gemv", F32_GEMV_SPV),
        ("swiglu", SWIGLU_SPV),
        ("rope_qk", ROPE_QK_SPV),
        ("qwen35_qk_prep", QWEN35_QK_PREP_SPV),
        ("gqa_decode", GQA_DECODE_SPV),
        ("gqa_prefill", GQA_PREFILL_SPV),
        ("gdn_conv1d_silu", GDN_CONV1D_SILU_SPV),
        ("gdn_recurrence", GDN_RECURRENCE_SPV),
        ("gdn_wy_prep", GDN_WY_PREP_SPV),
        ("gdn_wy_state", GDN_WY_STATE_SPV),
        ("gdn_gated_norm", GDN_GATED_NORM_SPV),
        ("add_resid", ADD_RESID_SPV),
        ("head_softcap", HEAD_SOFTCAP_SPV),
        ("bf16_gemv", BF16_GEMV_SPV),
        ("lamq_rht", LAMQ_RHT_SPV),
        ("lamq_rht_p72_f16", LAMQ_RHT_P72_F16_SPV),
        ("lamq_rtr_gemv", LAMQ_RTR_GEMV_SPV),
        ("lamq_rtr_gemm_cm", LAMQ_RTR_GEMM_CM_SPV),
        ("lamq_lm_gemv", LAMQ_LM_GEMV_SPV),
        ("lamq_lm_gemm_cm", LAMQ_LM_GEMM_CM_SPV),
        ("lamq_nvfp4_gemv", LAMQ_NVFP4_GEMV_SPV),
        ("lamq_moe_gemv", LAMQ_MOE_GEMV_SPV),
        ("lamq_moe_nvfp4", LAMQ_MOE_NVFP4_SPV),
        ("lamq_moe_tiled", LAMQ_MOE_TILED_SPV),
        ("lamq_moe_tiled_cm", LAMQ_MOE_TILED_CM_SPV),
        ("lamq_moe_nvfp4_tiled_cm", LAMQ_MOE_NVFP4_TILED_CM_SPV),
        ("inkling2_moe_group", INKLING2_MOE_GROUP_SPV),
        ("inkling2_sconv_commit", INKLING2_SCONV_COMMIT_SPV),
        ("dspark_mix_rmsnorm", DSPARK_MIX_RMSNORM_SPV),
        ("dspark_rope_kv_store", DSPARK_ROPE_KV_STORE_SPV),
        ("dspark_noncausal_attn", DSPARK_NONCAUSAL_ATTN_SPV),
        ("dspark_ops", DSPARK_OPS_SPV),
        ("inkling2_rmsnorm", INKLING2_RMSNORM_SPV),
        ("inkling2_attn_res", INKLING2_ATTN_RES_SPV),
        ("inkling2_ctrl_norm", INKLING2_CTRL_NORM_SPV),
        ("inkling2_ctrl_mix", INKLING2_CTRL_MIX_SPV),
        ("inkling2_sconv", INKLING2_SCONV_SPV),
        ("inkling2_attn_prep", INKLING2_ATTN_PREP_SPV),
        ("inkling2_rel_proj", INKLING2_REL_PROJ_SPV),
        ("inkling2_attn", INKLING2_ATTN_SPV),
        ("inkling2_moe_route", INKLING2_MOE_ROUTE_SPV),
        ("inkling2_capped_swiglu", INKLING2_CAPPED_SWIGLU_SPV),
        ("inkling2_moe_mid_fused", INKLING2_MOE_MID_FUSED_SPV),
        ("inkling2_moe_combine", INKLING2_MOE_COMBINE_SPV),
    ]
}
