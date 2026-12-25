//! Safe Blackwell `sm_120a` kernel bindings for Ternary-Bonsai-2.5-27B
//! + exact CPU reference implementations for unit tests.

use nemochonk_cuda::{
    encode_tensor_map_2d_u8, CUtensorMap, Function, Module, Stream, CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_SWIZZLE_NONE,
};
use nemochonk_kernels::{EResult, KernelArgs};
use std::ffi::c_void;

pub const TERNARY_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ternary_sm120.cubin"));

/// Byte size of `BonsaiQ8Block` in `csrc/ternary_sm120.cu` (`32 i8 + f32 d + i32 isum`).
pub const Q8_BLOCK_BYTES: usize = 40;
/// Elements per `BonsaiQ8Block`.
pub const Q8_BLOCK_ELEMS: usize = 32;
/// Byte size of `ArgmaxProbPart` in `csrc/ternary_sm120.cu`.
pub const ARGMAX_PROB_PARTS: usize = 64;
pub const ARGMAX_PROB_PART_BYTES: usize = 16;

/// Dynamic SMEM size for `bonsai_ptq1_0_prefill_ommasf_v2_kernel` (`sizeof(bonsai_ptq_pre::Pipe)`).
pub const PTQ_PREFILL_V2_SMEM_BYTES: u32 = 87_168;
/// Dynamic SMEM size for `bonsai_ptq1_0_prefill_tma_kernel` (`sizeof(bonsai_ptq_tma::Pipe)`).
pub const PTQ_PREFILL_TMA_SMEM_BYTES: u32 = 100_480;
/// Dynamic SMEM size for `bonsai_ptq1_0_prefill_tma_v3_kernel` & `tma_swiglu_*` (`sizeof(PipeV3)`).
pub const PTQ_PREFILL_TMA_V3_SMEM_BYTES: u32 = 99_456;
/// Dynamic SMEM size for `tma_v3_ue4m3_*` with `lut[256]` (`sizeof(PipeV3Lut)` = 100,464 B <= 101,376 B).
pub const PTQ_PREFILL_TMA_V3_LUT_SMEM_BYTES: u32 = 100_480;
/// Dynamic SMEM size for `bonsai_ptq1_0_prefill_tma_v4_kernel` & `tma_swiglu_v4_*` (`sizeof(PipeV4)`).
pub const PTQ_PREFILL_TMA_V4_SMEM_BYTES: u32 = 89_088;
/// Dynamic SMEM size for `bonsai_ptq1_0_prefill_tma_v5_*` (`sizeof(PipeV5)` = 96,368 B <= 101,120 B).
pub const PTQ_PREFILL_TMA_V5_SMEM_BYTES: u32 = 97_280;
/// Dynamic SMEM size for `bonsai_gqa_prefill_fa4_w16_tma_d256_kernel` (`3 * (32,768 + 768)` = 100,608 B).
pub const GQA_FA4_SMEM_BYTES: u32 = 100_736;
/// Byte size of one `bonsai_gqa_imma::Tile` (`64` KV tokens: `16384 K + 16384 V + 768 meta`).
pub const GQA_IMMA_TILE_BYTES: usize = 33_536;
/// Dynamic SMEM size for `bonsai_gqa_prefill_imma_d256_kernel` & `qmma_fp8` (`3 * 33536 + 512 + 24`).
pub const GQA_IMMA_SMEM_BYTES: u32 = 101_144;
/// Number of GDN state ring slots for zero-copy speculative rollback (`1` current + `6` slots for max `K=5, T=6`!).
pub const GDN_RING_SLOTS: usize = 7;

/// Exact `#[repr(C)]` ABI mirror of `BonsaiLayerDesc` in `csrc/ternary_sm120.cu` (`200 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BonsaiLayerDesc {
    pub is_full_attn: i32,
    pub pin_l2: i32,
    pub attn_norm: u64,
    pub post_attn_norm: u64,
    pub gdn_qkv: u64,
    pub gdn_gate: u64,
    pub gdn_out: u64,
    pub ssm_alpha: u64,
    pub ssm_beta: u64,
    pub ssm_conv1d: u64,
    pub ssm_a: u64,
    pub ssm_dt_bias: u64,
    pub ssm_norm: u64,
    pub conv_ring: u64,
    pub ssm_ring: u64,
    pub attn_q: u64,
    pub attn_k: u64,
    pub attn_v: u64,
    pub attn_output: u64,
    pub attn_q_norm: u64,
    pub attn_k_norm: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub k_exp: u64,
    pub v_exp: u64,
    pub ffn_gate: u64,
    pub ffn_up: u64,
    pub ffn_down: u64,
}

/// Exact `#[repr(C)]` ABI mirror of `BonsaiMegaWork` in `csrc/ternary_sm120.cu` (`320 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BonsaiMegaWork {
    pub layers: u64,
    pub tok_ids: u64,
    pub d_pos: u64,
    pub d_gdn_slot: u64,
    pub out_ids: u64,
    pub token_embd: u64,
    pub output_w: u64,
    pub output_norm: u64,
    pub signs_5120: u64,
    pub signs_6144: u64,
    pub signs_17408: u64,
    pub h: u64,
    pub x_norm: u64,
    pub sub_out: u64,
    pub x_fp4_codes: u64,
    pub x_fp4_scales: u64,
    pub gdn_qkv: u64,
    pub gdn_z: u64,
    pub gdn_o_gated: u64,
    pub attn_qg: u64,
    pub attn_k: u64,
    pub attn_v: u64,
    pub attn_q: u64,
    pub attn_out: u64,
    pub ffn_gate: u64,
    pub ffn_up: u64,
    pub part_out: u64,
    pub part_m: u64,
    pub part_l: u64,
    pub logits_f32: u64,
    pub bar_cnt: u64,
    pub bar_base: [u32; 4],
    pub zero_arg: u32,
    pub pad_align: u32,
    pub conv_stride_elems: u64,
    pub ssm_stride_elems: u64,
    pub m: i32,
    pub vocab: i32,
    pub ring_slots: i32,
    pub num_splits: i32,
    pub num_layers: i32,
    pub pad0: i32,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub kv_codec: u32,
    pub topo_on: u32,
    pub rank_of_bx: [u8; 48],
}

const _: () = assert!(std::mem::size_of::<BonsaiLayerDesc>() == 216);
const _: () = assert!(std::mem::size_of::<BonsaiMegaWork>() == 376);

impl Default for BonsaiMegaWork {
    fn default() -> Self {
        Self {
            layers: 0,
            tok_ids: 0,
            d_pos: 0,
            d_gdn_slot: 0,
            out_ids: 0,
            token_embd: 0,
            output_w: 0,
            output_norm: 0,
            signs_5120: 0,
            signs_6144: 0,
            signs_17408: 0,
            h: 0,
            x_norm: 0,
            sub_out: 0,
            x_fp4_codes: 0,
            x_fp4_scales: 0,
            gdn_qkv: 0,
            gdn_z: 0,
            gdn_o_gated: 0,
            attn_qg: 0,
            attn_k: 0,
            attn_v: 0,
            attn_q: 0,
            attn_out: 0,
            ffn_gate: 0,
            ffn_up: 0,
            part_out: 0,
            part_m: 0,
            part_l: 0,
            logits_f32: 0,
            bar_cnt: 0,
            bar_base: [0; 4],
            zero_arg: 0,
            pad_align: 0,
            conv_stride_elems: 0,
            ssm_stride_elems: 0,
            m: 0,
            vocab: 0,
            ring_slots: 0,
            num_splits: 0,
            num_layers: 0,
            pad0: 0,
            rms_eps: 0.0,
            rope_theta: 0.0,
            kv_codec: 0,
            topo_on: 0,
            rank_of_bx: [0; 48],
        }
    }
}

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// All `sm_120a` kernels from `csrc/ternary_sm120.cu` (verified `STACK:0`, 0 spills).
pub struct TernarySm120Kernels {
    _module: Module,
    embed_ptq1_0: Function,
    fwht1024_nvfp4: Function,
    fwht1024_nvfp4_fp8: Function,
    swiglu_fwht1024_nvfp4: Function,
    add_rmsnorm_fwht1024_nvfp4: Function,
    add_rmsnorm_fwht1024_nvfp4_5120: Function,
    gdn_silu_norm_fwht1024_nvfp4: Function,
    fwht1024_q8_1: Function,
    quantize_bf16_to_q8_1: Function,
    quantize_bf16_to_mxfp8: Function,
    ptq1_0_decode_k40: Function,
    ptq1_0_decode_k40_short: Function,
    ptq1_0_decode_dual_k40: Function,
    ptq1_0_decode_triple_k40: Function,
    ptq1_0_decode_triple_k40_lowb: Function,
    ptq1_0_decode_k48: Function,
    ptq1_0_decode_k48_lowb: Function,
    ptq1_0_decode_k136: Function,
    ptq1_0_decode_k136_smem16: Function,
    ptq1_0_decode_k136_smem16_lowb: Function,
    ptq1_0_decode_k136_wide: Function,
    ptq1_0_decode_k48_nt8: Function,
    ptq1_0_decode_k48_nt8_u2: Function,
    ptq1_0_decode_k48_nt8_st4: Function,
    ptq1_0_decode_k136_nt8: Function,
    ptq1_0_decode_k136_nt8_st4: Function,
    ptq1_0_decode_k48_ld16_p2: Function,
    ptq1_0_decode_k48_ld16_p2_lowb: Function,
    ptq1_0_decode_k136_ld16_p2: Function,
    ptq1_0_decode_k136_ld16_p2_lowb: Function,
    ptq1_0_decode_k48_splitk3: Function,
    ptq1_0_decode_k136_splitk3: Function,
    ptq1_0_decode_k48_nw8: Function,
    ptq1_0_decode_k136_nw8: Function,
    ptq1_0_decode_k40_nt8: Function,
    ptq1_0_decode_dual_k40_nt8: Function,
    ptq1_0_decode_triple_k40_nt8: Function,
    ptq1_0_decode_efl2_k40: Function,
    ptq1_0_decode_efl2_dual_k40: Function,
    ptq1_0_decode_efl2_triple_k40: Function,
    ptq1_0_decode_efl2_k48: Function,
    ptq1_0_decode_efl2_k136: Function,
    ptq1_0_decode_efl2_k136_splitk2: Function,
    ptq1_0_decode_ld16_k40: Function,
    ptq1_0_decode_ld16_dual_k40: Function,
    ptq1_0_decode_ld16_triple_k40: Function,
    ptq1_0_decode_ld16_k48: Function,
    ptq1_0_decode_ld16_k136: Function,
    ptq1_0_decode_ld16_k136_splitk2: Function,
    ptq1_0_splitk2_reduce_bf16: Function,
    ptq1_0_decode_tail: Function,
    ptq1_0_gemv_m1: Function,
    ptq1_0_lm_head_m1: Function,
    ptq1_0_prefill_ommasf: Function,
    ptq1_0_prefill_ommasf_v2: Function,
    ptq1_0_prefill_tma: Function,
    ptq1_0_prefill_tma_v3: Function,
    ptq1_0_prefill_tma_swiglu_fp8: Function,
    ptq1_0_prefill_tma_swiglu_bf16: Function,
    ptq1_0_prefill_tma_v4: Function,
    ptq1_0_prefill_tma_swiglu_v4_fp8: Function,
    ptq1_0_prefill_tma_swiglu_v4_bf16: Function,
    ptq1_0_prefill_tma_v3_ue4m3: Function,
    ptq1_0_prefill_tma_v3_ue4m3_lowb: Function,
    ptq1_0_prefill_tma_swiglu_v3_ue4m3_fp8: Function,
    ptq1_0_prefill_tma_swiglu_v3_ue4m3_lowb_fp8: Function,
    ptq1_0_prefill_tma_v5_exact: Function,
    ptq1_0_prefill_tma_v5_ue4m3: Function,
    ptq1_0_prefill_tma_swiglu_v5_exact_fp8: Function,
    ptq1_0_prefill_tma_swiglu_v5_ue4m3_fp8: Function,
    q4_0_gemv: [Function; 6],
    q4_0_gemv_st3: [Function; 4],
    q4_0_prefill_mma: Function,
    q4_0_prefill_qmmasf: Function,
    q4_0_prefill_qmmasf_v2: Function,
    q4_0_prefill_qmmasf_v3: Function,
    q4_0_prefill_qmmasf_v4: Function,
    q4_0_to_mxfp8: Function,
    mxfp8_gemm_qmmasf_128x128: Function,
    f32_linear_dual: Function,
    f32_linear_dual_decode: Function,
    f32_linear_dual_prefill_tc: Function,
    f32_linear_dual_prefill_bf16tc: Function,
    rmsnorm_f32w: Function,
    mtp_concat_norm: Function,
    swiglu_sep_bf16: Function,
    add_inplace_bf16: Function,
    gdn_conv1d_silu: Function,
    gdn_conv1d_silu_prefill: Function,
    gdn_conv1d_update_state: Function,
    gdn_prep_qkd: Function,
    gdn_prep_qkd_fast: Function,
    gdn_recurrence: Function,
    gdn_fused_decode: Function,
    gdn_fused_v2_decode: Function,
    gdn_mega_decode: Function,
    gdn_mega_v2_decode: Function,
    gdn_wy_prefill: Function,
    gdn_silu_norm: Function,
    qk_prep_kv_store_d256: Function,
    qk_prep_kv_store_e4m7_d256: Function,
    gqa_decode_split_d256: Function,
    gqa_decode_split_e4m7_d256: Function,
    gqa_decode_merge_gate_d256: Function,
    gqa_decode_single_d256: Function,
    gqa_decode_single_e4m7_d256: Function,
    gqa_prefill_d256: Function,
    gqa_pack_int8: Function,
    gqa_prefill_imma_d256: Function,
    gqa_pack_fp8: Function,
    gqa_prefill_qmma_fp8_d256: Function,
    gqa_pack_fa4_fp8: Function,
    gqa_pack_fa4_fp8_e4m7: Function,
    gqa_prefill_e4m7_d256: Function,
    e4m7_to_bf16_d256: Function,
    e4m7_to_kvc_tiles: Function,
    kvc_tiles_to_e4m7: Function,
    gqa_prefill_fa4_w16_tma_d256: Function,
    decode_megakernel: Function,
    argmax_prob_part: Function,
    argmax_prob_merge: Function,
}

impl TernarySm120Kernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(TERNARY_SM120_CUBIN)?;
        let ptq1_0_prefill_ommasf_v2 = module.function("bonsai_ptq1_0_prefill_ommasf_v2_kernel")?;
        ptq1_0_prefill_ommasf_v2.set_max_dynamic_shared(PTQ_PREFILL_V2_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma = module.function("bonsai_ptq1_0_prefill_tma_kernel")?;
        ptq1_0_prefill_tma.set_max_dynamic_shared(PTQ_PREFILL_TMA_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_v3 = module.function("bonsai_ptq1_0_prefill_tma_v3_kernel")?;
        ptq1_0_prefill_tma_v3.set_max_dynamic_shared(PTQ_PREFILL_TMA_V3_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_swiglu_fp8 =
            module.function("bonsai_ptq1_0_prefill_tma_swiglu_fp8_kernel")?;
        ptq1_0_prefill_tma_swiglu_fp8
            .set_max_dynamic_shared(PTQ_PREFILL_TMA_V3_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_swiglu_bf16 =
            module.function("bonsai_ptq1_0_prefill_tma_swiglu_bf16_kernel")?;
        ptq1_0_prefill_tma_swiglu_bf16
            .set_max_dynamic_shared(PTQ_PREFILL_TMA_V3_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_v4 = module.function("bonsai_ptq1_0_prefill_tma_v4_kernel")?;
        ptq1_0_prefill_tma_v4.set_max_dynamic_shared(PTQ_PREFILL_TMA_V4_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_swiglu_v4_fp8 =
            module.function("bonsai_ptq1_0_prefill_tma_swiglu_v4_fp8_kernel")?;
        ptq1_0_prefill_tma_swiglu_v4_fp8
            .set_max_dynamic_shared(PTQ_PREFILL_TMA_V4_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_swiglu_v4_bf16 =
            module.function("bonsai_ptq1_0_prefill_tma_swiglu_v4_bf16_kernel")?;
        ptq1_0_prefill_tma_swiglu_v4_bf16
            .set_max_dynamic_shared(PTQ_PREFILL_TMA_V4_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_v3_ue4m3 =
            module.function("bonsai_ptq1_0_prefill_tma_v3_ue4m3_kernel")?;
        ptq1_0_prefill_tma_v3_ue4m3
            .set_max_dynamic_shared(PTQ_PREFILL_TMA_V3_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_v3_ue4m3_lowb =
            module.function("bonsai_ptq1_0_prefill_tma_v3_ue4m3_lowb_kernel")?;
        ptq1_0_prefill_tma_v3_ue4m3_lowb
            .set_max_dynamic_shared(PTQ_PREFILL_TMA_V3_LUT_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_swiglu_v3_ue4m3_fp8 =
            module.function("bonsai_ptq1_0_prefill_tma_swiglu_v3_ue4m3_fp8_kernel")?;
        ptq1_0_prefill_tma_swiglu_v3_ue4m3_fp8
            .set_max_dynamic_shared(PTQ_PREFILL_TMA_V3_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_swiglu_v3_ue4m3_lowb_fp8 =
            module.function("bonsai_ptq1_0_prefill_tma_swiglu_v3_ue4m3_lowb_fp8_kernel")?;
        ptq1_0_prefill_tma_swiglu_v3_ue4m3_lowb_fp8
            .set_max_dynamic_shared(PTQ_PREFILL_TMA_V3_LUT_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_v5_exact =
            module.function("bonsai_ptq1_0_prefill_tma_v5_exact_kernel")?;
        ptq1_0_prefill_tma_v5_exact
            .set_max_dynamic_shared(PTQ_PREFILL_TMA_V5_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_v5_ue4m3 =
            module.function("bonsai_ptq1_0_prefill_tma_v5_ue4m3_kernel")?;
        ptq1_0_prefill_tma_v5_ue4m3
            .set_max_dynamic_shared(PTQ_PREFILL_TMA_V5_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_swiglu_v5_exact_fp8 =
            module.function("bonsai_ptq1_0_prefill_tma_swiglu_v5_exact_fp8_kernel")?;
        ptq1_0_prefill_tma_swiglu_v5_exact_fp8
            .set_max_dynamic_shared(PTQ_PREFILL_TMA_V5_SMEM_BYTES as i32)?;
        let ptq1_0_prefill_tma_swiglu_v5_ue4m3_fp8 =
            module.function("bonsai_ptq1_0_prefill_tma_swiglu_v5_ue4m3_fp8_kernel")?;
        ptq1_0_prefill_tma_swiglu_v5_ue4m3_fp8
            .set_max_dynamic_shared(PTQ_PREFILL_TMA_V5_SMEM_BYTES as i32)?;
        let gqa_prefill_imma_d256 = module.function("bonsai_gqa_prefill_imma_d256_kernel")?;
        gqa_prefill_imma_d256.set_max_dynamic_shared(GQA_IMMA_SMEM_BYTES as i32)?;
        let gqa_prefill_qmma_fp8_d256 =
            module.function("bonsai_gqa_prefill_qmma_fp8_d256_kernel")?;
        gqa_prefill_qmma_fp8_d256.set_max_dynamic_shared(GQA_IMMA_SMEM_BYTES as i32)?;
        let gqa_prefill_fa4_w16_tma_d256 =
            module.function("bonsai_gqa_prefill_fa4_w16_tma_d256_kernel")?;
        gqa_prefill_fa4_w16_tma_d256.set_max_dynamic_shared(GQA_FA4_SMEM_BYTES as i32)?;
        Ok(TernarySm120Kernels {
            embed_ptq1_0: module.function("bonsai_embed_ptq1_0_kernel")?,
            fwht1024_nvfp4: module.function("bonsai_fwht1024_nvfp4_kernel")?,
            fwht1024_nvfp4_fp8: module.function("bonsai_fwht1024_nvfp4_fp8_kernel")?,
            swiglu_fwht1024_nvfp4: module.function("bonsai_swiglu_fwht1024_nvfp4_kernel")?,
            add_rmsnorm_fwht1024_nvfp4: module
                .function("bonsai_add_rmsnorm_fwht1024_nvfp4_kernel")?,
            add_rmsnorm_fwht1024_nvfp4_5120: module
                .function("bonsai_add_rmsnorm_fwht1024_nvfp4_5120_kernel")?,
            gdn_silu_norm_fwht1024_nvfp4: module
                .function("bonsai_gdn_silu_norm_fwht1024_nvfp4_kernel")?,
            fwht1024_q8_1: module.function("bonsai_fwht1024_q8_1_kernel")?,
            quantize_bf16_to_q8_1: module.function("bonsai_quantize_bf16_to_q8_1_kernel")?,
            quantize_bf16_to_mxfp8: module.function("bonsai_quantize_bf16_to_mxfp8_kernel")?,
            ptq1_0_decode_k40: module.function("bonsai_ptq1_0_decode_k40_kernel")?,
            ptq1_0_decode_k40_short: module.function("bonsai_ptq1_0_decode_k40_short_kernel")?,
            ptq1_0_decode_dual_k40: module.function("bonsai_ptq1_0_decode_dual_k40_kernel")?,
            ptq1_0_decode_triple_k40: module.function("bonsai_ptq1_0_decode_triple_k40_kernel")?,
            ptq1_0_decode_triple_k40_lowb: module
                .function("bonsai_ptq1_0_decode_triple_k40_lowb_kernel")?,
            ptq1_0_decode_k48: module.function("bonsai_ptq1_0_decode_k48_kernel")?,
            ptq1_0_decode_k48_lowb: module.function("bonsai_ptq1_0_decode_k48_lowb_kernel")?,
            ptq1_0_decode_k136: module.function("bonsai_ptq1_0_decode_k136_kernel")?,
            ptq1_0_decode_k136_smem16: module
                .function("bonsai_ptq1_0_decode_k136_smem16_kernel")?,
            ptq1_0_decode_k136_smem16_lowb: module
                .function("bonsai_ptq1_0_decode_k136_smem16_lowb_kernel")?,
            ptq1_0_decode_k136_wide: module.function("bonsai_ptq1_0_decode_k136_wide_kernel")?,
            ptq1_0_decode_k48_nt8: module.function("bonsai_ptq1_0_decode_k48_nt8_kernel")?,
            ptq1_0_decode_k48_nt8_u2: module.function("bonsai_ptq1_0_decode_k48_nt8_u2_kernel")?,
            ptq1_0_decode_k48_nt8_st4: module.function("bonsai_ptq1_0_decode_k48_nt8_st4_kernel")?,
            ptq1_0_decode_k136_nt8: module.function("bonsai_ptq1_0_decode_k136_nt8_kernel")?,
            ptq1_0_decode_k136_nt8_st4: module
                .function("bonsai_ptq1_0_decode_k136_nt8_st4_kernel")?,
            ptq1_0_decode_k48_ld16_p2: module
                .function("bonsai_ptq1_0_decode_k48_ld16_p2_kernel")?,
            ptq1_0_decode_k48_ld16_p2_lowb: module
                .function("bonsai_ptq1_0_decode_k48_ld16_p2_lowb_kernel")?,
            ptq1_0_decode_k136_ld16_p2: module
                .function("bonsai_ptq1_0_decode_k136_ld16_p2_kernel")?,
            ptq1_0_decode_k136_ld16_p2_lowb: module
                .function("bonsai_ptq1_0_decode_k136_ld16_p2_lowb_kernel")?,
            ptq1_0_decode_k48_splitk3: module
                .function("bonsai_ptq1_0_decode_k48_splitk3_kernel")?,
            ptq1_0_decode_k136_splitk3: module
                .function("bonsai_ptq1_0_decode_k136_splitk3_kernel")?,
            ptq1_0_decode_k48_nw8: module.function("bonsai_ptq1_0_decode_k48_nw8_kernel")?,
            ptq1_0_decode_k136_nw8: module.function("bonsai_ptq1_0_decode_k136_nw8_kernel")?,
            ptq1_0_decode_k40_nt8: module.function("bonsai_ptq1_0_decode_k40_nt8_kernel")?,
            ptq1_0_decode_dual_k40_nt8: module
                .function("bonsai_ptq1_0_decode_dual_k40_nt8_kernel")?,
            ptq1_0_decode_triple_k40_nt8: module
                .function("bonsai_ptq1_0_decode_triple_k40_nt8_kernel")?,
            ptq1_0_decode_efl2_k40: module.function("bonsai_ptq1_0_decode_efl2_k40_kernel")?,
            ptq1_0_decode_efl2_dual_k40: module
                .function("bonsai_ptq1_0_decode_efl2_dual_k40_kernel")?,
            ptq1_0_decode_efl2_triple_k40: module
                .function("bonsai_ptq1_0_decode_efl2_triple_k40_kernel")?,
            ptq1_0_decode_efl2_k48: module.function("bonsai_ptq1_0_decode_efl2_k48_kernel")?,
            ptq1_0_decode_efl2_k136: module.function("bonsai_ptq1_0_decode_efl2_k136_kernel")?,
            ptq1_0_decode_efl2_k136_splitk2: module
                .function("bonsai_ptq1_0_decode_efl2_k136_splitk2_kernel")?,
            ptq1_0_decode_ld16_k40: module.function("bonsai_ptq1_0_decode_ld16_k40_kernel")?,
            ptq1_0_decode_ld16_dual_k40: module
                .function("bonsai_ptq1_0_decode_ld16_dual_k40_kernel")?,
            ptq1_0_decode_ld16_triple_k40: module
                .function("bonsai_ptq1_0_decode_ld16_triple_k40_kernel")?,
            ptq1_0_decode_ld16_k48: module.function("bonsai_ptq1_0_decode_ld16_k48_kernel")?,
            ptq1_0_decode_ld16_k136: module.function("bonsai_ptq1_0_decode_ld16_k136_kernel")?,
            ptq1_0_decode_ld16_k136_splitk2: module
                .function("bonsai_ptq1_0_decode_ld16_k136_splitk2_kernel")?,
            ptq1_0_splitk2_reduce_bf16: module
                .function("bonsai_ptq1_0_splitk2_reduce_bf16_kernel")?,
            ptq1_0_decode_tail: module.function("bonsai_ptq1_0_decode_tail_kernel")?,
            ptq1_0_gemv_m1: module.function("bonsai_ptq1_0_gemv_m1_bf16_kernel")?,
            ptq1_0_lm_head_m1: module.function("bonsai_ptq1_0_lm_head_m1_f32_kernel")?,
            ptq1_0_prefill_ommasf: module.function("bonsai_ptq1_0_prefill_ommasf_kernel")?,
            ptq1_0_prefill_ommasf_v2,
            ptq1_0_prefill_tma,
            ptq1_0_prefill_tma_v3,
            ptq1_0_prefill_tma_swiglu_fp8,
            ptq1_0_prefill_tma_swiglu_bf16,
            ptq1_0_prefill_tma_v4,
            ptq1_0_prefill_tma_swiglu_v4_fp8,
            ptq1_0_prefill_tma_swiglu_v4_bf16,
            ptq1_0_prefill_tma_v3_ue4m3,
            ptq1_0_prefill_tma_v3_ue4m3_lowb,
            ptq1_0_prefill_tma_swiglu_v3_ue4m3_fp8,
            ptq1_0_prefill_tma_swiglu_v3_ue4m3_lowb_fp8,
            ptq1_0_prefill_tma_v5_exact,
            ptq1_0_prefill_tma_v5_ue4m3,
            ptq1_0_prefill_tma_swiglu_v5_exact_fp8,
            ptq1_0_prefill_tma_swiglu_v5_ue4m3_fp8,
            q4_0_gemv: [
                module.function("bonsai_q4_0_gemv_m1_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m2_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m3_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m4_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m5_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m6_bf16_kernel")?,
            ],
            q4_0_gemv_st3: [
                module.function("bonsai_q4_0_gemv_m1_st3_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m2_st3_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m3_st3_bf16_kernel")?,
                module.function("bonsai_q4_0_gemv_m4_st3_bf16_kernel")?,
            ],
            q4_0_prefill_mma: module.function("bonsai_q4_0_prefill_mma_bf16_kernel")?,
            q4_0_prefill_qmmasf: module.function("bonsai_q4_0_prefill_qmmasf_kernel")?,
            q4_0_prefill_qmmasf_v2: module.function("bonsai_q4_0_prefill_qmmasf_v2_kernel")?,
            q4_0_prefill_qmmasf_v3: module.function("bonsai_q4_0_prefill_qmmasf_v3_kernel")?,
            q4_0_prefill_qmmasf_v4: module.function("bonsai_q4_0_prefill_qmmasf_v4_kernel")?,
            q4_0_to_mxfp8: module.function("bonsai_q4_0_to_mxfp8_kernel")?,
            mxfp8_gemm_qmmasf_128x128: module
                .function("bonsai_mxfp8_gemm_qmmasf_128x128_kernel")?,
            f32_linear_dual: module.function("bonsai_f32_linear_dual_kernel")?,
            f32_linear_dual_decode: module.function("bonsai_f32_linear_dual_decode_kernel")?,
            f32_linear_dual_prefill_tc: module
                .function("bonsai_f32_linear_dual_prefill_tc_kernel")?,
            f32_linear_dual_prefill_bf16tc: module
                .function("bonsai_f32_linear_dual_prefill_bf16tc_kernel")?,
            rmsnorm_f32w: module.function("bonsai_rmsnorm_f32w_kernel")?,
            mtp_concat_norm: module.function("bonsai_mtp_concat_norm_kernel")?,
            swiglu_sep_bf16: module.function("bonsai_swiglu_sep_bf16_kernel")?,
            add_inplace_bf16: module.function("bonsai_add_inplace_bf16_kernel")?,
            gdn_conv1d_silu: module.function("bonsai_gdn_conv1d_silu_kernel")?,
            gdn_conv1d_silu_prefill: module.function("bonsai_gdn_conv1d_silu_prefill_kernel")?,
            gdn_conv1d_update_state: module.function("bonsai_gdn_conv1d_update_state_kernel")?,
            gdn_prep_qkd: module.function("bonsai_gdn_prep_qkd_kernel")?,
            gdn_prep_qkd_fast: module.function("bonsai_gdn_prep_qkd_fast_kernel")?,
            gdn_recurrence: module.function("bonsai_gdn_recurrence_kernel")?,
            gdn_fused_decode: module.function("bonsai_gdn_fused_decode_kernel")?,
            gdn_fused_v2_decode: module.function("bonsai_gdn_fused_v2_decode_kernel")?,
            gdn_mega_decode: module.function("bonsai_gdn_mega_decode_kernel")?,
            gdn_mega_v2_decode: module.function("bonsai_gdn_mega_v2_decode_kernel")?,
            gdn_wy_prefill: module.function("bonsai_gdn_wy_prefill_kernel")?,
            gdn_silu_norm: module.function("bonsai_gdn_silu_norm_kernel")?,
            qk_prep_kv_store_d256: module.function("bonsai_qk_prep_kv_store_d256_kernel")?,
            qk_prep_kv_store_e4m7_d256: module
                .function("bonsai_qk_prep_kv_store_e4m7_d256_kernel")?,
            gqa_decode_split_d256: module.function("bonsai_gqa_decode_split_d256_kernel")?,
            gqa_decode_split_e4m7_d256: module
                .function("bonsai_gqa_decode_split_e4m7_d256_kernel")?,
            gqa_decode_merge_gate_d256: module
                .function("bonsai_gqa_decode_merge_gate_d256_kernel")?,
            gqa_decode_single_d256: module.function("bonsai_gqa_decode_single_d256_kernel")?,
            gqa_decode_single_e4m7_d256: module
                .function("bonsai_gqa_decode_single_e4m7_d256_kernel")?,
            gqa_prefill_d256: module.function("bonsai_gqa_prefill_d256_kernel")?,
            gqa_pack_int8: module.function("bonsai_gqa_pack_int8_kernel")?,
            gqa_prefill_imma_d256,
            gqa_pack_fp8: module.function("bonsai_gqa_pack_fp8_d256_kernel")?,
            gqa_prefill_qmma_fp8_d256,
            gqa_pack_fa4_fp8: module.function("bonsai_gqa_pack_fa4_fp8_d256_kernel")?,
            gqa_pack_fa4_fp8_e4m7: module
                .function("bonsai_gqa_pack_fa4_fp8_e4m7_d256_kernel")?,
            gqa_prefill_e4m7_d256: module.function("bonsai_gqa_prefill_e4m7_d256_kernel")?,
            e4m7_to_bf16_d256: module.function("bonsai_e4m7_to_bf16_d256_kernel")?,
            e4m7_to_kvc_tiles: module.function("bonsai_e4m7_to_kvc_tiles_kernel")?,
            kvc_tiles_to_e4m7: module.function("bonsai_kvc_tiles_to_e4m7_kernel")?,
            gqa_prefill_fa4_w16_tma_d256,
            decode_megakernel: module.function("bonsai_decode_megakernel")?,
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

    pub fn quantize_bf16_to_mxfp8(
        &self,
        stream: &Stream,
        x_bf16: u64,
        out_e4m3: u64,
        out_ue8m0: u64,
        m: usize,
        k: usize,
    ) -> EResult<()> {
        debug_assert_eq!(k % 32, 0);
        KernelArgs::new()
            .p(x_bf16)
            .p(out_e4m3)
            .p(out_ue8m0)
            .i(k as i32)
            .launch(
                &self.quantize_bf16_to_mxfp8,
                (ceil_div(k, 1024), m as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Fused 1-pass: BF16 -> (optional gdn_v_perm) -> *signs -> FWHT_1024 -> NVFP4.
    #[allow(clippy::too_many_arguments)]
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
        rep_stride_c_bytes: i32,
        rep_stride_s_bytes: i32,
        discard_in: bool,
    ) -> EResult<()> {
        debug_assert_eq!(k % 1024, 0);
        KernelArgs::new()
            .p(x_bf16)
            .p(signs)
            .p(out_codes)
            .p(out_scales)
            .i(k as i32)
            .i(i32::from(gdn_v_perm))
            .i(rep_stride_c_bytes)
            .i(rep_stride_s_bytes)
            .i(i32::from(discard_in))
            .launch(
                &self.fwht1024_nvfp4,
                ((k / 1024) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Fused 1-pass: E4M3(+per-16 UE8M0) ffn_mid -> *signs -> FWHT_1024 -> NVFP4 + `discard.global.L2`.
    #[allow(clippy::too_many_arguments)]
    pub fn fwht1024_nvfp4_fp8(
        &self,
        stream: &Stream,
        x_e4m3: u64,
        x_ue8m0: u64,
        signs: u64,
        out_codes: u64,
        out_scales: u64,
        m: usize,
        k: usize,
        discard_in: bool,
    ) -> EResult<()> {
        debug_assert_eq!(k % 1024, 0);
        KernelArgs::new()
            .p(x_e4m3)
            .p(x_ue8m0)
            .p(signs)
            .p(out_codes)
            .p(out_scales)
            .i(k as i32)
            .i(i32::from(discard_in))
            .launch(
                &self.fwht1024_nvfp4_fp8,
                ((k / 1024) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Fused 1-pass: SwiGLU(gate, up) -> *signs -> FWHT_1024 -> NVFP4.
    #[allow(clippy::too_many_arguments)]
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
        rep_stride_c_bytes: i32,
        rep_stride_s_bytes: i32,
        discard_in: bool,
    ) -> EResult<()> {
        debug_assert_eq!(k % 1024, 0);
        KernelArgs::new()
            .p(gate_bf16)
            .p(up_bf16)
            .p(signs)
            .p(out_codes)
            .p(out_scales)
            .i(k as i32)
            .i(rep_stride_c_bytes)
            .i(rep_stride_s_bytes)
            .i(i32::from(discard_in))
            .launch(
                &self.swiglu_fwht1024_nvfp4,
                ((k / 1024) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Fused 1-pass: (optional h += sub_in) -> RMSNorm -> (optional x_norm_out) + *signs -> FWHT_1024 -> NVFP4!
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_fwht1024_nvfp4(
        &self,
        stream: &Stream,
        h_io: u64,
        sub_in: u64,
        w_f32: u64,
        signs: u64,
        x_norm_out: u64,
        out_codes: u64,
        out_scales: u64,
        m: usize,
        d: usize,
        eps: f32,
        rep_stride_c_bytes: i32,
        rep_stride_s_bytes: i32,
        discard_sub: bool,
        use_par5: bool,
        split_part: u64,
        split_k: usize,
    ) -> EResult<()> {
        debug_assert_eq!(d % 1024, 0);
        if use_par5 && d == 5120 {
            KernelArgs::new()
                .p(h_io)
                .p(sub_in)
                .p(split_part)
                .i(split_k as i32)
                .p(w_f32)
                .p(signs)
                .p(x_norm_out)
                .p(out_codes)
                .p(out_scales)
                .f(eps)
                .i(rep_stride_c_bytes)
                .i(rep_stride_s_bytes)
                .i(i32::from(discard_sub))
                .launch(
                    &self.add_rmsnorm_fwht1024_nvfp4_5120,
                    (m as u32, 1, 1),
                    (640, 1, 1),
                    0,
                    stream,
                )
        } else {
            KernelArgs::new()
                .p(h_io)
                .p(sub_in)
                .p(w_f32)
                .p(signs)
                .p(x_norm_out)
                .p(out_codes)
                .p(out_scales)
                .i(d as i32)
                .f(eps)
                .i(rep_stride_c_bytes)
                .i(rep_stride_s_bytes)
                .i(i32::from(discard_sub))
                .launch(
                    &self.add_rmsnorm_fwht1024_nvfp4,
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                )
        }
    }

    /// Fused 1-pass: GDN SiLU-gated RMSNorm + gdn_v_perm + *signs -> FWHT_1024 -> NVFP4!
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_silu_norm_fwht1024_nvfp4(
        &self,
        stream: &Stream,
        o: u64,
        z: u64,
        w_f32: u64,
        signs: u64,
        out_codes: u64,
        out_scales: u64,
        m: usize,
        gdn_v_perm: bool,
        eps: f32,
        rep_stride_c_bytes: i32,
        rep_stride_s_bytes: i32,
        discard_in: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(o)
            .p(z)
            .p(w_f32)
            .p(signs)
            .p(out_codes)
            .p(out_scales)
            .i(i32::from(gdn_v_perm))
            .f(eps)
            .i(rep_stride_c_bytes)
            .i(rep_stride_s_bytes)
            .i(i32::from(discard_in))
            .launch(
                &self.gdn_silu_norm_fwht1024_nvfp4,
                (6, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Pipelined Async / Opus 5.6 `LDG.E.NA.EFL2.256` (`ld32`) or `2x16B pol_first` (`ld16`) decode `PTQ1_0` GEMV.
    #[allow(clippy::too_many_arguments)]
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
        rep_sc_u32: i32,
        rep_ss_u32: i32,
        use_efl2: bool,
        use_ld16: bool,
        use_nt8: bool,
        k48_mode: u8,
        k136_mode: u8,
    ) -> EResult<()> {
        if !(1..=8).contains(&m) {
            return Err(format!("ptq1_0_decode_ommasf supports m in 1..=8, got {m}").into());
        }
        let fp = i32::from(out_f32);
        let z0: u32 = 0;
        if k == 6144 && n.is_multiple_of(8) && k48_mode != 0 {
            if k48_mode == 5 && n.is_multiple_of(16) {
                return KernelArgs::new()
                    .p(w_ptq)
                    .p(x_codes)
                    .p(x_scales)
                    .p(y_out)
                    .i(m as i32)
                    .i(n as i32)
                    .i(fp)
                    .i(rep_sc_u32)
                    .i(rep_ss_u32)
                    .launch(
                        &self.ptq1_0_decode_k48_lowb,
                        ((n / 16) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                    );
            }
            let func = match k48_mode {
                1 => &self.ptq1_0_decode_k48_nt8,
                2 => &self.ptq1_0_decode_k48_nt8_u2,
                3 => &self.ptq1_0_decode_k48_nt8_st4,
                4 => &self.ptq1_0_decode_k48_ld16_p2,
                _ => &self.ptq1_0_decode_k48_ld16_p2_lowb,
            };
            return KernelArgs::new()
                .p(w_ptq)
                .p(x_codes)
                .p(x_scales)
                .p(y_out)
                .i(m as i32)
                .i(n as i32)
                .i(fp)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(func, ((n / 8) as u32, 1, 1), (128, 1, 1), 0, stream);
        }
        if k == 17408 && n.is_multiple_of(8) && k136_mode != 0 {
            if matches!(k136_mode, 4 | 5) && n.is_multiple_of(16) {
                let func = if k136_mode == 4 {
                    &self.ptq1_0_decode_k136_smem16
                } else {
                    &self.ptq1_0_decode_k136_smem16_lowb
                };
                return KernelArgs::new()
                    .p(w_ptq)
                    .p(x_codes)
                    .p(x_scales)
                    .p(y_out)
                    .i(m as i32)
                    .i(n as i32)
                    .i(fp)
                    .i(rep_sc_u32)
                    .i(rep_ss_u32)
                    .launch(func, ((n / 16) as u32, 1, 1), (128, 1, 1), 0, stream);
            }
            let func = match k136_mode {
                1 => &self.ptq1_0_decode_k136_nt8,
                2 => &self.ptq1_0_decode_k136_nt8_st4,
                3 => &self.ptq1_0_decode_k136_ld16_p2,
                _ => &self.ptq1_0_decode_k136_ld16_p2_lowb,
            };
            return KernelArgs::new()
                .p(w_ptq)
                .p(x_codes)
                .p(x_scales)
                .p(y_out)
                .i(m as i32)
                .i(n as i32)
                .i(fp)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(func, ((n / 8) as u32, 1, 1), (128, 1, 1), 0, stream);
        }
        if use_efl2 && n.is_multiple_of(16) && matches!(k, 5120 | 6144 | 17408) {
            let func = match (use_ld16, k) {
                (true, 5120) => &self.ptq1_0_decode_ld16_k40,
                (true, 6144) => &self.ptq1_0_decode_ld16_k48,
                (true, _) => &self.ptq1_0_decode_ld16_k136,
                (false, 5120) => &self.ptq1_0_decode_efl2_k40,
                (false, 6144) => &self.ptq1_0_decode_efl2_k48,
                (false, _) => &self.ptq1_0_decode_efl2_k136,
            };
            KernelArgs::new()
                .p(w_ptq)
                .p(x_codes)
                .p(x_scales)
                .p(y_out)
                .i(m as i32)
                .i(n as i32)
                .i(fp)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .u(z0)
                .launch(func, ((n / 16) as u32, 1, 1), (128, 1, 1), 0, stream)
        } else if use_nt8 && n.is_multiple_of(8) && k == 5120 && n <= 20_000 {
            KernelArgs::new()
                .p(w_ptq)
                .p(x_codes)
                .p(x_scales)
                .p(y_out)
                .i(m as i32)
                .i(n as i32)
                .i(fp)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(&self.ptq1_0_decode_k40_nt8, ((n / 8) as u32, 1, 1), (128, 1, 1), 0, stream)
        } else if k == 5120 && n.is_multiple_of(16) && (n <= 1024 || n == 10240) {
            KernelArgs::new()
                .p(w_ptq)
                .p(x_codes)
                .p(x_scales)
                .p(y_out)
                .i(m as i32)
                .i(n as i32)
                .i(fp)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(&self.ptq1_0_decode_k40_short, ((n / 16) as u32, 1, 1), (128, 1, 1), 0, stream)
        } else if k == 5120 && n.is_multiple_of(16) {
            KernelArgs::new()
                .p(w_ptq)
                .p(x_codes)
                .p(x_scales)
                .p(y_out)
                .i(m as i32)
                .i(n as i32)
                .i(fp)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(&self.ptq1_0_decode_k40, ((n / 16) as u32, 1, 1), (128, 1, 1), 0, stream)
        } else if k == 6144 && n.is_multiple_of(16) && use_nt8 {
            KernelArgs::new()
                .p(w_ptq)
                .p(x_codes)
                .p(x_scales)
                .p(y_out)
                .i(m as i32)
                .i(n as i32)
                .i(fp)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(&self.ptq1_0_decode_k48_nw8, ((n / 16) as u32, 1, 1), (256, 1, 1), 0, stream)
        } else if k == 6144 && n.is_multiple_of(16) {
            KernelArgs::new()
                .p(w_ptq)
                .p(x_codes)
                .p(x_scales)
                .p(y_out)
                .i(m as i32)
                .i(n as i32)
                .i(fp)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(&self.ptq1_0_decode_k48, ((n / 16) as u32, 1, 1), (128, 1, 1), 0, stream)
        } else if k == 17408 && n.is_multiple_of(16) && use_nt8 {
            KernelArgs::new()
                .p(w_ptq)
                .p(x_codes)
                .p(x_scales)
                .p(y_out)
                .i(m as i32)
                .i(n as i32)
                .i(fp)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(&self.ptq1_0_decode_k136_nw8, ((n / 16) as u32, 1, 1), (256, 1, 1), 0, stream)
        } else if k == 17408 && n.is_multiple_of(16) && m == 8 {
            KernelArgs::new()
                .p(w_ptq)
                .p(x_codes)
                .p(x_scales)
                .p(y_out)
                .i(m as i32)
                .i(n as i32)
                .i(fp)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(&self.ptq1_0_decode_k136_wide, ((n / 16) as u32, 1, 1), (320, 1, 1), 0, stream)
        } else if k == 17408 && n.is_multiple_of(16) {
            KernelArgs::new()
                .p(w_ptq)
                .p(x_codes)
                .p(x_scales)
                .p(y_out)
                .i(m as i32)
                .i(n as i32)
                .i(fp)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(&self.ptq1_0_decode_k136, ((n / 16) as u32, 1, 1), (128, 1, 1), 0, stream)
        } else {
            KernelArgs::new()
                .p(w_ptq)
                .p(x_codes)
                .p(x_scales)
                .p(y_out)
                .i(m as i32)
                .i(n as i32)
                .i((k / 128) as i32)
                .i(fp)
                .launch(&self.ptq1_0_decode_tail, (ceil_div(n, 16), 1, 1), (32, 1, 1), 0, stream)
        }
    }

    /// Hardware `cp.async.cg` Split-K=3 (`960` CTAs = exact `5.00` waves on 48 SMs!).
    /// Writes FP32 partial `[3, M, N]` consumed directly by `add_rmsnorm_fwht1024_nvfp4_5120` (0 extra launch!).
    #[allow(clippy::too_many_arguments)]
    pub fn ptq1_0_decode_splitk3(
        &self,
        stream: &Stream,
        w_ptq: u64,
        x_codes: u64,
        x_scales: u64,
        part_y: u64,
        m: usize,
        n: usize,
        k: usize,
        rep_sc_u32: i32,
        rep_ss_u32: i32,
    ) -> EResult<()> {
        debug_assert!((1..=8).contains(&m));
        debug_assert_eq!(n % 16, 0);
        let func = match k {
            6144 => &self.ptq1_0_decode_k48_splitk3,
            17408 => &self.ptq1_0_decode_k136_splitk3,
            _ => return Err(format!("ptq1_0_decode_splitk3 unsupported k={k}").into()),
        };
        KernelArgs::new()
            .p(w_ptq)
            .p(x_codes)
            .p(x_scales)
            .p(part_y)
            .i(m as i32)
            .i(n as i32)
            .i(rep_sc_u32)
            .i(rep_ss_u32)
            .launch(func, ((n / 16) as u32, 3, 1), (128, 1, 1), 0, stream)
    }

    /// Split-K=2 `LDG.E.NA.EFL2.256` `K=17408` decode GEMV + deterministic fixed-order BF16 reduce.
    #[allow(clippy::too_many_arguments)]
    pub fn ptq1_0_decode_efl2_k136_splitk2(
        &self,
        stream: &Stream,
        w_ptq: u64,
        x_codes: u64,
        x_scales: u64,
        part_y_f32: u64,
        out_bf16: u64,
        m: usize,
        n: usize,
        rep_sc_u32: i32,
        rep_ss_u32: i32,
        use_ld16: bool,
    ) -> EResult<()> {
        debug_assert!((1..=8).contains(&m));
        debug_assert_eq!(n % 16, 0);
        let z0: u32 = 0;
        let func = if use_ld16 {
            &self.ptq1_0_decode_ld16_k136_splitk2
        } else {
            &self.ptq1_0_decode_efl2_k136_splitk2
        };
        KernelArgs::new()
            .p(w_ptq)
            .p(x_codes)
            .p(x_scales)
            .p(part_y_f32)
            .i(m as i32)
            .i(n as i32)
            .i(rep_sc_u32)
            .i(rep_ss_u32)
            .u(z0)
            .launch(
                func,
                ((n / 16) as u32, 2, 1),
                (128, 1, 1),
                0,
                stream,
            )?;
        KernelArgs::new()
            .p(part_y_f32)
            .p(out_bf16)
            .i(m as i32)
            .i(n as i32)
            .launch(
                &self.ptq1_0_splitk2_reduce_bf16,
                (ceil_div((m * n) / 2, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Dual-matrix `K=5120` `PTQ1_0` decode GEMV (`ffn_gate+ffn_up`, `attn_k+attn_v`, or `attn_qkv+attn_gate` in 1 launch!).
    #[allow(clippy::too_many_arguments)]
    pub fn ptq1_0_decode_dual_k40(
        &self,
        stream: &Stream,
        w_a: u64,
        w_b: u64,
        x_codes: u64,
        x_scales: u64,
        y_a: u64,
        y_b: u64,
        m: usize,
        n_a: usize,
        n_b: usize,
        rep_sc_u32: i32,
        rep_ss_u32: i32,
        use_efl2: bool,
        use_ld16: bool,
        use_nt8: bool,
    ) -> EResult<()> {
        debug_assert!((1..=8).contains(&m));
        debug_assert_eq!(n_a % 16, 0);
        debug_assert_eq!(n_b % 16, 0);
        let grid = (((n_a + n_b) / 16) as u32, 1, 1);
        if use_efl2 {
            let z0: u32 = 0;
            let func = if use_ld16 {
                &self.ptq1_0_decode_ld16_dual_k40
            } else {
                &self.ptq1_0_decode_efl2_dual_k40
            };
            KernelArgs::new()
                .p(w_a)
                .p(w_b)
                .p(x_codes)
                .p(x_scales)
                .p(y_a)
                .p(y_b)
                .i(m as i32)
                .i(n_a as i32)
                .i(n_b as i32)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .u(z0)
                .launch(func, grid, (128, 1, 1), 0, stream)
        } else if use_nt8 {
            KernelArgs::new()
                .p(w_a)
                .p(w_b)
                .p(x_codes)
                .p(x_scales)
                .p(y_a)
                .p(y_b)
                .i(m as i32)
                .i(n_a as i32)
                .i(n_b as i32)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(
                    &self.ptq1_0_decode_dual_k40_nt8,
                    (((n_a + n_b) / 8) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                )
        } else {
            KernelArgs::new()
                .p(w_a)
                .p(w_b)
                .p(x_codes)
                .p(x_scales)
                .p(y_a)
                .p(y_b)
                .i(m as i32)
                .i(n_a as i32)
                .i(n_b as i32)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(&self.ptq1_0_decode_dual_k40, grid, (128, 1, 1), 0, stream)
        }
    }

    /// Triple-matrix `K=5120` `PTQ1_0` decode GEMV (`attn_q + attn_k + attn_v` in 1 launch!).
    #[allow(clippy::too_many_arguments)]
    pub fn ptq1_0_decode_triple_k40(
        &self,
        stream: &Stream,
        w_a: u64,
        w_b: u64,
        w_c: u64,
        x_codes: u64,
        x_scales: u64,
        y_a: u64,
        y_b: u64,
        y_c: u64,
        m: usize,
        n_a: usize,
        n_b: usize,
        n_c: usize,
        rep_sc_u32: i32,
        rep_ss_u32: i32,
        use_efl2: bool,
        use_ld16: bool,
        use_nt8: bool,
        use_lowb: bool,
    ) -> EResult<()> {
        debug_assert!((1..=8).contains(&m));
        debug_assert_eq!(n_a % 16, 0);
        debug_assert_eq!(n_b % 16, 0);
        debug_assert_eq!(n_c % 16, 0);
        let grid = (((n_a + n_b + n_c) / 16) as u32, 1, 1);
        if use_efl2 {
            let z0: u32 = 0;
            let func = if use_ld16 {
                &self.ptq1_0_decode_ld16_triple_k40
            } else {
                &self.ptq1_0_decode_efl2_triple_k40
            };
            KernelArgs::new()
                .p(w_a)
                .p(w_b)
                .p(w_c)
                .p(x_codes)
                .p(x_scales)
                .p(y_a)
                .p(y_b)
                .p(y_c)
                .i(m as i32)
                .i(n_a as i32)
                .i(n_b as i32)
                .i(n_c as i32)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .u(z0)
                .launch(func, grid, (128, 1, 1), 0, stream)
        } else if use_nt8 {
            KernelArgs::new()
                .p(w_a)
                .p(w_b)
                .p(w_c)
                .p(x_codes)
                .p(x_scales)
                .p(y_a)
                .p(y_b)
                .p(y_c)
                .i(m as i32)
                .i(n_a as i32)
                .i(n_b as i32)
                .i(n_c as i32)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(
                    &self.ptq1_0_decode_triple_k40_nt8,
                    (((n_a + n_b + n_c) / 8) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                )
        } else {
            let func = if use_lowb {
                &self.ptq1_0_decode_triple_k40_lowb
            } else {
                &self.ptq1_0_decode_triple_k40
            };
            KernelArgs::new()
                .p(w_a)
                .p(w_b)
                .p(w_c)
                .p(x_codes)
                .p(x_scales)
                .p(y_a)
                .p(y_b)
                .p(y_c)
                .i(m as i32)
                .i(n_a as i32)
                .i(n_b as i32)
                .i(n_c as i32)
                .i(rep_sc_u32)
                .i(rep_ss_u32)
                .launch(func, grid, (128, 1, 1), 0, stream)
        }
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

    /// Hardware TMA (`cp.async.bulk.tensor.2d`) + `setmaxnreg(24/72/208)` `PTQ1_0 -> OMMA.SF` Prefill GEMM.
    /// `use_v3 = true` runs the R2 persistent 48-CTA 4-stage `BK=256` arithmetic-unpack ping-pong `dw` kernel.
    /// `tma_mode`: `0` = v1, `1` = v3 (`128x128x256`), `2` = v4 (`256x64x128`, 2x less W decode ALU!).
    #[allow(clippy::too_many_arguments)]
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
        tma_mode: u8,
    ) -> EResult<()> {
        if tma_mode == 2
            && m >= 128
            && n.is_multiple_of(64)
            && k.is_multiple_of(512)
            && (w_ptq | x_codes | x_scales).is_multiple_of(16)
        {
            let mut tw = encode_tensor_map_2d_u8(
                w_ptq,
                n,
                (k / 128) * 28,
                64,
                112,
                CU_TENSOR_MAP_SWIZZLE_NONE,
            )?;
            let mut tx = encode_tensor_map_2d_u8(
                x_codes,
                m,
                k / 2,
                256,
                64,
                CU_TENSOR_MAP_SWIZZLE_64B,
            )?;
            let mut ts = encode_tensor_map_2d_u8(
                x_scales,
                m,
                k / 16,
                256,
                16,
                CU_TENSOR_MAP_SWIZZLE_NONE,
            )?;
            let mut dst = y_out;
            let mut m_i = m as i32;
            let mut n_i = n as i32;
            let mut k_i = k as i32;
            let mut fp_i = i32::from(out_f32);
            let mut params: [*mut c_void; 8] = [
                (&mut tw as *mut CUtensorMap).cast(),
                (&mut tx as *mut CUtensorMap).cast(),
                (&mut ts as *mut CUtensorMap).cast(),
                (&mut dst as *mut u64).cast(),
                (&mut m_i as *mut i32).cast(),
                (&mut n_i as *mut i32).cast(),
                (&mut k_i as *mut i32).cast(),
                (&mut fp_i as *mut i32).cast(),
            ];
            let grid_x = (ceil_div(m, 256) * (n / 64) as u32).min(48);
            self.ptq1_0_prefill_tma_v4.launch(
                (grid_x, 1, 1),
                (512, 1, 1),
                PTQ_PREFILL_TMA_V4_SMEM_BYTES,
                Some(stream),
                &mut params,
            )?;
            Ok(())
        } else if m >= 16
            && n.is_multiple_of(128)
            && k.is_multiple_of(512)
            && (w_ptq | x_codes | x_scales).is_multiple_of(16)
        {
            let mut tw = encode_tensor_map_2d_u8(
                w_ptq,
                n,
                (k / 128) * 28,
                128,
                112,
                CU_TENSOR_MAP_SWIZZLE_NONE,
            )?;
            let mut tx = encode_tensor_map_2d_u8(
                x_codes,
                m,
                k / 2,
                128,
                128,
                CU_TENSOR_MAP_SWIZZLE_128B,
            )?;
            let mut ts = encode_tensor_map_2d_u8(
                x_scales,
                m,
                k / 16,
                128,
                16,
                CU_TENSOR_MAP_SWIZZLE_NONE,
            )?;
            let mut dst = y_out;
            let mut m_i = m as i32;
            let mut n_i = n as i32;
            let mut k_i = k as i32;
            let mut fp_i = i32::from(out_f32);
            let mut params: [*mut c_void; 8] = [
                (&mut tw as *mut CUtensorMap).cast(),
                (&mut tx as *mut CUtensorMap).cast(),
                (&mut ts as *mut CUtensorMap).cast(),
                (&mut dst as *mut u64).cast(),
                (&mut m_i as *mut i32).cast(),
                (&mut n_i as *mut i32).cast(),
                (&mut k_i as *mut i32).cast(),
                (&mut fp_i as *mut i32).cast(),
            ];
            let m_tiles = ceil_div(m, 128);
            let n_tiles = (n / 128) as u32;
            if tma_mode >= 1 {
                let grid_x = (m_tiles * n_tiles).min(48);
                let (func, smem) = match tma_mode {
                    3 => (&self.ptq1_0_prefill_tma_v3_ue4m3, PTQ_PREFILL_TMA_V3_SMEM_BYTES),
                    4 => (&self.ptq1_0_prefill_tma_v3_ue4m3_lowb, PTQ_PREFILL_TMA_V3_LUT_SMEM_BYTES),
                    _ => (&self.ptq1_0_prefill_tma_v3, PTQ_PREFILL_TMA_V3_SMEM_BYTES),
                };
                func.launch(
                    (grid_x, 1, 1),
                    (512, 1, 1),
                    smem,
                    Some(stream),
                    &mut params,
                )?;
            } else {
                self.ptq1_0_prefill_tma.launch(
                    (m_tiles, n_tiles, 1),
                    (512, 1, 1),
                    PTQ_PREFILL_TMA_SMEM_BYTES,
                    Some(stream),
                    &mut params,
                )?;
            }
            Ok(())
        } else if m >= 64 && n.is_multiple_of(128) && k.is_multiple_of(256) {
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
                    &self.ptq1_0_prefill_ommasf_v2,
                    (ceil_div(m, 128), (n / 128) as u32, 1),
                    (512, 1, 1),
                    PTQ_PREFILL_V2_SMEM_BYTES,
                    stream,
                )
        } else {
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
    }

    /// Fused `gate_up + SwiGLU` TMA v3 prefill GEMM writing `E4M3` + per-16 `UE8M0` (eliminates `71.3 MB/L` DRAM R/W!).
    #[allow(clippy::too_many_arguments)]
    pub fn ptq1_0_prefill_tma_swiglu_fp8(
        &self,
        stream: &Stream,
        w_gate: u64,
        w_up: u64,
        x_codes: u64,
        x_scales: u64,
        out_e4m3: u64,
        out_sc16: u64,
        m: usize,
        f: usize,
        k: usize,
        pin_mid_l2: bool,
        use_v4: bool,
    ) -> EResult<()> {
        if use_v4 && m >= 128 && f.is_multiple_of(32) && k.is_multiple_of(512) {
            let mut twg = encode_tensor_map_2d_u8(
                w_gate,
                f,
                (k / 128) * 28,
                32,
                112,
                CU_TENSOR_MAP_SWIZZLE_NONE,
            )?;
            let mut twu = encode_tensor_map_2d_u8(
                w_up,
                f,
                (k / 128) * 28,
                32,
                112,
                CU_TENSOR_MAP_SWIZZLE_NONE,
            )?;
            let mut tx =
                encode_tensor_map_2d_u8(x_codes, m, k / 2, 256, 64, CU_TENSOR_MAP_SWIZZLE_64B)?;
            let mut ts =
                encode_tensor_map_2d_u8(x_scales, m, k / 16, 256, 16, CU_TENSOR_MAP_SWIZZLE_NONE)?;
            let mut dst_e = out_e4m3;
            let mut dst_s = out_sc16;
            let mut m_i = m as i32;
            let mut f_i = f as i32;
            let mut k_i = k as i32;
            let mut pin_i = i32::from(pin_mid_l2);
            let mut params: [*mut c_void; 10] = [
                (&mut twg as *mut CUtensorMap).cast(),
                (&mut twu as *mut CUtensorMap).cast(),
                (&mut tx as *mut CUtensorMap).cast(),
                (&mut ts as *mut CUtensorMap).cast(),
                (&mut dst_e as *mut u64).cast(),
                (&mut dst_s as *mut u64).cast(),
                (&mut m_i as *mut i32).cast(),
                (&mut f_i as *mut i32).cast(),
                (&mut k_i as *mut i32).cast(),
                (&mut pin_i as *mut i32).cast(),
            ];
            let grid_x = (ceil_div(m, 256) * (f / 32) as u32).min(48);
            self.ptq1_0_prefill_tma_swiglu_v4_fp8.launch(
                (grid_x, 1, 1),
                (512, 1, 1),
                PTQ_PREFILL_TMA_V4_SMEM_BYTES,
                Some(stream),
                &mut params,
            )?;
            return Ok(());
        }
        debug_assert!(f.is_multiple_of(64) && k.is_multiple_of(512));
        let mut twg = encode_tensor_map_2d_u8(
            w_gate,
            f,
            (k / 128) * 28,
            64,
            112,
            CU_TENSOR_MAP_SWIZZLE_NONE,
        )?;
        let mut twu = encode_tensor_map_2d_u8(
            w_up,
            f,
            (k / 128) * 28,
            64,
            112,
            CU_TENSOR_MAP_SWIZZLE_NONE,
        )?;
        let mut tx =
            encode_tensor_map_2d_u8(x_codes, m, k / 2, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B)?;
        let mut ts =
            encode_tensor_map_2d_u8(x_scales, m, k / 16, 128, 16, CU_TENSOR_MAP_SWIZZLE_NONE)?;
        let mut dst_e = out_e4m3;
        let mut dst_s = out_sc16;
        let mut m_i = m as i32;
        let mut f_i = f as i32;
        let mut k_i = k as i32;
        let mut pin_i = i32::from(pin_mid_l2);
        let mut params: [*mut c_void; 10] = [
            (&mut twg as *mut CUtensorMap).cast(),
            (&mut twu as *mut CUtensorMap).cast(),
            (&mut tx as *mut CUtensorMap).cast(),
            (&mut ts as *mut CUtensorMap).cast(),
            (&mut dst_e as *mut u64).cast(),
            (&mut dst_s as *mut u64).cast(),
            (&mut m_i as *mut i32).cast(),
            (&mut f_i as *mut i32).cast(),
            (&mut k_i as *mut i32).cast(),
            (&mut pin_i as *mut i32).cast(),
        ];
        let grid_x = (ceil_div(m, 128) * (f / 64) as u32).min(48);
        self.ptq1_0_prefill_tma_swiglu_fp8.launch(
            (grid_x, 1, 1),
            (512, 1, 1),
            PTQ_PREFILL_TMA_V3_SMEM_BYTES,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    /// Persistent 3-role 512-thread (`24/96/192`) `TMA v3 UE4M3` fused `gate_up + SwiGLU` FP8 GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn ptq1_0_prefill_tma_swiglu_v3_ue4m3_fp8(
        &self,
        stream: &Stream,
        w_gate: u64,
        w_up: u64,
        x_codes: u64,
        x_scales: u64,
        out_e4m3: u64,
        out_sc16: u64,
        m: usize,
        f: usize,
        k: usize,
        pin_mid_l2: bool,
        use_lowb: bool,
    ) -> EResult<()> {
        debug_assert!(f.is_multiple_of(64) && k.is_multiple_of(512));
        let mut twg = encode_tensor_map_2d_u8(w_gate, f, (k / 128) * 28, 64, 112, CU_TENSOR_MAP_SWIZZLE_NONE)?;
        let mut twu = encode_tensor_map_2d_u8(w_up, f, (k / 128) * 28, 64, 112, CU_TENSOR_MAP_SWIZZLE_NONE)?;
        let mut tx = encode_tensor_map_2d_u8(x_codes, m, k / 2, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B)?;
        let mut ts = encode_tensor_map_2d_u8(x_scales, m, k / 16, 128, 16, CU_TENSOR_MAP_SWIZZLE_NONE)?;
        let mut dst_e = out_e4m3;
        let mut dst_s = out_sc16;
        let mut m_i = m as i32;
        let mut f_i = f as i32;
        let mut k_i = k as i32;
        let mut pin_i = i32::from(pin_mid_l2);
        let mut params: [*mut c_void; 10] = [
            (&mut twg as *mut CUtensorMap).cast(),
            (&mut twu as *mut CUtensorMap).cast(),
            (&mut tx as *mut CUtensorMap).cast(),
            (&mut ts as *mut CUtensorMap).cast(),
            (&mut dst_e as *mut u64).cast(),
            (&mut dst_s as *mut u64).cast(),
            (&mut m_i as *mut i32).cast(),
            (&mut f_i as *mut i32).cast(),
            (&mut k_i as *mut i32).cast(),
            (&mut pin_i as *mut i32).cast(),
        ];
        let grid_x = (ceil_div(m, 128) * (f / 64) as u32).min(48);
        let (func, smem) = if use_lowb {
            (&self.ptq1_0_prefill_tma_swiglu_v3_ue4m3_lowb_fp8, PTQ_PREFILL_TMA_V3_LUT_SMEM_BYTES)
        } else {
            (&self.ptq1_0_prefill_tma_swiglu_v3_ue4m3_fp8, PTQ_PREFILL_TMA_V3_SMEM_BYTES)
        };
        func.launch(
            (grid_x, 1, 1),
            (512, 1, 1),
            smem,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    /// Fused `gate_up + SwiGLU` TMA v3 prefill GEMM writing `BF16`.
    #[allow(clippy::too_many_arguments)]
    pub fn ptq1_0_prefill_tma_swiglu_bf16(
        &self,
        stream: &Stream,
        w_gate: u64,
        w_up: u64,
        x_codes: u64,
        x_scales: u64,
        out_bf16: u64,
        m: usize,
        f: usize,
        k: usize,
        pin_mid_l2: bool,
        use_v4: bool,
    ) -> EResult<()> {
        if use_v4 && m >= 128 && f.is_multiple_of(32) && k.is_multiple_of(512) {
            let mut twg = encode_tensor_map_2d_u8(
                w_gate,
                f,
                (k / 128) * 28,
                32,
                112,
                CU_TENSOR_MAP_SWIZZLE_NONE,
            )?;
            let mut twu = encode_tensor_map_2d_u8(
                w_up,
                f,
                (k / 128) * 28,
                32,
                112,
                CU_TENSOR_MAP_SWIZZLE_NONE,
            )?;
            let mut tx =
                encode_tensor_map_2d_u8(x_codes, m, k / 2, 256, 64, CU_TENSOR_MAP_SWIZZLE_64B)?;
            let mut ts =
                encode_tensor_map_2d_u8(x_scales, m, k / 16, 256, 16, CU_TENSOR_MAP_SWIZZLE_NONE)?;
            let mut dst = out_bf16;
            let mut m_i = m as i32;
            let mut f_i = f as i32;
            let mut k_i = k as i32;
            let mut pin_i = i32::from(pin_mid_l2);
            let mut params: [*mut c_void; 9] = [
                (&mut twg as *mut CUtensorMap).cast(),
                (&mut twu as *mut CUtensorMap).cast(),
                (&mut tx as *mut CUtensorMap).cast(),
                (&mut ts as *mut CUtensorMap).cast(),
                (&mut dst as *mut u64).cast(),
                (&mut m_i as *mut i32).cast(),
                (&mut f_i as *mut i32).cast(),
                (&mut k_i as *mut i32).cast(),
                (&mut pin_i as *mut i32).cast(),
            ];
            let grid_x = (ceil_div(m, 256) * (f / 32) as u32).min(48);
            self.ptq1_0_prefill_tma_swiglu_v4_bf16.launch(
                (grid_x, 1, 1),
                (512, 1, 1),
                PTQ_PREFILL_TMA_V4_SMEM_BYTES,
                Some(stream),
                &mut params,
            )?;
            return Ok(());
        }
        debug_assert!(f.is_multiple_of(64) && k.is_multiple_of(512));
        let mut twg = encode_tensor_map_2d_u8(
            w_gate,
            f,
            (k / 128) * 28,
            64,
            112,
            CU_TENSOR_MAP_SWIZZLE_NONE,
        )?;
        let mut twu = encode_tensor_map_2d_u8(
            w_up,
            f,
            (k / 128) * 28,
            64,
            112,
            CU_TENSOR_MAP_SWIZZLE_NONE,
        )?;
        let mut tx =
            encode_tensor_map_2d_u8(x_codes, m, k / 2, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B)?;
        let mut ts =
            encode_tensor_map_2d_u8(x_scales, m, k / 16, 128, 16, CU_TENSOR_MAP_SWIZZLE_NONE)?;
        let mut dst = out_bf16;
        let mut m_i = m as i32;
        let mut f_i = f as i32;
        let mut k_i = k as i32;
        let mut pin_i = i32::from(pin_mid_l2);
        let mut params: [*mut c_void; 9] = [
            (&mut twg as *mut CUtensorMap).cast(),
            (&mut twu as *mut CUtensorMap).cast(),
            (&mut tx as *mut CUtensorMap).cast(),
            (&mut ts as *mut CUtensorMap).cast(),
            (&mut dst as *mut u64).cast(),
            (&mut m_i as *mut i32).cast(),
            (&mut f_i as *mut i32).cast(),
            (&mut k_i as *mut i32).cast(),
            (&mut pin_i as *mut i32).cast(),
        ];
        let grid_x = (ceil_div(m, 128) * (f / 64) as u32).min(48);
        self.ptq1_0_prefill_tma_swiglu_bf16.launch(
            (grid_x, 1, 1),
            (512, 1, 1),
            PTQ_PREFILL_TMA_V3_SMEM_BYTES,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    /// Warp-specialized 384t (`48/224` reg split) 4-stage `SWIZZLE_128B` `TMA v5` `PTQ1_0 -> OMMA.SF` GEMM.
    /// `use_ue4m3=true` folds `d_w * 256` directly into `OMMA.SF` `sb` (`0` FFMAs, `574 TF` ceiling!).
    #[allow(clippy::too_many_arguments)]
    pub fn ptq1_0_prefill_tma_v5(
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
        use_ue4m3: bool,
    ) -> EResult<()> {
        debug_assert!(n.is_multiple_of(128) && k.is_multiple_of(512));
        let mut tw = encode_tensor_map_2d_u8(
            w_ptq,
            n,
            (k / 128) * 28,
            128,
            112,
            CU_TENSOR_MAP_SWIZZLE_NONE,
        )?;
        let mut tx =
            encode_tensor_map_2d_u8(x_codes, m, k / 2, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B)?;
        let mut xs_p = x_scales;
        let mut dst = y_out;
        let mut m_i = m as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut fp_i = i32::from(out_f32);
        let mut params: [*mut c_void; 8] = [
            (&mut tw as *mut CUtensorMap).cast(),
            (&mut tx as *mut CUtensorMap).cast(),
            (&mut xs_p as *mut u64).cast(),
            (&mut dst as *mut u64).cast(),
            (&mut m_i as *mut i32).cast(),
            (&mut n_i as *mut i32).cast(),
            (&mut k_i as *mut i32).cast(),
            (&mut fp_i as *mut i32).cast(),
        ];
        let grid_x = (ceil_div(m, 128) * (n / 128) as u32).min(48);
        let func = if use_ue4m3 {
            &self.ptq1_0_prefill_tma_v5_ue4m3
        } else {
            &self.ptq1_0_prefill_tma_v5_exact
        };
        func.launch(
            (grid_x, 1, 1),
            (384, 1, 1),
            PTQ_PREFILL_TMA_V5_SMEM_BYTES,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    /// Warp-specialized 384t (`48/224`) fused `gate_up + SwiGLU` `TMA v5` FP8 prefill GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn ptq1_0_prefill_tma_swiglu_v5_fp8(
        &self,
        stream: &Stream,
        w_gate: u64,
        w_up: u64,
        x_codes: u64,
        x_scales: u64,
        out_e4m3: u64,
        out_sc16: u64,
        m: usize,
        f: usize,
        k: usize,
        pin_mid_l2: bool,
        use_ue4m3: bool,
    ) -> EResult<()> {
        debug_assert!(f.is_multiple_of(64) && k.is_multiple_of(512));
        let mut twg = encode_tensor_map_2d_u8(
            w_gate,
            f,
            (k / 128) * 28,
            64,
            112,
            CU_TENSOR_MAP_SWIZZLE_NONE,
        )?;
        let mut twu = encode_tensor_map_2d_u8(
            w_up,
            f,
            (k / 128) * 28,
            64,
            112,
            CU_TENSOR_MAP_SWIZZLE_NONE,
        )?;
        let mut tx =
            encode_tensor_map_2d_u8(x_codes, m, k / 2, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B)?;
        let mut xs_p = x_scales;
        let mut dst_e = out_e4m3;
        let mut dst_s = out_sc16;
        let mut m_i = m as i32;
        let mut f_i = f as i32;
        let mut k_i = k as i32;
        let mut pin_i = i32::from(pin_mid_l2);
        let mut params: [*mut c_void; 10] = [
            (&mut twg as *mut CUtensorMap).cast(),
            (&mut twu as *mut CUtensorMap).cast(),
            (&mut tx as *mut CUtensorMap).cast(),
            (&mut xs_p as *mut u64).cast(),
            (&mut dst_e as *mut u64).cast(),
            (&mut dst_s as *mut u64).cast(),
            (&mut m_i as *mut i32).cast(),
            (&mut f_i as *mut i32).cast(),
            (&mut k_i as *mut i32).cast(),
            (&mut pin_i as *mut i32).cast(),
        ];
        let grid_x = (ceil_div(m, 128) * (f / 64) as u32).min(48);
        let func = if use_ue4m3 {
            &self.ptq1_0_prefill_tma_swiglu_v5_ue4m3_fp8
        } else {
            &self.ptq1_0_prefill_tma_swiglu_v5_exact_fp8
        };
        func.launch(
            (grid_x, 1, 1),
            (384, 1, 1),
            PTQ_PREFILL_TMA_V5_SMEM_BYTES,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    /// Vectorized `dp4a.u32.s32` `Q4_0` decode GEMV (`m in 1..=6`, MTP `blk.64.*`).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_0_gemv_q8(
        &self,
        stream: &Stream,
        w_q4: u64,
        x_q8: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
        use_st3: bool,
    ) -> EResult<()> {
        if !(1..=6).contains(&m) {
            return Err(format!("q4_0_gemv_q8 supports m in 1..=6, got {m}").into());
        }
        let func = if use_st3 && m <= 4 && k.is_multiple_of(256) {
            &self.q4_0_gemv_st3[m - 1]
        } else {
            &self.q4_0_gemv[m - 1]
        };
        KernelArgs::new()
            .p(w_q4)
            .p(x_q8)
            .p(y_bf16)
            .i(n as i32)
            .i(k as i32)
            .launch(func, (ceil_div(n, 16), 1, 1), (128, 1, 1), 0, stream)
    }

    /// Double-buffered / v1..v4 Unit-Scale `QMMA.SF` FP8 `Q4_0` prefill GEMM (MTP `blk.64.*`).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_0_prefill_qmmasf(
        &self,
        stream: &Stream,
        w_q4: u64,
        x_e4m3: u64,
        x_ue8m0: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
        use_v2: bool,
        use_v3: bool,
        use_v4: bool,
    ) -> EResult<()> {
        debug_assert_eq!(k % 128, 0);
        if use_v4 && m >= 64 && n.is_multiple_of(64) && k.is_multiple_of(64) {
            return KernelArgs::new()
                .p(w_q4)
                .p(x_e4m3)
                .p(x_ue8m0)
                .p(y_bf16)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .launch(
                    &self.q4_0_prefill_qmmasf_v4,
                    (ceil_div(n, 64), ceil_div(m, 128), 1),
                    (256, 1, 1),
                    0,
                    stream,
                );
        }
        if use_v3 && m >= 128 && n >= 128 && n.is_multiple_of(128) && k.is_multiple_of(64) {
            return KernelArgs::new()
                .p(w_q4)
                .p(x_e4m3)
                .p(x_ue8m0)
                .p(y_bf16)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .launch(
                    &self.q4_0_prefill_qmmasf_v3,
                    (ceil_div(n, 128), ceil_div(m, 128), 1),
                    (256, 1, 1),
                    0,
                    stream,
                );
        }
        let func = if use_v2 {
            &self.q4_0_prefill_qmmasf_v2
        } else {
            &self.q4_0_prefill_qmmasf
        };
        KernelArgs::new()
            .p(w_q4)
            .p(x_e4m3)
            .p(x_ue8m0)
            .p(y_bf16)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .launch(func, (ceil_div(n, 64), ceil_div(m, 64), 1), (256, 1, 1), 0, stream)
    }

    /// Two-step `Q4_0 -> MXFP8` + `128x128x64` 2-stage `cp.async` `QMMA.SF` GEMM (`1.87x` faster than `q4_v1`!).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_0_prefill_mxfp8(
        &self,
        stream: &Stream,
        w_q4: u64,
        w_e4m3: u64,
        w_ue8m0: u64,
        x_e4m3: u64,
        x_ue8m0: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        debug_assert_eq!(k % 1024, 0);
        KernelArgs::new()
            .p(w_q4)
            .p(w_e4m3)
            .p(w_ue8m0)
            .i(n as i32)
            .i(k as i32)
            .launch(
                &self.q4_0_to_mxfp8,
                ((k / 1024) as u32, ceil_div(n, 8), 1),
                (256, 1, 1),
                0,
                stream,
            )?;
        KernelArgs::new()
            .p(w_e4m3)
            .p(w_ue8m0)
            .p(x_e4m3)
            .p(x_ue8m0)
            .p(y_bf16)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .launch(
                &self.mxfp8_gemm_qmmasf_128x128,
                (ceil_div(m, 128), ceil_div(n, 128), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    /// Tiled BF16 Tensor Core MMA `Q4_0` prefill GEMM (`64 N x 64 M`, small-M fallback `7..31`).
    #[allow(clippy::too_many_arguments)]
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

    /// Dual F32 linear projection (`ssm_alpha` + `ssm_beta` in 1 launch):
    /// - `M <= 8`: 256-bit `L2::evict_first` streaming decode (~600 GB/s)
    /// - `M >= 16, N == 48`: single-pass BF16 `m16n8k16` TC (or TF32 TC fallback)
    #[allow(clippy::too_many_arguments)]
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
        use_bf16tc: bool,
    ) -> EResult<()> {
        if m <= 8 && k.is_multiple_of(8) {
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
                    &self.f32_linear_dual_decode,
                    (n as u32, 2, 1),
                    (256, 1, 1),
                    0,
                    stream,
                )
        } else if m >= 16 && n == 48 && k.is_multiple_of(64) && use_bf16tc {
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
                    &self.f32_linear_dual_prefill_bf16tc,
                    (ceil_div(m, 32), 1, 1),
                    (192, 1, 1),
                    0,
                    stream,
                )
        } else if m >= 16 && n == 48 && k.is_multiple_of(64) {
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
                    &self.f32_linear_dual_prefill_tc,
                    (ceil_div(m, 64), 2, 3),
                    (128, 1, 1),
                    0,
                    stream,
                )
        } else {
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
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_f32w(
        &self,
        stream: &Stream,
        x: u64,
        sub_in: u64,
        w_f32: u64,
        out: u64,
        m: usize,
        d: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(sub_in)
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

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_silu(
        &self,
        stream: &Stream,
        qkv_in: u64,
        weight_f32: u64,
        conv_ring: u64,
        slot_ptr: u64,
        out_bf16: u64,
        t_rows: usize,
        conv_dim: usize,
        save_snaps: bool,
        ring_slots: usize,
        ring_stride_elems: u64,
    ) -> EResult<()> {
        if t_rows > 16 && !save_snaps && conv_dim.is_multiple_of(512) {
            let cx = (conv_dim / 512) as u32;
            KernelArgs::new()
                .p(qkv_in)
                .p(weight_f32)
                .p(conv_ring)
                .p(slot_ptr)
                .p(out_bf16)
                .i(t_rows as i32)
                .i(conv_dim as i32)
                .p(ring_stride_elems)
                .launch(
                    &self.gdn_conv1d_silu_prefill,
                    (cx, ceil_div(t_rows, 16), 1),
                    (128, 1, 1),
                    0,
                    stream,
                )?;
            KernelArgs::new()
                .p(qkv_in)
                .p(conv_ring)
                .p(slot_ptr)
                .i(t_rows as i32)
                .i(conv_dim as i32)
                .p(ring_stride_elems)
                .launch(&self.gdn_conv1d_update_state, (cx, 1, 1), (128, 1, 1), 0, stream)
        } else {
            KernelArgs::new()
                .p(qkv_in)
                .p(weight_f32)
                .p(conv_ring)
                .p(slot_ptr)
                .p(out_bf16)
                .i(t_rows as i32)
                .i(conv_dim as i32)
                .i(i32::from(save_snaps))
                .i(ring_slots as i32)
                .p(ring_stride_elems)
                .launch(
                    &self.gdn_conv1d_silu,
                    (ceil_div(conv_dim, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_prep_qkd(
        &self,
        stream: &Stream,
        qkv_conv: u64,
        alpha_in: u64,
        beta_in: u64,
        ssm_a: u64,
        dt_bias: u64,
        qk_norm: u64,
        log_decay_out: u64,
        decay_out: u64,
        beta_out: u64,
        t_rows: usize,
        use_fast: bool,
        wy_only: bool,
    ) -> EResult<()> {
        if use_fast {
            KernelArgs::new()
                .p(qkv_conv)
                .p(alpha_in)
                .p(beta_in)
                .p(ssm_a)
                .p(dt_bias)
                .p(qk_norm)
                .p(log_decay_out)
                .p(decay_out)
                .p(beta_out)
                .i(t_rows as i32)
                .i(i32::from(wy_only))
                .launch(
                    &self.gdn_prep_qkd_fast,
                    (ceil_div(t_rows, 8), 5, 1),
                    (256, 1, 1),
                    0,
                    stream,
                )
        } else {
            KernelArgs::new()
                .p(qkv_conv)
                .p(alpha_in)
                .p(beta_in)
                .p(ssm_a)
                .p(dt_bias)
                .p(qk_norm)
                .p(log_decay_out)
                .p(decay_out)
                .p(beta_out)
                .launch(&self.gdn_prep_qkd, (33, t_rows as u32, 1), (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence(
        &self,
        stream: &Stream,
        qkv_conv: u64,
        qk_norm: u64,
        decay_in: u64,
        beta_in: u64,
        state_ring: u64,
        slot_ptr: u64,
        out_bf16: u64,
        t_rows: usize,
        save_snaps: bool,
        ring_slots: usize,
        ring_stride_elems: u64,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv_conv)
            .p(qk_norm)
            .p(decay_in)
            .p(beta_in)
            .p(state_ring)
            .p(slot_ptr)
            .p(out_bf16)
            .i(t_rows as i32)
            .i(i32::from(save_snaps))
            .i(ring_slots as i32)
            .p(ring_stride_elems)
            .launch(&self.gdn_recurrence, (48, 8, 1), (128, 1, 1), 0, stream)
    }

    /// 1-CTA-per-head fused GDN decode (`prep_qkd` + single-pass algebraic `uo + cc*delta` + L2 pin / `evict_first`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_fused_decode(
        &self,
        stream: &Stream,
        qkv_conv: u64,
        alpha_in: u64,
        beta_in: u64,
        ssm_a: u64,
        dt_bias: u64,
        state_ring: u64,
        slot_ptr: u64,
        out_bf16: u64,
        t_rows: usize,
        save_snaps: bool,
        ring_slots: usize,
        ring_stride_elems: u64,
        pin_l2: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv_conv)
            .p(alpha_in)
            .p(beta_in)
            .p(ssm_a)
            .p(dt_bias)
            .p(state_ring)
            .p(slot_ptr)
            .p(out_bf16)
            .i(t_rows as i32)
            .i(i32::from(save_snaps))
            .i(ring_slots as i32)
            .p(ring_stride_elems)
            .i(i32::from(pin_l2))
            .launch(&self.gdn_fused_decode, (48, 1, 1), (256, 1, 1), 0, stream)
    }

    /// Mega fused GDN decode (`alpha+beta` + `conv1d+silu` + `prep_qkd` + single-pass algebraic `S` + `silu_norm`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_mega_decode(
        &self,
        stream: &Stream,
        x_norm: u64,
        w_alpha: u64,
        w_beta: u64,
        qkv_raw: u64,
        conv_w: u64,
        conv_ring: u64,
        ssm_a: u64,
        dt_bias: u64,
        ssm_norm_w: u64,
        z_gate: u64,
        state_ring: u64,
        slot_ptr: u64,
        o_gated_out: u64,
        t_rows: usize,
        save_snaps: bool,
        ring_slots: usize,
        conv_stride_elems: u64,
        ssm_stride_elems: u64,
        pin_l2: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x_norm)
            .p(w_alpha)
            .p(w_beta)
            .p(qkv_raw)
            .p(conv_w)
            .p(conv_ring)
            .p(ssm_a)
            .p(dt_bias)
            .p(ssm_norm_w)
            .p(z_gate)
            .p(state_ring)
            .p(slot_ptr)
            .p(o_gated_out)
            .i(t_rows as i32)
            .i(i32::from(save_snaps))
            .i(ring_slots as i32)
            .p(conv_stride_elems)
            .p(ssm_stride_elems)
            .i(i32::from(pin_l2))
            .launch(&self.gdn_mega_decode, (48, 1, 1), (256, 1, 1), 0, stream)
    }

    /// 512-thread 2-pass register-double-buffered GDN decode (hoisted L2 policy + `L1::no_allocate` stores).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_fused_v2_decode(
        &self,
        stream: &Stream,
        qkv_conv: u64,
        alpha_in: u64,
        beta_in: u64,
        ssm_a: u64,
        dt_bias: u64,
        state_ring: u64,
        slot_ptr: u64,
        out_bf16: u64,
        t_rows: usize,
        save_snaps: bool,
        ring_slots: usize,
        ring_stride_elems: u64,
        pin_l2: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv_conv)
            .p(alpha_in)
            .p(beta_in)
            .p(ssm_a)
            .p(dt_bias)
            .p(state_ring)
            .p(slot_ptr)
            .p(out_bf16)
            .i(t_rows as i32)
            .i(i32::from(save_snaps))
            .i(ring_slots as i32)
            .p(ring_stride_elems)
            .i(i32::from(pin_l2))
            .launch(&self.gdn_fused_v2_decode, (48, 1, 1), (512, 1, 1), 0, stream)
    }

    /// 512-thread exact-parity mega-fused GDN decode v2 (`8`-warp `alpha/beta` + `silu_f32` + BF16 RT + 2-pass `S`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_mega_v2_decode(
        &self,
        stream: &Stream,
        x_norm: u64,
        w_alpha: u64,
        w_beta: u64,
        qkv_raw: u64,
        conv_w: u64,
        conv_ring: u64,
        ssm_a: u64,
        dt_bias: u64,
        ssm_norm_w: u64,
        z_gate: u64,
        state_ring: u64,
        slot_ptr: u64,
        o_gated_out: u64,
        t_rows: usize,
        save_snaps: bool,
        ring_slots: usize,
        conv_stride_elems: u64,
        ssm_stride_elems: u64,
        pin_l2: bool,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x_norm)
            .p(w_alpha)
            .p(w_beta)
            .p(qkv_raw)
            .p(conv_w)
            .p(conv_ring)
            .p(ssm_a)
            .p(dt_bias)
            .p(ssm_norm_w)
            .p(z_gate)
            .p(state_ring)
            .p(slot_ptr)
            .p(o_gated_out)
            .i(t_rows as i32)
            .i(i32::from(save_snaps))
            .i(ring_slots as i32)
            .p(conv_stride_elems)
            .p(ssm_stride_elems)
            .i(i32::from(pin_l2))
            .f(eps)
            .launch(&self.gdn_mega_v2_decode, (48, 1, 1), (512, 1, 1), 0, stream)
    }

    /// Single-launch fused Chunkwise Parallel WY GDN prefill (`48` CTAs x `384` threads, `0` workspace).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_wy_prefill(
        &self,
        stream: &Stream,
        qkv_conv: u64,
        qk_norm: u64,
        log_decay: u64,
        beta_in: u64,
        state_ring: u64,
        slot_ptr: u64,
        out_bf16: u64,
        t_rows: usize,
        ring_stride_elems: u64,
        pin_l2: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv_conv)
            .p(qk_norm)
            .p(log_decay)
            .p(beta_in)
            .p(state_ring)
            .p(slot_ptr)
            .p(out_bf16)
            .i(t_rows as i32)
            .p(ring_stride_elems)
            .i(i32::from(pin_l2))
            .launch(&self.gdn_wy_prefill, (48, 1, 1), (384, 1, 1), 0, stream)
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
                (128, 1, 1),
                0,
                stream,
            )
    }

    /// Single-launch split-KV FlashDecoding with self-resetting last-finisher deterministic merge.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_single_d256(
        &self,
        stream: &Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        qg: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        done_cnt: u64,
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
            .p(qg)
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(done_cnt)
            .p(out_bf16)
            .p(pos_ptr)
            .i(start_pos as i32)
            .i(num_splits as i32)
            .launch(
                &self.gqa_decode_single_d256,
                (num_splits as u32, 4, rows as u32),
                (192, 1, 1),
                0,
                stream,
            )
    }

    /// Persistent single-launch decode megakernel (`Grid=(48,1,1), Block=(256,1,1)`).
    pub fn decode_megakernel(&self, stream: &Stream, work_ptr: u64) -> EResult<()> {
        static DIRECT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_direct = *DIRECT.get_or_init(|| {
            matches!(
                std::env::var("NEMOCHONK_DIRECT_LAUNCH").as_deref(),
                Ok("1" | "true" | "TRUE" | "yes" | "on")
            )
        });
        if use_direct {
            let mut ptr = work_ptr;
            self.decode_megakernel
                .launch_packed_buf((48, 1, 1), (256, 1, 1), 0, Some(stream), &mut ptr)?;
            Ok(())
        } else {
            KernelArgs::new()
                .p(work_ptr)
                .launch(&self.decode_megakernel, (48, 1, 1), (256, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_prep_kv_store_e4m7_d256(
        &self,
        stream: &Stream,
        qg: u64,
        k_in: u64,
        v_in: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        q_out: u64,
        k_e4m7: u64,
        v_e4m7: u64,
        k_exp: u64,
        v_exp: u64,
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
            .p(k_e4m7)
            .p(v_e4m7)
            .p(k_exp)
            .p(v_exp)
            .p(pos_ptr)
            .i(start_pos as i32)
            .f(eps)
            .f(rope_theta)
            .launch(
                &self.qk_prep_kv_store_e4m7_d256,
                (28, rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_split_merge_e4m7_d256(
        &self,
        stream: &Stream,
        q: u64,
        k_e4m7: u64,
        v_e4m7: u64,
        k_exp: u64,
        v_exp: u64,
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
            .p(k_e4m7)
            .p(v_e4m7)
            .p(k_exp)
            .p(v_exp)
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(pos_ptr)
            .i(start_pos as i32)
            .i(num_splits as i32)
            .launch(
                &self.gqa_decode_split_e4m7_d256,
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
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_single_e4m7_d256(
        &self,
        stream: &Stream,
        q: u64,
        k_e4m7: u64,
        v_e4m7: u64,
        k_exp: u64,
        v_exp: u64,
        qg: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        done_cnt: u64,
        out_bf16: u64,
        rows: usize,
        pos_ptr: u64,
        start_pos: usize,
        num_splits: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q)
            .p(k_e4m7)
            .p(v_e4m7)
            .p(k_exp)
            .p(v_exp)
            .p(qg)
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(done_cnt)
            .p(out_bf16)
            .p(pos_ptr)
            .i(start_pos as i32)
            .i(num_splits as i32)
            .launch(
                &self.gqa_decode_single_e4m7_d256,
                (num_splits as u32, 4, rows as u32),
                (192, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_prefill_e4m7_d256(
        &self,
        stream: &Stream,
        q: u64,
        k_e4m7: u64,
        v_e4m7: u64,
        k_exp: u64,
        v_exp: u64,
        qg: u64,
        kv_ws: u64,
        out_bf16: u64,
        rows: usize,
        start_pos: usize,
        max_tiles_per_head: usize,
        attn_mode: u8,
    ) -> EResult<()> {
        let total_kv = start_pos + rows;
        let max_kv = max_tiles_per_head * 64;
        if attn_mode == 2
            && rows >= 32
            && kv_ws != 0
            && total_kv <= max_kv
            && kv_ws.is_multiple_of(16)
        {
            KernelArgs::new()
                .p(k_e4m7)
                .p(v_e4m7)
                .p(k_exp)
                .p(v_exp)
                .p(kv_ws)
                .i(total_kv as i32)
                .i(max_kv as i32)
                .launch(
                    &self.gqa_pack_fa4_fp8_e4m7,
                    (ceil_div(total_kv, 64), 4, 1),
                    (256, 1, 1),
                    0,
                    stream,
                )?;
            let plane_bytes = (8 * max_kv * 128) as u64;
            let k_fp8 = kv_ws;
            let v_fp8 = kv_ws + plane_bytes;
            let k_scale = kv_ws + 2 * plane_bytes;
            let v_scale = k_scale + (4 * max_kv * 4) as u64;
            let mut k_map = encode_tensor_map_2d_u8(
                k_fp8,
                8 * max_kv,
                128,
                64,
                128,
                CU_TENSOR_MAP_SWIZZLE_128B,
            )?;
            let mut v_map = encode_tensor_map_2d_u8(
                v_fp8,
                8 * max_kv,
                128,
                64,
                128,
                CU_TENSOR_MAP_SWIZZLE_128B,
            )?;
            let mut q_p = q;
            let mut ks_p = k_scale;
            let mut vs_p = v_scale;
            let mut g_p = qg;
            let mut o_p = out_bf16;
            let mut m_i = rows as i32;
            let mut pos_i = start_pos as i32;
            let mut mkv_i = max_kv as i32;
            let mut params: [*mut c_void; 10] = [
                (&mut q_p as *mut u64).cast(),
                (&mut k_map as *mut CUtensorMap).cast(),
                (&mut v_map as *mut CUtensorMap).cast(),
                (&mut ks_p as *mut u64).cast(),
                (&mut vs_p as *mut u64).cast(),
                (&mut g_p as *mut u64).cast(),
                (&mut o_p as *mut u64).cast(),
                (&mut m_i as *mut i32).cast(),
                (&mut pos_i as *mut i32).cast(),
                (&mut mkv_i as *mut i32).cast(),
            ];
            let grid_x = ceil_div(rows, 128) * 24;
            self.gqa_prefill_fa4_w16_tma_d256.launch(
                (grid_x, 1, 1),
                (384, 1, 1),
                GQA_FA4_SMEM_BYTES,
                Some(stream),
                &mut params,
            )?;
            return Ok(());
        }
        // Zero-extra-VRAM fused e4m7 prefill fallback for any context length (incl. >16,384).
        KernelArgs::new()
            .p(q)
            .p(k_e4m7)
            .p(v_e4m7)
            .p(k_exp)
            .p(v_exp)
            .p(qg)
            .p(out_bf16)
            .i(rows as i32)
            .i(start_pos as i32)
            .launch(
                &self.gqa_prefill_e4m7_d256,
                (rows as u32, 4, 1),
                (192, 1, 1),
                0,
                stream,
            )
    }

    pub fn e4m7_to_bf16_d256(
        &self,
        stream: &Stream,
        src_e4m7: u64,
        src_exp: u64,
        dst_bf16: u64,
        len: usize,
    ) -> EResult<()> {
        if len == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(src_e4m7)
            .p(src_exp)
            .p(dst_bf16)
            .i(len as i32)
            .launch(
                &self.e4m7_to_bf16_d256,
                (len as u32, 4, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    pub fn e4m7_to_kvc_tiles(
        &self,
        stream: &Stream,
        k_e4m7: u64,
        v_e4m7: u64,
        out_tiles: u64,
        block_start: usize,
        n_blocks: usize,
    ) -> EResult<()> {
        if n_blocks == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(k_e4m7)
            .p(v_e4m7)
            .p(out_tiles)
            .i(block_start as i32)
            .i(n_blocks as i32)
            .launch(
                &self.e4m7_to_kvc_tiles,
                ((n_blocks * 16) as u32, 1, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    pub fn kvc_tiles_to_e4m7(
        &self,
        stream: &Stream,
        in_tiles: u64,
        k_e4m7: u64,
        v_e4m7: u64,
        block_start: usize,
        n_blocks: usize,
    ) -> EResult<()> {
        if n_blocks == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(in_tiles)
            .p(k_e4m7)
            .p(v_e4m7)
            .i(block_start as i32)
            .i(n_blocks as i32)
            .launch(
                &self.kvc_tiles_to_e4m7,
                ((n_blocks * 16) as u32, 1, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    /// INT8 `IMMA`, legacy FP8 `QMMA`, or `FA4 W16 2D-TMA QMMA.SF` FlashAttention-2 Prefill (`D = 256`, `24 Q / 4 KV`).
    /// `attn_mode`: `0` = IMMA (R2 default), `1` = old `fp8_fa2`, `2` = `fa4_w16_tma_d256` (`3`-stage TMA).
    /// Falls back safely to BF16 FA2 when `kv_ws == 0 || start_pos + rows > max_tiles_per_head * 64`.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_prefill_d256(
        &self,
        stream: &Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        qg: u64,
        kv_ws: u64,
        out_bf16: u64,
        rows: usize,
        start_pos: usize,
        max_tiles_per_head: usize,
        attn_mode: u8,
    ) -> EResult<()> {
        let total_kv = start_pos + rows;
        let max_kv = max_tiles_per_head * 64;
        if attn_mode == 2
            && rows >= 32
            && kv_ws != 0
            && total_kv <= max_kv
            && kv_ws.is_multiple_of(16)
        {
            KernelArgs::new()
                .p(k_cache)
                .p(v_cache)
                .p(kv_ws)
                .i(total_kv as i32)
                .i(max_kv as i32)
                .launch(
                    &self.gqa_pack_fa4_fp8,
                    (ceil_div(total_kv, 64), 4, 1),
                    (256, 1, 1),
                    0,
                    stream,
                )?;
            let plane_bytes = (8 * max_kv * 128) as u64;
            let k_fp8 = kv_ws;
            let v_fp8 = kv_ws + plane_bytes;
            let k_scale = kv_ws + 2 * plane_bytes;
            let v_scale = k_scale + (4 * max_kv * 4) as u64;
            let mut k_map = encode_tensor_map_2d_u8(
                k_fp8,
                8 * max_kv,
                128,
                64,
                128,
                CU_TENSOR_MAP_SWIZZLE_128B,
            )?;
            let mut v_map = encode_tensor_map_2d_u8(
                v_fp8,
                8 * max_kv,
                128,
                64,
                128,
                CU_TENSOR_MAP_SWIZZLE_128B,
            )?;
            let mut q_p = q;
            let mut ks_p = k_scale;
            let mut vs_p = v_scale;
            let mut g_p = qg;
            let mut o_p = out_bf16;
            let mut m_i = rows as i32;
            let mut pos_i = start_pos as i32;
            let mut mkv_i = max_kv as i32;
            let mut params: [*mut c_void; 10] = [
                (&mut q_p as *mut u64).cast(),
                (&mut k_map as *mut CUtensorMap).cast(),
                (&mut v_map as *mut CUtensorMap).cast(),
                (&mut ks_p as *mut u64).cast(),
                (&mut vs_p as *mut u64).cast(),
                (&mut g_p as *mut u64).cast(),
                (&mut o_p as *mut u64).cast(),
                (&mut m_i as *mut i32).cast(),
                (&mut pos_i as *mut i32).cast(),
                (&mut mkv_i as *mut i32).cast(),
            ];
            let grid_x = ceil_div(rows, 128) * 24;
            self.gqa_prefill_fa4_w16_tma_d256.launch(
                (grid_x, 1, 1),
                (384, 1, 1),
                GQA_FA4_SMEM_BYTES,
                Some(stream),
                &mut params,
            )?;
            return Ok(());
        }
        let use_fp8_qmma = attn_mode == 1;
        if rows >= 32 && kv_ws != 0 && total_kv <= max_kv {
            let pack_fn = if use_fp8_qmma {
                &self.gqa_pack_fp8
            } else {
                &self.gqa_pack_int8
            };
            let core_fn = if use_fp8_qmma {
                &self.gqa_prefill_qmma_fp8_d256
            } else {
                &self.gqa_prefill_imma_d256
            };
            KernelArgs::new()
                .p(k_cache)
                .p(v_cache)
                .p(kv_ws)
                .i(total_kv as i32)
                .i(max_tiles_per_head as i32)
                .launch(
                    pack_fn,
                    (ceil_div(total_kv, 64), 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                )?;
            let grid_x = ceil_div(rows, 128) * 24;
            KernelArgs::new()
                .p(q)
                .p(k_cache)
                .p(v_cache)
                .p(qg)
                .p(kv_ws)
                .p(out_bf16)
                .i(rows as i32)
                .i(start_pos as i32)
                .i(max_tiles_per_head as i32)
                .launch(
                    core_fn,
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    GQA_IMMA_SMEM_BYTES,
                    stream,
                )
        } else if rows >= 32 && !use_fp8_qmma {
            let grid_x = ceil_div(rows, 128) * 24;
            KernelArgs::new()
                .p(q)
                .p(k_cache)
                .p(v_cache)
                .p(qg)
                .p(kv_ws)
                .p(out_bf16)
                .i(rows as i32)
                .i(start_pos as i32)
                .i(max_tiles_per_head as i32)
                .launch(
                    &self.gqa_prefill_imma_d256,
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    GQA_IMMA_SMEM_BYTES,
                    stream,
                )
        } else {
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

    #[test]
    fn mega_abi_matches_cuda_layouts() {
        assert_eq!(std::mem::size_of::<BonsaiLayerDesc>(), 200);
        assert_eq!(std::mem::offset_of!(BonsaiLayerDesc, ffn_down), 192);
        assert_eq!(std::mem::size_of::<BonsaiMegaWork>(), 320);
        assert_eq!(std::mem::offset_of!(BonsaiMegaWork, bar_cnt), 240);
        assert_eq!(std::mem::offset_of!(BonsaiMegaWork, bar_base), 248);
        assert_eq!(std::mem::offset_of!(BonsaiMegaWork, zero_arg), 264);
        assert_eq!(std::mem::offset_of!(BonsaiMegaWork, conv_stride_elems), 272);
        assert_eq!(std::mem::offset_of!(BonsaiMegaWork, ssm_stride_elems), 280);
        assert_eq!(std::mem::offset_of!(BonsaiMegaWork, m), 288);
        assert_eq!(std::mem::offset_of!(BonsaiMegaWork, rms_eps), 312);
        assert_eq!(std::mem::offset_of!(BonsaiMegaWork, rope_theta), 316);
    }

    #[test]
    fn tma_v3_stripe_schedule_and_ldm_mapping_are_bijective() {
        for (m, n) in [(1024usize, 17408usize), (512, 5120), (192, 1024), (1024, 6144)] {
            let m_tiles = m.div_ceil(128);
            let n_tiles = n / 128;
            let total = m_tiles * n_tiles;
            let mut seen = vec![false; total];
            for id in 0..total {
                let stripe = 16 * (id / (16 * n_tiles));
                let height = (m_tiles - stripe).min(16);
                let local = id % (16 * n_tiles);
                let mt = stripe + local % height;
                let nt = local / height;
                let key = mt * n_tiles + nt;
                assert!(!seen[key], "duplicate tile ({mt},{nt})");
                seen[key] = true;
            }
            assert!(seen.into_iter().all(|v| v));
        }
        // Check `as_r0` covers every row in [rm, rm+15] and `br_off` + `b_ksub` covers 16 rows x 2 k-halves.
        let mut seen_a = [0u32; 16];
        let mut seen_b = [[0u32; 16]; 2];
        for l in 0..32usize {
            let g = l >> 2;
            let ar = g + 8 * (l & 1);
            seen_a[ar] += 1;
            let br_off = ((l >> 4) * 8) + (l & 7);
            let b_ksub = (l >> 3) & 1;
            seen_b[b_ksub][br_off] += 1;
        }
        assert!(seen_a.iter().all(|&c| c == 2));
        assert!(seen_b.iter().flatten().all(|&c| c == 1));
    }

    #[test]
    fn tma_swiglu_fp8_ue8m0_scale_preserves_dynamic_range() {
        let round_ue8m0 = |amax: f32| -> (f32, u32) {
            if amax == 0.0 {
                return (0.0, 127);
            }
            let s_req = (amax / 448.0).max(1e-30);
            let bits = s_req.to_bits();
            let mut exp8 = ((bits >> 23) & 0xFF) + u32::from((bits & 0x7F_FFFF) != 0);
            exp8 = exp8.min(254);
            (f32::from_bits((254 - exp8) << 23), exp8)
        };
        for &amax in &[0.0f32, 1e-6, 0.25, 3.7, 42.0, 1200.0] {
            let (inv_s, exp8) = round_ue8m0(amax);
            let sc = f32::from_bits(exp8 << 23);
            if amax > 0.0 {
                assert!(amax * inv_s <= 448.0, "overflow amax={amax}");
                assert!((inv_s * sc - 1.0).abs() < 1e-6);
            } else {
                assert_eq!(inv_s, 0.0);
                assert_eq!(exp8, 127);
            }
        }
    }

    #[test]
    fn ptq1_0_f16_x256_to_ue4m3_matches_nearest_across_normal_range() {
        let ue4m3_val = |q: u32| -> f32 {
            let e = (q >> 3) & 0xF;
            let m = q & 0x7;
            if e == 0 {
                (m as f32 / 8.0) * 2.0f32.powi(-6)
            } else {
                (1.0 + m as f32 / 8.0) * 2.0f32.powi(e as i32 - 7)
            }
        };
        let cvt = |bits: u16| -> u32 {
            if bits >= 0x8000 {
                return 0;
            }
            ((bits as u32 + 0x0040) >> 7).min(0x7E)
        };
        // Exact real-model range [0.004, 0.05] plus subnormal/high edges.
        for bits in 0x0400u16..=0x3EFFu16 {
            let target = f16_bits_to_f32(bits) * 256.0;
            let got = ue4m3_val(cvt(bits));
            let rel = (got - target).abs() / target;
            assert!(rel <= 0.0626, "bits={bits:#x} target={target} got={got} rel={rel}");
        }
        assert_eq!(cvt(0), 0);
        assert_eq!(cvt(0x8000), 0);
        assert_eq!(cvt(0x3F00), 0x7E);
    }

    #[test]
    fn fa4_d256_perm_k64_is_bijection_and_fits_existing_ws() {
        let perm = |r: usize| (r & 48) | ((r & 6) << 1) | ((r & 8) >> 2) | (r & 1);
        let mut seen = [false; 64];
        for r in 0..64 {
            let p = perm(r);
            assert!(p < 64 && !seen[p], "non-bijective perm_k64({r})={p}");
            seen[p] = true;
        }
        let max_kv = 256usize * 64;
        let existing_ws = 256usize * 4 * GQA_IMMA_TILE_BYTES;
        let fa4_ws = 2 * (8 * max_kv * 128) + 2 * (4 * max_kv * 4);
        assert!(fa4_ws <= existing_ws, "fa4_ws={fa4_ws} > existing_ws={existing_ws}");
        const { assert!(GQA_FA4_SMEM_BYTES <= 101_376) };
        const { assert!(PTQ_PREFILL_TMA_V5_SMEM_BYTES <= 101_376) };
    }

    #[test]
    fn ptq1_0_expand_lowb_and_tail_lowb_are_bit_exact() {
        let bp = |a: u32, b: u32, s: u32| -> u32 {
            let src = [
                a & 0xff,
                (a >> 8) & 0xff,
                (a >> 16) & 0xff,
                (a >> 24) & 0xff,
                b & 0xff,
                (b >> 8) & 0xff,
                (b >> 16) & 0xff,
                (b >> 24) & 0xff,
            ];
            let mut out = 0u32;
            for i in 0..4 {
                out |= src[((s >> (4 * i)) & 7) as usize] << (8 * i);
            }
            out
        };
        let expand_ref = |x: u32, y: u32| -> [u32; 5] {
            let (ax, bx) = (bp(x, 0, 0x4140), bp(x, 0, 0x4342));
            let (ay, by) = (bp(y, 0, 0x4140), bp(y, 0, 0x4342));
            let (mut prev, mut c, mut d) = (0u32, 3u32, [0u32; 5]);
            for slot in &mut d {
                let fx = bp(ax.wrapping_mul(c), bx.wrapping_mul(c), 0x7531);
                let fy = bp(ay.wrapping_mul(c), by.wrapping_mul(c), 0x7531);
                let f = bp(fx, fy, 0x6420).wrapping_add(bp(fx, fy, 0x7531).wrapping_mul(16));
                *slot = !(6u32.wrapping_mul(f.wrapping_sub(3u32.wrapping_mul(prev)))) & 0xaaaa_aaaa;
                prev = f;
                c = c.wrapping_mul(3);
            }
            d
        };
        let expand_lowb = |x: u32, y: u32| -> [u32; 5] {
            let (ax, bx) = (bp(x, 0, 0x4140), bp(x, 0, 0x4342));
            let (ay, by) = (bp(y, 0, 0x4140), bp(y, 0, 0x4342));
            let (mut px, mut py, mut c, mut d) = (0u32, 0u32, 3u32, [0u32; 5]);
            for (i, slot) in d.iter_mut().enumerate() {
                let fx = bp(ax.wrapping_mul(c), bx.wrapping_mul(c), 0x7531);
                let fy = bp(ay.wrapping_mul(c), by.wrapping_mul(c), 0x7531);
                let dx = if i == 0 { fx } else { fx.wrapping_sub(3u32.wrapping_mul(px)) };
                let dy = if i == 0 { fy } else { fy.wrapping_sub(3u32.wrapping_mul(py)) };
                let t = bp(dx.wrapping_add(dx >> 4), dy.wrapping_add(dy >> 4), 0x6420);
                *slot = !(6u32.wrapping_mul(t)) & 0xaaaa_aaaa;
                px = fx;
                py = fy;
                c = c.wrapping_mul(3);
            }
            d
        };
        let tail_ref = |x: u32| -> u32 {
            let v = bp(x, 0, 0x4140);
            let a = bp(v.wrapping_mul(3), v.wrapping_mul(9), 0x7531);
            let b = bp(v.wrapping_mul(27), v.wrapping_mul(81), 0x7531);
            let da = a.wrapping_sub(3u32.wrapping_mul(bp(0, a, 0x5400)));
            let db = b.wrapping_sub(3u32.wrapping_mul(bp(a, b, 0x5432)));
            let (lo, hi) = (bp(da, db, 0x6420), bp(da, db, 0x7531));
            !(lo.wrapping_mul(6).wrapping_add(hi.wrapping_mul(96))) & 0xaaaa_aaaa
        };
        let tail_lowb = |x: u32| -> u32 {
            let v = bp(x, 0, 0x4140);
            let a = bp(v.wrapping_mul(3), v.wrapping_mul(9), 0x7531);
            let b = bp(v.wrapping_mul(27), v.wrapping_mul(81), 0x7531);
            let da = a.wrapping_sub(3u32.wrapping_mul(a << 16));
            let db = b.wrapping_sub(3u32.wrapping_mul((a >> 16) | (b << 16)));
            let t = bp(da.wrapping_add(da >> 4), db.wrapping_add(db >> 4), 0x6420);
            !(6u32.wrapping_mul(t)) & 0xaaaa_aaaa
        };
        for b in 0u32..256 {
            let x = b * 0x0101_0101;
            let y = ((255 - b) << 24) | (b << 16) | (((b * 7) & 0xff) << 8) | ((b * 13) & 0xff);
            assert_eq!(expand_ref(x, y), expand_lowb(x, y));
            assert_eq!(tail_ref(b | (((b * 19 + 7) & 0xff) << 8)), tail_lowb(b | (((b * 19 + 7) & 0xff) << 8)));
        }
        let mut s = 0x1234_5678_9abc_def0u64;
        for _ in 0..4096 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let x = s as u32;
            let y = (s >> 32) as u32;
            assert_eq!(expand_ref(x, y), expand_lowb(x, y));
            assert_eq!(tail_ref(x & 0xffff), tail_lowb(x & 0xffff));
        }
    }
}
