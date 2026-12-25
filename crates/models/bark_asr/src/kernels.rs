//! Typed safe CUDA Driver API wrappers for `csrc/bark_sm120.cu`.

use nemochonk_cuda::{
    CUtensorMap, Device, Function, Module, Stream, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_SWIZZLE_64B,
};
use nemochonk_kernels::{EResult, KernelArgs};

pub const BARK_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/bark_sm120.cubin"));

pub const BF16_GEMM_128_SMEM: u32 = 3 * (128 * 4 + 128 * 4) * 16; // 49,152 B
pub const MXFP8_GEMM_128_SMEM: u32 = 2 * ((128 * 4 + 128 * 4) * 16 + (128 + 128) * 4); // 34,816 B (2 CTAs/SM!)
pub const MXFP8_GEMM_128X128X128_SMEM: u32 = 2 * ((128 * 8 + 128 * 8) * 16 + (128 + 128) * 4); // 67,584 B
pub const MXFP8_GEMM_64_SMEM: u32 = 3 * ((64 * 4 + 64 * 4) * 16 + (64 + 64) * 4); // 26,112 B
pub const MXFP8_TMA_128X128X128_3S_SMEM: u32 = 3 * (128 + 128) * 128; // 98,304 B
pub const MXFP8_TMA_128X128X128_2S_SMEM: u32 = 2 * (128 + 128) * 128; // 65,536 B
pub const MXFP8_TMA_128X256X128_2S_SMEM: u32 = 2 * (128 + 256) * 128; // 98,304 B
pub const MXFP8_TMA_64X128X128_3S_SMEM: u32 = 3 * (64 + 128) * 128; // 73,728 B
pub const MXFP8_TMA_128X64X128_3S_SMEM: u32 = 3 * (128 + 64) * 128; // 73,728 B
pub const MXFP8_TMA_128X64X128_3S_GLU_SMEM: u32 = 3 * (128 + 128) * 128; // 98,304 B
pub const MXFP8_TMA_128X32X128_3S_SMEM: u32 = 3 * (128 + 32) * 128; // 61,440 B
pub const MXFP8_TMA_64X64X128_4S_SMEM: u32 = 4 * (64 + 64) * 128; // 65,536 B
pub const MXFP8_TMA64_128X128_5S_SMEM: u32 = 5 * (128 * 64 + 128 * 64 + 128 * 2 + 128 * 2); // 84,480 B
pub const MXFP8_TMA64_128X256_3S_SMEM: u32 = 3 * (128 * 64 + 256 * 64 + 128 * 2 + 256 * 2); // 76,032 B
pub const MXFP8_TMA64_64X64_6S_SMEM: u32 = 6 * (64 * 64 + 64 * 64 + 64 * 2 + 64 * 2); // 50,688 B
pub const NVFP4_TMA128_128X128_5S_SMEM: u32 = 5 * (128 * 64 + 128 * 64 + 128 * 8 + 128 * 8); // 92,160 B
pub const NVFP4_TMA128_128X256_3S_SMEM: u32 = 3 * (128 * 64 + 256 * 64 + 128 * 8 + 256 * 8); // 82,944 B
pub const FA4_F16_B128_SMEM: u32 = (2 + 2 + 6) * 8192 + 128 * 66 * 2; // 98,816 B
pub const F16_TMA_128X128_3S_SMEM: u32 = 3 * (128 * 64 * 2 + 128 * 64 * 2); // 98,304 B
pub const SUB_C35_F16_SMEM: u32 = 65_536 + 8_192 + 24_576; // 98,304 B
pub const LEVELS2_TMA_128X128_4S_SMEM: u32 = 4 * (128 * 64 * 2 + 128 * 32); // 81,920 B
pub const FA4_QMMA_TMA_B128_SMEM: u32 = 2 * 16384 + 4 * 8192 + 128 * 98 * 2 + 2 * 64 * 12 + 4 * 64 * 4; // 93,184 B
pub const FA4_HMMA_TMA_B128_SMEM: u32 = 2 * 8192 + 2 * 8192 + 6 * 8192 + 128 * 34 * 2; // 90,624 B
pub const LEVELS2_PRMT_128X128_SMEM: u32 = 2 * 128 * 64 * 2; // 32,768 B (128x64 S2, 2 CTAs/SM!)
pub const LEVELS2_PRMT_64X128_SMEM: u32 = 2 * 64 * 64 * 2; // 16,384 B (64x128 S2, 2 CTAs/SM!)
pub const LEVELS2_PRMT_64X64_SMEM: u32 = 3 * 64 * 64 * 2; // 24,576 B (64x64 S3, 2 CTAs/SM!)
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
pub const ACT_BIAS_RELU: i32 = 4;
pub const ACT_SILU_FP16: i32 = 5;

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

pub struct BarkSm120Kernels {
    _module: Module,
    stft_mel: Function,
    mel_norm: Function,
    sub_conv0: Function,
    sub_conv0_conv2_tfc: Function,
    sub_conv5_tfc_dw: Function,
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
    tdt_greedy_decode_i8_bf16joint: Function,
    tdt_greedy_decode_i8_batched: Function,
    // R2 TMA BK=128 QMMA.SF
    mxfp8_tma_128x128_3s_bf16: Function,
    mxfp8_tma_128x128_3s_resid: Function,
    mxfp8_tma_128x128_3s_silu_q: Function,
    mxfp8_tma_128x128_3s_qkv: Function,
    mxfp8_tma_128x128_2s_bf16: Function,
    mxfp8_tma_128x256_2s_bf16: Function,
    mxfp8_tma_128x256_2s_silu_q: Function,
    mxfp8_tma_128x256_2s_qkv: Function,
    mxfp8_tma_64x128_3s_bf16: Function,
    mxfp8_tma_64x128_3s_resid: Function,
    mxfp8_tma_64x128_3s_silu_q: Function,
    mxfp8_tma_64x128_3s_qkv: Function,
    mxfp8_tma_64x64_4s_bf16: Function,
    mxfp8_tma_64x64_4s_resid: Function,
    mxfp8_tma_64x64_4s_qkv: Function,
    // R2 Fused LN/Resid/Conv
    ln_mxfp8_d1024: Function,
    resid_ln_mxfp8_d1024: Function,
    ln_bf16_d1024_inplace: Function,
    glu_conv_dw_bn_silu_fused: Function,
    glu_conv_dw_bn_silu_fused_v2: Function,
    rel_flash_attn_fused_bd_bf16: Function,
    rel_flash_attn_fused_bd_mxfp8: Function,
    // R2 Lossless Levels2 PRMT+v8.b32 (141.4 TF full-rate FP16-ACC!)
    bf16_to_fp16: Function,
    levels2_repack_bfrag: Function,
    levels2_lut_to_prmt: Function,
    levels2_prmt_128x128: Function,
    levels2_prmt_128x128_true: Function,
    levels2_prmt_64x128: Function,
    levels2_prmt_64x64: Function,
    // Bark-Push kernels
    mxfp8_tma_64x128_3s_bias: Function,
    mxfp8_tma_128x128_3s_bias: Function,
    mxfp8_tma_64x128_3s_bias_relu: Function,
    mxfp8_tma_128x128_3s_bias_relu: Function,
    stft_mel_sparse: Function,
    mel_norm_fast: Function,
    mxfp8_tma_128x64_3s_bf16: Function,
    mxfp8_tma_128x64_3s_resid: Function,
    mxfp8_tma_128x64_3s_silu_q: Function,
    mxfp8_tma_128x64_3s_qkv: Function,
    mxfp8_tma_128x64_3s_bias: Function,
    mxfp8_tma_128x64_3s_glu: Function,
    mxfp8_tma_64x64_4s_silu_q: Function,
    mxfp8_tma_128x64_3s_m129_bf16: Function,
    mxfp8_tma_128x64_3s_m129_resid: Function,
    mxfp8_tma_128x64_3s_m129_silu_q: Function,
    mxfp8_tma_128x64_3s_m129_qkv: Function,
    mxfp8_tma_128x32_3s_m129_bf16: Function,
    mxfp8_tma_128x32_3s_m129_resid: Function,
    ln_out_ff1_mxfp8_d1024: Function,
    ln_bf16_fp16_d1024: Function,
    resid_ln_fp16_d1024: Function,
    resid_ln_out_ff1_fp16_d1024: Function,
    glu_conv_dw_bn_silu_fused_v3: Function,
    sub_conv0_conv2_conv3_tfc: Function,
    fa4_pack_kvr: Function,
    rel_fa4_qmma_tma_b128_bf16: Function,
    rel_fa4_qmma_tma_b128_mxfp8: Function,
    rel_fa4_hmma_tma_b128_bf16: Function,
    rel_fa4_hmma_tma_b128_mxfp8: Function,
    rel_fa4_qmma_b16_bf16: Function,
    rel_fa4_qmma_b16_mxfp8: Function,
    tdt_greedy_decode_i8_batch_imma: Function,
    // Bark-100MFU: BK=64 1D TMA-SF (Pro MXFP8) + 1D+2D TMA FP16-ACC (Plus Native Levels2)
    pack_sf_k64: Function,
    levels2_repack_w_k64: Function,
    mxfp8_tma64_128x128_5s_bf16_nosk: Function,
    mxfp8_tma64_128x128_5s_bf16_sk: Function,
    mxfp8_tma64_128x128_5s_resid_sk: Function,
    mxfp8_tma64_128x128_5s_qkv_sk: Function,
    mxfp8_tma64_128x128_5s_qkv_f16_sk: Function,
    mxfp8_tma64_64x64_6s_f16_sk: Function,
    mxfp8_tma64_128x256_3s_silu_q_nosk: Function,
    mxfp8_tma64_128x64_5s_glu_nosk: Function,
    levels2_tma_128x128_4s_bf16_nosk: Function,
    levels2_tma_128x128_4s_bf16_sk: Function,
    levels2_tma_128x128_4s_silu16_nosk: Function,
    levels2_tma_128x128_4s_silu16_sk: Function,
    levels2_tma_128x64_4s_glu_nosk: Function,
    levels2_tma_128x128_4s_qkv_sk: Function,
    levels2_tma_128x128_4s_qkv_f16_sk: Function,
    levels2_tma_128x128_4s_f16_sk: Function,
    levels2_tma_128x128_4s_resid_sk: Function,
    rel_fa4_f16_b128_bf16: Function,
    rel_fa4_f16_b128_mxfp8: Function,
    rel_fa4_f16_b128_f16: Function,
    rel_fa4_f16_b128_nvfp4: Function,
    rel_fa4_f16_b128_rht16_nvfp4: Function,
    rel_fa4_f16_tail_bf16: Function,
    rel_fa4_f16_tail_mxfp8: Function,
    rel_fa4_f16_tail_f16: Function,
    rel_fa4_f16_tail_nvfp4: Function,
    rel_fa4_f16_tail_rht16_nvfp4: Function,
    tdt_greedy_decode_i8_batch_imma_v2: Function,
    glu_fast_128x64_mxfp8: Function,
    glu_fast_128x64_f16: Function,
    glu_fast_128x64_pregated_mxfp8: Function,
    glu_fast_128x64_pregated_f16: Function,
    sub_conv0_conv2_conv3_tfc_f16: Function,
    sub_conv0_conv2_tfc_f16: Function,
    sub_conv5_tfc_dw_f16: Function,
    f16_gemm_128: Function,
    f16_pure_gemm_128: Function,
    f16_tma_128_3s_nosk: Function,
    f16_tma_128_3s_sk: Function,
    sub_conv3_conv5_dw_f16: Function,
    // Lock #33: Opt-in NVFP4 OMMA.SF (557.0 TF peak) + Wall #2 RHT-16 / N64-nosk
    quant_bf16_to_nvfp4_row: Function,
    fwht64_bf16_rows: Function,
    rht16_bf16_rows: Function,
    quant_bf16_to_nvfp4_d1024: Function,
    ln_nvfp4_d1024: Function,
    ln_out_ff1_nvfp4_d1024: Function,
    glu_fast_128x64_nvfp4: Function,
    glu_fast_128x64_pregated_nvfp4: Function,
    glu_fast_128x64_rht16_nvfp4: Function,
    glu_fast_128x64_pregated_rht16_nvfp4: Function,
    nvfp4_tma128_128x128_5s_bf16_nosk: Function,
    nvfp4_tma128_128x128_5s_bf16_sk: Function,
    nvfp4_tma128_128x128_5s_resid_sk: Function,
    nvfp4_tma128_128x64_5s_resid_nosk: Function,
    nvfp4_tma128_128x128_5s_f16_sk: Function,
    nvfp4_tma128_128x64_5s_f16_nosk: Function,
    nvfp4_tma128_128x128_5s_qkv_sk: Function,
    nvfp4_tma128_128x128_5s_qkv_f16_sk: Function,
    nvfp4_tma128_128x128_5s_silu_q_sk: Function,
    nvfp4_tma128_128x128_5s_silu_q_nosk: Function,
    nvfp4_tma128_128x128_5s_silu_h64_q_sk: Function,
    nvfp4_tma128_128x128_5s_silu_h64_q_nosk: Function,
    nvfp4_tma128_128x128_5s_silu_rht16_q_sk: Function,
    nvfp4_tma128_128x128_5s_silu_rht16_q_nosk: Function,
    nvfp4_tma128_128x256_3s_bf16_nosk: Function,
    nvfp4_tma128_128x256_3s_silu_q_nosk: Function,
    nvfp4_tma128_128x256_3s_silu_rht16_q_nosk: Function,
    nvfp4_tma128_128x256_3s_qkv_sk: Function,
    nvfp4_tma128_128x256_3s_qkv_f16_sk: Function,
    nvfp4_tma128_128x64_5s_glu_nosk: Function,
    pub max_tdt_ctas: u32,
}

type CuTensorMapEncodeTiledFn = unsafe extern "C" fn(
    tensor_map: *mut CUtensorMap,
    data_type: u32,
    tensor_rank: u32,
    global_address: *mut std::ffi::c_void,
    global_dim: *const u64,
    global_strides: *const u64,
    box_dim: *const u32,
    element_strides: *const u32,
    interleave: u32,
    swizzle: u32,
    l2_promotion: u32,
    oob_fill: u32,
) -> u32;

fn encode_tma_2d_u8_nol2(
    base: u64,
    rows: usize,
    cols: usize,
    box_rows: u32,
    box_cols: u32,
    swizzle: u32,
) -> EResult<CUtensorMap> {
    static FN: std::sync::OnceLock<Option<CuTensorMapEncodeTiledFn>> = std::sync::OnceLock::new();
    let f = *FN.get_or_init(|| unsafe {
        let lib = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_LAZY);
        if lib.is_null() {
            return None;
        }
        let sym = libc::dlsym(lib, c"cuTensorMapEncodeTiled".as_ptr());
        if sym.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut std::ffi::c_void, CuTensorMapEncodeTiledFn>(sym))
        }
    });
    if let Some(enc) = f {
        if base.is_multiple_of(16) && rows > 0 && cols > 0 && cols.is_multiple_of(16) {
            let mut map = CUtensorMap::ZERO;
            let dims = [cols as u64, rows as u64];
            let strides = [cols as u64];
            let box_dims = [box_cols, box_rows];
            let elem_strides = [1u32, 1u32];
            // CU_TENSOR_MAP_DATA_TYPE_UINT8=0, INTERLEAVE_NONE=0, L2_PROMOTION_NONE=0, OOB_FILL_NONE=0.
            let rc = unsafe {
                enc(
                    &mut map, 0, 2, base as *mut std::ffi::c_void,
                    dims.as_ptr(), strides.as_ptr(), box_dims.as_ptr(), elem_strides.as_ptr(),
                    0, swizzle, 0, 0,
                )
            };
            if rc == 0 {
                return Ok(map);
            }
        }
    }
    Ok(nemochonk_cuda::encode_tensor_map_2d_u8(base, rows, cols, box_rows, box_cols, swizzle)?)
}

impl BarkSm120Kernels {
    pub fn encode_tma_map_128(
        base: u64,
        rows: usize,
        cols: usize,
        box_rows: u32,
    ) -> EResult<CUtensorMap> {
        Ok(nemochonk_cuda::encode_tensor_map_2d_u8(
            base,
            rows,
            cols,
            box_rows,
            128,
            CU_TENSOR_MAP_SWIZZLE_128B,
        )?)
    }

    pub fn encode_tma_map_128_nol2(
        base: u64,
        rows: usize,
        cols: usize,
        box_rows: u32,
    ) -> EResult<CUtensorMap> {
        encode_tma_2d_u8_nol2(base, rows, cols, box_rows, 128, CU_TENSOR_MAP_SWIZZLE_128B)
    }

    pub fn encode_tma_map_64(
        base: u64,
        rows: usize,
        cols: usize,
        box_rows: u32,
    ) -> EResult<CUtensorMap> {
        encode_tma_2d_u8_nol2(base, rows, cols, box_rows, 64, CU_TENSOR_MAP_SWIZZLE_64B)
    }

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
        let rel_flash_attn_fused_bd_bf16 =
            module.function("bark_rel_flash_attn_fused_bd_bf16_kernel")?;
        rel_flash_attn_fused_bd_bf16.set_max_dynamic_shared(FLASH_ATTN_SMEM as i32)?;
        let rel_flash_attn_fused_bd_mxfp8 =
            module.function("bark_rel_flash_attn_fused_bd_mxfp8_kernel")?;
        rel_flash_attn_fused_bd_mxfp8.set_max_dynamic_shared(FLASH_ATTN_SMEM as i32)?;

        let mxfp8_tma_128x128_3s_bf16 =
            module.function("bark_mxfp8_tma_128x128x128_3s_bf16_kernel")?;
        mxfp8_tma_128x128_3s_bf16.set_max_dynamic_shared(MXFP8_TMA_128X128X128_3S_SMEM as i32)?;
        let mxfp8_tma_128x128_3s_resid =
            module.function("bark_mxfp8_tma_128x128x128_3s_resid_kernel")?;
        mxfp8_tma_128x128_3s_resid.set_max_dynamic_shared(MXFP8_TMA_128X128X128_3S_SMEM as i32)?;
        let mxfp8_tma_128x128_3s_silu_q =
            module.function("bark_mxfp8_tma_128x128x128_3s_silu_q_kernel")?;
        mxfp8_tma_128x128_3s_silu_q.set_max_dynamic_shared(MXFP8_TMA_128X128X128_3S_SMEM as i32)?;
        let mxfp8_tma_128x128_3s_qkv =
            module.function("bark_mxfp8_tma_128x128x128_3s_qkv_kernel")?;
        mxfp8_tma_128x128_3s_qkv.set_max_dynamic_shared(MXFP8_TMA_128X128X128_3S_SMEM as i32)?;
        let mxfp8_tma_128x128_2s_bf16 =
            module.function("bark_mxfp8_tma_128x128x128_2s_bf16_kernel")?;
        mxfp8_tma_128x128_2s_bf16.set_max_dynamic_shared(MXFP8_TMA_128X128X128_2S_SMEM as i32)?;
        let mxfp8_tma_128x256_2s_bf16 =
            module.function("bark_mxfp8_tma_128x256x128_2s_bf16_kernel")?;
        mxfp8_tma_128x256_2s_bf16.set_max_dynamic_shared(MXFP8_TMA_128X256X128_2S_SMEM as i32)?;
        let mxfp8_tma_128x256_2s_silu_q =
            module.function("bark_mxfp8_tma_128x256x128_2s_silu_q_kernel")?;
        mxfp8_tma_128x256_2s_silu_q.set_max_dynamic_shared(MXFP8_TMA_128X256X128_2S_SMEM as i32)?;
        let mxfp8_tma_128x256_2s_qkv =
            module.function("bark_mxfp8_tma_128x256x128_2s_qkv_kernel")?;
        mxfp8_tma_128x256_2s_qkv.set_max_dynamic_shared(MXFP8_TMA_128X256X128_2S_SMEM as i32)?;
        let mxfp8_tma_64x128_3s_bf16 =
            module.function("bark_mxfp8_tma_64x128x128_3s_bf16_kernel")?;
        mxfp8_tma_64x128_3s_bf16.set_max_dynamic_shared(MXFP8_TMA_64X128X128_3S_SMEM as i32)?;
        let mxfp8_tma_64x128_3s_resid =
            module.function("bark_mxfp8_tma_64x128x128_3s_resid_kernel")?;
        mxfp8_tma_64x128_3s_resid.set_max_dynamic_shared(MXFP8_TMA_64X128X128_3S_SMEM as i32)?;
        let mxfp8_tma_64x128_3s_silu_q =
            module.function("bark_mxfp8_tma_64x128x128_3s_silu_q_kernel")?;
        mxfp8_tma_64x128_3s_silu_q.set_max_dynamic_shared(MXFP8_TMA_64X128X128_3S_SMEM as i32)?;
        let mxfp8_tma_64x128_3s_qkv =
            module.function("bark_mxfp8_tma_64x128x128_3s_qkv_kernel")?;
        mxfp8_tma_64x128_3s_qkv.set_max_dynamic_shared(MXFP8_TMA_64X128X128_3S_SMEM as i32)?;
        let mxfp8_tma_64x64_4s_bf16 =
            module.function("bark_mxfp8_tma_64x64x128_4s_bf16_kernel")?;
        mxfp8_tma_64x64_4s_bf16.set_max_dynamic_shared(MXFP8_TMA_64X64X128_4S_SMEM as i32)?;
        let mxfp8_tma_64x64_4s_resid =
            module.function("bark_mxfp8_tma_64x64x128_4s_resid_kernel")?;
        mxfp8_tma_64x64_4s_resid.set_max_dynamic_shared(MXFP8_TMA_64X64X128_4S_SMEM as i32)?;
        let mxfp8_tma_64x64_4s_qkv =
            module.function("bark_mxfp8_tma_64x64x128_4s_qkv_kernel")?;
        mxfp8_tma_64x64_4s_qkv.set_max_dynamic_shared(MXFP8_TMA_64X64X128_4S_SMEM as i32)?;

        let levels2_prmt_128x128 = module.function("bark_levels2_prmt_128x128_kernel")?;
        levels2_prmt_128x128.set_max_dynamic_shared(LEVELS2_PRMT_128X128_SMEM as i32)?;
        let levels2_prmt_128x128_true = module.function("bark_levels2_prmt_128x128_true_kernel")?;
        levels2_prmt_128x128_true.set_max_dynamic_shared(LEVELS2_PRMT_128X128_SMEM as i32)?;
        let levels2_prmt_64x128 = module.function("bark_levels2_prmt_64x128_kernel")?;
        levels2_prmt_64x128.set_max_dynamic_shared(LEVELS2_PRMT_64X128_SMEM as i32)?;
        let levels2_prmt_64x64 = module.function("bark_levels2_prmt_64x64_kernel")?;
        levels2_prmt_64x64.set_max_dynamic_shared(LEVELS2_PRMT_64X64_SMEM as i32)?;

        let load_tma = |name: &str, smem: u32| -> EResult<Function> {
            let f = module.function(name)?;
            f.set_max_dynamic_shared(smem as i32)?;
            Ok(f)
        };
        let mxfp8_tma_64x128_3s_bias = load_tma("bark_mxfp8_tma_64x128x128_3s_bias_kernel", MXFP8_TMA_64X128X128_3S_SMEM)?;
        let mxfp8_tma_128x128_3s_bias = load_tma("bark_mxfp8_tma_128x128x128_3s_bias_kernel", MXFP8_TMA_128X128X128_3S_SMEM)?;
        let mxfp8_tma_64x128_3s_bias_relu = load_tma("bark_mxfp8_tma_64x128x128_3s_bias_relu_kernel", MXFP8_TMA_64X128X128_3S_SMEM)?;
        let mxfp8_tma_128x128_3s_bias_relu = load_tma("bark_mxfp8_tma_128x128x128_3s_bias_relu_kernel", MXFP8_TMA_128X128X128_3S_SMEM)?;
        let mxfp8_tma_128x64_3s_bf16 = load_tma("bark_mxfp8_tma_128x64x128_3s_bf16_kernel", MXFP8_TMA_128X64X128_3S_SMEM)?;
        let mxfp8_tma_128x64_3s_resid = load_tma("bark_mxfp8_tma_128x64x128_3s_resid_kernel", MXFP8_TMA_128X64X128_3S_SMEM)?;
        let mxfp8_tma_128x64_3s_silu_q = load_tma("bark_mxfp8_tma_128x64x128_3s_silu_q_kernel", MXFP8_TMA_128X64X128_3S_SMEM)?;
        let mxfp8_tma_128x64_3s_qkv = load_tma("bark_mxfp8_tma_128x64x128_3s_qkv_kernel", MXFP8_TMA_128X64X128_3S_SMEM)?;
        let mxfp8_tma_128x64_3s_bias = load_tma("bark_mxfp8_tma_128x64x128_3s_bias_kernel", MXFP8_TMA_128X64X128_3S_SMEM)?;
        let mxfp8_tma_128x64_3s_glu = load_tma("bark_mxfp8_tma_128x64x128_3s_glu_kernel", MXFP8_TMA_128X64X128_3S_GLU_SMEM)?;
        let mxfp8_tma_64x64_4s_silu_q = load_tma("bark_mxfp8_tma_64x64x128_4s_silu_q_kernel", MXFP8_TMA_64X64X128_4S_SMEM)?;
        let mxfp8_tma_128x64_3s_m129_bf16 = load_tma("bark_mxfp8_tma_128x64x128_3s_m129_bf16_kernel", MXFP8_TMA_128X64X128_3S_SMEM)?;
        let mxfp8_tma_128x64_3s_m129_resid = load_tma("bark_mxfp8_tma_128x64x128_3s_m129_resid_kernel", MXFP8_TMA_128X64X128_3S_SMEM)?;
        let mxfp8_tma_128x64_3s_m129_silu_q = load_tma("bark_mxfp8_tma_128x64x128_3s_m129_silu_q_kernel", MXFP8_TMA_128X64X128_3S_SMEM)?;
        let mxfp8_tma_128x64_3s_m129_qkv = load_tma("bark_mxfp8_tma_128x64x128_3s_m129_qkv_kernel", MXFP8_TMA_128X64X128_3S_SMEM)?;
        let mxfp8_tma_128x32_3s_m129_bf16 = load_tma("bark_mxfp8_tma_128x32x128_3s_m129_bf16_kernel", MXFP8_TMA_128X32X128_3S_SMEM)?;
        let mxfp8_tma_128x32_3s_m129_resid = load_tma("bark_mxfp8_tma_128x32x128_3s_m129_resid_kernel", MXFP8_TMA_128X32X128_3S_SMEM)?;
        let rel_fa4_qmma_tma_b128_bf16 = load_tma("bark_rel_fa4_qmma_tma_b128_bf16_kernel", FA4_QMMA_TMA_B128_SMEM)?;
        let rel_fa4_qmma_tma_b128_mxfp8 = load_tma("bark_rel_fa4_qmma_tma_b128_mxfp8_kernel", FA4_QMMA_TMA_B128_SMEM)?;
        let rel_fa4_hmma_tma_b128_bf16 = load_tma("bark_rel_fa4_hmma_tma_b128_bf16_kernel", FA4_HMMA_TMA_B128_SMEM)?;
        let rel_fa4_hmma_tma_b128_mxfp8 = load_tma("bark_rel_fa4_hmma_tma_b128_mxfp8_kernel", FA4_HMMA_TMA_B128_SMEM)?;

        let sm_count = dev.attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let max_tdt_ctas = (sm_count.max(1) as u32).min(48);

        Ok(Self {
            stft_mel: module.function("bark_stft_mel_kernel")?,
            mel_norm: module.function("bark_mel_norm_kernel")?,
            sub_conv0: module.function("bark_subsampling_conv0_relu_kernel")?,
            sub_conv0_conv2_tfc: module.function("bark_subsampling_conv0_conv2_tfc_kernel")?,
            sub_conv5_tfc_dw: module.function("bark_subsampling_conv5_tfc_dw_kernel")?,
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
            tdt_greedy_decode_i8_bf16joint: module
                .function("bark_tdt_greedy_decode_i8_bf16joint_kernel")?,
            tdt_greedy_decode_i8_batched: module
                .function("bark_tdt_greedy_decode_i8_batched_kernel")?,
            mxfp8_tma_128x128_3s_bf16,
            mxfp8_tma_128x128_3s_resid,
            mxfp8_tma_128x128_3s_silu_q,
            mxfp8_tma_128x128_3s_qkv,
            mxfp8_tma_128x128_2s_bf16,
            mxfp8_tma_128x256_2s_bf16,
            mxfp8_tma_128x256_2s_silu_q,
            mxfp8_tma_128x256_2s_qkv,
            mxfp8_tma_64x128_3s_bf16,
            mxfp8_tma_64x128_3s_resid,
            mxfp8_tma_64x128_3s_silu_q,
            mxfp8_tma_64x128_3s_qkv,
            mxfp8_tma_64x64_4s_bf16,
            mxfp8_tma_64x64_4s_resid,
            mxfp8_tma_64x64_4s_qkv,
            ln_mxfp8_d1024: module.function("bark_layernorm_mxfp8_d1024_kernel")?,
            resid_ln_mxfp8_d1024: module
                .function("bark_residual_scale_layernorm_mxfp8_d1024_kernel")?,
            ln_bf16_d1024_inplace: module.function("bark_layernorm_bf16_d1024_inplace_kernel")?,
            glu_conv_dw_bn_silu_fused: module
                .function("bark_glu_conv_dw_bn_silu_fused_kernel")?,
            glu_conv_dw_bn_silu_fused_v2: module
                .function("bark_glu_conv_dw_bn_silu_fused_v2_kernel")?,
            rel_flash_attn_fused_bd_bf16,
            rel_flash_attn_fused_bd_mxfp8,
            bf16_to_fp16: module.function("bark_bf16_to_fp16_kernel")?,
            levels2_repack_bfrag: module.function("bark_levels2_repack_bfrag_kernel")?,
            levels2_lut_to_prmt: module.function("bark_levels2_lut_to_prmt_kernel")?,
            levels2_prmt_128x128,
            levels2_prmt_128x128_true,
            levels2_prmt_64x128,
            levels2_prmt_64x64,
            mxfp8_tma_64x128_3s_bias,
            mxfp8_tma_128x128_3s_bias,
            mxfp8_tma_64x128_3s_bias_relu,
            mxfp8_tma_128x128_3s_bias_relu,
            stft_mel_sparse: module.function("bark_stft_mel_sparse_kernel")?,
            mel_norm_fast: module.function("bark_mel_norm_fast_kernel")?,
            mxfp8_tma_128x64_3s_bf16,
            mxfp8_tma_128x64_3s_resid,
            mxfp8_tma_128x64_3s_silu_q,
            mxfp8_tma_128x64_3s_qkv,
            mxfp8_tma_128x64_3s_bias,
            mxfp8_tma_128x64_3s_glu,
            mxfp8_tma_64x64_4s_silu_q,
            mxfp8_tma_128x64_3s_m129_bf16,
            mxfp8_tma_128x64_3s_m129_resid,
            mxfp8_tma_128x64_3s_m129_silu_q,
            mxfp8_tma_128x64_3s_m129_qkv,
            mxfp8_tma_128x32_3s_m129_bf16,
            mxfp8_tma_128x32_3s_m129_resid,
            ln_out_ff1_mxfp8_d1024: module.function("bark_layernorm_out_ff1_mxfp8_d1024_kernel")?,
            ln_bf16_fp16_d1024: module.function("bark_layernorm_bf16_fp16_d1024_kernel")?,
            resid_ln_fp16_d1024: module.function("bark_residual_scale_layernorm_fp16_d1024_kernel")?,
            resid_ln_out_ff1_fp16_d1024: module.function("bark_resid_ln_out_ff1_fp16_d1024_kernel")?,
            glu_conv_dw_bn_silu_fused_v3: module.function("bark_glu_conv_dw_bn_silu_fused_v3_kernel")?,
            sub_conv0_conv2_conv3_tfc: module.function("bark_subsampling_conv0_conv2_conv3_tfc_kernel")?,
            fa4_pack_kvr: module.function("bark_fa4_pack_kvr_kernel")?,
            rel_fa4_qmma_tma_b128_bf16,
            rel_fa4_qmma_tma_b128_mxfp8,
            rel_fa4_hmma_tma_b128_bf16,
            rel_fa4_hmma_tma_b128_mxfp8,
            rel_fa4_qmma_b16_bf16: module.function("bark_rel_fa4_qmma_b16_bf16_kernel")?,
            rel_fa4_qmma_b16_mxfp8: module.function("bark_rel_fa4_qmma_b16_mxfp8_kernel")?,
            tdt_greedy_decode_i8_batch_imma: module.function("bark_tdt_greedy_decode_i8_batch_imma_kernel")?,
            pack_sf_k64: module.function("bark_pack_sf_k64_kernel")?,
            levels2_repack_w_k64: module.function("bark_levels2_repack_w_k64_kernel")?,
            mxfp8_tma64_128x128_5s_bf16_nosk: load_tma("bark_mxfp8_tma64_128x128_5s_bf16_nosk_kernel", MXFP8_TMA64_128X128_5S_SMEM)?,
            mxfp8_tma64_128x128_5s_bf16_sk: load_tma("bark_mxfp8_tma64_128x128_5s_bf16_sk_kernel", MXFP8_TMA64_128X128_5S_SMEM)?,
            mxfp8_tma64_128x128_5s_resid_sk: load_tma("bark_mxfp8_tma64_128x128_5s_resid_sk_kernel", MXFP8_TMA64_128X128_5S_SMEM)?,
            mxfp8_tma64_128x128_5s_qkv_sk: load_tma("bark_mxfp8_tma64_128x128_5s_qkv_sk_kernel", MXFP8_TMA64_128X128_5S_SMEM)?,
            mxfp8_tma64_128x128_5s_qkv_f16_sk: load_tma("bark_mxfp8_tma64_128x128_5s_qkv_f16_sk_kernel", MXFP8_TMA64_128X128_5S_SMEM)?,
            mxfp8_tma64_64x64_6s_f16_sk: load_tma("bark_mxfp8_tma64_64x64_6s_f16_sk_kernel", MXFP8_TMA64_64X64_6S_SMEM)?,
            mxfp8_tma64_128x256_3s_silu_q_nosk: load_tma("bark_mxfp8_tma64_128x256_3s_silu_q_nosk_kernel", MXFP8_TMA64_128X256_3S_SMEM)?,
            mxfp8_tma64_128x64_5s_glu_nosk: load_tma("bark_mxfp8_tma64_128x64_5s_glu_nosk_kernel", MXFP8_TMA64_128X128_5S_SMEM)?,
            levels2_tma_128x128_4s_bf16_nosk: load_tma("bark_levels2_tma_128x128x64_4s_bf16_nosk_kernel", LEVELS2_TMA_128X128_4S_SMEM)?,
            levels2_tma_128x128_4s_bf16_sk: load_tma("bark_levels2_tma_128x128x64_4s_bf16_sk_kernel", LEVELS2_TMA_128X128_4S_SMEM)?,
            levels2_tma_128x128_4s_silu16_nosk: load_tma("bark_levels2_tma_128x128x64_4s_silu16_nosk_kernel", LEVELS2_TMA_128X128_4S_SMEM)?,
            levels2_tma_128x128_4s_silu16_sk: load_tma("bark_levels2_tma_128x128x64_4s_silu16_sk_kernel", LEVELS2_TMA_128X128_4S_SMEM)?,
            levels2_tma_128x64_4s_glu_nosk: load_tma("bark_levels2_tma_128x64x64_4s_glu_nosk_kernel", LEVELS2_TMA_128X128_4S_SMEM)?,
            levels2_tma_128x128_4s_qkv_sk: load_tma("bark_levels2_tma_128x128x64_4s_qkv_sk_kernel", LEVELS2_TMA_128X128_4S_SMEM)?,
            levels2_tma_128x128_4s_qkv_f16_sk: load_tma("bark_levels2_tma_128x128x64_4s_qkv_f16_sk_kernel", LEVELS2_TMA_128X128_4S_SMEM)?,
            levels2_tma_128x128_4s_f16_sk: load_tma("bark_levels2_tma_128x128x64_4s_f16_sk_kernel", LEVELS2_TMA_128X128_4S_SMEM)?,
            levels2_tma_128x128_4s_resid_sk: load_tma("bark_levels2_tma_128x128x64_4s_resid_sk_kernel", LEVELS2_TMA_128X128_4S_SMEM)?,
            rel_fa4_f16_b128_bf16: load_tma("bark_rel_fa4_f16_b128_bf16_kernel", FA4_F16_B128_SMEM)?,
            rel_fa4_f16_b128_mxfp8: load_tma("bark_rel_fa4_f16_b128_mxfp8_kernel", FA4_F16_B128_SMEM)?,
            rel_fa4_f16_b128_f16: load_tma("bark_rel_fa4_f16_b128_f16_kernel", FA4_F16_B128_SMEM)?,
            rel_fa4_f16_b128_nvfp4: load_tma("bark_rel_fa4_f16_b128_nvfp4_kernel", FA4_F16_B128_SMEM)?,
            rel_fa4_f16_b128_rht16_nvfp4: load_tma("bark_rel_fa4_f16_b128_rht16_nvfp4_kernel", FA4_F16_B128_SMEM)?,
            rel_fa4_f16_tail_bf16: module.function("bark_rel_fa4_f16_tail_bf16_kernel")?,
            rel_fa4_f16_tail_mxfp8: module.function("bark_rel_fa4_f16_tail_mxfp8_kernel")?,
            rel_fa4_f16_tail_f16: module.function("bark_rel_fa4_f16_tail_f16_kernel")?,
            rel_fa4_f16_tail_nvfp4: module.function("bark_rel_fa4_f16_tail_nvfp4_kernel")?,
            rel_fa4_f16_tail_rht16_nvfp4: module.function("bark_rel_fa4_f16_tail_rht16_nvfp4_kernel")?,
            tdt_greedy_decode_i8_batch_imma_v2: module.function("bark_tdt_greedy_decode_i8_batch_imma_v2_kernel")?,
            glu_fast_128x64_mxfp8: module.function("bark_glu_conv_dw_bn_silu_fast_128x64_mxfp8_kernel")?,
            glu_fast_128x64_f16: module.function("bark_glu_conv_dw_bn_silu_fast_128x64_f16_kernel")?,
            glu_fast_128x64_pregated_mxfp8: module.function("bark_glu_conv_dw_bn_silu_fast_128x64_pregated_mxfp8_kernel")?,
            glu_fast_128x64_pregated_f16: module.function("bark_glu_conv_dw_bn_silu_fast_128x64_pregated_f16_kernel")?,
            sub_conv0_conv2_conv3_tfc_f16: module.function("bark_subsampling_conv0_conv2_conv3_tfc_f16_kernel")?,
            sub_conv0_conv2_tfc_f16: module.function("bark_subsampling_conv0_conv2_tfc_f16_kernel")?,
            sub_conv5_tfc_dw_f16: module.function("bark_subsampling_conv5_tfc_dw_f16_kernel")?,
            f16_gemm_128: load_tma("bark_f16_gemm_128x128_kernel", BF16_GEMM_128_SMEM)?,
            f16_pure_gemm_128: load_tma("bark_f16_pure_gemm_128x128_kernel", BF16_GEMM_128_SMEM)?,
            f16_tma_128_3s_nosk: load_tma("bark_f16_tma_128x128x64_3s_nosk_kernel", F16_TMA_128X128_3S_SMEM)?,
            f16_tma_128_3s_sk: load_tma("bark_f16_tma_128x128x64_3s_sk_kernel", F16_TMA_128X128_3S_SMEM)?,
            sub_conv3_conv5_dw_f16: load_tma("bark_subsampling_conv3_conv5_dw_f16_kernel", SUB_C35_F16_SMEM)?,
            quant_bf16_to_nvfp4_row: module.function("bark_quant_bf16_to_nvfp4_row_kernel")?,
            fwht64_bf16_rows: module.function("bark_fwht64_bf16_rows_kernel")?,
            rht16_bf16_rows: module.function("bark_rht16_bf16_rows_kernel")?,
            quant_bf16_to_nvfp4_d1024: module.function("bark_quant_bf16_to_nvfp4_d1024_kernel")?,
            ln_nvfp4_d1024: module.function("bark_layernorm_nvfp4_d1024_kernel")?,
            ln_out_ff1_nvfp4_d1024: module.function("bark_layernorm_out_ff1_nvfp4_d1024_kernel")?,
            glu_fast_128x64_nvfp4: module.function("bark_glu_conv_dw_bn_silu_fast_128x64_nvfp4_kernel")?,
            glu_fast_128x64_pregated_nvfp4: module.function("bark_glu_conv_dw_bn_silu_fast_128x64_pregated_nvfp4_kernel")?,
            glu_fast_128x64_rht16_nvfp4: module.function("bark_glu_conv_dw_bn_silu_fast_128x64_rht16_nvfp4_kernel")?,
            glu_fast_128x64_pregated_rht16_nvfp4: module.function("bark_glu_conv_dw_bn_silu_fast_128x64_pregated_rht16_nvfp4_kernel")?,
            nvfp4_tma128_128x128_5s_bf16_nosk: load_tma("bark_nvfp4_tma128_128x128_5s_bf16_nosk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x128_5s_bf16_sk: load_tma("bark_nvfp4_tma128_128x128_5s_bf16_sk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x128_5s_resid_sk: load_tma("bark_nvfp4_tma128_128x128_5s_resid_sk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x64_5s_resid_nosk: load_tma("bark_nvfp4_tma128_128x64_5s_resid_nosk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x128_5s_f16_sk: load_tma("bark_nvfp4_tma128_128x128_5s_f16_sk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x64_5s_f16_nosk: load_tma("bark_nvfp4_tma128_128x64_5s_f16_nosk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x128_5s_qkv_sk: load_tma("bark_nvfp4_tma128_128x128_5s_qkv_sk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x128_5s_qkv_f16_sk: load_tma("bark_nvfp4_tma128_128x128_5s_qkv_f16_sk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x128_5s_silu_q_sk: load_tma("bark_nvfp4_tma128_128x128_5s_silu_q_sk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x128_5s_silu_q_nosk: load_tma("bark_nvfp4_tma128_128x128_5s_silu_q_nosk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x128_5s_silu_h64_q_sk: load_tma("bark_nvfp4_tma128_128x128_5s_silu_h64_q_sk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x128_5s_silu_h64_q_nosk: load_tma("bark_nvfp4_tma128_128x128_5s_silu_h64_q_nosk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x128_5s_silu_rht16_q_sk: load_tma("bark_nvfp4_tma128_128x128_5s_silu_rht16_q_sk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x128_5s_silu_rht16_q_nosk: load_tma("bark_nvfp4_tma128_128x128_5s_silu_rht16_q_nosk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
            nvfp4_tma128_128x256_3s_bf16_nosk: load_tma("bark_nvfp4_tma128_128x256_3s_bf16_nosk_kernel", NVFP4_TMA128_128X256_3S_SMEM)?,
            nvfp4_tma128_128x256_3s_silu_q_nosk: load_tma("bark_nvfp4_tma128_128x256_3s_silu_q_nosk_kernel", NVFP4_TMA128_128X256_3S_SMEM)?,
            nvfp4_tma128_128x256_3s_silu_rht16_q_nosk: load_tma("bark_nvfp4_tma128_128x256_3s_silu_rht16_q_nosk_kernel", NVFP4_TMA128_128X256_3S_SMEM)?,
            nvfp4_tma128_128x256_3s_qkv_sk: load_tma("bark_nvfp4_tma128_128x256_3s_qkv_sk_kernel", NVFP4_TMA128_128X256_3S_SMEM)?,
            nvfp4_tma128_128x256_3s_qkv_f16_sk: load_tma("bark_nvfp4_tma128_128x256_3s_qkv_f16_sk_kernel", NVFP4_TMA128_128X256_3S_SMEM)?,
            nvfp4_tma128_128x64_5s_glu_nosk: load_tma("bark_nvfp4_tma128_128x64_5s_glu_nosk_kernel", NVFP4_TMA128_128X128_5S_SMEM)?,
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
        self.stft_mel_b(stream, pcm, raw_samples, pad_leading, window, tw_re, tw_im, mel_filters, out_mel, n_frames, valid_frames, 1)
    }

    pub fn stft_mel_b(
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
        batch: usize,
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
            .launch(&self.stft_mel, (n_frames as u32, batch as u32, 1), (256, 1, 1), 0, stream)
    }

    pub fn mel_norm(&self, stream: &Stream, mel: u64, valid_frames: usize) -> EResult<()> {
        self.mel_norm_b(stream, mel, valid_frames, valid_frames, 1)
    }

    pub fn mel_norm_b(
        &self,
        stream: &Stream,
        mel: u64,
        n_frames: usize,
        valid_frames: usize,
        batch: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(mel)
            .i(n_frames as i32)
            .i(valid_frames as i32)
            .launch(&self.mel_norm, (128, batch as u32, 1), (256, 1, 1), 0, stream)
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
        KernelArgs::new()
            .p(mel)
            .p(weight)
            .p(bias)
            .p(out)
            .i(t_mel as i32)
            .i(valid_mel as i32)
            .i(t1 as i32)
            .i(valid_t1 as i32)
            .launch(&self.sub_conv0, (t1 as u32, batch as u32, 1), (256, 1, 1), 0, stream)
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
            .launch(&self.sub_dw, (t_out as u32, ceil_div(c, 8), batch as u32), (256, 1, 1), 0, stream)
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
        KernelArgs::new()
            .p(inp)
            .p(out)
            .i(t as i32)
            .i(c as i32)
            .i(f as i32)
            .launch(&self.tcf_to_tfc, (ceil_div(c, 32), ceil_div(f, 16), t as u32), (256, 1, 1), 0, stream)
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
        KernelArgs::new()
            .p(inp)
            .p(bias)
            .p(out)
            .i(t as i32)
            .i(valid_t as i32)
            .i(c as i32)
            .i(f as i32)
            .launch(&self.tfc_to_tcf_bias_relu, (ceil_div(c, 32), ceil_div(f, 16), (batch * t) as u32), (256, 1, 1), 0, stream)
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
        self.mxfp8_quant_k64(stream, inp, q_out, s_out, m, k, 0, 0)
    }

    pub fn mxfp8_quant_k64(
        &self,
        stream: &Stream,
        inp: u64,
        q_out: u64,
        s_out: u64,
        m: usize,
        k: usize,
        s_out_k64: u64,
        m_pad_s: usize,
    ) -> EResult<()> {
        let blocks = m * (k / 32);
        // 4 threads/block -> 64 blocks per 256-thread CTA!
        KernelArgs::new()
            .p(inp)
            .p(q_out)
            .p(s_out)
            .i(m as i32)
            .i(k as i32)
            .p(s_out_k64)
            .i(m_pad_s as i32)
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

    pub fn tdt_greedy_decode_i8_bf16joint(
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
        joint_w_bf16: u64,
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
            .p(joint_w_bf16)
            .p(workspace)
            .p(out_tokens)
            .p(out_frames)
            .p(out_durs)
            .p(out_count)
            .launch(
                &self.tdt_greedy_decode_i8_bf16joint,
                (num_ctas.clamp(1, self.max_tdt_ctas), 1, 1),
                (512, 1, 1),
                0,
                stream,
            )
    }

    pub fn tdt_greedy_decode_i8_batched(
        &self,
        stream: &Stream,
        enc_proj_all: u64,
        t_stride: usize,
        t_enc: usize,
        h_dim: usize,
        vocab_size: usize,
        blank_id: usize,
        durations: &[u32],
        max_sym: usize,
        max_out_tokens: usize,
        ptrs_dev: u64,
        out_tokens_all: u64,
        out_frames_all: u64,
        out_durs_all: u64,
        out_count_all: u64,
        batch: usize,
    ) -> EResult<()> {
        let mut dur_packed = 0u64;
        for (i, &d) in durations.iter().take(8).enumerate() {
            dur_packed |= (d as u64 & 0xFF) << (i * 8);
        }
        KernelArgs::new()
            .p(enc_proj_all)
            .i(t_stride as i32)
            .i(t_enc as i32)
            .i(h_dim as i32)
            .i(vocab_size as i32)
            .i(blank_id as i32)
            .i(durations.len() as i32)
            .p(dur_packed)
            .i(max_sym as i32)
            .i(max_out_tokens as i32)
            .p(ptrs_dev)
            .p(out_tokens_all)
            .p(out_frames_all)
            .p(out_durs_all)
            .p(out_count_all)
            .launch(
                &self.tdt_greedy_decode_i8_batched,
                (batch as u32, 1, 1),
                (512, 1, 1),
                0,
                stream,
            )
    }

    pub fn mxfp8_tma_bf16(
        &self,
        stream: &Stream,
        variant: i32, // 0=auto, 1=128x128_3s, 2=128x128_2s, 3=64x128_3s, 4=64x64_4s, 5=128x256_2s
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_s: u64,
        b_s: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        resid_scale: f32,
    ) -> EResult<()> {
        let pick = if variant == 0 {
            if m >= 256 && n == 1024 && k >= 2048 {
                3
            } else if m >= 256 {
                1
            } else if n <= 1024 {
                4
            } else {
                3
            }
        } else {
            variant
        };
        let has_resid = resid_scale != 0.0;
        let (func, smem, bm, bn) = match (pick, has_resid) {
            (2, false) => (&self.mxfp8_tma_128x128_2s_bf16, MXFP8_TMA_128X128X128_2S_SMEM, 128usize, 128usize),
            (3, false) => (&self.mxfp8_tma_64x128_3s_bf16, MXFP8_TMA_64X128X128_3S_SMEM, 64, 128),
            (3, true) => (&self.mxfp8_tma_64x128_3s_resid, MXFP8_TMA_64X128X128_3S_SMEM, 64, 128),
            (4, false) => (&self.mxfp8_tma_64x64_4s_bf16, MXFP8_TMA_64X64X128_4S_SMEM, 64, 64),
            (4, true) => (&self.mxfp8_tma_64x64_4s_resid, MXFP8_TMA_64X64X128_4S_SMEM, 64, 64),
            (5, false) => (&self.mxfp8_tma_128x256_2s_bf16, MXFP8_TMA_128X256X128_2S_SMEM, 128, 256),
            (6, false) => (&self.mxfp8_tma_128x64_3s_bf16, MXFP8_TMA_128X64X128_3S_SMEM, 128, 64),
            (6, true) => (&self.mxfp8_tma_128x64_3s_resid, MXFP8_TMA_128X64X128_3S_SMEM, 128, 64),
            (_, true) => (&self.mxfp8_tma_128x128_3s_resid, MXFP8_TMA_128X128X128_3S_SMEM, 128, 128),
            _ => (&self.mxfp8_tma_128x128_3s_bf16, MXFP8_TMA_128X128X128_3S_SMEM, 128, 128),
        };
        let total_tiles = m.div_ceil(bm) * n.div_ceil(bn);
        let grid_x = (total_tiles as u32).clamp(1, self.max_tdt_ctas);
        let mut a_m = *a_map;
        let mut b_m = *b_map;
        let mut p_as = a_s;
        let mut p_bs = b_s;
        let mut p_c = c;
        let mut a_mi = m as i32;
        let mut a_ni = n as i32;
        let mut a_ki = k as i32;
        let mut a_rs = resid_scale;
        let mut params: [*mut std::ffi::c_void; 9] = [
            (&mut a_m as *mut CUtensorMap).cast(),
            (&mut b_m as *mut CUtensorMap).cast(),
            (&mut p_as as *mut u64).cast(),
            (&mut p_bs as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut a_mi as *mut i32).cast(),
            (&mut a_ni as *mut i32).cast(),
            (&mut a_ki as *mut i32).cast(),
            (&mut a_rs as *mut f32).cast(),
        ];
        func.launch((grid_x, 1, 1), (384, 1, 1), smem, Some(stream), &mut params)?;
        Ok(())
    }

    pub fn mxfp8_tma_silu_q(
        &self,
        stream: &Stream,
        variant: i32, // 0=auto, 1=128x128_3s, 3=64x128_3s, 5=128x256_2s
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_s: u64,
        b_s: u64,
        out_q: u64,
        out_s: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let pick = if variant == 0 {
            if m >= 256 { 1 } else { 3 }
        } else if variant == 3 || variant == 4 || variant == 5 || variant == 6 {
            variant
        } else {
            1
        };
        let (func, smem, bm, bn) = match pick {
            3 => (&self.mxfp8_tma_64x128_3s_silu_q, MXFP8_TMA_64X128X128_3S_SMEM, 64usize, 128usize),
            4 => (&self.mxfp8_tma_64x64_4s_silu_q, MXFP8_TMA_64X64X128_4S_SMEM, 64, 64),
            5 => (&self.mxfp8_tma_128x256_2s_silu_q, MXFP8_TMA_128X256X128_2S_SMEM, 128, 256),
            6 => (&self.mxfp8_tma_128x64_3s_silu_q, MXFP8_TMA_128X64X128_3S_SMEM, 128, 64),
            _ => (&self.mxfp8_tma_128x128_3s_silu_q, MXFP8_TMA_128X128X128_3S_SMEM, 128, 128),
        };
        let total_tiles = m.div_ceil(bm) * n.div_ceil(bn);
        let grid_x = (total_tiles as u32).clamp(1, self.max_tdt_ctas);
        let mut a_m = *a_map;
        let mut b_m = *b_map;
        let mut p_as = a_s;
        let mut p_bs = b_s;
        let mut p_oq = out_q;
        let mut p_os = out_s;
        let mut a_mi = m as i32;
        let mut a_ni = n as i32;
        let mut a_ki = k as i32;
        let mut params: [*mut std::ffi::c_void; 9] = [
            (&mut a_m as *mut CUtensorMap).cast(),
            (&mut b_m as *mut CUtensorMap).cast(),
            (&mut p_as as *mut u64).cast(),
            (&mut p_bs as *mut u64).cast(),
            (&mut p_oq as *mut u64).cast(),
            (&mut p_os as *mut u64).cast(),
            (&mut a_mi as *mut i32).cast(),
            (&mut a_ni as *mut i32).cast(),
            (&mut a_ki as *mut i32).cast(),
        ];
        func.launch((grid_x, 1, 1), (384, 1, 1), smem, Some(stream), &mut params)?;
        Ok(())
    }

    pub fn mxfp8_tma_qkv(
        &self,
        stream: &Stream,
        variant: i32, // 0=auto, 1=128x128_3s, 3=64x128_3s, 4=64x64_4s, 5=128x256_2s
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_s: u64,
        b_s: u64,
        out_q: u64,
        out_k: u64,
        out_v: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let pick = if variant == 0 {
            if m >= 256 { 1 } else { 3 }
        } else {
            variant
        };
        let (func, smem, bm, bn) = match pick {
            3 => (&self.mxfp8_tma_64x128_3s_qkv, MXFP8_TMA_64X128X128_3S_SMEM, 64usize, 128usize),
            4 => (&self.mxfp8_tma_64x64_4s_qkv, MXFP8_TMA_64X64X128_4S_SMEM, 64, 64),
            5 => (&self.mxfp8_tma_128x256_2s_qkv, MXFP8_TMA_128X256X128_2S_SMEM, 128, 256),
            6 => (&self.mxfp8_tma_128x64_3s_qkv, MXFP8_TMA_128X64X128_3S_SMEM, 128, 64),
            _ => (&self.mxfp8_tma_128x128_3s_qkv, MXFP8_TMA_128X128X128_3S_SMEM, 128, 128),
        };
        let total_tiles = m.div_ceil(bm) * n.div_ceil(bn);
        let grid_x = (total_tiles as u32).clamp(1, self.max_tdt_ctas);
        let mut a_m = *a_map;
        let mut b_m = *b_map;
        let mut p_as = a_s;
        let mut p_bs = b_s;
        let mut p_oq = out_q;
        let mut p_ok = out_k;
        let mut p_ov = out_v;
        let mut a_mi = m as i32;
        let mut a_ni = n as i32;
        let mut a_ki = k as i32;
        let mut params: [*mut std::ffi::c_void; 10] = [
            (&mut a_m as *mut CUtensorMap).cast(),
            (&mut b_m as *mut CUtensorMap).cast(),
            (&mut p_as as *mut u64).cast(),
            (&mut p_bs as *mut u64).cast(),
            (&mut p_oq as *mut u64).cast(),
            (&mut p_ok as *mut u64).cast(),
            (&mut p_ov as *mut u64).cast(),
            (&mut a_mi as *mut i32).cast(),
            (&mut a_ni as *mut i32).cast(),
            (&mut a_ki as *mut i32).cast(),
        ];
        func.launch((grid_x, 1, 1), (384, 1, 1), smem, Some(stream), &mut params)?;
        Ok(())
    }

    pub fn layernorm_mxfp8_d1024(
        &self,
        stream: &Stream,
        x: u64,
        gamma: u64,
        beta: u64,
        out_q: u64,
        out_s: u64,
        rows: usize,
        eps: f32,
    ) -> EResult<()> {
        self.layernorm_mxfp8_d1024_k64(stream, x, gamma, beta, out_q, out_s, rows, eps, 0, 0)
    }

    pub fn layernorm_mxfp8_d1024_k64(
        &self,
        stream: &Stream,
        x: u64,
        gamma: u64,
        beta: u64,
        out_q: u64,
        out_s: u64,
        rows: usize,
        eps: f32,
        out_s_k64: u64,
        m_pad_s: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(gamma)
            .p(beta)
            .p(out_q)
            .p(out_s)
            .i(rows as i32)
            .f(eps)
            .p(out_s_k64)
            .i(m_pad_s as i32)
            .launch(&self.ln_mxfp8_d1024, (rows as u32, 1, 1), (128, 1, 1), 0, stream)
    }

    pub fn residual_scale_layernorm_mxfp8_d1024(
        &self,
        stream: &Stream,
        x: u64,
        y: u64,
        gamma: u64,
        beta: u64,
        out_q: u64,
        out_s: u64,
        rows: usize,
        scale: f32,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(y)
            .p(gamma)
            .p(beta)
            .p(out_q)
            .p(out_s)
            .i(rows as i32)
            .f(scale)
            .f(eps)
            .launch(&self.resid_ln_mxfp8_d1024, (rows as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn layernorm_bf16_d1024_inplace(
        &self,
        stream: &Stream,
        x: u64,
        gamma: u64,
        beta: u64,
        rows: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(gamma)
            .p(beta)
            .i(rows as i32)
            .f(eps)
            .launch(&self.ln_bf16_d1024_inplace, (rows as u32, 1, 1), (128, 1, 1), 0, stream)
    }

    pub fn glu_conv_dw_bn_silu_fused(
        &self,
        stream: &Stream,
        u: u64,
        dw_w: u64,
        bn_scale: u64,
        bn_bias: u64,
        out_main: u64,
        out_s: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        k: usize,
        batch: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(u)
            .p(dw_w)
            .p(bn_scale)
            .p(bn_bias)
            .p(out_main)
            .p(out_s)
            .i(t as i32)
            .i(valid_t as i32)
            .i(c as i32)
            .i(k as i32)
            .launch(
                &self.glu_conv_dw_bn_silu_fused,
                (ceil_div(t, 8), ceil_div(c, 32), batch as u32),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn glu_conv_dw_bn_silu_fused_v2(
        &self,
        stream: &Stream,
        u: u64,
        dw_w: u64,
        bn_scale: u64,
        bn_bias: u64,
        out_main: u64,
        out_s: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        k: usize,
        batch: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(u)
            .p(dw_w)
            .p(bn_scale)
            .p(bn_bias)
            .p(out_main)
            .p(out_s)
            .i(t as i32)
            .i(valid_t as i32)
            .i(c as i32)
            .i(k as i32)
            .launch(
                &self.glu_conv_dw_bn_silu_fused_v2,
                (ceil_div(t, 32), ceil_div(c, 32), batch as u32),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rel_flash_attn_fused_bd_bf16(
        &self,
        stream: &Stream,
        q: u64,
        k: u64,
        v: u64,
        r: u64,
        bias_u: u64,
        bias_v: u64,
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
            .p(r)
            .p(bias_u)
            .p(bias_v)
            .p(out)
            .i(t as i32)
            .i(valid_t as i32)
            .i(h as i32)
            .f(scale_log2e)
            .launch(
                &self.rel_flash_attn_fused_bd_bf16,
                (ceil_div(valid_t, 64), h as u32, batch as u32),
                (128, 1, 1),
                FLASH_ATTN_SMEM,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rel_flash_attn_fused_bd_mxfp8(
        &self,
        stream: &Stream,
        q: u64,
        k: u64,
        v: u64,
        r: u64,
        bias_u: u64,
        bias_v: u64,
        out_q: u64,
        out_s: u64,
        t: usize,
        valid_t: usize,
        h: usize,
        scale_log2e: f32,
        batch: usize,
    ) -> EResult<()> {
        self.rel_flash_attn_fused_bd_mxfp8_k64(
            stream, q, k, v, r, bias_u, bias_v, out_q, out_s, t, valid_t, h, scale_log2e, batch, 0, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rel_flash_attn_fused_bd_mxfp8_k64(
        &self,
        stream: &Stream,
        q: u64,
        k: u64,
        v: u64,
        r: u64,
        bias_u: u64,
        bias_v: u64,
        out_q: u64,
        out_s: u64,
        t: usize,
        valid_t: usize,
        h: usize,
        scale_log2e: f32,
        batch: usize,
        out_s_k64: u64,
        m_pad_s: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q)
            .p(k)
            .p(v)
            .p(r)
            .p(bias_u)
            .p(bias_v)
            .p(out_q)
            .p(out_s)
            .i(t as i32)
            .i(valid_t as i32)
            .i(h as i32)
            .f(scale_log2e)
            .p(out_s_k64)
            .i(m_pad_s as i32)
            .launch(
                &self.rel_flash_attn_fused_bd_mxfp8,
                (ceil_div(valid_t, 64), h as u32, batch as u32),
                (128, 1, 1),
                FLASH_ATTN_SMEM,
                stream,
            )
    }

    pub fn bf16_to_fp16(
        &self,
        stream: &Stream,
        inp: u64,
        out: u64,
        n: usize,
    ) -> EResult<()> {
        let blocks = ceil_div(n, 256 * 8);
        KernelArgs::new()
            .p(inp)
            .p(out)
            .i(n as i32)
            .launch(&self.bf16_to_fp16, (blocks, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn levels2_repack_bfrag(
        &self,
        stream: &Stream,
        src: u64,
        dst: u64,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let total_lanes = (n / 8) * (k / 256) * 32;
        KernelArgs::new()
            .p(src)
            .p(dst)
            .i(n as i32)
            .i(k as i32)
            .launch(
                &self.levels2_repack_bfrag,
                (ceil_div(total_lanes, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn levels2_lut_to_prmt(
        &self,
        stream: &Stream,
        lut8: u64,
        out_prmt4: u64,
        n: usize,
        stride_u4: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(lut8)
            .p(out_prmt4)
            .i(n as i32)
            .i(stride_u4 as i32)
            .launch(
                &self.levels2_lut_to_prmt,
                (ceil_div(n, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn levels2_prmt_gemm(
        &self,
        stream: &Stream,
        variant: i32, // 0=auto, 1=128x128, 2=64x128, 3=64x64
        a: u64,
        w_packed: u64,
        w_lut_prmt: u64,
        lut_stride_u4: usize,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        act: i32,
    ) -> EResult<()> {
        let pick = if variant == 0 {
            if m >= 1024 && n >= 1024 {
                1
            } else {
                3
            }
        } else {
            variant
        };
        let (func, smem, bm, bn, thr) = match pick {
            2 => (&self.levels2_prmt_64x128, LEVELS2_PRMT_64X128_SMEM, 64usize, 128usize, 256u32),
            3 => (&self.levels2_prmt_64x64, LEVELS2_PRMT_64X64_SMEM, 64, 64, 128),
            4 => (&self.levels2_prmt_128x128_true, LEVELS2_PRMT_128X128_SMEM, 128, 128, 256),
            _ => (&self.levels2_prmt_128x128, LEVELS2_PRMT_128X128_SMEM, 128, 64, 128),
        };
        let gm = ceil_div(m, bm);
        let gn = ceil_div(n, bn);
        let grid = if gm >= 2 && gn >= 8 {
            (gm * gn, 1, 1)
        } else {
            (gn, gm, 1)
        };
        KernelArgs::new()
            .p(a)
            .p(w_packed)
            .p(w_lut_prmt)
            .i(lut_stride_u4 as i32)
            .p(c)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .i(act)
            .launch(func, grid, (thr, 1, 1), smem, stream)
    }

    pub fn subsampling_conv0_conv2_tfc_b(
        &self,
        stream: &Stream,
        mel: u64,
        w0: u64,
        b0: u64,
        w2: u64,
        b2: u64,
        out: u64,
        t_mel: usize,
        valid_mel: usize,
        t1: usize,
        valid_t1: usize,
        t2: usize,
        valid_t2: usize,
        batch: usize,
    ) -> EResult<()> {
        let grid = (ceil_div(t2, 2), batch as u32, 1);
        KernelArgs::new()
            .p(mel)
            .p(w0)
            .p(b0)
            .p(w2)
            .p(b2)
            .p(out)
            .i(t_mel as i32)
            .i(valid_mel as i32)
            .i(t1 as i32)
            .i(valid_t1 as i32)
            .i(t2 as i32)
            .i(valid_t2 as i32)
            .launch(&self.sub_conv0_conv2_tfc, grid, (128, 1, 1), 0, stream)
    }

    pub fn subsampling_conv5_tfc_dw_b(
        &self,
        stream: &Stream,
        inp: u64,
        weight: u64,
        bias: u64,
        out: u64,
        t2: usize,
        valid_t2: usize,
        t3: usize,
        valid_t3: usize,
        batch: usize,
    ) -> EResult<()> {
        let grid = (t3 as u32, batch as u32, 1);
        KernelArgs::new()
            .p(inp)
            .p(weight)
            .p(bias)
            .p(out)
            .i(t2 as i32)
            .i(valid_t2 as i32)
            .i(t3 as i32)
            .i(valid_t3 as i32)
            .launch(&self.sub_conv5_tfc_dw, grid, (256, 1, 1), 0, stream)
    }

    pub fn mxfp8_gemm_128x128x128_cpasync(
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
        let gm = ceil_div(m, 128);
        let gn = ceil_div(n, 128);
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
            .launch(
                &self.mxfp8_gemm_128x128x128,
                grid,
                (256, 1, 1),
                MXFP8_GEMM_128X128X128_SMEM,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stft_mel_sparse(
        &self,
        stream: &Stream,
        pcm: u64,
        raw_samples: usize,
        pad_leading: usize,
        window: u64,
        tw_re: u64,
        tw_im: u64,
        mel_filters_t: u64,
        mel_rng: u64,
        out_mel: u64,
        n_frames: usize,
        valid_frames: usize,
        batch: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(pcm)
            .i(raw_samples as i32)
            .i(pad_leading as i32)
            .p(window)
            .p(tw_re)
            .p(tw_im)
            .p(mel_filters_t)
            .p(mel_rng)
            .p(out_mel)
            .i(n_frames as i32)
            .i(valid_frames as i32)
            .launch(&self.stft_mel_sparse, (n_frames as u32, batch as u32, 1), (256, 1, 1), 0, stream)
    }

    pub fn mel_norm_fast(
        &self,
        stream: &Stream,
        mel: u64,
        n_frames: usize,
        valid_frames: usize,
        batch: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(mel)
            .i(n_frames as i32)
            .i(valid_frames as i32)
            .launch(&self.mel_norm_fast, (128, batch as u32, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_tma_bias(
        &self,
        stream: &Stream,
        variant: i32, // 1=128x128, 3=64x128, 6=128x64
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_s: u64,
        b_s: u64,
        bias: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let (func, smem, bm, bn) = match variant {
            1 => (&self.mxfp8_tma_128x128_3s_bias, MXFP8_TMA_128X128X128_3S_SMEM, 128usize, 128usize),
            6 => (&self.mxfp8_tma_128x64_3s_bias, MXFP8_TMA_128X64X128_3S_SMEM, 128, 64),
            _ => (&self.mxfp8_tma_64x128_3s_bias, MXFP8_TMA_64X128X128_3S_SMEM, 64, 128),
        };
        let total_tiles = m.div_ceil(bm) * n.div_ceil(bn);
        let grid_x = (total_tiles as u32).clamp(1, self.max_tdt_ctas);
        let mut a_m = *a_map;
        let mut b_m = *b_map;
        let mut p_as = a_s;
        let mut p_bs = b_s;
        let mut p_bias = bias;
        let mut p_c = c;
        let mut a_mi = m as i32;
        let mut a_ni = n as i32;
        let mut a_ki = k as i32;
        let mut params: [*mut std::ffi::c_void; 9] = [
            (&mut a_m as *mut CUtensorMap).cast(),
            (&mut b_m as *mut CUtensorMap).cast(),
            (&mut p_as as *mut u64).cast(),
            (&mut p_bs as *mut u64).cast(),
            (&mut p_bias as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut a_mi as *mut i32).cast(),
            (&mut a_ni as *mut i32).cast(),
            (&mut a_ki as *mut i32).cast(),
        ];
        func.launch((grid_x, 1, 1), (384, 1, 1), smem, Some(stream), &mut params)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_tma_bias_relu(
        &self,
        stream: &Stream,
        variant: i32, // 1=128x128, 3=64x128
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_s: u64,
        b_s: u64,
        bias: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let (func, smem, bm, bn) = match variant {
            1 => (&self.mxfp8_tma_128x128_3s_bias_relu, MXFP8_TMA_128X128X128_3S_SMEM, 128usize, 128usize),
            _ => (&self.mxfp8_tma_64x128_3s_bias_relu, MXFP8_TMA_64X128X128_3S_SMEM, 64, 128),
        };
        let total_tiles = m.div_ceil(bm) * n.div_ceil(bn);
        let grid_x = (total_tiles as u32).clamp(1, self.max_tdt_ctas);
        let mut a_m = *a_map;
        let mut b_m = *b_map;
        let mut p_as = a_s;
        let mut p_bs = b_s;
        let mut p_bias = bias;
        let mut p_c = c;
        let mut a_mi = m as i32;
        let mut a_ni = n as i32;
        let mut a_ki = k as i32;
        let mut params: [*mut std::ffi::c_void; 9] = [
            (&mut a_m as *mut CUtensorMap).cast(),
            (&mut b_m as *mut CUtensorMap).cast(),
            (&mut p_as as *mut u64).cast(),
            (&mut p_bs as *mut u64).cast(),
            (&mut p_bias as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut a_mi as *mut i32).cast(),
            (&mut a_ni as *mut i32).cast(),
            (&mut a_ki as *mut i32).cast(),
        ];
        func.launch((grid_x, 1, 1), (384, 1, 1), smem, Some(stream), &mut params)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_tma_128x64_glu(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_s: u64,
        b_s: u64,
        out_g: u64,
        m: usize,
        h: usize,
        k: usize,
    ) -> EResult<()> {
        let total_tiles = m.div_ceil(128) * h.div_ceil(64);
        let grid_x = (total_tiles as u32).clamp(1, self.max_tdt_ctas);
        let mut a_m = *a_map;
        let mut b_m = *b_map;
        let mut p_as = a_s;
        let mut p_bs = b_s;
        let mut p_og = out_g;
        let mut a_mi = m as i32;
        let mut a_hi = h as i32;
        let mut a_ki = k as i32;
        let mut params: [*mut std::ffi::c_void; 8] = [
            (&mut a_m as *mut CUtensorMap).cast(),
            (&mut b_m as *mut CUtensorMap).cast(),
            (&mut p_as as *mut u64).cast(),
            (&mut p_bs as *mut u64).cast(),
            (&mut p_og as *mut u64).cast(),
            (&mut a_mi as *mut i32).cast(),
            (&mut a_hi as *mut i32).cast(),
            (&mut a_ki as *mut i32).cast(),
        ];
        self.mxfp8_tma_128x64_3s_glu.launch(
            (grid_x, 1, 1),
            (384, 1, 1),
            MXFP8_TMA_128X64X128_3S_GLU_SMEM,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_tma_m129_bf16(
        &self,
        stream: &Stream,
        use_bn32: bool,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_q: u64,
        a_s: u64,
        b_s: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        resid_scale: f32,
    ) -> EResult<()> {
        let has_resid = resid_scale != 0.0;
        let (func, smem, bn) = match (use_bn32, has_resid) {
            (true, false) => (&self.mxfp8_tma_128x32_3s_m129_bf16, MXFP8_TMA_128X32X128_3S_SMEM, 32usize),
            (true, true) => (&self.mxfp8_tma_128x32_3s_m129_resid, MXFP8_TMA_128X32X128_3S_SMEM, 32),
            (false, true) => (&self.mxfp8_tma_128x64_3s_m129_resid, MXFP8_TMA_128X64X128_3S_SMEM, 64),
            (false, false) => (&self.mxfp8_tma_128x64_3s_m129_bf16, MXFP8_TMA_128X64X128_3S_SMEM, 64),
        };
        let grid_x = (n.div_ceil(bn) as u32).clamp(1, self.max_tdt_ctas);
        let mut a_m = *a_map;
        let mut b_m = *b_map;
        let mut p_aq = a_q;
        let mut p_as = a_s;
        let mut p_bs = b_s;
        let mut p_c = c;
        let mut a_mi = m as i32;
        let mut a_ni = n as i32;
        let mut a_ki = k as i32;
        let mut a_rs = resid_scale;
        let mut params: [*mut std::ffi::c_void; 10] = [
            (&mut a_m as *mut CUtensorMap).cast(),
            (&mut b_m as *mut CUtensorMap).cast(),
            (&mut p_aq as *mut u64).cast(),
            (&mut p_as as *mut u64).cast(),
            (&mut p_bs as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut a_mi as *mut i32).cast(),
            (&mut a_ni as *mut i32).cast(),
            (&mut a_ki as *mut i32).cast(),
            (&mut a_rs as *mut f32).cast(),
        ];
        let thr = if use_bn32 { 256u32 } else { 384u32 };
        func.launch((grid_x, 1, 1), (thr, 1, 1), smem, Some(stream), &mut params)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_tma_m129_silu_q(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_q: u64,
        a_s: u64,
        b_s: u64,
        out_q: u64,
        out_s: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let grid_x = (n.div_ceil(64) as u32).clamp(1, self.max_tdt_ctas);
        let mut a_m = *a_map;
        let mut b_m = *b_map;
        let mut p_aq = a_q;
        let mut p_as = a_s;
        let mut p_bs = b_s;
        let mut p_oq = out_q;
        let mut p_os = out_s;
        let mut a_mi = m as i32;
        let mut a_ni = n as i32;
        let mut a_ki = k as i32;
        let mut params: [*mut std::ffi::c_void; 10] = [
            (&mut a_m as *mut CUtensorMap).cast(),
            (&mut b_m as *mut CUtensorMap).cast(),
            (&mut p_aq as *mut u64).cast(),
            (&mut p_as as *mut u64).cast(),
            (&mut p_bs as *mut u64).cast(),
            (&mut p_oq as *mut u64).cast(),
            (&mut p_os as *mut u64).cast(),
            (&mut a_mi as *mut i32).cast(),
            (&mut a_ni as *mut i32).cast(),
            (&mut a_ki as *mut i32).cast(),
        ];
        self.mxfp8_tma_128x64_3s_m129_silu_q.launch(
            (grid_x, 1, 1),
            (384, 1, 1),
            MXFP8_TMA_128X64X128_3S_SMEM,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_tma_m129_qkv(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_q: u64,
        a_s: u64,
        b_s: u64,
        out_q: u64,
        out_k: u64,
        out_v: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let grid_x = (n.div_ceil(64) as u32).clamp(1, self.max_tdt_ctas);
        let mut a_m = *a_map;
        let mut b_m = *b_map;
        let mut p_aq = a_q;
        let mut p_as = a_s;
        let mut p_bs = b_s;
        let mut p_oq = out_q;
        let mut p_ok = out_k;
        let mut p_ov = out_v;
        let mut a_mi = m as i32;
        let mut a_ni = n as i32;
        let mut a_ki = k as i32;
        let mut params: [*mut std::ffi::c_void; 11] = [
            (&mut a_m as *mut CUtensorMap).cast(),
            (&mut b_m as *mut CUtensorMap).cast(),
            (&mut p_aq as *mut u64).cast(),
            (&mut p_as as *mut u64).cast(),
            (&mut p_bs as *mut u64).cast(),
            (&mut p_oq as *mut u64).cast(),
            (&mut p_ok as *mut u64).cast(),
            (&mut p_ov as *mut u64).cast(),
            (&mut a_mi as *mut i32).cast(),
            (&mut a_ni as *mut i32).cast(),
            (&mut a_ki as *mut i32).cast(),
        ];
        self.mxfp8_tma_128x64_3s_m129_qkv.launch(
            (grid_x, 1, 1),
            (384, 1, 1),
            MXFP8_TMA_128X64X128_3S_SMEM,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_out_ff1_mxfp8_d1024(
        &self,
        stream: &Stream,
        x: u64,
        g_out: u64,
        b_out: u64,
        g_ff1: u64,
        b_ff1: u64,
        out_q: u64,
        out_s: u64,
        rows: usize,
        eps: f32,
    ) -> EResult<()> {
        self.layernorm_out_ff1_mxfp8_d1024_k64(stream, x, g_out, b_out, g_ff1, b_ff1, out_q, out_s, rows, eps, 0, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_out_ff1_mxfp8_d1024_k64(
        &self,
        stream: &Stream,
        x: u64,
        g_out: u64,
        b_out: u64,
        g_ff1: u64,
        b_ff1: u64,
        out_q: u64,
        out_s: u64,
        rows: usize,
        eps: f32,
        out_s_k64: u64,
        m_pad_s: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x).p(g_out).p(b_out).p(g_ff1).p(b_ff1).p(out_q).p(out_s).i(rows as i32).f(eps)
            .p(out_s_k64).i(m_pad_s as i32)
            .launch(&self.ln_out_ff1_mxfp8_d1024, (rows as u32, 1, 1), (128, 1, 1), 0, stream)
    }

    pub fn layernorm_bf16_fp16_d1024(
        &self,
        stream: &Stream,
        x: u64,
        gamma: u64,
        beta: u64,
        out_f16: u64,
        rows: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x).p(gamma).p(beta).p(out_f16).i(rows as i32).f(eps)
            .launch(&self.ln_bf16_fp16_d1024, (rows as u32, 1, 1), (128, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn residual_scale_layernorm_fp16_d1024(
        &self,
        stream: &Stream,
        x: u64,
        y: u64,
        gamma: u64,
        beta: u64,
        out_f16: u64,
        rows: usize,
        scale: f32,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x).p(y).p(gamma).p(beta).p(out_f16).i(rows as i32).f(scale).f(eps)
            .launch(&self.resid_ln_fp16_d1024, (rows as u32, 1, 1), (128, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resid_ln_out_ff1_fp16_d1024(
        &self,
        stream: &Stream,
        x: u64,
        y: u64,
        g_out: u64,
        b_out: u64,
        g_ff1: u64,
        b_ff1: u64,
        out_f16: u64,
        rows: usize,
        scale: f32,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x).p(y).p(g_out).p(b_out).p(g_ff1).p(b_ff1).p(out_f16).i(rows as i32).f(scale).f(eps)
            .launch(&self.resid_ln_out_ff1_fp16_d1024, (rows as u32, 1, 1), (128, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glu_conv_dw_bn_silu_fused_v3(
        &self,
        stream: &Stream,
        u: u64,
        dw_w: u64,
        bn_scale: u64,
        bn_bias: u64,
        out_main: u64,
        out_s: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        k: usize,
        batch: usize,
        out_mode: i32,
        pre_glu: bool,
    ) -> EResult<()> {
        self.glu_conv_dw_bn_silu_fused_v3_k64(
            stream, u, dw_w, bn_scale, bn_bias, out_main, out_s, t, valid_t, c, k, batch, out_mode, pre_glu, 0, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glu_conv_dw_bn_silu_fused_v3_k64(
        &self,
        stream: &Stream,
        u: u64,
        dw_w: u64,
        bn_scale: u64,
        bn_bias: u64,
        out_main: u64,
        out_s: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        k: usize,
        batch: usize,
        out_mode: i32,
        pre_glu: bool,
        out_s_k64: u64,
        m_pad_s: usize,
    ) -> EResult<()> {
        let grid_t = if t > 64 && t % 64 == 1 {
            (t / 64) as u32
        } else {
            ceil_div(t, 64)
        };
        KernelArgs::new()
            .p(u).p(dw_w).p(bn_scale).p(bn_bias).p(out_main).p(out_s)
            .i(t as i32).i(valid_t as i32).i(c as i32).i(k as i32)
            .i(out_mode).i(i32::from(pre_glu))
            .p(out_s_k64).i(m_pad_s as i32)
            .launch(&self.glu_conv_dw_bn_silu_fused_v3, (grid_t, ceil_div(c, 32), batch as u32), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn subsampling_conv0_conv2_conv3_tfc_b(
        &self,
        stream: &Stream,
        mel: u64,
        w0: u64,
        b0: u64,
        w2: u64,
        b2: u64,
        w3: u64,
        b3: u64,
        out: u64,
        t_mel: usize,
        valid_mel: usize,
        t1: usize,
        valid_t1: usize,
        t2: usize,
        valid_t2: usize,
        batch: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(mel).p(w0).p(b0).p(w2).p(b2).p(w3).p(b3).p(out)
            .i(t_mel as i32).i(valid_mel as i32).i(t1 as i32).i(valid_t1 as i32).i(t2 as i32).i(valid_t2 as i32)
            .launch(&self.sub_conv0_conv2_conv3_tfc, (t2 as u32, batch as u32, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fa4_pack_kvr(
        &self,
        stream: &Stream,
        k: u64,
        v: u64,
        r: u64,
        k_q: u64,
        k_s: u64,
        v_q: u64,
        v_lv: u64,
        v_iv: u64,
        r_q: u64,
        r_s: u64,
        t: usize,
        valid_t: usize,
        t_pad: usize,
        h: usize,
        batch: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(k).p(v).p(r).p(k_q).p(k_s).p(v_q).p(v_lv).p(v_iv).p(r_q).p(r_s)
            .i(t as i32).i(valid_t as i32).i(t_pad as i32).i(h as i32).i(batch as i32)
            .launch(&self.fa4_pack_kvr, (ceil_div(t_pad, 64), h as u32, (batch + 1) as u32), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rel_fa4_qmma_tma_b128(
        &self,
        stream: &Stream,
        ep_mxfp8: bool,
        q: u64,
        bias_u: u64,
        bias_v: u64,
        k_map: &CUtensorMap,
        v_map: &CUtensorMap,
        r_map: &CUtensorMap,
        k_s: u64,
        v_lv: u64,
        v_iv: u64,
        r_s: u64,
        out_main: u64,
        out_s: u64,
        t: usize,
        valid_t: usize,
        t_pad: usize,
        h: usize,
        scale_log2e: f32,
        batch: usize,
    ) -> EResult<()> {
        let grid_q = if valid_t == 129 { 1u32 } else { ceil_div(valid_t, 128) };
        let mut p_q = q;
        let mut p_bu = bias_u;
        let mut p_bv = bias_v;
        let mut km = *k_map;
        let mut vm = *v_map;
        let mut rm = *r_map;
        let mut p_ks = k_s;
        let mut p_vlv = v_lv;
        let mut p_viv = v_iv;
        let mut p_rs = r_s;
        let mut p_om = out_main;
        let mut p_os = out_s;
        let mut a_t = t as i32;
        let mut a_vt = valid_t as i32;
        let mut a_tp = t_pad as i32;
        let mut a_h = h as i32;
        let mut a_sc = scale_log2e;
        if ep_mxfp8 {
            let mut params: [*mut std::ffi::c_void; 17] = [
                (&mut p_q as *mut u64).cast(),
                (&mut p_bu as *mut u64).cast(),
                (&mut p_bv as *mut u64).cast(),
                (&mut km as *mut CUtensorMap).cast(),
                (&mut vm as *mut CUtensorMap).cast(),
                (&mut rm as *mut CUtensorMap).cast(),
                (&mut p_ks as *mut u64).cast(),
                (&mut p_vlv as *mut u64).cast(),
                (&mut p_viv as *mut u64).cast(),
                (&mut p_rs as *mut u64).cast(),
                (&mut p_om as *mut u64).cast(),
                (&mut p_os as *mut u64).cast(),
                (&mut a_t as *mut i32).cast(),
                (&mut a_vt as *mut i32).cast(),
                (&mut a_tp as *mut i32).cast(),
                (&mut a_h as *mut i32).cast(),
                (&mut a_sc as *mut f32).cast(),
            ];
            self.rel_fa4_qmma_tma_b128_mxfp8.launch(
                (grid_q, h as u32, batch as u32),
                (384, 1, 1),
                FA4_QMMA_TMA_B128_SMEM,
                Some(stream),
                &mut params,
            )?;
        } else {
            let mut params: [*mut std::ffi::c_void; 16] = [
                (&mut p_q as *mut u64).cast(),
                (&mut p_bu as *mut u64).cast(),
                (&mut p_bv as *mut u64).cast(),
                (&mut km as *mut CUtensorMap).cast(),
                (&mut vm as *mut CUtensorMap).cast(),
                (&mut rm as *mut CUtensorMap).cast(),
                (&mut p_ks as *mut u64).cast(),
                (&mut p_vlv as *mut u64).cast(),
                (&mut p_viv as *mut u64).cast(),
                (&mut p_rs as *mut u64).cast(),
                (&mut p_om as *mut u64).cast(),
                (&mut a_t as *mut i32).cast(),
                (&mut a_vt as *mut i32).cast(),
                (&mut a_tp as *mut i32).cast(),
                (&mut a_h as *mut i32).cast(),
                (&mut a_sc as *mut f32).cast(),
            ];
            self.rel_fa4_qmma_tma_b128_bf16.launch(
                (grid_q, h as u32, batch as u32),
                (384, 1, 1),
                FA4_QMMA_TMA_B128_SMEM,
                Some(stream),
                &mut params,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rel_fa4_hmma_tma_b128(
        &self,
        stream: &Stream,
        ep_mxfp8: bool,
        q: u64,
        bias_u: u64,
        bias_v: u64,
        k_map: &CUtensorMap,
        v_map: &CUtensorMap,
        r_map: &CUtensorMap,
        out_main: u64,
        out_s: u64,
        t: usize,
        valid_t: usize,
        h: usize,
        scale_log2e: f32,
        batch: usize,
    ) -> EResult<()> {
        self.rel_fa4_hmma_tma_b128_k64(
            stream, ep_mxfp8, q, bias_u, bias_v, k_map, v_map, r_map, out_main, out_s, t, valid_t, h, scale_log2e, batch, 0, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rel_fa4_hmma_tma_b128_k64(
        &self,
        stream: &Stream,
        ep_mxfp8: bool,
        q: u64,
        bias_u: u64,
        bias_v: u64,
        k_map: &CUtensorMap,
        v_map: &CUtensorMap,
        r_map: &CUtensorMap,
        out_main: u64,
        out_s: u64,
        t: usize,
        valid_t: usize,
        h: usize,
        scale_log2e: f32,
        batch: usize,
        out_s_k64: u64,
        m_pad_s: usize,
    ) -> EResult<()> {
        let grid_q = if valid_t == 129 { 1u32 } else { ceil_div(valid_t, 128) };
        let mut p_q = q;
        let mut p_bu = bias_u;
        let mut p_bv = bias_v;
        let mut km = *k_map;
        let mut vm = *v_map;
        let mut rm = *r_map;
        let mut p_om = out_main;
        let mut p_os = out_s;
        let mut a_t = t as i32;
        let mut a_vt = valid_t as i32;
        let mut a_h = h as i32;
        let mut a_sc = scale_log2e;
        let mut p_osk64 = out_s_k64;
        let mut a_mpad = m_pad_s as i32;
        if ep_mxfp8 {
            let mut params: [*mut std::ffi::c_void; 14] = [
                (&mut p_q as *mut u64).cast(),
                (&mut p_bu as *mut u64).cast(),
                (&mut p_bv as *mut u64).cast(),
                (&mut km as *mut CUtensorMap).cast(),
                (&mut vm as *mut CUtensorMap).cast(),
                (&mut rm as *mut CUtensorMap).cast(),
                (&mut p_om as *mut u64).cast(),
                (&mut p_os as *mut u64).cast(),
                (&mut a_t as *mut i32).cast(),
                (&mut a_vt as *mut i32).cast(),
                (&mut a_h as *mut i32).cast(),
                (&mut a_sc as *mut f32).cast(),
                (&mut p_osk64 as *mut u64).cast(),
                (&mut a_mpad as *mut i32).cast(),
            ];
            self.rel_fa4_hmma_tma_b128_mxfp8.launch(
                (grid_q, h as u32, batch as u32),
                (384, 1, 1),
                FA4_HMMA_TMA_B128_SMEM,
                Some(stream),
                &mut params,
            )?;
        } else {
            let mut params: [*mut std::ffi::c_void; 11] = [
                (&mut p_q as *mut u64).cast(),
                (&mut p_bu as *mut u64).cast(),
                (&mut p_bv as *mut u64).cast(),
                (&mut km as *mut CUtensorMap).cast(),
                (&mut vm as *mut CUtensorMap).cast(),
                (&mut rm as *mut CUtensorMap).cast(),
                (&mut p_om as *mut u64).cast(),
                (&mut a_t as *mut i32).cast(),
                (&mut a_vt as *mut i32).cast(),
                (&mut a_h as *mut i32).cast(),
                (&mut a_sc as *mut f32).cast(),
            ];
            self.rel_fa4_hmma_tma_b128_bf16.launch(
                (grid_q, h as u32, batch as u32),
                (384, 1, 1),
                FA4_HMMA_TMA_B128_SMEM,
                Some(stream),
                &mut params,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rel_fa4_qmma_b16(
        &self,
        stream: &Stream,
        ep_mxfp8: bool,
        q: u64,
        bias_u: u64,
        bias_v: u64,
        k_q: u64,
        k_s: u64,
        v_q: u64,
        v_lv: u64,
        v_iv: u64,
        r_q: u64,
        r_s: u64,
        out_main: u64,
        out_s: u64,
        t: usize,
        valid_t: usize,
        t_pad: usize,
        h: usize,
        scale_log2e: f32,
        batch: usize,
    ) -> EResult<()> {
        let grid = (ceil_div(valid_t, 16), h as u32, batch as u32);
        if ep_mxfp8 {
            KernelArgs::new()
                .p(q).p(bias_u).p(bias_v).p(k_q).p(k_s).p(v_q).p(v_lv).p(v_iv).p(r_q).p(r_s)
                .p(out_main).p(out_s).i(t as i32).i(valid_t as i32).i(t_pad as i32).i(h as i32).f(scale_log2e)
                .launch(&self.rel_fa4_qmma_b16_mxfp8, grid, (32, 1, 1), 0, stream)
        } else {
            KernelArgs::new()
                .p(q).p(bias_u).p(bias_v).p(k_q).p(k_s).p(v_q).p(v_lv).p(v_iv).p(r_q).p(r_s)
                .p(out_main).i(t as i32).i(valid_t as i32).i(t_pad as i32).i(h as i32).f(scale_log2e)
                .launch(&self.rel_fa4_qmma_b16_bf16, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tdt_greedy_decode_i8_batch_imma(
        &self,
        stream: &Stream,
        enc_proj_all: u64,
        t_stride: usize,
        t_enc: usize,
        h_dim: usize,
        vocab_size: usize,
        blank_id: usize,
        durations: &[u32],
        max_sym: usize,
        max_out_tokens: usize,
        ptrs_dev: u64,
        workspace: u64,
        out_tokens_all: u64,
        out_frames_all: u64,
        out_durs_all: u64,
        out_count_all: u64,
        batch: usize,
    ) -> EResult<()> {
        let mut dur_packed = 0u64;
        for (i, &d) in durations.iter().take(8).enumerate() {
            dur_packed |= (d as u64 & 0xFF) << (i * 8);
        }
        let use_v2 = std::env::var("BARK_DEC_V2").as_deref() != Ok("0");
        let func = if use_v2 {
            &self.tdt_greedy_decode_i8_batch_imma_v2
        } else {
            &self.tdt_greedy_decode_i8_batch_imma
        };
        KernelArgs::new()
            .p(enc_proj_all).i(t_stride as i32).i(t_enc as i32).i(h_dim as i32)
            .i(vocab_size as i32).i(blank_id as i32).i(durations.len() as i32)
            .p(dur_packed).i(max_sym as i32).i(max_out_tokens as i32)
            .p(ptrs_dev).p(workspace)
            .p(out_tokens_all).p(out_frames_all).p(out_durs_all).p(out_count_all)
            .i(batch as i32)
            .launch(
                func,
                (self.max_tdt_ctas.min(48), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn pack_sf_k64(
        &self,
        stream: &Stream,
        src: u64,
        dst: u64,
        rows: usize,
        pad_rows: usize,
        k: usize,
    ) -> EResult<()> {
        let total = (k / 64) * pad_rows;
        KernelArgs::new()
            .p(src).p(dst).i(rows as i32).i(pad_rows as i32).i(k as i32)
            .launch(&self.pack_sf_k64, (ceil_div(total, 256), 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn levels2_repack_w_k64(
        &self,
        stream: &Stream,
        src_bfrag: u64,
        dst_wk64: u64,
        n: usize,
        k: usize,
        bn: usize,
    ) -> EResult<()> {
        let total = (n / 8) * (k / 256) * 32 * 8;
        KernelArgs::new()
            .p(src_bfrag).p(dst_wk64).i(n as i32).i(k as i32).i(bn as i32)
            .launch(&self.levels2_repack_w_k64, (ceil_div(total, 256), 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_tma64_bf16(
        &self,
        stream: &Stream,
        use_sk: bool,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        c: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
        resid_scale: f32,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_c = c;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_rs = resid_scale;
        let mut params: [*mut std::ffi::c_void; 11] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(),
            (&mut p_bsp as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
            (&mut a_rs as *mut f32).cast(),
        ];
        let func = if resid_scale != 0.0 {
            &self.mxfp8_tma64_128x128_5s_resid_sk
        } else if use_sk {
            &self.mxfp8_tma64_128x128_5s_bf16_sk
        } else {
            &self.mxfp8_tma64_128x128_5s_bf16_nosk
        };
        Ok(func.launch((self.max_tdt_ctas.min(48), 1, 1), (384, 1, 1), MXFP8_TMA64_128X128_5S_SMEM, Some(stream), &mut params)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_tma64_qkv(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        q: u64,
        kc: u64,
        v: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_v = v;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut params: [*mut std::ffi::c_void; 12] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(),
            (&mut p_bsp as *mut u64).cast(),
            (&mut p_q as *mut u64).cast(),
            (&mut p_kc as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
        ];
        self.mxfp8_tma64_128x128_5s_qkv_sk.launch(
            (self.max_tdt_ctas.min(48), 1, 1),
            (384, 1, 1),
            MXFP8_TMA64_128X128_5S_SMEM,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_tma64_silu_q(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        out_q: u64,
        out_s: u64,
        out_s_k64: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_oq = out_q;
        let mut p_os = out_s;
        let mut p_os64 = out_s_k64;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut params: [*mut std::ffi::c_void; 10] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(),
            (&mut p_bsp as *mut u64).cast(),
            (&mut p_oq as *mut u64).cast(),
            (&mut p_os as *mut u64).cast(),
            (&mut p_os64 as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
        ];
        self.mxfp8_tma64_128x256_3s_silu_q_nosk.launch(
            (self.max_tdt_ctas.min(48), 1, 1),
            (384, 1, 1),
            MXFP8_TMA64_128X256_3S_SMEM,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn levels2_tma_bf16(
        &self,
        stream: &Stream,
        use_sk: bool,
        a_map: &CUtensorMap,
        w_k64: u64,
        lut_prmt4: u64,
        lut_stride_u4: usize,
        c: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
        resid_scale: f32,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut p_w = w_k64;
        let mut p_lut = lut_prmt4;
        let mut a_ls = lut_stride_u4 as i32;
        let mut p_c = c;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_rs = resid_scale;
        let mut params: [*mut std::ffi::c_void; 11] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut p_w as *mut u64).cast(),
            (&mut p_lut as *mut u64).cast(),
            (&mut a_ls as *mut i32).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
            (&mut a_rs as *mut f32).cast(),
        ];
        let func = if resid_scale != 0.0 {
            &self.levels2_tma_128x128_4s_resid_sk
        } else if use_sk {
            &self.levels2_tma_128x128_4s_bf16_sk
        } else {
            &self.levels2_tma_128x128_4s_bf16_nosk
        };
        Ok(func.launch((self.max_tdt_ctas.min(48), 1, 1), (384, 1, 1), LEVELS2_TMA_128X128_4S_SMEM, Some(stream), &mut params)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn levels2_tma_silu16(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        w_k64: u64,
        lut_prmt4: u64,
        lut_stride_u4: usize,
        c: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut p_w = w_k64;
        let mut p_lut = lut_prmt4;
        let mut a_ls = lut_stride_u4 as i32;
        let mut p_c = c;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut params: [*mut std::ffi::c_void; 10] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut p_w as *mut u64).cast(),
            (&mut p_lut as *mut u64).cast(),
            (&mut a_ls as *mut i32).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
        ];
        let ctas = self.max_tdt_ctas.min(48) as usize;
        let total_tiles = m.div_ceil(128) * n.div_ceil(128);
        let func = if total_tiles >= ctas && total_tiles.is_multiple_of(ctas) {
            &self.levels2_tma_128x128_4s_silu16_nosk
        } else {
            &self.levels2_tma_128x128_4s_silu16_sk
        };
        func.launch(
            (ctas as u32, 1, 1),
            (384, 1, 1),
            LEVELS2_TMA_128X128_4S_SMEM,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_tma64_128x64_glu(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map64: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        out_g: u64,
        m: usize,
        h: usize,
        k: usize,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map64;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_out = out_g;
        let mut a_m = m as i32;
        let mut a_h = h as i32;
        let mut a_k = k as i32;
        let mut params: [*mut std::ffi::c_void; 8] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(),
            (&mut p_bsp as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_h as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
        ];
        let total = m.div_ceil(128) * h.div_ceil(64);
        let grid = (total as u32).min(self.max_tdt_ctas.min(48));
        Ok(self.mxfp8_tma64_128x64_5s_glu_nosk.launch((grid, 1, 1), (384, 1, 1), MXFP8_TMA64_128X128_5S_SMEM, Some(stream), &mut params)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn levels2_tma_128x64_glu(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        w_k64: u64,
        lut_prmt4: u64,
        lut_stride_u4: usize,
        out_g: u64,
        m: usize,
        h: usize,
        k: usize,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut p_w = w_k64;
        let mut p_lut = lut_prmt4;
        let mut a_ls = lut_stride_u4 as i32;
        let mut p_out = out_g;
        let mut a_m = m as i32;
        let mut a_h = h as i32;
        let mut a_k = k as i32;
        let mut params: [*mut std::ffi::c_void; 8] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut p_w as *mut u64).cast(),
            (&mut p_lut as *mut u64).cast(),
            (&mut a_ls as *mut i32).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_h as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
        ];
        let total = m.div_ceil(128) * h.div_ceil(64);
        let grid = (total as u32).min(self.max_tdt_ctas.min(48));
        Ok(self.levels2_tma_128x64_4s_glu_nosk.launch((grid, 1, 1), (384, 1, 1), LEVELS2_TMA_128X128_4S_SMEM, Some(stream), &mut params)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn levels2_tma_qkv(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        w_k64: u64,
        lut_prmt4: u64,
        lut_stride_u4: usize,
        q: u64,
        kc: u64,
        v: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut p_w = w_k64;
        let mut p_lut = lut_prmt4;
        let mut a_ls = lut_stride_u4 as i32;
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_v = v;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut params: [*mut std::ffi::c_void; 12] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut p_w as *mut u64).cast(),
            (&mut p_lut as *mut u64).cast(),
            (&mut a_ls as *mut i32).cast(),
            (&mut p_q as *mut u64).cast(),
            (&mut p_kc as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
        ];
        self.levels2_tma_128x128_4s_qkv_sk.launch(
            (self.max_tdt_ctas.min(48), 1, 1),
            (384, 1, 1),
            LEVELS2_TMA_128X128_4S_SMEM,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_tma64_qkv_f16(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        q: u64,
        kc: u64,
        v: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_v = v;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut params: [*mut std::ffi::c_void; 12] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(),
            (&mut p_bsp as *mut u64).cast(),
            (&mut p_q as *mut u64).cast(),
            (&mut p_kc as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
        ];
        Ok(self.mxfp8_tma64_128x128_5s_qkv_f16_sk.launch(
            (self.max_tdt_ctas.min(48), 1, 1),
            (384, 1, 1),
            MXFP8_TMA64_128X128_5S_SMEM,
            Some(stream),
            &mut params,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_tma64_64x64_f16(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        c: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_c = c;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut params: [*mut std::ffi::c_void; 10] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(),
            (&mut p_bsp as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
        ];
        Ok(self.mxfp8_tma64_64x64_6s_f16_sk.launch(
            (self.max_tdt_ctas.min(48), 1, 1),
            (384, 1, 1),
            MXFP8_TMA64_64X64_6S_SMEM,
            Some(stream),
            &mut params,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn levels2_tma_qkv_f16(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        w_k64: u64,
        lut_prmt4: u64,
        lut_stride_u4: usize,
        q: u64,
        kc: u64,
        v: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut p_w = w_k64;
        let mut p_lut = lut_prmt4;
        let mut a_ls = lut_stride_u4 as i32;
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_v = v;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut params: [*mut std::ffi::c_void; 12] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut p_w as *mut u64).cast(),
            (&mut p_lut as *mut u64).cast(),
            (&mut a_ls as *mut i32).cast(),
            (&mut p_q as *mut u64).cast(),
            (&mut p_kc as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
        ];
        Ok(self.levels2_tma_128x128_4s_qkv_f16_sk.launch(
            (self.max_tdt_ctas.min(48), 1, 1),
            (384, 1, 1),
            LEVELS2_TMA_128X128_4S_SMEM,
            Some(stream),
            &mut params,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn levels2_tma_f16(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        w_k64: u64,
        lut_prmt4: u64,
        lut_stride_u4: usize,
        c: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut p_w = w_k64;
        let mut p_lut = lut_prmt4;
        let mut a_ls = lut_stride_u4 as i32;
        let mut p_c = c;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut params: [*mut std::ffi::c_void; 10] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut p_w as *mut u64).cast(),
            (&mut p_lut as *mut u64).cast(),
            (&mut a_ls as *mut i32).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
        ];
        Ok(self.levels2_tma_128x128_4s_f16_sk.launch(
            (self.max_tdt_ctas.min(48), 1, 1),
            (384, 1, 1),
            LEVELS2_TMA_128X128_4S_SMEM,
            Some(stream),
            &mut params,
        )?)
    }

    /// Lossless HMMA.F16.F16 Rel-Pos FA4 (no_tail b128 + optional standalone vec16 tail).
    /// `ep_mode`: 0=BF16, 1=MXFP8, 2=clamped FP16.
    #[allow(clippy::too_many_arguments)]
    pub fn rel_fa4_f16(
        &self,
        stream: &Stream,
        ep_mode: i32,
        q: u64,
        k_ptr: u64,
        v_ptr: u64,
        r_ptr: u64,
        bu_f16: u64,
        bv_f16: u64,
        k_map: &CUtensorMap,
        v_map: &CUtensorMap,
        r_map: &CUtensorMap,
        o_main: u64,
        o_s: u64,
        o_s_k64: u64,
        m_pad_s: usize,
        t: usize,
        valid_t: usize,
        h_heads: usize,
        scale_log2e: f32,
        batch: usize,
    ) -> EResult<()> {
        let has_tail = valid_t > 128 && (valid_t % 128) == 1;
        let launch_tail = has_tail;
        let grid_q = if has_tail { (valid_t / 128) as u32 } else { ceil_div(valid_t, 128) };
        let mut p_q = q;
        let mut p_bu = bu_f16;
        let mut p_bv = bv_f16;
        let mut km = *k_map;
        let mut vm = *v_map;
        let mut rm = *r_map;
        let mut p_o = o_main;
        let mut p_os = o_s;
        let mut p_os64 = o_s_k64;
        let mut a_mp = m_pad_s as i32;
        let mut a_t = t as i32;
        let mut a_vt = valid_t as i32;
        let mut a_h = h_heads as i32;
        let mut a_sc = scale_log2e;
        if ep_mode == 1 {
            let mut params: [*mut std::ffi::c_void; 14] = [
                (&mut p_q as *mut u64).cast(), (&mut p_bu as *mut u64).cast(), (&mut p_bv as *mut u64).cast(),
                (&mut km as *mut CUtensorMap).cast(), (&mut vm as *mut CUtensorMap).cast(), (&mut rm as *mut CUtensorMap).cast(),
                (&mut p_o as *mut u64).cast(), (&mut p_os as *mut u64).cast(),
                (&mut a_t as *mut i32).cast(), (&mut a_vt as *mut i32).cast(),
                (&mut a_h as *mut i32).cast(), (&mut a_sc as *mut f32).cast(),
                (&mut p_os64 as *mut u64).cast(), (&mut a_mp as *mut i32).cast(),
            ];
            self.rel_fa4_f16_b128_mxfp8.launch((grid_q, h_heads as u32, batch as u32), (256, 1, 1), FA4_F16_B128_SMEM, Some(stream), &mut params)?;
            if launch_tail {
                let mut q_row = (valid_t - 1) as i32;
                let mut p_k = k_ptr; let mut p_v = v_ptr; let mut p_r = r_ptr;
                let mut tp: [*mut std::ffi::c_void; 15] = [
                    (&mut p_q as *mut u64).cast(), (&mut p_k as *mut u64).cast(), (&mut p_v as *mut u64).cast(), (&mut p_r as *mut u64).cast(),
                    (&mut p_bu as *mut u64).cast(), (&mut p_bv as *mut u64).cast(),
                    (&mut p_o as *mut u64).cast(), (&mut p_os as *mut u64).cast(),
                    (&mut a_t as *mut i32).cast(), (&mut a_vt as *mut i32).cast(), (&mut q_row as *mut i32).cast(),
                    (&mut a_h as *mut i32).cast(), (&mut a_sc as *mut f32).cast(),
                    (&mut p_os64 as *mut u64).cast(), (&mut a_mp as *mut i32).cast(),
                ];
                self.rel_fa4_f16_tail_mxfp8.launch((h_heads as u32, batch as u32, 1), (128, 1, 1), 0, Some(stream), &mut tp)?;
            }
        } else {
            let mut params: [*mut std::ffi::c_void; 11] = [
                (&mut p_q as *mut u64).cast(), (&mut p_bu as *mut u64).cast(), (&mut p_bv as *mut u64).cast(),
                (&mut km as *mut CUtensorMap).cast(), (&mut vm as *mut CUtensorMap).cast(), (&mut rm as *mut CUtensorMap).cast(),
                (&mut p_o as *mut u64).cast(),
                (&mut a_t as *mut i32).cast(), (&mut a_vt as *mut i32).cast(),
                (&mut a_h as *mut i32).cast(), (&mut a_sc as *mut f32).cast(),
            ];
            let fb = if ep_mode == 2 { &self.rel_fa4_f16_b128_f16 } else { &self.rel_fa4_f16_b128_bf16 };
            fb.launch((grid_q, h_heads as u32, batch as u32), (256, 1, 1), FA4_F16_B128_SMEM, Some(stream), &mut params)?;
            if launch_tail {
                let mut q_row = (valid_t - 1) as i32;
                let mut p_k = k_ptr; let mut p_v = v_ptr; let mut p_r = r_ptr;
                let mut tp: [*mut std::ffi::c_void; 12] = [
                    (&mut p_q as *mut u64).cast(), (&mut p_k as *mut u64).cast(), (&mut p_v as *mut u64).cast(), (&mut p_r as *mut u64).cast(),
                    (&mut p_bu as *mut u64).cast(), (&mut p_bv as *mut u64).cast(),
                    (&mut p_o as *mut u64).cast(),
                    (&mut a_t as *mut i32).cast(), (&mut a_vt as *mut i32).cast(), (&mut q_row as *mut i32).cast(),
                    (&mut a_h as *mut i32).cast(), (&mut a_sc as *mut f32).cast(),
                ];
                let ft = if ep_mode == 2 { &self.rel_fa4_f16_tail_f16 } else { &self.rel_fa4_f16_tail_bf16 };
                ft.launch((h_heads as u32, batch as u32, 1), (128, 1, 1), 0, Some(stream), &mut tp)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glu_fast_128x64_mxfp8(
        &self,
        stream: &Stream,
        u: u64,
        dw_w: u64,
        bn_scale: u64,
        bn_bias: u64,
        out_q: u64,
        out_s: u64,
        out_sk64: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        batch: usize,
        m_pad_s: usize,
    ) -> EResult<()> {
        let mut grid_t = ceil_div(t, 64);
        if t > 64 && (t % 64) == 1 {
            grid_t = (t / 64) as u32;
        }
        KernelArgs::new()
            .p(u).p(dw_w).p(bn_scale).p(bn_bias).p(out_q).p(out_s).p(out_sk64)
            .i(t as i32).i(valid_t as i32).i(c as i32).i(m_pad_s as i32)
            .launch(&self.glu_fast_128x64_mxfp8, (grid_t, ceil_div(c, 128), batch as u32), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glu_fast_128x64_f16(
        &self,
        stream: &Stream,
        u: u64,
        dw_w: u64,
        bn_scale: u64,
        bn_bias: u64,
        out_h: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        batch: usize,
    ) -> EResult<()> {
        let mut grid_t = ceil_div(t, 64);
        if t > 64 && (t % 64) == 1 {
            grid_t = (t / 64) as u32;
        }
        KernelArgs::new()
            .p(u).p(dw_w).p(bn_scale).p(bn_bias).p(out_h)
            .i(t as i32).i(valid_t as i32).i(c as i32)
            .launch(&self.glu_fast_128x64_f16, (grid_t, ceil_div(c, 128), batch as u32), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glu_fast_128x64_pregated_mxfp8(
        &self, stream: &Stream, u: u64, dw_w: u64, bn_scale: u64, bn_bias: u64,
        out_q: u64, out_s: u64, out_sk64: u64, t: usize, valid_t: usize, c: usize, batch: usize, m_pad_s: usize,
    ) -> EResult<()> {
        let mut grid_t = ceil_div(t, 64);
        if t > 64 && (t % 64) == 1 { grid_t = (t / 64) as u32; }
        KernelArgs::new()
            .p(u).p(dw_w).p(bn_scale).p(bn_bias).p(out_q).p(out_s).p(out_sk64)
            .i(t as i32).i(valid_t as i32).i(c as i32).i(m_pad_s as i32)
            .launch(&self.glu_fast_128x64_pregated_mxfp8, (grid_t, ceil_div(c, 128), batch as u32), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glu_fast_128x64_pregated_f16(
        &self, stream: &Stream, u: u64, dw_w: u64, bn_scale: u64, bn_bias: u64,
        out_h: u64, t: usize, valid_t: usize, c: usize, batch: usize,
    ) -> EResult<()> {
        let mut grid_t = ceil_div(t, 64);
        if t > 64 && (t % 64) == 1 { grid_t = (t / 64) as u32; }
        KernelArgs::new()
            .p(u).p(dw_w).p(bn_scale).p(bn_bias).p(out_h)
            .i(t as i32).i(valid_t as i32).i(c as i32)
            .launch(&self.glu_fast_128x64_pregated_f16, (grid_t, ceil_div(c, 128), batch as u32), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn subsampling_conv0_conv2_conv3_tfc_f16_b(
        &self,
        stream: &Stream,
        mel: u64,
        w0: u64,
        b0: u64,
        w2: u64,
        b2: u64,
        w3_f16: u64,
        b3: u64,
        out: u64,
        t_mel: usize,
        valid_mel: usize,
        t1: usize,
        valid_t1: usize,
        t2: usize,
        valid_t2: usize,
        batch: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(mel).p(w0).p(b0).p(w2).p(b2).p(w3_f16).p(b3).p(out)
            .i(t_mel as i32).i(valid_mel as i32).i(t1 as i32).i(valid_t1 as i32).i(t2 as i32).i(valid_t2 as i32)
            .launch(&self.sub_conv0_conv2_conv3_tfc_f16, (t2 as u32, batch as u32, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn f16_gemm_128(
        &self,
        stream: &Stream,
        a_bf16: u64,
        b_f16: u64,
        bias: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        act: i32,
    ) -> EResult<()> {
        let gm128 = m.div_ceil(128);
        let gn128 = n.div_ceil(128);
        let grid = if gm128 >= 2 && gn128 >= 8 {
            ((gm128 * gn128) as u32, 1, 1)
        } else {
            (gn128 as u32, gm128 as u32, 1)
        };
        KernelArgs::new()
            .p(a_bf16).p(b_f16).p(bias).p(c)
            .i(m as i32).i(n as i32).i(k as i32).i(act)
            .launch(&self.f16_gemm_128, grid, (256, 1, 1), BF16_GEMM_128_SMEM, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn subsampling_conv0_conv2_tfc_f16_b(
        &self,
        stream: &Stream,
        mel: u64, w0: u64, b0: u64, w2: u64, b2: u64, out_f16: u64,
        t_mel: usize, valid_mel: usize, t1: usize, valid_t1: usize, t2: usize, valid_t2: usize, batch: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(mel).p(w0).p(b0).p(w2).p(b2).p(out_f16)
            .i(t_mel as i32).i(valid_mel as i32).i(t1 as i32).i(valid_t1 as i32).i(t2 as i32).i(valid_t2 as i32)
            .launch(&self.sub_conv0_conv2_tfc_f16, (ceil_div(t2, 2), batch as u32, 1), (128, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn subsampling_conv5_tfc_dw_f16_b(
        &self,
        stream: &Stream,
        inp: u64, weight: u64, bias: u64, out_f16: u64,
        t2: usize, valid_t2: usize, t3: usize, valid_t3: usize, batch: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(inp).p(weight).p(bias).p(out_f16)
            .i(t2 as i32).i(valid_t2 as i32).i(t3 as i32).i(valid_t3 as i32)
            .launch(&self.sub_conv5_tfc_dw_f16, (t3 as u32, batch as u32, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn f16_pure_gemm_128(
        &self,
        stream: &Stream,
        a_f16: u64, b_f16: u64, bias: u64, c: u64,
        m: usize, n: usize, k: usize, act: i32, out_f16: bool,
    ) -> EResult<()> {
        let gm128 = m.div_ceil(128);
        let gn128 = n.div_ceil(128);
        let grid = if gm128 >= 2 && gn128 >= 8 {
            ((gm128 * gn128) as u32, 1, 1)
        } else {
            (gn128 as u32, gm128 as u32, 1)
        };
        KernelArgs::new()
            .p(a_f16).p(b_f16).p(bias).p(c)
            .i(m as i32).i(n as i32).i(k as i32).i(act).i(if out_f16 { 1 } else { 0 })
            .launch(&self.f16_pure_gemm_128, grid, (256, 1, 1), BF16_GEMM_128_SMEM, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn f16_tma_128_3s(
        &self,
        stream: &Stream,
        use_sk: bool,
        a_f16: u64, b_f16: u64, bias: u64, c: u64,
        sk_part: u64, sk_cnt: u64,
        m: usize, n: usize, k: usize, act: i32, out_f16: bool,
    ) -> EResult<()> {
        let mut am = Self::encode_tma_map_128_nol2(a_f16, m, k * 2, 128)?;
        let mut bm = Self::encode_tma_map_128_nol2(b_f16, n, k * 2, 128)?;
        let mut p_bias = bias;
        let mut p_c = c;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_act = act;
        let mut a_f16 = if out_f16 { 1i32 } else { 0i32 };
        let mut params: [*mut std::ffi::c_void; 11] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_bias as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
            (&mut a_act as *mut i32).cast(),
            (&mut a_f16 as *mut i32).cast(),
        ];
        let func = if use_sk { &self.f16_tma_128_3s_sk } else { &self.f16_tma_128_3s_nosk };
        Ok(func.launch((self.max_tdt_ctas.min(48), 1, 1), (384, 1, 1), F16_TMA_128X128_3S_SMEM, Some(stream), &mut params)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn subsampling_conv3_conv5_dw_f16_b(
        &self,
        stream: &Stream,
        sub_b1: u64, conv3_w_f16: u64, conv3_b: u64,
        conv5_w: u64, conv5_b: u64, sub_b2: u64,
        t2: usize, valid_t2: usize, t3: usize, valid_t3: usize, batch: usize,
    ) -> EResult<()> {
        let mut p_b1 = sub_b1;
        let mut p_w3 = conv3_w_f16;
        let mut p_b3 = conv3_b;
        let mut p_w5 = conv5_w;
        let mut p_b5 = conv5_b;
        let mut p_b2 = sub_b2;
        let mut a_t2 = t2 as i32;
        let mut a_vt2 = valid_t2 as i32;
        let mut a_t3 = t3 as i32;
        let mut a_vt3 = valid_t3 as i32;
        let mut params: [*mut std::ffi::c_void; 10] = [
            (&mut p_b1 as *mut u64).cast(), (&mut p_w3 as *mut u64).cast(), (&mut p_b3 as *mut u64).cast(),
            (&mut p_w5 as *mut u64).cast(), (&mut p_b5 as *mut u64).cast(), (&mut p_b2 as *mut u64).cast(),
            (&mut a_t2 as *mut i32).cast(), (&mut a_vt2 as *mut i32).cast(),
            (&mut a_t3 as *mut i32).cast(), (&mut a_vt3 as *mut i32).cast(),
        ];
        Ok(self.sub_conv3_conv5_dw_f16.launch((2, ceil_div(t3, 16), batch as u32), (256, 1, 1), SUB_C35_F16_SMEM, Some(stream), &mut params)?)
    }

    // -----------------------------------------------------------------------
    // Lock #33: Opt-in NVFP4 (OMMA.SF 557.0 TF peak) kernel wrappers
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn rel_fa4_f16_nvfp4(
        &self,
        stream: &Stream,
        use_rht16: bool,
        q: u64,
        k_ptr: u64,
        v_ptr: u64,
        r_ptr: u64,
        bu_f16: u64,
        bv_f16: u64,
        k_map: &CUtensorMap,
        v_map: &CUtensorMap,
        r_map: &CUtensorMap,
        o_q: u64,
        o_s_k128: u64,
        m_pad_s: usize,
        t: usize,
        valid_t: usize,
        h_heads: usize,
        scale_log2e: f32,
        o_dx: f32,
        batch: usize,
    ) -> EResult<()> {
        let has_tail = valid_t > 128 && (valid_t % 128) == 1;
        let grid_q = if has_tail { (valid_t / 128) as u32 } else { ceil_div(valid_t, 128) };
        let mut p_q = q;
        let mut p_bu = bu_f16;
        let mut p_bv = bv_f16;
        let mut km = *k_map;
        let mut vm = *v_map;
        let mut rm = *r_map;
        let mut p_oq = o_q;
        let mut p_os = o_s_k128;
        let mut a_mp = m_pad_s as i32;
        let mut a_t = t as i32;
        let mut a_vt = valid_t as i32;
        let mut a_h = h_heads as i32;
        let mut a_sc = scale_log2e;
        let mut a_odx = o_dx;
        let mut params: [*mut std::ffi::c_void; 14] = [
            (&mut p_q as *mut u64).cast(), (&mut p_bu as *mut u64).cast(), (&mut p_bv as *mut u64).cast(),
            (&mut km as *mut CUtensorMap).cast(), (&mut vm as *mut CUtensorMap).cast(), (&mut rm as *mut CUtensorMap).cast(),
            (&mut p_oq as *mut u64).cast(), (&mut p_os as *mut u64).cast(), (&mut a_mp as *mut i32).cast(),
            (&mut a_t as *mut i32).cast(), (&mut a_vt as *mut i32).cast(),
            (&mut a_h as *mut i32).cast(), (&mut a_sc as *mut f32).cast(), (&mut a_odx as *mut f32).cast(),
        ];
        let func = if use_rht16 { &self.rel_fa4_f16_b128_rht16_nvfp4 } else { &self.rel_fa4_f16_b128_nvfp4 };
        func.launch((grid_q, h_heads as u32, batch as u32), (256, 1, 1), FA4_F16_B128_SMEM, Some(stream), &mut params)?;
        if has_tail {
            let mut q_row = (valid_t - 1) as i32;
            let mut p_k = k_ptr; let mut p_v = v_ptr; let mut p_r = r_ptr;
            let mut tp: [*mut std::ffi::c_void; 15] = [
                (&mut p_q as *mut u64).cast(), (&mut p_k as *mut u64).cast(), (&mut p_v as *mut u64).cast(), (&mut p_r as *mut u64).cast(),
                (&mut p_bu as *mut u64).cast(), (&mut p_bv as *mut u64).cast(),
                (&mut p_oq as *mut u64).cast(), (&mut p_os as *mut u64).cast(), (&mut a_mp as *mut i32).cast(),
                (&mut a_t as *mut i32).cast(), (&mut a_vt as *mut i32).cast(), (&mut q_row as *mut i32).cast(),
                (&mut a_h as *mut i32).cast(), (&mut a_sc as *mut f32).cast(), (&mut a_odx as *mut f32).cast(),
            ];
            let ft = if use_rht16 { &self.rel_fa4_f16_tail_rht16_nvfp4 } else { &self.rel_fa4_f16_tail_nvfp4 };
            ft.launch((h_heads as u32, batch as u32, 1), (128, 1, 1), 0, Some(stream), &mut tp)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rht16_bf16_rows(&self, stream: &Stream, x: u64, rows: usize, k: usize) -> EResult<()> {
        let total_chunks = rows * (k / 16);
        KernelArgs::new()
            .p(x).i(rows as i32).i(k as i32)
            .launch(&self.rht16_bf16_rows, (ceil_div(total_chunks, 16), 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quant_bf16_to_nvfp4_row_mode(
        &self,
        stream: &Stream,
        x: u64,
        out_q: u64,
        out_s_k128: u64,
        out_row_scale: u64,
        rows: usize,
        m_pad: usize,
        k: usize,
        mse_mode: i32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x).p(out_q).p(out_s_k128).p(out_row_scale)
            .i(rows as i32).i(m_pad as i32).i(k as i32).i(mse_mode)
            .launch(&self.quant_bf16_to_nvfp4_row, (m_pad as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fwht64_bf16_rows(&self, stream: &Stream, x: u64, rows: usize, k: usize) -> EResult<()> {
        let total_chunks = rows * (k / 64);
        KernelArgs::new()
            .p(x).i(rows as i32).i(k as i32)
            .launch(&self.fwht64_bf16_rows, (ceil_div(total_chunks, 8), 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quant_bf16_to_nvfp4_row(
        &self,
        stream: &Stream,
        x: u64,
        out_q: u64,
        out_s_k128: u64,
        out_row_scale: u64,
        rows: usize,
        m_pad: usize,
        k: usize,
        mse_opt: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x).p(out_q).p(out_s_k128).p(out_row_scale)
            .i(rows as i32).i(m_pad as i32).i(k as i32).i(if mse_opt { 1 } else { 0 })
            .launch(&self.quant_bf16_to_nvfp4_row, (m_pad as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quant_bf16_to_nvfp4_d1024(
        &self,
        stream: &Stream,
        x: u64,
        out_q: u64,
        out_s_k128: u64,
        out_row_scale: u64,
        rows: usize,
        m_pad: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x).p(out_q).p(out_s_k128).p(out_row_scale)
            .i(rows as i32).i(m_pad as i32)
            .launch(&self.quant_bf16_to_nvfp4_d1024, (m_pad as u32, 1, 1), (128, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_nvfp4_d1024(
        &self,
        stream: &Stream,
        x: u64,
        gamma: u64,
        beta: u64,
        out_q: u64,
        out_s_k128: u64,
        out_row_scale: u64,
        rows: usize,
        m_pad: usize,
        eps: f32,
        rot_mode: i32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x).p(gamma).p(beta).p(out_q).p(out_s_k128).p(out_row_scale)
            .i(rows as i32).i(m_pad as i32).f(eps).i(rot_mode)
            .launch(&self.ln_nvfp4_d1024, (m_pad as u32, 1, 1), (128, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_out_ff1_nvfp4_d1024(
        &self,
        stream: &Stream,
        x: u64,
        g_out: u64,
        b_out: u64,
        g_ff1: u64,
        b_ff1: u64,
        out_q: u64,
        out_s_k128: u64,
        out_row_scale: u64,
        rows: usize,
        m_pad: usize,
        eps: f32,
        rot_mode: i32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x).p(g_out).p(b_out).p(g_ff1).p(b_ff1).p(out_q).p(out_s_k128).p(out_row_scale)
            .i(rows as i32).i(m_pad as i32).f(eps).i(rot_mode)
            .launch(&self.ln_out_ff1_nvfp4_d1024, (m_pad as u32, 1, 1), (128, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glu_fast_128x64_nvfp4_ex(
        &self,
        stream: &Stream,
        pre_gated: bool,
        use_rht16: bool,
        u: u64,
        dw_w: u64,
        bn_scale: u64,
        bn_bias: u64,
        out_q: u64,
        out_s_k128: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        batch: usize,
        m_pad_s: usize,
        conv_dx: f32,
    ) -> EResult<()> {
        let mut gx = ceil_div(t, 64);
        if gx > 1 && (t % 64) == 1 {
            gx -= 1;
        }
        let func = match (pre_gated, use_rht16) {
            (true, true) => &self.glu_fast_128x64_pregated_rht16_nvfp4,
            (false, true) => &self.glu_fast_128x64_rht16_nvfp4,
            (true, false) => &self.glu_fast_128x64_pregated_nvfp4,
            (false, false) => &self.glu_fast_128x64_nvfp4,
        };
        KernelArgs::new()
            .p(u).p(dw_w).p(bn_scale).p(bn_bias).p(out_q).p(out_s_k128)
            .i(t as i32).i(valid_t as i32).i(c as i32).i(m_pad_s as i32).f(conv_dx)
            .launch(func, (gx, ceil_div(c, 128), batch as u32), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glu_fast_128x64_nvfp4(
        &self,
        stream: &Stream,
        pre_gated: bool,
        u: u64,
        dw_w: u64,
        bn_scale: u64,
        bn_bias: u64,
        out_q: u64,
        out_s_k128: u64,
        t: usize,
        valid_t: usize,
        c: usize,
        batch: usize,
        m_pad_s: usize,
        conv_dx: f32,
    ) -> EResult<()> {
        self.glu_fast_128x64_nvfp4_ex(
            stream, pre_gated, false, u, dw_w, bn_scale, bn_bias, out_q, out_s_k128, t, valid_t, c, batch, m_pad_s, conv_dx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_tma128_128x64_f16_nosk(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map64: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        a_rs: u64,
        b_rs: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        a_scalar: f32,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map64;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_ars = a_rs;
        let mut p_brs = b_rs;
        let mut p_c = c;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_sc = a_scalar;
        let mut params: [*mut std::ffi::c_void; 11] = [
            (&mut am as *mut CUtensorMap).cast(), (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(), (&mut p_bsp as *mut u64).cast(),
            (&mut p_ars as *mut u64).cast(), (&mut p_brs as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(), (&mut a_n as *mut i32).cast(), (&mut a_k as *mut i32).cast(),
            (&mut a_sc as *mut f32).cast(),
        ];
        let total = (m.div_ceil(128) * n.div_ceil(64)).max(1) as u32;
        let grid = total.min(self.max_tdt_ctas.min(48));
        Ok(self.nvfp4_tma128_128x64_5s_f16_nosk.launch((grid, 1, 1), (384, 1, 1), NVFP4_TMA128_128X128_5S_SMEM, Some(stream), &mut params)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_tma128_128x64_resid_nosk(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map64: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        a_rs: u64,
        b_rs: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        a_scalar: f32,
        resid_scale: f32,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map64;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_ars = a_rs;
        let mut p_brs = b_rs;
        let mut p_c = c;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_sc = a_scalar;
        let mut a_rs_f = resid_scale;
        let mut params: [*mut std::ffi::c_void; 12] = [
            (&mut am as *mut CUtensorMap).cast(), (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(), (&mut p_bsp as *mut u64).cast(),
            (&mut p_ars as *mut u64).cast(), (&mut p_brs as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(), (&mut a_n as *mut i32).cast(), (&mut a_k as *mut i32).cast(),
            (&mut a_sc as *mut f32).cast(), (&mut a_rs_f as *mut f32).cast(),
        ];
        let total = (m.div_ceil(128) * n.div_ceil(64)).max(1) as u32;
        let grid = total.min(self.max_tdt_ctas.min(48));
        Ok(self.nvfp4_tma128_128x64_5s_resid_nosk.launch((grid, 1, 1), (384, 1, 1), NVFP4_TMA128_128X128_5S_SMEM, Some(stream), &mut params)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_tma128_bf16(
        &self,
        stream: &Stream,
        use_sk: bool,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        a_rs: u64,
        b_rs: u64,
        c: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
        a_scalar: f32,
        resid_scale: f32,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_ars = a_rs;
        let mut p_brs = b_rs;
        let mut p_c = c;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_sc = a_scalar;
        let mut a_rs_f = resid_scale;
        let mut params: [*mut std::ffi::c_void; 14] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(),
            (&mut p_bsp as *mut u64).cast(),
            (&mut p_ars as *mut u64).cast(),
            (&mut p_brs as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
            (&mut a_sc as *mut f32).cast(),
            (&mut a_rs_f as *mut f32).cast(),
        ];
        let total_iters = (m.div_ceil(128) * n.div_ceil(128) * (k / 128)).max(1) as u32;
        let grid = self.max_tdt_ctas.min(48).min(total_iters);
        let func = if resid_scale != 0.0 {
            &self.nvfp4_tma128_128x128_5s_resid_sk
        } else if use_sk {
            &self.nvfp4_tma128_128x128_5s_bf16_sk
        } else {
            &self.nvfp4_tma128_128x128_5s_bf16_nosk
        };
        Ok(func.launch((grid, 1, 1), (384, 1, 1), NVFP4_TMA128_128X128_5S_SMEM, Some(stream), &mut params)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_tma128_f16(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        a_rs: u64,
        b_rs: u64,
        c: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
        a_scalar: f32,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_ars = a_rs;
        let mut p_brs = b_rs;
        let mut p_c = c;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_sc = a_scalar;
        let mut params: [*mut std::ffi::c_void; 13] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(),
            (&mut p_bsp as *mut u64).cast(),
            (&mut p_ars as *mut u64).cast(),
            (&mut p_brs as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
            (&mut a_sc as *mut f32).cast(),
        ];
        let total_iters = (m.div_ceil(128) * n.div_ceil(128) * (k / 128)).max(1) as u32;
        let grid = self.max_tdt_ctas.min(48).min(total_iters);
        Ok(self.nvfp4_tma128_128x128_5s_f16_sk.launch(
            (grid, 1, 1), (384, 1, 1), NVFP4_TMA128_128X128_5S_SMEM, Some(stream), &mut params,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_tma128_qkv(
        &self,
        stream: &Stream,
        out_f16: bool,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        a_rs: u64,
        b_rs: u64,
        q: u64,
        kc: u64,
        v: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
        a_scalar: f32,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_ars = a_rs;
        let mut p_brs = b_rs;
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_v = v;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_sc = a_scalar;
        let mut params: [*mut std::ffi::c_void; 15] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(),
            (&mut p_bsp as *mut u64).cast(),
            (&mut p_ars as *mut u64).cast(),
            (&mut p_brs as *mut u64).cast(),
            (&mut p_q as *mut u64).cast(),
            (&mut p_kc as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
            (&mut a_sc as *mut f32).cast(),
        ];
        let total_iters = (m.div_ceil(128) * n.div_ceil(128) * (k / 128)).max(1) as u32;
        let grid = self.max_tdt_ctas.min(48).min(total_iters);
        let func = if out_f16 { &self.nvfp4_tma128_128x128_5s_qkv_f16_sk } else { &self.nvfp4_tma128_128x128_5s_qkv_sk };
        Ok(func.launch((grid, 1, 1), (384, 1, 1), NVFP4_TMA128_128X128_5S_SMEM, Some(stream), &mut params)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_tma128_256_qkv(
        &self,
        stream: &Stream,
        out_f16: bool,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        a_rs: u64,
        b_rs: u64,
        q: u64,
        kc: u64,
        v: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
        a_scalar: f32,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_ars = a_rs;
        let mut p_brs = b_rs;
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_v = v;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_sc = a_scalar;
        let mut params: [*mut std::ffi::c_void; 15] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(),
            (&mut p_bsp as *mut u64).cast(),
            (&mut p_ars as *mut u64).cast(),
            (&mut p_brs as *mut u64).cast(),
            (&mut p_q as *mut u64).cast(),
            (&mut p_kc as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_skp as *mut u64).cast(),
            (&mut p_skc as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
            (&mut a_sc as *mut f32).cast(),
        ];
        let total_iters = (m.div_ceil(128) * n.div_ceil(256) * (k / 128)).max(1) as u32;
        let grid = self.max_tdt_ctas.min(48).min(total_iters);
        let func = if out_f16 { &self.nvfp4_tma128_128x256_3s_qkv_f16_sk } else { &self.nvfp4_tma128_128x256_3s_qkv_sk };
        Ok(func.launch((grid, 1, 1), (384, 1, 1), NVFP4_TMA128_128X256_3S_SMEM, Some(stream), &mut params)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_tma128_silu_q_mode(
        &self,
        stream: &Stream,
        mode: i32, // 0=128x128_5s_sk, 1=128x256_3s_nosk, 2=128x128_5s_nosk, 3=h64_sk, 4=h64_nosk, 5=rht16_256_nosk, 6=rht16_128_nosk, 7=rht16_128_sk
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        a_rs: u64,
        b_rs: u64,
        out_q: u64,
        out_s_k128: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
        a_scalar: f32,
        ff_dx: f32,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_ars = a_rs;
        let mut p_brs = b_rs;
        let mut p_oq = out_q;
        let mut p_os = out_s_k128;
        let mut p_skp = sk_part;
        let mut p_skc = sk_cnt;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_sc = a_scalar;
        let mut a_dx = ff_dx;
        if matches!(mode, 1 | 2 | 4 | 5 | 6) {
            let mut params: [*mut std::ffi::c_void; 13] = [
                (&mut am as *mut CUtensorMap).cast(),
                (&mut bm as *mut CUtensorMap).cast(),
                (&mut p_asp as *mut u64).cast(),
                (&mut p_bsp as *mut u64).cast(),
                (&mut p_ars as *mut u64).cast(),
                (&mut p_brs as *mut u64).cast(),
                (&mut p_oq as *mut u64).cast(),
                (&mut p_os as *mut u64).cast(),
                (&mut a_m as *mut i32).cast(),
                (&mut a_n as *mut i32).cast(),
                (&mut a_k as *mut i32).cast(),
                (&mut a_sc as *mut f32).cast(),
                (&mut a_dx as *mut f32).cast(),
            ];
            let bn = if mode == 1 || mode == 5 { 256 } else { 128 };
            let smem = if mode == 1 || mode == 5 { NVFP4_TMA128_128X256_3S_SMEM } else { NVFP4_TMA128_128X128_5S_SMEM };
            let func = match mode {
                1 => &self.nvfp4_tma128_128x256_3s_silu_q_nosk,
                4 => &self.nvfp4_tma128_128x128_5s_silu_h64_q_nosk,
                5 => &self.nvfp4_tma128_128x256_3s_silu_rht16_q_nosk,
                6 => &self.nvfp4_tma128_128x128_5s_silu_rht16_q_nosk,
                _ => &self.nvfp4_tma128_128x128_5s_silu_q_nosk,
            };
            let total_tiles = (m.div_ceil(128) * n.div_ceil(bn)).max(1) as u32;
            let grid = self.max_tdt_ctas.min(48).min(total_tiles);
            Ok(func.launch((grid, 1, 1), (384, 1, 1), smem, Some(stream), &mut params)?)
        } else {
            let mut params: [*mut std::ffi::c_void; 15] = [
                (&mut am as *mut CUtensorMap).cast(),
                (&mut bm as *mut CUtensorMap).cast(),
                (&mut p_asp as *mut u64).cast(),
                (&mut p_bsp as *mut u64).cast(),
                (&mut p_ars as *mut u64).cast(),
                (&mut p_brs as *mut u64).cast(),
                (&mut p_oq as *mut u64).cast(),
                (&mut p_os as *mut u64).cast(),
                (&mut p_skp as *mut u64).cast(),
                (&mut p_skc as *mut u64).cast(),
                (&mut a_m as *mut i32).cast(),
                (&mut a_n as *mut i32).cast(),
                (&mut a_k as *mut i32).cast(),
                (&mut a_sc as *mut f32).cast(),
                (&mut a_dx as *mut f32).cast(),
            ];
            let func = match mode {
                3 => &self.nvfp4_tma128_128x128_5s_silu_h64_q_sk,
                7 => &self.nvfp4_tma128_128x128_5s_silu_rht16_q_sk,
                _ => &self.nvfp4_tma128_128x128_5s_silu_q_sk,
            };
            let total_iters = (m.div_ceil(128) * n.div_ceil(128) * (k / 128)).max(1) as u32;
            let grid = self.max_tdt_ctas.min(48).min(total_iters);
            Ok(func.launch((grid, 1, 1), (384, 1, 1), NVFP4_TMA128_128X128_5S_SMEM, Some(stream), &mut params)?)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_tma128_silu_q(
        &self,
        stream: &Stream,
        use_n256_nosk: bool,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        a_rs: u64,
        b_rs: u64,
        out_q: u64,
        out_s_k128: u64,
        sk_part: u64,
        sk_cnt: u64,
        m: usize,
        n: usize,
        k: usize,
        a_scalar: f32,
        ff_dx: f32,
    ) -> EResult<()> {
        self.nvfp4_tma128_silu_q_mode(
            stream, if use_n256_nosk { 1 } else { 0 }, a_map, b_map, a_sp, b_sp, a_rs, b_rs,
            out_q, out_s_k128, sk_part, sk_cnt, m, n, k, a_scalar, ff_dx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_tma128_256_bf16_nosk(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        a_rs: u64,
        b_rs: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        a_scalar: f32,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_ars = a_rs;
        let mut p_brs = b_rs;
        let mut p_c = c;
        let mut a_m = m as i32;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_sc = a_scalar;
        let mut params: [*mut std::ffi::c_void; 11] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(),
            (&mut p_bsp as *mut u64).cast(),
            (&mut p_ars as *mut u64).cast(),
            (&mut p_brs as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_n as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
            (&mut a_sc as *mut f32).cast(),
        ];
        let total_tiles = (m.div_ceil(128) * n.div_ceil(256)).max(1) as u32;
        let grid = self.max_tdt_ctas.min(48).min(total_tiles);
        Ok(self.nvfp4_tma128_128x256_3s_bf16_nosk.launch(
            (grid, 1, 1), (384, 1, 1), NVFP4_TMA128_128X256_3S_SMEM, Some(stream), &mut params,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_tma128_128x64_glu(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        b_map64: &CUtensorMap,
        a_sp: u64,
        b_sp: u64,
        a_rs: u64,
        b_rs: u64,
        out_g: u64,
        m: usize,
        h: usize,
        k: usize,
        a_scalar: f32,
    ) -> EResult<()> {
        let mut am = *a_map;
        let mut bm = *b_map64;
        let mut p_asp = a_sp;
        let mut p_bsp = b_sp;
        let mut p_ars = a_rs;
        let mut p_brs = b_rs;
        let mut p_out = out_g;
        let mut a_m = m as i32;
        let mut a_h = h as i32;
        let mut a_k = k as i32;
        let mut a_sc = a_scalar;
        let mut params: [*mut std::ffi::c_void; 11] = [
            (&mut am as *mut CUtensorMap).cast(),
            (&mut bm as *mut CUtensorMap).cast(),
            (&mut p_asp as *mut u64).cast(),
            (&mut p_bsp as *mut u64).cast(),
            (&mut p_ars as *mut u64).cast(),
            (&mut p_brs as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut a_m as *mut i32).cast(),
            (&mut a_h as *mut i32).cast(),
            (&mut a_k as *mut i32).cast(),
            (&mut a_sc as *mut f32).cast(),
        ];
        let total = m.div_ceil(128) * h.div_ceil(64);
        let grid = (total as u32).min(self.max_tdt_ctas.min(48));
        Ok(self.nvfp4_tma128_128x64_5s_glu_nosk.launch(
            (grid, 1, 1), (384, 1, 1), NVFP4_TMA128_128X128_5S_SMEM, Some(stream), &mut params,
        )?)
    }
}
