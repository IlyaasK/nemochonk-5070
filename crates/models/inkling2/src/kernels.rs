//! Blackwell `sm_120a` CUDA kernel bindings for `thinkingmachines/Inkling-2-Mini`.
//!
//! All 29 kernels in `csrc/inkling2_sm120.cu` compile with `STACK:0` and `0` spills
//! (strictly NO `--use_fast_math`).

use nemochonk_cuda::{
    CUtensorMap, Function, Module, Stream, CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_SWIZZLE_128B,
};
use nemochonk_kernels::{EResult, KernelArgs};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void};
use std::sync::{Mutex, OnceLock};

const INKLING_FA4_VTMA_SMEM: usize = 69_632 + 24_576;
const INKLING_LUT2_SMEM: usize = 88_064;

type FnTensorMapEncodeTiled3d = unsafe extern "C" fn(
    *mut CUtensorMap,
    u32,
    u32,
    *mut c_void,
    *const u64,
    *const u64,
    *const u32,
    *const u32,
    u32,
    u32,
    u32,
    u32,
) -> i32;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

fn encode_tensor_map_3d_u8_swiz128_cached(
    base: u64,
    n_kv: usize,
    cap: usize,
) -> Option<CUtensorMap> {
    if !base.is_multiple_of(16) || n_kv == 0 || cap < 64 {
        return None;
    }
    type Tma3dCache = HashMap<(u64, usize, usize), CUtensorMap>;
    static CACHE: OnceLock<Mutex<Tma3dCache>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(g) = cache.lock() {
        if let Some(&m) = g.get(&(base, n_kv, cap)) {
            return Some(m);
        }
    }
    static FN_ENC: OnceLock<Option<FnTensorMapEncodeTiled3d>> = OnceLock::new();
    let enc = (*FN_ENC.get_or_init(|| unsafe {
        let lib = dlopen(c"libcuda.so.1".as_ptr(), 1 /* RTLD_LAZY */);
        if lib.is_null() {
            return None;
        }
        let sym = dlsym(lib, c"cuTensorMapEncodeTiled".as_ptr());
        if sym.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, FnTensorMapEncodeTiled3d>(sym))
        }
    }))?;
    let mut map = CUtensorMap::ZERO;
    let dims: [u64; 3] = [128, n_kv as u64, cap as u64];
    let strides: [u64; 2] = [128, 128 * n_kv as u64];
    let box_dims: [u32; 3] = [128, 1, 64];
    let elem_strides: [u32; 3] = [1, 1, 1];
    let rc = unsafe {
        enc(
            &mut map,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            3,
            base as *mut c_void,
            dims.as_ptr(),
            strides.as_ptr(),
            box_dims.as_ptr(),
            elem_strides.as_ptr(),
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    if rc == 0 {
        if let Ok(mut g) = cache.lock() {
            g.insert((base, n_kv, cap), map);
        }
        Some(map)
    } else {
        None
    }
}

pub const INKLING2_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/inkling2_sm120.cubin"));

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// By-value 6-pointer pack passed to `inkling2_block_attn_res_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SrcPtrPack6 {
    pub p0: u64,
    pub p1: u64,
    pub p2: u64,
    pub p3: u64,
    pub p4: u64,
    pub p5: u64,
}

impl SrcPtrPack6 {
    pub fn from_slice(ptrs: &[u64]) -> Self {
        assert!(!ptrs.is_empty() && ptrs.len() <= 6);
        let get = |i: usize| ptrs.get(i).copied().unwrap_or(0);
        SrcPtrPack6 {
            p0: get(0),
            p1: get(1),
            p2: get(2),
            p3: get(3),
            p4: get(4),
            p5: get(5),
        }
    }
}

/// Grouped MoE tile descriptor matching `struct MoeTile` in `inkling2_sm120.cu`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoeTile {
    pub expert_slot: i32,
    pub tile_start: i32,
    pub tile_len: i32,
}

/// Per-format descriptor slot matching `struct LamqFmtSlot` in `inkling2_sm120.cu`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamqFmtSlot {
    pub codes_base: u64,
    pub scales_base: u64,
    pub lut_ptr: u64,
    pub outer_ptr: u64,
    pub codes_stride: u64,
    pub scales_stride: u64,
    pub wpr: i32,
    pub period_len: i32,
    pub bits_per_period: i32,
    pub period_offs: u32,
}

pub struct Inkling2Kernels {
    _module: Module,
    rms_norm_bf16: Function,
    rms_norm_f32_to_bf16: Function,
    block_attn_res: Function,
    block_attn_res_fast: Function,
    block_attn_res_2304_q1: [Function; 5],
    block_attn_res_2304_q4: [Function; 5],
    controller_norm: Function,
    controller_mix: Function,
    controller_mix_vec: Function,
    controller_mix_tc: Function,
    bf16_gemm_tc: Function,
    bf16_gemm_tc_64x128: Function,
    sconv_static: Function,
    sconv_dynamic: Function,
    sconv_commit_state: Function,
    attn_prep_kv_store: Function,
    rel_logits_proj: Function,
    rel_logits_proj_tc: Function,
    attn_decode_split: Function,
    attn_decode_merge_gate: Function,
    attn_prefill: Function,
    route_experts: Function,
    nvfp4_quant_fouroversix: Function,
    capped_swiglu_nvfp4_quant: Function,
    capped_swiglu_bf16: Function,
    nvfp4_moe_gemm: Function,
    mxfp8_w8a16_moe_gemm: Function,
    moe_combine_top8: Function,
    softcap_logits: Function,
    dspark_mix_rmsnorm: Function,
    dspark_rope_kv_store: Function,
    dspark_noncausal_attn: Function,
    dspark_swiglu: Function,
    add_bf16_inplace: Function,
    dspark_rnn_inputs: Function,
    dspark_rnn_gates: Function,
    add_bias_bf16: Function,
    argmax_rows_f32: Function,
    capped_swiglu_split_bf16: Function,
    copy_strided_bf16: Function,
    gather_rows_bf16: Function,
    scatter_rows_bf16: Function,
    scatter_vocab_cols: Function,
    build_vram_tiles_m1: Function,
    lamq_moe_direct_gemv: Function,
    lamq_moe_grouped_tc: Function,
    lamq_moe_mid_fused: Function,
    lamq_rht_out_masked: Function,
    lamq_rht_in_batch5: Function,
    lamq_rht_out_batch5: Function,
    lamq_moe_direct_gemv_r2: Function,
    build_moe_dedup: Function,
    lamq_moe_direct_gemv_dedup4: Function,
    lamq_moe_grouped_qmma: Function,
    lamq_rht_in_batch8: Function,
    lamq_rht_out_combine_top8: Function,
    lamq_moe_mid_fused_r2: Function,
    lamq_moe_mid_fused_r3: Function,
    lamq_rht_out_scatter_f32: Function,
    lamq_moe_mid_fused_w4: Function,
    lamq_rht_out_scatter_w4: Function,
    scatter_accum_bf16_to_f32: Function,
    nvfp4_moe_omma: Function,
    nvfp4_moe_omma_64x128x128: Function,
    mxfp8_quant: Function,
    mxfp8_moe_qmma: Function,
    attn_prefill_tc: Function,
    attn_prefill_tc_r2: Function,
    f32_to_bf16_add: Function,
    add_f32_to_bf16_inplace: Function,
    zero_f32: Function,
    // Wall #2A/2B: FP8 KV cache + FA4 QMMA.SF prefill attn + V3 MoE GEMV + Q4_G64 DSpark
    attn_prep_kv_store_fp8: Function,
    attn_decode_split_fp8: Function,
    attn_prefill_fp8_qmma: Function,
    attn_prefill_fp8_qmma_fa4_vtma: Function,
    dspark_rope_kv_store_fp8: Function,
    dspark_noncausal_attn_fp8: Function,
    lamq_moe_direct_gemv_v3_f32_smem: Function,
    lamq_moe_direct_gemv_v3_ldg_f16: Function,
    lamq_moe_direct_gemv_v3_ldg_f32: Function,
    q4_g64_quant_bf16: Function,
    q4_g64_gemv_m1_k256_bf16: Function,
    q4_g64_gemm_bf16: Function,
    q4_g64_gemm_hmma_m8_kw4_bf16: Function,
    q4_g64_gemm_hmma_m8_kw8_bf16: Function,
    q4_g64_gemm_hmma_m64x32_bf16: Function,
    q4_g64_gemm_m32_bf16: Function,
    // Wall #1 GB205 SM120 exact FP16 pair-LUT Head GEMV kernel
    lamq_rtr_gemv_lut2_f16: Function,
}

impl Inkling2Kernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(INKLING2_SM120_CUBIN)?;
        Ok(Inkling2Kernels {
            rms_norm_bf16: module.function("inkling2_rms_norm_bf16_kernel")?,
            rms_norm_f32_to_bf16: module.function("inkling2_rms_norm_f32_to_bf16_kernel")?,
            block_attn_res: module.function("inkling2_block_attn_res_kernel")?,
            block_attn_res_fast: module.function("inkling2_block_attn_res_fast_kernel")?,
            block_attn_res_2304_q1: [
                module.function("inkling2_block_attn_res_2304_s2q1_kernel")?,
                module.function("inkling2_block_attn_res_2304_s3q1_kernel")?,
                module.function("inkling2_block_attn_res_2304_s4q1_kernel")?,
                module.function("inkling2_block_attn_res_2304_s5q1_kernel")?,
                module.function("inkling2_block_attn_res_2304_s6q1_kernel")?,
            ],
            block_attn_res_2304_q4: [
                module.function("inkling2_block_attn_res_2304_s2q4_kernel")?,
                module.function("inkling2_block_attn_res_2304_s3q4_kernel")?,
                module.function("inkling2_block_attn_res_2304_s4q4_kernel")?,
                module.function("inkling2_block_attn_res_2304_s5q4_kernel")?,
                module.function("inkling2_block_attn_res_2304_s6q4_kernel")?,
            ],
            controller_norm: module.function("inkling2_controller_norm_kernel")?,
            controller_mix: module.function("inkling2_controller_mix_kernel")?,
            controller_mix_vec: module.function("inkling2_controller_mix_vec_kernel")?,
            controller_mix_tc: module.function("inkling2_controller_mix_tc_kernel")?,
            bf16_gemm_tc: module.function("inkling2_bf16_gemm_tc_kernel")?,
            bf16_gemm_tc_64x128: module.function("inkling2_bf16_gemm_tc_64x128_kernel")?,
            sconv_static: module.function("inkling2_sconv_static_kernel")?,
            sconv_dynamic: module.function("inkling2_sconv_dynamic_kernel")?,
            sconv_commit_state: module.function("inkling2_sconv_commit_state_kernel")?,
            attn_prep_kv_store: module.function("inkling2_attn_prep_kv_store_kernel")?,
            rel_logits_proj: module.function("inkling2_rel_logits_proj_kernel")?,
            rel_logits_proj_tc: module.function("inkling2_rel_logits_proj_tc_kernel")?,
            attn_decode_split: module.function("inkling2_attn_decode_split_kernel")?,
            attn_decode_merge_gate: module.function("inkling2_attn_decode_merge_gate_kernel")?,
            attn_prefill: module.function("inkling2_attn_prefill_kernel")?,
            route_experts: module.function("inkling2_route_experts_kernel")?,
            nvfp4_quant_fouroversix: module.function("inkling2_nvfp4_quant_fouroversix_kernel")?,
            capped_swiglu_nvfp4_quant: module
                .function("inkling2_capped_swiglu_nvfp4_quant_kernel")?,
            capped_swiglu_bf16: module.function("inkling2_capped_swiglu_bf16_kernel")?,
            nvfp4_moe_gemm: module.function("inkling2_nvfp4_moe_gemm_kernel")?,
            mxfp8_w8a16_moe_gemm: module.function("inkling2_mxfp8_w8a16_moe_gemm_kernel")?,
            moe_combine_top8: module.function("inkling2_moe_combine_top8_kernel")?,
            softcap_logits: module.function("inkling2_softcap_logits_kernel")?,
            dspark_mix_rmsnorm: module.function("inkling2_dspark_mix_rmsnorm_kernel")?,
            dspark_rope_kv_store: module.function("inkling2_dspark_rope_kv_store_kernel")?,
            dspark_noncausal_attn: module.function("inkling2_dspark_noncausal_attn_kernel")?,
            dspark_swiglu: module.function("inkling2_dspark_swiglu_kernel")?,
            add_bf16_inplace: module.function("inkling2_add_bf16_inplace_kernel")?,
            dspark_rnn_inputs: module.function("inkling2_dspark_rnn_inputs_kernel")?,
            dspark_rnn_gates: module.function("inkling2_dspark_rnn_gates_kernel")?,
            add_bias_bf16: module.function("inkling2_add_bias_bf16_kernel")?,
            argmax_rows_f32: module.function("inkling2_argmax_rows_f32_kernel")?,
            capped_swiglu_split_bf16: module
                .function("inkling2_capped_swiglu_split_bf16_kernel")?,
            copy_strided_bf16: module.function("inkling2_copy_strided_bf16_kernel")?,
            gather_rows_bf16: module.function("inkling2_gather_rows_bf16_kernel")?,
            scatter_rows_bf16: module.function("inkling2_scatter_rows_bf16_kernel")?,
            scatter_vocab_cols: module.function("inkling2_scatter_vocab_cols_kernel")?,
            build_vram_tiles_m1: module.function("inkling2_build_vram_tiles_m1_kernel")?,
            lamq_moe_direct_gemv: module.function("inkling2_lamq_moe_direct_gemv_kernel")?,
            lamq_moe_grouped_tc: module.function("inkling2_lamq_moe_grouped_tc_kernel")?,
            lamq_moe_mid_fused: module.function("inkling2_lamq_moe_mid_fused_kernel")?,
            lamq_rht_out_masked: module.function("inkling2_lamq_rht_out_masked_kernel")?,
            lamq_rht_in_batch5: module.function("inkling2_lamq_rht_in_batch5_kernel")?,
            lamq_rht_out_batch5: module.function("inkling2_lamq_rht_out_batch5_kernel")?,
            lamq_moe_direct_gemv_r2: module.function("inkling2_lamq_moe_direct_gemv_r2_kernel")?,
            build_moe_dedup: module.function("inkling2_build_moe_dedup_kernel")?,
            lamq_moe_direct_gemv_dedup4: module
                .function("inkling2_lamq_moe_direct_gemv_dedup4_kernel")?,
            lamq_moe_grouped_qmma: {
                let f = module.function("inkling2_lamq_moe_grouped_qmma_kernel")?;
                f.set_max_dynamic_shared(65_536)?;
                f
            },
            lamq_rht_in_batch8: module.function("inkling2_lamq_rht_in_batch8_kernel")?,
            lamq_rht_out_combine_top8: module
                .function("inkling2_lamq_rht_out_combine_top8_kernel")?,
            lamq_moe_mid_fused_r2: module.function("inkling2_lamq_moe_mid_fused_r2_kernel")?,
            lamq_moe_mid_fused_r3: module.function("inkling2_lamq_moe_mid_fused_r3_kernel")?,
            lamq_rht_out_scatter_f32: module
                .function("inkling2_lamq_rht_out_scatter_f32_kernel")?,
            lamq_moe_mid_fused_w4: module.function("inkling2_lamq_moe_mid_fused_w4_kernel")?,
            lamq_rht_out_scatter_w4: module
                .function("inkling2_lamq_rht_out_scatter_w4_kernel")?,
            scatter_accum_bf16_to_f32: module
                .function("inkling2_scatter_accum_bf16_to_f32_kernel")?,
            nvfp4_moe_omma: module.function("inkling2_nvfp4_moe_omma_kernel")?,
            nvfp4_moe_omma_64x128x128: module
                .function("inkling2_nvfp4_moe_omma_64x128x128_kernel")?,
            mxfp8_quant: module.function("inkling2_mxfp8_quant_kernel")?,
            mxfp8_moe_qmma: module.function("inkling2_mxfp8_moe_qmma_kernel")?,
            attn_prefill_tc: module.function("inkling2_attn_prefill_tc_kernel")?,
            attn_prefill_tc_r2: module.function("inkling2_attn_prefill_tc_r2_kernel")?,
            f32_to_bf16_add: module.function("inkling2_f32_to_bf16_add_kernel")?,
            add_f32_to_bf16_inplace: module.function("inkling2_add_f32_to_bf16_inplace_kernel")?,
            zero_f32: module.function("inkling2_zero_f32_kernel")?,
            attn_prep_kv_store_fp8: module.function("inkling2_attn_prep_kv_store_fp8_kernel")?,
            attn_decode_split_fp8: module.function("inkling2_attn_decode_split_fp8_kernel")?,
            attn_prefill_fp8_qmma: module.function("inkling2_attn_prefill_fp8_qmma_kernel")?,
            attn_prefill_fp8_qmma_fa4_vtma: {
                let f = module
                    .function("inkling2_attn_prefill_fp8_qmma_fa4_w16_vtma_t2_kernel")?;
                f.set_max_dynamic_shared(INKLING_FA4_VTMA_SMEM as i32)?;
                f
            },
            dspark_rope_kv_store_fp8: module
                .function("inkling2_dspark_rope_kv_store_fp8_kernel")?,
            dspark_noncausal_attn_fp8: module
                .function("inkling2_dspark_noncausal_attn_fp8_kernel")?,
            lamq_moe_direct_gemv_v3_f32_smem: module
                .function("inkling2_lamq_moe_direct_gemv_v3_f32_smem_kernel")?,
            lamq_moe_direct_gemv_v3_ldg_f16: module
                .function("inkling2_lamq_moe_direct_gemv_v3_ldg_f16_kernel")?,
            lamq_moe_direct_gemv_v3_ldg_f32: module
                .function("inkling2_lamq_moe_direct_gemv_v3_ldg_f32_kernel")?,
            q4_g64_quant_bf16: module.function("inkling2_q4_g64_quant_bf16_kernel")?,
            q4_g64_gemv_m1_k256_bf16: module
                .function("inkling2_q4_g64_gemv_m1_k256_bf16_kernel")?,
            q4_g64_gemm_bf16: module.function("inkling2_q4_g64_gemm_bf16_kernel")?,
            q4_g64_gemm_hmma_m8_kw4_bf16: module
                .function("inkling2_q4_g64_gemm_hmma_m8_kw4_bf16_kernel")?,
            q4_g64_gemm_hmma_m8_kw8_bf16: module
                .function("inkling2_q4_g64_gemm_hmma_m8_kw8_bf16_kernel")?,
            q4_g64_gemm_hmma_m64x32_bf16: module
                .function("inkling2_q4_g64_gemm_hmma_m64x32_bf16_kernel")?,
            q4_g64_gemm_m32_bf16: module.function("inkling2_q4_g64_gemm_m32_bf16_kernel")?,
            lamq_rtr_gemv_lut2_f16: {
                let f = module.function("inkling2_lamq_rtr_gemv_lut2_f16_kernel")?;
                f.set_max_dynamic_shared(INKLING_LUT2_SMEM as i32)?;
                f
            },
            _module: module,
        })
    }

    pub fn rms_norm_bf16(
        &self,
        stream: &Stream,
        x: u64,
        w: u64,
        out: u64,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(w)
            .p(out)
            .i(rows as i32)
            .i(dim as i32)
            .f(eps)
            .launch(&self.rms_norm_bf16, (rows as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn rms_norm_f32_to_bf16(
        &self,
        stream: &Stream,
        x: u64,
        w: u64,
        out: u64,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(w)
            .p(out)
            .i(rows as i32)
            .i(dim as i32)
            .f(eps)
            .launch(
                &self.rms_norm_f32_to_bf16,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn block_attn_res(
        &self,
        stream: &Stream,
        sources: &[u64],
        partial_addend: u64,
        queries: u64,
        out: u64,
        rows: usize,
        dim: usize,
        num_queries: usize,
        normalize_values: bool,
    ) -> EResult<()> {
        let mut pack = SrcPtrPack6::from_slice(sources);
        let mut num_src = sources.len() as i32;
        let mut addend = partial_addend;
        let mut q_ptr = queries;
        let mut out_ptr = out;
        let mut rows_i = rows as i32;
        let mut dim_i = dim as i32;
        let mut nq_i = num_queries as i32;
        let mut norm_i = i32::from(normalize_values);
        if (1..=6).contains(&sources.len())
            && (1..=4).contains(&num_queries)
            && dim.is_multiple_of(8)
            && dim <= 4096
        {
            let mut params: [*mut c_void; 9] = [
                (&mut pack as *mut SrcPtrPack6).cast(),
                (&mut num_src as *mut i32).cast(),
                (&mut addend as *mut u64).cast(),
                (&mut q_ptr as *mut u64).cast(),
                (&mut out_ptr as *mut u64).cast(),
                (&mut rows_i as *mut i32).cast(),
                (&mut dim_i as *mut i32).cast(),
                (&mut nq_i as *mut i32).cast(),
                (&mut norm_i as *mut i32).cast(),
            ];
            if dim == 2304 {
                let s_idx = sources.len().max(2) - 2;
                let func = if num_queries == 1 {
                    &self.block_attn_res_2304_q1[s_idx]
                } else {
                    &self.block_attn_res_2304_q4[s_idx]
                };
                func.launch((rows as u32, 1, 1), (256, 1, 1), 0, Some(stream), &mut params)?;
                return Ok(());
            }
            let has_add = partial_addend != 0;
            let bf16_src = sources.len() - usize::from(has_add);
            let last_off = (bf16_src * dim * 2).next_multiple_of(16);
            let smem = (last_off + if has_add { dim * 4 } else { 0 }) as u32;
            self.block_attn_res_fast.launch(
                (rows as u32, 1, 1),
                (256, 1, 1),
                smem,
                Some(stream),
                &mut params,
            )?;
            return Ok(());
        }
        let mut params: [*mut c_void; 8] = [
            (&mut pack as *mut SrcPtrPack6).cast(),
            (&mut num_src as *mut i32).cast(),
            (&mut addend as *mut u64).cast(),
            (&mut q_ptr as *mut u64).cast(),
            (&mut out_ptr as *mut u64).cast(),
            (&mut rows_i as *mut i32).cast(),
            (&mut dim_i as *mut i32).cast(),
            (&mut norm_i as *mut i32).cast(),
        ];
        self.block_attn_res.launch(
            (rows as u32, num_queries as u32, 1),
            (256, 1, 1),
            0,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    pub fn controller_norm(
        &self,
        stream: &Stream,
        dest: u64,
        msg: u64,
        normed_out: u64,
        rows: usize,
        dim: usize,
        num_streams: usize,
        dest_broadcast: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(dest)
            .p(msg)
            .p(normed_out)
            .i(rows as i32)
            .i(dim as i32)
            .i(i32::from(dest_broadcast))
            .launch(
                &self.controller_norm,
                (rows as u32, num_streams as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn controller_mix(
        &self,
        stream: &Stream,
        hidden: u64,
        gain_w: u64,
        forget_w: u64,
        dest: u64,
        msg: u64,
        out: u64,
        rows: usize,
        dim: usize,
        rank: usize,
    ) -> EResult<()> {
        if rows >= 16 && rank == 64 && dim.is_multiple_of(2) {
            return KernelArgs::new()
                .p(hidden)
                .p(gain_w)
                .p(forget_w)
                .p(dest)
                .p(msg)
                .p(out)
                .i(rows as i32)
                .i(dim as i32)
                .launch(
                    &self.controller_mix_tc,
                    (ceil_div(dim, 64), ceil_div(rows, 64), 1),
                    (128, 1, 1),
                    0,
                    stream,
                );
        }
        if rank == 64 {
            return KernelArgs::new()
                .p(hidden)
                .p(gain_w)
                .p(forget_w)
                .p(dest)
                .p(msg)
                .p(out)
                .i(rows as i32)
                .i(dim as i32)
                .launch(
                    &self.controller_mix_vec,
                    (ceil_div(dim, 32), rows as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                );
        }
        KernelArgs::new()
            .p(hidden)
            .p(gain_w)
            .p(forget_w)
            .p(dest)
            .p(msg)
            .p(out)
            .i(rows as i32)
            .i(dim as i32)
            .i(rank as i32)
            .launch(
                &self.controller_mix,
                (ceil_div(dim, 256), rows as u32, 1),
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
        let use_64 = (64..=1024).contains(&m) && {
            static B64: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *B64.get_or_init(|| {
                std::env::var("NEMOCHONK_INKLING_BF16_64")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(true)
            })
        };
        let (func, gy) = if use_64 {
            (&self.bf16_gemm_tc_64x128, ceil_div(m, 64))
        } else {
            (&self.bf16_gemm_tc, ceil_div(m, 128))
        };
        KernelArgs::new()
            .p(w)
            .p(x)
            .p(out_bf16)
            .p(out_f32)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .launch(func, (ceil_div(n, 128), gy, 1), (256, 1, 1), 0, stream)
    }

    pub fn sconv_static(
        &self,
        stream: &Stream,
        x: u64,
        state_in: u64,
        weight: u64,
        out: u64,
        state_out: u64,
        raw_inputs_out: u64,
        attn_in: u64,
        partial_in: u64,
        tokens: usize,
        width: usize,
        x_stride: usize,
        x_col_off: usize,
        state_stride: usize,
    ) -> EResult<()> {
        let tpc: usize = {
            static TPC: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *TPC.get_or_init(|| {
                std::env::var("NEMOCHONK_SCONV_TPC")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .map(|v| v.clamp(1, 64))
                    .unwrap_or(16)
            })
        };
        let gy = ceil_div(tokens, tpc).max(1);
        KernelArgs::new()
            .p(x)
            .p(state_in)
            .p(weight)
            .p(out)
            .p(state_out)
            .p(raw_inputs_out)
            .p(attn_in)
            .p(partial_in)
            .i(tokens as i32)
            .i(width as i32)
            .i(x_stride as i32)
            .i(x_col_off as i32)
            .i(state_stride as i32)
            .launch(
                &self.sconv_static,
                (ceil_div(width, 256), gy, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn sconv_dynamic(
        &self,
        stream: &Stream,
        x: u64,
        state_in: u64,
        static_w: u64,
        dynamic: u64,
        out: u64,
        state_out: u64,
        raw_inputs_out: u64,
        tokens: usize,
        width: usize,
        head_dim: usize,
        x_stride: usize,
        x_col_off: usize,
        dyn_stride: usize,
        dyn_col_off: usize,
        state_stride: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(state_in)
            .p(static_w)
            .p(dynamic)
            .p(out)
            .p(state_out)
            .p(raw_inputs_out)
            .i(tokens as i32)
            .i(width as i32)
            .i(head_dim as i32)
            .i(x_stride as i32)
            .i(x_col_off as i32)
            .i(dyn_stride as i32)
            .i(dyn_col_off as i32)
            .i(state_stride as i32)
            .launch(
                &self.sconv_dynamic,
                (ceil_div(width, 256), tokens as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn sconv_commit_state(
        &self,
        stream: &Stream,
        initial_state: u64,
        raw_inputs: u64,
        dst_state: u64,
        visits: usize,
        verify_tokens: usize,
        state_stride: usize,
        committed: usize,
    ) -> EResult<()> {
        let total = visits * 3 * state_stride;
        KernelArgs::new()
            .p(initial_state)
            .p(raw_inputs)
            .p(dst_state)
            .i(visits as i32)
            .i(verify_tokens as i32)
            .i(state_stride as i32)
            .i(committed as i32)
            .launch(
                &self.sconv_commit_state,
                (ceil_div(total, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn attn_prep_kv_store(
        &self,
        stream: &Stream,
        q_in: u64,
        r_in: u64,
        k_in: u64,
        v_in: u64,
        q_scale: u64,
        rel_scale: u64,
        q_out: u64,
        r_out: u64,
        k_cache: u64,
        v_cache: u64,
        tokens: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        q_stride: usize,
        r_stride: usize,
        q_col_off: usize,
        r_col_off: usize,
        qk_clip: f32,
        rel_clip: f32,
        eps: f32,
        is_global: bool,
        log_n_floor: f32,
        log_alpha: f32,
        ring_cap: usize,
        pos_ptr: u64,
    ) -> EResult<()> {
        // 26 args: pack directly since KernelArgs holds 24!
        let mut p_qi = q_in;
        let mut p_ri = r_in;
        let mut p_ki = k_in;
        let mut p_vi = v_in;
        let mut p_qs = q_scale;
        let mut p_rs = rel_scale;
        let mut p_qo = q_out;
        let mut p_ro = r_out;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut i_tok = tokens as i32;
        let mut i_pos = start_pos as i32;
        let mut i_nq = n_q as i32;
        let mut i_nkv = n_kv as i32;
        let mut i_qst = q_stride as i32;
        let mut i_rst = r_stride as i32;
        let mut i_qco = q_col_off as i32;
        let mut i_rco = r_col_off as i32;
        let mut f_qkc = qk_clip;
        let mut f_rc = rel_clip;
        let mut f_eps = eps;
        let mut i_glob = i32::from(is_global);
        let mut f_lnf = log_n_floor;
        let mut f_la = log_alpha;
        let mut i_rcap = ring_cap as i32;
        let mut p_pos = pos_ptr;

        let mut params: [*mut c_void; 26] = [
            (&mut p_qi as *mut u64).cast(),
            (&mut p_ri as *mut u64).cast(),
            (&mut p_ki as *mut u64).cast(),
            (&mut p_vi as *mut u64).cast(),
            (&mut p_qs as *mut u64).cast(),
            (&mut p_rs as *mut u64).cast(),
            (&mut p_qo as *mut u64).cast(),
            (&mut p_ro as *mut u64).cast(),
            (&mut p_kc as *mut u64).cast(),
            (&mut p_vc as *mut u64).cast(),
            (&mut i_tok as *mut i32).cast(),
            (&mut i_pos as *mut i32).cast(),
            (&mut i_nq as *mut i32).cast(),
            (&mut i_nkv as *mut i32).cast(),
            (&mut i_qst as *mut i32).cast(),
            (&mut i_rst as *mut i32).cast(),
            (&mut i_qco as *mut i32).cast(),
            (&mut i_rco as *mut i32).cast(),
            (&mut f_qkc as *mut f32).cast(),
            (&mut f_rc as *mut f32).cast(),
            (&mut f_eps as *mut f32).cast(),
            (&mut i_glob as *mut i32).cast(),
            (&mut f_lnf as *mut f32).cast(),
            (&mut f_la as *mut f32).cast(),
            (&mut i_rcap as *mut i32).cast(),
            (&mut p_pos as *mut u64).cast(),
        ];
        self.attn_prep_kv_store.launch(
            ((2 * n_q + n_kv) as u32, tokens as u32, 1),
            (32, 1, 1),
            0,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    pub fn rel_logits_proj(
        &self,
        stream: &Stream,
        r_out: u64,
        rel_proj: u64,
        rel_logits: u64,
        rows: usize,
        n_q: usize,
        rel_extent: usize,
    ) -> EResult<()> {
        let m_tot = rows * n_q;
        if m_tot > 0 && rel_extent.is_multiple_of(128) && rel_extent >= 128 {
            return KernelArgs::new()
                .p(r_out)
                .p(rel_proj)
                .p(rel_logits)
                .i(m_tot as i32)
                .i(rel_extent as i32)
                .launch(
                    &self.rel_logits_proj_tc,
                    ((rel_extent / 128) as u32, ceil_div(m_tot, 64), 1),
                    (128, 1, 1),
                    0,
                    stream,
                );
        }
        KernelArgs::new()
            .p(r_out)
            .p(rel_proj)
            .p(rel_logits)
            .i(rows as i32)
            .i(n_q as i32)
            .i(rel_extent as i32)
            .launch(
                &self.rel_logits_proj,
                (n_q as u32, rows as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    pub fn attn_decode_split_merge(
        &self,
        stream: &Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        rel_logits: u64,
        gate_buf: u64,
        sink_buf: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        rel_extent: usize,
        ring_cap: usize,
        num_splits: usize,
        gate_stride: usize,
        gate_col_off: usize,
        sink_stride: usize,
        sink_col_off: usize,
        pos_ptr: u64,
    ) -> EResult<()> {
        let gqa = n_q / n_kv;
        let threads = (gqa * 32) as u32;
        KernelArgs::new()
            .p(q)
            .p(k_cache)
            .p(v_cache)
            .p(rel_logits)
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(rel_extent as i32)
            .i(ring_cap as i32)
            .i(num_splits as i32)
            .p(pos_ptr)
            .launch(
                &self.attn_decode_split,
                (num_splits as u32, n_kv as u32, ceil_div(t_rows, 4)),
                (threads, 1, 1),
                0,
                stream,
            )?;
        KernelArgs::new()
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(gate_buf)
            .p(sink_buf)
            .p(out)
            .i(t_rows as i32)
            .i(n_q as i32)
            .i(num_splits as i32)
            .i(gate_stride as i32)
            .i(gate_col_off as i32)
            .i(sink_stride as i32)
            .i(sink_col_off as i32)
            .launch(
                &self.attn_decode_merge_gate,
                (n_q as u32, t_rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    pub fn attn_prefill(
        &self,
        stream: &Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        rel_logits: u64,
        gate_buf: u64,
        sink_buf: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        rel_extent: usize,
        ring_cap: usize,
        gate_stride: usize,
        gate_col_off: usize,
        sink_stride: usize,
        sink_col_off: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q)
            .p(k_cache)
            .p(v_cache)
            .p(rel_logits)
            .p(gate_buf)
            .p(sink_buf)
            .p(out)
            .i(t_rows as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(rel_extent as i32)
            .i(ring_cap as i32)
            .i(gate_stride as i32)
            .i(gate_col_off as i32)
            .i(sink_stride as i32)
            .i(sink_col_off as i32)
            .launch(
                &self.attn_prefill,
                (ceil_div(t_rows, 4), n_kv as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    pub fn route_experts(
        &self,
        stream: &Stream,
        logits: u64,
        bias: u64,
        out_ids: u64,
        out_weights: u64,
        rows: usize,
        route_scale: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(logits)
            .p(bias)
            .p(out_ids)
            .p(out_weights)
            .i(rows as i32)
            .f(route_scale)
            .launch(&self.route_experts, (rows as u32, 1, 1), (32, 1, 1), 0, stream)
    }

    pub fn nvfp4_quant_fouroversix(
        &self,
        stream: &Stream,
        x: u64,
        out_codes: u64,
        out_scales: u64,
        out_amax: u64,
        rows: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(out_codes)
            .p(out_scales)
            .p(out_amax)
            .i(rows as i32)
            .i(k as i32)
            .launch(
                &self.nvfp4_quant_fouroversix,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn capped_swiglu_nvfp4_quant(
        &self,
        stream: &Stream,
        w13_out: u64,
        gammas: u64,
        route_indices: u64,
        out_codes: u64,
        out_scales: u64,
        out_amax: u64,
        routes: usize,
        f_dim: usize,
        gate_cap: f32,
        up_cap: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(w13_out)
            .p(gammas)
            .p(route_indices)
            .p(out_codes)
            .p(out_scales)
            .p(out_amax)
            .i(routes as i32)
            .i(f_dim as i32)
            .f(gate_cap)
            .f(up_cap)
            .launch(
                &self.capped_swiglu_nvfp4_quant,
                (routes as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn capped_swiglu_bf16(
        &self,
        stream: &Stream,
        w13_out: u64,
        gammas: u64,
        route_indices: u64,
        out_bf16: u64,
        routes: usize,
        f_dim: usize,
        gate_cap: f32,
        up_cap: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(w13_out)
            .p(gammas)
            .p(route_indices)
            .p(out_bf16)
            .i(routes as i32)
            .i(f_dim as i32)
            .f(gate_cap)
            .f(up_cap)
            .launch(
                &self.capped_swiglu_bf16,
                (ceil_div(routes * f_dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn nvfp4_moe_gemm(
        &self,
        stream: &Stream,
        x_codes: u64,
        x_scales: u64,
        x_amax: u64,
        w_codes: u64,
        w_scales: u64,
        w_amax: u64,
        w_denom: f32,
        tiles: u64,
        src_rows: u64,
        dst_rows: u64,
        y_out: u64,
        n: usize,
        k: usize,
        num_tiles: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_codes)
            .p(x_scales)
            .p(x_amax)
            .p(w_codes)
            .p(w_scales)
            .p(w_amax)
            .f(w_denom)
            .p(tiles)
            .p(src_rows)
            .p(dst_rows)
            .p(y_out)
            .i(n as i32)
            .i(k as i32)
            .i(num_tiles as i32)
            .launch(
                &self.nvfp4_moe_gemm,
                (ceil_div(n, 8), num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn mxfp8_w8a16_moe_gemm(
        &self,
        stream: &Stream,
        x_bf16: u64,
        w_fp8: u64,
        w_scales: u64,
        tiles: u64,
        src_rows: u64,
        dst_rows: u64,
        y_out: u64,
        n: usize,
        k: usize,
        num_tiles: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_bf16)
            .p(w_fp8)
            .p(w_scales)
            .p(tiles)
            .p(src_rows)
            .p(dst_rows)
            .p(y_out)
            .i(n as i32)
            .i(k as i32)
            .i(num_tiles as i32)
            .launch(
                &self.mxfp8_w8a16_moe_gemm,
                (ceil_div(n, 8), num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn moe_combine_top8(
        &self,
        stream: &Stream,
        route_out: u64,
        out: u64,
        tokens: usize,
        dim: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(route_out)
            .p(out)
            .i(tokens as i32)
            .i(dim as i32)
            .launch(
                &self.moe_combine_top8,
                (ceil_div(dim, 256), tokens as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn softcap_logits(
        &self,
        stream: &Stream,
        base_f32: u64,
        base_bf16: u64,
        bias_bf16: u64,
        out_f32: u64,
        rows: usize,
        vocab: usize,
        base_stride: usize,
        bias_stride: usize,
        base_is_bf16: bool,
        cap: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(base_f32)
            .p(base_bf16)
            .p(bias_bf16)
            .p(out_f32)
            .i(rows as i32)
            .i(vocab as i32)
            .i(base_stride as i32)
            .i(bias_stride as i32)
            .i(i32::from(base_is_bf16))
            .f(cap)
            .launch(
                &self.softcap_logits,
                (ceil_div(vocab, 256), rows as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn dspark_mix_rmsnorm(
        &self,
        stream: &Stream,
        taps: u64,
        alpha: [f32; 4],
        weight: u64,
        out: u64,
        rows: usize,
        tap_row_stride: usize,
        dim: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(taps)
            .f(alpha[0])
            .f(alpha[1])
            .f(alpha[2])
            .f(alpha[3])
            .p(weight)
            .p(out)
            .i(rows as i32)
            .i(tap_row_stride as i32)
            .i(dim as i32)
            .f(eps)
            .launch(
                &self.dspark_mix_rmsnorm,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn dspark_rope_kv_store(
        &self,
        stream: &Stream,
        in_buf: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        q_out: u64,
        k_cache: u64,
        v_cache: u64,
        rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        ring_cap: usize,
        mode: i32,
        eps: f32,
        rope_theta: f32,
    ) -> EResult<()> {
        let grid_x = if mode == 0 { n_kv } else { n_q + n_kv };
        KernelArgs::new()
            .p(in_buf)
            .p(q_norm_w)
            .p(k_norm_w)
            .p(q_out)
            .p(k_cache)
            .p(v_cache)
            .i(rows as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(ring_cap as i32)
            .i(mode)
            .f(eps)
            .f(rope_theta)
            .launch(
                &self.dspark_rope_kv_store,
                (grid_x as u32, rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    pub fn dspark_noncausal_attn(
        &self,
        stream: &Stream,
        q_blk: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        block_size: usize,
        frontier: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        ring_cap: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_blk)
            .p(k_cache)
            .p(v_cache)
            .p(out)
            .i(block_size as i32)
            .i(frontier as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(ring_cap as i32)
            .launch(
                &self.dspark_noncausal_attn,
                (n_q as u32, block_size as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    pub fn dspark_swiglu(
        &self,
        stream: &Stream,
        gate_up: u64,
        out: u64,
        rows: usize,
        f_dim: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(gate_up)
            .p(out)
            .i(rows as i32)
            .i(f_dim as i32)
            .launch(
                &self.dspark_swiglu,
                (ceil_div(rows * f_dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn add_bf16_inplace(
        &self,
        stream: &Stream,
        dst: u64,
        src: u64,
        n_elems: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(dst)
            .p(src)
            .i(n_elems as i32)
            .launch(
                &self.add_bf16_inplace,
                (ceil_div(n_elems, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn dspark_rnn_inputs(
        &self,
        stream: &Stream,
        state: u64,
        markov_w1: u64,
        hidden: u64,
        f_rnn: u64,
        out: u64,
        prev_token: u32,
        rank: usize,
        hidden_size: usize,
    ) -> EResult<()> {
        let total = 2 * rank + 2 * hidden_size;
        KernelArgs::new()
            .p(state)
            .p(markov_w1)
            .p(hidden)
            .p(f_rnn)
            .p(out)
            .u(prev_token)
            .i(rank as i32)
            .i(hidden_size as i32)
            .launch(
                &self.dspark_rnn_inputs,
                (ceil_div(total, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn dspark_rnn_gates(
        &self,
        stream: &Stream,
        proj_out: u64,
        rnn_bias: u64,
        state_in: u64,
        state_out: u64,
        latent_out: u64,
        rank: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(proj_out)
            .p(rnn_bias)
            .p(state_in)
            .p(state_out)
            .p(latent_out)
            .i(rank as i32)
            .launch(
                &self.dspark_rnn_gates,
                (1, 1, 1),
                (rank as u32, 1, 1),
                0,
                stream,
            )
    }

    pub fn add_bias_bf16(
        &self,
        stream: &Stream,
        x: u64,
        bias: u64,
        n_elems: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(bias)
            .i(n_elems as i32)
            .launch(
                &self.add_bias_bf16,
                (ceil_div(n_elems, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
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
            .launch(
                &self.argmax_rows_f32,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn capped_swiglu_split_bf16(
        &self,
        stream: &Stream,
        w13_out: u64,
        gammas: u64,
        route_indices: u64,
        out_bf16: u64,
        routes: usize,
        f_dim: usize,
        gate_cap: f32,
        up_cap: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(w13_out)
            .p(gammas)
            .p(route_indices)
            .p(out_bf16)
            .i(routes as i32)
            .i(f_dim as i32)
            .f(gate_cap)
            .f(up_cap)
            .launch(
                &self.capped_swiglu_split_bf16,
                (ceil_div(routes * f_dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn copy_strided_bf16(
        &self,
        stream: &Stream,
        src: u64,
        dst: u64,
        rows: usize,
        cols: usize,
        dst_stride: usize,
        dst_col_off: usize,
    ) -> EResult<()> {
        let aligned8 = ((src | dst) & 15) == 0
            && (cols.is_multiple_of(8) && dst_stride.is_multiple_of(8) && dst_col_off.is_multiple_of(8));
        let total = if aligned8 { rows * (cols / 8) } else { rows * cols };
        KernelArgs::new()
            .p(src)
            .p(dst)
            .i(rows as i32)
            .i(cols as i32)
            .i(dst_stride as i32)
            .i(dst_col_off as i32)
            .launch(
                &self.copy_strided_bf16,
                (ceil_div(total, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn gather_rows_bf16(
        &self,
        stream: &Stream,
        src: u64,
        row_ids: u64,
        dst: u64,
        num_rows: usize,
        dim: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(src)
            .p(row_ids)
            .p(dst)
            .i(num_rows as i32)
            .i(dim as i32)
            .launch(
                &self.gather_rows_bf16,
                (ceil_div(num_rows * dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn scatter_rows_bf16(
        &self,
        stream: &Stream,
        src: u64,
        row_ids: u64,
        dst: u64,
        num_rows: usize,
        dim: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(src)
            .p(row_ids)
            .p(dst)
            .i(num_rows as i32)
            .i(dim as i32)
            .launch(
                &self.scatter_rows_bf16,
                (ceil_div(num_rows * dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn scatter_vocab_cols(
        &self,
        stream: &Stream,
        src_bf16: u64,
        order: u64,
        dst_f32: u64,
        dst_bf16: u64,
        rows: usize,
        bucket_rows: usize,
        vocab: usize,
        total_cols: usize,
        col_off: usize,
        mode: i32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(src_bf16)
            .p(order)
            .p(dst_f32)
            .p(dst_bf16)
            .i(rows as i32)
            .i(bucket_rows as i32)
            .i(vocab as i32)
            .i(total_cols as i32)
            .i(col_off as i32)
            .i(mode)
            .launch(
                &self.scatter_vocab_cols,
                (ceil_div(bucket_rows, 256), rows as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn build_vram_tiles_direct(
        &self,
        stream: &Stream,
        expert_ids: u64,
        tiles: u64,
        w13_src: u64,
        w13_dst: u64,
        w2_rows: u64,
        routes: usize,
        top_k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(expert_ids)
            .p(tiles)
            .p(w13_src)
            .p(w13_dst)
            .p(w2_rows)
            .i(routes as i32)
            .i(top_k as i32)
            .launch(&self.build_vram_tiles_m1, (1, 1, 1), (64, 1, 1), 0, stream)
    }

    pub fn lamq_moe_direct_gemv(
        &self,
        stream: &Stream,
        x_unrot: u64,
        x_rot: u64,
        expert_ids: u64,
        exp_map: u64,
        table: u64,
        y_rot: u64,
        y_final: u64,
        routes: usize,
        src_div: usize,
        m_out: usize,
        n_in: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x_unrot)
            .p(x_rot)
            .p(expert_ids)
            .p(exp_map)
            .p(table)
            .p(y_rot)
            .p(y_final)
            .i(routes as i32)
            .i(src_div as i32)
            .i(m_out as i32)
            .i(n_in as i32)
            .launch(
                &self.lamq_moe_direct_gemv,
                (ceil_div(m_out, 32), routes as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_moe_grouped_tc(
        &self,
        stream: &Stream,
        x_unrot: u64,
        x_rot: u64,
        exp_map: u64,
        table: u64,
        tiles: u64,
        src_rows: u64,
        dst_rows: u64,
        y_rot: u64,
        y_final: u64,
        m_out: usize,
        n_in: usize,
        num_tiles: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_unrot)
            .p(x_rot)
            .p(exp_map)
            .p(table)
            .p(tiles)
            .p(src_rows)
            .p(dst_rows)
            .p(y_rot)
            .p(y_final)
            .i(m_out as i32)
            .i(n_in as i32)
            .i(num_tiles as i32)
            .launch(
                &self.lamq_moe_grouped_tc,
                (ceil_div(m_out, 64), num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_moe_mid_fused(
        &self,
        stream: &Stream,
        gu_u_rot: u64,
        gu_y_nvfp4: u64,
        gu_signs_out: u64,
        dn_signs_in: u64,
        paley72: u64,
        expert_ids: u64,
        gu_exp_map: u64,
        dn_exp_map: u64,
        gammas: u64,
        mid_unrot_out: u64,
        mid_rot_out: u64,
        routes: usize,
        gate_cap: f32,
        up_cap: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(gu_u_rot)
            .p(gu_y_nvfp4)
            .p(gu_signs_out)
            .p(dn_signs_in)
            .p(paley72)
            .p(expert_ids)
            .p(gu_exp_map)
            .p(dn_exp_map)
            .p(gammas)
            .p(mid_unrot_out)
            .p(mid_rot_out)
            .i(routes as i32)
            .f(gate_cap)
            .f(up_cap)
            .launch(
                &self.lamq_moe_mid_fused,
                (routes as u32, 1, 1),
                (256, 1, 1),
                ((2304 + 32 * 73) * 4) as u32,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_omma(
        &self,
        stream: &Stream,
        x_codes: u64,
        x_scales: u64,
        x_amax: u64,
        w_codes: u64,
        w_scales: u64,
        w_amax: u64,
        w_denom: f32,
        tiles: u64,
        src_rows: u64,
        dst_rows: u64,
        y_out_bf16: u64,
        y_out_f32: u64,
        n: usize,
        k: usize,
        num_tiles: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        let omma_min: usize = {
            static OM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *OM.get_or_init(|| {
                std::env::var("NEMOCHONK_INKLING_OMMA_128_MIN")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(4)
            })
        };
        let use_128 = k.is_multiple_of(128) && num_tiles >= omma_min && {
            static O128: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *O128.get_or_init(|| {
                std::env::var("NEMOCHONK_INKLING_OMMA_128")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(true)
            })
        };
        let (func, gx, tx) = if use_128 {
            (&self.nvfp4_moe_omma_64x128x128, ceil_div(n, 128), 256u32)
        } else {
            (&self.nvfp4_moe_omma, ceil_div(n, 64), 128u32)
        };
        KernelArgs::new()
            .p(x_codes)
            .p(x_scales)
            .p(x_amax)
            .p(w_codes)
            .p(w_scales)
            .p(w_amax)
            .f(w_denom)
            .p(tiles)
            .p(src_rows)
            .p(dst_rows)
            .p(y_out_bf16)
            .p(y_out_f32)
            .i(n as i32)
            .i(k as i32)
            .i(num_tiles as i32)
            .launch(func, (gx, num_tiles as u32, 1), (tx, 1, 1), 0, stream)
    }

    pub fn mxfp8_quant(
        &self,
        stream: &Stream,
        x: u64,
        out_fp8: u64,
        out_scales: u64,
        rows: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(out_fp8)
            .p(out_scales)
            .i(rows as i32)
            .i(k as i32)
            .launch(
                &self.mxfp8_quant,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_moe_qmma(
        &self,
        stream: &Stream,
        x_fp8: u64,
        x_scales: u64,
        w_fp8: u64,
        w_scales: u64,
        tiles: u64,
        src_rows: u64,
        dst_rows: u64,
        y_out_bf16: u64,
        y_out_f32: u64,
        n: usize,
        k: usize,
        num_tiles: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_fp8)
            .p(x_scales)
            .p(w_fp8)
            .p(w_scales)
            .p(tiles)
            .p(src_rows)
            .p(dst_rows)
            .p(y_out_bf16)
            .p(y_out_f32)
            .i(n as i32)
            .i(k as i32)
            .i(num_tiles as i32)
            .launch(
                &self.mxfp8_moe_qmma,
                (ceil_div(n, 64), num_tiles as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_prefill_tc(
        &self,
        stream: &Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        rel_logits: u64,
        gate_buf: u64,
        sink_buf: u64,
        out: u64,
        t_q: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        rel_extent: usize,
        ring_cap: usize,
        gate_stride: usize,
        gate_col_off: usize,
        sink_stride: usize,
        sink_col_off: usize,
    ) -> EResult<()> {
        let use_r2 = {
            static R2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *R2.get_or_init(|| {
                std::env::var("NEMOCHONK_INKLING_ATTN_R2")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(true)
            })
        };
        let (func, gx) = if use_r2 {
            (&self.attn_prefill_tc_r2, ceil_div(t_q, 64))
        } else {
            (&self.attn_prefill_tc, ceil_div(t_q, 32))
        };
        KernelArgs::new()
            .p(q)
            .p(k_cache)
            .p(v_cache)
            .p(rel_logits)
            .p(gate_buf)
            .p(sink_buf)
            .p(out)
            .i(t_q as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(rel_extent as i32)
            .i(ring_cap as i32)
            .i(gate_stride as i32)
            .i(gate_col_off as i32)
            .i(sink_stride as i32)
            .i(sink_col_off as i32)
            .launch(func, (gx, n_q as u32, 1), (128, 1, 1), 0, stream)
    }

    pub fn f32_to_bf16_add(
        &self,
        stream: &Stream,
        in_f32: u64,
        extra_f32: u64,
        out_bf16: u64,
        n_elems: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(in_f32)
            .p(extra_f32)
            .p(out_bf16)
            .i(n_elems as i32)
            .launch(
                &self.f32_to_bf16_add,
                (ceil_div(n_elems, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn add_f32_to_bf16_inplace(
        &self,
        stream: &Stream,
        dst_bf16: u64,
        src_f32: u64,
        n_elems: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(dst_bf16)
            .p(src_f32)
            .i(n_elems as i32)
            .launch(
                &self.add_f32_to_bf16_inplace,
                (ceil_div(n_elems, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn zero_f32(&self, stream: &Stream, dst: u64, n_elems: usize) -> EResult<()> {
        KernelArgs::new()
            .p(dst)
            .i(n_elems as i32)
            .launch(
                &self.zero_f32,
                (ceil_div(n_elems, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn scatter_accum_bf16_to_f32(
        &self,
        stream: &Stream,
        src_bf16: u64,
        dst_toks: u64,
        dst_f32: u64,
        routes: usize,
        h_dim: usize,
    ) -> EResult<()> {
        if routes == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(src_bf16)
            .p(dst_toks)
            .p(dst_f32)
            .i(routes as i32)
            .i(h_dim as i32)
            .launch(
                &self.scatter_accum_bf16_to_f32,
                (routes as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn lamq_rht_out_masked(
        &self,
        stream: &Stream,
        u_rot: u64,
        signs_out: u64,
        paley: u64,
        expert_ids: u64,
        exp_map: u64,
        y_final: u64,
        routes: usize,
        a: usize,
        b: usize,
    ) -> EResult<()> {
        let smem = (2 * a * b * 4) as u32;
        let gx = if b == 72 && a == 32 {
            ceil_div(routes, 4)
        } else {
            routes as u32
        };
        KernelArgs::new()
            .p(u_rot)
            .p(signs_out)
            .p(paley)
            .p(expert_ids)
            .p(exp_map)
            .p(y_final)
            .i(routes as i32)
            .i(a as i32)
            .i(b as i32)
            .launch(
                &self.lamq_rht_out_masked,
                (gx, 1, 1),
                (256, 1, 1),
                smem,
                stream,
            )
    }

    pub fn lamq_rht_in_batch5(
        &self,
        stream: &Stream,
        x_q: u64,
        x_k: u64,
        x_v: u64,
        s0: u64,
        s1: u64,
        s2: u64,
        s3: u64,
        s4: u64,
        paley72: u64,
        out_5x2304: u64,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x_q)
            .p(x_k)
            .p(x_v)
            .p(s0)
            .p(s1)
            .p(s2)
            .p(s3)
            .p(s4)
            .p(paley72)
            .p(out_5x2304)
            .launch(
                &self.lamq_rht_in_batch5,
                (5, 1, 1),
                (256, 1, 1),
                (2 * 2304 * 4) as u32,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_rht_out_batch5(
        &self,
        stream: &Stream,
        p0: u64,
        p1: u64,
        p2: u64,
        p3: u64,
        p4: u64,
        s0: u64,
        s1: u64,
        s2: u64,
        s3: u64,
        s4: u64,
        paley12: u64,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(p0)
            .p(p1)
            .p(p2)
            .p(p3)
            .p(p4)
            .p(s0)
            .p(s1)
            .p(s2)
            .p(s3)
            .p(s4)
            .p(paley12)
            .launch(
                &self.lamq_rht_out_batch5,
                (5, 1, 1),
                (256, 1, 1),
                (2 * 3072 * 4) as u32,
                stream,
            )
    }

    // ------------------------------------------------------------------------
    // R2 Superhuman sm_120a LAMQ Launchers
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_moe_direct_gemv_r2(
        &self,
        stream: &Stream,
        x_unrot: u64,
        x_rot: u64,
        expert_ids: u64,
        exp_map: u64,
        table: u64,
        y_rot: u64,
        y_final: u64,
        routes: usize,
        src_div: usize,
        m_out: usize,
        n_in: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x_unrot)
            .p(x_rot)
            .p(expert_ids)
            .p(exp_map)
            .p(table)
            .p(y_rot)
            .p(y_final)
            .i(routes as i32)
            .i(src_div as i32)
            .i(m_out as i32)
            .i(n_in as i32)
            .u(0u32)
            .launch(
                &self.lamq_moe_direct_gemv_r2,
                (ceil_div(m_out, 32), routes as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn build_moe_dedup(
        &self,
        stream: &Stream,
        expert_ids: u64,
        dedup_buf: u64,
        routes: usize,
    ) -> EResult<()> {
        debug_assert!(routes <= 64);
        KernelArgs::new()
            .p(expert_ids)
            .p(dedup_buf)
            .i(routes as i32)
            .launch(&self.build_moe_dedup, (1, 1, 1), (32, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_moe_direct_gemv_dedup4(
        &self,
        stream: &Stream,
        x_unrot: u64,
        x_rot: u64,
        dedup_buf: u64,
        exp_map: u64,
        table: u64,
        y_rot: u64,
        y_final: u64,
        routes: usize,
        src_div: usize,
        m_out: usize,
        n_in: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x_unrot)
            .p(x_rot)
            .p(dedup_buf)
            .p(exp_map)
            .p(table)
            .p(y_rot)
            .p(y_final)
            .i(src_div as i32)
            .i(m_out as i32)
            .i(n_in as i32)
            .u(0u32)
            .launch(
                &self.lamq_moe_direct_gemv_dedup4,
                (ceil_div(m_out, 32), routes as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_moe_grouped_qmma(
        &self,
        stream: &Stream,
        x_nvfp4_codes: u64,
        x_nvfp4_scales: u64,
        x_nvfp4_amax: u64,
        x_mxfp8_fp8: u64,
        x_mxfp8_scales: u64,
        exp_map: u64,
        table: u64,
        lut_e4m3_ptrs: u64,
        tiles: u64,
        src_rows: u64,
        dst_rows: u64,
        y_rot: u64,
        y_final: u64,
        m_out: usize,
        n_in: usize,
        num_tiles: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_nvfp4_codes)
            .p(x_nvfp4_scales)
            .p(x_nvfp4_amax)
            .p(x_mxfp8_fp8)
            .p(x_mxfp8_scales)
            .p(exp_map)
            .p(table)
            .p(lut_e4m3_ptrs)
            .p(tiles)
            .p(src_rows)
            .p(dst_rows)
            .p(y_rot)
            .p(y_final)
            .i(m_out as i32)
            .i(n_in as i32)
            .i(num_tiles as i32)
            .launch(
                &self.lamq_moe_grouped_qmma,
                (ceil_div(m_out, 64), num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_rht_in_batch8(
        &self,
        stream: &Stream,
        x: u64,
        signs: &[u64; 8],
        paley72: u64,
        out_8x2304: u64,
    ) -> EResult<()> {
        let mut p_x = x;
        let mut sp = *signs;
        let mut p_p = paley72;
        let mut p_o = out_8x2304;
        let mut params: [*mut c_void; 4] = [
            (&mut p_x as *mut u64).cast(),
            (&mut sp as *mut [u64; 8]).cast(),
            (&mut p_p as *mut u64).cast(),
            (&mut p_o as *mut u64).cast(),
        ];
        self.lamq_rht_in_batch8.launch(
            (8, 1, 1),
            (256, 1, 1),
            (2 * 2304 * 4) as u32,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_rht_out_combine_top8(
        &self,
        stream: &Stream,
        u_rot: u64,
        signs_out: u64,
        paley72: u64,
        expert_ids: u64,
        exp_map: u64,
        y_final: u64,
        mlp_raw: u64,
        done_cnt: u64,
        routes: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(u_rot)
            .p(signs_out)
            .p(paley72)
            .p(expert_ids)
            .p(exp_map)
            .p(y_final)
            .p(mlp_raw)
            .p(done_cnt)
            .i(routes as i32)
            .launch(
                &self.lamq_rht_out_combine_top8,
                (routes as u32, 1, 1),
                (256, 1, 1),
                ((2304 + 32 * 73) * 4) as u32,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_moe_mid_fused_r2(
        &self,
        stream: &Stream,
        gu_u_rot: u64,
        gu_y_nvfp4: u64,
        gu_signs_out: u64,
        dn_signs_in: u64,
        paley72: u64,
        expert_ids: u64,
        gu_exp_map: u64,
        dn_exp_map: u64,
        gammas: u64,
        mid_unrot_out: u64,
        mid_rot_out: u64,
        routes: usize,
        gate_cap: f32,
        up_cap: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(gu_u_rot)
            .p(gu_y_nvfp4)
            .p(gu_signs_out)
            .p(dn_signs_in)
            .p(paley72)
            .p(expert_ids)
            .p(gu_exp_map)
            .p(dn_exp_map)
            .p(gammas)
            .p(mid_unrot_out)
            .p(mid_rot_out)
            .i(routes as i32)
            .f(gate_cap)
            .f(up_cap)
            .launch(
                &self.lamq_moe_mid_fused_r2,
                (ceil_div(routes, 4), 1, 1),
                (256, 1, 1),
                ((2304 + 32 * 73) * 4) as u32,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_moe_mid_fused_r3(
        &self,
        stream: &Stream,
        gu_u_rot: u64,
        gu_y_nvfp4: u64,
        gu_signs_out: u64,
        dn_signs_in: u64,
        paley72: u64,
        expert_ids: u64,
        gu_exp_map: u64,
        dn_exp_map: u64,
        gammas: u64,
        mid_unrot_out: u64,
        mid_rot_out: u64,
        routes: usize,
        r_batch: usize,
        gate_cap: f32,
        up_cap: f32,
    ) -> EResult<()> {
        if routes == 0 {
            return Ok(());
        }
        let rb = r_batch.max(1);
        KernelArgs::new()
            .p(gu_u_rot)
            .p(gu_y_nvfp4)
            .p(gu_signs_out)
            .p(dn_signs_in)
            .p(paley72)
            .p(expert_ids)
            .p(gu_exp_map)
            .p(dn_exp_map)
            .p(gammas)
            .p(mid_unrot_out)
            .p(mid_rot_out)
            .i(routes as i32)
            .i(rb as i32)
            .f(gate_cap)
            .f(up_cap)
            .launch(
                &self.lamq_moe_mid_fused_r3,
                (ceil_div(routes, rb), 1, 1),
                (256, 1, 1),
                ((2304 + 32 * 73) * 4) as u32,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_rht_out_scatter_f32(
        &self,
        stream: &Stream,
        u_rot: u64,
        signs_out: u64,
        paley_t_bf16: u64,
        expert_ids: u64,
        dst_toks: u64,
        exp_map: u64,
        dst_f32: u64,
        routes: usize,
        r_batch: usize,
    ) -> EResult<()> {
        if routes == 0 {
            return Ok(());
        }
        let rb = r_batch.max(1);
        let scat_cap: u32 = {
            static SC: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            *SC.get_or_init(|| {
                std::env::var("NEMOCHONK_LAMQ_SCAT_CTAS")
                    .ok()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(144)
            })
        };
        let gx_raw = ceil_div(routes, rb);
        let gx = if scat_cap > 0 { gx_raw.min(scat_cap) } else { gx_raw };
        KernelArgs::new()
            .p(u_rot)
            .p(signs_out)
            .p(paley_t_bf16)
            .p(expert_ids)
            .p(dst_toks)
            .p(exp_map)
            .p(dst_f32)
            .i(routes as i32)
            .i(rb as i32)
            .launch(
                &self.lamq_rht_out_scatter_f32,
                (gx, 1, 1),
                (256, 1, 1),
                ((1280 + 32 * 76) * 4) as u32,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_moe_mid_fused_w4(
        &self,
        stream: &Stream,
        gu_u_rot: u64,
        gu_y_nvfp4: u64,
        gu_signs_out: u64,
        dn_signs_in: u64,
        paley72: u64,
        expert_ids: u64,
        gu_exp_map: u64,
        dn_exp_map: u64,
        gammas: u64,
        mid_unrot_out: u64,
        mid_rot_out: u64,
        routes: usize,
        gate_cap: f32,
        up_cap: f32,
    ) -> EResult<()> {
        if routes == 0 {
            return Ok(());
        }
        let w4_cap: u32 = {
            static WC: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            *WC.get_or_init(|| {
                std::env::var("NEMOCHONK_LAMQ_MID_W4_CTAS")
                    .ok()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(96)
            })
        };
        let gx_raw = ceil_div(routes, 4);
        let gx = if w4_cap > 0 { gx_raw.min(w4_cap) } else { gx_raw };
        KernelArgs::new()
            .p(gu_u_rot)
            .p(gu_y_nvfp4)
            .p(gu_signs_out)
            .p(dn_signs_in)
            .p(paley72)
            .p(expert_ids)
            .p(gu_exp_map)
            .p(dn_exp_map)
            .p(gammas)
            .p(mid_unrot_out)
            .p(mid_rot_out)
            .i(routes as i32)
            .f(gate_cap)
            .f(up_cap)
            .launch(
                &self.lamq_moe_mid_fused_w4,
                (gx, 1, 1),
                (128, 1, 1),
                (4 * 32 * 80 * 2) as u32,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_rht_out_scatter_w4(
        &self,
        stream: &Stream,
        u_rot: u64,
        signs_out: u64,
        paley_t_bf16: u64,
        expert_ids: u64,
        dst_toks: u64,
        exp_map: u64,
        dst_f32: u64,
        routes: usize,
    ) -> EResult<()> {
        if routes == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(u_rot)
            .p(signs_out)
            .p(paley_t_bf16)
            .p(expert_ids)
            .p(dst_toks)
            .p(exp_map)
            .p(dst_f32)
            .i(routes as i32)
            .launch(
                &self.lamq_rht_out_scatter_w4,
                (ceil_div(routes, 4), 1, 1),
                (128, 1, 1),
                (4 * 32 * 80 * 2) as u32,
                stream,
            )
    }

    // ------------------------------------------------------------------------
    // Wall #2A/2B: FP8 KV Cache + FA4 QMMA.SF Prefill Attn + V3 GEMV + Q4 DSpark
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn attn_prep_kv_store_fp8(
        &self,
        stream: &Stream,
        q_in: u64,
        r_in: u64,
        k_in: u64,
        v_in: u64,
        q_scale: u64,
        rel_scale: u64,
        q_out: u64,
        r_out: u64,
        k_fp8_cache: u64,
        v_fp8_cache: u64,
        k_scale_cache: u64,
        v_scale_cache: u64,
        tokens: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        q_stride: usize,
        r_stride: usize,
        q_col_off: usize,
        r_col_off: usize,
        qk_clip: f32,
        rel_clip: f32,
        eps: f32,
        is_global: bool,
        log_n_floor: f32,
        log_alpha: f32,
        ring_cap: usize,
        pos_ptr: u64,
    ) -> EResult<()> {
        let mut vals: [u64; 28] = [
            q_in,
            r_in,
            k_in,
            v_in,
            q_scale,
            rel_scale,
            q_out,
            r_out,
            k_fp8_cache,
            v_fp8_cache,
            k_scale_cache,
            v_scale_cache,
            tokens as i32 as u32 as u64,
            start_pos as i32 as u32 as u64,
            n_q as i32 as u32 as u64,
            n_kv as i32 as u32 as u64,
            q_stride as i32 as u32 as u64,
            r_stride as i32 as u32 as u64,
            q_col_off as i32 as u32 as u64,
            r_col_off as i32 as u32 as u64,
            qk_clip.to_bits() as u64,
            rel_clip.to_bits() as u64,
            eps.to_bits() as u64,
            i32::from(is_global) as u32 as u64,
            log_n_floor.to_bits() as u64,
            log_alpha.to_bits() as u64,
            ring_cap as i32 as u32 as u64,
            pos_ptr,
        ];
        let mut ptrs: [*mut std::ffi::c_void; 28] = [std::ptr::null_mut(); 28];
        for (p, v) in ptrs.iter_mut().zip(vals.iter_mut()) {
            *p = (v as *mut u64).cast();
        }
        self.attn_prep_kv_store_fp8.launch(
            ((2 * n_q + n_kv) as u32, tokens as u32, 1),
            (32, 1, 1),
            0,
            Some(stream),
            &mut ptrs,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode_split_merge_fp8(
        &self,
        stream: &Stream,
        q: u64,
        k_fp8_cache: u64,
        v_fp8_cache: u64,
        k_scale_cache: u64,
        v_scale_cache: u64,
        rel_logits: u64,
        gate_buf: u64,
        sink_buf: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        out: u64,
        t: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        rel_extent: usize,
        ring_cap: usize,
        num_splits: usize,
        gate_stride: usize,
        gate_col_off: usize,
        sink_stride: usize,
        sink_col_off: usize,
        pos_ptr: u64,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q)
            .p(k_fp8_cache)
            .p(v_fp8_cache)
            .p(k_scale_cache)
            .p(v_scale_cache)
            .p(rel_logits)
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .i(t as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(rel_extent as i32)
            .i(ring_cap as i32)
            .i(num_splits as i32)
            .p(pos_ptr)
            .launch(
                &self.attn_decode_split_fp8,
                (num_splits as u32, n_kv as u32, ceil_div(t, 4)),
                (96, 1, 1),
                0,
                stream,
            )?;
        KernelArgs::new()
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(gate_buf)
            .p(sink_buf)
            .p(out)
            .i(t as i32)
            .i(n_q as i32)
            .i(num_splits as i32)
            .i(gate_stride as i32)
            .i(gate_col_off as i32)
            .i(sink_stride as i32)
            .i(sink_col_off as i32)
            .launch(
                &self.attn_decode_merge_gate,
                (n_q as u32, t as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_prefill_fp8_qmma(
        &self,
        stream: &Stream,
        q: u64,
        k_fp8: u64,
        v_fp8: u64,
        k_scale: u64,
        v_scale: u64,
        rel_logits: u64,
        gate_buf: u64,
        sink_buf: u64,
        out: u64,
        t_q: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        rel_extent: usize,
        ring_cap: usize,
        tma_cap: usize,
        gate_stride: usize,
        gate_col_off: usize,
        sink_stride: usize,
        sink_col_off: usize,
    ) -> EResult<()> {
        let use_fa4_vtma = {
            static V: OnceLock<bool> = OnceLock::new();
            *V.get_or_init(|| std::env::var("NEMOCHONK_INKLING_FA4_VTMA").as_deref() != Ok("0"))
        };
        let eff_tma_cap = if ring_cap > 0 { ring_cap } else { tma_cap };
        if use_fa4_vtma && n_q == n_kv * 3 && eff_tma_cap >= 64 && t_q >= 64 {
            if let (Some(mut k_map), Some(mut v_map)) = (
                encode_tensor_map_3d_u8_swiz128_cached(k_fp8, n_kv, eff_tma_cap),
                encode_tensor_map_3d_u8_swiz128_cached(v_fp8, n_kv, eff_tma_cap),
            ) {
                let mut q = q;
                let mut k_fp8 = k_fp8;
                let mut v_fp8 = v_fp8;
                let mut k_scale = k_scale;
                let mut v_scale = v_scale;
                let mut rel_logits = rel_logits;
                let mut gate_buf = gate_buf;
                let mut sink_buf = sink_buf;
                let mut out = out;
                let mut t_q_i = t_q as i32;
                let mut start_pos_i = start_pos as i32;
                let mut n_q_i = n_q as i32;
                let mut n_kv_i = n_kv as i32;
                let mut win_i = window_size as i32;
                let mut rel_i = rel_extent as i32;
                let mut ring_i = ring_cap as i32;
                let mut gs_i = gate_stride as i32;
                let mut go_i = gate_col_off as i32;
                let mut ss_i = sink_stride as i32;
                let mut so_i = sink_col_off as i32;
                let mut params: [*mut c_void; 22] = [
                    (&mut q as *mut u64).cast(),
                    (&mut k_fp8 as *mut u64).cast(),
                    (&mut v_fp8 as *mut u64).cast(),
                    (&mut k_map as *mut CUtensorMap).cast(),
                    (&mut v_map as *mut CUtensorMap).cast(),
                    (&mut k_scale as *mut u64).cast(),
                    (&mut v_scale as *mut u64).cast(),
                    (&mut rel_logits as *mut u64).cast(),
                    (&mut gate_buf as *mut u64).cast(),
                    (&mut sink_buf as *mut u64).cast(),
                    (&mut out as *mut u64).cast(),
                    (&mut t_q_i as *mut i32).cast(),
                    (&mut start_pos_i as *mut i32).cast(),
                    (&mut n_q_i as *mut i32).cast(),
                    (&mut n_kv_i as *mut i32).cast(),
                    (&mut win_i as *mut i32).cast(),
                    (&mut rel_i as *mut i32).cast(),
                    (&mut ring_i as *mut i32).cast(),
                    (&mut gs_i as *mut i32).cast(),
                    (&mut go_i as *mut i32).cast(),
                    (&mut ss_i as *mut i32).cast(),
                    (&mut so_i as *mut i32).cast(),
                ];
                self.attn_prefill_fp8_qmma_fa4_vtma.launch(
                    (ceil_div(t_q, 64), n_kv as u32, 1),
                    (512, 1, 1),
                    INKLING_FA4_VTMA_SMEM as u32,
                    Some(stream),
                    &mut params,
                )?;
                return Ok(());
            }
        }
        KernelArgs::new()
            .p(q)
            .p(k_fp8)
            .p(v_fp8)
            .p(k_scale)
            .p(v_scale)
            .p(rel_logits)
            .p(gate_buf)
            .p(sink_buf)
            .p(out)
            .i(t_q as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(rel_extent as i32)
            .i(ring_cap as i32)
            .i(gate_stride as i32)
            .i(gate_col_off as i32)
            .i(sink_stride as i32)
            .i(sink_col_off as i32)
            .launch(
                &self.attn_prefill_fp8_qmma,
                (ceil_div(t_q, 64), n_q as u32, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dspark_rope_kv_store_fp8(
        &self,
        stream: &Stream,
        in_buf: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        q_out: u64,
        k_fp8_cache: u64,
        v_fp8_cache: u64,
        k_scale_cache: u64,
        v_scale_cache: u64,
        rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        ring_cap: usize,
        mode: i32,
        eps: f32,
        rope_theta: f32,
    ) -> EResult<()> {
        let gx = if mode == 0 { n_kv } else { n_q + n_kv } as u32;
        KernelArgs::new()
            .p(in_buf)
            .p(q_norm_w)
            .p(k_norm_w)
            .p(q_out)
            .p(k_fp8_cache)
            .p(v_fp8_cache)
            .p(k_scale_cache)
            .p(v_scale_cache)
            .i(rows as i32)
            .i(start_pos as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(ring_cap as i32)
            .i(mode)
            .f(eps)
            .f(rope_theta)
            .launch(
                &self.dspark_rope_kv_store_fp8,
                (gx, rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dspark_noncausal_attn_fp8(
        &self,
        stream: &Stream,
        q_blk: u64,
        k_fp8_cache: u64,
        v_fp8_cache: u64,
        k_scale_cache: u64,
        v_scale_cache: u64,
        out: u64,
        block_size: usize,
        frontier: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        ring_cap: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_blk)
            .p(k_fp8_cache)
            .p(v_fp8_cache)
            .p(k_scale_cache)
            .p(v_scale_cache)
            .p(out)
            .i(block_size as i32)
            .i(frontier as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(ring_cap as i32)
            .launch(
                &self.dspark_noncausal_attn_fp8,
                (n_q as u32, block_size as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_moe_direct_gemv_v3(
        &self,
        stream: &Stream,
        x_unrot: u64,
        x_rot: u64,
        expert_ids: u64,
        exp_map: u64,
        table: u64,
        lut_f32_table: u64,
        y_rot: u64,
        y_final: u64,
        routes: usize,
        src_div: usize,
        m_out: usize,
        n_in: usize,
        lut_mode: u8,
    ) -> EResult<()> {
        let func = match lut_mode {
            1 => &self.lamq_moe_direct_gemv_v3_f32_smem,
            2 => &self.lamq_moe_direct_gemv_v3_ldg_f16,
            _ => &self.lamq_moe_direct_gemv_v3_ldg_f32,
        };
        KernelArgs::new()
            .p(x_unrot)
            .p(x_rot)
            .p(expert_ids)
            .p(exp_map)
            .p(table)
            .p(lut_f32_table)
            .p(y_rot)
            .p(y_final)
            .i(routes as i32)
            .i(src_div as i32)
            .i(m_out as i32)
            .i(n_in as i32)
            .u(0u32)
            .launch(
                func,
                (ceil_div(m_out, 32), routes as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn q4_g64_quant_bf16(
        &self,
        stream: &Stream,
        src_bf16: u64,
        codes_out: u64,
        scales_out: u64,
        rows: usize,
        k_dim: usize,
    ) -> EResult<()> {
        debug_assert!(k_dim.is_multiple_of(64));
        let total_groups = rows * (k_dim / 64);
        KernelArgs::new()
            .p(src_bf16)
            .p(codes_out)
            .p(scales_out)
            .i(rows as i32)
            .i(k_dim as i32)
            .launch(
                &self.q4_g64_quant_bf16,
                (ceil_div(total_groups, 4), 1, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_g64_gemm_bf16(
        &self,
        stream: &Stream,
        w_codes: u64,
        w_scales: u64,
        x_bf16: u64,
        y_bf16: u64,
        m_rows: usize,
        n_out: usize,
        k_in: usize,
    ) -> EResult<()> {
        debug_assert!(k_in.is_multiple_of(64));
        if m_rows >= 16
            && k_in >= 64
            && k_in.is_multiple_of(64)
            && w_codes.is_multiple_of(8)
            && x_bf16.is_multiple_of(16)
        {
            return KernelArgs::new()
                .p(w_codes)
                .p(w_scales)
                .p(x_bf16)
                .p(y_bf16)
                .i(m_rows as i32)
                .i(n_out as i32)
                .i(k_in as i32)
                .launch(
                    &self.q4_g64_gemm_hmma_m64x32_bf16,
                    (ceil_div(n_out, 32), ceil_div(m_rows, 64), 1),
                    (256, 1, 1),
                    0,
                    stream,
                );
        }
        if m_rows >= 16 && k_in.is_multiple_of(64) && k_in >= 512 && w_codes.is_multiple_of(16) {
            return KernelArgs::new()
                .p(w_codes)
                .p(w_scales)
                .p(x_bf16)
                .p(y_bf16)
                .i(m_rows as i32)
                .i(n_out as i32)
                .i(k_in as i32)
                .launch(
                    &self.q4_g64_gemm_m32_bf16,
                    (ceil_div(n_out, 8), ceil_div(m_rows, 32), 1),
                    (256, 1, 1),
                    0,
                    stream,
                );
        }
        if m_rows == 1 && k_in == 256 && w_codes.is_multiple_of(16) && x_bf16.is_multiple_of(16) {
            return KernelArgs::new()
                .p(w_codes)
                .p(w_scales)
                .p(x_bf16)
                .p(y_bf16)
                .i(n_out as i32)
                .launch(
                    &self.q4_g64_gemv_m1_k256_bf16,
                    (ceil_div(n_out, 128), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                );
        }
        if (2..=8).contains(&m_rows)
            && k_in >= 512
            && k_in.is_multiple_of(64)
            && w_codes.is_multiple_of(16)
            && x_bf16.is_multiple_of(16)
        {
            let (func, block_x) = if k_in >= 4096 {
                (&self.q4_g64_gemm_hmma_m8_kw8_bf16, 256u32)
            } else {
                (&self.q4_g64_gemm_hmma_m8_kw4_bf16, 128u32)
            };
            return KernelArgs::new()
                .p(w_codes)
                .p(w_scales)
                .p(x_bf16)
                .p(y_bf16)
                .i(m_rows as i32)
                .i(n_out as i32)
                .i(k_in as i32)
                .launch(
                    func,
                    (ceil_div(n_out, 16), 1, 1),
                    (block_x, 1, 1),
                    0,
                    stream,
                );
        }
        KernelArgs::new()
            .p(w_codes)
            .p(w_scales)
            .p(x_bf16)
            .p(y_bf16)
            .i(m_rows as i32)
            .i(n_out as i32)
            .i(k_in as i32)
            .launch(
                &self.q4_g64_gemm_bf16,
                (ceil_div(n_out, 8), ceil_div(m_rows, 8), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lamq_rtr_gemv_lut2_f16(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        lut1_f16: u64,
        lut2_f16: u64,
        y: u64,
        order_ptr: u64,
        out_f32: u64,
        softcap: f32,
        m: usize,
        n: usize,
        wpr: usize,
        period_len: usize,
        bits_per_period: usize,
    ) -> EResult<()> {
        let gx = ceil_div(m, 128).clamp(1, 48);
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(lut1_f16)
            .p(lut2_f16)
            .p(y)
            .p(order_ptr)
            .p(out_f32)
            .f(softcap)
            .i(m as i32)
            .i(n as i32)
            .i(wpr as i32)
            .i(period_len as i32)
            .i(bits_per_period as i32)
            .launch(
                &self.lamq_rtr_gemv_lut2_f16,
                (gx, 1, 1),
                (1024, 1, 1),
                INKLING_LUT2_SMEM as u32,
                stream,
            )
    }
}
