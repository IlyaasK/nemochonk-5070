//! Muse-Glimmer-1.5 100%-MFU Blackwell `sm_120a` kernel bindings (`muse_mfu_sm120.cubin`).
//!
//! All 29 kernels compiled strictly with `-O3 -arch=sm_120a -cubin` (no fast-math),
//! verified `STACK:0 LOCAL:0` (`BAD_SPILLS=0`).

use nemochonk_cuda::{
    CUtensorMap, Function, Module, Stream, CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_SWIZZLE_64B,
};
use nemochonk_kernels::{EResult, KernelArgs};
use std::ffi::{c_char, c_int, c_void};
use std::sync::{Mutex, OnceLock};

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

fn encode_tensor_map_3d_u8_swiz128(base: u64, n_kv: usize, cap: usize) -> Option<CUtensorMap> {
    if !base.is_multiple_of(16) || n_kv == 0 || cap < 64 {
        return None;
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
        Some(map)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy)]
struct Fa4Config {
    lpt_mode: i32, // 0=baseline, 1=interleaved reverse-LPT, 2=striped-16 reverse-LPT
    tau8: bool,
    fma_exp2: i32, // 0=MUFU, 1=25% FMA, 2=50% FMA
    lsv: bool,     // log2(sv) folded into S + pow2 fast ring_cap
    m32: bool,     // M=32 (2 query rows/warp = 8 rows/CTA x 2 CTAs/SM)
    tma_w16: bool, // 16-warp 3D-TMA + ue8m0 sfA + kp1 ex2 interleave (0 spills)
    vtma_t2: i32, // 0=off, 1=all layers, 2=full-causal (window_size==0) only
}

impl Fa4Config {
    fn from_env() -> Self {
        let parse_i32 = |k: &str| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.trim().parse::<i32>().ok())
        };
        let base_override = parse_i32("FA4_BASE").unwrap_or(0) > 0;
        if base_override {
            return Self {
                lpt_mode: 0,
                tau8: false,
                fma_exp2: 0,
                lsv: false,
                m32: false,
                tma_w16: false,
                vtma_t2: 0,
            };
        }
        // Default: FA4 W16 3D-TMA + ue8m0 sfA + kp1 EX2 interleave (196 TF @ 64K full, 0 spills).
        // Set FA4_VTMA=1 (all) or 2 (window_size==0 only) for dual K+V 3D-TMA + TAU=2 + 24/160 regs; FA4_TMA_W16=0 for M=32.
        let lpt_mode = parse_i32("FA4_LPT").unwrap_or(1).clamp(0, 2);
        let tau8 = parse_i32("FA4_TAU8").unwrap_or(0) > 0 || parse_i32("FA4_TAU").unwrap_or(0) >= 8;
        let fma_exp2 = parse_i32("FA4_FMA_EXP2").unwrap_or(0).clamp(0, 2);
        let m32 = parse_i32("FA4_M32").unwrap_or(1) > 0;
        let lsv = m32 || parse_i32("FA4_LSV").unwrap_or(1) > 0;
        let tma_w16 = parse_i32("FA4_TMA_W16").unwrap_or(1) > 0 && !tau8 && fma_exp2 == 0;
        let vtma_t2 = if tma_w16 {
            parse_i32("FA4_VTMA").unwrap_or(0).clamp(0, 2)
        } else {
            0
        };
        Self {
            lpt_mode,
            tau8,
            fma_exp2,
            lsv,
            m32,
            tma_w16,
            vtma_t2,
        }
    }

    fn get() -> Self {
        static CFG: OnceLock<Fa4Config> = OnceLock::new();
        *CFG.get_or_init(Self::from_env)
    }

    fn is_baseline(self) -> bool {
        self.lpt_mode == 0 && !self.tau8 && self.fma_exp2 == 0 && !self.lsv && !self.m32
    }
}

pub const MUSE_MFU_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/muse_mfu_sm120.cubin"));

/// 5 stages * (8192 A + 8192 W + 1024 SA + 1024 SW) = 92,160 bytes dynamic SMEM (<= 99 KiB).
const TMA_STAGE_SMEM_5: u32 = 5 * (8192 + 8192 + 1024 + 1024);
/// 5 stages * (8192 A + 4096 Wg + 4096 Wu + 3 * 1024 S) = 97,280 bytes dynamic SMEM (<= 99 KiB).
const TMA_SWIGLU_SMEM_5: u32 = 5 * (8192 + 4096 + 4096 + 1024 + 1024 + 1024);
/// 4 stages * 17,408 B (`StageFa4W16`) = 69,632 bytes dynamic SMEM (<= 99 KiB).
const FA4_W16_SMEM_4: u32 = 4 * 17_408;

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

pub struct MuseMfuKernels {
    _module: Module,
    quant_bf16_a4_rowdyn: Function,
    rms_norm_quant_a4: Function,
    norm_resid_norm_quant_a4: Function,
    swiglu_quant_a4_vec: Function,
    w4a4_tma_5s: Function,
    w4a4_tma_swiglu_quant_4s: Function,
    kv_bf16_to_fp8: Function,
    gqa_prefill_fp8_qmma: Function,
    gqa_prefill_fp8_qmma_fa4_lpt: Function,
    gqa_prefill_fp8_qmma_fa4_tau8: Function,
    gqa_prefill_fp8_qmma_fa4_fma25: Function,
    gqa_prefill_fp8_qmma_fa4_fma50: Function,
    gqa_prefill_fp8_qmma_fa4_lsv_tau0: Function,
    gqa_prefill_fp8_qmma_fa4_lsv_tau8: Function,
    gqa_prefill_fp8_qmma_fa4_m32_tau0: Function,
    gqa_prefill_fp8_qmma_fa4_m32_tau8: Function,
    gqa_prefill_fp8_qmma_fa4_m32_tau8_fma25: Function,
    gqa_prefill_fp8_qmma_fa4_m32_tau8_fma50: Function,
    gqa_prefill_fp8_qmma_fa4_w16_tma: Function,
    gqa_prefill_fp8_qmma_fa4_w16_vtma_t2: Function,
    fa4_k_map_cache: Mutex<Option<(u64, usize, usize, CUtensorMap)>>,
    fa4_v_map_cache: Mutex<Option<(u64, usize, usize, CUtensorMap)>>,
    gqa_split_bf16: Function,
    gqa_merge_split_gate: Function,
    norm_resid_norm_split: Function,
    concat_cols_bf16: Function,
    repack_taps_bf16: Function,
    dflash2_ctx_kv_strided: Function,
    dflash2_swa_tiled_graph: Function,
    dflash2_topk16_g64: Function,
    dflash2_walk_conf_graph: Function,
    quant_bf16_fp8_row: Function,
    w4a8_fp8_gemm: Function,
}

impl MuseMfuKernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(MUSE_MFU_SM120_CUBIN)?;
        let w4a4_tma_5s = module.function("muse_nvfp4_w4a4_tma_gemm_kernel")?;
        w4a4_tma_5s.set_max_dynamic_shared(TMA_STAGE_SMEM_5 as i32)?;
        let w4a4_tma_swiglu_quant_4s =
            module.function("muse_nvfp4_w4a4_tma_swiglu_quant_gemm_kernel")?;
        w4a4_tma_swiglu_quant_4s.set_max_dynamic_shared(TMA_SWIGLU_SMEM_5 as i32)?;
        let gqa_prefill_fp8_qmma_fa4_w16_tma =
            module.function("muse_gqa_prefill_fp8_qmma_fa4_w16_tma_kernel")?;
        gqa_prefill_fp8_qmma_fa4_w16_tma.set_max_dynamic_shared(FA4_W16_SMEM_4 as i32)?;
        let gqa_prefill_fp8_qmma_fa4_w16_vtma_t2 =
            module.function("muse_gqa_prefill_fp8_qmma_fa4_w16_vtma_t2_kernel")?;
        gqa_prefill_fp8_qmma_fa4_w16_vtma_t2.set_max_dynamic_shared(FA4_W16_SMEM_4 as i32)?;
        Ok(MuseMfuKernels {
            quant_bf16_a4_rowdyn: module.function("muse_quantize_bf16_to_a4_rowdyn_kernel")?,
            rms_norm_quant_a4: module.function("muse_rms_norm_quant_a4_kernel")?,
            norm_resid_norm_quant_a4: module.function("muse_norm_resid_norm_quant_a4_kernel")?,
            swiglu_quant_a4_vec: module.function("muse_swiglu_quant_a4_vec_kernel")?,
            w4a4_tma_5s,
            w4a4_tma_swiglu_quant_4s,
            kv_bf16_to_fp8: module.function("muse_kv_bf16_to_fp8_kernel")?,
            gqa_prefill_fp8_qmma: module.function("muse_gqa_prefill_fp8_qmma_kernel")?,
            gqa_prefill_fp8_qmma_fa4_lpt: module
                .function("muse_gqa_prefill_fp8_qmma_fa4_lpt_kernel")?,
            gqa_prefill_fp8_qmma_fa4_tau8: module
                .function("muse_gqa_prefill_fp8_qmma_fa4_tau8_kernel")?,
            gqa_prefill_fp8_qmma_fa4_fma25: module
                .function("muse_gqa_prefill_fp8_qmma_fa4_fma25_kernel")?,
            gqa_prefill_fp8_qmma_fa4_fma50: module
                .function("muse_gqa_prefill_fp8_qmma_fa4_fma50_kernel")?,
            gqa_prefill_fp8_qmma_fa4_lsv_tau0: module
                .function("muse_gqa_prefill_fp8_qmma_fa4_lsv_tau0_kernel")?,
            gqa_prefill_fp8_qmma_fa4_lsv_tau8: module
                .function("muse_gqa_prefill_fp8_qmma_fa4_lsv_tau8_kernel")?,
            gqa_prefill_fp8_qmma_fa4_m32_tau0: module
                .function("muse_gqa_prefill_fp8_qmma_fa4_m32_tau0_kernel")?,
            gqa_prefill_fp8_qmma_fa4_m32_tau8: module
                .function("muse_gqa_prefill_fp8_qmma_fa4_m32_tau8_kernel")?,
            gqa_prefill_fp8_qmma_fa4_m32_tau8_fma25: module
                .function("muse_gqa_prefill_fp8_qmma_fa4_m32_tau8_fma25_kernel")?,
            gqa_prefill_fp8_qmma_fa4_m32_tau8_fma50: module
                .function("muse_gqa_prefill_fp8_qmma_fa4_m32_tau8_fma50_kernel")?,
            gqa_prefill_fp8_qmma_fa4_w16_tma,
            gqa_prefill_fp8_qmma_fa4_w16_vtma_t2,
            fa4_k_map_cache: Mutex::new(None),
            fa4_v_map_cache: Mutex::new(None),
            gqa_split_bf16: module.function("muse_gqa_split_bf16_kernel")?,
            gqa_merge_split_gate: module.function("muse_gqa_merge_split_gate_bf16_kernel")?,
            norm_resid_norm_split: module.function("muse_norm_resid_norm_split_bf16_kernel")?,
            concat_cols_bf16: module.function("muse_concat_cols_bf16_kernel")?,
            repack_taps_bf16: module.function("muse_repack_taps_bf16_kernel")?,
            dflash2_ctx_kv_strided: module.function("muse_dflash2_ctx_kv_store_strided_kernel")?,
            dflash2_swa_tiled_graph: module
                .function("muse_dflash2_noncausal_swa_tiled_graph_kernel")?,
            dflash2_topk16_g64: module.function("muse_dflash2_topk16_g64_kernel")?,
            dflash2_walk_conf_graph: module
                .function("muse_dflash2_selector_walk_conf_graph_kernel")?,
            quant_bf16_fp8_row: module.function("muse_quantize_bf16_to_fp8_row_kernel")?,
            w4a8_fp8_gemm: module.function("muse_nvfp4_w4a8_fp8_gemm_kernel")?,
            _module: module,
        })
    }

    /// Encode a 2D `SWIZZLE_64B` TMA descriptor with `[64, 64]` box for fused SwiGLU GEMM A tiles.
    pub fn encode_tma_map_64(base: u64, rows_pad: usize, k: usize) -> EResult<CUtensorMap> {
        Ok(nemochonk_cuda::encode_tensor_map_2d_u8(
            base,
            rows_pad,
            k / 2,
            64,
            64,
            CU_TENSOR_MAP_SWIZZLE_64B,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quantize_bf16_to_a4_rowdyn(
        &self,
        stream: &Stream,
        x_bf16: u64,
        out_codes: u64,
        out_scales: u64,
        row_inv_dx: u64,
        m: usize,
        k: usize,
        static_dx: f32,
    ) -> EResult<()> {
        let m_pad = m.next_multiple_of(128);
        KernelArgs::new()
            .p(x_bf16)
            .p(out_codes)
            .p(out_scales)
            .p(row_inv_dx)
            .i(m as i32)
            .i(k as i32)
            .f(static_dx)
            .launch(
                &self.quant_bf16_a4_rowdyn,
                (m_pad as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_quant_a4(
        &self,
        stream: &Stream,
        x_bf16: u64,
        w_bf16: u64,
        out_codes: u64,
        out_scales: u64,
        row_inv_dx: u64,
        m: usize,
        k: usize,
        eps: f32,
        unit_offset: bool,
        static_dx: f32,
    ) -> EResult<()> {
        let m_pad = m.next_multiple_of(128);
        KernelArgs::new()
            .p(x_bf16)
            .p(w_bf16)
            .p(out_codes)
            .p(out_scales)
            .p(row_inv_dx)
            .i(m as i32)
            .i(k as i32)
            .f(eps)
            .i(i32::from(unit_offset))
            .f(static_dx)
            .launch(
                &self.rms_norm_quant_a4,
                (m_pad as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn norm_resid_norm_quant_a4(
        &self,
        stream: &Stream,
        x_resid: u64,
        sub_out: u64,
        w_post: u64,
        w_pre: u64,
        out_codes: u64,
        out_scales: u64,
        m: usize,
        k: usize,
        eps_post: f32,
        eps_pre: f32,
        static_dx: f32,
    ) -> EResult<()> {
        let m_pad = m.next_multiple_of(128);
        KernelArgs::new()
            .p(x_resid)
            .p(sub_out)
            .p(w_post)
            .p(w_pre)
            .p(out_codes)
            .p(out_scales)
            .i(m as i32)
            .i(k as i32)
            .f(eps_post)
            .f(eps_pre)
            .f(static_dx)
            .launch(
                &self.norm_resid_norm_quant_a4,
                (m_pad as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_quant_a4_vec(
        &self,
        stream: &Stream,
        gate_up_bf16: u64,
        out_codes: u64,
        out_scales: u64,
        m: usize,
        f_dim: usize,
        d_x: f32,
    ) -> EResult<()> {
        let m_pad = m.next_multiple_of(128);
        let groups = m_pad * (f_dim / 16);
        KernelArgs::new()
            .p(gate_up_bf16)
            .p(out_codes)
            .p(out_scales)
            .i(m as i32)
            .i(f_dim as i32)
            .f(d_x)
            .launch(
                &self.swiglu_quant_a4_vec,
                (ceil_div(groups, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w4a4_gemm_tma_5s(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        w_map: &CUtensorMap,
        a_scales: u64,
        w_scales: u64,
        y_bf16: u64,
        row_scales: u64,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        accum: bool,
    ) -> EResult<()> {
        let total_tiles = ceil_div(m, 128) * (n / 128) as u32;
        let grid_x = total_tiles.min(48);
        let mut a_s = a_scales;
        let mut w_s = w_scales;
        let mut y_p = y_bf16;
        let mut rs_p = row_scales;
        let mut m_i = m as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut alpha_f = alpha;
        let mut acc_i = i32::from(accum);
        let mut params: [*mut c_void; 11] = [
            std::ptr::from_ref(a_map).cast_mut().cast(),
            std::ptr::from_ref(w_map).cast_mut().cast(),
            (&mut a_s as *mut u64).cast(),
            (&mut w_s as *mut u64).cast(),
            (&mut y_p as *mut u64).cast(),
            (&mut rs_p as *mut u64).cast(),
            (&mut m_i as *mut i32).cast(),
            (&mut n_i as *mut i32).cast(),
            (&mut k_i as *mut i32).cast(),
            (&mut alpha_f as *mut f32).cast(),
            (&mut acc_i as *mut i32).cast(),
        ];
        self.w4a4_tma_5s.launch(
            (grid_x, 1, 1),
            (384, 1, 1),
            TMA_STAGE_SMEM_5,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w4a4_gemm_tma_swiglu_quant(
        &self,
        stream: &Stream,
        a_map: &CUtensorMap,
        w_map64: &CUtensorMap,
        a_scales: u64,
        w_scales: u64,
        out_codes: u64,
        out_scales: u64,
        m: usize,
        f_dim: usize,
        k: usize,
        alpha_gu: f32,
        dx_down: f32,
    ) -> EResult<()> {
        let total_tiles = ceil_div(m, 128) * (f_dim / 64) as u32;
        let grid_x = total_tiles.min(48);
        let mut a_s = a_scales;
        let mut w_s = w_scales;
        let mut oc = out_codes;
        let mut os = out_scales;
        let mut m_i = m as i32;
        let mut f_i = f_dim as i32;
        let mut k_i = k as i32;
        let mut agu_f = alpha_gu;
        let mut dxd_f = dx_down;
        let mut params: [*mut c_void; 11] = [
            std::ptr::from_ref(a_map).cast_mut().cast(),
            std::ptr::from_ref(w_map64).cast_mut().cast(),
            (&mut a_s as *mut u64).cast(),
            (&mut w_s as *mut u64).cast(),
            (&mut oc as *mut u64).cast(),
            (&mut os as *mut u64).cast(),
            (&mut m_i as *mut i32).cast(),
            (&mut f_i as *mut i32).cast(),
            (&mut k_i as *mut i32).cast(),
            (&mut agu_f as *mut f32).cast(),
            (&mut dxd_f as *mut f32).cast(),
        ];
        self.w4a4_tma_swiglu_quant_4s.launch(
            (grid_x, 1, 1),
            (384, 1, 1),
            TMA_SWIGLU_SMEM_5,
            Some(stream),
            &mut params,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_bf16_to_fp8(
        &self,
        stream: &Stream,
        k_cache: u64,
        v_cache: u64,
        k_fp8_out: u64,
        v_fp8_out: u64,
        k_scale_out: u64,
        v_scale_out: u64,
        k_start: usize,
        k_count: usize,
        n_kv: usize,
        ring_cap: usize,
    ) -> EResult<()> {
        if k_count == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(k_cache)
            .p(v_cache)
            .p(k_fp8_out)
            .p(v_fp8_out)
            .p(k_scale_out)
            .p(v_scale_out)
            .i(k_start as i32)
            .i(k_count as i32)
            .i(n_kv as i32)
            .i(ring_cap as i32)
            .launch(
                &self.kv_bf16_to_fp8,
                (k_count as u32, n_kv as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_prefill_fp8_qmma(
        &self,
        stream: &Stream,
        q: u64,
        k_fp8: u64,
        v_fp8: u64,
        k_scale: u64,
        v_scale: u64,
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
        let fa4 = Fa4Config::get();
        if fa4.tma_w16 && n_kv > 0 && k_fp8.is_multiple_of(16) && t_rows > 0 {
            let k_cap = if ring_cap > 0 {
                ring_cap
            } else {
                start_pos + t_rows
            };
            if k_cap >= 64 {
                let k_map = {
                    let mut cache = self.fa4_k_map_cache.lock().unwrap();
                    if let Some((ptr, kv, cap, m)) = *cache {
                        if ptr == k_fp8 && kv == n_kv && cap == k_cap {
                            Some(m)
                        } else {
                            let nm = encode_tensor_map_3d_u8_swiz128(k_fp8, n_kv, k_cap);
                            if let Some(m) = nm {
                                *cache = Some((k_fp8, n_kv, k_cap, m));
                            }
                            nm
                        }
                    } else {
                        let nm = encode_tensor_map_3d_u8_swiz128(k_fp8, n_kv, k_cap);
                        if let Some(m) = nm {
                            *cache = Some((k_fp8, n_kv, k_cap, m));
                        }
                        nm
                    }
                };
                if let Some(k_map) = k_map {
                    let col_groups = ceil_div(t_rows, 12);
                    let mut q_p = q;
                    let mut kf_p = k_fp8;
                    let mut vf_p = v_fp8;
                    let mut ks_p = k_scale;
                    let mut vs_p = v_scale;
                    let mut g_p = gate_in;
                    let mut o_p = out;
                    let mut t_i = t_rows as i32;
                    let mut sp_i = start_pos as i32;
                    let mut nq_i = n_q as i32;
                    let mut nkv_i = n_kv as i32;
                    let mut w_i = window_size as i32;
                    let mut rc_i = ring_cap as i32;
                    let mut gs_i = gate_stride as i32;
                    let mut go_i = gate_col_offset as i32;
                    let mut lpt_i = fa4.lpt_mode;
                    if (fa4.vtma_t2 == 1 || (fa4.vtma_t2 == 2 && window_size == 0))
                        && v_fp8.is_multiple_of(16)
                    {
                        let v_map = {
                            let mut cache = self.fa4_v_map_cache.lock().unwrap();
                            if let Some((ptr, kv, cap, m)) = *cache {
                                if ptr == v_fp8 && kv == n_kv && cap == k_cap {
                                    Some(m)
                                } else {
                                    let nm = encode_tensor_map_3d_u8_swiz128(v_fp8, n_kv, k_cap);
                                    if let Some(m) = nm {
                                        *cache = Some((v_fp8, n_kv, k_cap, m));
                                    }
                                    nm
                                }
                            } else {
                                let nm = encode_tensor_map_3d_u8_swiz128(v_fp8, n_kv, k_cap);
                                if let Some(m) = nm {
                                    *cache = Some((v_fp8, n_kv, k_cap, m));
                                }
                                nm
                            }
                        };
                        if let Some(v_map) = v_map {
                            let mut params: [*mut c_void; 18] = [
                                (&mut q_p as *mut u64).cast(),
                                (&mut kf_p as *mut u64).cast(),
                                (&mut vf_p as *mut u64).cast(),
                                std::ptr::from_ref(&k_map).cast_mut().cast(),
                                std::ptr::from_ref(&v_map).cast_mut().cast(),
                                (&mut ks_p as *mut u64).cast(),
                                (&mut vs_p as *mut u64).cast(),
                                (&mut g_p as *mut u64).cast(),
                                (&mut o_p as *mut u64).cast(),
                                (&mut t_i as *mut i32).cast(),
                                (&mut sp_i as *mut i32).cast(),
                                (&mut nq_i as *mut i32).cast(),
                                (&mut nkv_i as *mut i32).cast(),
                                (&mut w_i as *mut i32).cast(),
                                (&mut rc_i as *mut i32).cast(),
                                (&mut gs_i as *mut i32).cast(),
                                (&mut go_i as *mut i32).cast(),
                                (&mut lpt_i as *mut i32).cast(),
                            ];
                            self.gqa_prefill_fp8_qmma_fa4_w16_vtma_t2.launch(
                                (col_groups, n_kv as u32, 1),
                                (512, 1, 1),
                                FA4_W16_SMEM_4,
                                Some(stream),
                                &mut params,
                            )?;
                            return Ok(());
                        }
                    }
                    let mut params: [*mut c_void; 17] = [
                        (&mut q_p as *mut u64).cast(),
                        (&mut kf_p as *mut u64).cast(),
                        (&mut vf_p as *mut u64).cast(),
                        std::ptr::from_ref(&k_map).cast_mut().cast(),
                        (&mut ks_p as *mut u64).cast(),
                        (&mut vs_p as *mut u64).cast(),
                        (&mut g_p as *mut u64).cast(),
                        (&mut o_p as *mut u64).cast(),
                        (&mut t_i as *mut i32).cast(),
                        (&mut sp_i as *mut i32).cast(),
                        (&mut nq_i as *mut i32).cast(),
                        (&mut nkv_i as *mut i32).cast(),
                        (&mut w_i as *mut i32).cast(),
                        (&mut rc_i as *mut i32).cast(),
                        (&mut gs_i as *mut i32).cast(),
                        (&mut go_i as *mut i32).cast(),
                        (&mut lpt_i as *mut i32).cast(),
                    ];
                    self.gqa_prefill_fp8_qmma_fa4_w16_tma.launch(
                        (col_groups, n_kv as u32, 1),
                        (512, 1, 1),
                        FA4_W16_SMEM_4,
                        Some(stream),
                        &mut params,
                    )?;
                    return Ok(());
                }
            }
        }
        if fa4.is_baseline() {
            let col_groups = ceil_div(t_rows, 4);
            return KernelArgs::new()
                .p(q)
                .p(k_fp8)
                .p(v_fp8)
                .p(k_scale)
                .p(v_scale)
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
                    &self.gqa_prefill_fp8_qmma,
                    (col_groups, n_kv as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                );
        }
        let (func, row_tile) = if fa4.m32 {
            let f = match (fa4.tau8, fa4.fma_exp2) {
                (false, _) => &self.gqa_prefill_fp8_qmma_fa4_m32_tau0,
                (true, 0) => &self.gqa_prefill_fp8_qmma_fa4_m32_tau8,
                (true, 1) => &self.gqa_prefill_fp8_qmma_fa4_m32_tau8_fma25,
                (true, _) => &self.gqa_prefill_fp8_qmma_fa4_m32_tau8_fma50,
            };
            (f, 8usize)
        } else if fa4.lsv {
            let f = if fa4.tau8 {
                &self.gqa_prefill_fp8_qmma_fa4_lsv_tau8
            } else {
                &self.gqa_prefill_fp8_qmma_fa4_lsv_tau0
            };
            (f, 4usize)
        } else {
            let f = match (fa4.tau8, fa4.fma_exp2) {
                (true, _) => &self.gqa_prefill_fp8_qmma_fa4_tau8,
                (false, 1) => &self.gqa_prefill_fp8_qmma_fa4_fma25,
                (false, 2) => &self.gqa_prefill_fp8_qmma_fa4_fma50,
                _ => &self.gqa_prefill_fp8_qmma_fa4_lpt,
            };
            (f, 4usize)
        };
        let col_groups = ceil_div(t_rows, row_tile);
        KernelArgs::new()
            .p(q)
            .p(k_fp8)
            .p(v_fp8)
            .p(k_scale)
            .p(v_scale)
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
            .i(fa4.lpt_mode)
            .launch(func, (col_groups, n_kv as u32, 1), (128, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_split_bf16(
        &self,
        stream: &Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        t_rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        ring_cap: usize,
        num_splits: usize,
        split_len: usize,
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
                &self.gqa_split_bf16,
                (num_splits as u32, n_kv as u32, col_groups),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_merge_split_gate(
        &self,
        stream: &Stream,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        gate_gpu: u64,
        gate_cpu: u64,
        out: u64,
        t_rows: usize,
        n_q: usize,
        num_splits: usize,
        gpu_stride: usize,
        gpu_gate_col_off: usize,
        n_g_gpu: usize,
        n_g_cpu: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(gate_gpu)
            .p(gate_cpu)
            .p(out)
            .i(t_rows as i32)
            .i(n_q as i32)
            .i(num_splits as i32)
            .i(gpu_stride as i32)
            .i(gpu_gate_col_off as i32)
            .i(n_g_gpu as i32)
            .i(n_g_cpu as i32)
            .launch(
                &self.gqa_merge_split_gate,
                (n_q as u32, t_rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn norm_resid_norm_split(
        &self,
        stream: &Stream,
        x_resid: u64,
        sub_gpu: u64,
        sub_cpu: u64,
        w_post: u64,
        w_pre: u64,
        out_normed: u64,
        rows: usize,
        dim: usize,
        n_o_gpu: usize,
        eps_post: f32,
        eps_pre: f32,
        pre_unit_offset: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x_resid)
            .p(sub_gpu)
            .p(sub_cpu)
            .p(w_post)
            .p(w_pre)
            .p(out_normed)
            .i(rows as i32)
            .i(dim as i32)
            .i(n_o_gpu as i32)
            .f(eps_post)
            .f(eps_pre)
            .i(i32::from(pre_unit_offset))
            .launch(
                &self.norm_resid_norm_split,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn concat_cols_bf16(
        &self,
        stream: &Stream,
        left: u64,
        right: u64,
        dst: u64,
        m: usize,
        n_left: usize,
        n_right: usize,
    ) -> EResult<()> {
        let total_vec8 = m * ((n_left + n_right) / 8);
        KernelArgs::new()
            .p(left)
            .p(right)
            .p(dst)
            .i(m as i32)
            .i(n_left as i32)
            .i(n_right as i32)
            .launch(
                &self.concat_cols_bf16,
                (ceil_div(total_vec8, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repack_taps_bf16(
        &self,
        stream: &Stream,
        tap_src: u64,
        packed_dst: u64,
        stride_m: usize,
        tok_off: usize,
        count: usize,
        n_taps: usize,
        h_dim: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(tap_src)
            .p(packed_dst)
            .i(stride_m as i32)
            .i(tok_off as i32)
            .i(count as i32)
            .i(n_taps as i32)
            .i(h_dim as i32)
            .launch(
                &self.repack_taps_bf16,
                ((count * n_taps) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_ctx_kv_store_strided(
        &self,
        stream: &Stream,
        kv_interleaved: u64,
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
            .p(kv_interleaved)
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
                &self.dflash2_ctx_kv_strided,
                (n_kv as u32, rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_noncausal_swa_tiled_graph(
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
                &self.dflash2_swa_tiled_graph,
                (n_kv as u32, ceil_div(w_cols, 4), 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_topk16_g64(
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
                &self.dflash2_topk16_g64,
                (k_cols as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_selector_walk_conf_graph(
        &self,
        stream: &Stream,
        cand_ids: u64,
        cand_vals: u64,
        g_proj: u64,
        w_pred: u64,
        w_succ: u64,
        out_drafts: u64,
        out_conf: u64,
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
            .p(out_conf)
            .p(params_ptr)
            .i(k_cols as i32)
            .launch(
                &self.dflash2_walk_conf_graph,
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn quantize_bf16_to_fp8_row(
        &self,
        stream: &Stream,
        x_bf16: u64,
        out_fp8: u64,
        row_scales: u64,
        m: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x_bf16)
            .p(out_fp8)
            .p(row_scales)
            .i(m as i32)
            .i(k as i32)
            .launch(
                &self.quant_bf16_fp8_row,
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w4a8_fp8_gemm(
        &self,
        stream: &Stream,
        x_fp8: u64,
        row_scales: u64,
        w_codes: u64,
        w_scales: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
        w_s2: f32,
        accum: bool,
    ) -> EResult<()> {
        let grid = ((n / 64) as u32, ceil_div(m, 64), 1);
        KernelArgs::new()
            .p(x_fp8)
            .p(row_scales)
            .p(w_codes)
            .p(w_scales)
            .p(y_bf16)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .f(w_s2)
            .i(i32::from(accum))
            .launch(&self.w4a8_fp8_gemm, grid, (128, 1, 1), 0, stream)
    }
}
