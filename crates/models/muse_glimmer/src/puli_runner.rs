//! `MuseRunner` execution path for `LoyalAI/Loyal-Puli-30B` (`glimmer-ternary-v2`).
//!
//! 100% VRAM-resident on RTX 5070 (`6.480 GB` target + `1.742 GiB` DFlash2 + native FP8 KV):
//! - `M = 1` decode: full 52-layer VRAM CUDA Graph + PDL + fused `r2_qkvg_m1_fused` / `r2_swiglu_m1_stream`
//!   / `r2_ternary_m1_stream` (`LDG.E.EFL2.256`, `evict_first` on ALL metadata, Astra ILP=4 base-3 decode,
//!   30 MiB persisting L2, 4x replicated `lm_head` `x`, single-launch last-finisher FP8 GQA = **8 launches/layer!**)
//! - `M = 2..63` verify: bit-exact `r2_ternary_imma_g8_sk4` + `r2_q4_lmhead_m1_16` + striped FP8 GQA (`exact=true`!)
//! - `M >= 64` prefill: fused `r2_ternary_swiglu_w4a4_omma_prefill` + L2-hot `r2_nvfp4_tma_gemm` + direct FP8 FA2!
//! - `!use_w4a4_prefill`: true exact reference BF16 ternary MMA + FP32 softmax over FP8 KV (fixes `verify-prefill`!).

use crate::puli::{
    embed_rows_puli_cpu_bf16, KvProjDev, PuliGraphParams, PULI_N_CHUNK_LARGE_K,
    PULI_N_CHUNK_O, PULI_N_CHUNK_SMALL_K,
};
use crate::runner::{MuseRunner, GQA_DECODE_SPLITS, MAX_VERIFY_COLS, SWA_RING_CAP};
use nemochonk_cuda::CaptureMode;
use nemochonk_runtime::EResult;

pub const PULI_PREFILL_CHUNK: usize = 2048;
const PULI_TAP_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];

impl MuseRunner {
    pub(crate) fn upload_puli_graph_params(&self, params: PuliGraphParams) -> EResult<()> {
        let ps = self.puli.as_ref().expect("puli enabled");
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&params as *const PuliGraphParams) as *const u8,
                std::mem::size_of::<PuliGraphParams>(),
            )
        };
        unsafe {
            let dst = ps.graph_params_pin.as_ptr() as *mut u8;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        self.gpu.h2d(
            ps.graph_params.ptr(),
            unsafe {
                std::slice::from_raw_parts(ps.graph_params_pin.as_ptr(), bytes.len())
            },
            &self.gpu.compute,
        )
    }

    /// Record the full 52-layer Puli forward pass for `m <= ps.max_chunk` tokens onto `self.gpu.compute`.
    pub(crate) fn record_puli_forward_body(
        &self,
        m: usize,
        start_pos_static: usize,
        capture_all_logits: bool,
        capture_taps: bool,
        tap_stride_full: usize,
        tap_copy_off: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let ps = self.puli.as_ref().expect("puli enabled");
        let pk = &ps.kernels;
        let pw = &ps.weights;
        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;
        let q_dim = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let is_prefill = m >= 64;
        let is_ref_prefill = is_prefill && !self.runner_cfg.use_w4a4_prefill;
        let is_mma_verify = (2..64).contains(&m);

        // Initial layer-0 input_layernorm (centered 1+w)
        self.attn.rms_norm(
            &self.gpu.compute,
            ps.x_resid.ptr(),
            pw.layers[0].in_norm.ptr(),
            ps.x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
            true,
        )?;
        let fuse_nrn_fwht = is_prefill
            && !is_ref_prefill
            && !ps.use_r2_prefill
            && std::env::var("PULI_FUSE_NRN_FWHT")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true);
        let mut q_fwht_ready = false;

        for l in 0..self.cfg.num_layers {
            let lw = &pw.layers[l];
            let is_swa = self.cfg.is_sliding[l];
            let (k_fp8_p, v_fp8_p, k_sc_p, v_sc_p) = ps.kv_fp8.layer_ptrs(l, is_swa);
            let (win, rcap) = if is_swa {
                (self.cfg.sliding_window, SWA_RING_CAP)
            } else {
                (0usize, 0usize)
            };
            let dk = match &lw.k_proj {
                KvProjDev::Q4 { d, .. } | KvProjDev::I8 { d, .. } => d.ptr(),
            };
            let dv = match &lw.v_proj {
                KvProjDev::Q4 { d, .. } | KvProjDev::I8 { d, .. } => d.ptr(),
            };

            // 1. Q, K, V, Gate projections + 2. Attention + Gate
            if is_ref_prefill {
                // Exact reference BF16 ternary MMA + exact FP32 softmax over FP8 KV (fixes verify-prefill!)
                pk.fwht512_batch(
                    &self.gpu.compute,
                    ps.x_norm.ptr(),
                    [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                    [ps.x_rot_q.ptr(), ps.x_rot_k.ptr(), ps.x_rot_v_ptr(), ps.x_rot_g_ptr()],
                    m, h, 4, false,
                )?;
                pk.ternary_linear(&self.gpu.compute, ps.x_rot_q.ptr(), &lw.q_proj, ps.q_buf_ptr(), m, false)?;
                pk.ternary_linear(&self.gpu.compute, ps.x_rot_g_ptr(), &lw.gate_proj, ps.g_buf_ptr(), m, false)?;
                match &lw.k_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r2_q4_linear(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, false)?,
                    KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, false)?,
                }
                match &lw.v_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r2_q4_linear(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, false)?,
                    KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, false)?,
                }
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                pk.r2_gqa_prefill_fp8_ref(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.g_buf_ptr(), ps.attn_out_ptr(), m, start_pos_static,
                    self.cfg.num_q_heads, self.cfg.num_kv_heads, win, rcap,
                )?;
            } else if is_prefill {
                if ps.use_r2_prefill {
                    pk.fwht512_a4_tma(&self.gpu.compute, ps.x_norm.ptr(), lw.q_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, h, lw.q_proj.k_pad)?;
                    pk.r2_ternary_w4a4_omma_prefill(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.q_proj, ps.w_fp4_ws.ptr(), ps.sw_kmaj_ws.ptr(), ps.q_buf_ptr(), m, PULI_N_CHUNK_SMALL_K)?;
                    pk.fwht512_a4_tma(&self.gpu.compute, ps.x_norm.ptr(), lw.gate_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, h, lw.gate_proj.k_pad)?;
                    pk.r2_ternary_w4a4_omma_prefill(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.gate_proj, ps.w_fp4_ws.ptr(), ps.sw_kmaj_ws.ptr(), ps.g_buf_ptr(), m, PULI_N_CHUNK_SMALL_K)?;
                    pk.fwht512_batch(&self.gpu.compute, ps.x_norm.ptr(), [dk, dv, 0, 0], [ps.x_rot_k.ptr(), ps.x_rot_v_ptr(), 0, 0], m, h, 2, false)?;
                    match &lw.k_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r2_q4_linear(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, false)?,
                        KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, false)?,
                    }
                    match &lw.v_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r2_q4_linear(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, false)?,
                        KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, false)?,
                    }
                } else {
                    let ov = if ps.use_2s_unpack {
                        ps.w_fp4_ws2
                            .as_ref()
                            .zip(ps.sw_kmaj_ws2.as_ref())
                            .map(|(w2, sw2)| (w2.ptr(), sw2.ptr()))
                    } else {
                        None
                    };
                    let (wf, swf, ov_ref) = if let Some((w2, sw2)) = ov {
                        ([ps.w_fp4_ws.ptr(), w2], [ps.sw_kmaj_ws.ptr(), sw2], Some((&ps.unpack_stream, &ps.ev_unpack_start, &ps.ev_unpack_done, &ps.ev_gemm_done)))
                    } else {
                        ([ps.w_fp4_ws.ptr(), 0], [ps.sw_kmaj_ws.ptr(), 0], None)
                    };
                    if !q_fwht_ready {
                        pk.fwht512_a4_tma(&self.gpu.compute, ps.x_norm.ptr(), lw.q_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, h, lw.q_proj.k_pad)?;
                    }
                    q_fwht_ready = false;
                    pk.ternary_w4a4_omma_prefill_opt(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.q_proj, wf, swf, ov_ref.as_ref(), ps.q_buf_ptr(), m)?;
                    if ps.use_w1b_kv_imma && m >= 1024 && h.is_multiple_of(512) {
                        let xik = ps.x_rot_k.ptr();
                        let xsk = xik + (m * h) as u64;
                        let xiv = ps.x_rot_v_ptr();
                        let xsv = xiv + (m * h) as u64;
                        pk.w1b_fwht512_gkv(
                            &self.gpu.compute, ps.x_norm.ptr(),
                            lw.gate_proj.d.ptr(), dk, dv,
                            ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(),
                            xik, xsk, xiv, xsv, m, h, lw.gate_proj.k_pad,
                        )?;
                        pk.ternary_w4a4_omma_prefill_opt(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.gate_proj, wf, swf, ov_ref.as_ref(), ps.g_buf_ptr(), m)?;
                        match &lw.k_proj {
                            KvProjDev::Q4 { q, s, .. } => pk.w1b_q4_kv_imma_64x256_3s(&self.gpu.compute, xik, xsk, q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h)?,
                            KvProjDev::I8 { w, s, .. } => pk.w1b_i8_kv_imma_64x64_3s(&self.gpu.compute, xik, xsk, w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h)?,
                        }
                        match &lw.v_proj {
                            KvProjDev::Q4 { q, s, .. } => pk.w1b_q4_kv_imma_64x256_3s(&self.gpu.compute, xiv, xsv, q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h)?,
                            KvProjDev::I8 { w, s, .. } => pk.w1b_i8_kv_imma_64x64_3s(&self.gpu.compute, xiv, xsv, w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h)?,
                        }
                    } else {
                        pk.fwht512_a4_tma(&self.gpu.compute, ps.x_norm.ptr(), lw.gate_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, h, lw.gate_proj.k_pad)?;
                        pk.ternary_w4a4_omma_prefill_opt(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.gate_proj, wf, swf, ov_ref.as_ref(), ps.g_buf_ptr(), m)?;
                        pk.fwht512_batch(&self.gpu.compute, ps.x_norm.ptr(), [dk, dv, 0, 0], [ps.x_rot_k.ptr(), ps.x_rot_v_ptr(), 0, 0], m, h, 2, false)?;
                        match &lw.k_proj {
                            KvProjDev::Q4 { q, s, .. } => pk.q4_linear(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, false)?,
                            KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, false)?,
                        }
                        match &lw.v_proj {
                            KvProjDev::Q4 { q, s, .. } => pk.q4_linear(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, false)?,
                            KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, false)?,
                        }
                    }
                }
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                // Direct FP8 KV -> 281.2 TF double-rate QMMA.SF FA2 (0 kv_bf16_to_fp8 launch, 0 workspace!)
                self.mfu.gqa_prefill_fp8_qmma(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.g_buf_ptr(), ps.attn_out_ptr(), m, start_pos_static,
                    self.cfg.num_q_heads, self.cfg.num_kv_heads, win, rcap, q_dim, 0,
                )?;
            } else if ps.use_w1_exact && m <= 64 {
                let w1_pdl = false;
                pk.r2_fwht512_qkvg_i8_xsum(
                    &self.gpu.compute, ps.x_norm.ptr(),
                    [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.x_rot_k.ptr(), ps.x_rot_v_ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    m, h, lw.q_proj.k_pad, w1_pdl,
                )?;
                if m == 1 {
                    pk.w1_qgate_m1_dp4a_exact(
                        &self.gpu.compute,
                        ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                        ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                        &lw.q_proj, &lw.gate_proj, ps.q_buf_ptr(), ps.g_buf_ptr(), w1_pdl,
                    )?;
                } else {
                    let kp = lw.q_proj.k_pad;
                    let mut m0 = 0usize;
                    while m0 < m {
                        let sm = (m - m0).min(16);
                        let xio = (m0 * kp) as u64;
                        let xso = (m0 * (kp >> 6) * 4) as u64;
                        let xmo = (m0 * (kp >> 4) * 2) as u64;
                        let qo = (m0 * q_dim * 2) as u64;
                        if sm == 1 {
                            pk.w1_ternary_m1_dp4a_exact(&self.gpu.compute, ps.xi_buf.ptr() + xio, ps.xs_buf.ptr() + xso, ps.xsum_buf.ptr() + xmo, &lw.q_proj, ps.q_buf_ptr() + qo, ps.m1_grid_cap, w1_pdl)?;
                            pk.w1_ternary_m1_dp4a_exact(&self.gpu.compute, ps.xi_buf2.ptr() + xio, ps.xs_buf2.ptr() + xso, ps.xsum_buf2.ptr() + xmo, &lw.gate_proj, ps.g_buf_ptr() + qo, ps.m1_grid_cap, w1_pdl)?;
                        } else {
                            pk.w1_ternary_m16_imma(&self.gpu.compute, ps.xi_buf.ptr() + xio, ps.xs_buf.ptr() + xso, &lw.q_proj, ps.a_codes.ptr(), ps.a_codes.len(), ps.w1_sk_counters.ptr(), ps.q_buf_ptr() + qo, sm, w1_pdl)?;
                            pk.w1_ternary_m16_imma(&self.gpu.compute, ps.xi_buf2.ptr() + xio, ps.xs_buf2.ptr() + xso, &lw.gate_proj, ps.a_codes.ptr(), ps.a_codes.len(), ps.w1_sk_counters.ptr(), ps.g_buf_ptr() + qo, sm, w1_pdl)?;
                        }
                        m0 += 16;
                    }
                }
                if m <= 16 {
                    match (&lw.k_proj, &lw.v_proj) {
                        (KvProjDev::Q4 { q: qk, s: sk, .. }, KvProjDev::Q4 { q: qv, s: sv, .. }) => {
                            pk.w1_kv_q4_fused_sk8(
                                &self.gpu.compute,
                                ps.x_rot_k.ptr(), qk.ptr(), sk.ptr(), ps.k_buf_ptr(),
                                ps.x_rot_v_ptr(), qv.ptr(), sv.ptr(), ps.v_buf_ptr(),
                                m, kv_dim, h, use_pdl,
                            )?;
                        }
                        (KvProjDev::I8 { w: wk, s: sk, .. }, KvProjDev::I8 { w: wv, s: sv, .. }) => {
                            pk.w1_kv_i8_fused_sk8(
                                &self.gpu.compute,
                                ps.x_rot_k.ptr(), wk.ptr(), sk.ptr(), ps.k_buf_ptr(),
                                ps.x_rot_v_ptr(), wv.ptr(), sv.ptr(), ps.v_buf_ptr(),
                                m, kv_dim, h, use_pdl,
                            )?;
                        }
                        (KvProjDev::Q4 { q: qk, s: sk, .. }, KvProjDev::I8 { w: wv, s: sv, .. }) => {
                            pk.w1_kv_q4i8_fused_sk8(
                                &self.gpu.compute,
                                ps.x_rot_k.ptr(), qk.ptr(), sk.ptr(), ps.k_buf_ptr(),
                                ps.x_rot_v_ptr(), wv.ptr(), sv.ptr(), ps.v_buf_ptr(),
                                m, kv_dim, h, use_pdl,
                            )?;
                        }
                        (KvProjDev::I8 { w: wk, s: sk, .. }, KvProjDev::Q4 { q: qv, s: sv, .. }) => {
                            pk.w1_kv_q4i8_fused_sk8(
                                &self.gpu.compute,
                                ps.x_rot_v_ptr(), qv.ptr(), sv.ptr(), ps.v_buf_ptr(),
                                ps.x_rot_k.ptr(), wk.ptr(), sk.ptr(), ps.k_buf_ptr(),
                                m, kv_dim, h, use_pdl,
                            )?;
                        }
                    }
                } else {
                    match &lw.k_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r2_q4_linear(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, use_pdl)?,
                    }
                    match &lw.v_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r2_q4_linear(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, use_pdl)?,
                    }
                }
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                pk.r3_gqa_split_merge_gate_fp8_graph(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.part_out.ptr(), ps.part_m.ptr(), ps.part_l.ptr(), ps.gqa_counters.ptr(),
                    ps.g_buf_ptr(), ps.attn_out_ptr(), ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads, win, is_swa, ps.gqa_splits,
                )?;
            } else if m == 1 && (ps.r6_mode == 5 || ps.r6_mode == 6) {
                pk.r2_fwht512_qkvg_i8_xsum(
                    &self.gpu.compute, ps.x_norm.ptr(),
                    [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.x_rot_k.ptr(), ps.x_rot_v_ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    1, h, lw.q_proj.k_pad, use_pdl,
                )?;
                pk.r6_ternary_m1_v4_ku2(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.q_proj, ps.q_buf_ptr(), ps.m1_grid_cap, use_pdl)?;
                pk.r6_ternary_m1_v4_ku2(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(), &lw.gate_proj, ps.g_buf_ptr(), ps.m1_grid_cap, use_pdl)?;
                match &lw.k_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r3_q4_m1_16_fast(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), 1, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                    KvProjDev::I8 { w, s, .. } => pk.i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), 1, kv_dim, h, use_pdl)?,
                }
                match &lw.v_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r3_q4_m1_16_fast(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), 1, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                    KvProjDev::I8 { w, s, .. } => pk.i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), 1, kv_dim, h, use_pdl)?,
                }
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    1, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                pk.r3_gqa_split_merge_gate_fp8_graph(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.part_out.ptr(), ps.part_m.ptr(), ps.part_l.ptr(), ps.gqa_counters.ptr(),
                    ps.g_buf_ptr(), ps.attn_out_ptr(), ps.graph_params.ptr(),
                    1, self.cfg.num_q_heads, self.cfg.num_kv_heads, win, is_swa, ps.gqa_splits,
                )?;
            } else if m <= 64 && ps.r6_mode != 0 {
                let two_term = matches!(ps.r6_mode, 2 | 4 | 6);
                let w2 = matches!(ps.r6_mode, 3 | 4);
                let mut m0 = 0usize;
                while m0 < m {
                    let sm = (m - m0).min(16);
                    let xo = (m0 * h * 2) as u64;
                    let qo = (m0 * q_dim * 2) as u64;
                    pk.r6_fwht512_a4(&self.gpu.compute, ps.x_norm.ptr() + xo, lw.q_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), sm, h, lw.q_proj.k_pad, two_term, use_pdl)?;
                    if ps.use_r7_decode {
                        pk.r7_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.q_proj, ps.q_buf_ptr() + qo, sm, two_term, true, use_pdl)?;
                    } else {
                        pk.r6_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.q_proj, ps.q_buf_ptr() + qo, sm, two_term, w2, use_pdl)?;
                    }
                    pk.r6_fwht512_a4(&self.gpu.compute, ps.x_norm.ptr() + xo, lw.gate_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), sm, h, lw.gate_proj.k_pad, two_term, use_pdl)?;
                    if ps.use_r7_decode {
                        pk.r7_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.gate_proj, ps.g_buf_ptr() + qo, sm, two_term, true, use_pdl)?;
                    } else {
                        pk.r6_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.gate_proj, ps.g_buf_ptr() + qo, sm, two_term, w2, use_pdl)?;
                    }
                    m0 += 16;
                }
                pk.fwht512_batch(&self.gpu.compute, ps.x_norm.ptr(), [dk, dv, 0, 0], [ps.x_rot_k.ptr(), ps.x_rot_v_ptr(), 0, 0], m, h, 2, use_pdl)?;
                if ps.r6_exact_kvlm && m <= 16 {
                    if ps.use_r7_decode {
                        match &lw.k_proj {
                            KvProjDev::Q4 { q, s, .. } => pk.r8_kv_q4_sk4(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, use_pdl)?,
                            KvProjDev::I8 { w, s, .. } => pk.r8_kv_i8_sk4(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, use_pdl)?,
                        }
                        match &lw.v_proj {
                            KvProjDev::Q4 { q, s, .. } => pk.r8_kv_q4_sk4(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, use_pdl)?,
                            KvProjDev::I8 { w, s, .. } => pk.r8_kv_i8_sk4(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, use_pdl)?,
                        }
                    } else {
                        match &lw.k_proj {
                            KvProjDev::Q4 { q, s, .. } => pk.r4_q4_m1_16_mma(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                            KvProjDev::I8 { w, s, .. } => pk.r4_i8_m1_16_mma(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, use_pdl)?,
                        }
                        match &lw.v_proj {
                            KvProjDev::Q4 { q, s, .. } => pk.r4_q4_m1_16_mma(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                            KvProjDev::I8 { w, s, .. } => pk.r4_i8_m1_16_mma(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, use_pdl)?,
                        }
                    }
                } else if m == 1 {
                    match &lw.k_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r3_q4_m1_16_fast(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), 1, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), 1, kv_dim, h, use_pdl)?,
                    }
                    match &lw.v_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r3_q4_m1_16_fast(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), 1, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), 1, kv_dim, h, use_pdl)?,
                    }
                } else {
                    match &lw.k_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r2_q4_linear(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, use_pdl)?,
                    }
                    match &lw.v_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r2_q4_linear(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, use_pdl)?,
                    }
                }
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                pk.r3_gqa_split_merge_gate_fp8_graph(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.part_out.ptr(), ps.part_m.ptr(), ps.part_l.ptr(), ps.gqa_counters.ptr(),
                    ps.g_buf_ptr(), ps.attn_out_ptr(), ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads, win, is_swa, ps.gqa_splits,
                )?;
            } else if m == 1 && (ps.r5_mode == 3 || ps.r5_mode == 4) {
                pk.r2_fwht512_qkvg_i8_xsum(
                    &self.gpu.compute, ps.x_norm.ptr(),
                    [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.x_rot_k.ptr(), ps.x_rot_v_ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    1, h, lw.q_proj.k_pad, use_pdl,
                )?;
                pk.r5_ternary_m1_v4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.q_proj, ps.q_buf_ptr(), ps.m1_grid_cap, use_pdl)?;
                pk.r5_ternary_m1_v4(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(), &lw.gate_proj, ps.g_buf_ptr(), ps.m1_grid_cap, use_pdl)?;
                match &lw.k_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r3_q4_m1_16_fast(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), 1, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                    KvProjDev::I8 { w, s, .. } => pk.i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), 1, kv_dim, h, use_pdl)?,
                }
                match &lw.v_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r3_q4_m1_16_fast(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), 1, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                    KvProjDev::I8 { w, s, .. } => pk.i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), 1, kv_dim, h, use_pdl)?,
                }
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    1, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                pk.r3_gqa_split_merge_gate_fp8_graph(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.part_out.ptr(), ps.part_m.ptr(), ps.part_l.ptr(), ps.gqa_counters.ptr(),
                    ps.g_buf_ptr(), ps.attn_out_ptr(), ps.graph_params.ptr(),
                    1, self.cfg.num_q_heads, self.cfg.num_kv_heads, win, is_swa, ps.gqa_splits,
                )?;
            } else if m <= 16 && ps.r5_mode != 0 {
                let two_term = ps.r5_mode == 2 || ps.r5_mode == 4;
                pk.r5_fwht512_a4_2t(&self.gpu.compute, ps.x_norm.ptr(), lw.q_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), m, h, lw.q_proj.k_pad, use_pdl)?;
                pk.r5_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.q_proj, ps.q_buf_ptr(), m, two_term, use_pdl)?;
                pk.r5_fwht512_a4_2t(&self.gpu.compute, ps.x_norm.ptr(), lw.gate_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), m, h, lw.gate_proj.k_pad, use_pdl)?;
                pk.r5_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.gate_proj, ps.g_buf_ptr(), m, two_term, use_pdl)?;
                pk.fwht512_batch(&self.gpu.compute, ps.x_norm.ptr(), [dk, dv, 0, 0], [ps.x_rot_k.ptr(), ps.x_rot_v_ptr(), 0, 0], m, h, 2, use_pdl)?;
                if m == 1 {
                    match &lw.k_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r3_q4_m1_16_fast(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), 1, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), 1, kv_dim, h, use_pdl)?,
                    }
                    match &lw.v_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r3_q4_m1_16_fast(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), 1, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), 1, kv_dim, h, use_pdl)?,
                    }
                } else {
                    match &lw.k_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r2_q4_linear(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, use_pdl)?,
                    }
                    match &lw.v_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r2_q4_linear(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, use_pdl)?,
                    }
                }
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                pk.r3_gqa_split_merge_gate_fp8_graph(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.part_out.ptr(), ps.part_m.ptr(), ps.part_l.ptr(), ps.gqa_counters.ptr(),
                    ps.g_buf_ptr(), ps.attn_out_ptr(), ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads, win, is_swa, ps.gqa_splits,
                )?;
            } else if m == 1 && ps.use_r4_decode {
                pk.fwht512_qkvg_i8(
                    &self.gpu.compute, ps.x_norm.ptr(),
                    [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.x_rot_k.ptr(), ps.x_rot_v_ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), 1, h, lw.q_proj.k_pad, use_pdl,
                )?;
                pk.r4_ternary_m1_persist(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.q_proj, ps.q_buf_ptr(), ps.m1_grid_cap, use_pdl)?;
                pk.r4_ternary_m1_persist(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), &lw.gate_proj, ps.g_buf_ptr(), ps.m1_grid_cap, use_pdl)?;
                match &lw.k_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r4_q4_m1_16_mma(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), 1, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                    KvProjDev::I8 { w, s, .. } => pk.r4_i8_m1_16_mma(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), 1, kv_dim, h, use_pdl)?,
                }
                match &lw.v_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r4_q4_m1_16_mma(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), 1, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                    KvProjDev::I8 { w, s, .. } => pk.r4_i8_m1_16_mma(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), 1, kv_dim, h, use_pdl)?,
                }
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    1, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                pk.r3_gqa_split_merge_gate_fp8_graph(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.part_out.ptr(), ps.part_m.ptr(), ps.part_l.ptr(), ps.gqa_counters.ptr(),
                    ps.g_buf_ptr(), ps.attn_out_ptr(), ps.graph_params.ptr(),
                    1, self.cfg.num_q_heads, self.cfg.num_kv_heads, win, is_swa, ps.gqa_splits,
                )?;
            } else if m <= 16 && ps.use_r4_decode {
                pk.fwht512_qkvg_i8(
                    &self.gpu.compute, ps.x_norm.ptr(),
                    [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.x_rot_k.ptr(), ps.x_rot_v_ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), m, h, lw.q_proj.k_pad, use_pdl,
                )?;
                pk.r4_ternary_m2_16_imma_cp(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.q_proj, ps.q_buf_ptr(), m, use_pdl)?;
                pk.r4_ternary_m2_16_imma_cp(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), &lw.gate_proj, ps.g_buf_ptr(), m, use_pdl)?;
                match &lw.k_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r4_q4_m1_16_mma(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                    KvProjDev::I8 { w, s, .. } => pk.r4_i8_m1_16_mma(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, use_pdl)?,
                }
                match &lw.v_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r4_q4_m1_16_mma(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                    KvProjDev::I8 { w, s, .. } => pk.r4_i8_m1_16_mma(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, use_pdl)?,
                }
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                pk.r3_gqa_split_merge_gate_fp8_graph(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.part_out.ptr(), ps.part_m.ptr(), ps.part_l.ptr(), ps.gqa_counters.ptr(),
                    ps.g_buf_ptr(), ps.attn_out_ptr(), ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads, win, is_swa, ps.gqa_splits,
                )?;
            } else if m == 1 && ps.use_r3_decode {
                pk.r2_fwht512_qkvg_i8_xsum(
                    &self.gpu.compute, ps.x_norm.ptr(),
                    [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.x_rot_k.ptr(), ps.x_rot_v_ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    1, h, lw.q_proj.k_pad, use_pdl,
                )?;
                pk.r3_ternary_m1_dp4a_safe(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.q_proj, ps.q_buf_ptr(), use_pdl)?;
                pk.r3_ternary_m1_dp4a_safe(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(), &lw.gate_proj, ps.g_buf_ptr(), use_pdl)?;
                match &lw.k_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r3_q4_m1_16_fast(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), 1, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                    KvProjDev::I8 { w, s, .. } => pk.r3_i8_m1_16_fast(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), 1, kv_dim, h, use_pdl)?,
                }
                match &lw.v_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r3_q4_m1_16_fast(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), 1, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                    KvProjDev::I8 { w, s, .. } => pk.r3_i8_m1_16_fast(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), 1, kv_dim, h, use_pdl)?,
                }
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    1, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                pk.r3_gqa_split_merge_gate_fp8_graph(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.part_out.ptr(), ps.part_m.ptr(), ps.part_l.ptr(), ps.gqa_counters.ptr(),
                    ps.g_buf_ptr(), ps.attn_out_ptr(), ps.graph_params.ptr(),
                    1, self.cfg.num_q_heads, self.cfg.num_kv_heads, win, is_swa, ps.gqa_splits,
                )?;
            } else if m <= 16 && ps.use_r3_decode {
                pk.r2_fwht512_qkvg_i8_xsum(
                    &self.gpu.compute, ps.x_norm.ptr(),
                    [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.x_rot_k.ptr(), ps.x_rot_v_ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    m, h, lw.q_proj.k_pad, use_pdl,
                )?;
                pk.r3_ternary_m2_16_imma_fast(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.q_proj, ps.q_buf_ptr(), m, use_pdl)?;
                pk.r3_ternary_m2_16_imma_fast(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(), &lw.gate_proj, ps.g_buf_ptr(), m, use_pdl)?;
                match &lw.k_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r3_q4_m1_16_fast(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                    KvProjDev::I8 { w, s, .. } => pk.r3_i8_m1_16_fast(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, use_pdl)?,
                }
                match &lw.v_proj {
                    KvProjDev::Q4 { q, s, .. } => pk.r3_q4_m1_16_fast(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                    KvProjDev::I8 { w, s, .. } => pk.r3_i8_m1_16_fast(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, use_pdl)?,
                }
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                pk.r3_gqa_split_merge_gate_fp8_graph(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.part_out.ptr(), ps.part_m.ptr(), ps.part_l.ptr(), ps.gqa_counters.ptr(),
                    ps.g_buf_ptr(), ps.attn_out_ptr(), ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads, win, is_swa, ps.gqa_splits,
                )?;
            } else if m == 1 && ps.use_r2_decode {
                // Fused 5-in-1 persistent QKVg launch (-208 launches/tok, 0 global xi/xs roundtrips!)
                pk.r2_qkvg_m1_fused(
                    &self.gpu.compute, ps.x_norm.ptr(),
                    &lw.q_proj, &lw.gate_proj, &lw.k_proj, &lw.v_proj,
                    ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.g_buf_ptr(),
                    kv_dim, use_pdl,
                )?;
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    1, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                // Single-launch striped last-finisher FP8 Split-KV + Gate + discard.global.L2 (-52 launches/tok!)
                pk.r2_gqa_split_merge_gate_fp8_graph(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.part_out.ptr(), ps.part_m.ptr(), ps.part_l.ptr(), ps.gqa_counters.ptr(),
                    ps.g_buf_ptr(), ps.attn_out_ptr(), ps.graph_params.ptr(),
                    1, self.cfg.num_q_heads, self.cfg.num_kv_heads, win, is_swa, GQA_DECODE_SPLITS,
                )?;
            } else {
                if ps.use_r2_decode {
                    pk.r2_fwht512_qkvg_i8_xsum(
                        &self.gpu.compute, ps.x_norm.ptr(),
                        [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                        ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                        ps.x_rot_k.ptr(), ps.x_rot_v_ptr(),
                        ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                        m, h, lw.q_proj.k_pad, use_pdl,
                    )?;
                    pk.r2_ternary_imma_g8_sk4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), ps.w_fp4_ws.ptr(), &lw.q_proj, ps.q_buf_ptr(), m, use_pdl)?;
                    pk.r2_ternary_imma_g8_sk4(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(), ps.w_fp4_ws.ptr(), &lw.gate_proj, ps.g_buf_ptr(), m, use_pdl)?;
                    match &lw.k_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r2_q4_linear(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, use_pdl)?,
                    }
                    match &lw.v_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.r2_q4_linear(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.r2_i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, use_pdl)?,
                    }
                } else {
                    pk.fwht512_qkvg_i8(
                        &self.gpu.compute, ps.x_norm.ptr(),
                        [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                        ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.x_rot_k.ptr(), ps.x_rot_v_ptr(),
                        ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), m, h, lw.q_proj.k_pad, use_pdl,
                    )?;
                    if is_mma_verify {
                        pk.ternary_mat_imma_g8_sk4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.w_fp4_ws.ptr(), &lw.q_proj, ps.q_buf_ptr(), m, use_pdl)?;
                        pk.ternary_mat_imma_g8_sk4(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.w_fp4_ws.ptr(), &lw.gate_proj, ps.g_buf_ptr(), m, use_pdl)?;
                    } else {
                        pk.ternary_mat_dp4a_g8(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.q_proj, ps.q_buf_ptr(), m, use_pdl)?;
                        pk.ternary_mat_dp4a_g8(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), &lw.gate_proj, ps.g_buf_ptr(), m, use_pdl)?;
                    }
                    match &lw.k_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.q4_linear(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, use_pdl)?,
                    }
                    match &lw.v_proj {
                        KvProjDev::Q4 { q, s, .. } => pk.q4_linear(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?,
                        KvProjDev::I8 { w, s, .. } => pk.i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, use_pdl)?,
                    }
                }
                pk.r2_qk_prep_kv_store_fp8_graph(
                    &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                    k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                    self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[l], is_swa,
                )?;
                pk.r2_gqa_split_merge_gate_fp8_graph(
                    &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                    ps.part_out.ptr(), ps.part_m.ptr(), ps.part_l.ptr(), ps.gqa_counters.ptr(),
                    ps.g_buf_ptr(), ps.attn_out_ptr(), ps.graph_params.ptr(),
                    m, self.cfg.num_q_heads, self.cfg.num_kv_heads, win, is_swa, GQA_DECODE_SPLITS,
                )?;
            }

            // 4. o_proj + 5. Post-Attn norm + resid + Pre-FFN norm
            if is_ref_prefill {
                pk.fwht512(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.x_rot_o_ptr(), m, q_dim, false)?;
                pk.ternary_linear(&self.gpu.compute, ps.x_rot_o_ptr(), &lw.o_proj, ps.sub_out.ptr(), m, false)?;
            } else if is_prefill {
                pk.fwht512_a4_tma(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, q_dim, lw.o_proj.k_pad)?;
                if ps.use_r2_prefill {
                    pk.r2_ternary_w4a4_omma_prefill(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.o_proj, ps.w_fp4_ws.ptr(), ps.sw_kmaj_ws.ptr(), ps.sub_out.ptr(), m, PULI_N_CHUNK_O)?;
                } else {
                    let (wf, swf, ov_ref) = if let (true, Some(w2), Some(sw2)) =
                        (ps.use_2s_unpack, ps.w_fp4_ws2.as_ref(), ps.sw_kmaj_ws2.as_ref())
                    {
                        ([ps.w_fp4_ws.ptr(), w2.ptr()], [ps.sw_kmaj_ws.ptr(), sw2.ptr()], Some((&ps.unpack_stream, &ps.ev_unpack_start, &ps.ev_unpack_done, &ps.ev_gemm_done)))
                    } else {
                        ([ps.w_fp4_ws.ptr(), 0], [ps.sw_kmaj_ws.ptr(), 0], None)
                    };
                    pk.ternary_w4a4_omma_prefill_opt(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.o_proj, wf, swf, ov_ref.as_ref(), ps.sub_out.ptr(), m)?;
                }
            } else if ps.use_w1_exact && m <= 64 {
                let w1_pdl = false;
                pk.r2_fwht512_i8_xsum(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), m, q_dim, lw.o_proj.k_pad, w1_pdl)?;
                if m == 1 {
                    pk.w1_ternary_m1_dp4a_exact(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.o_proj, ps.sub_out.ptr(), ps.m1_grid_cap, w1_pdl)?;
                } else {
                    let kp = lw.o_proj.k_pad;
                    let mut m0 = 0usize;
                    while m0 < m {
                        let sm = (m - m0).min(16);
                        let xio = (m0 * kp) as u64;
                        let xso = (m0 * (kp >> 6) * 4) as u64;
                        let xmo = (m0 * (kp >> 4) * 2) as u64;
                        let yo = (m0 * h * 2) as u64;
                        if sm == 1 {
                            pk.w1_ternary_m1_dp4a_exact(&self.gpu.compute, ps.xi_buf.ptr() + xio, ps.xs_buf.ptr() + xso, ps.xsum_buf.ptr() + xmo, &lw.o_proj, ps.sub_out.ptr() + yo, ps.m1_grid_cap, w1_pdl)?;
                        } else {
                            pk.w1_ternary_m16_imma(&self.gpu.compute, ps.xi_buf.ptr() + xio, ps.xs_buf.ptr() + xso, &lw.o_proj, ps.a_codes.ptr(), ps.a_codes.len(), ps.w1_sk_counters.ptr(), ps.sub_out.ptr() + yo, sm, w1_pdl)?;
                        }
                        m0 += 16;
                    }
                }
            } else if m == 1 && (ps.r6_mode == 5 || ps.r6_mode == 6) {
                pk.r2_fwht512_i8_xsum(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), 1, q_dim, lw.o_proj.k_pad, use_pdl)?;
                pk.r6_ternary_m1_v4_ku2(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.o_proj, ps.sub_out.ptr(), ps.m1_grid_cap, use_pdl)?;
            } else if m <= 64 && ps.r6_mode != 0 {
                let two_term = matches!(ps.r6_mode, 2 | 4 | 6);
                let w2 = matches!(ps.r6_mode, 3 | 4);
                let mut m0 = 0usize;
                while m0 < m {
                    let sm = (m - m0).min(16);
                    pk.r6_fwht512_a4(&self.gpu.compute, ps.attn_out_ptr() + (m0 * q_dim * 2) as u64, lw.o_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), sm, q_dim, lw.o_proj.k_pad, two_term, use_pdl)?;
                    if ps.use_r7_decode {
                        pk.r7_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.o_proj, ps.sub_out.ptr() + (m0 * h * 2) as u64, sm, two_term, true, use_pdl)?;
                    } else {
                        pk.r6_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.o_proj, ps.sub_out.ptr() + (m0 * h * 2) as u64, sm, two_term, w2, use_pdl)?;
                    }
                    m0 += 16;
                }
            } else if m == 1 && (ps.r5_mode == 3 || ps.r5_mode == 4) {
                pk.r2_fwht512_i8_xsum(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), 1, q_dim, lw.o_proj.k_pad, use_pdl)?;
                pk.r5_ternary_m1_v4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.o_proj, ps.sub_out.ptr(), ps.m1_grid_cap, use_pdl)?;
            } else if m <= 16 && ps.r5_mode != 0 {
                let two_term = ps.r5_mode == 2 || ps.r5_mode == 4;
                pk.r5_fwht512_a4_2t(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), m, q_dim, lw.o_proj.k_pad, use_pdl)?;
                pk.r5_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.o_proj, ps.sub_out.ptr(), m, two_term, use_pdl)?;
            } else if m == 1 && ps.use_r4_decode {
                pk.fwht512_i8(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), 1, q_dim, lw.o_proj.k_pad, use_pdl)?;
                pk.r4_ternary_m1_persist(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.o_proj, ps.sub_out.ptr(), ps.m1_grid_cap, use_pdl)?;
            } else if m <= 16 && ps.use_r4_decode {
                pk.fwht512_i8(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), m, q_dim, lw.o_proj.k_pad, use_pdl)?;
                pk.r4_ternary_m2_16_imma_cp(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.o_proj, ps.sub_out.ptr(), m, use_pdl)?;
            } else if m == 1 && ps.use_r3_decode {
                pk.r2_fwht512_i8_xsum(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), 1, q_dim, lw.o_proj.k_pad, use_pdl)?;
                pk.r3_ternary_m1_dp4a_safe(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.o_proj, ps.sub_out.ptr(), use_pdl)?;
            } else if m <= 16 && ps.use_r3_decode {
                pk.r2_fwht512_i8_xsum(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), m, q_dim, lw.o_proj.k_pad, use_pdl)?;
                pk.r3_ternary_m2_16_imma_fast(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.o_proj, ps.sub_out.ptr(), m, use_pdl)?;
            } else if m == 1 && ps.use_r2_decode {
                pk.r2_ternary_m1_stream(&self.gpu.compute, ps.attn_out_ptr(), &lw.o_proj, ps.sub_out.ptr(), ps.use_ws512_m1, use_pdl)?;
            } else if ps.use_r2_decode {
                pk.r2_fwht512_i8_xsum(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), m, q_dim, lw.o_proj.k_pad, use_pdl)?;
                pk.r2_ternary_imma_g8_sk4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), ps.w_fp4_ws.ptr(), &lw.o_proj, ps.sub_out.ptr(), m, use_pdl)?;
            } else {
                pk.fwht512_i8(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), m, q_dim, lw.o_proj.k_pad, use_pdl)?;
                if is_mma_verify {
                    pk.ternary_mat_imma_g8_sk4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.w_fp4_ws.ptr(), &lw.o_proj, ps.sub_out.ptr(), m, use_pdl)?;
                } else {
                    pk.ternary_mat_dp4a_g8(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.o_proj, ps.sub_out.ptr(), m, use_pdl)?;
                }
            }

            let mg_fwht_ready = fuse_nrn_fwht && h.is_multiple_of(512);
            if mg_fwht_ready {
                pk.norm_resid_norm_fwht512_a4_tma(
                    &self.gpu.compute,
                    ps.x_resid.ptr(),
                    ps.sub_out.ptr(),
                    lw.post_attn_norm.ptr(),
                    lw.pre_ffn_norm.ptr(),
                    ps.x_norm.ptr(),
                    lw.mlp_gate.d.ptr(),
                    ps.a_codes.ptr(),
                    ps.a_scales_kmaj.ptr(),
                    ps.row_scales.ptr(),
                    m,
                    h,
                    lw.mlp_gate.k_pad,
                    self.cfg.post_norm_eps,
                    self.cfg.rms_norm_eps,
                )?;
            } else {
                self.attn.norm_resid_norm(
                    &self.gpu.compute,
                    ps.x_resid.ptr(),
                    ps.sub_out.ptr(),
                    lw.post_attn_norm.ptr(),
                    lw.pre_ffn_norm.ptr(),
                    ps.x_norm.ptr(),
                    0,
                    m,
                    h,
                    self.cfg.post_norm_eps,
                    self.cfg.rms_norm_eps,
                    true,
                )?;
            }

            // 6. SwiGLU FFN
            if is_ref_prefill {
                pk.fwht512_batch(&self.gpu.compute, ps.x_norm.ptr(), [lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(), 0, 0], [ps.x_rot_q.ptr(), ps.x_rot_k.ptr(), 0, 0], m, h, 2, false)?;
                pk.ternary_linear(&self.gpu.compute, ps.x_rot_q.ptr(), &lw.mlp_gate, ps.gate_buf.ptr(), m, false)?;
                pk.ternary_linear(&self.gpu.compute, ps.x_rot_k.ptr(), &lw.mlp_up, ps.up_buf.ptr(), m, false)?;
                pk.swiglu_sep_fwht512(&self.gpu.compute, ps.gate_buf.ptr(), ps.up_buf.ptr(), lw.mlp_down.d.ptr(), ps.x_rot_dn.ptr(), m, f, false)?;
                pk.ternary_linear(&self.gpu.compute, ps.x_rot_dn.ptr(), &lw.mlp_down, ps.sub_out.ptr(), m, false)?;
            } else if is_prefill && ps.use_r2_prefill {
                // Fused gate+up+SwiGLU TMA OMMA.SF (0 up_buf DRAM roundtrip, st_b2_ef preserves L2-hot w_fp4!)
                pk.fwht512_a4_tma(&self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, h, lw.mlp_gate.k_pad)?;
                pk.fwht512_a4_tma(&self.gpu.compute, ps.x_norm.ptr(), lw.mlp_up.d.ptr(), ps.au_codes_ptr(), ps.au_scales_ptr(), ps.au_row_scales_ptr(), m, h, lw.mlp_up.k_pad)?;
                pk.r2_ternary_swiglu_w4a4_omma_prefill(
                    &self.gpu.compute,
                    ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(),
                    ps.au_codes_ptr(), ps.au_scales_ptr(), ps.au_row_scales_ptr(),
                    &lw.mlp_gate, &lw.mlp_up,
                    ps.w_fp4_ws.ptr(), ps.sw_kmaj_ws.ptr(), ps.gate_buf.ptr(), m,
                )?;
                pk.fwht512_a4_tma(&self.gpu.compute, ps.gate_buf.ptr(), lw.mlp_down.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, f, lw.mlp_down.k_pad)?;
                pk.r2_ternary_w4a4_omma_prefill(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.mlp_down, ps.w_fp4_ws.ptr(), ps.sw_kmaj_ws.ptr(), ps.sub_out.ptr(), m, PULI_N_CHUNK_LARGE_K)?;
            } else if is_prefill {
                let (wf, swf, ov_ref) = if let (true, Some(w2), Some(sw2)) =
                    (ps.use_2s_unpack, ps.w_fp4_ws2.as_ref(), ps.sw_kmaj_ws2.as_ref())
                {
                    ([ps.w_fp4_ws.ptr(), w2.ptr()], [ps.sw_kmaj_ws.ptr(), sw2.ptr()], Some((&ps.unpack_stream, &ps.ev_unpack_start, &ps.ev_unpack_done, &ps.ev_gemm_done)))
                } else {
                    ([ps.w_fp4_ws.ptr(), 0], [ps.sw_kmaj_ws.ptr(), 0], None)
                };
                if !mg_fwht_ready {
                    pk.fwht512_a4_tma(&self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, h, lw.mlp_gate.k_pad)?;
                }
                pk.ternary_w4a4_omma_prefill_opt(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.mlp_gate, wf, swf, ov_ref.as_ref(), ps.gate_buf.ptr(), m)?;
                pk.fwht512_a4_tma(&self.gpu.compute, ps.x_norm.ptr(), lw.mlp_up.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, h, lw.mlp_up.k_pad)?;
                pk.ternary_w4a4_omma_prefill_opt(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.mlp_up, wf, swf, ov_ref.as_ref(), ps.up_buf.ptr(), m)?;
                pk.swiglu_sep_fwht512_a4_tma(&self.gpu.compute, ps.gate_buf.ptr(), ps.up_buf.ptr(), lw.mlp_down.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, f, lw.mlp_down.k_pad)?;
                pk.ternary_w4a4_omma_prefill_opt(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.mlp_down, wf, swf, ov_ref.as_ref(), ps.sub_out.ptr(), m)?;
            } else if ps.use_w1_exact && m <= 64 {
                let w1_pdl = false;
                pk.r2_fwht512_gu_i8_xsum(
                    &self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(),
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    m, h, lw.mlp_gate.k_pad, w1_pdl,
                )?;
                if m == 1 {
                    pk.w1_swiglu_m1_dp4a_exact(
                        &self.gpu.compute,
                        ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                        ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                        &lw.mlp_gate, &lw.mlp_up, ps.gate_buf.ptr(), ps.m1_grid_cap, w1_pdl,
                    )?;
                    pk.r2_fwht512_i8_xsum(&self.gpu.compute, ps.gate_buf.ptr(), lw.mlp_down.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), 1, f, lw.mlp_down.k_pad, w1_pdl)?;
                    pk.w1_ternary_m1_dp4a_exact(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.mlp_down, ps.sub_out.ptr(), ps.m1_grid_cap, w1_pdl)?;
                } else {
                    let hp = lw.mlp_gate.k_pad;
                    let mut m0 = 0usize;
                    while m0 < m {
                        let sm = (m - m0).min(16);
                        let xio = (m0 * hp) as u64;
                        let xso = (m0 * (hp >> 6) * 4) as u64;
                        let xmo = (m0 * (hp >> 4) * 2) as u64;
                        let fo = (m0 * f * 2) as u64;
                        if sm == 1 {
                            pk.w1_ternary_m1_dp4a_exact(&self.gpu.compute, ps.xi_buf.ptr() + xio, ps.xs_buf.ptr() + xso, ps.xsum_buf.ptr() + xmo, &lw.mlp_gate, ps.gate_buf.ptr() + fo, ps.m1_grid_cap, w1_pdl)?;
                            pk.w1_ternary_m1_dp4a_exact(&self.gpu.compute, ps.xi_buf2.ptr() + xio, ps.xs_buf2.ptr() + xso, ps.xsum_buf2.ptr() + xmo, &lw.mlp_up, ps.up_buf.ptr() + fo, ps.m1_grid_cap, w1_pdl)?;
                        } else {
                            pk.w1_ternary_m16_imma(&self.gpu.compute, ps.xi_buf.ptr() + xio, ps.xs_buf.ptr() + xso, &lw.mlp_gate, ps.a_codes.ptr(), ps.a_codes.len(), ps.w1_sk_counters.ptr(), ps.gate_buf.ptr() + fo, sm, w1_pdl)?;
                            pk.w1_ternary_m16_imma(&self.gpu.compute, ps.xi_buf2.ptr() + xio, ps.xs_buf2.ptr() + xso, &lw.mlp_up, ps.a_codes.ptr(), ps.a_codes.len(), ps.w1_sk_counters.ptr(), ps.up_buf.ptr() + fo, sm, w1_pdl)?;
                        }
                        m0 += 16;
                    }
                    pk.r2_swiglu_sep_fwht512_i8_xsum(&self.gpu.compute, ps.gate_buf.ptr(), ps.up_buf.ptr(), lw.mlp_down.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), m, f, lw.mlp_down.k_pad, w1_pdl)?;
                    let fp = lw.mlp_down.k_pad;
                    let mut m0 = 0usize;
                    while m0 < m {
                        let sm = (m - m0).min(16);
                        let xio = (m0 * fp) as u64;
                        let xso = (m0 * (fp >> 6) * 4) as u64;
                        let xmo = (m0 * (fp >> 4) * 2) as u64;
                        let xo = (m0 * h * 2) as u64;
                        if sm == 1 {
                            pk.w1_ternary_m1_dp4a_exact(&self.gpu.compute, ps.xi_buf.ptr() + xio, ps.xs_buf.ptr() + xso, ps.xsum_buf.ptr() + xmo, &lw.mlp_down, ps.sub_out.ptr() + xo, ps.m1_grid_cap, w1_pdl)?;
                        } else {
                            pk.w1_ternary_m16_imma(&self.gpu.compute, ps.xi_buf.ptr() + xio, ps.xs_buf.ptr() + xso, &lw.mlp_down, ps.a_codes.ptr(), ps.a_codes.len(), ps.w1_sk_counters.ptr(), ps.sub_out.ptr() + xo, sm, w1_pdl)?;
                        }
                        m0 += 16;
                    }
                }
            } else if m == 1 && (ps.r6_mode == 5 || ps.r6_mode == 6) {
                pk.r2_fwht512_gu_i8_xsum(
                    &self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(),
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    1, h, lw.mlp_gate.k_pad, use_pdl,
                )?;
                pk.r6_swiglu_m1_v4_ku2(
                    &self.gpu.compute,
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    &lw.mlp_gate, &lw.mlp_up, ps.gate_buf.ptr(), ps.m1_grid_cap, use_pdl,
                )?;
                pk.r2_fwht512_i8_xsum(&self.gpu.compute, ps.gate_buf.ptr(), lw.mlp_down.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), 1, f, lw.mlp_down.k_pad, use_pdl)?;
                pk.r6_ternary_m1_v4_ku2(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.mlp_down, ps.sub_out.ptr(), ps.m1_grid_cap, use_pdl)?;
            } else if m <= 64 && ps.r6_mode != 0 {
                let two_term = matches!(ps.r6_mode, 2 | 4 | 6);
                let w2 = matches!(ps.r6_mode, 3 | 4);
                let mut m0 = 0usize;
                while m0 < m {
                    let sm = (m - m0).min(16);
                    let xo = (m0 * h * 2) as u64;
                    let fo = (m0 * f * 2) as u64;
                    pk.r6_fwht512_a4(&self.gpu.compute, ps.x_norm.ptr() + xo, lw.mlp_gate.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), sm, h, lw.mlp_gate.k_pad, two_term, use_pdl)?;
                    if ps.use_r7_decode {
                        pk.r7_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.mlp_gate, ps.gate_buf.ptr() + fo, sm, two_term, true, use_pdl)?;
                    } else {
                        pk.r6_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.mlp_gate, ps.gate_buf.ptr() + fo, sm, two_term, w2, use_pdl)?;
                    }
                    pk.r6_fwht512_a4(&self.gpu.compute, ps.x_norm.ptr() + xo, lw.mlp_up.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), sm, h, lw.mlp_up.k_pad, two_term, use_pdl)?;
                    if ps.use_r7_decode {
                        pk.r7_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.mlp_up, ps.up_buf.ptr() + fo, sm, two_term, true, use_pdl)?;
                    } else {
                        pk.r6_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.mlp_up, ps.up_buf.ptr() + fo, sm, two_term, w2, use_pdl)?;
                    }
                    pk.r6_swiglu_sep_fwht512_a4(&self.gpu.compute, ps.gate_buf.ptr() + fo, ps.up_buf.ptr() + fo, lw.mlp_down.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), sm, f, lw.mlp_down.k_pad, two_term, use_pdl)?;
                    if ps.use_r7_decode {
                        pk.r7_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.mlp_down, ps.sub_out.ptr() + xo, sm, two_term, false, use_pdl)?;
                    } else {
                        pk.r6_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.mlp_down, ps.sub_out.ptr() + xo, sm, two_term, w2, use_pdl)?;
                    }
                    m0 += 16;
                }
            } else if m == 1 && (ps.r5_mode == 3 || ps.r5_mode == 4) {
                pk.r2_fwht512_gu_i8_xsum(
                    &self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(),
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    1, h, lw.mlp_gate.k_pad, use_pdl,
                )?;
                pk.r5_swiglu_m1_v4(
                    &self.gpu.compute,
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    &lw.mlp_gate, &lw.mlp_up, ps.gate_buf.ptr(), ps.m1_grid_cap, use_pdl,
                )?;
                pk.r2_fwht512_i8_xsum(&self.gpu.compute, ps.gate_buf.ptr(), lw.mlp_down.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), 1, f, lw.mlp_down.k_pad, use_pdl)?;
                pk.r5_ternary_m1_v4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.mlp_down, ps.sub_out.ptr(), ps.m1_grid_cap, use_pdl)?;
            } else if m <= 16 && ps.r5_mode != 0 {
                let two_term = ps.r5_mode == 2 || ps.r5_mode == 4;
                pk.r5_fwht512_a4_2t(&self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), m, h, lw.mlp_gate.k_pad, use_pdl)?;
                pk.r5_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.mlp_gate, ps.gate_buf.ptr(), m, two_term, use_pdl)?;
                pk.r5_fwht512_a4_2t(&self.gpu.compute, ps.x_norm.ptr(), lw.mlp_up.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), m, h, lw.mlp_up.k_pad, use_pdl)?;
                pk.r5_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.mlp_up, ps.up_buf.ptr(), m, two_term, use_pdl)?;
                pk.r5_swiglu_sep_fwht512_a4_2t(&self.gpu.compute, ps.gate_buf.ptr(), ps.up_buf.ptr(), lw.mlp_down.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), m, f, lw.mlp_down.k_pad, use_pdl)?;
                pk.r5_ternary_m1_16_omma(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.a_lo_codes_ptr(), ps.sa_lo_scales_ptr(), ps.row_scales.ptr(), &lw.mlp_down, ps.sub_out.ptr(), m, two_term, use_pdl)?;
            } else if m == 1 && ps.use_r4_decode {
                pk.fwht512_gu_i8(&self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), 1, h, lw.mlp_gate.k_pad, use_pdl)?;
                pk.r4_swiglu_m1_persist(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), &lw.mlp_gate, &lw.mlp_up, ps.gate_buf.ptr(), ps.m1_grid_cap, use_pdl)?;
                pk.fwht512_i8(&self.gpu.compute, ps.gate_buf.ptr(), lw.mlp_down.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), 1, f, lw.mlp_down.k_pad, use_pdl)?;
                pk.r4_ternary_m1_persist(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.mlp_down, ps.sub_out.ptr(), ps.m1_grid_cap, use_pdl)?;
            } else if m <= 16 && ps.use_r4_decode {
                pk.fwht512_gu_i8(&self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), m, h, lw.mlp_gate.k_pad, use_pdl)?;
                pk.r4_ternary_m2_16_imma_cp(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.mlp_gate, ps.gate_buf.ptr(), m, use_pdl)?;
                pk.r4_ternary_m2_16_imma_cp(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), &lw.mlp_up, ps.up_buf.ptr(), m, use_pdl)?;
                pk.swiglu_sep_fwht512_i8(&self.gpu.compute, ps.gate_buf.ptr(), ps.up_buf.ptr(), lw.mlp_down.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), m, f, lw.mlp_down.k_pad, use_pdl)?;
                pk.r4_ternary_m2_16_imma_cp(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.mlp_down, ps.sub_out.ptr(), m, use_pdl)?;
            } else if m == 1 && ps.use_r3_decode {
                pk.r2_fwht512_gu_i8_xsum(
                    &self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(),
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    1, h, lw.mlp_gate.k_pad, use_pdl,
                )?;
                pk.r3_swiglu_m1_dp4a_safe(
                    &self.gpu.compute,
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    &lw.mlp_gate, &lw.mlp_up, ps.gate_buf.ptr(), use_pdl,
                )?;
                pk.r2_fwht512_i8_xsum(&self.gpu.compute, ps.gate_buf.ptr(), lw.mlp_down.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), 1, f, lw.mlp_down.k_pad, use_pdl)?;
                pk.r3_ternary_m1_dp4a_safe(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.mlp_down, ps.sub_out.ptr(), use_pdl)?;
            } else if m <= 16 && ps.use_r3_decode {
                pk.r2_fwht512_gu_i8_xsum(
                    &self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(),
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    m, h, lw.mlp_gate.k_pad, use_pdl,
                )?;
                pk.r3_ternary_m2_16_imma_fast(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.mlp_gate, ps.gate_buf.ptr(), m, use_pdl)?;
                pk.r3_ternary_m2_16_imma_fast(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(), &lw.mlp_up, ps.up_buf.ptr(), m, use_pdl)?;
                pk.r2_swiglu_sep_fwht512_i8_xsum(&self.gpu.compute, ps.gate_buf.ptr(), ps.up_buf.ptr(), lw.mlp_down.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), m, f, lw.mlp_down.k_pad, use_pdl)?;
                pk.r3_ternary_m2_16_imma_fast(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), &lw.mlp_down, ps.sub_out.ptr(), m, use_pdl)?;
            } else if m == 1 && ps.use_r2_decode {
                pk.r2_swiglu_m1_stream(&self.gpu.compute, ps.x_norm.ptr(), &lw.mlp_gate, &lw.mlp_up, ps.gate_buf.ptr(), use_pdl)?;
                pk.r2_ternary_m1_stream(&self.gpu.compute, ps.gate_buf.ptr(), &lw.mlp_down, ps.sub_out.ptr(), ps.use_ws512_m1, use_pdl)?;
            } else if ps.use_r2_decode {
                pk.r2_fwht512_gu_i8_xsum(
                    &self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(),
                    ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(),
                    ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(),
                    m, h, lw.mlp_gate.k_pad, use_pdl,
                )?;
                pk.r2_ternary_imma_g8_sk4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), ps.w_fp4_ws.ptr(), &lw.mlp_gate, ps.gate_buf.ptr(), m, use_pdl)?;
                pk.r2_ternary_imma_g8_sk4(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.xsum_buf2.ptr(), ps.w_fp4_ws.ptr(), &lw.mlp_up, ps.up_buf.ptr(), m, use_pdl)?;
                pk.r2_swiglu_sep_fwht512_i8_xsum(&self.gpu.compute, ps.gate_buf.ptr(), ps.up_buf.ptr(), lw.mlp_down.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), m, f, lw.mlp_down.k_pad, use_pdl)?;
                pk.r2_ternary_imma_g8_sk4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xsum_buf.ptr(), ps.w_fp4_ws.ptr(), &lw.mlp_down, ps.sub_out.ptr(), m, use_pdl)?;
            } else if m == 1 {
                pk.fwht512_gu_i8(&self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), 1, h, lw.mlp_gate.k_pad, use_pdl)?;
                pk.ternary_swiglu_m1_dp4a_g8_prequant(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), &lw.mlp_gate, &lw.mlp_up, ps.gate_buf.ptr(), use_pdl)?;
                pk.fwht512_i8(&self.gpu.compute, ps.gate_buf.ptr(), lw.mlp_down.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), 1, f, lw.mlp_down.k_pad, use_pdl)?;
                pk.ternary_mat_dp4a_g8(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.mlp_down, ps.sub_out.ptr(), 1, use_pdl)?;
            } else {
                pk.fwht512_gu_i8(&self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), m, h, lw.mlp_gate.k_pad, use_pdl)?;
                pk.ternary_mat_imma_g8_sk4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.w_fp4_ws.ptr(), &lw.mlp_gate, ps.gate_buf.ptr(), m, use_pdl)?;
                pk.ternary_mat_imma_g8_sk4(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.w_fp4_ws.ptr(), &lw.mlp_up, ps.up_buf.ptr(), m, use_pdl)?;
                pk.swiglu_sep_fwht512_i8(&self.gpu.compute, ps.gate_buf.ptr(), ps.up_buf.ptr(), lw.mlp_down.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), m, f, lw.mlp_down.k_pad, use_pdl)?;
                pk.ternary_mat_imma_g8_sk4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.w_fp4_ws.ptr(), &lw.mlp_down, ps.sub_out.ptr(), m, use_pdl)?;
            }

            // 7. Post-FFN norm + residual + next layer Pre-Attn norm (or final_norm)
            let tap_ptr = if capture_taps {
                if let Some(ti) = PULI_TAP_LAYERS.iter().position(|&id| id == l) {
                    if let Some(df) = &self.dflash {
                        if !is_prefill && tap_stride_full == 0 {
                            df.pending_taps.ptr() + (ti * m * h * 2) as u64
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                } else {
                    0
                }
            } else {
                0
            };

            let next_is_last = l + 1 == self.cfg.num_layers;
            let next_w = if next_is_last {
                pw.final_norm.ptr()
            } else {
                pw.layers[l + 1].in_norm.ptr()
            };
            if fuse_nrn_fwht && !next_is_last && h.is_multiple_of(512) {
                pk.norm_resid_norm_fwht512_a4_tma(
                    &self.gpu.compute,
                    ps.x_resid.ptr(),
                    ps.sub_out.ptr(),
                    lw.post_ffn_norm.ptr(),
                    next_w,
                    ps.x_norm.ptr(),
                    pw.layers[l + 1].q_proj.d.ptr(),
                    ps.a_codes.ptr(),
                    ps.a_scales_kmaj.ptr(),
                    ps.row_scales.ptr(),
                    m,
                    h,
                    pw.layers[l + 1].q_proj.k_pad,
                    self.cfg.post_norm_eps,
                    self.cfg.rms_norm_eps,
                )?;
                q_fwht_ready = true;
            } else {
                self.attn.norm_resid_norm(
                    &self.gpu.compute,
                    ps.x_resid.ptr(),
                    ps.sub_out.ptr(),
                    lw.post_ffn_norm.ptr(),
                    next_w,
                    ps.x_norm.ptr(),
                    tap_ptr,
                    m,
                    h,
                    self.cfg.post_norm_eps,
                    self.cfg.rms_norm_eps,
                    !next_is_last,
                )?;
            }

            if capture_taps && tap_stride_full > 0 {
                if let (Some(ti), Some(df)) = (PULI_TAP_LAYERS.iter().position(|&id| id == l), &self.dflash) {
                    let dst = df.prefill_taps.ptr() + ((ti * tap_stride_full + tap_copy_off) * h * 2) as u64;
                    self.gpu.d2d(dst, ps.x_resid.ptr(), m * h * 2, &self.gpu.compute)?;
                }
            }
        }

        // 8. lm_head (unified bit-exact M=1..16 r2_q4_lmhead_m1_16 + 4x L2-slice replicated x for M=1!)
        let (x_src, lm_m) = if capture_all_logits {
            (ps.x_norm.ptr(), m)
        } else {
            (ps.x_norm.ptr() + ((m - 1) * h * 2) as u64, 1usize)
        };
        if ps.use_w1_exact && !is_ref_prefill {
            let w1_pdl = false;
            pk.fwht512(&self.gpu.compute, x_src, pw.lm_head_d.ptr(), ps.x_rot_q.ptr(), lm_m, h, w1_pdl)?;
            let mut m0 = 0usize;
            while m0 < lm_m {
                let sm = (lm_m - m0).min(16);
                pk.w1_q4_lmhead_v8(
                    &self.gpu.compute,
                    ps.x_rot_q.ptr() + (m0 * h * 2) as u64,
                    pw.lm_head_q.ptr(),
                    pw.lm_head_s.ptr(),
                    ps.logits_f32.ptr() + (m0 * self.cfg.vocab_size * 4) as u64,
                    sm,
                    self.cfg.vocab_size,
                    h,
                    self.cfg.output_multiplier,
                    self.cfg.final_logit_softcapping,
                    2,
                    w1_pdl,
                )?;
                m0 += 16;
            }
        } else if ps.r6_mode != 0 && !is_ref_prefill && lm_m <= 16 {
            pk.fwht512(&self.gpu.compute, x_src, pw.lm_head_d.ptr(), ps.x_rot_q.ptr(), lm_m, h, use_pdl)?;
            if lm_m == 1 && !ps.r6_exact_kvlm {
                pk.r3_q4_m1_16_fast(
                    &self.gpu.compute, ps.x_rot_q.ptr(), pw.lm_head_q.ptr(), pw.lm_head_s.ptr(),
                    ps.logits_f32.ptr(), 1, self.cfg.vocab_size, h,
                    self.cfg.output_multiplier, self.cfg.final_logit_softcapping, 2, use_pdl,
                )?;
            } else if ps.use_r7_decode {
                pk.r7_q4_lmhead_ef_w8(
                    &self.gpu.compute, ps.x_rot_q.ptr(), pw.lm_head_q.ptr(), pw.lm_head_s.ptr(),
                    ps.logits_f32.ptr(), lm_m, self.cfg.vocab_size, h,
                    self.cfg.output_multiplier, self.cfg.final_logit_softcapping, 2, use_pdl,
                )?;
            } else {
                pk.r6_q4_lmhead_ef(
                    &self.gpu.compute, ps.x_rot_q.ptr(), pw.lm_head_q.ptr(), pw.lm_head_s.ptr(),
                    ps.logits_f32.ptr(), lm_m, self.cfg.vocab_size, h,
                    self.cfg.output_multiplier, self.cfg.final_logit_softcapping, 2, use_pdl,
                )?;
            }
        } else if ps.r5_mode != 0 && !is_ref_prefill && lm_m <= 16 {
            pk.fwht512(&self.gpu.compute, x_src, pw.lm_head_d.ptr(), ps.x_rot_q.ptr(), lm_m, h, use_pdl)?;
            if lm_m == 1 {
                pk.r3_q4_m1_16_fast(
                    &self.gpu.compute, ps.x_rot_q.ptr(), pw.lm_head_q.ptr(), pw.lm_head_s.ptr(),
                    ps.logits_f32.ptr(), 1, self.cfg.vocab_size, h,
                    self.cfg.output_multiplier, self.cfg.final_logit_softcapping, 2, use_pdl,
                )?;
            } else {
                pk.q4_linear(
                    &self.gpu.compute, ps.x_rot_q.ptr(), pw.lm_head_q.ptr(), pw.lm_head_s.ptr(),
                    ps.logits_f32.ptr(), lm_m, self.cfg.vocab_size, h,
                    self.cfg.output_multiplier, self.cfg.final_logit_softcapping, 2, use_pdl,
                )?;
            }
        } else if ps.use_r4_decode && !is_ref_prefill && lm_m <= 16 {
            pk.fwht512(&self.gpu.compute, x_src, pw.lm_head_d.ptr(), ps.x_rot_q.ptr(), lm_m, h, use_pdl)?;
            pk.r4_q4_m1_16_mma(
                &self.gpu.compute, ps.x_rot_q.ptr(), pw.lm_head_q.ptr(), pw.lm_head_s.ptr(),
                ps.logits_f32.ptr(), lm_m, self.cfg.vocab_size, h,
                self.cfg.output_multiplier, self.cfg.final_logit_softcapping, 2, use_pdl,
            )?;
        } else if ps.use_r3_decode && !is_ref_prefill && lm_m <= 16 {
            pk.fwht512(&self.gpu.compute, x_src, pw.lm_head_d.ptr(), ps.x_rot_q.ptr(), lm_m, h, use_pdl)?;
            pk.r3_q4_m1_16_fast(
                &self.gpu.compute, ps.x_rot_q.ptr(), pw.lm_head_q.ptr(), pw.lm_head_s.ptr(),
                ps.logits_f32.ptr(), lm_m, self.cfg.vocab_size, h,
                self.cfg.output_multiplier, self.cfg.final_logit_softcapping, 2, use_pdl,
            )?;
        } else if ps.use_r2_decode && !is_ref_prefill {
            if lm_m == 1 {
                pk.r2_fwht512_rep4(&self.gpu.compute, x_src, pw.lm_head_d.ptr(), ps.x_rot_q.ptr(), h, use_pdl)?;
            } else {
                pk.fwht512(&self.gpu.compute, x_src, pw.lm_head_d.ptr(), ps.x_rot_q.ptr(), lm_m, h, use_pdl)?;
            }
            pk.r2_q4_linear(
                &self.gpu.compute, ps.x_rot_q.ptr(), pw.lm_head_q.ptr(), pw.lm_head_s.ptr(),
                ps.logits_f32.ptr(), lm_m, self.cfg.vocab_size, h,
                self.cfg.output_multiplier, self.cfg.final_logit_softcapping, 2, use_pdl,
            )?;
        } else {
            pk.fwht512(&self.gpu.compute, x_src, pw.lm_head_d.ptr(), ps.x_rot_q.ptr(), lm_m, h, use_pdl)?;
            pk.q4_linear(
                &self.gpu.compute, ps.x_rot_q.ptr(), pw.lm_head_q.ptr(), pw.lm_head_s.ptr(),
                ps.logits_f32.ptr(), lm_m, self.cfg.vocab_size, h,
                self.cfg.output_multiplier, self.cfg.final_logit_softcapping, 2, use_pdl,
            )?;
        }
        Ok(())
    }

    pub(crate) fn forward_puli_embed(&self, tokens: &[u32]) -> EResult<Vec<u16>> {
        let ps = self.puli.as_ref().expect("puli enabled");
        let h = self.cfg.hidden_size;
        let mut emb_bf16 = vec![0u16; tokens.len() * h];
        embed_rows_puli_cpu_bf16(
            tokens,
            &ps.weights.emb_q,
            &ps.weights.emb_s,
            &ps.weights.emb_d,
            h,
            true,
            self.cfg.rms_norm_eps,
            &mut emb_bf16,
        );
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb_bf16.as_ptr() as *const u8, emb_bf16.len() * 2)
        };
        self.gpu.h2d(ps.x_resid.ptr(), emb_bytes, &self.gpu.compute)?;
        Ok(emb_bf16)
    }

    /// Execute `tokens` (`1 <= tokens.len() <= MAX_VERIFY_COLS`) using a captured 52-layer
    /// CUDA Graph for `M = 1` (and `M = 16` DFlash2 verify!) with zero PCIe streaming!
    pub(crate) fn forward_puli_decode_or_verify(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        capture_all_logits: bool,
        capture_taps: bool,
    ) -> EResult<()> {
        let m = tokens.len();
        assert!((1..=MAX_VERIFY_COLS).contains(&m));
        self.forward_puli_embed(tokens)?;

        let max_end = start_pos + m;
        let split_len = max_end.div_ceil(GQA_DECODE_SPLITS).next_power_of_two().max(64);
        let num_splits = max_end.div_ceil(split_len).clamp(1, GQA_DECODE_SPLITS);
        self.upload_puli_graph_params(PuliGraphParams {
            start_pos: start_pos as i32,
            ring_cap: SWA_RING_CAP as i32,
            num_splits: num_splits as i32,
            split_len: split_len as i32,
        })?;

        let use_graph = (m == 1 && !capture_taps) || (m == 16 && capture_taps && capture_all_logits);
        if use_graph {
            let key = (m, capture_taps);
            let has = self.puli.as_ref().unwrap().decode_graphs.contains_key(&key);
            if !has {
                self.gpu.compute.synchronize()?;
                self.gpu.compute.begin_capture(CaptureMode::ThreadLocal)?;
                let res = self.record_puli_forward_body(
                    m,
                    start_pos,
                    capture_all_logits,
                    capture_taps,
                    0,
                    0,
                    true,
                );
                let graph = self.gpu.compute.end_capture()?;
                res?;
                let exec = graph.instantiate()?;
                exec.upload(&self.gpu.compute)?;
                self.gpu.compute.synchronize()?;
                self.puli.as_mut().unwrap().decode_graphs.insert(key, exec);
            }
            self.puli.as_ref().unwrap().decode_graphs[&key].launch(&self.gpu.compute)?;
        } else {
            self.record_puli_forward_body(
                m,
                start_pos,
                capture_all_logits,
                capture_taps,
                0,
                0,
                true,
            )?;
        }
        Ok(())
    }

    pub(crate) fn prefill_puli_tokens(&mut self, prompt_ids: &[u32]) -> EResult<usize> {
        let n = prompt_ids.len();
        if n == 0 {
            return Ok(0);
        }
        let use_df = self.dflash.is_some();
        let tap_glob = n.saturating_sub(2048);
        let tap_stride = n - tap_glob;
        let max_chunk = self.puli.as_ref().unwrap().max_chunk;
        let mut off = 0usize;
        while off < n {
            let m = (n - off).min(max_chunk);
            self.forward_puli_embed(&prompt_ids[off..off + m])?;
            let max_end = off + m;
            let split_len = max_end.div_ceil(GQA_DECODE_SPLITS).next_power_of_two().max(64);
            let num_splits = max_end.div_ceil(split_len).clamp(1, GQA_DECODE_SPLITS);
            self.upload_puli_graph_params(PuliGraphParams {
                start_pos: off as i32,
                ring_cap: SWA_RING_CAP as i32,
                num_splits: num_splits as i32,
                split_len: split_len as i32,
            })?;
            let copy_off = off.saturating_sub(tap_glob);
            self.record_puli_forward_body(
                m,
                off,
                false,
                use_df && off >= tap_glob,
                if use_df && off >= tap_glob { tap_stride } else { 0 },
                copy_off,
                m <= MAX_VERIFY_COLS,
            )?;
            off += m;
        }
        if use_df && tap_stride > 0 {
            let tap_ptr = self.dflash.as_ref().unwrap().prefill_taps.ptr();
            self.materialize_dflash2_context(tap_ptr, tap_stride, tap_stride, tap_glob)?;
        }
        self.gpu.compute.synchronize()?;
        self.pos = n;
        Ok(n)
    }

    pub(crate) fn debug_parity_forward_puli(
        &mut self,
        tokens: &[u32],
    ) -> EResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        assert!((1..=PULI_PREFILL_CHUNK).contains(&m));

        let emb_bf16 = self.forward_puli_embed(tokens)?;
        let embed_last: Vec<f32> = emb_bf16[(m - 1) * h..m * h]
            .iter()
            .map(|&b| f32::from_bits((b as u32) << 16))
            .collect();

        let split_len = m.div_ceil(GQA_DECODE_SPLITS).next_power_of_two().max(64);
        let num_splits = m.div_ceil(split_len).clamp(1, GQA_DECODE_SPLITS);
        self.upload_puli_graph_params(PuliGraphParams {
            start_pos: 0,
            ring_cap: SWA_RING_CAP as i32,
            num_splits: num_splits as i32,
            split_len: split_len as i32,
        })?;
        {
            let ps = self.puli.as_ref().unwrap();
            let pk = &ps.kernels;
            let lw = &ps.weights.layers[0];
            let dk = match &lw.k_proj {
                KvProjDev::Q4 { d, .. } | KvProjDev::I8 { d, .. } => d.ptr(),
            };
            let dv = match &lw.v_proj {
                KvProjDev::Q4 { d, .. } | KvProjDev::I8 { d, .. } => d.ptr(),
            };
            self.attn.rms_norm(
                &self.gpu.compute, ps.x_resid.ptr(), lw.in_norm.ptr(), ps.x_norm.ptr(),
                m, h, self.cfg.rms_norm_eps, true,
            )?;
            pk.fwht512_batch(
                &self.gpu.compute, ps.x_norm.ptr(),
                [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                [ps.x_rot_q.ptr(), ps.x_rot_k.ptr(), ps.x_rot_v_ptr(), ps.x_rot_g_ptr()],
                m, h, 4, false,
            )?;
            pk.ternary_linear(&self.gpu.compute, ps.x_rot_q.ptr(), &lw.q_proj, ps.q_buf_ptr(), m, false)?;
            pk.ternary_linear(&self.gpu.compute, ps.x_rot_g_ptr(), &lw.gate_proj, ps.g_buf_ptr(), m, false)?;
            if let KvProjDev::Q4 { q, s, .. } = &lw.k_proj {
                pk.q4_linear(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, false)?;
            }
            if let KvProjDev::Q4 { q, s, .. } = &lw.v_proj {
                pk.q4_linear(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, false)?;
            }
            let (k_fp8_p, v_fp8_p, k_sc_p, v_sc_p) = ps.kv_fp8.layer_ptrs(0, true);
            pk.r2_qk_prep_kv_store_fp8_graph(
                &self.gpu.compute, ps.q_buf_ptr(), ps.k_buf_ptr(), ps.v_buf_ptr(), ps.q_prep_ptr(),
                k_fp8_p, v_fp8_p, k_sc_p, v_sc_p, ps.graph_params.ptr(),
                m, self.cfg.num_q_heads, self.cfg.num_kv_heads,
                self.cfg.qk_scale_factor, self.cfg.rms_norm_eps, self.cfg.rope_theta[0], true,
            )?;
            pk.r2_gqa_split_merge_gate_fp8_graph(
                &self.gpu.compute, ps.q_prep_ptr(), k_fp8_p, v_fp8_p, k_sc_p, v_sc_p,
                ps.part_out.ptr(), ps.part_m.ptr(), ps.part_l.ptr(), ps.gqa_counters.ptr(),
                ps.g_buf_ptr(), ps.attn_out_ptr(), ps.graph_params.ptr(),
                m, self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.sliding_window, true, GQA_DECODE_SPLITS,
            )?;
            pk.fwht512(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.x_rot_o_ptr(), m, q_dim, false)?;
            pk.ternary_linear(&self.gpu.compute, ps.x_rot_o_ptr(), &lw.o_proj, ps.sub_out.ptr(), m, false)?;
            self.attn.norm_resid_norm(
                &self.gpu.compute, ps.x_resid.ptr(), ps.sub_out.ptr(), lw.post_attn_norm.ptr(),
                lw.pre_ffn_norm.ptr(), ps.x_norm.ptr(), 0, m, h,
                self.cfg.post_norm_eps, self.cfg.rms_norm_eps, true,
            )?;
            pk.fwht512_batch(
                &self.gpu.compute, ps.x_norm.ptr(),
                [lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(), 0, 0],
                [ps.x_rot_q.ptr(), ps.x_rot_k.ptr(), 0, 0],
                m, h, 2, false,
            )?;
            let f = self.cfg.intermediate_size;
            pk.ternary_linear(&self.gpu.compute, ps.x_rot_q.ptr(), &lw.mlp_gate, ps.gate_buf.ptr(), m, false)?;
            pk.ternary_linear(&self.gpu.compute, ps.x_rot_k.ptr(), &lw.mlp_up, ps.up_buf.ptr(), m, false)?;
            pk.swiglu_sep_fwht512(&self.gpu.compute, ps.gate_buf.ptr(), ps.up_buf.ptr(), lw.mlp_down.d.ptr(), ps.x_rot_dn.ptr(), m, f, false)?;
            pk.ternary_linear(&self.gpu.compute, ps.x_rot_dn.ptr(), &lw.mlp_down, ps.sub_out.ptr(), m, false)?;
            self.attn.norm_resid_norm(
                &self.gpu.compute, ps.x_resid.ptr(), ps.sub_out.ptr(), lw.post_ffn_norm.ptr(),
                ps.weights.final_norm.ptr(), ps.x_norm.ptr(), 0, m, h,
                self.cfg.post_norm_eps, self.cfg.rms_norm_eps, false,
            )?;
        }
        let mut l0_bf16 = vec![0u16; h];
        let l0_bytes = unsafe {
            std::slice::from_raw_parts_mut(l0_bf16.as_mut_ptr() as *mut u8, h * 2)
        };
        let ps = self.puli.as_ref().unwrap();
        self.gpu.d2h(
            l0_bytes,
            ps.x_resid.ptr() + ((m - 1) * h * 2) as u64,
            &self.gpu.compute,
        )?;
        self.gpu.compute.synchronize()?;
        let layer0_last: Vec<f32> = l0_bf16
            .iter()
            .map(|&b| f32::from_bits((b as u32) << 16))
            .collect();

        let logits = self.prefill_logits_puli(tokens)?;
        Ok((embed_last, layer0_last, logits))
    }

    pub(crate) fn prefill_logits_puli(&mut self, tokens: &[u32]) -> EResult<Vec<f32>> {
        self.prefill_puli_tokens(tokens)?;
        self.read_logits_rows(1)
    }
}
