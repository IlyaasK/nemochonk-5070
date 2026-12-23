//! `MuseRunner` execution path for `LoyalAI/Loyal-Puli-30B` (`glimmer-ternary-v2`).
//!
//! 100% VRAM-resident on RTX 5070 (`6.480 GB` target + `1.742 GiB` DFlash2):
//! - `M = 1` decode: full 52-layer VRAM CUDA Graph + PDL + fused `fwht512_*_i8` + `w16` interleaved `DP4A-G8`
//! - `M = 2..63` verify: fused `fwht512_*_i8` + `Split-K=4` `IMMA-G8` (`cos=0.999980`) + `Split-K=8` Q4/I8 KV
//! - `M >= 64` prefill: fused `fwht512_a4_tma` / `swiglu_sep_fwht512_a4_tma` + `TMA OMMA.SF` + `286 TF` FP8 FA2!

use crate::puli::{embed_rows_puli_cpu_bf16, KvProjDev, PuliGraphParams};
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
        let pin = self.puli.as_ref().unwrap().graph_params_pin.as_slice();
        let _ = pin;
        // Write through raw pointer since PinnedBuf is owned behind `self`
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

    /// Record the full 52-layer Puli forward pass for `m <= PULI_PREFILL_CHUNK` tokens onto `self.gpu.compute`.
    /// When `use_graph_params` is true (decode/verify), all attention kernels read `start_pos`,
    /// `num_splits`, and `split_len` from `ps.graph_params`, allowing 1-launch CUDA Graph replay!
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

        for l in 0..self.cfg.num_layers {
            let lw = &pw.layers[l];
            let is_swa = self.cfg.is_sliding[l];
            let k_idx = self.kv.slot_idx[l];
            let (kc_ptr, vc_ptr, win, rcap) = if is_swa {
                (
                    self.kv.swa_k[k_idx].ptr(),
                    self.kv.swa_v[k_idx].ptr(),
                    self.cfg.sliding_window,
                    SWA_RING_CAP,
                )
            } else {
                (
                    self.kv.full_k[k_idx].ptr(),
                    self.kv.full_v[k_idx].ptr(),
                    0usize,
                    0usize,
                )
            };

            let dk = match &lw.k_proj {
                KvProjDev::Q4 { d, .. } | KvProjDev::I8 { d, .. } => d.ptr(),
            };
            let dv = match &lw.v_proj {
                KvProjDev::Q4 { d, .. } | KvProjDev::I8 { d, .. } => d.ptr(),
            };

            // 1. Batch FWHT-512 for q/k/v/gate + 2. Q, K, V, Gate projections
            if is_prefill {
                // Fuse FWHT-512 + TMA FP4 quant for q & gate (0 x_rot_q/g DRAM roundtrip!)
                pk.fwht512_a4_tma(&self.gpu.compute, ps.x_norm.ptr(), lw.q_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, h, lw.q_proj.k_pad)?;
                pk.ternary_w4a4_omma_prefill(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.q_proj, ps.w_fp4_ws.ptr(), ps.sw_kmaj_ws.ptr(), 0, ps.q_buf_ptr(), m)?;
                pk.fwht512_a4_tma(&self.gpu.compute, ps.x_norm.ptr(), lw.gate_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, h, lw.gate_proj.k_pad)?;
                pk.ternary_w4a4_omma_prefill(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.gate_proj, ps.w_fp4_ws.ptr(), ps.sw_kmaj_ws.ptr(), 0, ps.g_buf_ptr(), m)?;
                pk.fwht512_batch(&self.gpu.compute, ps.x_norm.ptr(), [dk, dv, 0, 0], [ps.x_rot_k.ptr(), ps.x_rot_v_ptr(), 0, 0], m, h, 2, use_pdl)?;
            } else {
                // Fused FWHT-512 -> INT8 g64 directly for Q & Gate (-2 launches/layer!)
                pk.fwht512_qkvg_i8(
                    &self.gpu.compute,
                    ps.x_norm.ptr(),
                    [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                    ps.xi_buf.ptr(),
                    ps.xs_buf.ptr(),
                    ps.x_rot_k.ptr(),
                    ps.x_rot_v_ptr(),
                    ps.xi_buf2.ptr(),
                    ps.xs_buf2.ptr(),
                    m,
                    h,
                    lw.q_proj.k_pad,
                    use_pdl,
                )?;
                if is_mma_verify {
                    pk.ternary_mat_imma_g8_sk4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.w_fp4_ws.ptr(), &lw.q_proj, ps.q_buf_ptr(), m, use_pdl)?;
                    pk.ternary_mat_imma_g8_sk4(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.w_fp4_ws.ptr(), &lw.gate_proj, ps.g_buf_ptr(), m, use_pdl)?;
                } else {
                    pk.ternary_mat_dp4a_g8(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.q_proj, ps.q_buf_ptr(), m, use_pdl)?;
                    pk.ternary_mat_dp4a_g8(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), &lw.gate_proj, ps.g_buf_ptr(), m, use_pdl)?;
                }
            }

            match &lw.k_proj {
                KvProjDev::Q4 { q, s, .. } => {
                    pk.q4_linear(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?;
                }
                KvProjDev::I8 { w, s, .. } => {
                    pk.i8_linear(&self.gpu.compute, ps.x_rot_k.ptr(), w.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, use_pdl)?;
                }
            }
            match &lw.v_proj {
                KvProjDev::Q4 { q, s, .. } => {
                    pk.q4_linear(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, use_pdl)?;
                }
                KvProjDev::I8 { w, s, .. } => {
                    pk.i8_linear(&self.gpu.compute, ps.x_rot_v_ptr(), w.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, use_pdl)?;
                }
            }

            // 3. QK-prep + KV-store + Attention + Gate
            pk.qk_prep_kv_store_graph(
                &self.gpu.compute,
                ps.q_buf_ptr(),
                ps.k_buf_ptr(),
                ps.v_buf_ptr(),
                ps.q_prep_ptr(),
                kc_ptr,
                vc_ptr,
                ps.graph_params.ptr(),
                m,
                self.cfg.num_q_heads,
                self.cfg.num_kv_heads,
                self.cfg.qk_scale_factor,
                self.cfg.rms_norm_eps,
                self.cfg.rope_theta[l],
                is_swa,
            )?;

            if is_prefill && self.runner_cfg.use_fp8_attn_prefill {
                let k_begin = if win > 0 {
                    start_pos_static.saturating_sub(win - 1)
                } else {
                    0
                };
                let k_count = (start_pos_static + m) - k_begin;
                self.mfu.kv_bf16_to_fp8(
                    &self.gpu.compute,
                    kc_ptr,
                    vc_ptr,
                    ps.k_fp8_ws.ptr(),
                    ps.v_fp8_ws.ptr(),
                    ps.k_scale_ws.ptr(),
                    ps.v_scale_ws.ptr(),
                    k_begin,
                    k_count,
                    self.cfg.num_kv_heads,
                    rcap,
                )?;
                self.mfu.gqa_prefill_fp8_qmma(
                    &self.gpu.compute,
                    ps.q_prep_ptr(),
                    ps.k_fp8_ws.ptr(),
                    ps.v_fp8_ws.ptr(),
                    ps.k_scale_ws.ptr(),
                    ps.v_scale_ws.ptr(),
                    ps.g_buf_ptr(),
                    ps.attn_out_ptr(),
                    m,
                    start_pos_static,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    win,
                    rcap,
                    q_dim,
                    0,
                )?;
            } else if is_prefill {
                self.attn.gqa_prefill(
                    &self.gpu.compute,
                    ps.q_prep_ptr(),
                    kc_ptr,
                    vc_ptr,
                    ps.g_buf_ptr(),
                    ps.attn_out_ptr(),
                    m,
                    start_pos_static,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    win,
                    rcap,
                    q_dim,
                    0,
                )?;
            } else {
                pk.gqa_split_graph(
                    &self.gpu.compute,
                    ps.q_prep_ptr(),
                    kc_ptr,
                    vc_ptr,
                    ps.part_out.ptr(),
                    ps.part_m.ptr(),
                    ps.part_l.ptr(),
                    ps.graph_params.ptr(),
                    m,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    win,
                    is_swa,
                    GQA_DECODE_SPLITS,
                )?;
                pk.gqa_merge_gate_discard(
                    &self.gpu.compute,
                    ps.part_out.ptr(),
                    ps.part_m.ptr(),
                    ps.part_l.ptr(),
                    ps.g_buf_ptr(),
                    ps.attn_out_ptr(),
                    m,
                    self.cfg.num_q_heads,
                    GQA_DECODE_SPLITS,
                )?;
            }

            // 4. o_proj + 5. Post-Attn norm + resid + Pre-FFN norm
            if is_prefill {
                pk.fwht512_a4_tma(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, q_dim, lw.o_proj.k_pad)?;
                pk.ternary_w4a4_omma_prefill(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.o_proj, ps.w_fp4_ws.ptr(), ps.sw_kmaj_ws.ptr(), 0, ps.sub_out.ptr(), m)?;
            } else {
                pk.fwht512_i8(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), m, q_dim, lw.o_proj.k_pad, use_pdl)?;
                if is_mma_verify {
                    pk.ternary_mat_imma_g8_sk4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.w_fp4_ws.ptr(), &lw.o_proj, ps.sub_out.ptr(), m, use_pdl)?;
                } else {
                    pk.ternary_mat_dp4a_g8(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.o_proj, ps.sub_out.ptr(), m, use_pdl)?;
                }
            }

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

            // 6. SwiGLU FFN
            if is_prefill {
                // Fuse FWHT-512 + TMA FP4 quant for mlp_gate, mlp_up, AND SwiGLU+mlp_down (0 x_rot DRAM!)
                pk.fwht512_a4_tma(&self.gpu.compute, ps.x_norm.ptr(), lw.mlp_gate.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, h, lw.mlp_gate.k_pad)?;
                pk.ternary_w4a4_omma_prefill(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.mlp_gate, ps.w_fp4_ws.ptr(), ps.sw_kmaj_ws.ptr(), 0, ps.gate_buf.ptr(), m)?;
                pk.fwht512_a4_tma(&self.gpu.compute, ps.x_norm.ptr(), lw.mlp_up.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, h, lw.mlp_up.k_pad)?;
                pk.ternary_w4a4_omma_prefill(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.mlp_up, ps.w_fp4_ws.ptr(), ps.sw_kmaj_ws.ptr(), 0, ps.up_buf.ptr(), m)?;
                pk.swiglu_sep_fwht512_a4_tma(&self.gpu.compute, ps.gate_buf.ptr(), ps.up_buf.ptr(), lw.mlp_down.d.ptr(), ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), m, f, lw.mlp_down.k_pad)?;
                pk.ternary_w4a4_omma_prefill(&self.gpu.compute, ps.a_codes.ptr(), ps.a_scales_kmaj.ptr(), ps.row_scales.ptr(), &lw.mlp_down, ps.w_fp4_ws.ptr(), ps.sw_kmaj_ws.ptr(), 0, ps.sub_out.ptr(), m)?;
            } else if m == 1 {
                // M = 1: fused FWHT->i8 + fused DP4A-G8 w16 interleaved gate+up+SwiGLU + fused FWHT->i8 + DP4A-G8 down!
                pk.fwht512_gu_i8(
                    &self.gpu.compute,
                    ps.x_norm.ptr(),
                    lw.mlp_gate.d.ptr(),
                    lw.mlp_up.d.ptr(),
                    ps.xi_buf.ptr(),
                    ps.xs_buf.ptr(),
                    ps.xi_buf2.ptr(),
                    ps.xs_buf2.ptr(),
                    1,
                    h,
                    lw.mlp_gate.k_pad,
                    use_pdl,
                )?;
                pk.ternary_swiglu_m1_dp4a_g8_prequant(
                    &self.gpu.compute,
                    ps.xi_buf.ptr(),
                    ps.xs_buf.ptr(),
                    ps.xi_buf2.ptr(),
                    ps.xs_buf2.ptr(),
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    ps.gate_buf.ptr(),
                    use_pdl,
                )?;
                pk.fwht512_i8(&self.gpu.compute, ps.gate_buf.ptr(), lw.mlp_down.d.ptr(), ps.xi_buf.ptr(), ps.xs_buf.ptr(), 1, f, lw.mlp_down.k_pad, use_pdl)?;
                pk.ternary_mat_dp4a_g8(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), &lw.mlp_down, ps.sub_out.ptr(), 1, use_pdl)?;
            } else {
                // M = 2..63 IMMA-G8 Split-K=4 with fused FWHT->i8!
                pk.fwht512_gu_i8(
                    &self.gpu.compute,
                    ps.x_norm.ptr(),
                    lw.mlp_gate.d.ptr(),
                    lw.mlp_up.d.ptr(),
                    ps.xi_buf.ptr(),
                    ps.xs_buf.ptr(),
                    ps.xi_buf2.ptr(),
                    ps.xs_buf2.ptr(),
                    m,
                    h,
                    lw.mlp_gate.k_pad,
                    use_pdl,
                )?;
                pk.ternary_mat_imma_g8_sk4(&self.gpu.compute, ps.xi_buf.ptr(), ps.xs_buf.ptr(), ps.w_fp4_ws.ptr(), &lw.mlp_gate, ps.gate_buf.ptr(), m, use_pdl)?;
                pk.ternary_mat_imma_g8_sk4(&self.gpu.compute, ps.xi_buf2.ptr(), ps.xs_buf2.ptr(), ps.w_fp4_ws.ptr(), &lw.mlp_up, ps.up_buf.ptr(), m, use_pdl)?;
                pk.swiglu_sep_fwht512_i8(
                    &self.gpu.compute,
                    ps.gate_buf.ptr(),
                    ps.up_buf.ptr(),
                    lw.mlp_down.d.ptr(),
                    ps.xi_buf.ptr(),
                    ps.xs_buf.ptr(),
                    m,
                    f,
                    lw.mlp_down.k_pad,
                    use_pdl,
                )?;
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

            // Chunked prefill tap copy for DFlash2 context ring
            if capture_taps && tap_stride_full > 0 {
                if let (Some(ti), Some(df)) = (PULI_TAP_LAYERS.iter().position(|&id| id == l), &self.dflash) {
                    let dst = df.prefill_taps.ptr() + ((ti * tap_stride_full + tap_copy_off) * h * 2) as u64;
                    self.gpu.d2d(dst, ps.x_resid.ptr(), m * h * 2, &self.gpu.compute)?;
                }
            }
        }

        // 8. lm_head (with .d + FWHT-512 + softcap=20.0, output_multiplier=0.19611614!)
        if capture_all_logits {
            pk.fwht512(
                &self.gpu.compute,
                ps.x_norm.ptr(),
                pw.lm_head_d.ptr(),
                ps.x_rot_q.ptr(),
                m,
                h,
                use_pdl,
            )?;
            pk.q4_linear(
                &self.gpu.compute,
                ps.x_rot_q.ptr(),
                pw.lm_head_q.ptr(),
                pw.lm_head_s.ptr(),
                ps.logits_f32.ptr(),
                m,
                self.cfg.vocab_size,
                h,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
                2,
                use_pdl,
            )?;
        } else {
            let last_x = ps.x_norm.ptr() + ((m - 1) * h * 2) as u64;
            pk.fwht512(
                &self.gpu.compute,
                last_x,
                pw.lm_head_d.ptr(),
                ps.x_rot_q.ptr(),
                1,
                h,
                use_pdl,
            )?;
            pk.q4_linear(
                &self.gpu.compute,
                ps.x_rot_q.ptr(),
                pw.lm_head_q.ptr(),
                pw.lm_head_s.ptr(),
                ps.logits_f32.ptr(),
                1,
                self.cfg.vocab_size,
                h,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
                2,
                use_pdl,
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

        // Always launch with full GQA_DECODE_SPLITS slots, split_len covering context cleanly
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
        let tap_glob = n.saturating_sub(2048); // DFLASH_RING_CAP
        let tap_stride = n - tap_glob;
        let max_chunk = self.puli.as_ref().unwrap().max_chunk;
        let mut off = 0usize;
        while off < n {
            let m = (n - off).min(max_chunk);
            let is_last = off + m == n;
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
            let copy_taps = use_df && (off + m > tap_glob);
            let copy_off = off.saturating_sub(tap_glob);
            let _ = copy_taps;
            // For chunks partially overlapping `tap_glob`, copy full chunk if off >= tap_glob
            self.record_puli_forward_body(
                m,
                off,
                false,
                use_df && off >= tap_glob,
                if use_df && off >= tap_glob { tap_stride } else { 0 },
                copy_off,
                m <= MAX_VERIFY_COLS,
            )?;
            let _ = is_last;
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

        // Single Layer-0 pass (exact path matching m <= 63) for comparison vs loyal_puli_ref_logits.json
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
                &self.gpu.compute,
                ps.x_resid.ptr(),
                lw.in_norm.ptr(),
                ps.x_norm.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
                true,
            )?;
            pk.fwht512_batch(
                &self.gpu.compute,
                ps.x_norm.ptr(),
                [lw.q_proj.d.ptr(), dk, dv, lw.gate_proj.d.ptr()],
                [ps.x_rot_q.ptr(), ps.x_rot_k.ptr(), ps.x_rot_v_ptr(), ps.x_rot_g_ptr()],
                m,
                h,
                4,
                false,
            )?;
            pk.ternary_linear(&self.gpu.compute, ps.x_rot_q.ptr(), &lw.q_proj, ps.q_buf_ptr(), m, false)?;
            pk.ternary_linear(&self.gpu.compute, ps.x_rot_g_ptr(), &lw.gate_proj, ps.g_buf_ptr(), m, false)?;
            if let KvProjDev::Q4 { q, s, .. } = &lw.k_proj {
                pk.q4_linear(&self.gpu.compute, ps.x_rot_k.ptr(), q.ptr(), s.ptr(), ps.k_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, false)?;
            }
            if let KvProjDev::Q4 { q, s, .. } = &lw.v_proj {
                pk.q4_linear(&self.gpu.compute, ps.x_rot_v_ptr(), q.ptr(), s.ptr(), ps.v_buf_ptr(), m, kv_dim, h, 1.0, 0.0, 0, false)?;
            }
            let kc_ptr = self.kv.swa_k[self.kv.slot_idx[0]].ptr();
            let vc_ptr = self.kv.swa_v[self.kv.slot_idx[0]].ptr();
            pk.qk_prep_kv_store_graph(
                &self.gpu.compute,
                ps.q_buf_ptr(),
                ps.k_buf_ptr(),
                ps.v_buf_ptr(),
                ps.q_prep_ptr(),
                kc_ptr,
                vc_ptr,
                ps.graph_params.ptr(),
                m,
                self.cfg.num_q_heads,
                self.cfg.num_kv_heads,
                self.cfg.qk_scale_factor,
                self.cfg.rms_norm_eps,
                self.cfg.rope_theta[0],
                true,
            )?;
            pk.gqa_split_graph(
                &self.gpu.compute,
                ps.q_prep_ptr(),
                kc_ptr,
                vc_ptr,
                ps.part_out.ptr(),
                ps.part_m.ptr(),
                ps.part_l.ptr(),
                ps.graph_params.ptr(),
                m,
                self.cfg.num_q_heads,
                self.cfg.num_kv_heads,
                self.cfg.sliding_window,
                true,
                GQA_DECODE_SPLITS,
            )?;
            pk.gqa_merge_gate_discard(
                &self.gpu.compute,
                ps.part_out.ptr(),
                ps.part_m.ptr(),
                ps.part_l.ptr(),
                ps.g_buf_ptr(),
                ps.attn_out_ptr(),
                m,
                self.cfg.num_q_heads,
                GQA_DECODE_SPLITS,
            )?;
            pk.fwht512(&self.gpu.compute, ps.attn_out_ptr(), lw.o_proj.d.ptr(), ps.x_rot_o_ptr(), m, q_dim, false)?;
            pk.ternary_linear(&self.gpu.compute, ps.x_rot_o_ptr(), &lw.o_proj, ps.sub_out.ptr(), m, false)?;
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
            pk.fwht512_batch(
                &self.gpu.compute,
                ps.x_norm.ptr(),
                [lw.mlp_gate.d.ptr(), lw.mlp_up.d.ptr(), 0, 0],
                [ps.x_rot_q.ptr(), ps.x_rot_k.ptr(), 0, 0],
                m,
                h,
                2,
                false,
            )?;
            let f = self.cfg.intermediate_size;
            pk.ternary_linear(&self.gpu.compute, ps.x_rot_q.ptr(), &lw.mlp_gate, ps.gate_buf.ptr(), m, false)?;
            pk.ternary_linear(&self.gpu.compute, ps.x_rot_k.ptr(), &lw.mlp_up, ps.up_buf.ptr(), m, false)?;
            pk.swiglu_sep_fwht512(&self.gpu.compute, ps.gate_buf.ptr(), ps.up_buf.ptr(), lw.mlp_down.d.ptr(), ps.x_rot_dn.ptr(), m, f, false)?;
            pk.ternary_linear(&self.gpu.compute, ps.x_rot_dn.ptr(), &lw.mlp_down, ps.sub_out.ptr(), m, false)?;
            self.attn.norm_resid_norm(
                &self.gpu.compute,
                ps.x_resid.ptr(),
                ps.sub_out.ptr(),
                lw.post_ffn_norm.ptr(),
                ps.weights.final_norm.ptr(),
                ps.x_norm.ptr(),
                0,
                m,
                h,
                self.cfg.post_norm_eps,
                self.cfg.rms_norm_eps,
                false,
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
