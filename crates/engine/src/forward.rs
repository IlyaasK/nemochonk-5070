//! Exact 40-block main model forward, GDP/DSA helpers, MoE scheduling, and MTP layer.

use crate::cache::{CacheStats, HotCache};
use crate::ops::{EResult, Gpu};
use crate::profiler::{Phase, Profiler};
use crate::scratch::{Scratch, DIM, HIDDEN, LATENT, LOGIT_ROWS, TOPK, VOCAB};
use crate::state::{StateManager, MAX_VERIFY};
use crate::weights::{
    DenseFfn, DsaWeights, FfnWeights, GdpWeights, MixerWeights, ModelWeights, MoeWeights,
    MTP_W2_SCALE_OFF, MTP_W2_WEIGHT_OFF,
};
use nemochonk_cuda as cuda;
use nemochonk_model::config::ExpertFormat;
use nemochonk_store::{ExpertState, ExpertStore};
use std::collections::HashSet;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsMode {
    None,
    LastRow,
    AllRows,
}

pub struct ForwardCtx<'a> {
    pub gpu: &'a Gpu,
    pub weights: &'a ModelWeights,
    pub scratch: &'a Scratch,
    pub states: &'a StateManager,
    pub store: &'a mut ExpertStore,
    pub hot: &'a mut HotCache,
    pub dma_event: &'a cuda::Event,
    pub prof: &'a mut Profiler,
    pub stats: &'a mut CacheStats,
    pub prefetch_ahead: bool,
}

struct PendingMoe {
    cold: Vec<(u32, u64)>,
    layer: usize,
    dma_queued: bool,
    submitted: bool,
    lookahead: Vec<(usize, Vec<u32>)>,
}

impl<'a> ForwardCtx<'a> {
    #[inline]
    fn p(&self, off: u64) -> u64 {
        self.scratch.p(off)
    }

    fn upload_u64s(&self, dst: u64, v: &[u64]) -> EResult<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * std::mem::size_of::<u64>())
        };
        self.gpu.h2d(dst, bytes, &self.gpu.compute)
    }
    fn upload_f32s(&self, dst: u64, v: &[f32]) -> EResult<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * std::mem::size_of::<f32>())
        };
        self.gpu.h2d(dst, bytes, &self.gpu.compute)
    }
    fn read_router(&self, ids_ptr: u64, w_ptr: u64, m: usize) -> EResult<(Vec<i32>, Vec<f32>)> {
        let mut ids = vec![0i32; m * TOPK];
        let mut ws = vec![0f32; m * TOPK];
        let ids_b = unsafe {
            std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, ids.len() * 4)
        };
        let ws_b = unsafe {
            std::slice::from_raw_parts_mut(ws.as_mut_ptr() as *mut u8, ws.len() * 4)
        };
        self.gpu.d2h(ids_b, ids_ptr, &self.gpu.compute)?;
        self.gpu.d2h(ws_b, w_ptr, &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        Ok((ids, ws))
    }

    fn prepare_moe(
        &mut self,
        rows: usize,
        moe_idx: usize,
        _w1_format: ExpertFormat,
    ) -> EResult<PendingMoe> {
        let (ids_h, weights_h) = self.read_router(
            self.p(self.scratch.layout.moe_ids),
            self.p(self.scratch.layout.moe_weights),
            rows,
        )?;
        let mut ids_u32 = Vec::with_capacity(ids_h.len());
        for &e in &ids_h {
            if e < 0 || e as usize >= 512 {
                return Err(format!("router produced invalid expert id {e}").into());
            }
            ids_u32.push(e as u32);
        }
        // Boost EMA of requested experts so eviction prefers untouched residents.
        self.store.record_access(moe_idx, &ids_u32);
        let rec_len = self.store.header().layers[moe_idx].record_size as usize;

        let mut record_addrs = vec![0u64; rows * TOPK];
        let mut h_addrs = vec![0u64; rows * TOPK];
        let h_rot_base = self.p(self.scratch.layout.moe_h_rot);
        let mut cold: Vec<(u32, u64)> = Vec::new();
        let mut dma_queued = false;

        for idx in 0..rows * TOPK {
            let expert = ids_h[idx];
            if expert < 0 || expert as usize >= 512 {
                return Err(format!("router produced invalid expert id {expert}").into());
            }
            let e = expert as usize;
            let slot = if let Some(slot) = self.hot.get(moe_idx, e) {
                self.hot.reserve(moe_idx, e)?;
                self.stats.vram_hits += 1;
                slot
            } else {
                match self.store.state(moe_idx, e) {
                    ExpertState::Ram(ram_slot) => {
                        let slot = self.hot.reserve(moe_idx, e)?;
                        let class = self.store.ledger().class_of_layer(moe_idx);
                        let src_addr = self.store.ram_slot_addr(class, ram_slot)? as u64;
                        let src = unsafe {
                            std::slice::from_raw_parts(src_addr as *const u8, rec_len)
                        };
                        self.gpu.h2d(
                            self.hot.slot_ptr(slot),
                            src,
                            &self.gpu.dma,
                        )?;
                        self.stats.ram_hits += 1;
                        self.stats.dma_bytes += rec_len as u64;
                        dma_queued = true;
                        slot
                    }
                    ExpertState::NvmeOnly | ExpertState::InFlightNvme(_) => {
                        let slot = self.hot.reserve(moe_idx, e)?;
                        cold.push((expert as u32, self.hot.slot_ptr(slot)));
                        self.stats.nvme_misses += 1;
                        slot
                    }
                    ExpertState::Vram(_) | ExpertState::InFlightDma(_) => {
                        return Err(format!(
                            "unexpected store state for layer {moe_idx} expert {e}"
                        )
                        .into());
                    }
                }
            };
            self.stats.requests += 1;
            record_addrs[idx] = self.hot.slot_ptr(slot);
            h_addrs[idx] = h_rot_base + (idx * HIDDEN * 4) as u64;
        }

        self.upload_u64s(
            self.p(self.scratch.layout.moe_record_addrs),
            &record_addrs,
        )?;
        self.upload_u64s(self.p(self.scratch.layout.moe_h_addrs), &h_addrs)?;
        self.upload_f32s(
            self.p(self.scratch.layout.moe_weights_dev),
            &weights_h,
        )?;
        Ok(PendingMoe {
            cold,
            layer: moe_idx,
            dma_queued,
            submitted: false,
            lookahead: Vec::new(),
        })
    }

    fn finish_moe(&mut self, mut pending: PendingMoe, rows: usize) -> EResult<()> {
        let mut dma_queued = pending.dma_queued;
        let rec_len = self.store.header().layers[pending.layer].record_size as usize;
        let class = self.store.ledger().class_of_layer(pending.layer);

        // If RAM-hit H2D copies are still in flight, drain them before allowing
        // store eviction to reuse any source RAM slot. Attention kernels are
        // already queued on the compute stream when profiling is off, so this
        // host wait overlaps with GPU attention/shared-expert work.
        if !pending.submitted {
            if pending.dma_queued {
                let t0 = Instant::now();
                self.gpu.dma.synchronize()?;
                if self.prof.enabled {
                    self.prof.add(Phase::PcieDmaWait, t0.elapsed());
                }
            }
            if !pending.cold.is_empty() {
                let cold_ids: Vec<u32> = pending.cold.iter().map(|(e, _)| *e).collect();
                let _ = self.store.submit_prefetch(pending.layer, &cold_ids)?;
            }
            for (layer, ids) in &pending.lookahead {
                if !ids.is_empty() {
                    let _ = self.store.submit_prefetch(*layer, ids)?;
                }
            }
            pending.submitted = true;
        }

        let mut remaining = std::mem::take(&mut pending.cold);
        let mut guard = 0usize;
        while !remaining.is_empty() {
            guard += 1;
            if guard > 100_000 {
                return Err("NVMe cold wait exceeded iteration limit".into());
            }
            // Harvest any experts whose NVMe read has landed and copy them to
            // their reserved VRAM hot slots immediately.
            let mut next = Vec::with_capacity(remaining.len());
            let mut copied_wave = false;
            for (e, slot_ptr) in remaining {
                match self.store.state(pending.layer, e as usize) {
                    ExpertState::Ram(ram_slot) => {
                        let src_addr = self
                            .store
                            .ram_slot_addr(class, ram_slot)? as u64;
                        let src = unsafe {
                            std::slice::from_raw_parts(src_addr as *const u8, rec_len)
                        };
                        self.gpu.h2d(slot_ptr, src, &self.gpu.dma)?;
                        self.stats.dma_bytes += rec_len as u64;
                        dma_queued = true;
                        copied_wave = true;
                    }
                    _ => next.push((e, slot_ptr)),
                }
            }
            remaining = next;
            if remaining.is_empty() {
                break;
            }
            if copied_wave {
                // Make sure the wave's PCIe copies finish before new NVMe reads
                // can evict the source RAM slots.
                let t0 = Instant::now();
                self.gpu.dma.synchronize()?;
                if self.prof.enabled {
                    self.prof.add(Phase::PcieDmaWait, t0.elapsed());
                }
            }
            let to_resubmit: Vec<u32> = remaining
                .iter()
                .filter(|(e, _)| {
                    matches!(
                        self.store.state(pending.layer, *e as usize),
                        ExpertState::NvmeOnly
                    )
                })
                .map(|(e, _)| *e)
                .collect();
            if !to_resubmit.is_empty() {
                let _ = self
                    .store
                    .submit_prefetch(pending.layer, &to_resubmit)?;
            }
            let t_nvme = Instant::now();
            let rep = self.store.drain(10000)?;
            if rep.nvme_completed > 0 {
                self.stats.nvme_bytes +=
                    rep.nvme_completed as u64 * rec_len as u64;
            }
            self.prof.add(Phase::NvmeWait, t_nvme.elapsed());
            if rep.nvme_completed == 0 && rep.nvme_failed == 0 {
                std::thread::sleep(Duration::from_micros(25));
            }
        }
        if dma_queued {
            self.dma_event.record(&self.gpu.dma)?;
            if self.prof.enabled {
                let t0 = Instant::now();
                self.dma_event.synchronize()?;
                self.prof.add(Phase::PcieDmaWait, t0.elapsed());
            }
            self.gpu.compute.wait_event(self.dma_event)?;
        }
        let _ = rows;
        let _ = class;
        Ok(())
    }

    fn compute_lookahead_cold(
        &mut self,
        next_block: &crate::weights::BlockWeights,
        rows: usize,
    ) -> EResult<Option<(usize, Vec<u32>)>> {
        let (moe, moe_idx) = match &next_block.ffn {
            FfnWeights::Moe(m) => (m, next_block.moe_index.unwrap_or(0)),
            _ => return Ok(None),
        };
        let lay = self.scratch.layout;
        self.gpu.wide_read_f32(
            self.p(lay.streams),
            moe.shortcut_read_logit,
            moe.shortcut_pre_norm,
            self.p(lay.look_x),
            rows,
            DIM,
            1e-5,
        )?;
        self.gpu.router_top10(
            moe.gate.w,
            moe.router_biases,
            self.p(lay.look_x),
            self.p(lay.look_ids),
            self.p(lay.look_weights),
            0,
            rows,
            moe_idx,
            3.16,
        )?;
        let (ids, _) = self.read_router(
            self.p(lay.look_ids),
            self.p(lay.look_weights),
            rows,
        )?;
        let mut seen = HashSet::new();
        let mut cold = Vec::new();
        for e in ids {
            if e < 0 || e as usize >= 512 {
                continue;
            }
            let eu = e as usize;
            if !seen.insert(eu) {
                continue;
            }
            if matches!(self.store.state(moe_idx, eu), ExpertState::NvmeOnly) {
                cold.push(e as u32);
            }
        }
        if cold.is_empty() {
            Ok(None)
        } else {
            Ok(Some((moe_idx, cold)))
        }
    }

    fn forward_dsa(
        &self,
        dsa: &DsaWeights,
        cache_idx: usize,
        pos0: usize,
        rows: usize,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        if pos0 + rows > self.states.ctx {
            return Err("context capacity exceeded in DSA append".into());
        }
        self.gpu.int8_linear(
            dsa.wq.w,
            dsa.wq.scale,
            self.p(lay.x_attn),
            self.p(lay.dsa_q),
            rows,
            4096,
            DIM,
            false,
        )?;
        self.gpu.int8_linear(
            dsa.wk.w,
            dsa.wk.scale,
            self.p(lay.x_attn),
            self.p(lay.dsa_k),
            rows,
            256,
            DIM,
            false,
        )?;
        self.gpu.int8_linear(
            dsa.wv.w,
            dsa.wv.scale,
            self.p(lay.x_attn),
            self.p(lay.dsa_v),
            rows,
            256,
            DIM,
            false,
        )?;
        self.gpu.layer_norm_bf16(
            self.p(lay.x_attn),
            dsa.q_norm_w,
            dsa.q_norm_b,
            self.p(lay.x_aux),
            rows,
            DIM,
            1e-6,
        )?;
        self.gpu.int8_linear(
            dsa.wq_b.w,
            dsa.wq_b.scale,
            self.p(lay.x_aux),
            self.p(lay.dsa_qidx),
            rows,
            512,
            DIM,
            false,
        )?;
        self.gpu.bf16_linear(
            dsa.wk_idx.w,
            self.p(lay.x_attn),
            self.p(lay.dsa_idx_wk),
            rows,
            128,
            DIM,
            false,
        )?;
        self.gpu.bf16_linear(
            dsa.wproj.w,
            self.p(lay.x_attn),
            self.p(lay.dsa_idx_wp),
            rows,
            4,
            DIM,
            false,
        )?;
        self.gpu.concat_132_bf16(
            self.p(lay.dsa_idx_wk),
            self.p(lay.dsa_idx_wp),
            self.p(lay.dsa_kw),
            rows,
        )?;
        let cp = self.states.kv_ptr(cache_idx);
        self.gpu.dsa_kv_append(
            self.p(lay.dsa_k),
            self.p(lay.dsa_v),
            cp.k_q,
            cp.k_s,
            cp.v_q,
            cp.v_s,
            pos0,
            rows,
        )?;
        self.gpu.dsa_indexer_k_append(
            self.p(lay.dsa_kw),
            dsa.k_norm_w,
            dsa.k_norm_b,
            cp.idx,
            pos0,
            rows,
        )?;
        for i in 0..rows {
            let pos = pos0 + i;
            let n_keys = pos + 1;
            let q_idx_ptr = self.p(lay.dsa_qidx) + (i * 512 * 2) as u64;
            let w_h_ptr = self.p(lay.dsa_kw) + (i * 132 * 2 + 128 * 2) as u64;
            self.gpu.dsa_indexer_scores(
                q_idx_ptr,
                w_h_ptr,
                cp.idx,
                n_keys,
                pos,
                self.p(lay.dsa_scores),
            )?;
            let (idx_ptr, n_attend) = if n_keys > 2048 {
                self.gpu.dsa_indexer_topk(
                    self.p(lay.dsa_scores),
                    n_keys,
                    2048,
                    self.p(lay.dsa_topk),
                )?;
                (self.p(lay.dsa_topk), 2048usize)
            } else {
                (0u64, n_keys)
            };
            let q_ptr = self.p(lay.dsa_q) + (i * 4096 * 2) as u64;
            let out_ptr = self.p(lay.dsa_attn) + (i * 4096 * 2) as u64;
            self.gpu.dsa_mqa_attn(
                q_ptr,
                cp.k_q,
                cp.k_s,
                cp.v_q,
                cp.v_s,
                idx_ptr,
                n_attend,
                out_ptr,
            )?;
        }
        self.gpu.int8_linear(
            dsa.wo.w,
            dsa.wo.scale,
            self.p(lay.dsa_attn),
            self.p(lay.trunk_out),
            rows,
            DIM,
            4096,
            false,
        )?;
        Ok(())
    }

    fn forward_gdp(
        &self,
        gdp: &GdpWeights,
        gdp_idx: usize,
        rows: usize,
        save_snapshots: bool,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        self.gpu.int8_linear(
            gdp.wq.w,
            gdp.wq.scale,
            self.p(lay.x_attn),
            self.p(lay.gdp_q),
            rows,
            3072,
            DIM,
            false,
        )?;
        self.gpu.int8_linear(
            gdp.wk.w,
            gdp.wk.scale,
            self.p(lay.x_attn),
            self.p(lay.gdp_k),
            rows,
            9216,
            DIM,
            false,
        )?;
        self.gpu.int8_linear(
            gdp.wv.w,
            gdp.wv.scale,
            self.p(lay.x_attn),
            self.p(lay.gdp_v),
            rows,
            4608,
            DIM,
            false,
        )?;
        self.gpu.int8_linear(
            gdp.wo_gate.w,
            gdp.wo_gate.scale,
            self.p(lay.x_attn),
            self.p(lay.gdp_gate),
            rows,
            1536,
            DIM,
            false,
        )?;
        self.gpu.bf16_linear(
            gdp.w_decay.w,
            self.p(lay.x_attn),
            self.p(lay.gdp_decay),
            rows,
            24,
            DIM,
            true,
        )?;
        self.gpu.bf16_linear(
            gdp.w_beta.w,
            self.p(lay.x_attn),
            self.p(lay.gdp_beta),
            rows,
            72,
            DIM,
            true,
        )?;
        let gs = self.states.gdp_ptr(gdp_idx);
        let sp = if save_snapshots {
            if rows > MAX_VERIFY {
                return Err("GDP snapshot rows exceed MAX_VERIFY".into());
            }
            self.states
                .snap_ptr(gdp_idx)
                .ok_or("GDP snapshots not allocated")?
        } else {
            crate::state::GdpSnapPtrs {
                s: 0,
                q_conv: 0,
                k_conv: 0,
                v_conv: 0,
            }
        };
        let snap = save_snapshots;
        self.gpu.gdp_conv1d_silu(
            self.p(lay.gdp_q),
            gdp.q_conv,
            self.p(lay.gdp_q_conv),
            gs.q_conv,
            if snap { sp.q_conv } else { 0 },
            rows,
            3072,
        )?;
        self.gpu.gdp_conv1d_silu(
            self.p(lay.gdp_k),
            gdp.k_conv,
            self.p(lay.gdp_k_conv),
            gs.k_conv,
            if snap { sp.k_conv } else { 0 },
            rows,
            9216,
        )?;
        self.gpu.gdp_conv1d_silu(
            self.p(lay.gdp_v),
            gdp.v_conv,
            self.p(lay.gdp_v_conv),
            gs.v_conv,
            if snap { sp.v_conv } else { 0 },
            rows,
            4608,
        )?;
        self.gpu.gdp_delta_h3_gate_norm(
            self.p(lay.gdp_q_conv),
            self.p(lay.gdp_k_conv),
            self.p(lay.gdp_v_conv),
            self.p(lay.gdp_gate),
            self.p(lay.gdp_decay),
            self.p(lay.gdp_beta),
            gdp.a_log,
            gdp.dt_bias,
            gdp.o_norm,
            gs.s,
            if snap { sp.s } else { 0 },
            self.p(lay.gdp_z),
            rows,
        )?;
        self.gpu.int8_linear(
            gdp.wo.w,
            gdp.wo.scale,
            self.p(lay.gdp_z),
            self.p(lay.trunk_out),
            rows,
            DIM,
            1536,
            false,
        )?;
        Ok(())
    }

    fn compute_logits(&self, rows: usize, mode: LogitsMode) -> EResult<()> {
        let lay = self.scratch.layout;
        let out = self.weights.output;
        match mode {
            LogitsMode::None => Ok(()),
            LogitsMode::LastRow => {
                let h_ptr =
                    self.p(lay.h_final) + ((rows - 1) * DIM * 2) as u64;
                self.gpu.int8_linear(
                    out.w,
                    out.scale,
                    h_ptr,
                    self.p(lay.logits),
                    1,
                    VOCAB,
                    DIM,
                    true,
                )
            }
            LogitsMode::AllRows => {
                if rows > LOGIT_ROWS {
                    return Err("LogitsMode::AllRows exceeds LOGIT_ROWS".into());
                }
                self.gpu.int8_linear(
                    out.w,
                    out.scale,
                    self.p(lay.h_final),
                    self.p(lay.logits),
                    rows,
                    VOCAB,
                    DIM,
                    true,
                )
            }
        }
    }

    fn moe_route_and_prepare(
        &mut self,
        block: &crate::weights::BlockWeights,
        rows: usize,
    ) -> EResult<Option<PendingMoe>> {
        let moe = match &block.ffn {
            FfnWeights::Moe(m) => m.clone(),
            _ => return Ok(None),
        };
        let moe_idx = block.moe_index.unwrap_or(0);
        let lay = self.scratch.layout;
        self.gpu.router_top10(
            moe.gate.w,
            moe.router_biases,
            self.p(lay.x_sc),
            self.p(lay.moe_ids),
            self.p(lay.moe_weights),
            self.scratch.counters(),
            rows,
            moe_idx,
            3.16,
        )?;
        self.gpu.int8_linear(
            moe.down.w,
            moe.down.scale,
            self.p(lay.x_sc),
            self.p(lay.moe_z),
            rows,
            LATENT,
            DIM,
            false,
        )?;
        let w1_fmt = {
            let meta = &self.store.header().layers[moe_idx];
            ExpertFormat::from_u32(meta.format_w1)?
        };
        if w1_fmt != ExpertFormat::Mxfp4 {
            self.gpu
                .fwht_256_vec(self.p(lay.moe_z), self.p(lay.moe_z_rot), rows, LATENT)?;
        }
        let mut pending = self.prepare_moe(rows, moe_idx, w1_fmt)?;
        if self.prefetch_ahead && block.block_index + 1 < self.weights.blocks.len() {
            let next = self.weights.blocks[block.block_index + 1].clone();
            if matches!(next.ffn, FfnWeights::Moe(_)) {
                if let Some(item) = self.compute_lookahead_cold(&next, rows)? {
                    pending.lookahead.push(item);
                }
            }
        }
        // If no RAM-hit DMA copies are in flight, submit NVMe prefetches now so
        // they overlap with block attention. If RAM-hit copies are in flight,
        // finish_moe drains them first so eviction cannot reuse their RAM slots.
        if !pending.dma_queued {
            if !pending.cold.is_empty() {
                let cold_ids: Vec<u32> = pending.cold.iter().map(|(e, _)| *e).collect();
                let _ = self.store.submit_prefetch(moe_idx, &cold_ids)?;
            }
            for (layer, ids) in &pending.lookahead {
                if !ids.is_empty() {
                    let _ = self.store.submit_prefetch(*layer, ids)?;
                }
            }
            pending.submitted = true;
        }
        Ok(Some(pending))
    }

    fn moe_experts_compute(
        &mut self,
        block: &crate::weights::BlockWeights,
        moe: &MoeWeights,
        rows: usize,
    ) -> EResult<()> {
        let moe_idx = block.moe_index.unwrap_or(0);
        let lay = self.scratch.layout;
        let (w1_fmt, w2_weight_off, w2_scale_off) = {
            let meta = &self.store.header().layers[moe_idx];
            let w1_fmt = ExpertFormat::from_u32(meta.format_w1)?;
            let w2_weight_off =
                meta.w1_weight_bytes as usize + meta.w1_scale_bytes as usize;
            let w2_scale_off = w2_weight_off + meta.w2_weight_bytes as usize;
            (w1_fmt, w2_weight_off, w2_scale_off)
        };
        let rec = self.p(lay.moe_record_addrs);
        let h_addrs = self.p(lay.moe_h_addrs);
        let wdev = self.p(lay.moe_weights_dev);
        let hrot = self.p(lay.moe_h_rot);
        match w1_fmt {
            ExpertFormat::AbsVq4d256 => {
                self.gpu.w1_absvq4d_multi(
                    self.p(lay.moe_z_rot),
                    rec,
                    hrot,
                    rows,
                    TOPK,
                )?;
            }
            ExpertFormat::Mxfp4 => {
                self.gpu.w1_mxfp4_multi(
                    self.p(lay.moe_z),
                    rec,
                    hrot,
                    rows,
                    TOPK,
                )?;
            }
            other => {
                return Err(format!("unsupported main W1 format {other:?}").into());
            }
        }
        for m in 0..rows {
            self.gpu.w2_absvq8d16_multi(
                h_addrs + (m * TOPK * 8) as u64,
                rec + (m * TOPK * 8) as u64,
                wdev + (m * TOPK * 4) as u64,
                TOPK,
                w2_weight_off,
                w2_scale_off,
                self.p(lay.moe_z_out) + (m * LATENT * 4) as u64,
                false,
            )?;
        }
        self.gpu.rms_norm_f32_to_bf16(
            self.p(lay.moe_z_out),
            moe.routed_norm,
            self.p(lay.moe_z_norm),
            rows,
            LATENT,
            1e-5,
        )?;
        self.gpu.int8_linear(
            moe.up.w,
            moe.up.scale,
            self.p(lay.moe_z_norm),
            self.p(lay.moe_routed_out),
            rows,
            DIM,
            LATENT,
            false,
        )?;
        let conn = block.ffn_conn.unwrap().conn;
        self.gpu.wide_write_f32(
            self.p(lay.streams),
            conn.write,
            conn.retention,
            self.p(lay.moe_routed_out),
            self.p(lay.moe_shared_out),
            self.p(lay.streams),
            rows,
            DIM,
            0.1,
        )?;
        Ok(())
    }

    pub fn forward_main(
        &mut self,
        rows: usize,
        pos0: usize,
        save_gdp_snapshots: bool,
        logits_mode: LogitsMode,
    ) -> EResult<()> {
        if rows == 0 || rows > self.scratch.m_cap {
            return Err("forward_main rows out of range".into());
        }
        let lay = self.scratch.layout;
        self.gpu
            .embed_to_streams_f32(self.p(lay.embed), self.p(lay.streams), rows, DIM)?;
        let nblocks = self.weights.blocks.len();
        for bi in 0..nblocks {
            let block = self.weights.blocks[bi].clone();
            // ---- router/norm wide read phase ----
            let t_router = if self.prof.enabled {
                Some(Instant::now())
            } else {
                None
            };
            self.gpu.wide_read_f32(
                self.p(lay.streams),
                block.attention.conn.read,
                block.attention.norm_w,
                self.p(lay.x_attn),
                rows,
                DIM,
                1e-5,
            )?;
            let has_moe = matches!(block.ffn, FfnWeights::Moe(_));
            if has_moe {
                let moe = match &block.ffn {
                    FfnWeights::Moe(m) => m.clone(),
                    _ => unreachable!(),
                };
                self.gpu.wide_read_f32(
                    self.p(lay.streams),
                    moe.shortcut_read_logit,
                    moe.shortcut_pre_norm,
                    self.p(lay.x_sc),
                    rows,
                    DIM,
                    1e-5,
                )?;
            }
            let pending_opt = self.moe_route_and_prepare(&block, rows)?;
        if let Some(t) = t_router {
            self.gpu.compute.synchronize()?;
            self.prof.add(Phase::RouterNorm, t.elapsed());
        }

            // ---- dense trunk / mixer + shared/dense FFN phase ----
            let t_dense = if self.prof.enabled {
                Some(Instant::now())
            } else {
                None
            };
            match &block.mixer {
                MixerWeights::Gdp(g) => {
                    self.forward_gdp(g, block.gdp_index.unwrap_or(0), rows, save_gdp_snapshots)?;
                }
                MixerWeights::Dsa(d) => {
                    self.forward_dsa(d, block.dsa_index.unwrap_or(0), pos0, rows)?;
                }
            }
            let conn_a = block.attention.conn;
            self.gpu.wide_write_f32(
                self.p(lay.streams),
                conn_a.write,
                conn_a.retention,
                self.p(lay.trunk_out),
                0,
                self.p(lay.streams),
                rows,
                DIM,
                0.1,
            )?;
            match &block.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense(df) => {
                    let ffn = block.ffn_conn.unwrap();
                    self.gpu.wide_read_f32(
                        self.p(lay.streams),
                        ffn.conn.read,
                        ffn.norm_w,
                        self.p(lay.x_ffn),
                        rows,
                        DIM,
                        1e-5,
                    )?;
                    self.dense_ffn(df, rows)?;
                    self.gpu.wide_write_f32(
                        self.p(lay.streams),
                        ffn.conn.write,
                        ffn.conn.retention,
                        self.p(lay.trunk_out),
                        0,
                        self.p(lay.streams),
                        rows,
                        DIM,
                        0.1,
                    )?;
                }
                FfnWeights::Moe(moe) => {
                    let ffn = block.ffn_conn.unwrap();
                    self.gpu.wide_read_f32(
                        self.p(lay.streams),
                        ffn.conn.read,
                        ffn.norm_w,
                        self.p(lay.x_ffn),
                        rows,
                        DIM,
                        1e-5,
                    )?;
                    self.gpu.int8_linear(
                        moe.shared_w1.w,
                        moe.shared_w1.scale,
                        self.p(lay.x_ffn),
                        self.p(lay.moe_shared_h),
                        rows,
                        HIDDEN,
                        DIM,
                        false,
                    )?;
                    self.gpu
                        .clamped_relu2_inplace(self.p(lay.moe_shared_h), rows * HIDDEN)?;
                    self.gpu.int8_linear(
                        moe.shared_w2.w,
                        moe.shared_w2.scale,
                        self.p(lay.moe_shared_h),
                        self.p(lay.moe_shared_out),
                        rows,
                        DIM,
                        HIDDEN,
                        false,
                    )?;
                }
            }
            if let Some(t) = t_dense {
                self.gpu.compute.synchronize()?;
                self.prof.add(Phase::DenseTrunk, t.elapsed());
            }

            // ---- MoE experts (store waits separated from VRAM compute) ----
            if let (Some(pending), FfnWeights::Moe(moe)) = (pending_opt, &block.ffn) {
                self.finish_moe(pending, rows)?;
                if self.prof.enabled {
                    self.gpu.compute.synchronize()?;
                }
                let t_moe = if self.prof.enabled {
                    Some(Instant::now())
                } else {
                    None
                };
                let moe_c = moe.clone();
                self.moe_experts_compute(&block, &moe_c, rows)?;
                if let Some(t) = t_moe {
                    self.gpu.compute.synchronize()?;
                    self.prof.add(Phase::VramMoe, t.elapsed());
                }
            }
            if self.prof.enabled {
                self.prof.sample_headroom();
            }
        }

        // Final readout + lm_head.
        let t_out = if self.prof.enabled {
            Some(Instant::now())
        } else {
            None
        };
        let ro = self.weights.readout;
        self.gpu.wide_read_f32(
            self.p(lay.streams),
            ro.conn.read,
            ro.norm_w,
            self.p(lay.h_final),
            rows,
            DIM,
            1e-5,
        )?;
        self.compute_logits(rows, logits_mode)?;
        if let Some(t) = t_out {
            self.gpu.compute.synchronize()?;
            self.prof.add(Phase::DenseTrunk, t.elapsed());
        }
        Ok(())
    }

    fn dense_ffn(&self, df: &DenseFfn, rows: usize) -> EResult<()> {
        let lay = self.scratch.layout;
        self.gpu.int8_linear(
            df.w1.w,
            df.w1.scale,
            self.p(lay.x_ffn),
            self.p(lay.dense_h),
            rows,
            12288,
            DIM,
            false,
        )?;
        self.gpu
            .clamped_relu2_inplace(self.p(lay.dense_h), rows * 12288)?;
        self.gpu.int8_linear(
            df.w2.w,
            df.w2.scale,
            self.p(lay.dense_h),
            self.p(lay.trunk_out),
            rows,
            DIM,
            12288,
            false,
        )?;
        Ok(())
    }

    /// Run the single MTP layer over `rows` tokens paired with target/MTP hidden rows `h_in`.
    /// Appends MTP DSA cache at `mtp_pos0`; optionally computes last-row logits.
    pub fn forward_mtp(
        &mut self,
        rows: usize,
        mtp_pos0: usize,
        tokens: &[u32],
        h_in: u64,
        compute_logits: bool,
    ) -> EResult<()> {
        if rows == 0 || rows > self.scratch.m_cap || tokens.len() != rows {
            return Err("forward_mtp bad rows/tokens".into());
        }
        let lay = self.scratch.layout;
        let mtp = self.weights.mtp.clone();
        let row_bytes = DIM * 2;
        for m in 0..rows {
            let src_ptr = self.weights.tok_embed_row_ptr(tokens[m])?;
            let src = unsafe { std::slice::from_raw_parts(src_ptr, row_bytes) };
            self.gpu.h2d(
                self.p(lay.embed) + (m * row_bytes) as u64,
                src,
                &self.gpu.compute,
            )?;
        }
        self.gpu.mtp_embed_concat_norm(
            self.p(lay.embed),
            h_in,
            mtp.mtp_norm_e,
            mtp.mtp_norm_h,
            self.p(lay.mtp_concat),
            rows,
            DIM,
            1e-5,
        )?;
        self.gpu.int8_linear(
            mtp.mtp_linear.w,
            mtp.mtp_linear.scale,
            self.p(lay.mtp_concat),
            self.p(lay.mtp_h0),
            rows,
            DIM,
            2 * DIM,
            false,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h0),
            mtp.attention_norm,
            self.p(lay.x_attn),
            rows,
            DIM,
            1e-5,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h0),
            mtp.shortcut_pre_norm,
            self.p(lay.x_sc),
            rows,
            DIM,
            1e-5,
        )?;
        // Router & routed latent.
        let moe = &mtp.moe;
        self.gpu.router_top10(
            moe.gate.w,
            moe.router_biases,
            self.p(lay.x_sc),
            self.p(lay.moe_ids),
            self.p(lay.moe_weights),
            0,
            rows,
            0,
            3.16,
        )?;
        self.gpu.int8_linear(
            moe.down.w,
            moe.down.scale,
            self.p(lay.x_sc),
            self.p(lay.moe_z),
            rows,
            LATENT,
            DIM,
            false,
        )?;
        self.gpu
            .fwht_256_vec(self.p(lay.moe_z), self.p(lay.moe_z_rot), rows, LATENT)?;
        let (ids_h, weights_h) = self.read_router(
            self.p(lay.moe_ids),
            self.p(lay.moe_weights),
            rows,
        )?;
        let mut rec_addrs = vec![0u64; rows * TOPK];
        let mut h_addrs = vec![0u64; rows * TOPK];
        let hrot = self.p(lay.moe_h_rot);
        for idx in 0..rows * TOPK {
            let e = ids_h[idx];
            if e < 0 || e as usize >= 512 {
                return Err(format!("MTP router invalid expert {e}").into());
            }
            rec_addrs[idx] = self.weights.mtp_record_ptr(e as usize)?;
            h_addrs[idx] = hrot + (idx * HIDDEN * 4) as u64;
        }
        self.upload_u64s(self.p(lay.moe_record_addrs), &rec_addrs)?;
        self.upload_u64s(self.p(lay.moe_h_addrs), &h_addrs)?;
        self.upload_f32s(self.p(lay.moe_weights_dev), &weights_h)?;

        // DSA on MTP cache.
        self.forward_dsa(&mtp.dsa, crate::state::DSA_MTP_LAYER, mtp_pos0, rows)?;
        self.gpu.vec_add_bf16(
            self.p(lay.mtp_h0),
            self.p(lay.trunk_out),
            self.p(lay.mtp_h1),
            rows * DIM,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h1),
            mtp.ffn_norm,
            self.p(lay.x_ffn),
            rows,
            DIM,
            1e-5,
        )?;
        // Shared expert.
        self.gpu.int8_linear(
            moe.shared_w1.w,
            moe.shared_w1.scale,
            self.p(lay.x_ffn),
            self.p(lay.moe_shared_h),
            rows,
            HIDDEN,
            DIM,
            false,
        )?;
        self.gpu
            .clamped_relu2_inplace(self.p(lay.moe_shared_h), rows * HIDDEN)?;
        self.gpu.int8_linear(
            moe.shared_w2.w,
            moe.shared_w2.scale,
            self.p(lay.moe_shared_h),
            self.p(lay.moe_shared_out),
            rows,
            DIM,
            HIDDEN,
            false,
        )?;
        // Routed experts (resident GPU arena, AbsVQ-8D-256 W1 + AbsVQ-8D-16 W2).
        let rec = self.p(lay.moe_record_addrs);
        let haddrs = self.p(lay.moe_h_addrs);
        let wdev = self.p(lay.moe_weights_dev);
        self.gpu.w1_absvq8d256_multi(
            self.p(lay.moe_z_rot),
            rec,
            hrot,
            rows,
            TOPK,
        )?;
        for m in 0..rows {
            self.gpu.w2_absvq8d16_multi(
                haddrs + (m * TOPK * 8) as u64,
                rec + (m * TOPK * 8) as u64,
                wdev + (m * TOPK * 4) as u64,
                TOPK,
                MTP_W2_WEIGHT_OFF,
                MTP_W2_SCALE_OFF,
                self.p(lay.moe_z_out) + (m * LATENT * 4) as u64,
                false,
            )?;
        }
        self.gpu.rms_norm_f32_to_bf16(
            self.p(lay.moe_z_out),
            moe.routed_norm,
            self.p(lay.moe_z_norm),
            rows,
            LATENT,
            1e-5,
        )?;
        self.gpu.int8_linear(
            moe.up.w,
            moe.up.scale,
            self.p(lay.moe_z_norm),
            self.p(lay.moe_routed_out),
            rows,
            DIM,
            LATENT,
            false,
        )?;
        self.gpu.vec_add3_bf16(
            self.p(lay.mtp_h1),
            self.p(lay.moe_routed_out),
            self.p(lay.moe_shared_out),
            self.p(lay.mtp_h2),
            rows * DIM,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h2),
            mtp.mtp_norm,
            self.p(lay.mtp_h_out),
            rows,
            DIM,
            1e-5,
        )?;
        if compute_logits {
            let h_last =
                self.p(lay.mtp_h_out) + ((rows - 1) * DIM * 2) as u64;
            self.gpu.int8_linear(
                self.weights.output.w,
                self.weights.output.scale,
                h_last,
                self.p(lay.logits),
                1,
                VOCAB,
                DIM,
                true,
            )?;
        }
        Ok(())
    }
}
