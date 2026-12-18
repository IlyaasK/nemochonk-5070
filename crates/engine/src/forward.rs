//! Exact 40-block main forward, GDP/DSA helpers, two-class MoE scheduling,
//! mapped-host router readback, continuous-QD NVMe waves, CPU hybrid lane, and MTP.

use crate::cache::{CacheStats, HotCache, RamPins};
use crate::ops::{EResult, Gpu};
use crate::profiler::{GpuTimers, Phase, Profiler};
use crate::scratch::{Scratch, DIM, HIDDEN, LATENT, LOGIT_ROWS, TOPK, VOCAB};
use crate::state::{StateManager, MAX_VERIFY};
use crate::weights::{
    DenseFfn, DsaWeights, FfnWeights, GdpWeights, MixerWeights, ModelWeights, MoeWeights,
    MTP_W2_SCALE_OFF, MTP_W2_WEIGHT_OFF,
};
use nemochonk_cuda as cuda;
use nemochonk_cuda::PinnedBuf;
use nemochonk_model::codebooks::bf16_to_f32;
use nemochonk_model::config::ExpertFormat;
use nemochonk_store::cpu_lane::ExpertLayout;
use nemochonk_store::{expert_forward, ExpertState, ExpertStore};
use std::collections::HashSet;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsMode {
    None,
    LastRow,
    AllRows,
}

#[derive(Clone)]
struct LookTarget {
    moe_idx: usize,
    read_logit: u64,
    pre_norm: u64,
    gate_w: u64,
    biases: u64,
}

struct CpuEntry {
    expert: u32,
    weight: f32,
}

struct PendingMoe {
    cold: Vec<(u32, Option<u64>)>,
    layer: usize,
    lookahead: Vec<(usize, Vec<u32>)>,
    cpu_lane: bool,
    gpu_counts: Vec<usize>,
    cpu_per_token: Vec<Vec<CpuEntry>>,
    cpu_pins: Vec<(u8, u32)>,
}

pub struct ForwardCtx<'a> {
    pub gpu: &'a Gpu,
    pub weights: &'a ModelWeights,
    pub scratch: &'a Scratch,
    pub states: &'a StateManager,
    pub store: &'a mut ExpertStore,
    pub hot: &'a mut HotCache,
    pub pins: &'a mut RamPins,
    pub router_event: &'a cuda::Event,
    pub lookahead_event: &'a cuda::Event,
    pub down_event: &'a cuda::Event,
    pub timers: &'a mut GpuTimers,
    pub prof: &'a mut Profiler,
    pub stats: &'a mut CacheStats,
    pub prefetch_ahead: bool,
    pub prefetch_depth: usize,
    pub cpu_lane: bool,
    pub router_host_ids: &'a PinnedBuf,
    pub router_host_weights: &'a PinnedBuf,
    pub look_host_ids: &'a [PinnedBuf; 2],
    pub look_host_weights: &'a [PinnedBuf; 2],
}

fn mapped_dev(buf: &PinnedBuf) -> EResult<u64> {
    buf.device_mapped_ptr()
        .map(|p| p.ptr as u64)
        .ok_or_else(|| "pinned router buffer is not device-mapped".into())
}

fn read_host_i32(buf: &PinnedBuf, n: usize) -> EResult<Vec<i32>> {
    let bytes = &buf.as_slice()[..n * 4];
    let mut out = Vec::with_capacity(n);
    for c in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i32);
    }
    Ok(out)
}

fn read_host_f32(buf: &PinnedBuf, n: usize) -> EResult<Vec<f32>> {
    let bytes = &buf.as_slice()[..n * 4];
    let mut out = Vec::with_capacity(n);
    for c in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

impl<'a> ForwardCtx<'a> {
    #[inline]
    fn p(&self, off: u64) -> u64 {
        self.scratch.p(off)
    }

    fn upload_u64s(&self, dst: u64, v: &[u64]) -> EResult<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                v.as_ptr() as *const u8,
                v.len() * std::mem::size_of::<u64>(),
            )
        };
        self.gpu.h2d(dst, bytes, &self.gpu.compute)
    }
    fn upload_f32s(&self, dst: u64, v: &[f32]) -> EResult<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                v.as_ptr() as *const u8,
                v.len() * std::mem::size_of::<f32>(),
            )
        };
        self.gpu.h2d(dst, bytes, &self.gpu.compute)
    }

    fn future_targets(&self, current_block: usize) -> Vec<LookTarget> {
        if !self.prefetch_ahead || self.prefetch_depth == 0 {
            return Vec::new();
        }
        let depth = self.prefetch_depth.min(2);
        let mut out = Vec::with_capacity(depth);
        for b in self.weights.blocks.iter().skip(current_block + 1) {
            if out.len() >= depth {
                break;
            }
            if let FfnWeights::Moe(m) = &b.ffn {
                out.push(LookTarget {
                    moe_idx: b.moe_index.unwrap_or(0),
                    read_logit: m.shortcut_read_logit,
                    pre_norm: m.shortcut_pre_norm,
                    gate_w: m.gate.w,
                    biases: m.router_biases,
                });
            }
        }
        out
    }

    fn prepare_moe(
        &mut self,
        rows: usize,
        moe_idx: usize,
        ids_h: &[i32],
        weights_h: &[f32],
    ) -> EResult<PendingMoe> {
        // Previous block's H2D copies are ordered before the previous W1/W2 by
        // compute.wait_event; the router event wait already proved they finished.
        self.pins.release(self.store, true)?;
        let ids_u32: Vec<u32> = ids_h.iter().map(|&e| e as u32).collect();
        for &e in ids_h {
            if e < 0 || e as usize >= 512 {
                return Err(format!("router produced invalid expert id {e}").into());
            }
        }
        self.store.record_access(moe_idx, &ids_u32);
        let rec_len = self.store.header().layers[moe_idx].record_size as usize;
        let class = self.store.ledger().class_of_layer(moe_idx);
        let mut record_addrs = vec![0u64; rows * TOPK];
        let mut h_addrs = vec![0u64; rows * TOPK];
        let mut gpu_weights = vec![0f32; rows * TOPK];
        let h_rot_base = self.p(self.scratch.layout.moe_h_rot);
        let mut cold: Vec<(u32, Option<u64>)> = Vec::new();
        let mut cold_seen: HashSet<u32> = HashSet::new();
        let mut gpu_counts = vec![0usize; rows];
        let mut cpu_per_token: Vec<Vec<CpuEntry>> = (0..rows).map(|_| Vec::new()).collect();
        let mut cpu_pins: Vec<(u8, u32)> = Vec::new();
        let mut pinned_seen: HashSet<(u8, u32)> = HashSet::new();

        for idx in 0..rows * TOPK {
            let m = idx / TOPK;
            let e_i = ids_h[idx];
            let e = e_i as usize;
            let weight = weights_h[idx];
            self.stats.requests += 1;
            if let Some(slot) = self.hot.get(moe_idx, e) {
                self.hot.reserve(moe_idx, e)?;
                self.stats.vram_hits += 1;
                let dst_idx = if self.cpu_lane {
                    let d = gpu_counts[m];
                    gpu_counts[m] += 1;
                    m * TOPK + d
                } else {
                    idx
                };
                record_addrs[dst_idx] = self.hot.slot_ptr(moe_idx, slot);
                h_addrs[dst_idx] = h_rot_base + (dst_idx * HIDDEN * 4) as u64;
                gpu_weights[dst_idx] = weight;
                continue;
            }
            if self.cpu_lane {
                self.stats.cpu_lane_experts += 1;
                match self.store.state(moe_idx, e) {
                    ExpertState::Ram(ram_slot) => {
                        if self.store.pin_ram_slot(class, ram_slot)? {
                            if pinned_seen.insert((class as u8, ram_slot)) {
                                cpu_pins.push((class as u8, ram_slot));
                            }
                        }
                        self.stats.ram_hits += 1;
                        cpu_per_token[m].push(CpuEntry {
                            expert: e_i as u32,
                            weight,
                        });
                    }
                    ExpertState::NvmeOnly | ExpertState::InFlightNvme(_) => {
                        self.stats.nvme_misses += 1;
                        cpu_per_token[m].push(CpuEntry {
                            expert: e_i as u32,
                            weight,
                        });
                        if cold_seen.insert(e_i as u32) {
                            cold.push((e_i as u32, None));
                        }
                    }
                    ExpertState::Vram(_) | ExpertState::InFlightDma(_) => {
                        return Err(format!(
                            "unexpected store state for layer {moe_idx} expert {e}"
                        )
                        .into());
                    }
                }
                continue;
            }
            // Pure GPU/PCIe path: stage non-hot experts into exact-class VRAM slots.
            match self.store.state(moe_idx, e) {
                ExpertState::Ram(ram_slot) => {
                    let slot = self.hot.reserve(moe_idx, e)?;
                    if !self.store.pin_ram_slot(class, ram_slot)? {
                        return Err("failed to pin resident RAM slot".into());
                    }
                    self.pins.add(class, ram_slot);
                    let src_addr = self.store.ram_slot_addr(class, ram_slot)? as u64;
                    let src = unsafe {
                        std::slice::from_raw_parts(src_addr as *const u8, rec_len)
                    };
                    self.gpu.h2d(self.hot.slot_ptr(moe_idx, slot), src, &self.gpu.dma)?;
                    self.stats.ram_hits += 1;
                    self.stats.dma_bytes += rec_len as u64;
                    record_addrs[idx] = self.hot.slot_ptr(moe_idx, slot);
                    h_addrs[idx] = h_rot_base + (idx * HIDDEN * 4) as u64;
                    gpu_weights[idx] = weight;
                }
                ExpertState::NvmeOnly | ExpertState::InFlightNvme(_) => {
                    let slot = self.hot.reserve(moe_idx, e)?;
                    let slot_ptr = self.hot.slot_ptr(moe_idx, slot);
                    if cold_seen.insert(e_i as u32) {
                        cold.push((e_i as u32, Some(slot_ptr)));
                    }
                    self.stats.nvme_misses += 1;
                    record_addrs[idx] = slot_ptr;
                    h_addrs[idx] = h_rot_base + (idx * HIDDEN * 4) as u64;
                    gpu_weights[idx] = weight;
                }
                ExpertState::Vram(_) | ExpertState::InFlightDma(_) => {
                    return Err(format!(
                        "unexpected store state for layer {moe_idx} expert {e}"
                    )
                    .into());
                }
            }
        }
        self.upload_u64s(self.p(self.scratch.layout.moe_record_addrs), &record_addrs)?;
        self.upload_u64s(self.p(self.scratch.layout.moe_h_addrs), &h_addrs)?;
        self.upload_f32s(self.p(self.scratch.layout.moe_weights_dev), &gpu_weights)?;
        Ok(PendingMoe {
            cold,
            layer: moe_idx,
            lookahead: Vec::new(),
            cpu_lane: self.cpu_lane,
            gpu_counts,
            cpu_per_token,
            cpu_pins,
        })
    }

    fn pump_store(&mut self, pending: &mut PendingMoe, remaining: &[(u32, Option<u64>)]) -> EResult<()> {
        let qd = self.store.io_queue_depth();
        if self.store.pending_nvme() < qd {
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
                let _ = self.store.submit_prefetch(pending.layer, &to_resubmit)?;
            }
        }
        for (layer, list) in &pending.lookahead {
            if self.store.pending_nvme() >= qd {
                break;
            }
            let to_resubmit: Vec<u32> = list
                .iter()
                .copied()
                .filter(|e| {
                    matches!(
                        self.store.state(*layer, *e as usize),
                        ExpertState::NvmeOnly
                    )
                })
                .collect();
            if !to_resubmit.is_empty() {
                let _ = self.store.submit_prefetch(*layer, &to_resubmit)?;
            }
        }
        Ok(())
    }

    fn finish_moe(&mut self, pending: &mut PendingMoe, _rows: usize) -> EResult<()> {
        let rec_len = self.store.header().layers[pending.layer].record_size as usize;
        let class = self.store.ledger().class_of_layer(pending.layer);
        let mut remaining = std::mem::take(&mut pending.cold);
        let mut guard = 0usize;
        while !remaining.is_empty() {
            guard += 1;
            if guard > 200_000 {
                return Err("NVMe cold wait exceeded iteration limit".into());
            }
            let mut next = Vec::with_capacity(remaining.len());
            for (e, dest) in remaining {
                match self.store.state(pending.layer, e as usize) {
                    ExpertState::Ram(ram_slot) => match dest {
                        Some(slot_ptr) => {
                            if !self.store.pin_ram_slot(class, ram_slot)? {
                                return Err("failed to pin RAM slot for DMA copy".into());
                            }
                            self.pins.add(class, ram_slot);
                            let src_addr = self.store.ram_slot_addr(class, ram_slot)? as u64;
                            let src = unsafe {
                                std::slice::from_raw_parts(src_addr as *const u8, rec_len)
                            };
                            self.gpu.h2d(slot_ptr, src, &self.gpu.dma)?;
                            self.stats.dma_bytes += rec_len as u64;
                        }
                        None => {
                            if !self.store.pin_ram_slot(class, ram_slot)? {
                                return Err("failed to pin RAM slot for CPU lane".into());
                            }
                            if !pending.cpu_pins.contains(&(class as u8, ram_slot)) {
                                pending.cpu_pins.push((class as u8, ram_slot));
                            }
                        }
                    },
                    _ => next.push((e, dest)),
                }
            }
            remaining = next;
            if remaining.is_empty() {
                break;
            }
            self.pump_store(pending, &remaining)?;
            if self.store.pending_nvme() == 0 {
                std::thread::sleep(std::time::Duration::from_micros(25));
                continue;
            }
            let t = Instant::now();
            let rep = self.store.wait_completions()?;
            if rep.nvme_completed > 0 {
                self.stats.nvme_bytes += rep.nvme_completed as u64 * rec_len as u64;
            }
            if self.prof.enabled {
                self.prof.add(Phase::NvmeWait, t.elapsed());
            }
        }
        if !self.pins.is_empty() {
            self.pins.arm(&self.gpu.dma)?;
            if self.prof.enabled {
                let s = self.timers.begin(&self.gpu.compute);
                self.gpu.compute.wait_event(self.pins.event())?;
                if let Some(s) = s {
                    self.timers.end(Phase::PcieDmaWait, s, &self.gpu.compute);
                }
            } else {
                self.gpu.compute.wait_event(self.pins.event())?;
            }
        }
        Ok(())
    }

    fn prepare_and_submit_moe(
        &mut self,
        moe_idx: usize,
        ids_h: &[i32],
        weights_h: &[f32],
        targets: &[LookTarget],
        rows: usize,
    ) -> EResult<PendingMoe> {
        let t_prep = if self.prof.enabled {
            Some(Instant::now())
        } else {
            None
        };
        let mut pending = self.prepare_moe(rows, moe_idx, ids_h, weights_h)?;
        if !targets.is_empty() {
            if self.prof.enabled {
                let tw = Instant::now();
                self.lookahead_event.synchronize()?;
                self.prof.add(Phase::RouterHostWait, tw.elapsed());
            } else {
                self.lookahead_event.synchronize()?;
            }
            for (d, t) in targets.iter().enumerate().take(2) {
                let ids = read_host_i32(&self.look_host_ids[d], rows * TOPK)?;
                let mut seen = HashSet::new();
                let mut cold = Vec::new();
                for e in ids {
                    if e < 0 || e as usize >= 512 {
                        return Err("lookahead router produced invalid expert id".into());
                    }
                    let eu = e as usize;
                    if seen.insert(eu)
                        && matches!(self.store.state(t.moe_idx, eu), ExpertState::NvmeOnly)
                    {
                        cold.push(e as u32);
                    }
                }
                if !cold.is_empty() {
                    pending.lookahead.push((t.moe_idx, cold));
                }
            }
        }
        // Fire current block cold reads first, then lookahead reads in leftover QD.
        if !pending.cold.is_empty() {
            let ids: Vec<u32> = pending.cold.iter().map(|(e, _)| *e).collect();
            let _ = self.store.submit_prefetch(moe_idx, &ids)?;
        }
        let qd = self.store.io_queue_depth();
        for (layer, list) in &pending.lookahead {
            if self.store.pending_nvme() >= qd {
                break;
            }
            let _ = self.store.submit_prefetch(*layer, list)?;
        }
        if let Some(t) = t_prep {
            self.prof.add(Phase::HostPrep, t.elapsed());
        }
        Ok(pending)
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
            dsa.wq.w, dsa.wq.scale, self.p(lay.x_attn), self.p(lay.dsa_q), rows, 4096, DIM, false,
        )?;
        self.gpu.int8_linear(
            dsa.wk.w, dsa.wk.scale, self.p(lay.x_attn), self.p(lay.dsa_k), rows, 256, DIM, false,
        )?;
        self.gpu.int8_linear(
            dsa.wv.w, dsa.wv.scale, self.p(lay.x_attn), self.p(lay.dsa_v), rows, 256, DIM, false,
        )?;
        self.gpu.layer_norm_bf16(
            self.p(lay.x_attn), dsa.q_norm_w, dsa.q_norm_b, self.p(lay.x_aux), rows, DIM, 1e-6,
        )?;
        self.gpu.int8_linear(
            dsa.wq_b.w, dsa.wq_b.scale, self.p(lay.x_aux), self.p(lay.dsa_qidx), rows, 512, DIM, false,
        )?;
        self.gpu.bf16_linear(
            dsa.wk_idx.w, self.p(lay.x_attn), self.p(lay.dsa_idx_wk), rows, 128, DIM, false,
        )?;
        self.gpu.bf16_linear(
            dsa.wproj.w, self.p(lay.x_attn), self.p(lay.dsa_idx_wp), rows, 4, DIM, false,
        )?;
        self.gpu.concat_132_bf16(
            self.p(lay.dsa_idx_wk), self.p(lay.dsa_idx_wp), self.p(lay.dsa_kw), rows,
        )?;
        let cp = self.states.kv_ptr(cache_idx);
        self.gpu.dsa_kv_append(
            self.p(lay.dsa_k), self.p(lay.dsa_v), cp.k_q, cp.k_s, cp.v_q, cp.v_s, pos0, rows,
        )?;
        self.gpu.dsa_indexer_k_append(
            self.p(lay.dsa_kw), dsa.k_norm_w, dsa.k_norm_b, cp.idx, pos0, rows,
        )?;
        for i in 0..rows {
            let pos = pos0 + i;
            let n_keys = pos + 1;
            let q_idx_ptr = self.p(lay.dsa_qidx) + (i * 512 * 2) as u64;
            let w_h_ptr = self.p(lay.dsa_kw) + (i * 132 * 2 + 128 * 2) as u64;
            self.gpu.dsa_indexer_scores(
                q_idx_ptr, w_h_ptr, cp.idx, n_keys, pos, self.p(lay.dsa_scores),
            )?;
            let (idx_ptr, n_attend) = if n_keys > 2048 {
                self.gpu.dsa_indexer_topk(
                    self.p(lay.dsa_scores), n_keys, 2048, self.p(lay.dsa_topk),
                )?;
                (self.p(lay.dsa_topk), 2048usize)
            } else {
                (0u64, n_keys)
            };
            let q_ptr = self.p(lay.dsa_q) + (i * 4096 * 2) as u64;
            let out_ptr = self.p(lay.dsa_attn) + (i * 4096 * 2) as u64;
            self.gpu.dsa_mqa_attn(
                q_ptr, cp.k_q, cp.k_s, cp.v_q, cp.v_s, idx_ptr, n_attend, out_ptr,
            )?;
        }
        self.gpu.int8_linear(
            dsa.wo.w, dsa.wo.scale, self.p(lay.dsa_attn), self.p(lay.trunk_out), rows, DIM, 4096, false,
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
            gdp.wq.w, gdp.wq.scale, self.p(lay.x_attn), self.p(lay.gdp_q), rows, 3072, DIM, false,
        )?;
        self.gpu.int8_linear(
            gdp.wk.w, gdp.wk.scale, self.p(lay.x_attn), self.p(lay.gdp_k), rows, 9216, DIM, false,
        )?;
        self.gpu.int8_linear(
            gdp.wv.w, gdp.wv.scale, self.p(lay.x_attn), self.p(lay.gdp_v), rows, 4608, DIM, false,
        )?;
        self.gpu.int8_linear(
            gdp.wo_gate.w, gdp.wo_gate.scale, self.p(lay.x_attn), self.p(lay.gdp_gate), rows, 1536, DIM, false,
        )?;
        self.gpu.bf16_linear(
            gdp.w_decay.w, self.p(lay.x_attn), self.p(lay.gdp_decay), rows, 24, DIM, true,
        )?;
        self.gpu.bf16_linear(
            gdp.w_beta.w, self.p(lay.x_attn), self.p(lay.gdp_beta), rows, 72, DIM, true,
        )?;
        let gs = self.states.gdp_ptr(gdp_idx);
        let sp = if save_snapshots {
            if rows > MAX_VERIFY {
                return Err("GDP snapshot rows exceed MAX_VERIFY".into());
            }
            self.states.snap_ptr(gdp_idx).ok_or("GDP snapshots not allocated")?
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
            self.p(lay.gdp_q), gdp.q_conv, self.p(lay.gdp_q_conv), gs.q_conv,
            if snap { sp.q_conv } else { 0 }, rows, 3072,
        )?;
        self.gpu.gdp_conv1d_silu(
            self.p(lay.gdp_k), gdp.k_conv, self.p(lay.gdp_k_conv), gs.k_conv,
            if snap { sp.k_conv } else { 0 }, rows, 9216,
        )?;
        self.gpu.gdp_conv1d_silu(
            self.p(lay.gdp_v), gdp.v_conv, self.p(lay.gdp_v_conv), gs.v_conv,
            if snap { sp.v_conv } else { 0 }, rows, 4608,
        )?;
        self.gpu.gdp_delta_h3_gate_norm(
            self.p(lay.gdp_q_conv), self.p(lay.gdp_k_conv), self.p(lay.gdp_v_conv),
            self.p(lay.gdp_gate), self.p(lay.gdp_decay), self.p(lay.gdp_beta),
            gdp.a_log, gdp.dt_bias, gdp.o_norm, gs.s, if snap { sp.s } else { 0 },
            self.p(lay.gdp_z), rows,
        )?;
        self.gpu.int8_linear(
            gdp.wo.w, gdp.wo.scale, self.p(lay.gdp_z), self.p(lay.trunk_out), rows, DIM, 1536, false,
        )?;
        Ok(())
    }

    fn compute_logits(&self, rows: usize, mode: LogitsMode) -> EResult<()> {
        let lay = self.scratch.layout;
        let out = self.weights.output;
        match mode {
            LogitsMode::None => Ok(()),
            LogitsMode::LastRow => {
                let h_ptr = self.p(lay.h_final) + ((rows - 1) * DIM * 2) as u64;
                self.gpu.int8_linear(
                    out.w, out.scale, h_ptr, self.p(lay.logits), 1, VOCAB, DIM, true,
                )
            }
            LogitsMode::AllRows => {
                if rows > LOGIT_ROWS {
                    return Err("LogitsMode::AllRows exceeds LOGIT_ROWS".into());
                }
                self.gpu.int8_linear(
                    out.w, out.scale, self.p(lay.h_final), self.p(lay.logits), rows, VOCAB, DIM, true,
                )
            }
        }
    }

    fn dense_ffn(&self, df: &DenseFfn, rows: usize) -> EResult<()> {
        let lay = self.scratch.layout;
        self.gpu.int8_linear(
            df.w1.w, df.w1.scale, self.p(lay.x_ffn), self.p(lay.dense_h), rows, 12288, DIM, false,
        )?;
        self.gpu.clamped_relu2_inplace(self.p(lay.dense_h), rows * 12288)?;
        self.gpu.int8_linear(
            df.w2.w, df.w2.scale, self.p(lay.dense_h), self.p(lay.trunk_out), rows, DIM, 12288, false,
        )?;
        Ok(())
    }

    fn moe_experts_compute_gpu(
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
            let w2_weight_off = meta.w1_weight_bytes as usize + meta.w1_scale_bytes as usize;
            let w2_scale_off = w2_weight_off + meta.w2_weight_bytes as usize;
            (w1_fmt, w2_weight_off, w2_scale_off)
        };
        let rec = self.p(lay.moe_record_addrs);
        let h_addrs = self.p(lay.moe_h_addrs);
        let wdev = self.p(lay.moe_weights_dev);
        let hrot = self.p(lay.moe_h_rot);
        match w1_fmt {
            ExpertFormat::AbsVq4d256 => {
                self.gpu.w1_absvq4d_multi(self.p(lay.moe_z_rot), rec, hrot, rows, TOPK)?;
            }
            ExpertFormat::Mxfp4 => {
                self.gpu.w1_mxfp4_multi(self.p(lay.moe_z), rec, hrot, rows, TOPK)?;
            }
            other => return Err(format!("unsupported main W1 format {other:?}").into()),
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
            self.p(lay.moe_z_out), moe.routed_norm, self.p(lay.moe_z_norm), rows, LATENT, 1e-5,
        )?;
        self.gpu.int8_linear(
            moe.up.w, moe.up.scale, self.p(lay.moe_z_norm), self.p(lay.moe_routed_out),
            rows, DIM, LATENT, false,
        )?;
        let conn = block.ffn_conn.unwrap().conn;
        self.gpu.wide_write_f32(
            self.p(lay.streams), conn.write, conn.retention,
            self.p(lay.moe_routed_out), self.p(lay.moe_shared_out), self.p(lay.streams),
            rows, DIM, 0.1,
        )?;
        Ok(())
    }

    fn moe_experts_compute_hybrid(
        &mut self,
        block: &crate::weights::BlockWeights,
        moe: &MoeWeights,
        pending: &mut PendingMoe,
        rows: usize,
    ) -> EResult<()> {
        let moe_idx = block.moe_index.unwrap_or(0);
        let lay = self.scratch.layout;
        let (w1_fmt, w2_weight_off, w2_scale_off) = {
            let meta = &self.store.header().layers[moe_idx];
            let w1_fmt = ExpertFormat::from_u32(meta.format_w1)?;
            let w2_weight_off = meta.w1_weight_bytes as usize + meta.w1_scale_bytes as usize;
            let w2_scale_off = w2_weight_off + meta.w2_weight_bytes as usize;
            (w1_fmt, w2_weight_off, w2_scale_off)
        };
        // Zero z_out then accumulate GPU hot experts with add_existing=true.
        self.gpu.zero_f32(self.p(lay.moe_z_out), rows * LATENT)?;
        let rec = self.p(lay.moe_record_addrs);
        let h_addrs = self.p(lay.moe_h_addrs);
        let wdev = self.p(lay.moe_weights_dev);
        let hrot = self.p(lay.moe_h_rot);
        for m in 0..rows {
            let e_gpu = pending.gpu_counts[m];
            if e_gpu == 0 {
                continue;
            }
            let rec_m = rec + (m * TOPK * 8) as u64;
            let h_m = hrot + (m * TOPK * HIDDEN * 4) as u64;
            match w1_fmt {
                ExpertFormat::AbsVq4d256 => {
                    self.gpu.w1_absvq4d_multi(
                        self.p(lay.moe_z_rot) + (m * LATENT * 4) as u64,
                        rec_m, h_m, 1, e_gpu,
                    )?;
                }
                ExpertFormat::Mxfp4 => {
                    self.gpu.w1_mxfp4_multi(
                        self.p(lay.moe_z) + (m * LATENT * 2) as u64,
                        rec_m, h_m, 1, e_gpu,
                    )?;
                }
                other => return Err(format!("unsupported main W1 format {other:?}").into()),
            }
            self.gpu.w2_absvq8d16_multi(
                h_addrs + (m * TOPK * 8) as u64,
                rec_m,
                wdev + (m * TOPK * 4) as u64,
                e_gpu,
                w2_weight_off,
                w2_scale_off,
                self.p(lay.moe_z_out) + (m * LATENT * 4) as u64,
                true,
            )?;
        }

        let has_cpu = pending.cpu_per_token.iter().any(|v| !v.is_empty());
        if has_cpu {
            // D2H z on the DMA stream after down_proj/fwht (does not wait attention).
            self.gpu.dma.wait_event(self.down_event)?;
            let mut z_bytes = vec![0u8; rows * LATENT * 2];
            self.gpu.d2h(&mut z_bytes, self.p(lay.moe_z), &self.gpu.dma)?;
            self.gpu.dma.synchronize()?;
            let mut z_f32 = vec![0f32; rows * LATENT];
            for i in 0..rows * LATENT {
                let bits = u16::from_le_bytes([z_bytes[2 * i], z_bytes[2 * i + 1]]);
                z_f32[i] = bf16_to_f32(bits);
            }
            let layout = ExpertLayout::from_layer_meta(&self.store.header().layers[moe_idx])?;
            let class = self.store.ledger().class_of_layer(moe_idx);
            let rec_len = self.store.header().layers[moe_idx].record_size as usize;
            let mut y = vec![0f32; LATENT];
            let mut h_scratch = vec![0f32; HIDDEN];
            let mut cpu_out = vec![0f32; rows * LATENT];
            for m in 0..rows {
                if pending.cpu_per_token[m].is_empty() {
                    continue;
                }
                let z_row = &z_f32[m * LATENT..(m + 1) * LATENT];
                for entry in &pending.cpu_per_token[m] {
                    let ram_slot = match self.store.state(moe_idx, entry.expert as usize) {
                        ExpertState::Ram(s) => s,
                        other => {
                            return Err(format!(
                                "CPU lane expert {} not RAM-resident: {:?}",
                                entry.expert, other
                            )
                            .into());
                        }
                    };
                    let src_addr = self.store.ram_slot_addr(class, ram_slot)? as u64;
                    let rec_slice = unsafe {
                        std::slice::from_raw_parts(src_addr as *const u8, rec_len)
                    };
                    expert_forward(rec_slice, &layout, z_row, &mut y, &mut h_scratch)?;
                    for j in 0..LATENT {
                        cpu_out[m * LATENT + j] += entry.weight * y[j];
                    }
                }
            }
            // Upload CPU partial and add it to z_out on the compute stream.
            let cpu_bytes = unsafe {
                std::slice::from_raw_parts(
                    cpu_out.as_ptr() as *const u8,
                    cpu_out.len() * 4,
                )
            };
            self.gpu.h2d(self.p(lay.moe_cpu_out), cpu_bytes, &self.gpu.compute)?;
            self.gpu.add_f32(
                self.p(lay.moe_z_out), self.p(lay.moe_cpu_out), self.p(lay.moe_z_out),
                rows * LATENT,
            )?;
            for (class_b, slot) in pending.cpu_pins.drain(..) {
                self.store.unpin_ram_slot(class_b as usize, slot)?;
            }
        }

        self.gpu.rms_norm_f32_to_bf16(
            self.p(lay.moe_z_out), moe.routed_norm, self.p(lay.moe_z_norm), rows, LATENT, 1e-5,
        )?;
        self.gpu.int8_linear(
            moe.up.w, moe.up.scale, self.p(lay.moe_z_norm), self.p(lay.moe_routed_out),
            rows, DIM, LATENT, false,
        )?;
        let conn = block.ffn_conn.unwrap().conn;
        self.gpu.wide_write_f32(
            self.p(lay.streams), conn.write, conn.retention,
            self.p(lay.moe_routed_out), self.p(lay.moe_shared_out), self.p(lay.streams),
            rows, DIM, 0.1,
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
        if self.prof.enabled {
            self.timers.reset();
        }
        let lay = self.scratch.layout;
        self.gpu.embed_to_streams_f32(self.p(lay.embed), self.p(lay.streams), rows, DIM)?;
        let router_ids_dev = mapped_dev(self.router_host_ids)?;
        let router_w_dev = mapped_dev(self.router_host_weights)?;
        let look_ids_dev = [
            mapped_dev(&self.look_host_ids[0])?,
            mapped_dev(&self.look_host_ids[1])?,
        ];
        let look_w_dev = [
            mapped_dev(&self.look_host_weights[0])?,
            mapped_dev(&self.look_host_weights[1])?,
        ];
        let nblocks = self.weights.blocks.len();
        for bi in 0..nblocks {
            let block = self.weights.blocks[bi].clone();
            // ---- router / wide-read phase ----
            let r_start = if self.prof.enabled {
                self.timers.begin(&self.gpu.compute)
            } else {
                None
            };
            self.gpu.wide_read_f32(
                self.p(lay.streams), block.attention.conn.read, block.attention.norm_w,
                self.p(lay.x_attn), rows, DIM, 1e-5,
            )?;
            let has_moe = matches!(block.ffn, FfnWeights::Moe(_));
            let mut pending_opt: Option<PendingMoe> = None;
            if has_moe {
                let moe = match &block.ffn {
                    FfnWeights::Moe(m) => m.clone(),
                    _ => unreachable!(),
                };
                let moe_idx = block.moe_index.unwrap_or(0);
                self.gpu.wide_read_f32(
                    self.p(lay.streams), moe.shortcut_read_logit, moe.shortcut_pre_norm,
                    self.p(lay.x_sc), rows, DIM, 1e-5,
                )?;
                // Parallel gate GEMV + tiny selection kernel -> mapped host buffers.
                self.gpu.bf16_linear(
                    moe.gate.w, self.p(lay.x_sc), self.p(lay.router_logits),
                    rows, 512, DIM, true,
                )?;
                self.gpu.router_select_from_logits(
                    self.p(lay.router_logits), moe.router_biases,
                    router_ids_dev, router_w_dev, self.scratch.counters(),
                    rows, moe_idx as i32, 3.16,
                )?;
                self.router_event.record(&self.gpu.compute)?;
                // Down projection + H_256 queued after select so GPU works while host wakes.
                self.gpu.int8_linear(
                    moe.down.w, moe.down.scale, self.p(lay.x_sc), self.p(lay.moe_z),
                    rows, LATENT, DIM, false,
                )?;
                let w1_fmt = ExpertFormat::from_u32(self.store.header().layers[moe_idx].format_w1)?;
                if w1_fmt != ExpertFormat::Mxfp4 {
                    self.gpu.fwht_256_vec(
                        self.p(lay.moe_z), self.p(lay.moe_z_rot), rows, LATENT,
                    )?;
                }
                if self.cpu_lane {
                    self.down_event.record(&self.gpu.compute)?;
                }
                // Lookahead gate routers for next 1-2 MoE layers on S_b.
                let targets = self.future_targets(block.block_index);
                let mut any_look = false;
                for (d, t) in targets.iter().enumerate().take(2) {
                    self.gpu.wide_read_f32(
                        self.p(lay.streams), t.read_logit, t.pre_norm,
                        self.p(lay.look_x), rows, DIM, 1e-5,
                    )?;
                    self.gpu.bf16_linear(
                        t.gate_w, self.p(lay.look_x), self.p(lay.router_logits),
                        rows, 512, DIM, true,
                    )?;
                    self.gpu.router_select_from_logits(
                        self.p(lay.router_logits), t.biases,
                        look_ids_dev[d], look_w_dev[d], 0,
                        rows, t.moe_idx as i32, 3.16,
                    )?;
                    any_look = true;
                }
                if any_look {
                    self.lookahead_event.record(&self.gpu.compute)?;
                }
                if let Some(s) = r_start {
                    self.timers.end(Phase::RouterNorm, s, &self.gpu.compute);
                }
                // Event wait instead of full cuStreamSynchronize; read mapped pinned host memory.
                if self.prof.enabled {
                    let t = Instant::now();
                    self.router_event.synchronize()?;
                    self.prof.add(Phase::RouterHostWait, t.elapsed());
                } else {
                    self.router_event.synchronize()?;
                }
                let ids_h = read_host_i32(self.router_host_ids, rows * TOPK)?;
                let weights_h = read_host_f32(self.router_host_weights, rows * TOPK)?;
                pending_opt = Some(self.prepare_and_submit_moe(
                    moe_idx, &ids_h, &weights_h, &targets, rows,
                )?);
            } else if let Some(s) = r_start {
                self.timers.end(Phase::RouterNorm, s, &self.gpu.compute);
            }

            // ---- dense trunk / mixer + shared or dense FFN ----
            let d_start = if self.prof.enabled {
                self.timers.begin(&self.gpu.compute)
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
                self.p(lay.streams), conn_a.write, conn_a.retention,
                self.p(lay.trunk_out), 0, self.p(lay.streams), rows, DIM, 0.1,
            )?;
            match &block.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense(df) => {
                    let ffn = block.ffn_conn.unwrap();
                    self.gpu.wide_read_f32(
                        self.p(lay.streams), ffn.conn.read, ffn.norm_w,
                        self.p(lay.x_ffn), rows, DIM, 1e-5,
                    )?;
                    self.dense_ffn(df, rows)?;
                    self.gpu.wide_write_f32(
                        self.p(lay.streams), ffn.conn.write, ffn.conn.retention,
                        self.p(lay.trunk_out), 0, self.p(lay.streams), rows, DIM, 0.1,
                    )?;
                }
                FfnWeights::Moe(moe) => {
                    let ffn = block.ffn_conn.unwrap();
                    self.gpu.wide_read_f32(
                        self.p(lay.streams), ffn.conn.read, ffn.norm_w,
                        self.p(lay.x_ffn), rows, DIM, 1e-5,
                    )?;
                    self.gpu.int8_linear(
                        moe.shared_w1.w, moe.shared_w1.scale, self.p(lay.x_ffn),
                        self.p(lay.moe_shared_h), rows, HIDDEN, DIM, false,
                    )?;
                    self.gpu.clamped_relu2_inplace(self.p(lay.moe_shared_h), rows * HIDDEN)?;
                    self.gpu.int8_linear(
                        moe.shared_w2.w, moe.shared_w2.scale, self.p(lay.moe_shared_h),
                        self.p(lay.moe_shared_out), rows, DIM, HIDDEN, false,
                    )?;
                }
            }
            if let Some(s) = d_start {
                self.timers.end(Phase::DenseTrunk, s, &self.gpu.compute);
            }

            // ---- MoE store waits + expert compute + wide FFN write ----
            if let (Some(mut pending), FfnWeights::Moe(moe)) = (pending_opt, &block.ffn) {
                self.finish_moe(&mut pending, rows)?;
                let v_start = if self.prof.enabled {
                    self.timers.begin(&self.gpu.compute)
                } else {
                    None
                };
                let moe_c = moe.clone();
                if pending.cpu_lane {
                    self.moe_experts_compute_hybrid(&block, &moe_c, &mut pending, rows)?;
                } else {
                    self.moe_experts_compute_gpu(&block, &moe_c, rows)?;
                }
                if let Some(s) = v_start {
                    self.timers.end(Phase::VramMoe, s, &self.gpu.compute);
                }
            }
            if self.prof.enabled {
                self.prof.sample_headroom();
            }
        }

        let o_start = if self.prof.enabled {
            self.timers.begin(&self.gpu.compute)
        } else {
            None
        };
        let ro = self.weights.readout;
        self.gpu.wide_read_f32(
            self.p(lay.streams), ro.conn.read, ro.norm_w,
            self.p(lay.h_final), rows, DIM, 1e-5,
        )?;
        self.compute_logits(rows, logits_mode)?;
        if let Some(s) = o_start {
            self.timers.end(Phase::DenseTrunk, s, &self.gpu.compute);
        }
        Ok(())
    }

    /// MTP single-layer forward over `rows` tokens paired with `h_in`.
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
            self.gpu.h2d(self.p(lay.embed) + (m * row_bytes) as u64, src, &self.gpu.compute)?;
        }
        self.gpu.mtp_embed_concat_norm(
            self.p(lay.embed), h_in, mtp.mtp_norm_e, mtp.mtp_norm_h,
            self.p(lay.mtp_concat), rows, DIM, 1e-5,
        )?;
        self.gpu.int8_linear(
            mtp.mtp_linear.w, mtp.mtp_linear.scale, self.p(lay.mtp_concat),
            self.p(lay.mtp_h0), rows, DIM, 2 * DIM, false,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h0), mtp.attention_norm, self.p(lay.x_attn), rows, DIM, 1e-5,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h0), mtp.shortcut_pre_norm, self.p(lay.x_sc), rows, DIM, 1e-5,
        )?;
        let moe = &mtp.moe;
        let router_ids_dev = mapped_dev(self.router_host_ids)?;
        let router_w_dev = mapped_dev(self.router_host_weights)?;
        self.gpu.bf16_linear(
            moe.gate.w, self.p(lay.x_sc), self.p(lay.router_logits), rows, 512, DIM, true,
        )?;
        self.gpu.router_select_from_logits(
            self.p(lay.router_logits), moe.router_biases,
            router_ids_dev, router_w_dev, 0, rows, -1, 3.16,
        )?;
        self.router_event.record(&self.gpu.compute)?;
        self.gpu.int8_linear(
            moe.down.w, moe.down.scale, self.p(lay.x_sc), self.p(lay.moe_z),
            rows, LATENT, DIM, false,
        )?;
        self.gpu.fwht_256_vec(self.p(lay.moe_z), self.p(lay.moe_z_rot), rows, LATENT)?;
        self.router_event.synchronize()?;
        let ids_h = read_host_i32(self.router_host_ids, rows * TOPK)?;
        let weights_h = read_host_f32(self.router_host_weights, rows * TOPK)?;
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
        self.forward_dsa(&mtp.dsa, crate::state::DSA_MTP_LAYER, mtp_pos0, rows)?;
        self.gpu.vec_add_bf16(
            self.p(lay.mtp_h0), self.p(lay.trunk_out), self.p(lay.mtp_h1), rows * DIM,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h1), mtp.ffn_norm, self.p(lay.x_ffn), rows, DIM, 1e-5,
        )?;
        self.gpu.int8_linear(
            moe.shared_w1.w, moe.shared_w1.scale, self.p(lay.x_ffn),
            self.p(lay.moe_shared_h), rows, HIDDEN, DIM, false,
        )?;
        self.gpu.clamped_relu2_inplace(self.p(lay.moe_shared_h), rows * HIDDEN)?;
        self.gpu.int8_linear(
            moe.shared_w2.w, moe.shared_w2.scale, self.p(lay.moe_shared_h),
            self.p(lay.moe_shared_out), rows, DIM, HIDDEN, false,
        )?;
        let rec = self.p(lay.moe_record_addrs);
        let haddrs = self.p(lay.moe_h_addrs);
        let wdev = self.p(lay.moe_weights_dev);
        self.gpu.w1_absvq8d256_multi(self.p(lay.moe_z_rot), rec, hrot, rows, TOPK)?;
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
            self.p(lay.moe_z_out), moe.routed_norm, self.p(lay.moe_z_norm), rows, LATENT, 1e-5,
        )?;
        self.gpu.int8_linear(
            moe.up.w, moe.up.scale, self.p(lay.moe_z_norm), self.p(lay.moe_routed_out),
            rows, DIM, LATENT, false,
        )?;
        self.gpu.vec_add3_bf16(
            self.p(lay.mtp_h1), self.p(lay.moe_routed_out), self.p(lay.moe_shared_out),
            self.p(lay.mtp_h2), rows * DIM,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h2), mtp.mtp_norm, self.p(lay.mtp_h_out), rows, DIM, 1e-5,
        )?;
        if compute_logits {
            let h_last = self.p(lay.mtp_h_out) + ((rows - 1) * DIM * 2) as u64;
            self.gpu.int8_linear(
                self.weights.output.w, self.weights.output.scale, h_last,
                self.p(lay.logits), 1, VOCAB, DIM, true,
            )?;
        }
        Ok(())
    }
}
