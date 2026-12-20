//! Cross an MoE boundary once per chunk: finish the previous residual, run
//! intervening dense blocks, then route and mix the next block. The only
//! state spilled across its expert pass is the FP32 streams and BF16 shared
//! delta. GDP and DSA see exactly the original chunk boundaries and order.

use super::{mapped_dev, projection_spans, ForwardCtx, GroupChunkSpec, LayerPins, UnionBuffers};
use crate::ops::EResult;
use crate::profiler::Phase;
use crate::scratch::{DIM, LATENT, PREFILL_FIFO_WAVES, PREFILL_WAVE_SLOTS, TOPK};
use crate::staging::{GroupEntry, HostGroup};
use crate::weights::FfnWeights;
use nemochonk_model::config::ExpertFormat;
use nemochonk_store::ExpertState;
use smallvec::SmallVec;
use std::time::Instant;

impl ForwardCtx<'_> {
    /// Each routed expert in the prefix is a guaranteed member of this
    /// union. Leave a full wave of FIFO headroom for the suffix. Scale the
    /// read budget with how many chunks can hide the latency.
    /// Protect the entire layer, since the suffix's routes aren't known yet.
    fn read_prefix(&mut self, layer: usize, rows: usize, chunks: usize) -> EResult<[u32; 16]> {
        const LIMIT: usize = (PREFILL_FIFO_WAVES - 1) * PREFILL_WAVE_SLOTS;
        let limit = LIMIT.min(2 * chunks);
        let mut fetched = [0u32; 16];
        let wait = self.prof.enabled.then(Instant::now);
        self.down_event.synchronize()?;
        if let Some(t) = wait {
            self.prof.add(Phase::RouterHostWait, t.elapsed());
        }
        if self.router_event.query()? || self.store.pending_nvme() != 0 {
            return Ok(fetched);
        }
        // Only the fenced prefix is readable. The GPU may still be writing
        // the suffix of this same mapped allocation.
        let buf = self.group_router_host_ids;
        assert!(rows * TOPK * 4 <= buf.len());
        let ids = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u32>(), rows * TOPK) };
        let mut wanted = [0u32; 16];
        for &e in ids {
            let word = wanted.get_mut(e as usize / 32).ok_or("invalid prefix expert")?;
            *word |= 1 << (e % 32);
        }

        let class = self.store.ledger().class_of_layer(layer);
        let rec_len = self.store.header().layers[layer].record_size as u64;
        let mut pins = LayerPins::new(class, self.store.ledger().ram_slots(class));
        let result = (|| -> EResult<()> {
            let mut cold = SmallVec::<[u32; LIMIT]>::new();
            for e in 0..512 {
                if self.hot.get(layer, e).is_some() {
                    continue;
                }
                match self.store.state(layer, e) {
                    ExpertState::Ram(slot) => {
                        if !pins.try_pin_slot(self.store, slot)? {
                            return Ok(());
                        }
                    }
                    ExpertState::NvmeOnly if cold.len() < limit && wanted[e / 32] & (1 << (e % 32)) != 0 => {
                        cold.push(e as u32);
                    }
                    _ => {}
                }
            }
            for batch in cold.chunks(self.store.io_queue_depth()) {
                if self.router_event.query()? || pins.owned.len() + batch.len() > pins.budget {
                    break;
                }
                self.store.submit_prefetch(layer, batch)?;
                let start = self.prof.enabled.then(Instant::now);
                while self.store.pending_nvme() != 0 {
                    let report = self.store.wait_completions()?;
                    self.stats.nvme_bytes += report.nvme_completed as u64 * rec_len;
                    if report.nvme_failed != 0 {
                        return Err("failed to read a grouped prefix expert".into());
                    }
                }
                if let Some(t) = start {
                    self.prof.add(Phase::NvmeWait, t.elapsed());
                }
                for &e in batch {
                    if let ExpertState::Ram(slot) = self.store.state(layer, e as usize) {
                        fetched[e as usize / 32] |= 1 << (e % 32);
                        if !pins.try_pin_slot(self.store, slot)? {
                            return Ok(());
                        }
                    }
                }
            }
            Ok(())
        })();
        result.and(pins.release_all(self.store))?;
        Ok(fetched)
    }

    pub(crate) fn forward_streamed_group(
        &mut self, chunks: &[GroupChunkSpec], tokens: &[u32], host: &mut HostGroup,
    ) -> EResult<()> {
        let gpu = self.gpu;
        let blocks = &self.weights.blocks;
        let lay = self.scratch.layout;
        let rows: usize = chunks.iter().map(|c| c.rows).sum();
        let ids = mapped_dev(self.group_router_host_ids)?;
        let weights = mapped_dev(self.group_router_host_weights)?;
        let spans = projection_spans(chunks, self.imma_prefill);
        let mut buckets = vec![Vec::<GroupEntry>::new(); 512];
        self.stats.max_group_chunks = self.stats.max_group_chunks.max(chunks.len());

        // Eight chunks of FP32 streams fit 32 chunks of (i64, f32) latents.
        // Once W1 has consumed every row, convert Q39 into the dead W1 input.
        // The i64 area then holds an equally sized BF16 routed projection,
        // or, after the final residual, a compact BF16 readout for MTP.
        let acc = self.p(lay.group_streams);
        let rot = acc + (rows * LATENT * 8) as u64;
        debug_assert!(rot + (rows * LATENT * 4) as u64 <= self.p(lay.embed));
        let buffers = UnionBuffers { rot, acc, z: rot };
        let mut first = 0;
        let mut previous = None;
        if self.prof.enabled {
            self.timers.reset();
        }
        for end in (0..=blocks.len()).filter(|&i| i == blocks.len() || blocks[i].moe_index.is_some()) {
            let next = if let Some(block) = blocks.get(end) {
                let FfnWeights::Moe(moe) = &block.ffn else { unreachable!() };
                let layer = block.moe_index.unwrap();
                let fmt = ExpertFormat::from_u32(self.store.header().layers[layer].format_w1)?;
                Some((block, moe, layer, fmt))
            } else {
                None
            };
            let mut off = 0;
            let mut prefix = 0;
            for (i, chunk) in chunks.iter().enumerate() {
                let n = chunk.rows;
                let dst = acc + (off * DIM * 2) as u64;
                let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
                let (streams, shared) = host.acquire(gpu, i, n, previous.is_some())?;
                if let Some(t) = start {
                    self.timers.end(Phase::PcieDmaWait, t, &gpu.compute);
                }
                let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
                if let Some(bi) = previous {
                    self.moe_residual(bi, streams, dst, shared, self.p(lay.x_attn), self.p(lay.x_sc), n)?;
                } else {
                    self.weights.gather_embed(
                        gpu, &tokens[chunk.start..chunk.start + n], self.p(lay.embed), &gpu.compute,
                    )?;
                    gpu.embed_to_streams_f32(self.p(lay.embed), streams, n, DIM)?;
                }
                for block in &blocks[first..end] {
                    self.prefill_plain_block(block, chunk, streams)?;
                }
                let Some((block, moe, layer, fmt)) = next else {
                    let ro = self.weights.readout;
                    gpu.wide_read_f32(streams, ro.conn.read, ro.norm_w, dst, n, DIM, 1e-5)?;
                    host.finish_readout(gpu, i)?;
                    if let Some(t) = start {
                        self.timers.end(Phase::DenseTrunk, t, &gpu.compute);
                    }
                    off += n;
                    continue;
                };
                if let Some(t) = start {
                    self.timers.end(Phase::DenseTrunk, t, &gpu.compute);
                }
                let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
                if self.starts_moe(end) {
                    gpu.wide_dual_read_f32(
                        streams, block.attention.conn.read, block.attention.norm_w,
                        moe.shortcut_read_logit, moe.shortcut_pre_norm,
                        self.p(lay.x_attn), self.p(lay.x_sc), n, DIM, 1e-5,
                    )?;
                }
                let route = (off * TOPK * 4) as u64;
                gpu.bf16_linear(moe.gate.w, self.p(lay.x_sc), self.p(lay.router_logits), n, 512, DIM, true)?;
                gpu.router_select_from_logits(
                    self.p(lay.router_logits), moe.router_biases, self.expert_masks,
                    ids + route, weights + route, self.scratch.counters(), n, layer as i32, 3.16,
                )?;
                if i + 1 == chunks.len() {
                    self.router_event.record(&gpu.compute)?;
                } else if i == 3 && chunks.len() >= 16 && !self.ram_only {
                    prefix = off + n;
                    self.down_event.record(&gpu.compute)?;
                }
                if let Some(t) = start {
                    self.timers.end(Phase::RouterNorm, t, &gpu.compute);
                }
                let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
                let mx = fmt == ExpertFormat::Mxfp4;
                let down = if mx { rot + (off * LATENT * 2) as u64 } else { self.p(lay.moe_z) };
                self.group_linear(moe.down, self.p(lay.x_sc), down, n)?;
                if !mx {
                    gpu.fwht_256_vec(down, rot + (off * LATENT * 4) as u64, n, LATENT)?;
                }
                self.prefill_mixer(block, chunk, self.p(lay.x_attn))?;
                gpu.attention_residual(block, streams, self.p(lay.trunk_out), self.p(lay.x_ffn), n)?;
                self.shared_ffn(moe, self.p(lay.x_ffn), self.p(lay.moe_shared_h), shared, n)?;
                self.stats.group_bytes_per_direction += host.save(gpu, i, n)? as u64;
                if let Some(t) = start {
                    self.timers.end(Phase::DenseTrunk, t, &gpu.compute);
                }
                off += n;
            }
            let Some((_, moe, layer, fmt)) = next else { break };
            let fetched = if prefix != 0 {
                self.read_prefix(layer, prefix, chunks.len())?
            } else {
                [0; 16]
            };
            let wait = self.prof.enabled.then(Instant::now);
            self.router_event.synchronize()?;
            if let Some(t) = wait {
                self.prof.add(Phase::RouterHostWait, t.elapsed());
            }
            let prep = self.prof.enabled.then(Instant::now);
            let plan = self.plan_group(layer, rows, fmt, &mut buckets, buffers, &fetched)?;
            if let Some(t) = prep {
                self.prof.add(Phase::HostPrep, t.elapsed());
            }
            self.prefill_moe_grouped_union(&plan, rows, |_| Ok(()))?;
            let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
            let norm = self.p(lay.moe_h_rot);
            for &(off, n) in &spans {
                gpu.rms_norm_f32_to_bf16(
                    rot + (off * LATENT * 4) as u64, moe.routed_norm, norm, n, LATENT, 1e-5,
                )?;
                self.group_linear(moe.up, norm, acc + (off * DIM * 2) as u64, n)?;
            }
            if let Some(t) = start {
                self.timers.end(Phase::DenseTrunk, t, &gpu.compute);
            }
            if self.prof.enabled {
                self.prof.sample_headroom();
                // Recycle the bounded event pool before the next group of layers.
                if layer % 8 == 7 {
                    self.timers.flush(&gpu.compute, self.prof)?;
                }
            }
            previous = Some(end);
            first = end + 1;
        }
        Ok(())
    }
}
