//! Cross an MoE boundary once per chunk: finish the previous residual, run
//! intervening dense blocks, then route and mix the next block. The only
//! state spilled across its expert pass is the FP32 streams and BF16 shared
//! delta. GDP and DSA see exactly the original chunk boundaries and order.

use super::{mapped_dev, projection_spans, ForwardCtx, GroupChunkSpec, UnionBuffers};
use crate::ops::{EngineOps, EResult};
use crate::profiler::Phase;
use crate::scratch::{DIM, HIDDEN, INLINE_CHUNKS, LATENT, TOPK};
use crate::staging::{GroupEntry, HostGroup};
use crate::weights::FfnWeights;
use nemochonk_model::config::ExpertFormat;
use nemochonk_store::ExpertState;
use smallvec::SmallVec;
use std::time::Instant;

const ROUTE_STRIDE: usize = 4;

#[derive(Default)]
struct PrefixReads {
    ready: usize,
    wanted: [u32; 16],
    fetched: [u32; 16],
    full: bool,
}

impl PrefixReads {
    fn discover(&mut self, ids: &[u32]) -> EResult<()> {
        for &e in ids {
            let word = self.wanted.get_mut(e as usize / 32).ok_or("invalid prefix expert")?;
            *word |= 1 << (e % 32);
        }
        Ok(())
    }
}

#[test]
fn prefix_discovers_only_observed_ids_across_fences() {
    let mut reads = PrefixReads::default();
    reads.discover(&[31, 31, 32, 511]).unwrap();
    reads.discover(&[0, 32, 510]).unwrap();
    assert_eq!(reads.wanted[0], 0x80000001);
    assert_eq!(reads.wanted[1], 1);
    assert_eq!(reads.wanted[15], 0xc0000000);
    assert!(reads.wanted[2..15].iter().all(|&w| w == 0));
    assert!(reads.discover(&[512]).is_err());
}

impl ForwardCtx<'_> {
    fn poll_prefix(&mut self, layer: usize) -> EResult<()> {
        if self.store.pending_nvme() != 0 {
            let report = self.store.poll_completions()?;
            self.stats.nvme_bytes += report.nvme_completed as u64
                * self.store.header().layers[layer].record_size as u64;
            if report.nvme_failed != 0 {
                return Err("failed to read a grouped prefix expert".into());
            }
        }
        Ok(())
    }

    /// Only touch IDs whose producing router event has completed. CQEs
    /// publish RAM residency here, or later via the ordinary wave scheduler.
    /// No GPU or NVMe wait on the chunk launch path.
    fn pump_prefix(
        &mut self, layer: usize, fences: &[nemochonk_cuda::Event], reads: &mut PrefixReads,
        extra: usize,
    ) -> EResult<()> {
        self.poll_prefix(layer)?;
        let stride = ROUTE_STRIDE * self.scratch.m_cap * TOPK;
        while reads.ready < fences.len() && fences[reads.ready].query()? {
            // All but the last chunk are full. The GPU may concurrently
            // write the suffix, so never create a slice spanning that part.
            let buf = self.group_router_host_ids;
            let offset = reads.ready * stride;
            assert!((offset + stride) * 4 <= buf.len());
            let ids = unsafe {
                std::slice::from_raw_parts(buf.as_ptr().cast::<u32>().add(offset), stride)
            };
            reads.discover(ids)?;
            reads.ready += 1;
        }
        let room = self.store.io_queue_depth().saturating_sub(self.store.pending_nvme());
        if room == 0 {
            return Ok(());
        }
        let mut batch = SmallVec::<[u32; 32]>::new();
        for (i, word) in reads.wanted.iter_mut().enumerate() {
            while *word != 0 && batch.len() < room {
                let e = i * 32 + word.trailing_zeros() as usize;
                *word &= *word - 1;
                if self.hot.get(layer, e).is_none() && self.store.state(layer, e) == ExpertState::NvmeOnly {
                    batch.push(e as u32);
                }
            }
        }
        if !batch.is_empty() {
            let report = self.store.submit_prefix(layer, &batch, extra)?;
            for &e in &batch {
                if matches!(self.store.state(layer, e as usize), ExpertState::InFlightNvme(_)) {
                    reads.fetched[e as usize / 32] |= 1 << (e % 32);
                }
            }
            // Don't spin on a full scan ring. All remaining routes will
            // be scheduled after the RAM pass releases its DMA pins.
            reads.full = report.nvme_deferred != 0;
        }
        Ok(())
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
        let spans = projection_spans(chunks, self.math.imma());
        let count = if chunks.len() >= 16 && !self.ram_only {
            (chunks.len() - 1) / ROUTE_STRIDE
        } else {
            0
        };
        let fences = (0..count).map(|_| nemochonk_cuda::Event::new_sync()).collect::<Result<Vec<_>, _>>()?;
        let mut buckets = vec![Vec::<GroupEntry>::new(); 512];
        self.stats.max_group_chunks = self.stats.max_group_chunks.max(chunks.len());

        // Wide groups compact the BF16 down projection behind the residual
        // reader. At the union boundary rotate and pack it past Q39 into
        // dead mixer/FFN storage. W1 and saliency reuse the saved banks.
        let m = self.scratch.m_cap;
        let wide = rows > INLINE_CHUNKS * m;
        // Borrow up to twelve additional waves from existing probation
        // slots only on wide scans. Smaller scans preserve that tail.
        let extra = if wide { 12 * crate::scratch::PREFILL_WAVE_SLOTS } else { 0 };
        let acc = self.p(lay.group_streams);
        let rot = acc + (rows * LATENT * 8) as u64;
        let s8 = self.s8_group(rows);
        let input = if wide || s8 { acc } else { rot };
        let h = self.p(if wide { lay.group_moe_x_rot } else { lay.moe_h_rot });
        let slots = if wide { h + (m * TOPK * HIDDEN * 2) as u64 } else { self.p(lay.moe_z_slots) };
        assert!(rot + (rows * LATENT * 4) as u64 <= self.p(if wide { lay.pf_stage } else { lay.embed }));
        let buffers = UnionBuffers { rot, acc, z: rot, h, slots, packed: wide, s8 };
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
            let mut prefix = PrefixReads::default();
            let mut recorded = 0;
            for (i, chunk) in chunks.iter().enumerate() {
                let n = chunk.rows;
                let dst = self.scratch.streamed_output(off, n);
                let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
                let (streams, shared, payload) = host.acquire(gpu, i, n, previous.is_some())?;
                if let Some(t) = start {
                    self.timers.end(Phase::PcieDmaWait, t, &gpu.compute);
                }
                let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
                if let Some(bi) = previous {
                    if host.compressed {
                        let bi: usize = bi;
                        let conn = blocks[bi].ffn_conn.unwrap().conn;
                        let dual = blocks.get(bi + 1).and_then(|b| match &b.ffn {
                            FfnWeights::Moe(m) => Some((
                                b.attention, self.p(lay.x_attn),
                                m.shortcut_read_logit, m.shortcut_pre_norm, self.p(lay.x_sc),
                            )),
                            _ => None,
                        });
                        gpu.host_unpack_residual(payload, streams, conn, dst, shared, n, dual)?;
                    } else {
                        self.moe_residual(bi, streams, dst, shared, self.p(lay.x_attn), self.p(lay.x_sc), n)?;
                    }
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
                } else if recorded < fences.len() && (i + 1) % ROUTE_STRIDE == 0 {
                    fences[recorded].record(&gpu.compute)?;
                    recorded += 1;
                }
                if let Some(t) = start {
                    self.timers.end(Phase::RouterNorm, t, &gpu.compute);
                }
                let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
                let mx = fmt == ExpertFormat::Mxfp4;
                let down = if mx || wide || s8 { input + (off * LATENT * 2) as u64 } else { self.p(lay.moe_z) };
                self.group_linear(moe.down, self.p(lay.x_sc), down, n)?;
                if !mx && !wide && !s8 {
                    gpu.fwht_256_vec(down, input + (off * LATENT * 4) as u64, n, LATENT)?;
                }
                self.prefill_mixer(block, chunk, self.p(lay.x_attn))?;
                if host.compressed {
                    gpu.host_pack_residual(block, streams, self.p(lay.trunk_out), self.p(lay.x_ffn), payload, n)?;
                } else {
                    gpu.attention_residual(block, streams, self.p(lay.trunk_out), self.p(lay.x_ffn), n)?;
                }
                self.shared_ffn(moe, self.p(lay.x_ffn), self.p(lay.moe_shared_h), shared, n)?;
                self.stats.group_bytes_per_direction += host.save(gpu, i, n)? as u64;
                if let Some(t) = start {
                    self.timers.end(Phase::DenseTrunk, t, &gpu.compute);
                }
                if recorded != 0 && !prefix.full {
                    self.pump_prefix(layer, &fences[..recorded], &mut prefix, extra)?;
                }
                off += n;
            }
            let Some((_, moe, layer, fmt)) = next else { break };
            if wide || s8 {
                if fmt == ExpertFormat::AbsVq4d256 && s8 {
                    gpu.rotate_pack_w1_a8(input, rot, rows)?;
                } else if fmt == ExpertFormat::AbsVq4d256 {
                    gpu.rotate_pack_w1(input, rot, rows)?;
                } else {
                    gpu.d2d(rot, input, rows * LATENT * 2, &gpu.compute)?;
                }
                if wide { host.borrow_banks(gpu)?; }
            }
            let wait = self.prof.enabled.then(Instant::now);
            // Launches can outrun the GPU. Keep refilling while waiting
            // for the suffix, without ever draining reads past that fence.
            while recorded != 0 && !prefix.full && !self.router_event.query()? {
                if prefix.wanted == [0; 16] {
                    if prefix.ready == recorded {
                        break;
                    }
                    fences[prefix.ready].synchronize()?;
                } else if self.store.pending_nvme() == self.store.io_queue_depth() {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
                self.pump_prefix(layer, &fences, &mut prefix, extra)?;
            }
            self.router_event.synchronize()?;
            if recorded != 0 {
                self.poll_prefix(layer)?;
            }
            if let Some(t) = wait {
                self.prof.add(Phase::RouterHostWait, t.elapsed());
            }
            let prep = self.prof.enabled.then(Instant::now);
            let plan = self.plan_group(layer, rows, fmt, &mut buckets, buffers, &prefix.fetched)?;
            if let Some(t) = prep {
                self.prof.add(Phase::HostPrep, t.elapsed());
            }
            self.prefill_moe_grouped_union(&plan, rows, |_| Ok(()))?;
            let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
            // Normalize before projection reclaims the IMMA workspace
            // inside rot. All BF16 latents fit in the idle banks.
            if wide {
                gpu.rms_norm_f32_to_bf16(buffers.z, moe.routed_norm, h, rows, LATENT, 1e-5)?;
            }
            for &(off, n) in &spans {
                let norm = if wide {
                    h + (off * LATENT * 2) as u64
                } else {
                    gpu.rms_norm_f32_to_bf16(
                        buffers.z + (off * LATENT * 4) as u64, moe.routed_norm, h, n, LATENT, 1e-5,
                    )?;
                    h
                };
                self.group_linear(moe.up, norm, self.scratch.streamed_output(off, n), n)?;
            }
            if wide {
                host.return_banks(gpu)?;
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
