//! Fixed-shape CUDA graph capture for the decode hot paths.
//!
//! Greedy verify uses split-K even when its draft chain stops early. Plain
//! decode and stochastic verify use GEMV below four rows. Keep those graphs
//! distinct: changing the reduction order can change later expert routes.
//! Per block: MoE router front (gate + select), router post
//! (down projection + H256), and GDP mixer + wide-write + shared/dense FFN core
//! (or for DSA blocks, the tail wide-write + FFN; the dynamic DSA mixer stays
//! outside the graph because its KV position changes each token). Active
//! host K/V staging runs in this same compute-stream gap. All its pointers
//! are engine-lifetime and no host readback separates staging and MQA.
//! Resident MTP routing stays on device. Only the position-dependent DSA
//! operation separates the draft front from the full/shortlisted tails.

use crate::ops::{EngineOps, EResult, Gpu};
use crate::scratch::Scratch;
use crate::state::{GdpSnapPtrs, StateManager};
use crate::weights::{
    BlockWeights, FfnWeights, GdpWeights, Int8Linear, MixerWeights, ModelWeights,
};
use nemochonk_cuda::{CaptureMode, GraphExec};
use nemochonk_model::config::ExpertFormat;

const GRAPH_ROWS: usize = 4;

pub const DIM: usize = 3072;
pub const HIDDEN: usize = 4096;
pub const LATENT: usize = 768;
pub const VOCAB: usize = 262144;

pub struct BlockGraph {
    pub router_front: Option<GraphExec>,
    pub router_post: Option<GraphExec>,
    pub core: GraphExec,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    rows: usize,
    split_k: bool,
}

impl Shape {
    fn project(self, gpu: &Gpu, w: Int8Linear, x: u64, out: u64) -> EResult<()> {
        debug_assert_eq!(w.k, DIM);
        if self.split_k {
            gpu.verify_linear(w.w, w.scale, x, out, self.rows, w.n)
        } else {
            gpu.int8_linear(w.w, w.scale, x, out, self.rows, w.n, DIM, false)
        }
    }
}

pub struct MtpTail {
    pub argmax: GraphExec,
    pub logits: GraphExec,
}

pub struct MtpGraphs {
    pub draft: GraphExec,
    pub catchup: GraphExec,
    pub full: MtpTail,
    pub shortlist: Option<MtpTail>,
}

pub struct EngineGraphs {
    pub enabled: bool,
    // Only one reduction mode per row count is live at a time. Replacing
    // that mode on a later turn keeps the cache inside the graph budget.
    blocks: [Option<(Shape, Vec<BlockGraph>)>; GRAPH_ROWS],
    pub mtp: Option<MtpGraphs>,
}

impl EngineGraphs {
    pub fn blocks(&self, rows: usize, snapshots: bool, short_verify: bool) -> Option<&[BlockGraph]> {
        if !self.enabled || snapshots != (rows > 1) {
            return None;
        }
        let (shape, blocks) = self.blocks.get(rows.checked_sub(1)?)?.as_ref()?;
        (shape.split_k == (short_verify || rows == GRAPH_ROWS)).then_some(blocks)
    }

    pub fn count(&self) -> usize {
        let tails = self.mtp.as_ref().map_or(0, |m| 4 + 2 * m.shortlist.is_some() as usize);
        tails + self.blocks.iter().flatten().flat_map(|(_, blocks)| blocks)
            .map(|b| 1 + b.router_front.is_some() as usize + b.router_post.is_some() as usize)
            .sum::<usize>()
    }

    pub fn disabled() -> EngineGraphs {
        EngineGraphs {
            enabled: false,
            blocks: Default::default(),
            mtp: None,
        }
    }
}

fn mapped_dev(buf: &nemochonk_cuda::PinnedBuf) -> EResult<u64> {
    buf.device_mapped_ptr()
        .map(|p| p.ptr as u64)
        .ok_or_else(|| "pinned router buffer is not device-mapped".into())
}

fn capture<F>(gpu: &Gpu, f: F) -> EResult<GraphExec>
where
    F: FnOnce() -> EResult<()>,
{
    gpu.compute.begin_capture(CaptureMode::ThreadLocal)?;
    if let Err(e) = f() {
        let _ = gpu.compute.end_capture();
        return Err(e);
    }
    let graph = gpu.compute.end_capture()?;
    let exec = graph.instantiate()?;
    // Upload alongside the next capture. Fence the batch once before use.
    exec.upload(&gpu.dma)?;
    Ok(exec)
}

fn emit_gdp(
    gpu: &Gpu,
    scratch: &Scratch,
    states: &StateManager,
    gdp: &GdpWeights,
    gdp_idx: usize,
    shape: Shape,
) -> EResult<()> {
    let lay = scratch.layout;
    let p = |off: u64| scratch.p(off);
    let rows = shape.rows;
    let save_snapshots = rows > 1;
    gpu.attention_decode(p(lay.x_attn), rows, shape.split_k, &[
        (gdp.wq, p(lay.gdp_q)), (gdp.wk, p(lay.gdp_k)),
        (gdp.wv, p(lay.gdp_v)), (gdp.wo_gate, p(lay.gdp_gate)),
    ])?;
    gpu.gdp_decay_beta(p(lay.x_attn), gdp, p(lay.gdp_decay), p(lay.gdp_beta), rows)?;
    let gs = states.gdp_ptr(gdp_idx);
    let sp = if save_snapshots {
        states.snap_ptr(gdp_idx).ok_or("GDP snapshots not allocated")?
    } else {
        GdpSnapPtrs { s: 0, q_conv: 0, k_conv: 0, v_conv: 0 }
    };
    gpu.gdp_conv_qkv(scratch, gdp, gs, sp, rows)?;
    gpu.gdp_delta_h3_gate_norm(
        p(lay.gdp_q_conv), p(lay.gdp_k_conv), p(lay.gdp_v_conv), p(lay.gdp_gate),
        p(lay.gdp_decay), p(lay.gdp_beta), gdp.a_log, gdp.dt_bias, gdp.o_norm,
        gs.s, if save_snapshots { sp.s } else { 0 }, p(lay.gdp_z), rows,
    )?;
    gpu.int8_linear(gdp.wo.w, gdp.wo.scale, p(lay.gdp_z), p(lay.trunk_out), rows, DIM, 1536, false)?;
    Ok(())
}

fn emit_ffn_part(gpu: &Gpu, scratch: &Scratch, block: &BlockWeights, shape: Shape) -> EResult<()> {
    let rows = shape.rows;
    let lay = scratch.layout;
    let p = |off: u64| scratch.p(off);
    match &block.ffn {
        FfnWeights::None => {}
        FfnWeights::Dense(df) => {
            let ffn = block.ffn_conn.ok_or("dense ffn_conn missing")?;
            gpu.ffn_decode(df.w1, p(lay.x_ffn), p(lay.dense_h), rows, shape.split_k)?;
            gpu.int8_linear(df.w2.w, df.w2.scale, p(lay.dense_h), p(lay.trunk_out), rows, DIM, 12288, false)?;
            gpu.wide_write_f32(p(lay.streams), ffn.conn.write, ffn.conn.retention, p(lay.trunk_out), 0, p(lay.streams), rows, DIM, 0.1)?;
        }
        FfnWeights::Moe(moe) => {
            gpu.ffn_decode(moe.shared_w1, p(lay.x_ffn), p(lay.moe_shared_h), rows, shape.split_k)?;
            gpu.int8_linear(moe.shared_w2.w, moe.shared_w2.scale, p(lay.moe_shared_h), p(lay.moe_shared_out), rows, DIM, HIDDEN, false)?;
        }
    }
    Ok(())
}

fn capture_block(
    gpu: &Gpu,
    scratch: &Scratch,
    states: &StateManager,
    block: &BlockWeights,
    moe_w1_fmt: Option<ExpertFormat>,
    router_ids_dev: u64,
    router_w_dev: u64,
    expert_masks: u64,
    shape: Shape,
) -> EResult<BlockGraph> {
    let rows = shape.rows;
    let lay = scratch.layout;
    let p = |off: u64| scratch.p(off);
    let mut router_front = None;
    let mut router_post = None;
    if let FfnWeights::Moe(moe) = &block.ffn {
        let moe_idx = block.moe_index.ok_or("moe block missing index")? as i32;
        router_front = Some(capture(gpu, || {
            gpu.bf16_linear(moe.gate.w, p(lay.x_sc), p(lay.router_logits), rows, 512, DIM, true)?;
            gpu.router_select_from_logits(
                p(lay.router_logits), moe.router_biases, expert_masks, router_ids_dev,
                router_w_dev, scratch.counters(), rows, moe_idx, 3.16,
            )
        })?);
        let fmt = moe_w1_fmt.ok_or("missing w1 format")?;
        router_post = Some(capture(gpu, || {
            shape.project(gpu, moe.down, p(lay.x_sc), p(lay.moe_z))?;
            if fmt != ExpertFormat::Mxfp4 {
                gpu.fwht_256_vec(p(lay.moe_z), p(lay.moe_z_rot), rows, LATENT)?;
            }
            Ok(())
        })?);
    }
    let core = capture(gpu, || {
        if let MixerWeights::Gdp(g) = &block.mixer {
            let idx = block.gdp_index.ok_or("gdp index missing")?;
            emit_gdp(gpu, scratch, states, g, idx, shape)?;
        }
        gpu.attention_residual(block, p(lay.streams), p(lay.trunk_out), p(lay.x_ffn), rows)?;
        emit_ffn_part(gpu, scratch, block, shape)
    })?;
    Ok(BlockGraph {
        router_front,
        router_post,
        core,
    })
}

fn capture_mtp(
    gpu: &Gpu,
    scratch: &Scratch,
    weights: &ModelWeights,
    expert_masks: u64,
    shortlist: Option<&crate::DraftShortlist>,
) -> EResult<MtpGraphs> {
    let lay = scratch.layout;
    let p = |off: u64| scratch.p(off);
    let mtp = &weights.mtp;
    let moe = &mtp.moe;
    let records = weights.mtp_record_ptr(0)?;
    let front = |hidden| capture(gpu, || {
        gpu.mtp_embed_concat_norm(
            p(lay.embed), p(hidden), mtp.mtp_norm_e, mtp.mtp_norm_h,
            p(lay.mtp_concat), 1, DIM, 1e-5,
        )?;
        gpu.int8_linear(
            mtp.mtp_linear.w, mtp.mtp_linear.scale, p(lay.mtp_concat),
            p(lay.mtp_h0), 1, DIM, 2 * DIM, false,
        )?;
        gpu.rms_norm_bf16(p(lay.mtp_h0), mtp.attention_norm, p(lay.x_attn), 1, DIM, 1e-5)?;
        gpu.rms_norm_bf16(p(lay.mtp_h0), mtp.shortcut_pre_norm, p(lay.x_sc), 1, DIM, 1e-5)?;
        gpu.bf16_linear(moe.gate.w, p(lay.x_sc), p(lay.router_logits), 1, 512, DIM, true)?;
        gpu.router_select_from_logits(
            p(lay.router_logits), moe.router_biases, expert_masks, p(lay.moe_ids),
            p(lay.moe_weights), 0, 1, -1, 3.16,
        )?;
        gpu.int8_linear(
            moe.down.w, moe.down.scale, p(lay.x_sc), p(lay.moe_z),
            1, LATENT, DIM, false,
        )?;
        gpu.fwht_256_vec(p(lay.moe_z), p(lay.moe_z_rot), 1, LATENT)
    });
    let out_w = weights.output;
    let make_tail = |short: Option<&crate::DraftShortlist>, argmax: bool| {
        capture(gpu, || {
            gpu.vec_add_bf16(p(lay.mtp_h0), p(lay.trunk_out), p(lay.mtp_h1), DIM)?;
            gpu.rms_norm_bf16(p(lay.mtp_h1), mtp.ffn_norm, p(lay.x_ffn), 1, DIM, 1e-5)?;
            gpu.ffn_decode(moe.shared_w1, p(lay.x_ffn), p(lay.moe_shared_h), 1, false)?;
            gpu.int8_linear(
                moe.shared_w2.w, moe.shared_w2.scale, p(lay.moe_shared_h),
                p(lay.moe_shared_out), 1, DIM, HIDDEN, false,
            )?;
            gpu.mtp_experts(
                p(lay.moe_z_rot), p(lay.moe_ids), p(lay.moe_weights), records,
                p(lay.moe_record_addrs), p(lay.moe_h_rot), p(lay.moe_z_out), 1,
            )?;
            gpu.rms_norm_f32_to_bf16(
                p(lay.moe_z_out), moe.routed_norm, p(lay.moe_z_norm), 1, LATENT, 1e-5,
            )?;
            gpu.int8_linear(
                moe.up.w, moe.up.scale, p(lay.moe_z_norm), p(lay.moe_routed_out),
                1, DIM, LATENT, false,
            )?;
            gpu.vec_add3_bf16(
                p(lay.mtp_h1), p(lay.moe_routed_out), p(lay.moe_shared_out),
                p(lay.mtp_h2), DIM,
            )?;
            gpu.rms_norm_bf16(p(lay.mtp_h2), mtp.mtp_norm, p(lay.mtp_h_out), 1, DIM, 1e-5)?;
            if let Some(short) = short {
                gpu.indexed_head(
                    out_w.w, out_w.scale, p(lay.mtp_h_out), p(lay.logits),
                    short.ids.len(), short.device_ids.ptr(),
                )?;
            } else {
                gpu.int8_linear(
                    out_w.w, out_w.scale, p(lay.mtp_h_out), p(lay.logits),
                    1, VOCAB, DIM, true,
                )?;
            }
            if argmax {
                let vocab = short.map_or(VOCAB, |s| s.ids.len());
                gpu.argmax_top2(p(lay.logits), vocab, p(lay.sample_id))?;
            }
            Ok(())
        })
    };
    let tails = |short| -> EResult<MtpTail> {
        Ok(MtpTail { argmax: make_tail(short, true)?, logits: make_tail(short, false)? })
    };
    Ok(MtpGraphs {
        draft: front(lay.mtp_h_in)?,
        catchup: front(lay.h_final)?,
        full: tails(None)?,
        shortlist: shortlist.map(|s| tails(Some(s))).transpose()?,
    })
}

impl crate::Engine {
    fn capture_batch(&mut self, build: impl FnOnce(&mut Self) -> EResult<()>) -> EResult<()> {
        self.gpu.compute.synchronize()?;
        let before = if self.prof.enabled {
            Some((nemochonk_cuda::mem_get_info()?.0, std::time::Instant::now()))
        } else {
            None
        };
        let captured = build(self);
        // Also fence the already uploaded graphs on a partial capture error.
        let uploaded = self.gpu.dma.synchronize();
        captured?;
        uploaded?;
        if let Some((free, start)) = before {
            self.prof.graph_capture += start.elapsed();
            self.prof.graph_vram_delta += free as i64 - nemochonk_cuda::mem_get_info()?.0 as i64;
        }
        Ok(())
    }

    pub(super) fn init_graphs(&mut self) -> EResult<()> {
        self.graphs.enabled = true;
        if !self.config.mtp {
            return Ok(());
        }
        self.capture_batch(|engine| {
            engine.graphs.mtp = Some(capture_mtp(
                &engine.gpu, &engine.scratch, &engine.weights, engine.expert_masks_dev.ptr(),
                engine.shortlist.as_ref(),
            )?);
            Ok(())
        })
    }

    /// Capture only the row counts and reduction modes actually used. Both
    /// mapped router buffers and all block addresses are engine-lifetime.
    pub(super) fn ensure_block_graphs(
        &mut self, rows: usize, snapshots: bool, short_verify: bool,
    ) -> EResult<()> {
        if !self.graphs.enabled || !(1..=GRAPH_ROWS).contains(&rows) || snapshots != (rows > 1)
            || self.graphs.blocks(rows, snapshots, short_verify).is_some()
        {
            return Ok(());
        }
        let shape = Shape { rows, split_k: short_verify || rows == GRAPH_ROWS };
        self.capture_batch(|engine| {
            engine.graphs.blocks[rows - 1] = None;
            let r_ids = mapped_dev(&engine.router_host_ids)?;
            let r_w = mapped_dev(&engine.router_host_weights)?;
            let mut variant = Vec::with_capacity(engine.weights.blocks.len());
            for block in &engine.weights.blocks {
                let fmt = block.moe_index
                    .map(|m| ExpertFormat::from_u32(engine.store.header().layers[m].format_w1))
                    .transpose()?;
                variant.push(capture_block(
                    &engine.gpu, &engine.scratch, &engine.states, block, fmt,
                    r_ids, r_w, engine.expert_masks_dev.ptr(), shape,
                )?);
            }
            engine.graphs.blocks[rows - 1] = Some((shape, variant));
            Ok(())
        })
    }
}
