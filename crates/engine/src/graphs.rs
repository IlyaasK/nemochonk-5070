//! Fixed-shape CUDA graph capture for the decode hot paths.
//!
//! Captured variants:
//!   * rows=1, snapshots=false: plain decode and MTP draft main layers
//!   * rows=4, snapshots=true:  MTP verify main layers (when --mtp)
//! Per block: MoE router front (wide reads + gate + select), router post
//! (down projection + H256), and GDP mixer + wide-write + shared/dense FFN core
//! (or for DSA blocks, the tail wide-write + FFN; the dynamic DSA mixer stays
//! outside the graph because its KV position changes each token).
//! MTP drafts are captured as front / mid / tail_a / tail_b (MoE + lm_head +
//! argmax).

use crate::ops::{EResult, Gpu};
use crate::scratch::Scratch;
use crate::state::{GdpSnapPtrs, StateManager};
use crate::weights::{
    BlockWeights, DenseFfn, FfnWeights, GdpWeights, MixerWeights, ModelWeights,
};
use nemochonk_cuda::{CaptureMode, GraphExec};
use nemochonk_model::config::ExpertFormat;

pub const DIM: usize = 3072;
pub const HIDDEN: usize = 4096;
pub const LATENT: usize = 768;
pub const TOPK: usize = 10;
pub const VOCAB: usize = 262144;

pub struct BlockGraph {
    pub router_front: Option<GraphExec>,
    pub router_post: Option<GraphExec>,
    pub core: Option<GraphExec>,
}

pub struct BlockGraphPair {
    pub rows1: BlockGraph,
    pub rows4: Option<BlockGraph>,
}

pub struct MtpGraphs {
    pub front: GraphExec,
    pub mid: GraphExec,
    pub tail_a: GraphExec,
    pub tail_b_logits: GraphExec,
    pub tail_b_logits_only: GraphExec,
    pub tail_b_nologits: GraphExec,
}

pub struct EngineGraphs {
    pub enabled: bool,
    pub count: usize,
    pub blocks: Vec<BlockGraphPair>,
    pub mtp: Option<MtpGraphs>,
}

impl EngineGraphs {
    pub fn disabled() -> EngineGraphs {
        EngineGraphs {
            enabled: false,
            count: 0,
            blocks: Vec::new(),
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
    gpu.compute.synchronize()?;
    gpu.compute.begin_capture(CaptureMode::ThreadLocal)?;
    if let Err(e) = f() {
        let _ = gpu.compute.end_capture();
        return Err(e);
    }
    let graph = gpu.compute.end_capture()?;
    let exec = graph.instantiate()?;
    exec.upload(&gpu.compute)?;
    gpu.compute.synchronize()?;
    Ok(exec)
}

fn emit_gdp(
    gpu: &Gpu,
    scratch: &Scratch,
    states: &StateManager,
    gdp: &GdpWeights,
    gdp_idx: usize,
    rows: usize,
    save_snapshots: bool,
) -> EResult<()> {
    let lay = scratch.layout;
    let p = |off: u64| scratch.p(off);
    gpu.int8_linear(gdp.wq.w, gdp.wq.scale, p(lay.x_attn), p(lay.gdp_q), rows, 3072, DIM, false)?;
    gpu.int8_linear(gdp.wk.w, gdp.wk.scale, p(lay.x_attn), p(lay.gdp_k), rows, 9216, DIM, false)?;
    gpu.int8_linear(gdp.wv.w, gdp.wv.scale, p(lay.x_attn), p(lay.gdp_v), rows, 4608, DIM, false)?;
    gpu.int8_linear(gdp.wo_gate.w, gdp.wo_gate.scale, p(lay.x_attn), p(lay.gdp_gate), rows, 1536, DIM, false)?;
    gpu.bf16_linear(gdp.w_decay.w, p(lay.x_attn), p(lay.gdp_decay), rows, 24, DIM, true)?;
    gpu.bf16_linear(gdp.w_beta.w, p(lay.x_attn), p(lay.gdp_beta), rows, 72, DIM, true)?;
    let gs = states.gdp_ptr(gdp_idx);
    let sp = if save_snapshots {
        states.snap_ptr(gdp_idx).ok_or("GDP snapshots not allocated")?
    } else {
        GdpSnapPtrs { s: 0, q_conv: 0, k_conv: 0, v_conv: 0 }
    };
    gpu.gdp_conv1d_silu(p(lay.gdp_q), gdp.q_conv, p(lay.gdp_q_conv), gs.q_conv, if save_snapshots { sp.q_conv } else { 0 }, rows, 3072)?;
    gpu.gdp_conv1d_silu(p(lay.gdp_k), gdp.k_conv, p(lay.gdp_k_conv), gs.k_conv, if save_snapshots { sp.k_conv } else { 0 }, rows, 9216)?;
    gpu.gdp_conv1d_silu(p(lay.gdp_v), gdp.v_conv, p(lay.gdp_v_conv), gs.v_conv, if save_snapshots { sp.v_conv } else { 0 }, rows, 4608)?;
    gpu.gdp_delta_h3_gate_norm(
        p(lay.gdp_q_conv), p(lay.gdp_k_conv), p(lay.gdp_v_conv), p(lay.gdp_gate),
        p(lay.gdp_decay), p(lay.gdp_beta), gdp.a_log, gdp.dt_bias, gdp.o_norm,
        gs.s, if save_snapshots { sp.s } else { 0 }, p(lay.gdp_z), rows,
    )?;
    gpu.int8_linear(gdp.wo.w, gdp.wo.scale, p(lay.gdp_z), p(lay.trunk_out), rows, DIM, 1536, false)?;
    Ok(())
}

fn emit_dense_ffn(gpu: &Gpu, scratch: &Scratch, df: &DenseFfn, rows: usize) -> EResult<()> {
    let lay = scratch.layout;
    let p = |off: u64| scratch.p(off);
    gpu.int8_linear(df.w1.w, df.w1.scale, p(lay.x_ffn), p(lay.dense_h), rows, 12288, DIM, false)?;
    gpu.clamped_relu2_inplace(p(lay.dense_h), rows * 12288)?;
    gpu.int8_linear(df.w2.w, df.w2.scale, p(lay.dense_h), p(lay.trunk_out), rows, DIM, 12288, false)?;
    Ok(())
}

fn emit_ffn_part(gpu: &Gpu, scratch: &Scratch, block: &BlockWeights, rows: usize) -> EResult<()> {
    let lay = scratch.layout;
    let p = |off: u64| scratch.p(off);
    match &block.ffn {
        FfnWeights::None => {}
        FfnWeights::Dense(df) => {
            let ffn = block.ffn_conn.ok_or("dense ffn_conn missing")?;
            gpu.wide_read_f32(p(lay.streams), ffn.conn.read, ffn.norm_w, p(lay.x_ffn), rows, DIM, 1e-5)?;
            emit_dense_ffn(gpu, scratch, df, rows)?;
            gpu.wide_write_f32(p(lay.streams), ffn.conn.write, ffn.conn.retention, p(lay.trunk_out), 0, p(lay.streams), rows, DIM, 0.1)?;
        }
        FfnWeights::Moe(moe) => {
            let ffn = block.ffn_conn.ok_or("moe ffn_conn missing")?;
            gpu.wide_read_f32(p(lay.streams), ffn.conn.read, ffn.norm_w, p(lay.x_ffn), rows, DIM, 1e-5)?;
            gpu.int8_linear(moe.shared_w1.w, moe.shared_w1.scale, p(lay.x_ffn), p(lay.moe_shared_h), rows, HIDDEN, DIM, false)?;
            gpu.clamped_relu2_inplace(p(lay.moe_shared_h), rows * HIDDEN)?;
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
    rows: usize,
    save_snapshots: bool,
) -> EResult<BlockGraph> {
    let lay = scratch.layout;
    let p = |off: u64| scratch.p(off);
    let mut router_front = None;
    let mut router_post = None;
    if let FfnWeights::Moe(moe) = &block.ffn {
        let moe_idx = block.moe_index.ok_or("moe block missing index")? as i32;
        let moe_c = moe.clone();
        router_front = Some(capture(gpu, || {
            gpu.wide_dual_read_f32(
                p(lay.streams), block.attention.conn.read, block.attention.norm_w,
                moe_c.shortcut_read_logit, moe_c.shortcut_pre_norm,
                p(lay.x_attn), p(lay.x_sc), rows, DIM, 1e-5,
            )?;
            gpu.bf16_linear(moe_c.gate.w, p(lay.x_sc), p(lay.router_logits), rows, 512, DIM, true)?;
            gpu.router_select_from_logits(
                p(lay.router_logits), moe_c.router_biases, expert_masks, router_ids_dev,
                router_w_dev, scratch.counters(), rows, moe_idx, 3.16,
            )
        })?);
        let fmt = moe_w1_fmt.ok_or("missing w1 format")?;
        router_post = Some(capture(gpu, || {
            gpu.int8_linear(
                moe_c.down.w, moe_c.down.scale, p(lay.x_sc), p(lay.moe_z),
                rows, LATENT, DIM, false,
            )?;
            if fmt != ExpertFormat::Mxfp4 {
                gpu.fwht_256_vec(p(lay.moe_z), p(lay.moe_z_rot), rows, LATENT)?;
            }
            Ok(())
        })?);
    }
    let core = match &block.mixer {
        MixerWeights::Gdp(g) => {
            let g = g.clone();
            let gdp_idx = block.gdp_index.ok_or("gdp index missing")?;
            let conn_a = block.attention.conn;
            Some(capture(gpu, || {
                emit_gdp(gpu, scratch, states, &g, gdp_idx, rows, save_snapshots)?;
                gpu.wide_write_f32(
                    p(lay.streams), conn_a.write, conn_a.retention,
                    p(lay.trunk_out), 0, p(lay.streams), rows, DIM, 0.1,
                )?;
                emit_ffn_part(gpu, scratch, block, rows)
            })?)
        }
        MixerWeights::Dsa(_) => {
            let conn_a = block.attention.conn;
            Some(capture(gpu, || {
                gpu.wide_write_f32(
                    p(lay.streams), conn_a.write, conn_a.retention,
                    p(lay.trunk_out), 0, p(lay.streams), rows, DIM, 0.1,
                )?;
                emit_ffn_part(gpu, scratch, block, rows)
            })?)
        }
    };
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
    router_ids_dev: u64,
    router_w_dev: u64,
    expert_masks: u64,
) -> EResult<MtpGraphs> {
    let lay = scratch.layout;
    let p = |off: u64| scratch.p(off);
    let mtp = weights.mtp.clone();
    let moe = mtp.moe.clone();
    let front = capture(gpu, || {
        gpu.mtp_embed_concat_norm(
            p(lay.embed), p(lay.mtp_h_in), mtp.mtp_norm_e, mtp.mtp_norm_h,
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
            p(lay.router_logits), moe.router_biases, expert_masks, router_ids_dev,
            router_w_dev, 0, 1, -1, 3.16,
        )
    })?;
    let mid = capture(gpu, || {
        gpu.int8_linear(
            moe.down.w, moe.down.scale, p(lay.x_sc), p(lay.moe_z),
            1, LATENT, DIM, false,
        )?;
        gpu.fwht_256_vec(p(lay.moe_z), p(lay.moe_z_rot), 1, LATENT)
    })?;
    let mtp_ffn_norm = mtp.ffn_norm;
    let moe_a = moe.clone();
    let tail_a = capture(gpu, || {
        gpu.vec_add_bf16(p(lay.mtp_h0), p(lay.trunk_out), p(lay.mtp_h1), DIM)?;
        gpu.rms_norm_bf16(p(lay.mtp_h1), mtp_ffn_norm, p(lay.x_ffn), 1, DIM, 1e-5)?;
        gpu.int8_linear(
            moe_a.shared_w1.w, moe_a.shared_w1.scale, p(lay.x_ffn),
            p(lay.moe_shared_h), 1, HIDDEN, DIM, false,
        )?;
        gpu.clamped_relu2_inplace(p(lay.moe_shared_h), HIDDEN)?;
        gpu.int8_linear(
            moe_a.shared_w2.w, moe_a.shared_w2.scale, p(lay.moe_shared_h),
            p(lay.moe_shared_out), 1, DIM, HIDDEN, false,
        )
    })?;
    let moe_b = moe.clone();
    let mtp_norm = mtp.mtp_norm;
    let out_w = weights.output;
    let make_tail_b = |logits: bool, argmax: bool| -> EResult<GraphExec> {
        capture(gpu, || {
            gpu.w1_absvq8d256_multi(
                p(lay.moe_z_rot), p(lay.moe_record_addrs), p(lay.moe_h_rot), 1, TOPK,
            )?;
            gpu.w2_absvq8d16_multi(
                p(lay.moe_h_addrs), p(lay.moe_record_addrs), p(lay.moe_weights_dev),
                TOPK, crate::weights::MTP_W2_WEIGHT_OFF, crate::weights::MTP_W2_SCALE_OFF,
                p(lay.moe_z_out), false,
            )?;
            gpu.rms_norm_f32_to_bf16(
                p(lay.moe_z_out), moe_b.routed_norm, p(lay.moe_z_norm), 1, LATENT, 1e-5,
            )?;
            gpu.int8_linear(
                moe_b.up.w, moe_b.up.scale, p(lay.moe_z_norm), p(lay.moe_routed_out),
                1, DIM, LATENT, false,
            )?;
            gpu.vec_add3_bf16(
                p(lay.mtp_h1), p(lay.moe_routed_out), p(lay.moe_shared_out),
                p(lay.mtp_h2), DIM,
            )?;
            gpu.rms_norm_bf16(p(lay.mtp_h2), mtp_norm, p(lay.mtp_h_out), 1, DIM, 1e-5)?;
            if logits {
                gpu.int8_linear(
                    out_w.w, out_w.scale, p(lay.mtp_h_out), p(lay.logits),
                    1, VOCAB, DIM, true,
                )?;
                if argmax {
                    gpu.argmax_f32(p(lay.logits), VOCAB, p(lay.sample_id), p(lay.sample_max))?;
                }
            }
            Ok(())
        })
    };
    let tail_b_logits = make_tail_b(true, true)?;
    let tail_b_logits_only = make_tail_b(true, false)?;
    let tail_b_nologits = make_tail_b(false, false)?;
    Ok(MtpGraphs {
        front,
        mid,
        tail_a,
        tail_b_logits,
        tail_b_logits_only,
        tail_b_nologits,
    })
}

pub fn capture_engine_graphs(
    gpu: &Gpu,
    scratch: &Scratch,
    states: &StateManager,
    weights: &ModelWeights,
    store: &nemochonk_store::ExpertStore,
    router_host_ids: &nemochonk_cuda::PinnedBuf,
    router_host_weights: &nemochonk_cuda::PinnedBuf,
    expert_masks: u64,
    with_mtp: bool,
) -> EResult<EngineGraphs> {
    let r_ids = mapped_dev(router_host_ids)?;
    let r_w = mapped_dev(router_host_weights)?;
    let mut blocks = Vec::with_capacity(weights.blocks.len());
    let mut count = 0usize;
    for block in &weights.blocks {
        let fmt = block
            .moe_index
            .map(|m| ExpertFormat::from_u32(store.header().layers[m].format_w1))
            .transpose()?;
        let rows1 =
            capture_block(gpu, scratch, states, block, fmt, r_ids, r_w, expert_masks, 1, false)?;
        count += rows1.router_front.is_some() as usize
            + rows1.router_post.is_some() as usize
            + rows1.core.is_some() as usize;
        let rows4 = if with_mtp {
            Some(capture_block(
                gpu, scratch, states, block, fmt, r_ids, r_w, expert_masks, 4, true,
            )?)
        } else {
            None
        };
        if let Some(r4) = &rows4 {
            count += r4.router_front.is_some() as usize
                + r4.router_post.is_some() as usize
                + r4.core.is_some() as usize;
        }
        blocks.push(BlockGraphPair { rows1, rows4 });
    }
    let mtp = if with_mtp {
        count += 5;
        Some(capture_mtp(gpu, scratch, weights, r_ids, r_w, expert_masks)?)
    } else {
        None
    };
    Ok(EngineGraphs {
        enabled: true,
        count,
        blocks,
        mtp,
    })
}
