//! Dense trunk tensor loader, pinned host token embeddings, and optional MTP
//! routed-expert arena loader.

use crate::ops::{EResult, Gpu};
use nemochonk_cuda::{DeviceBuf, Event, PinnedBuf, Stream};
use nemochonk_model::config::{
    Config, ExpertFormat, FfnKind, MixerKind, MoEBlock,
};
use nemochonk_model::safetensors::{Checkpoint, Dtype};
use std::collections::HashMap;

pub const MTP_RECORD_SIZE: usize = 1_425_408;

#[derive(Debug, Clone, Copy)]
pub struct MtpLayout {
    pub w1_format: ExpertFormat,
    pub w2_format: ExpertFormat,
    pub w1_weight_bytes: usize,
    pub w1_scale_bytes: usize,
    pub w2_weight_bytes: usize,
    pub w2_scale_bytes: usize,
    pub w2_weight_off: usize,
    pub w2_scale_off: usize,
    pub record_size: usize,
}

impl MtpLayout {
    pub fn from_formats(w1: ExpertFormat, w2: ExpertFormat) -> EResult<Self> {
        let (w1_weight_bytes, w1_scale_bytes) = w1.main_w1_layout()?;
        if !matches!(w1, ExpertFormat::AbsVq8d256 | ExpertFormat::AbsVq8d16) {
            return Err(format!("unsupported MTP W1 format {}", w1.as_str()).into());
        }
        if w2 != ExpertFormat::AbsVq8d16 {
            return Err(format!("unsupported MTP W2 format {}", w2.as_str()).into());
        }
        let (w2_weight_bytes, w2_scale_bytes) = w2.main_w2_layout()?;
        let w2_weight_off = w1_weight_bytes + w1_scale_bytes;
        let w2_scale_off = w2_weight_off + w2_weight_bytes;
        let record_size = w2_scale_off + w2_scale_bytes;
        Ok(Self {
            w1_format: w1,
            w2_format: w2,
            w1_weight_bytes,
            w1_scale_bytes,
            w2_weight_bytes,
            w2_scale_bytes,
            w2_weight_off,
            w2_scale_off,
            record_size,
        })
    }

    pub fn to_kernel(self) -> nemochonk_kernels::MtpExpertLayout {
        nemochonk_kernels::MtpExpertLayout {
            w1_format: self.w1_format,
            record_size: self.record_size,
            w2_weight_off: self.w2_weight_off,
            w2_scale_off: self.w2_scale_off,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorRef {
    pub ptr: u64,
    pub nbytes: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct Int8Linear {
    pub w: u64,
    pub scale: u64,
    pub n: usize,
    pub k: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Bf16Mat {
    pub w: u64,
    pub n: usize,
    pub k: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct WideConn {
    pub read: u64,
    pub write: u64,
    pub retention: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct WideNorm {
    pub conn: WideConn,
    pub norm_w: u64,
}

#[derive(Debug, Clone)]
pub struct GdpWeights {
    pub wq: Int8Linear,
    pub wk: Int8Linear,
    pub wv: Int8Linear,
    pub wo_gate: Int8Linear,
    pub wo: Int8Linear,
    pub w_decay: Bf16Mat,
    pub w_beta: Bf16Mat,
    pub q_conv: u64,
    pub k_conv: u64,
    pub v_conv: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub o_norm: u64,
}

#[derive(Debug, Clone)]
pub struct DsaWeights {
    pub wq: Int8Linear,
    pub wk: Int8Linear,
    pub wv: Int8Linear,
    pub wo: Int8Linear,
    pub wq_b: Int8Linear,
    pub wk_idx: Bf16Mat,
    pub wproj: Bf16Mat,
    pub q_norm_w: u64,
    pub q_norm_b: u64,
    pub k_norm_w: u64,
    pub k_norm_b: u64,
}

#[derive(Debug, Clone)]
pub struct DenseFfn {
    pub w1: Int8Linear,
    pub w2: Int8Linear,
}

#[derive(Debug, Clone)]
pub struct MoeWeights {
    pub gate: Bf16Mat,
    pub router_biases: u64,
    pub down: Int8Linear,
    pub up: Int8Linear,
    pub routed_norm: u64,
    pub shared_w1: Int8Linear,
    pub shared_w2: Int8Linear,
    pub shortcut_pre_norm: u64,
    pub shortcut_read_logit: u64,
}

#[derive(Debug, Clone)]
pub enum MixerWeights {
    Gdp(GdpWeights),
    Dsa(DsaWeights),
}

#[derive(Debug, Clone)]
pub enum FfnWeights {
    None,
    Dense(DenseFfn),
    Moe(MoeWeights),
}

#[derive(Debug, Clone)]
pub struct BlockWeights {
    pub block_index: usize,
    pub raw_attn: u32,
    pub raw_ffn: Option<u32>,
    pub mixer_kind: MixerKind,
    pub ffn_kind: FfnKind,
    pub attention: WideNorm,
    pub ffn_conn: Option<WideNorm>,
    pub mixer: MixerWeights,
    pub ffn: FfnWeights,
    pub gdp_index: Option<usize>,
    pub dsa_index: Option<usize>,
    pub moe_index: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct MtpWeights {
    pub mtp_norm: u64,
    pub mtp_norm_e: u64,
    pub mtp_norm_h: u64,
    pub mtp_linear: Int8Linear,
    pub attention_norm: u64,
    pub ffn_norm: u64,
    pub shortcut_pre_norm: u64,
    pub dsa: DsaWeights,
    pub moe: MoeWeights,
}

pub struct ModelWeights {
    pub arena: DeviceBuf,
    pub tensors: HashMap<String, TensorRef>,
    pub blocks: Vec<BlockWeights>,
    pub mtp: MtpWeights,
    pub output: Int8Linear,
    pub readout: WideNorm,
    // File-backed mmap owner for tok_embeddings.weight (page-cache reclaimable
    // instead of a 1.5 GiB permanently pinned host copy). The tensor base
    // pointer is cached once; rows are copied into a small pinned staging
    // buffer before async H2D so the DMA engine never reads pageable pages.
    #[allow(dead_code)]
    embed_ckpt: Checkpoint,
    tok_embed_base: usize,
    embed_stage: PinnedBuf,
    embed_event: Event,
    pub tok_rows: usize,
    pub tok_dim: usize,
    pub mtp_layout: MtpLayout,
    pub mtp_experts: Option<DeviceBuf>,
}

impl ModelWeights {
    pub fn tok_row_bytes(&self) -> usize {
        self.tok_dim * 2
    }
    pub fn tok_embed_row_ptr(&self, tok: u32) -> EResult<*const u8> {
        let t = tok as usize;
        if t >= self.tok_rows {
            return Err(format!("token id {tok} out of embedding range").into());
        }
        let off = t * self.tok_dim * 2;
        Ok((self.tok_embed_base + off) as *const u8)
    }

    /// Stage token rows through a reusable pinned buffer, then issue one
    /// stream-ordered async H2D copy. Waits only on the previous embedding
    /// staging copy (tiny), never on the full compute stream.
    pub fn gather_embed(
        &self,
        gpu: &Gpu,
        tokens: &[u32],
        dst: u64,
        stream: &Stream,
    ) -> EResult<()> {
        let row_bytes = self.tok_row_bytes();
        let total = tokens.len() * row_bytes;
        if total > self.embed_stage.len() {
            return Err("embedding gather exceeds pinned staging buffer".into());
        }
        self.embed_event.synchronize()?;
        for (i, &tok) in tokens.iter().enumerate() {
            let t = tok as usize;
            if t >= self.tok_rows {
                return Err(format!("token id {tok} out of embedding range").into());
            }
            let src_ptr = (self.tok_embed_base + t * row_bytes) as *const u8;
            let src = unsafe { std::slice::from_raw_parts(src_ptr, row_bytes) };
            self.embed_stage.write_bytes(i * row_bytes, src)?;
        }
        if total > 0 {
            gpu.h2d(dst, &self.embed_stage.as_slice()[..total], stream)?;
            self.embed_event.record(stream)?;
        }
        Ok(())
    }
    pub fn mtp_record_ptr(&self, expert: usize) -> EResult<u64> {
        let buf = self
            .mtp_experts
            .as_ref()
            .ok_or("MTP experts not loaded")?;
        if expert >= 512 {
            return Err("MTP expert out of range".into());
        }
        Ok(buf.ptr() + (expert * self.mtp_layout.record_size) as u64)
    }
}

struct Staging {
    bufs: [PinnedBuf; 2],
    evs: [Event; 2],
    used: [bool; 2],
    next: usize,
    chunk: usize,
}

impl Staging {
    fn new() -> EResult<Staging> {
        let chunk = 16 * 1024 * 1024;
        let b0 = PinnedBuf::alloc(chunk)?;
        let b1 = PinnedBuf::alloc(chunk)?;
        let e0 = Event::new_sync()?;
        let e1 = Event::new_sync()?;
        Ok(Staging {
            bufs: [b0, b1],
            evs: [e0, e1],
            used: [false, false],
            next: 0,
            chunk,
        })
    }
    fn upload(&mut self, gpu: &Gpu, mut dst: u64, mut src: &[u8]) -> EResult<()> {
        while !src.is_empty() {
            let n = src.len().min(self.chunk);
            let b = self.next;
            self.next ^= 1;
            if self.used[b] {
                self.evs[b].synchronize()?;
            }
            let dst_slice = &mut self.bufs[b].as_mut_slice()[..n];
            dst_slice.copy_from_slice(&src[..n]);
            gpu.h2d(dst, dst_slice, &gpu.compute)?;
            self.evs[b].record(&gpu.compute)?;
            self.used[b] = true;
            dst += n as u64;
            src = &src[n..];
        }
        Ok(())
    }
    fn finish(&mut self, gpu: &Gpu) -> EResult<()> {
        gpu.compute.synchronize()?;
        for i in 0..2 {
            if self.used[i] {
                self.evs[i].synchronize()?;
                self.used[i] = false;
            }
        }
        Ok(())
    }
}

struct TensorMap<'a> {
    map: &'a HashMap<String, TensorRef>,
}

impl<'a> TensorMap<'a> {
    fn get(&self, name: &str) -> EResult<&TensorRef> {
        self.map
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}").into())
    }
    fn check_shape(&self, name: &str, dtype: Dtype, shape: &[usize]) -> EResult<&TensorRef> {
        let t = self.get(name)?;
        if t.dtype != dtype {
            return Err(format!(
                "tensor {name}: dtype {:?} != {:?}",
                t.dtype, dtype
            )
            .into());
        }
        if t.shape != shape {
            return Err(format!("tensor {name}: shape {:?} != {:?}", t.shape, shape).into());
        }
        Ok(t)
    }
    fn bf16(&self, name: &str, shape: &[usize]) -> EResult<u64> {
        Ok(self.check_shape(name, Dtype::Bf16, shape)?.ptr)
    }
    fn f32(&self, name: &str, shape: &[usize]) -> EResult<u64> {
        Ok(self.check_shape(name, Dtype::F32, shape)?.ptr)
    }
    fn bf16_mat(&self, base: &str, n: usize, k: usize) -> EResult<Bf16Mat> {
        let name = format!("{base}.weight");
        let t = self.check_shape(&name, Dtype::Bf16, &[n, k])?;
        Ok(Bf16Mat { w: t.ptr, n, k })
    }
    fn int8_lin(&self, base: &str, n: usize, k: usize) -> EResult<Int8Linear> {
        let w = self.check_shape(&format!("{base}.weight"), Dtype::I8, &[n, k])?;
        let s = self.check_shape(&format!("{base}.int8_scale"), Dtype::F32, &[n])?;
        Ok(Int8Linear {
            w: w.ptr,
            scale: s.ptr,
            n,
            k,
        })
    }
    fn wide_conn(&self, prefix: &str) -> EResult<WideConn> {
        Ok(WideConn {
            read: self.bf16(&format!("{prefix}.reader.read_logit"), &[3])?,
            write: self.bf16(&format!("{prefix}.writer.write_logit"), &[3])?,
            retention: self.bf16(
                &format!("{prefix}.writer.discount.retention_logit"),
                &[3],
            )?,
        })
    }
}

fn load_gdp(tm: &TensorMap, attn: &str) -> EResult<GdpWeights> {
    Ok(GdpWeights {
        wq: tm.int8_lin(&format!("{attn}.wq"), 3072, 3072)?,
        wk: tm.int8_lin(&format!("{attn}.wk"), 9216, 3072)?,
        wv: tm.int8_lin(&format!("{attn}.wv"), 4608, 3072)?,
        wo_gate: tm.int8_lin(&format!("{attn}.wo_gate"), 1536, 3072)?,
        wo: tm.int8_lin(&format!("{attn}.wo"), 3072, 1536)?,
        w_decay: tm.bf16_mat(&format!("{attn}.w_decay"), 24, 3072)?,
        w_beta: tm.bf16_mat(&format!("{attn}.w_beta"), 72, 3072)?,
        q_conv: tm.bf16(&format!("{attn}.q_conv1d.weight"), &[3072, 4])?,
        k_conv: tm.bf16(&format!("{attn}.k_conv1d.weight"), &[9216, 4])?,
        v_conv: tm.bf16(&format!("{attn}.v_conv1d.weight"), &[4608, 4])?,
        a_log: tm.bf16(&format!("{attn}.decay.A_log"), &[24])?,
        dt_bias: tm.bf16(&format!("{attn}.decay.dt_bias"), &[24])?,
        o_norm: tm.bf16(&format!("{attn}.o_norm.weight"), &[1536])?,
    })
}

fn load_dsa(tm: &TensorMap, attn: &str) -> EResult<DsaWeights> {
    Ok(DsaWeights {
        wq: tm.int8_lin(&format!("{attn}.wq"), 4096, 3072)?,
        wk: tm.int8_lin(&format!("{attn}.wk"), 256, 3072)?,
        wv: tm.int8_lin(&format!("{attn}.wv"), 256, 3072)?,
        wo: tm.int8_lin(&format!("{attn}.wo"), 3072, 4096)?,
        wq_b: tm.int8_lin(&format!("{attn}.indexer.wq_b"), 512, 3072)?,
        wk_idx: tm.bf16_mat(&format!("{attn}.indexer.wk"), 128, 3072)?,
        wproj: tm.bf16_mat(&format!("{attn}.indexer.weights_proj"), 4, 3072)?,
        q_norm_w: tm.bf16(&format!("{attn}.indexer.q_input_norm.weight"), &[3072])?,
        q_norm_b: tm.bf16(&format!("{attn}.indexer.q_input_norm.bias"), &[3072])?,
        k_norm_w: tm.bf16(&format!("{attn}.indexer.k_norm.weight"), &[128])?,
        k_norm_b: tm.bf16(&format!("{attn}.indexer.k_norm.bias"), &[128])?,
    })
}

fn load_moe(tm: &TensorMap, raw: &str, with_shortcut_reader: bool) -> EResult<MoeWeights> {
    let shortcut_read_logit = if with_shortcut_reader {
        tm.bf16(&format!("{raw}.shortcut_moe_reader.read_logit"), &[3])?
    } else {
        0
    };
    Ok(MoeWeights {
        gate: tm.bf16_mat(&format!("{raw}.gate"), 512, 3072)?,
        router_biases: tm.f32(&format!("{raw}.router_biases"), &[512])?,
        down: tm.int8_lin(&format!("{raw}.routed_expert_down_proj"), 768, 3072)?,
        up: tm.int8_lin(&format!("{raw}.routed_expert_up_proj"), 3072, 768)?,
        routed_norm: tm.bf16(&format!("{raw}.routed_expert_norm.weight"), &[768])?,
        shared_w1: tm.int8_lin(&format!("{raw}.shared_experts.w1"), 4096, 3072)?,
        shared_w2: tm.int8_lin(&format!("{raw}.shared_experts.w2"), 3072, 4096)?,
        shortcut_pre_norm: tm.bf16(&format!("{raw}.shortcut_moe_pre_norm.weight"), &[3072])?,
        shortcut_read_logit,
    })
}

fn projection_order(name: &str) -> (&str, &str, u8) {
    if let Some((path, kind)) = name.rsplit_once('.') {
        if let Some((prefix, rank)) = path.rsplit_once('.') {
            let order = match rank {
                "wq" => 0,
                "wk" => 1,
                "wv" => 2,
                _ => return (name, "", 0),
            };
            return (prefix, kind, order);
        }
    }
    (name, "", 0)
}

impl ModelWeights {
    pub fn load_dense(
        gpu: &Gpu,
        config: &Config,
        ckpt: &Checkpoint,
        embed_rows: usize,
    ) -> EResult<ModelWeights> {
        // Allocate dense trunk arena (everything except tok_embeddings and expert slabs).
        let mut names: Vec<&String> = ckpt
            .tensors
            .keys()
            .filter(|k| k.as_str() != "tok_embeddings.weight" && !k.contains(".experts."))
            .collect();
        // Both the signed-byte matrices and their per-channel scales form
        // contiguous Q,K,V runs. Decode keeps the original tensor subviews.
        names.sort_unstable_by_key(|name| projection_order(name));
        let mut total = 0usize;
        let mut offs = Vec::with_capacity(names.len());
        for name in &names {
            let info = ckpt.info(name)?;
            let off = (total + 255) & !255;
            total = off + info.len;
            offs.push(off);
        }
        let total = (total + 255) & !255;
        let arena = DeviceBuf::alloc(total)?;
        let mut tensors = HashMap::with_capacity(names.len());
        let mut staging = Staging::new()?;
        for (name, off) in names.iter().zip(offs.iter()) {
            let view = ckpt.tensor(name)?;
            let dst = arena.ptr() + *off as u64;
            staging.upload(gpu, dst, view.data)?;
            tensors.insert(
                name.to_string(),
                TensorRef {
                    ptr: dst,
                    nbytes: view.data.len(),
                    dtype: view.dtype,
                    shape: view.shape.to_vec(),
                },
            );
        }
        staging.finish(gpu)?;
        drop(staging);

        // File-backed token embeddings: keep a private mmap owner instead of a
        // 1.5 GiB pinned host copy (pages remain reclaimable for desktop SAFE
        // host-RAM headroom; only touched token rows fault in).
        let embed_ckpt = Checkpoint::open(&ckpt.root)?;
        let tok_view = embed_ckpt.tensor("tok_embeddings.weight")?;
        if tok_view.dtype != Dtype::Bf16 || tok_view.shape != [262144, 3072] {
            return Err("unexpected tok_embeddings layout".into());
        }
        let tok_embed_base = tok_view.data.as_ptr() as usize;
        let info = embed_ckpt.info("tok_embeddings.weight")?;
        let shard = &embed_ckpt.shards[info.shard];
        // Both are advisory. Restrict readahead to the embedding tensor,
        // and round madvise down to a page within this whole-file mapping.
        if let Ok(file) = std::fs::File::open(embed_ckpt.root.join(&shard.file_name)) {
            use std::os::fd::AsRawFd;
            unsafe {
                libc::posix_fadvise(file.as_raw_fd(), info.offset as _, info.len as _,
                                    libc::POSIX_FADV_WILLNEED);
            }
        }
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page > 0 {
            let prefix = info.offset % page as usize;
            unsafe {
                libc::madvise((tok_embed_base - prefix) as *mut _, info.len + prefix,
                              libc::MADV_HUGEPAGE);
            }
        }
        // m_cap * 3072 * 2 = 3.0 MiB at chunk_size 512.
        let embed_stage = PinnedBuf::alloc(embed_rows * 3072 * 2)?;
        let embed_event = Event::new_sync()?;
        embed_event.record(&gpu.compute)?;

        let tm = TensorMap { map: &tensors };
        let mut blocks = Vec::with_capacity(40);
        let mut gdp_i = 0usize;
        let mut dsa_i = 0usize;
        let mut moe_i = 0usize;

        for blk in &config.blocks {
            let raw_attn = blk.raw_attn;
            let raw_attn_s = format!("layers.{raw_attn}");
            let attn_prefix = format!("{raw_attn_s}.attention");
            let attn_conn = tm.wide_conn(&format!("{raw_attn_s}.attention_connection"))?;
            let attention = WideNorm {
                conn: attn_conn,
                norm_w: tm.bf16(&format!("{raw_attn_s}.attention_norm.weight"), &[3072])?,
            };

            let mixer = match blk.mixer {
                MixerKind::Gdp => {
                    let w = load_gdp(&tm, &attn_prefix)?;
                    MixerWeights::Gdp(w)
                }
                MixerKind::Dsa => MixerWeights::Dsa(load_dsa(&tm, &attn_prefix)?),
            };
            let dsa_index = if blk.mixer == MixerKind::Dsa {
                let i = dsa_i;
                dsa_i += 1;
                Some(i)
            } else {
                None
            };
            let gdp_index = if blk.mixer == MixerKind::Gdp {
                let i = gdp_i;
                gdp_i += 1;
                Some(i)
            } else {
                None
            };

            let (ffn_norm, ffn_conn, ffn, moe_index) = match blk.ffn {
                FfnKind::None => (None, None, FfnWeights::None, None),
                FfnKind::Dense => {
                    let raw_ffn = blk.raw_ffn.ok_or("dense block missing raw ffn")?;
                    let raw_ffn_s = format!("layers.{raw_ffn}");
                    let conn = tm.wide_conn(&format!("{raw_ffn_s}.ffn_connection"))?;
                    let norm = tm.bf16(&format!("{raw_ffn_s}.ffn_norm.weight"), &[3072])?;
                    let w1 = tm.int8_lin(&format!("{raw_ffn_s}.ffn.ffn.w1"), 12288, 3072)?;
                    let w2 = tm.int8_lin(&format!("{raw_ffn_s}.ffn.ffn.w2"), 3072, 12288)?;
                    (
                        Some(norm),
                        Some(WideNorm {
                            conn,
                            norm_w: norm,
                        }),
                        FfnWeights::Dense(DenseFfn { w1, w2 }),
                        None,
                    )
                }
                FfnKind::Moe => {
                    let raw_ffn = blk.raw_ffn.ok_or("MoE block missing raw ffn")?;
                    let raw_ffn_s = format!("layers.{raw_ffn}");
                    let conn = tm.wide_conn(&format!("{raw_ffn_s}.ffn_connection"))?;
                    let norm = tm.bf16(&format!("{raw_ffn_s}.ffn_norm.weight"), &[3072])?;
                    let moe = load_moe(&tm, &raw_ffn_s, true)?;
                    let mi = moe_i;
                    moe_i += 1;
                    // Validate against manifest order.
                    let expect: &MoEBlock = config
                        .moe_blocks
                        .get(mi)
                        .ok_or("too many MoE blocks")?;
                    if expect.block_index != blk.index || expect.raw_layer != raw_ffn {
                        return Err(format!(
                            "MoE manifest order mismatch at {mi}: block {} raw {} vs {} raw {}",
                            blk.index, raw_ffn, expect.block_index, expect.raw_layer
                        )
                        .into());
                    }
                    (
                        Some(norm),
                        Some(WideNorm {
                            conn,
                            norm_w: norm,
                        }),
                        FfnWeights::Moe(moe),
                        Some(mi),
                    )
                }
            };
            let _ = ffn_norm;

            blocks.push(BlockWeights {
                block_index: blk.index as usize,
                raw_attn,
                raw_ffn: blk.raw_ffn,
                mixer_kind: blk.mixer,
                ffn_kind: blk.ffn,
                attention,
                ffn_conn,
                mixer,
                ffn,
                gdp_index,
                dsa_index,
                moe_index,
            });
        }
        if blocks.len() != 40 || gdp_i != 32 || dsa_i != 8 || moe_i != 28 {
            return Err("unexpected loaded block counts".into());
        }

        let output = tm.int8_lin("output", 262144, 3072)?;
        let readout = WideNorm {
            conn: WideConn {
                read: tm.bf16("wide_residual_readout.read_logit", &[3])?,
                write: 0,
                retention: 0,
            },
            norm_w: tm.bf16("norm.weight", &[3072])?,
        };
        let mtp_norm = tm.bf16("mtp_norm.weight", &[3072])?;
        let mtp_norm_e = tm.bf16("mtp_norm_e.weight", &[3072])?;
        let mtp_norm_h = tm.bf16("mtp_norm_h.weight", &[3072])?;
        let mtp_linear = tm.int8_lin("mtp_linear", 3072, 6144)?;
        let mtp_attention_norm =
            tm.bf16("mtp_layers.0.attention_norm.weight", &[3072])?;
        let mtp_ffn_norm = tm.bf16("mtp_layers.0.ffn_norm.weight", &[3072])?;
        let mtp_shortcut_pre =
            tm.bf16("mtp_layers.0.shortcut_moe_pre_norm.weight", &[3072])?;
        let mtp_dsa = load_dsa(&tm, "mtp_layers.0.attention")?;
        let mtp_moe = load_moe(&tm, "mtp_layers.0", false)?;
        let mtp = MtpWeights {
            mtp_norm,
            mtp_norm_e,
            mtp_norm_h,
            mtp_linear,
            attention_norm: mtp_attention_norm,
            ffn_norm: mtp_ffn_norm,
            shortcut_pre_norm: mtp_shortcut_pre,
            dsa: mtp_dsa,
            moe: mtp_moe,
        };

        let mtp_layout = MtpLayout::from_formats(
            ExpertFormat::from_name(&config.quant.mtp_moe.w1)?,
            ExpertFormat::from_name(&config.quant.mtp_moe.w2)?,
        )?;
        Ok(ModelWeights {
            arena,
            tensors,
            blocks,
            mtp,
            output,
            readout,
            embed_ckpt,
            tok_embed_base,
            embed_stage,
            embed_event,
            tok_rows: 262144,
            tok_dim: 3072,
            mtp_layout,
            mtp_experts: None,
        })
    }

    /// Allocate and upload MTP routed experts (V1 AbsVQ-8D-256 or V3 AbsVQ-8D-16 W1
    /// + AbsVQ-8D-16 W2) interleaved into one contiguous record arena.
    pub fn load_mtp_experts(&mut self, gpu: &Gpu, ckpt: &Checkpoint) -> EResult<()> {
        let w1w_name = "mtp_layers.0.experts.w1.weight";
        let w1s_name = "mtp_layers.0.experts.w1.scale";
        let w2w_name = "mtp_layers.0.experts.w2.weight";
        let w2s_name = "mtp_layers.0.experts.w2.scale";
        let w1w = ckpt.tensor(w1w_name)?;
        let w1s = ckpt.tensor(w1s_name)?;
        let w2w = ckpt.tensor(w2w_name)?;
        let w2s = ckpt.tensor(w2s_name)?;
        let ok = |v: &nemochonk_model::safetensors::TensorView,
                  dt: Dtype,
                  sh: &[usize]| -> EResult<()> {
            if v.dtype != dt || v.shape != sh {
                return Err(format!(
                    "MTP expert tensor layout mismatch: {:?} {:?}",
                    v.dtype, v.shape
                )
                .into());
            }
            Ok(())
        };
        let ml = self.mtp_layout;
        ok(&w1w, Dtype::U8, &[512, 4096, ml.w1_weight_bytes / 4096])?;
        ok(&w1s, Dtype::F16, &[512, 4096, ml.w1_scale_bytes / (4096 * 2)])?;
        ok(&w2w, Dtype::U8, &[512, 768, ml.w2_weight_bytes / 768])?;
        ok(&w2s, Dtype::F16, &[512, 768, ml.w2_scale_bytes / (768 * 2)])?;
        let total = 512 * ml.record_size;
        let arena = DeviceBuf::alloc(total)?;
        let base = arena.ptr();
        let mut staging = Staging::new()?;
        let w1w_e = ml.w1_weight_bytes;
        let w1s_e = ml.w1_scale_bytes;
        let w2w_e = ml.w2_weight_bytes;
        let w2s_e = ml.w2_scale_bytes;
        for e in 0..512usize {
            let dst = base + (e * ml.record_size) as u64;
            staging.upload(gpu, dst, &w1w.data[e * w1w_e..(e + 1) * w1w_e])?;
            staging.upload(
                gpu,
                dst + ml.w1_weight_bytes as u64,
                &w1s.data[e * w1s_e..(e + 1) * w1s_e],
            )?;
            staging.upload(
                gpu,
                dst + ml.w2_weight_off as u64,
                &w2w.data[e * w2w_e..(e + 1) * w2w_e],
            )?;
            staging.upload(
                gpu,
                dst + ml.w2_scale_off as u64,
                &w2s.data[e * w2s_e..(e + 1) * w2s_e],
            )?;
        }
        staging.finish(gpu)?;
        drop(staging);
        self.mtp_experts = Some(arena);
        Ok(())
    }
}
