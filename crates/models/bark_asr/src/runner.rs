//! End-to-end bare-metal `sm_120a` inference runner for `Underdog-Bark-3.0-Pro` and `Plus`.

use crate::audio::{
    load_wav, resample_linear, split_at_pauses, MelFrontend, DEFAULT_LEADING_PAD_SAMPLES,
    HOP_LENGTH, SAMPLE_RATE,
};
use crate::config::{BarkAsrConfig, BarkFormat, BarkPrecision, BarkVocab};
use crate::kernels::{BarkSm120Kernels, ACT_BIAS, ACT_BIAS_RELU, ACT_NONE, ACT_SILU, ACT_SILU_FP16};
use crate::weights::{BarkLinear, BarkWeights};
use nemochonk_cuda::{CaptureMode, Context, Device, DeviceBuf, Event, GraphExec, PinnedBuf, Stream};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct TranscriptToken {
    pub id: u32,
    pub text: String,
    pub frame: u32,
    pub duration_frames: u32,
    pub timestamp_s: f32,
}

#[derive(Debug, Clone)]
pub struct TranscriptResult {
    pub text: String,
    pub tokens: Vec<TranscriptToken>,
    pub audio_duration_s: f32,
    pub frontend_ms: f64,
    pub encoder_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub realtime_factor: f64,
}

struct ScratchBufs {
    max_t_mel: usize,
    max_t_enc: usize,
    max_pcm: usize,
    pcm_f32: DeviceBuf,
    fe_window: DeviceBuf,
    fe_tw_re: DeviceBuf,
    fe_tw_im: DeviceBuf,
    fe_mel: DeviceBuf,
    fe_mel_rng: DeviceBuf,
    mel_f32: DeviceBuf,
    sub_b0: DeviceBuf, // [T1, 256, 64] bf16
    sub_b1: DeviceBuf, // [T2, 256, 32] bf16
    sub_b2: DeviceBuf, // [T3, 256, 16] bf16
    x: DeviceBuf,      // [T, 1024] bf16
    norm: DeviceBuf,   // [T, 1024] bf16
    ff_h: DeviceBuf,   // [T, 4096] bf16
    tmp_d: DeviceBuf,  // [T, 1024] bf16
    q: DeviceBuf,      // [T, 1024] bf16
    k: DeviceBuf,      // [T, 1024] bf16
    v: DeviceBuf,      // [T, 1024] bf16
    pos_emb: DeviceBuf, // [2T-1, 1024] bf16
    rel_k: DeviceBuf,   // [2T-1, 1024] bf16
    bd_raw: DeviceBuf,  // [H, T, 2T-1] bf16
    conv_u: DeviceBuf,  // [T, 2048] bf16
    enc_proj: DeviceBuf, // [T, 640] bf16
    // Optional MXFP8 dynamic activation scratch (ping-ponged so fused SiLU+quant never aliases!).
    act_q: DeviceBuf, // [max(2T-1, T), 1024] u8
    act_s: DeviceBuf, // [max(2T-1, T), 32] u8
    ff_q: DeviceBuf,  // [T, 4096] u8
    ff_s: DeviceBuf,  // [T, 128] u8
    pos_q: DeviceBuf, // [2T-1, 1024] u8
    pos_s: DeviceBuf, // [2T-1, 32] u8
    // Pre-converted FP16 activation scratch for full-rate 141.4 TF Levels2 FP16-ACC.
    l2_a_f16: DeviceBuf,   // [max(2T-1*H, T*inter)] u16
    l2_pos_f16: DeviceBuf, // [2T-1, H] u16 (converted once outside 24-layer loop!)
    // FA4 QMMA.SF packed K/V/R scratch (B=1).
    fa4_k_q: DeviceBuf,  // [H * t_pad, 128] u8
    fa4_k_s: DeviceBuf,  // [H * t_pad] u32
    fa4_v_q: DeviceBuf,  // [H * t_pad, 128] u8
    fa4_v_lv: DeviceBuf, // [H * t_pad] f32
    fa4_v_iv: DeviceBuf, // [H * t_pad] f32
    fa4_r_q: DeviceBuf,  // [H * (n_pos + 256), 128] u8
    fa4_r_s: DeviceBuf,  // [H * (n_pos + 256)] u32
    // Bark-100MFU: BK=64 1D TMA-SF scale planes + Stream-K partials/counters.
    act_s_k64: DeviceBuf,
    ff_s_k64: DeviceBuf,
    pos_s_k64: DeviceBuf,
    sk_part: DeviceBuf,
    sk_cnt: DeviceBuf,
    // Lock #33: Opt-in NVFP4 (OMMA.SF BK=128) dynamic activation scratch.
    nvfp4_act_q: DeviceBuf,
    nvfp4_act_s: DeviceBuf,
    nvfp4_act_rs: DeviceBuf,
    nvfp4_ff_q: DeviceBuf,
    nvfp4_ff_s: DeviceBuf,
    nvfp4_pos_q: DeviceBuf,
    nvfp4_pos_s: DeviceBuf,
    nvfp4_pos_rs: DeviceBuf,
    // TDT decoder scratch + outputs.
    tdt_ws: DeviceBuf,
    tdt_tokens: DeviceBuf,
    tdt_frames: DeviceBuf,
    tdt_durs: DeviceBuf,
    tdt_count: DeviceBuf,
    zero_hdr: PinnedBuf, // 64 zero bytes for async reset
}

impl ScratchBufs {
    fn alloc(cfg: &BarkAsrConfig, max_t_mel: usize, fe: &MelFrontend) -> Result<Self, String> {
        let e = &cfg.encoder_config;
        let h = e.hidden_size;
        let inter = e.intermediate_size;
        let nh = e.num_attention_heads;
        let hd = cfg.decoder_hidden_size;
        let t1 = (max_t_mel - 1) / 2 + 1;
        let t2 = (t1 - 1) / 2 + 1;
        let t3 = (t2 - 1) / 2 + 1;
        let max_t_enc = t3.max(16);
        let n_pos = 2 * max_t_enc - 1;
        let bd_stride = (n_pos + 7) & !7;
        let t_pad_max = (max_t_enc + 63) & !63;
        let r_stride_max = n_pos + 256;
        let max_out_tokens = max_t_enc * cfg.max_symbols_per_step;
        let max_pcm = (max_t_mel * HOP_LENGTH).max(SAMPLE_RATE);

        let a = |bytes: usize| DeviceBuf::alloc(bytes.max(16)).map_err(|err| err.to_string());
        let upload_f32 = |v: &[f32]| -> Result<DeviceBuf, String> {
            let b = a(v.len() * 4)?;
            let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            b.copy_from_host(raw).map_err(|err| err.to_string())?;
            Ok(b)
        };
        let zero_hdr = PinnedBuf::alloc(64).map_err(|err| err.to_string())?;
        zero_hdr.write_bytes(0, &[0u8; 64]).map_err(|err| err.to_string())?;
        // Transpose mel_filters [128, 257] -> [257, 128] once at alloc for 100% coalesced GPU reads!
        let n_mels = e.num_mel_bins;
        let n_bins = fe.mel_filters.len() / n_mels;
        let mut fe_mel_t = vec![0.0f32; fe.mel_filters.len()];
        let mut fe_mel_rng = vec![0u32; n_mels * 2];
        for m in 0..n_mels {
            let mut k0 = n_bins;
            let mut k1 = 0usize;
            for k in 0..n_bins {
                let v = fe.mel_filters[m * n_bins + k];
                fe_mel_t[k * n_mels + m] = v;
                if v != 0.0 {
                    if k < k0 { k0 = k; }
                    if k + 1 > k1 { k1 = k + 1; }
                }
            }
            if k0 > k1 { k0 = 0; k1 = 0; }
            fe_mel_rng[m * 2] = k0 as u32;
            fe_mel_rng[m * 2 + 1] = k1 as u32;
        }
        let fe_mel_rng_buf = a(fe_mel_rng.len() * 4)?;
        let rng_raw = unsafe { std::slice::from_raw_parts(fe_mel_rng.as_ptr() as *const u8, fe_mel_rng.len() * 4) };
        fe_mel_rng_buf.copy_from_host(rng_raw).map_err(|err| err.to_string())?;

        let m_pad_enc = max_t_enc.next_multiple_of(128);
        let m_pad_pos = n_pos.next_multiple_of(128);
        let act_s_k64 = a((h / 64) * m_pad_enc * 2)?;
        let ff_s_k64 = a((inter / 64) * m_pad_enc * 2)?;
        let pos_s_k64 = a((h / 64) * m_pad_pos * 2)?;
        let sk_part = a(48 * 128 * 256 * 4)?;
        let sk_cnt = a(16384 * 4)?;
        let zero_sk = vec![0u8; 16384 * 4];
        sk_cnt.copy_from_host(&zero_sk).map_err(|err| err.to_string())?;
        let z_act = vec![0u8; (h / 64) * m_pad_enc * 2];
        act_s_k64.copy_from_host(&z_act).map_err(|err| err.to_string())?;
        let z_ff = vec![0u8; (inter / 64) * m_pad_enc * 2];
        ff_s_k64.copy_from_host(&z_ff).map_err(|err| err.to_string())?;
        let z_pos = vec![0u8; (h / 64) * m_pad_pos * 2];
        pos_s_k64.copy_from_host(&z_pos).map_err(|err| err.to_string())?;
        let nvfp4_act_q = a(max_t_enc * (h / 2))?;
        let nvfp4_act_s = a((h / 128) * m_pad_enc * 8)?;
        nvfp4_act_s.copy_from_host(&vec![0u8; (h / 128) * m_pad_enc * 8]).map_err(|err| err.to_string())?;
        let nvfp4_act_rs = a(max_t_enc * 4)?;
        let nvfp4_ff_q = a(max_t_enc * (inter / 2))?;
        let nvfp4_ff_s = a((inter / 128) * m_pad_enc * 8)?;
        nvfp4_ff_s.copy_from_host(&vec![0u8; (inter / 128) * m_pad_enc * 8]).map_err(|err| err.to_string())?;
        let nvfp4_pos_q = a(n_pos * (h / 2))?;
        let nvfp4_pos_s = a((h / 128) * m_pad_pos * 8)?;
        nvfp4_pos_s.copy_from_host(&vec![0u8; (h / 128) * m_pad_pos * 8]).map_err(|err| err.to_string())?;
        let nvfp4_pos_rs = a(n_pos * 4)?;

        Ok(Self {
            max_t_mel,
            max_t_enc,
            max_pcm,
            pcm_f32: a(max_pcm * 4)?,
            fe_window: upload_f32(&fe.window_f32())?,
            fe_tw_re: upload_f32(&fe.tw_re_f32())?,
            fe_tw_im: upload_f32(&fe.tw_im_f32())?,
            fe_mel: upload_f32(&fe_mel_t)?,
            fe_mel_rng: fe_mel_rng_buf,
            mel_f32: a(max_t_mel * e.num_mel_bins * 4)?,
            sub_b0: a(t1 * 256 * 64 * 2)?,
            sub_b1: a(t2 * 256 * 32 * 2)?,
            sub_b2: a(t3 * 256 * 16 * 2)?,
            x: a(max_t_enc * h * 2)?,
            norm: a(max_t_enc * h * 2)?,
            ff_h: a(max_t_enc * inter * 2)?,
            tmp_d: a(max_t_enc * h * 2)?,
            q: a(max_t_enc * h * 2)?,
            k: a(max_t_enc * h * 2)?,
            v: a(max_t_enc * h * 2)?,
            pos_emb: a(n_pos * h * 2)?,
            rel_k: a(n_pos * h * 2)?,
            bd_raw: a(nh * max_t_enc * bd_stride * 2)?,
            conv_u: a(max_t_enc * 2 * h * 2)?,
            enc_proj: a(max_t_enc * hd * 2)?,
            act_q: a(n_pos * h)?,
            act_s: a(n_pos * (h / 32))?,
            ff_q: a(max_t_enc * inter)?,
            ff_s: a(max_t_enc * (inter / 32))?,
            pos_q: a(n_pos * h)?,
            pos_s: a(n_pos * (h / 32))?,
            l2_a_f16: a((n_pos * h).max(max_t_enc * inter) * 2)?,
            l2_pos_f16: a(n_pos * h * 2)?,
            fa4_k_q: a(nh * t_pad_max * 128)?,
            fa4_k_s: a(nh * t_pad_max * 4)?,
            fa4_v_q: a(nh * t_pad_max * 128)?,
            fa4_v_lv: a(nh * t_pad_max * 4)?,
            fa4_v_iv: a(nh * t_pad_max * 4)?,
            fa4_r_q: a(nh * r_stride_max * 128)?,
            fa4_r_s: a(nh * r_stride_max * 4)?,
            act_s_k64,
            ff_s_k64,
            pos_s_k64,
            sk_part,
            sk_cnt,
            nvfp4_act_q,
            nvfp4_act_s,
            nvfp4_act_rs,
            nvfp4_ff_q,
            nvfp4_ff_s,
            nvfp4_pos_q,
            nvfp4_pos_s,
            nvfp4_pos_rs,
            tdt_ws: a(64 + 7 * hd * 4 + 512 * 4 + 8 * hd * 4)?,
            tdt_tokens: a(max_out_tokens * 4)?,
            tdt_frames: a(max_out_tokens * 4)?,
            tdt_durs: a(max_out_tokens * 4)?,
            tdt_count: a(16)?,
            zero_hdr,
        })
    }
}

pub struct BarkAsrEngine {
    pub config: BarkAsrConfig,
    pub format: BarkFormat,
    pub precision: BarkPrecision,
    pub vocab: BarkVocab,
    frontend: MelFrontend,
    kernels: BarkSm120Kernels,
    weights: BarkWeights,
    scratch: ScratchBufs,
    ev_start: Event,
    ev_enc_end: Event,
    ev_dec_end: Event,
    graphs: HashMap<(usize, usize), GraphExec>,
    pub use_cuda_graph: bool,
    stream: Stream,
    pub leading_pad_samples: usize,
    pub max_chunk_s: f64,
    pub min_chunk_s: f64,
    // Dropped LAST so all CUDA DeviceBuf/Event/Stream/Module/GraphExec handles release while context is alive!
    _ctx: Context,
}

// Safety: all GPU state belongs to the primary CUDA context; callers serialize access
// with `&mut self` (or `Mutex<BarkAsrEngine>` in `serve_audio`), and `transcribe_pcm_single_pass`
// calls `self._ctx.set_current()` so worker threads always bind the primary context.
unsafe impl Send for BarkAsrEngine {}

impl BarkAsrEngine {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self, String> {
        Self::load_with_precision(model_dir, BarkPrecision::Native)
    }

    pub fn load_with_precision(
        model_dir: impl AsRef<Path>,
        precision: BarkPrecision,
    ) -> Result<Self, String> {
        let model_dir = model_dir.as_ref();
        let (format, config) = BarkAsrConfig::from_model_dir(model_dir)?;
        let vocab = BarkVocab::from_model_dir(model_dir, &config)?;
        let dev = Device::get(0).map_err(|e| e.to_string())?;
        let ctx = Context::primary(&dev).map_err(|e| e.to_string())?;
        // Default 0 MiB: empirical RTX 5070 L2 A/B (0 vs 18 vs 30 MiB) showed unified 48 MiB L2 wins
        // (+4.6% on 55.15s enc, +1.3% on B=32, zero decoder regression!). Override via NEMOCHONK_BARK_PERSIST_L2_MB.
        let l2_mb: usize = std::env::var("NEMOCHONK_BARK_PERSIST_L2_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
            .min(30);
        if l2_mb > 0 {
            let _ = nemochonk_cuda::set_persisting_l2_cache_size(l2_mb << 20);
        }
        let stream = Stream::non_blocking().map_err(|e| e.to_string())?;
        let kernels = BarkSm120Kernels::load(&dev).map_err(|e| e.to_string())?;
        let weights = BarkWeights::load(model_dir, &config, format, precision, &kernels, &stream)?;
        let frontend = MelFrontend::new();
        // Default scratch supports single-pass clips up to ~65 s (6501 mel frames -> 813 enc frames).
        let scratch = ScratchBufs::alloc(&config, 6505, &frontend)?;
        let ev_start = Event::new().map_err(|e| e.to_string())?;
        let ev_enc_end = Event::new().map_err(|e| e.to_string())?;
        let ev_dec_end = Event::new().map_err(|e| e.to_string())?;
        Ok(Self {
            config,
            format,
            precision,
            vocab,
            frontend,
            kernels,
            weights,
            scratch,
            ev_start,
            ev_enc_end,
            ev_dec_end,
            graphs: HashMap::new(),
            use_cuda_graph: true,
            stream,
            leading_pad_samples: DEFAULT_LEADING_PAD_SAMPLES,
            max_chunk_s: 30.0,
            min_chunk_s: 5.0,
            _ctx: ctx,
        })
    }

    pub fn vram_weights_bytes(&self) -> usize {
        self.weights.total_vram_bytes
    }

    pub fn nvfp4_mode(&self) -> crate::config::BarkNvfp4Mode {
        self.weights.nvfp4_mode
    }

    pub fn bench_gemm_shapes(&mut self) -> Result<(), String> {
        if self.precision == BarkPrecision::Nvfp4 {
            return self.bench_nvfp4_gemm_shapes();
        }
        let ev0 = Event::new().map_err(|e| e.to_string())?;
        let ev1 = Event::new().map_err(|e| e.to_string())?;
        let max_m = 4128usize;
        let a_bf = DeviceBuf::alloc(max_m * 4096 * 2).map_err(|e| e.to_string())?;
        let a_q = DeviceBuf::alloc(max_m * 4096).map_err(|e| e.to_string())?;
        let a_s = DeviceBuf::alloc(max_m * 128).map_err(|e| e.to_string())?;
        let b_bf = DeviceBuf::alloc(4096 * 1024 * 2).map_err(|e| e.to_string())?;
        let b_q = DeviceBuf::alloc(4096 * 1024).map_err(|e| e.to_string())?;
        let b_s = DeviceBuf::alloc(4096 * 32).map_err(|e| e.to_string())?;
        let c = DeviceBuf::alloc(max_m * 4096 * 2).map_err(|e| e.to_string())?;
        let out_q = DeviceBuf::alloc(max_m * 4096).map_err(|e| e.to_string())?;
        let out_s = DeviceBuf::alloc(max_m * 128).map_err(|e| e.to_string())?;
        let time_fn = |label: &str, m: usize, n: usize, k: usize, peak: f64, bytes: f64, f: &dyn Fn() -> Result<(), String>| -> Result<(), String> {
            f()?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
            let iters = 20;
            ev0.record(&self.stream).map_err(|e| e.to_string())?;
            for _ in 0..iters { f()?; }
            ev1.record(&self.stream).map_err(|e| e.to_string())?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
            let ms = Event::elapsed_ms(&ev0, &ev1).map_err(|e| e.to_string())? as f64 / iters as f64;
            let tf = (2.0 * m as f64 * n as f64 * k as f64 / 1e12) / (ms / 1000.0);
            let gbs = (bytes / 1e9) / (ms / 1000.0);
            println!(
                "  {label:30} M={m:4} N={n:4} K={k:4} => {ms:.4}ms | {tf:6.1} TF ({:5.1}% of {peak:.1} TF) | {gbs:6.1} GB/s ({:5.1}% MBU)",
                100.0 * tf / peak,
                100.0 * gbs / 642.7
            );
            Ok(())
        };
        for (m, n, k) in [
            (129, 4096, 1024),
            (129, 3072, 1024),
            (129, 1024, 1024),
            (693, 4096, 1024),
            (693, 1024, 4096),
            (4128, 4096, 1024),
            (4128, 1024, 4096),
            (4128, 3072, 1024),
            (4128, 1024, 1024),
        ] {
            let bf_bytes = ((m * k + n * k + m * n) * 2) as f64;
            let fp8_bytes = (m * k + n * k + m * k / 32 + n * k / 32 + m * n * 2) as f64;
            let fp8_q_bytes = (m * k + n * k + m * k / 32 + n * k / 32 + m * n + m * n / 32) as f64;
            let a_map128 = BarkSm120Kernels::encode_tma_map_128(a_q.ptr(), m, k, 128).map_err(|e| e.to_string())?;
            let a_map64 = BarkSm120Kernels::encode_tma_map_128(a_q.ptr(), m, k, 64).map_err(|e| e.to_string())?;
            let b_map128 = BarkSm120Kernels::encode_tma_map_128(b_q.ptr(), n, k, 128).map_err(|e| e.to_string())?;
            let b_map64 = BarkSm120Kernels::encode_tma_map_128(b_q.ptr(), n, k, 64).map_err(|e| e.to_string())?;
            let b_map256 = BarkSm120Kernels::encode_tma_map_128(b_q.ptr(), n, k, 256).map_err(|e| e.to_string())?;
            time_fn("BF16 HMMA (71.5 TF peak)", m, n, k, 71.5, bf_bytes, &|| {
                self.kernels.bf16_gemm(&self.stream, a_bf.ptr(), b_bf.ptr(), 0, c.ptr(), m, n, k, ACT_NONE).map_err(|e| e.to_string())
            })?;
            time_fn("MXFP8 old BK=64 cp.async", m, n, k, 281.2, fp8_bytes, &|| {
                self.kernels.mxfp8_gemm(&self.stream, a_q.ptr(), a_s.ptr(), b_q.ptr(), b_s.ptr(), c.ptr(), m, n, k, ACT_NONE).map_err(|e| e.to_string())
            })?;
            time_fn("MXFP8 TMA 128x128x128 3s", m, n, k, 281.2, fp8_bytes, &|| {
                self.kernels.mxfp8_tma_bf16(&self.stream, 1, &a_map128, &b_map128, a_s.ptr(), b_s.ptr(), c.ptr(), m, n, k, 0.0).map_err(|e| e.to_string())
            })?;
            time_fn("MXFP8 TMA 128x256x128 2s", m, n, k, 281.2, fp8_bytes, &|| {
                self.kernels.mxfp8_tma_bf16(&self.stream, 5, &a_map128, &b_map256, a_s.ptr(), b_s.ptr(), c.ptr(), m, n, k, 0.0).map_err(|e| e.to_string())
            })?;
            time_fn("MXFP8 TMA 64x128x128 3s", m, n, k, 281.2, fp8_bytes, &|| {
                self.kernels.mxfp8_tma_bf16(&self.stream, 3, &a_map64, &b_map128, a_s.ptr(), b_s.ptr(), c.ptr(), m, n, k, 0.0).map_err(|e| e.to_string())
            })?;
            time_fn("MXFP8 TMA 64x64x128 4s", m, n, k, 281.2, fp8_bytes, &|| {
                self.kernels.mxfp8_tma_bf16(&self.stream, 4, &a_map64, &b_map64, a_s.ptr(), b_s.ptr(), c.ptr(), m, n, k, 0.0).map_err(|e| e.to_string())
            })?;
            if n == 4096 {
                time_fn("MXFP8 TMA 128x128 3s SiLU+Q", m, n, k, 281.2, fp8_q_bytes, &|| {
                    self.kernels.mxfp8_tma_silu_q(&self.stream, 1, &a_map128, &b_map128, a_s.ptr(), b_s.ptr(), out_q.ptr(), out_s.ptr(), m, n, k).map_err(|e| e.to_string())
                })?;
                time_fn("MXFP8 TMA 128x256 2s SiLU+Q", m, n, k, 281.2, fp8_q_bytes, &|| {
                    self.kernels.mxfp8_tma_silu_q(&self.stream, 5, &a_map128, &b_map256, a_s.ptr(), b_s.ptr(), out_q.ptr(), out_s.ptr(), m, n, k).map_err(|e| e.to_string())
                })?;
                time_fn("MXFP8 TMA 64x128 3s SiLU+Q", m, n, k, 281.2, fp8_q_bytes, &|| {
                    self.kernels.mxfp8_tma_silu_q(&self.stream, 3, &a_map64, &b_map128, a_s.ptr(), b_s.ptr(), out_q.ptr(), out_s.ptr(), m, n, k).map_err(|e| e.to_string())
                })?;
            }
            if n == 3072 {
                time_fn("MXFP8 TMA 128x128 3s QKV", m, n, k, 281.2, fp8_bytes, &|| {
                    self.kernels.mxfp8_tma_qkv(&self.stream, 1, &a_map128, &b_map128, a_s.ptr(), b_s.ptr(), c.ptr(), c.ptr() + (m * 1024 * 2) as u64, c.ptr() + (m * 2048 * 2) as u64, m, n, k).map_err(|e| e.to_string())
                })?;
                time_fn("MXFP8 TMA 128x256 2s QKV", m, n, k, 281.2, fp8_bytes, &|| {
                    self.kernels.mxfp8_tma_qkv(&self.stream, 5, &a_map128, &b_map256, a_s.ptr(), b_s.ptr(), c.ptr(), c.ptr() + (m * 1024 * 2) as u64, c.ptr() + (m * 2048 * 2) as u64, m, n, k).map_err(|e| e.to_string())
                })?;
            }
            if let BarkLinear::Levels2 { ref packed, ref lut_prmt4, lut_stride_u4, ref codes, ref lut8, .. } = self.weights.layers[0].ff1_w1 {
                if n == 4096 && k == 1024 {
                    let l2_bytes = (m * k * 2 + n * k / 2 + n * 16 + m * n * 2) as f64;
                    if let (Some(c_old), Some(l_old)) = (codes, lut8) {
                        time_fn("Levels2 OLD (BF16 71.5 TF)", m, n, k, 71.5, l2_bytes, &|| {
                            self.kernels.levels2_gemm(&self.stream, a_bf.ptr(), c_old.ptr(), l_old.ptr(), c.ptr(), m, n, k, ACT_NONE).map_err(|e| e.to_string())
                        })?;
                    }
                    self.kernels.bf16_to_fp16(&self.stream, a_bf.ptr(), self.scratch.l2_a_f16.ptr(), m * k).map_err(|e| e.to_string())?;
                    for (lv, name) in [(1, "Levels2 FP16A 128x64"), (2, "Levels2 FP16A 64x128"), (3, "Levels2 FP16A 64x64")] {
                        time_fn(name, m, n, k, 141.4, l2_bytes, &|| {
                            self.kernels.levels2_prmt_gemm(&self.stream, lv, self.scratch.l2_a_f16.ptr(), packed.ptr(), lut_prmt4.ptr(), lut_stride_u4, c.ptr(), m, n, k, ACT_NONE).map_err(|e| e.to_string())
                        })?;
                    }
                }
            }
        }
        Ok(())
    }

    fn bench_nvfp4_gemm_shapes(&mut self) -> Result<(), String> {
        let ev0 = Event::new().map_err(|e| e.to_string())?;
        let ev1 = Event::new().map_err(|e| e.to_string())?;
        let max_m = 4128usize;
        let max_mp = max_m.next_multiple_of(128);
        let a_bf = DeviceBuf::alloc(max_m * 4096 * 2).map_err(|e| e.to_string())?;
        let a_q = DeviceBuf::alloc(max_m * 2048).map_err(|e| e.to_string())?;
        let a_s = DeviceBuf::alloc(32 * max_mp * 8).map_err(|e| e.to_string())?;
        let a_rs = DeviceBuf::alloc(max_m * 4).map_err(|e| e.to_string())?;
        let b_bf = DeviceBuf::alloc(4096 * 1024 * 2).map_err(|e| e.to_string())?;
        let b_q = DeviceBuf::alloc(4096 * 512).map_err(|e| e.to_string())?;
        let b_s = DeviceBuf::alloc(32 * 4096 * 8).map_err(|e| e.to_string())?;
        let b_rs = DeviceBuf::alloc(4096 * 4).map_err(|e| e.to_string())?;
        let c = DeviceBuf::alloc(max_m * 4096 * 2).map_err(|e| e.to_string())?;
        let out_q = DeviceBuf::alloc(max_m * 2048).map_err(|e| e.to_string())?;
        let out_s = DeviceBuf::alloc(32 * max_mp * 8).map_err(|e| e.to_string())?;
        let sk_part = DeviceBuf::alloc(48 * 128 * 256 * 4).map_err(|e| e.to_string())?;
        let sk_cnt = DeviceBuf::alloc(16384 * 4).map_err(|e| e.to_string())?;
        sk_cnt.copy_from_host(&vec![0u8; 16384 * 4]).map_err(|e| e.to_string())?;
        a_rs.copy_from_host(&vec![0u8; max_m * 4]).map_err(|e| e.to_string())?;
        b_rs.copy_from_host(&vec![0u8; 4096 * 4]).map_err(|e| e.to_string())?;
        a_bf.copy_from_host(&vec![0u8; max_m * 1024 * 2]).map_err(|e| e.to_string())?;
        b_bf.copy_from_host(&vec![0u8; 4096 * 1024 * 2]).map_err(|e| e.to_string())?;
        self.kernels.quant_bf16_to_nvfp4_row(&self.stream, a_bf.ptr(), a_q.ptr(), a_s.ptr(), a_rs.ptr(), max_m, max_mp, 1024, false).map_err(|e| e.to_string())?;
        self.kernels.quant_bf16_to_nvfp4_row(&self.stream, b_bf.ptr(), b_q.ptr(), b_s.ptr(), b_rs.ptr(), 4096, 4096, 1024, true).map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let time_fn = |label: &str, m: usize, n: usize, k: usize, bytes: f64, f: &dyn Fn() -> Result<(), String>| -> Result<(), String> {
            f()?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
            let iters = 30;
            ev0.record(&self.stream).map_err(|e| e.to_string())?;
            for _ in 0..iters { f()?; }
            ev1.record(&self.stream).map_err(|e| e.to_string())?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
            let ms = Event::elapsed_ms(&ev0, &ev1).map_err(|e| e.to_string())? as f64 / iters as f64;
            let tf = (2.0 * m as f64 * n as f64 * k as f64 / 1e12) / (ms / 1000.0);
            let gbs = (bytes / 1e9) / (ms / 1000.0);
            println!(
                "  {label:32} M={m:4} N={n:4} K={k:4} => {ms:.4}ms | {tf:6.1} TF ({:5.1}% of 557.0 TF) | {gbs:6.1} GB/s ({:5.1}% MBU)",
                100.0 * tf / 557.0,
                100.0 * gbs / 642.7
            );
            Ok(())
        };
        for (m, n, k) in [
            (129, 4096, 1024),
            (693, 4096, 1024),
            (693, 1024, 4096),
            (4128, 4096, 1024),
            (4128, 1024, 4096),
            (4128, 3072, 1024),
            (4128, 2048, 1024),
            (4128, 1024, 1024),
        ] {
            let nv_bytes = (m * k / 2 + n * k / 2 + m * k / 16 + n * k / 16 + m * n * 2) as f64;
            let nv_q_bytes = (m * k / 2 + n * k / 2 + m * k / 16 + n * k / 16 + m * n / 2 + m * n / 16) as f64;
            let am128 = BarkSm120Kernels::encode_tma_map_64(a_q.ptr(), m, k / 2, 128).map_err(|e| e.to_string())?;
            let bm128 = BarkSm120Kernels::encode_tma_map_64(b_q.ptr(), n, k / 2, 128).map_err(|e| e.to_string())?;
            let bm256 = BarkSm120Kernels::encode_tma_map_64(b_q.ptr(), n, k / 2, 256).map_err(|e| e.to_string())?;
            let bm64 = BarkSm120Kernels::encode_tma_map_64(b_q.ptr(), n, k / 2, 64).map_err(|e| e.to_string())?;
            time_fn("NVFP4 TMA 128x128 5s bf16_sk", m, n, k, nv_bytes, &|| {
                self.kernels.nvfp4_tma128_bf16(&self.stream, true, &am128, &bm128, a_s.ptr(), b_s.ptr(), a_rs.ptr(), b_rs.ptr(), c.ptr(), sk_part.ptr(), sk_cnt.ptr(), m, n, k, 1.0, 0.0).map_err(|e| e.to_string())
            })?;
            time_fn("NVFP4 TMA 128x128 5s bf16_nosk", m, n, k, nv_bytes, &|| {
                self.kernels.nvfp4_tma128_bf16(&self.stream, false, &am128, &bm128, a_s.ptr(), b_s.ptr(), a_rs.ptr(), b_rs.ptr(), c.ptr(), sk_part.ptr(), sk_cnt.ptr(), m, n, k, 1.0, 0.0).map_err(|e| e.to_string())
            })?;
            time_fn("NVFP4 TMA 128x128 5s resid_sk", m, n, k, nv_bytes + (m * n * 2) as f64, &|| {
                self.kernels.nvfp4_tma128_bf16(&self.stream, true, &am128, &bm128, a_s.ptr(), b_s.ptr(), a_rs.ptr(), b_rs.ptr(), c.ptr(), sk_part.ptr(), sk_cnt.ptr(), m, n, k, 1.0, 0.5).map_err(|e| e.to_string())
            })?;
            if n == 4096 {
                time_fn("NVFP4 TMA 128x256 3s bf16_nosk", m, n, k, nv_bytes, &|| {
                    self.kernels.nvfp4_tma128_256_bf16_nosk(&self.stream, &am128, &bm256, a_s.ptr(), b_s.ptr(), a_rs.ptr(), b_rs.ptr(), c.ptr(), m, n, k, 1.0).map_err(|e| e.to_string())
                })?;
                time_fn("NVFP4 TMA 128x128 5s silu_q_sk", m, n, k, nv_q_bytes, &|| {
                    self.kernels.nvfp4_tma128_silu_q_mode(&self.stream, 0, &am128, &bm128, a_s.ptr(), b_s.ptr(), a_rs.ptr(), b_rs.ptr(), out_q.ptr(), out_s.ptr(), sk_part.ptr(), sk_cnt.ptr(), m, n, k, 1.0, 4.0).map_err(|e| e.to_string())
                })?;
                time_fn("NVFP4 TMA 128x128 5s silu_q_nosk", m, n, k, nv_q_bytes, &|| {
                    self.kernels.nvfp4_tma128_silu_q_mode(&self.stream, 2, &am128, &bm128, a_s.ptr(), b_s.ptr(), a_rs.ptr(), b_rs.ptr(), out_q.ptr(), out_s.ptr(), sk_part.ptr(), sk_cnt.ptr(), m, n, k, 1.0, 4.0).map_err(|e| e.to_string())
                })?;
                time_fn("NVFP4 TMA 128x128 5s silu_h64_nosk", m, n, k, nv_q_bytes, &|| {
                    self.kernels.nvfp4_tma128_silu_q_mode(&self.stream, 4, &am128, &bm128, a_s.ptr(), b_s.ptr(), a_rs.ptr(), b_rs.ptr(), out_q.ptr(), out_s.ptr(), sk_part.ptr(), sk_cnt.ptr(), m, n, k, 1.0, 4.0).map_err(|e| e.to_string())
                })?;
                time_fn("NVFP4 TMA 128x256 3s silu_q_nosk", m, n, k, nv_q_bytes, &|| {
                    self.kernels.nvfp4_tma128_silu_q_mode(&self.stream, 1, &am128, &bm256, a_s.ptr(), b_s.ptr(), a_rs.ptr(), b_rs.ptr(), out_q.ptr(), out_s.ptr(), sk_part.ptr(), sk_cnt.ptr(), m, n, k, 1.0, 4.0).map_err(|e| e.to_string())
                })?;
            }
            if n == 3072 {
                time_fn("NVFP4 TMA 128x128 5s qkv_sk", m, n, k, nv_bytes, &|| {
                    self.kernels.nvfp4_tma128_qkv(&self.stream, false, &am128, &bm128, a_s.ptr(), b_s.ptr(), a_rs.ptr(), b_rs.ptr(), c.ptr(), c.ptr() + (m * 1024 * 2) as u64, c.ptr() + (m * 2048 * 2) as u64, sk_part.ptr(), sk_cnt.ptr(), m, n, k, 1.0).map_err(|e| e.to_string())
                })?;
                time_fn("NVFP4 TMA 128x256 3s qkv_sk", m, n, k, nv_bytes, &|| {
                    self.kernels.nvfp4_tma128_256_qkv(&self.stream, false, &am128, &bm256, a_s.ptr(), b_s.ptr(), a_rs.ptr(), b_rs.ptr(), c.ptr(), c.ptr() + (m * 1024 * 2) as u64, c.ptr() + (m * 2048 * 2) as u64, sk_part.ptr(), sk_cnt.ptr(), m, n, k, 1.0).map_err(|e| e.to_string())
                })?;
            }
            if n == 2048 && k == 1024 {
                let glu_bytes = (m * k / 2 + n * k / 2 + m * k / 16 + n * k / 16 + m * 1024 * 2) as f64;
                time_fn("NVFP4 TMA 128x64 5s glu_nosk", m, n, k, glu_bytes, &|| {
                    self.kernels.nvfp4_tma128_128x64_glu(&self.stream, &am128, &bm64, a_s.ptr(), b_s.ptr(), a_rs.ptr(), b_rs.ptr(), c.ptr(), m, 1024, k, 1.0).map_err(|e| e.to_string())
                })?;
            }
        }
        Ok(())
    }

    fn mxfp8_mode() -> i32 {
        match std::env::var("BARK_MXFP8_MODE").as_deref() {
            Ok("old") => -1,
            Ok("cpasync128") => -2,
            Ok("tma_nofuse") => -3,
            Ok("tma128_3s") => 1,
            Ok("tma128_2s") => 2,
            Ok("tma64x128_3s") => 3,
            Ok("tma64x64_4s") => 4,
            Ok("tma128x256_2s") => 5,
            Ok("tma128x64_3s") => 6,
            _ => 0, // R2 default: fused BK=128 TMA auto!
        }
    }

    fn levels2_mode() -> i32 {
        match std::env::var("BARK_LEVELS2_MODE").as_deref() {
            Ok("old") => -1,
            Ok("prmt_128") => 1,
            Ok("prmt_64x128") => 2,
            Ok("prmt_64x64") => 3,
            Ok("prmt_128_true") => 4,
            _ => 0, // R2 default: PRMT+v8.b32 FP16 auto!
        }
    }

    fn fa_mode() -> i32 {
        match std::env::var("BARK_FA_MODE").as_deref() {
            Ok("old") | Ok("0") => -1,
            Ok("fused") => 1,
            Ok("fa4") => 2,
            Ok("fa4_b128") => 3,
            Ok("fa4_b16") => 4,
            Ok("fa4_bf16") => 5,
            Ok("fa4_f16") => 6,
            _ => 0, // Bark-100MFU auto!
        }
    }

    fn effective_fa_mode(&self, batch: usize, vt3: usize) -> i32 {
        let m = Self::fa_mode();
        if m != 0 {
            return m;
        }
        if self.format == BarkFormat::BarkLevelsPlus && self.precision == BarkPrecision::Native {
            if batch * vt3 >= 256 && Self::l2_tma() { 6 } else { 3 }
        } else if matches!(self.precision, BarkPrecision::Mxfp8 | BarkPrecision::Nvfp4) && batch * vt3 >= 256 && Self::mxfp8_bk64() {
            6 // Pro MXFP8 / NVFP4: lossless HMMA.F16.F16 FA4 + direct FP16 QKV/rel_k!
        } else if batch >= 4 || vt3 >= 200 {
            5 // Pro BF16: exact BF16 HMMA FA4!
        } else {
            -1 // B=1 short 10s: keep bd_hmma + rel_flash_attn!
        }
    }

    fn glu_v2() -> bool {
        std::env::var("BARK_GLU_V2").as_deref() != Ok("0")
    }

    fn glu_v3() -> i32 {
        match std::env::var("BARK_GLU_V3").as_deref() {
            Ok("0") => 0,
            Ok("2") => 2,
            _ => 1, // Bark-100MFU default: exact-parity v3 (-0.235 ms @ B=32, cos=0.997741, 48/48!)
        }
    }

    fn mxfp8_bk64() -> bool {
        std::env::var("BARK_MXFP8_BK64").as_deref() != Ok("0")
    }

    fn l2_tma() -> bool {
        std::env::var("BARK_L2_TMA").as_deref() != Ok("0")
    }

    fn sub_v2() -> bool {
        std::env::var("BARK_SUB_V2").as_deref() != Ok("0")
    }

    fn sub_v3() -> bool {
        std::env::var("BARK_SUB_V3").as_deref() != Ok("0")
    }

    fn sub_f16() -> bool {
        std::env::var("BARK_SUB_F16").as_deref() != Ok("0")
    }

    fn f16_tma() -> bool {
        std::env::var("BARK_F16_TMA").as_deref() != Ok("0")
    }

    fn fuse_c35() -> bool {
        std::env::var("BARK_FUSE_C35").as_deref() != Ok("0")
    }

    fn pw1_glu() -> bool {
        std::env::var("BARK_PW1_GLU").as_deref() != Ok("0")
    }

    fn sub_fp8_mask() -> u8 {
        match std::env::var("BARK_SUB_FP8").as_deref() {
            Ok("1") | Ok("all") => 7,
            Ok("c6") => 1,
            Ok("lin") => 2,
            Ok("ep") => 4,
            Ok("c6_lin") => 3,
            Ok("c6_ep") => 5,
            Ok("lin_ep") => 6,
            _ => 0,
        }
    }

    fn ln_fuse() -> bool {
        std::env::var("BARK_LN_FUSE").as_deref() != Ok("0")
    }

    fn m129_fold() -> bool {
        std::env::var("BARK_M129_FOLD").as_deref() == Ok("1")
    }

    fn pick_tma_variant(m: usize, n: usize, k: usize, mode: i32) -> i32 {
        if (1..=6).contains(&mode) {
            mode
        } else if m >= 256 && n == 1024 && k >= 2048 {
            3 // 64x128x128_3s beats 128x128 by +31.0% on N=1024, K=4096!
        } else if m >= 256 {
            1
        } else if n <= 1024 {
            4
        } else {
            3
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mxfp8_tma(
        &self,
        lin: &BarkLinear,
        a_map128: &nemochonk_cuda::CUtensorMap,
        a_map64: &nemochonk_cuda::CUtensorMap,
        a_s: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        resid_scale: f32,
        mode: i32,
    ) -> Result<(), String> {
        let (ws, t128, t64, t256) = match lin {
            BarkLinear::Mxfp8 { s, tma_128, tma_64, tma_256, .. } => (s.ptr(), tma_128, tma_64, tma_256),
            BarkLinear::Mxfp8Slice { s_ptr, tma_128, tma_64, tma_256, .. } => (*s_ptr, tma_128, tma_64, tma_256),
            _ => return Err("expected Mxfp8 linear".into()),
        };
        let mut pick = Self::pick_tma_variant(m, n, k, mode);
        if resid_scale != 0.0 && pick == 5 {
            pick = 3; // 128x256_2s only wired for non-resid overwrite/silu_q/qkv
        }
        let am = if pick == 1 || pick == 2 || pick == 5 || pick == 6 { a_map128 } else { a_map64 };
        let bm = match pick {
            4 | 6 => t64,
            5 => t256,
            _ => t128,
        };
        self.kernels
            .mxfp8_tma_bf16(&self.stream, pick, am, bm, a_s, ws, c, m, n, k, resid_scale)
            .map_err(|e| e.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mxfp8_tma_ex(
        &self,
        lin: &BarkLinear,
        a_map128: &nemochonk_cuda::CUtensorMap,
        a_map64: &nemochonk_cuda::CUtensorMap,
        a_q: u64,
        a_s: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        resid_scale: f32,
        mode: i32,
        m129: bool,
    ) -> Result<(), String> {
        if m129 && m == 129 && mode == 0 {
            let (wq, ws, t64) = match lin {
                BarkLinear::Mxfp8 { q, s, tma_64, .. } => (q.ptr(), s.ptr(), tma_64),
                BarkLinear::Mxfp8Slice { q_ptr, s_ptr, tma_64, .. } => (*q_ptr, *s_ptr, tma_64),
                _ => return Err("expected Mxfp8 linear".into()),
            };
            let use_bn32 = n <= 1024;
            let bm32 = if use_bn32 {
                Some(BarkSm120Kernels::encode_tma_map_128(wq, n, k, 32).map_err(|e| e.to_string())?)
            } else {
                None
            };
            let bm = bm32.as_ref().unwrap_or(t64);
            return self
                .kernels
                .mxfp8_tma_m129_bf16(&self.stream, use_bn32, a_map128, bm, a_q, a_s, ws, c, m, n, k, resid_scale)
                .map_err(|e| e.to_string());
        }
        self.run_mxfp8_tma(lin, a_map128, a_map64, a_s, c, m, n, k, resid_scale, mode)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mxfp8_tma_silu_q(
        &self,
        lin: &BarkLinear,
        a_map128: &nemochonk_cuda::CUtensorMap,
        a_map64: &nemochonk_cuda::CUtensorMap,
        a_s: u64,
        out_q: u64,
        out_s: u64,
        m: usize,
        n: usize,
        k: usize,
        mode: i32,
    ) -> Result<(), String> {
        let (ws, t128, t64, t256) = match lin {
            BarkLinear::Mxfp8 { s, tma_128, tma_64, tma_256, .. } => (s.ptr(), tma_128, tma_64, tma_256),
            BarkLinear::Mxfp8Slice { s_ptr, tma_128, tma_64, tma_256, .. } => (*s_ptr, tma_128, tma_64, tma_256),
            _ => return Err("expected Mxfp8 linear".into()),
        };
        let pick = if mode == 3 || mode == 4 || mode == 5 || mode == 6 {
            mode
        } else if mode == 0 && m >= 256 && n >= 4096 {
            5 // 128x256_2s_silu_q: 211.1 TF vs 208.3 TF on M=4128, N=4096, K=1024!
        } else if mode == 1 || mode == 2 || m >= 256 {
            1
        } else {
            3
        };
        let am = if pick == 1 || pick == 5 || pick == 6 { a_map128 } else { a_map64 };
        let bm = match pick {
            4 | 6 => t64,
            5 => t256,
            _ => t128,
        };
        self.kernels
            .mxfp8_tma_silu_q(&self.stream, pick, am, bm, a_s, ws, out_q, out_s, m, n, k)
            .map_err(|e| e.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mxfp8_tma_silu_q_ex(
        &self,
        lin: &BarkLinear,
        a_map128: &nemochonk_cuda::CUtensorMap,
        a_map64: &nemochonk_cuda::CUtensorMap,
        a_q: u64,
        a_s: u64,
        out_q: u64,
        out_s: u64,
        m: usize,
        n: usize,
        k: usize,
        mode: i32,
        m129: bool,
    ) -> Result<(), String> {
        if m129 && m == 129 && mode == 0 {
            let (ws, t64) = match lin {
                BarkLinear::Mxfp8 { s, tma_64, .. } => (s.ptr(), tma_64),
                BarkLinear::Mxfp8Slice { s_ptr, tma_64, .. } => (*s_ptr, tma_64),
                _ => return Err("expected Mxfp8 linear".into()),
            };
            return self
                .kernels
                .mxfp8_tma_m129_silu_q(&self.stream, a_map128, t64, a_q, a_s, ws, out_q, out_s, m, n, k)
                .map_err(|e| e.to_string());
        }
        self.run_mxfp8_tma_silu_q(lin, a_map128, a_map64, a_s, out_q, out_s, m, n, k, mode)
    }

    /// Profile per-stage GPU time across 1 single pass (100%-synced CUDA events) with exact % MFU & % MBU.
    #[allow(clippy::too_many_arguments)]
    fn run_nvfp4_encoder_layers(
        &self,
        x: u64, norm: u64, q: u64, k: u64, v: u64,
        pos_emb: u64, rel_k: u64, bd_raw: u64, conv_u: u64,
        nv_act_q: u64, nv_act_s: u64, nv_act_rs: u64,
        nv_ff_q: u64, nv_ff_s: u64,
        nv_pos_q: u64, nv_pos_s: u64, nv_pos_rs: u64,
        mx_act_q: u64, _mx_act_s: u64, mx_act_sk64: u64,
        mx_ff_q: u64, mx_ff_sk64: u64,
        mx_pos_q: u64, mx_pos_s: u64, mx_pos_sk64: u64,
        sk_part: u64, sk_cnt: u64,
        am1024_nv: &nemochonk_cuda::CUtensorMap,
        am4096_nv: &nemochonk_cuda::CUtensorMap,
        pm1024_nv: &nemochonk_cuda::CUtensorMap,
        am1024_mx64: Option<&nemochonk_cuda::CUtensorMap>,
        pm1024_mx64: Option<&nemochonk_cuda::CUtensorMap>,
        fa4_km: Option<&nemochonk_cuda::CUtensorMap>,
        fa4_vm: Option<&nemochonk_cuda::CUtensorMap>,
        fa4_rm: Option<&nemochonk_cuda::CUtensorMap>,
        bt: usize, t3: usize, vt3: usize, n_pos: usize, batch: usize,
        m_pad_bt: usize, m_pad_pos: usize,
        h: usize, inter: usize, nh: usize, conv_k: usize,
        eps: f32, scale_log2e: f32, fa_mode: i32, use_ln_fuse: bool,
    ) -> Result<(), String> {
        let use_rht16 = BarkPrecision::nvfp4_rht16();
        let use_h64 = BarkPrecision::nvfp4_h64();
        let rot_ffn: i32 = if use_rht16 { 2 } else if use_h64 { 1 } else { 0 };
        let rot_act: i32 = if use_rht16 { 2 } else { 0 };
        let ff_dx = BarkPrecision::nvfp4_ff_dx();
        let inv_ff_dx = 1.0f32 / ff_dx;
        let conv_dx = BarkPrecision::nvfp4_conv_dx();
        let inv_conv_dx = 1.0f32 / conv_dx;
        let o_dx = BarkPrecision::nvfp4_o_dx();
        let inv_o_dx = 1.0f32 / o_dx;
        let use_o_direct = BarkPrecision::nvfp4_o_direct();
        let use_resid_n64 = BarkPrecision::nvfp4_resid_n64();
        let resid_n64_ok = use_resid_n64
            && h.is_multiple_of(128)
            && (bt.div_ceil(128) * (h / 64)).is_multiple_of(48);
        let rel_k_n64_ok = std::env::var("BARK_NVFP4_RELK_N64").as_deref() != Ok("0")
            && h.is_multiple_of(128)
            && (n_pos <= 257 || (n_pos.div_ceil(128) * (h / 64)).is_multiple_of(48));
        let use_n256_ff = bt >= 512
            && inter.is_multiple_of(256)
            && (bt.div_ceil(128) * (inter / 256)).is_multiple_of(48);
        let use_n128_nosk_ff = bt >= 256 && inter.is_multiple_of(128);
        let use_fa4_f16 = fa_mode == 6 && nh * 128 == h;
        let use_pw1_glu = conv_k == 9
            && h.is_multiple_of(128)
            && bt >= 256
            && (bt.div_ceil(128) * (h / 64)).is_multiple_of(48);
        let silu_mode = if use_rht16 {
            if use_n256_ff { 5 } else if use_n128_nosk_ff { 6 } else { 7 }
        } else if use_h64 {
            if use_n128_nosk_ff { 4 } else { 3 }
        } else if use_n256_ff {
            1
        } else if use_n128_nosk_ff {
            2
        } else {
            0
        };
        let n_layers = self.weights.layers.len();
        let need_mx_pos = self.weights.layers.iter().any(|l| matches!(l.rel_k_proj, BarkLinear::Mxfp8 { .. }));
        let need_nv_pos = self.weights.layers.iter().any(|l| matches!(l.rel_k_proj, BarkLinear::Nvfp4(_)));
        let need_mx_act = need_mx_pos || self.weights.layers.iter().any(|l| {
            matches!(l.ff1_w1, BarkLinear::Mxfp8 { .. })
                || matches!(l.ff2_w1, BarkLinear::Mxfp8 { .. })
                || l.qkv_mxfp8.is_some()
                || matches!(l.o_proj, BarkLinear::Mxfp8 { .. })
                || matches!(l.conv_pw1, BarkLinear::Mxfp8 { .. })
                || matches!(l.conv_pw2, BarkLinear::Mxfp8 { .. })
        });
        let need_mx_ff = self.weights.layers.iter().any(|l| {
            matches!(l.ff1_w2, BarkLinear::Mxfp8 { .. }) || matches!(l.ff2_w2, BarkLinear::Mxfp8 { .. })
        });
        let am_mx_fallback = if need_mx_act && am1024_mx64.is_none() {
            Some(BarkSm120Kernels::encode_tma_map_64(mx_act_q, bt, h, 128).map_err(|er| er.to_string())?)
        } else { None };
        let fm_mx_opt = if need_mx_ff {
            Some(BarkSm120Kernels::encode_tma_map_64(mx_ff_q, bt, inter, 128).map_err(|er| er.to_string())?)
        } else { None };
        let pm_mx_fallback = if need_mx_pos && pm1024_mx64.is_none() {
            Some(BarkSm120Kernels::encode_tma_map_64(mx_pos_q, n_pos, h, 64).map_err(|er| er.to_string())?)
        } else { None };
        let pm_mx_128_opt = if need_mx_pos && !use_fa4_f16 {
            Some(BarkSm120Kernels::encode_tma_map_64(mx_pos_q, n_pos, h, 128).map_err(|er| er.to_string())?)
        } else { None };

        if need_nv_pos {
            self.kernels
                .quant_bf16_to_nvfp4_row_mode(&self.stream, pos_emb, nv_pos_q, nv_pos_s, nv_pos_rs, n_pos, m_pad_pos, h, rot_act)
                .map_err(|er| er.to_string())?;
        }
        if need_mx_pos {
            let m_pad_pos_mx = if use_fa4_f16 { n_pos.next_multiple_of(64) } else { m_pad_pos };
            self.kernels
                .mxfp8_quant_k64(&self.stream, pos_emb, mx_pos_q, mx_pos_s, n_pos, h, mx_pos_sk64, m_pad_pos_mx)
                .map_err(|er| er.to_string())?;
        }

        let is_ffn_nv = |w1: &BarkLinear, w2: &BarkLinear| -> bool {
            matches!(w1, BarkLinear::Nvfp4(_)) && matches!(w2, BarkLinear::Nvfp4(_))
        };
        for (li, layer) in self.weights.layers.iter().enumerate() {
            let ff1_is_nv = is_ffn_nv(&layer.ff1_w1, &layer.ff1_w2);
            if ff1_is_nv {
                let prev_fused = li > 0 && is_ffn_nv(&self.weights.layers[li - 1].ff1_w1, &self.weights.layers[li - 1].ff1_w2);
                if !use_ln_fuse || !prev_fused {
                    self.kernels
                        .layernorm_nvfp4_d1024(&self.stream, x, layer.norm_ff1_w.ptr(), layer.norm_ff1_b.ptr(), nv_act_q, nv_act_s, nv_act_rs, bt, m_pad_bt, eps, rot_ffn)
                        .map_err(|er| er.to_string())?;
                }
                if let (BarkLinear::Nvfp4(ref w1), BarkLinear::Nvfp4(ref w2)) = (&layer.ff1_w1, &layer.ff1_w2) {
                    let bm1 = if matches!(silu_mode, 1 | 5) { &w1.tma_64_256 } else { &w1.tma_64_128 };
                    self.kernels
                        .nvfp4_tma128_silu_q_mode(&self.stream, silu_mode, am1024_nv, bm1, nv_act_s, w1.s_k128.ptr(), nv_act_rs, w1.row_scale.ptr(), nv_ff_q, nv_ff_s, sk_part, sk_cnt, bt, inter, h, 1.0, ff_dx)
                        .map_err(|er| er.to_string())?;
                    self.kernels
                        .nvfp4_tma128_bf16(&self.stream, true, am4096_nv, &w2.tma_64_128, nv_ff_s, w2.s_k128.ptr(), 0, w2.row_scale.ptr(), x, sk_part, sk_cnt, bt, h, inter, inv_ff_dx, 0.5)
                        .map_err(|er| er.to_string())?;
                }
            } else {
                let am_mx = am1024_mx64.or(am_mx_fallback.as_ref()).ok_or("missing am1024_mx64")?;
                let fm_mx = fm_mx_opt.as_ref().ok_or("missing fm_mx_opt")?;
                self.kernels
                    .layernorm_mxfp8_d1024_k64(&self.stream, x, layer.norm_ff1_w.ptr(), layer.norm_ff1_b.ptr(), mx_act_q, 0, bt, eps, mx_act_sk64, m_pad_bt)
                    .map_err(|er| er.to_string())?;
                if let (BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_256: ref bm, .. }, BarkLinear::Mxfp8 { s_k64: ref ws2, tma_64_128: ref bm2, .. }) = (&layer.ff1_w1, &layer.ff1_w2) {
                    self.kernels.mxfp8_tma64_silu_q(&self.stream, am_mx, bm, mx_act_sk64, ws.ptr(), mx_ff_q, 0, mx_ff_sk64, bt, inter, h).map_err(|er| er.to_string())?;
                    self.kernels.mxfp8_tma64_bf16(&self.stream, true, fm_mx, bm2, mx_ff_sk64, ws2.ptr(), x, sk_part, sk_cnt, bt, h, inter, 0.5).map_err(|er| er.to_string())?;
                } else {
                    return Err("mixed w1/w2 precision inside ff1 is not supported".into());
                }
            }

            // Attention (each projection QKV, rel_k, o_proj dispatched independently!)
            let qkv_is_nv = layer.qkv_nvfp4.is_some();
            if qkv_is_nv {
                self.kernels
                    .layernorm_nvfp4_d1024(&self.stream, x, layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), nv_act_q, nv_act_s, nv_act_rs, bt, m_pad_bt, eps, rot_act)
                    .map_err(|er| er.to_string())?;
                if let Some(ref qkv) = layer.qkv_nvfp4 {
                    if bt >= 1024 {
                        self.kernels
                            .nvfp4_tma128_256_qkv(&self.stream, use_fa4_f16, am1024_nv, &qkv.tma_64_256, nv_act_s, qkv.s_k128.ptr(), nv_act_rs, qkv.row_scale.ptr(), q, k, v, sk_part, sk_cnt, bt, 3 * h, h, 1.0)
                            .map_err(|er| er.to_string())?;
                    } else {
                        self.kernels
                            .nvfp4_tma128_qkv(&self.stream, use_fa4_f16, am1024_nv, &qkv.tma_64_128, nv_act_s, qkv.s_k128.ptr(), nv_act_rs, qkv.row_scale.ptr(), q, k, v, sk_part, sk_cnt, bt, 3 * h, h, 1.0)
                            .map_err(|er| er.to_string())?;
                    }
                }
            } else {
                let am_mx = am1024_mx64.or(am_mx_fallback.as_ref()).ok_or("missing am1024_mx64")?;
                self.kernels
                    .layernorm_mxfp8_d1024_k64(&self.stream, x, layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), mx_act_q, 0, bt, eps, mx_act_sk64, m_pad_bt)
                    .map_err(|er| er.to_string())?;
                if let Some(ref qkv) = layer.qkv_mxfp8 {
                    if use_fa4_f16 {
                        self.kernels
                            .mxfp8_tma64_qkv_f16(&self.stream, am_mx, &qkv.tma_64_128, mx_act_sk64, qkv.s_k64.ptr(), q, k, v, sk_part, sk_cnt, bt, 3 * h, h)
                            .map_err(|er| er.to_string())?;
                    } else {
                        self.kernels
                            .mxfp8_tma64_qkv(&self.stream, am_mx, &qkv.tma_64_128, mx_act_sk64, qkv.s_k64.ptr(), q, k, v, sk_part, sk_cnt, bt, 3 * h, h)
                            .map_err(|er| er.to_string())?;
                    }
                } else {
                    return Err("expected fused qkv_mxfp8 or qkv_nvfp4".into());
                }
            }

            if let BarkLinear::Nvfp4(ref rk) = layer.rel_k_proj {
                if use_fa4_f16 {
                    if rel_k_n64_ok {
                        self.kernels
                            .nvfp4_tma128_128x64_f16_nosk(&self.stream, pm1024_nv, &rk.tma_64_64, nv_pos_s, rk.s_k128.ptr(), nv_pos_rs, rk.row_scale.ptr(), rel_k, n_pos, h, h, 1.0)
                            .map_err(|er| er.to_string())?;
                    } else {
                        self.kernels
                            .nvfp4_tma128_f16(&self.stream, pm1024_nv, &rk.tma_64_128, nv_pos_s, rk.s_k128.ptr(), nv_pos_rs, rk.row_scale.ptr(), rel_k, sk_part, sk_cnt, n_pos, h, h, 1.0)
                            .map_err(|er| er.to_string())?;
                    }
                } else {
                    self.kernels
                        .nvfp4_tma128_bf16(&self.stream, true, pm1024_nv, &rk.tma_64_128, nv_pos_s, rk.s_k128.ptr(), nv_pos_rs, rk.row_scale.ptr(), rel_k, sk_part, sk_cnt, n_pos, h, h, 1.0, 0.0)
                        .map_err(|er| er.to_string())?;
                }
            } else if let BarkLinear::Mxfp8 { q: ref wq, s_k64: ref ws, tma_64_128: ref bm128, .. } = layer.rel_k_proj {
                let pm_mx = pm1024_mx64.or(pm_mx_fallback.as_ref()).ok_or("missing pm1024_mx64")?;
                if use_fa4_f16 {
                    let bm64 = BarkSm120Kernels::encode_tma_map_64(wq.ptr(), h, h, 64).map_err(|er| er.to_string())?;
                    self.kernels
                        .mxfp8_tma64_64x64_f16(&self.stream, pm_mx, &bm64, mx_pos_sk64, ws.ptr(), rel_k, sk_part, sk_cnt, n_pos, h, h)
                        .map_err(|er| er.to_string())?;
                } else {
                    let pm128 = pm_mx_128_opt.as_ref().ok_or("missing pm_mx_128_opt")?;
                    self.kernels
                        .mxfp8_tma64_bf16(&self.stream, true, pm128, bm128, mx_pos_sk64, ws.ptr(), rel_k, sk_part, sk_cnt, n_pos, h, h, 0.0)
                        .map_err(|er| er.to_string())?;
                }
            } else {
                return Err("expected Nvfp4 or Mxfp8 rel_k_proj".into());
            }

            let o_is_nv = matches!(layer.o_proj, BarkLinear::Nvfp4(_));
            if o_is_nv {
                let o_direct = use_fa4_f16 && use_o_direct;
                if o_direct {
                    self.kernels
                        .rel_fa4_f16_nvfp4(&self.stream, use_rht16, q, k, v, rel_k, layer.bias_u_f16.ptr(), layer.bias_v_f16.ptr(), fa4_km.unwrap(), fa4_vm.unwrap(), fa4_rm.unwrap(), nv_act_q, nv_act_s, m_pad_bt, t3, vt3, nh, scale_log2e, o_dx, batch)
                        .map_err(|er| er.to_string())?;
                } else {
                    if use_fa4_f16 {
                        self.kernels
                            .rel_fa4_f16(&self.stream, 0, q, k, v, rel_k, layer.bias_u_f16.ptr(), layer.bias_v_f16.ptr(), fa4_km.unwrap(), fa4_vm.unwrap(), fa4_rm.unwrap(), norm, 0, 0, 0, t3, vt3, nh, scale_log2e, batch)
                            .map_err(|er| er.to_string())?;
                    } else if fa_mode == 5 {
                        self.kernels
                            .rel_fa4_hmma_tma_b128(&self.stream, false, q, layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.unwrap(), fa4_vm.unwrap(), fa4_rm.unwrap(), norm, 0, t3, vt3, nh, scale_log2e, batch)
                            .map_err(|er| er.to_string())?;
                    } else {
                        self.kernels.rel_bd_hmma_b(&self.stream, q, layer.bias_v.ptr(), rel_k, bd_raw, t3, vt3, nh, batch).map_err(|er| er.to_string())?;
                        self.kernels.rel_flash_attn_b(&self.stream, q, k, v, layer.bias_u.ptr(), bd_raw, norm, t3, vt3, nh, scale_log2e, batch).map_err(|er| er.to_string())?;
                    }
                    if use_rht16 {
                        self.kernels
                            .quant_bf16_to_nvfp4_row_mode(&self.stream, norm, nv_act_q, nv_act_s, nv_act_rs, bt, m_pad_bt, h, 2)
                            .map_err(|er| er.to_string())?;
                    } else {
                        self.kernels
                            .quant_bf16_to_nvfp4_d1024(&self.stream, norm, nv_act_q, nv_act_s, nv_act_rs, bt, m_pad_bt)
                            .map_err(|er| er.to_string())?;
                    }
                }
                if let BarkLinear::Nvfp4(ref op) = layer.o_proj {
                    let o_a_rs = if o_direct { 0 } else { nv_act_rs };
                    let o_a_sc = if o_direct { inv_o_dx } else { 1.0 };
                    if resid_n64_ok {
                        self.kernels
                            .nvfp4_tma128_128x64_resid_nosk(&self.stream, am1024_nv, &op.tma_64_64, nv_act_s, op.s_k128.ptr(), o_a_rs, op.row_scale.ptr(), x, bt, h, h, o_a_sc, 1.0)
                            .map_err(|er| er.to_string())?;
                    } else {
                        self.kernels
                            .nvfp4_tma128_bf16(&self.stream, true, am1024_nv, &op.tma_64_128, nv_act_s, op.s_k128.ptr(), o_a_rs, op.row_scale.ptr(), x, sk_part, sk_cnt, bt, h, h, o_a_sc, 1.0)
                            .map_err(|er| er.to_string())?;
                    }
                }
            } else {
                let am_mx = am1024_mx64.or(am_mx_fallback.as_ref()).ok_or("missing am1024_mx64")?;
                if use_fa4_f16 {
                    self.kernels
                        .rel_fa4_f16(&self.stream, 1, q, k, v, rel_k, layer.bias_u_f16.ptr(), layer.bias_v_f16.ptr(), fa4_km.unwrap(), fa4_vm.unwrap(), fa4_rm.unwrap(), mx_act_q, 0, mx_act_sk64, m_pad_bt, t3, vt3, nh, scale_log2e, batch)
                        .map_err(|er| er.to_string())?;
                } else if fa_mode == 5 {
                    self.kernels
                        .rel_fa4_hmma_tma_b128_k64(&self.stream, true, q, layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.unwrap(), fa4_vm.unwrap(), fa4_rm.unwrap(), mx_act_q, 0, t3, vt3, nh, scale_log2e, batch, mx_act_sk64, m_pad_bt)
                        .map_err(|er| er.to_string())?;
                } else {
                    self.kernels.rel_bd_hmma_b(&self.stream, q, layer.bias_v.ptr(), rel_k, bd_raw, t3, vt3, nh, batch).map_err(|er| er.to_string())?;
                    self.kernels.rel_flash_attn_b(&self.stream, q, k, v, layer.bias_u.ptr(), bd_raw, norm, t3, vt3, nh, scale_log2e, batch).map_err(|er| er.to_string())?;
                    self.kernels.mxfp8_quant_k64(&self.stream, norm, mx_act_q, _mx_act_s, bt, h, mx_act_sk64, m_pad_bt).map_err(|er| er.to_string())?;
                }
                if let BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_128: ref bm, .. } = layer.o_proj {
                    self.kernels
                        .mxfp8_tma64_bf16(&self.stream, true, am_mx, bm, mx_act_sk64, ws.ptr(), x, sk_part, sk_cnt, bt, h, h, 1.0)
                        .map_err(|er| er.to_string())?;
                } else {
                    return Err("expected Mxfp8 o_proj".into());
                }
            }

            // Convolution module (pw1 & pw2 dispatched independently!)
            let pw1_is_nv = matches!(layer.conv_pw1, BarkLinear::Nvfp4(_));
            if pw1_is_nv {
                self.kernels
                    .layernorm_nvfp4_d1024(&self.stream, x, layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), nv_act_q, nv_act_s, nv_act_rs, bt, m_pad_bt, eps, rot_act)
                    .map_err(|er| er.to_string())?;
                if let BarkLinear::Nvfp4(ref pw1) = layer.conv_pw1 {
                    if use_pw1_glu {
                        self.kernels
                            .nvfp4_tma128_128x64_glu(&self.stream, am1024_nv, &pw1.tma_64_64, nv_act_s, pw1.s_k128.ptr(), nv_act_rs, pw1.row_scale.ptr(), conv_u, bt, h, h, 1.0)
                            .map_err(|er| er.to_string())?;
                    } else {
                        self.kernels
                            .nvfp4_tma128_bf16(&self.stream, true, am1024_nv, &pw1.tma_64_128, nv_act_s, pw1.s_k128.ptr(), nv_act_rs, pw1.row_scale.ptr(), conv_u, sk_part, sk_cnt, bt, 2 * h, h, 1.0, 0.0)
                            .map_err(|er| er.to_string())?;
                    }
                }
            } else {
                let am_mx = am1024_mx64.or(am_mx_fallback.as_ref()).ok_or("missing am1024_mx64")?;
                self.kernels
                    .layernorm_mxfp8_d1024_k64(&self.stream, x, layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), mx_act_q, 0, bt, eps, mx_act_sk64, m_pad_bt)
                    .map_err(|er| er.to_string())?;
                if use_pw1_glu {
                    if let BarkLinear::Mxfp8 { q: ref wq, s_k64: ref ws, .. } = layer.conv_pw1 {
                        let bm64 = BarkSm120Kernels::encode_tma_map_64(wq.ptr(), 2 * h, h, 64).map_err(|er| er.to_string())?;
                        self.kernels
                            .mxfp8_tma64_128x64_glu(&self.stream, am_mx, &bm64, mx_act_sk64, ws.ptr(), conv_u, bt, h, h)
                            .map_err(|er| er.to_string())?;
                    } else {
                        return Err("expected Mxfp8 conv_pw1".into());
                    }
                } else if let BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_128: ref bm, .. } = layer.conv_pw1 {
                    self.kernels
                        .mxfp8_tma64_bf16(&self.stream, true, am_mx, bm, mx_act_sk64, ws.ptr(), conv_u, sk_part, sk_cnt, bt, 2 * h, h, 0.0)
                        .map_err(|er| er.to_string())?;
                } else {
                    return Err("expected Mxfp8 conv_pw1".into());
                }
            }

            let pw2_is_nv = matches!(layer.conv_pw2, BarkLinear::Nvfp4(_));
            if pw2_is_nv {
                self.kernels
                    .glu_fast_128x64_nvfp4_ex(&self.stream, use_pw1_glu, use_rht16, conv_u, layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), nv_act_q, nv_act_s, t3, vt3, h, batch, m_pad_bt, conv_dx)
                    .map_err(|er| er.to_string())?;
                if let BarkLinear::Nvfp4(ref pw2) = layer.conv_pw2 {
                    if resid_n64_ok {
                        self.kernels
                            .nvfp4_tma128_128x64_resid_nosk(&self.stream, am1024_nv, &pw2.tma_64_64, nv_act_s, pw2.s_k128.ptr(), 0, pw2.row_scale.ptr(), x, bt, h, h, inv_conv_dx, 1.0)
                            .map_err(|er| er.to_string())?;
                    } else {
                        self.kernels
                            .nvfp4_tma128_bf16(&self.stream, true, am1024_nv, &pw2.tma_64_128, nv_act_s, pw2.s_k128.ptr(), 0, pw2.row_scale.ptr(), x, sk_part, sk_cnt, bt, h, h, inv_conv_dx, 1.0)
                            .map_err(|er| er.to_string())?;
                    }
                }
            } else {
                let am_mx = am1024_mx64.or(am_mx_fallback.as_ref()).ok_or("missing am1024_mx64")?;
                if use_pw1_glu {
                    self.kernels
                        .glu_fast_128x64_pregated_mxfp8(&self.stream, conv_u, layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), mx_act_q, 0, mx_act_sk64, t3, vt3, h, batch, m_pad_bt)
                        .map_err(|er| er.to_string())?;
                } else {
                    self.kernels
                        .glu_fast_128x64_mxfp8(&self.stream, conv_u, layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), mx_act_q, 0, mx_act_sk64, t3, vt3, h, batch, m_pad_bt)
                        .map_err(|er| er.to_string())?;
                }
                if let BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_128: ref bm, .. } = layer.conv_pw2 {
                    self.kernels
                        .mxfp8_tma64_bf16(&self.stream, true, am_mx, bm, mx_act_sk64, ws.ptr(), x, sk_part, sk_cnt, bt, h, h, 1.0)
                        .map_err(|er| er.to_string())?;
                } else {
                    return Err("expected Mxfp8 conv_pw2".into());
                }
            }

            let ff2_is_nv = is_ffn_nv(&layer.ff2_w1, &layer.ff2_w2);
            if ff2_is_nv {
                self.kernels
                    .layernorm_nvfp4_d1024(&self.stream, x, layer.norm_ff2_w.ptr(), layer.norm_ff2_b.ptr(), nv_act_q, nv_act_s, nv_act_rs, bt, m_pad_bt, eps, rot_ffn)
                    .map_err(|er| er.to_string())?;
                if let (BarkLinear::Nvfp4(ref w1), BarkLinear::Nvfp4(ref w2)) = (&layer.ff2_w1, &layer.ff2_w2) {
                    let bm1 = if matches!(silu_mode, 1 | 5) { &w1.tma_64_256 } else { &w1.tma_64_128 };
                    self.kernels
                        .nvfp4_tma128_silu_q_mode(&self.stream, silu_mode, am1024_nv, bm1, nv_act_s, w1.s_k128.ptr(), nv_act_rs, w1.row_scale.ptr(), nv_ff_q, nv_ff_s, sk_part, sk_cnt, bt, inter, h, 1.0, ff_dx)
                        .map_err(|er| er.to_string())?;
                    self.kernels
                        .nvfp4_tma128_bf16(&self.stream, true, am4096_nv, &w2.tma_64_128, nv_ff_s, w2.s_k128.ptr(), 0, w2.row_scale.ptr(), x, sk_part, sk_cnt, bt, h, inter, inv_ff_dx, 0.5)
                        .map_err(|er| er.to_string())?;
                }
            } else {
                let am_mx = am1024_mx64.or(am_mx_fallback.as_ref()).ok_or("missing am1024_mx64")?;
                let fm_mx = fm_mx_opt.as_ref().ok_or("missing fm_mx_opt")?;
                self.kernels
                    .layernorm_mxfp8_d1024_k64(&self.stream, x, layer.norm_ff2_w.ptr(), layer.norm_ff2_b.ptr(), mx_act_q, 0, bt, eps, mx_act_sk64, m_pad_bt)
                    .map_err(|er| er.to_string())?;
                if let (BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_256: ref bm, .. }, BarkLinear::Mxfp8 { s_k64: ref ws2, tma_64_128: ref bm2, .. }) = (&layer.ff2_w1, &layer.ff2_w2) {
                    self.kernels.mxfp8_tma64_silu_q(&self.stream, am_mx, bm, mx_act_sk64, ws.ptr(), mx_ff_q, 0, mx_ff_sk64, bt, inter, h).map_err(|er| er.to_string())?;
                    self.kernels.mxfp8_tma64_bf16(&self.stream, true, fm_mx, bm2, mx_ff_sk64, ws2.ptr(), x, sk_part, sk_cnt, bt, h, inter, 0.5).map_err(|er| er.to_string())?;
                } else {
                    return Err("mixed w1/w2 precision inside ff2 is not supported".into());
                }
            }
            if use_ln_fuse && li + 1 < n_layers && is_ffn_nv(&self.weights.layers[li + 1].ff1_w1, &self.weights.layers[li + 1].ff1_w2) {
                let nxt = &self.weights.layers[li + 1];
                self.kernels
                    .layernorm_out_ff1_nvfp4_d1024(&self.stream, x, layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), nxt.norm_ff1_w.ptr(), nxt.norm_ff1_b.ptr(), nv_act_q, nv_act_s, nv_act_rs, bt, m_pad_bt, eps, rot_ffn)
                    .map_err(|er| er.to_string())?;
            } else {
                self.kernels
                    .layernorm_bf16_d1024_inplace(&self.stream, x, layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), bt, eps)
                    .map_err(|er| er.to_string())?;
            }
        }
        Ok(())
    }

    pub fn profile_breakdown(&mut self, pcm_16k: &[f32]) -> Result<(), String> {
        let feats = self.frontend.extract(pcm_16k, self.leading_pad_samples);
        if feats.n_frames > self.scratch.max_t_mel {
            self.scratch = ScratchBufs::alloc(&self.config, feats.n_frames, &self.frontend)?;
        }
        let mel_bytes = unsafe {
            std::slice::from_raw_parts(feats.data.as_ptr() as *const u8, feats.data.len() * 4)
        };
        self.scratch.mel_f32.copy_from_host(mel_bytes).map_err(|e| e.to_string())?;
        let e = &self.config.encoder_config;
        let h = e.hidden_size;
        let inter = e.intermediate_size;
        let nh = e.num_attention_heads;
        let conv_k = e.conv_kernel_size;
        let eps = 1e-5f32;
        let t1 = (feats.n_frames - 1) / 2 + 1;
        let vt1 = (feats.valid_frames - 1) / 2 + 1;
        let t2 = (t1 - 1) / 2 + 1;
        let vt2 = (vt1 - 1) / 2 + 1;
        let t3 = (t2 - 1) / 2 + 1;
        let vt3 = (vt2 - 1) / 2 + 1;
        let n_pos = 2 * t3 - 1;
        let scale_log2e = (1.0f32 / (self.config.head_dim() as f32).sqrt()) * std::f32::consts::LOG2_E;
        let sc = &self.scratch;
        let s = &self.weights.subsampling;
        let use_fused_fp8 = self.precision == BarkPrecision::Mxfp8 && Self::mxfp8_mode() >= 0;
        let fp8_mode = Self::mxfp8_mode();
        let fa_mode = self.effective_fa_mode(1, vt3);
        let use_glu_v2 = Self::glu_v2();
        let use_glu_v3 = Self::glu_v3();
        let use_sub_v3 = Self::sub_v3();
        let sub_fp8 = if self.precision == BarkPrecision::Mxfp8 { Self::sub_fp8_mask() } else { 0 };
        let use_ln_fuse = Self::ln_fuse();
        let t_pad = (t3 + 63) & !63;
        let r_stride = n_pos + 256;

        let ev0 = Event::new().map_err(|er| er.to_string())?;
        let ev1 = Event::new().map_err(|er| er.to_string())?;
        let time_op = |f: &dyn Fn() -> Result<(), String>| -> Result<f64, String> {
            ev0.record(&self.stream).map_err(|er| er.to_string())?;
            f()?;
            ev1.record(&self.stream).map_err(|er| er.to_string())?;
            self.stream.synchronize().map_err(|er| er.to_string())?;
            Ok(Event::elapsed_ms(&ev0, &ev1).map_err(|er| er.to_string())? as f64)
        };

        let sub_ms = time_op(&|| {
            if use_sub_v3 || Self::sub_v2() {
                if use_sub_v3 {
                    self.kernels.subsampling_conv0_conv2_conv3_tfc_b(&self.stream, sc.mel_f32.ptr(), s.conv0_w.ptr(), s.conv0_b.ptr(), s.conv2_w.ptr(), s.conv2_b.ptr(), s.conv3_w.ptr(), s.conv3_b.ptr(), sc.sub_b0.ptr(), feats.n_frames, feats.valid_frames, t1, vt1, t2, vt2, 1).map_err(|er| er.to_string())?;
                } else {
                    self.kernels.subsampling_conv0_conv2_tfc_b(&self.stream, sc.mel_f32.ptr(), s.conv0_w.ptr(), s.conv0_b.ptr(), s.conv2_w.ptr(), s.conv2_b.ptr(), sc.sub_b1.ptr(), feats.n_frames, feats.valid_frames, t1, vt1, t2, vt2, 1).map_err(|er| er.to_string())?;
                    self.kernels.bf16_gemm(&self.stream, sc.sub_b1.ptr(), s.conv3_w.ptr(), s.conv3_b.ptr(), sc.sub_b0.ptr(), t2 * 32, 256, 256, ACT_BIAS_RELU).map_err(|er| er.to_string())?;
                }
                self.kernels.subsampling_conv5_tfc_dw_b(&self.stream, sc.sub_b0.ptr(), s.conv5_w.ptr(), s.conv5_b.ptr(), sc.sub_b2.ptr(), t2, vt2, t3, vt3, 1).map_err(|er| er.to_string())?;
                if (sub_fp8 & 1) != 0 {
                    if let Some(ref c6) = s.conv6_mxfp8 {
                        let m6 = t3 * 16;
                        let sm6 = BarkSm120Kernels::encode_tma_map_128(sc.ff_q.ptr(), m6, 256, 64).map_err(|er| er.to_string())?;
                        self.kernels.mxfp8_quant(&self.stream, sc.sub_b2.ptr(), sc.ff_q.ptr(), sc.ff_s.ptr(), m6, 256).map_err(|er| er.to_string())?;
                        self.kernels.mxfp8_tma_bias_relu(&self.stream, 3, &sm6, &c6.tma_128, sc.ff_s.ptr(), c6.s.ptr(), s.conv6_b.ptr(), sc.sub_b1.ptr(), m6, 256, 256).map_err(|er| er.to_string())?;
                    } else {
                        self.kernels.bf16_gemm(&self.stream, sc.sub_b2.ptr(), s.conv6_w.ptr(), s.conv6_b.ptr(), sc.sub_b1.ptr(), t3 * 16, 256, 256, ACT_BIAS_RELU).map_err(|er| er.to_string())?;
                    }
                } else {
                    self.kernels.bf16_gemm(&self.stream, sc.sub_b2.ptr(), s.conv6_w.ptr(), s.conv6_b.ptr(), sc.sub_b1.ptr(), t3 * 16, 256, 256, ACT_BIAS_RELU).map_err(|er| er.to_string())?;
                }
                if (sub_fp8 & 2) != 0 {
                    if let Some(ref lin) = s.linear_mxfp8 {
                        let sml = BarkSm120Kernels::encode_tma_map_128(sc.ff_q.ptr(), t3, 4096, 64).map_err(|er| er.to_string())?;
                        self.kernels.mxfp8_quant(&self.stream, sc.sub_b1.ptr(), sc.ff_q.ptr(), sc.ff_s.ptr(), t3, 4096).map_err(|er| er.to_string())?;
                        self.kernels.mxfp8_tma_bias(&self.stream, 3, &sml, &lin.tma_128, sc.ff_s.ptr(), lin.s.ptr(), s.linear_b.ptr(), sc.x.ptr(), t3, h, 4096).map_err(|er| er.to_string())?;
                    } else {
                        self.kernels.bf16_gemm(&self.stream, sc.sub_b1.ptr(), s.linear_w_tfc.ptr(), s.linear_b.ptr(), sc.x.ptr(), t3, h, 4096, ACT_BIAS).map_err(|er| er.to_string())?;
                    }
                } else {
                    self.kernels.bf16_gemm(&self.stream, sc.sub_b1.ptr(), s.linear_w_tfc.ptr(), s.linear_b.ptr(), sc.x.ptr(), t3, h, 4096, ACT_BIAS).map_err(|er| er.to_string())?;
                }
            } else {
                let pw3_elems = t2 * 256 * 32;
                let pw3_tmp = sc.sub_b0.ptr() + (pw3_elems * 2) as u64;
                self.kernels.subsampling_conv0_relu(&self.stream, sc.mel_f32.ptr(), s.conv0_w.ptr(), s.conv0_b.ptr(), sc.sub_b0.ptr(), feats.n_frames, feats.valid_frames, t1, vt1).map_err(|er| er.to_string())?;
                self.kernels.subsampling_dw_conv(&self.stream, sc.sub_b0.ptr(), s.conv2_w.ptr(), s.conv2_b.ptr(), sc.sub_b1.ptr(), 256, t1, vt1, 64, t2, vt2, 32).map_err(|er| er.to_string())?;
                self.kernels.tcf_to_tfc(&self.stream, sc.sub_b1.ptr(), sc.sub_b0.ptr(), t2, 256, 32).map_err(|er| er.to_string())?;
                self.kernels.bf16_gemm(&self.stream, sc.sub_b0.ptr(), s.conv3_w.ptr(), 0, pw3_tmp, t2 * 32, 256, 256, ACT_NONE).map_err(|er| er.to_string())?;
                self.kernels.tfc_to_tcf_bias_relu(&self.stream, pw3_tmp, s.conv3_b.ptr(), sc.sub_b0.ptr(), t2, vt2, 256, 32).map_err(|er| er.to_string())?;
                self.kernels.subsampling_dw_conv(&self.stream, sc.sub_b0.ptr(), s.conv5_w.ptr(), s.conv5_b.ptr(), sc.sub_b2.ptr(), 256, t2, vt2, 32, t3, vt3, 16).map_err(|er| er.to_string())?;
                self.kernels.tcf_to_tfc(&self.stream, sc.sub_b2.ptr(), sc.sub_b1.ptr(), t3, 256, 16).map_err(|er| er.to_string())?;
                self.kernels.bf16_gemm(&self.stream, sc.sub_b1.ptr(), s.conv6_w.ptr(), 0, sc.sub_b2.ptr(), t3 * 16, 256, 256, ACT_NONE).map_err(|er| er.to_string())?;
                self.kernels.tfc_to_tcf_bias_relu(&self.stream, sc.sub_b2.ptr(), s.conv6_b.ptr(), sc.sub_b0.ptr(), t3, vt3, 256, 16).map_err(|er| er.to_string())?;
                self.kernels.bf16_gemm(&self.stream, sc.sub_b0.ptr(), s.linear_w.ptr(), s.linear_b.ptr(), sc.x.ptr(), t3, h, 4096, ACT_BIAS).map_err(|er| er.to_string())?;
            }
            self.kernels.rel_pos_embed(&self.stream, self.weights.inv_freq.ptr(), sc.pos_emb.ptr(), t3, h).map_err(|er| er.to_string())?;
            if use_fused_fp8 {
                self.kernels.mxfp8_quant(&self.stream, sc.pos_emb.ptr(), sc.pos_q.ptr(), sc.pos_s.ptr(), n_pos, h).map_err(|er| er.to_string())?;
            }
            Ok(())
        })?;

        let (mut t_ln, mut t_ffn, mut t_qkv, mut t_bd, mut t_fa, mut t_o, mut t_conv_pw, mut t_conv_dw) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let fa4_km = if fa_mode >= 5 {
            Some(BarkSm120Kernels::encode_tma_map_128(sc.k.ptr(), t3, nh * 256, 32).map_err(|er| er.to_string())?)
        } else if fa_mode >= 2 {
            Some(BarkSm120Kernels::encode_tma_map_128(sc.fa4_k_q.ptr(), nh * t_pad, 128, 64).map_err(|er| er.to_string())?)
        } else { None };
        let fa4_vm = if fa_mode >= 5 {
            Some(BarkSm120Kernels::encode_tma_map_128(sc.v.ptr(), t3, nh * 256, 32).map_err(|er| er.to_string())?)
        } else if fa_mode >= 2 {
            Some(BarkSm120Kernels::encode_tma_map_128(sc.fa4_v_q.ptr(), nh * t_pad, 128, 64).map_err(|er| er.to_string())?)
        } else { None };
        let fa4_rm = if fa_mode >= 5 {
            Some(BarkSm120Kernels::encode_tma_map_128(sc.rel_k.ptr(), n_pos, nh * 256, 32).map_err(|er| er.to_string())?)
        } else if fa_mode >= 2 {
            Some(BarkSm120Kernels::encode_tma_map_128(sc.fa4_r_q.ptr(), nh * r_stride, 128, 64).map_err(|er| er.to_string())?)
        } else { None };
        if self.precision == BarkPrecision::Nvfp4 {
            let m_pad_bt = t3.next_multiple_of(128);
            let m_pad_pos = n_pos.next_multiple_of(128);
            let use_rht16 = BarkPrecision::nvfp4_rht16();
            let use_h64 = BarkPrecision::nvfp4_h64();
            let rot_ffn: i32 = if use_rht16 { 2 } else if use_h64 { 1 } else { 0 };
            let rot_act: i32 = if use_rht16 { 2 } else { 0 };
            let is_full = self.weights.nvfp4_mode == crate::config::BarkNvfp4Mode::Full;
            let ff_dx = BarkPrecision::nvfp4_ff_dx();
            let conv_dx = BarkPrecision::nvfp4_conv_dx();
            let o_dx = BarkPrecision::nvfp4_o_dx();
            let use_o_direct = BarkPrecision::nvfp4_o_direct();
            let use_resid_n64 = BarkPrecision::nvfp4_resid_n64();
            let resid_n64_ok = use_resid_n64 && h.is_multiple_of(128) && (t3.div_ceil(128) * (h / 64)).is_multiple_of(48);
            let rel_k_n64_ok = std::env::var("BARK_NVFP4_RELK_N64").as_deref() != Ok("0") && h.is_multiple_of(128) && (n_pos <= 257 || (n_pos.div_ceil(128) * (h / 64)).is_multiple_of(48));
            let use_n256_ff = t3 >= 512 && inter.is_multiple_of(256) && (t3.div_ceil(128) * (inter / 256)).is_multiple_of(48);
            let use_n128_nosk_ff = t3 >= 256 && inter.is_multiple_of(128);
            let silu_mode = if use_rht16 {
                if use_n256_ff { 5 } else if use_n128_nosk_ff { 6 } else { 7 }
            } else if use_h64 {
                if use_n128_nosk_ff { 4 } else { 3 }
            } else if use_n256_ff { 1 } else if use_n128_nosk_ff { 2 } else { 0 };
            let use_pw1_glu_nv = is_full && conv_k == 9 && h.is_multiple_of(128) && t3 >= 256 && (t3.div_ceil(128) * (h / 64)).is_multiple_of(48);
            let use_fa4_f16 = fa_mode == 6 && nh * 128 == h;
            let am1024_nv = BarkSm120Kernels::encode_tma_map_64(sc.nvfp4_act_q.ptr(), t3, h / 2, 128).map_err(|er| er.to_string())?;
            let am4096_nv = BarkSm120Kernels::encode_tma_map_64(sc.nvfp4_ff_q.ptr(), t3, inter / 2, 128).map_err(|er| er.to_string())?;
            let pm1024_nv = BarkSm120Kernels::encode_tma_map_64(sc.nvfp4_pos_q.ptr(), n_pos, h / 2, 128).map_err(|er| er.to_string())?;
            let am1024_mx64 = if !is_full { Some(BarkSm120Kernels::encode_tma_map_64(sc.act_q.ptr(), t3, h, 128).map_err(|er| er.to_string())?) } else { None };
            let pm1024_mx64 = if !is_full { Some(BarkSm120Kernels::encode_tma_map_64(sc.pos_q.ptr(), n_pos, h, 64).map_err(|er| er.to_string())?) } else { None };
            t_ln += time_op(&|| {
                if is_full {
                    self.kernels.quant_bf16_to_nvfp4_row_mode(&self.stream, sc.pos_emb.ptr(), sc.nvfp4_pos_q.ptr(), sc.nvfp4_pos_s.ptr(), sc.nvfp4_pos_rs.ptr(), n_pos, m_pad_pos, h, rot_act).map_err(|er| er.to_string())
                } else {
                    self.kernels.mxfp8_quant_k64(&self.stream, sc.pos_emb.ptr(), sc.pos_q.ptr(), sc.pos_s.ptr(), n_pos, h, sc.pos_s_k64.ptr(), m_pad_pos).map_err(|er| er.to_string())
                }
            })?;
            for (li, layer) in self.weights.layers.iter().enumerate() {
                if !use_ln_fuse || li == 0 {
                    t_ln += time_op(&|| self.kernels.layernorm_nvfp4_d1024(&self.stream, sc.x.ptr(), layer.norm_ff1_w.ptr(), layer.norm_ff1_b.ptr(), sc.nvfp4_act_q.ptr(), sc.nvfp4_act_s.ptr(), sc.nvfp4_act_rs.ptr(), t3, m_pad_bt, eps, rot_ffn).map_err(|er| er.to_string()))?;
                }
                t_ffn += time_op(&|| {
                    if let (BarkLinear::Nvfp4(ref w1), BarkLinear::Nvfp4(ref w2)) = (&layer.ff1_w1, &layer.ff1_w2) {
                        let bm1 = if matches!(silu_mode, 1 | 5) { &w1.tma_64_256 } else { &w1.tma_64_128 };
                        self.kernels.nvfp4_tma128_silu_q_mode(&self.stream, silu_mode, &am1024_nv, bm1, sc.nvfp4_act_s.ptr(), w1.s_k128.ptr(), sc.nvfp4_act_rs.ptr(), w1.row_scale.ptr(), sc.nvfp4_ff_q.ptr(), sc.nvfp4_ff_s.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, inter, h, 1.0, ff_dx).map_err(|er| er.to_string())?;
                        self.kernels.nvfp4_tma128_bf16(&self.stream, true, &am4096_nv, &w2.tma_64_128, sc.nvfp4_ff_s.ptr(), w2.s_k128.ptr(), 0, w2.row_scale.ptr(), sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, inter, 1.0 / ff_dx, 0.5).map_err(|er| er.to_string())
                    } else { Err("expected Nvfp4 ff1".into()) }
                })?;
                if is_full {
                    t_ln += time_op(&|| self.kernels.layernorm_nvfp4_d1024(&self.stream, sc.x.ptr(), layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), sc.nvfp4_act_q.ptr(), sc.nvfp4_act_s.ptr(), sc.nvfp4_act_rs.ptr(), t3, m_pad_bt, eps, rot_act).map_err(|er| er.to_string()))?;
                    t_qkv += time_op(&|| {
                        let qkv = layer.qkv_nvfp4.as_ref().ok_or("missing qkv_nvfp4")?;
                        if t3 >= 1024 {
                            self.kernels.nvfp4_tma128_256_qkv(&self.stream, use_fa4_f16, &am1024_nv, &qkv.tma_64_256, sc.nvfp4_act_s.ptr(), qkv.s_k128.ptr(), sc.nvfp4_act_rs.ptr(), qkv.row_scale.ptr(), sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, 3 * h, h, 1.0).map_err(|er| er.to_string())?;
                        } else {
                            self.kernels.nvfp4_tma128_qkv(&self.stream, use_fa4_f16, &am1024_nv, &qkv.tma_64_128, sc.nvfp4_act_s.ptr(), qkv.s_k128.ptr(), sc.nvfp4_act_rs.ptr(), qkv.row_scale.ptr(), sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, 3 * h, h, 1.0).map_err(|er| er.to_string())?;
                        }
                        if let BarkLinear::Nvfp4(ref rk) = layer.rel_k_proj {
                            if use_fa4_f16 && rel_k_n64_ok {
                                self.kernels.nvfp4_tma128_128x64_f16_nosk(&self.stream, &pm1024_nv, &rk.tma_64_64, sc.nvfp4_pos_s.ptr(), rk.s_k128.ptr(), sc.nvfp4_pos_rs.ptr(), rk.row_scale.ptr(), sc.rel_k.ptr(), n_pos, h, h, 1.0).map_err(|er| er.to_string())
                            } else if use_fa4_f16 {
                                self.kernels.nvfp4_tma128_f16(&self.stream, &pm1024_nv, &rk.tma_64_128, sc.nvfp4_pos_s.ptr(), rk.s_k128.ptr(), sc.nvfp4_pos_rs.ptr(), rk.row_scale.ptr(), sc.rel_k.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), n_pos, h, h, 1.0).map_err(|er| er.to_string())
                            } else {
                                self.kernels.nvfp4_tma128_bf16(&self.stream, true, &pm1024_nv, &rk.tma_64_128, sc.nvfp4_pos_s.ptr(), rk.s_k128.ptr(), sc.nvfp4_pos_rs.ptr(), rk.row_scale.ptr(), sc.rel_k.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), n_pos, h, h, 1.0, 0.0).map_err(|er| er.to_string())
                            }
                        } else { Err("expected Nvfp4 rel_k".into()) }
                    })?;
                    let o_direct = use_fa4_f16 && use_o_direct;
                    t_fa += time_op(&|| {
                        if o_direct {
                            self.kernels.rel_fa4_f16_nvfp4(&self.stream, use_rht16, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), layer.bias_u_f16.ptr(), layer.bias_v_f16.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.nvfp4_act_q.ptr(), sc.nvfp4_act_s.ptr(), m_pad_bt, t3, vt3, nh, scale_log2e, o_dx, 1).map_err(|er| er.to_string())
                        } else {
                            if use_fa4_f16 {
                                self.kernels.rel_fa4_f16(&self.stream, 0, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), layer.bias_u_f16.ptr(), layer.bias_v_f16.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.norm.ptr(), 0, 0, 0, t3, vt3, nh, scale_log2e, 1).map_err(|er| er.to_string())?;
                            } else {
                                self.kernels.rel_bd_hmma(&self.stream, sc.q.ptr(), layer.bias_v.ptr(), sc.rel_k.ptr(), sc.bd_raw.ptr(), t3, vt3, nh).map_err(|er| er.to_string())?;
                                self.kernels.rel_flash_attn(&self.stream, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), layer.bias_u.ptr(), sc.bd_raw.ptr(), sc.norm.ptr(), t3, vt3, nh, scale_log2e).map_err(|er| er.to_string())?;
                            }
                            if use_rht16 {
                                self.kernels.quant_bf16_to_nvfp4_row_mode(&self.stream, sc.norm.ptr(), sc.nvfp4_act_q.ptr(), sc.nvfp4_act_s.ptr(), sc.nvfp4_act_rs.ptr(), t3, m_pad_bt, h, 2).map_err(|er| er.to_string())
                            } else {
                                self.kernels.quant_bf16_to_nvfp4_d1024(&self.stream, sc.norm.ptr(), sc.nvfp4_act_q.ptr(), sc.nvfp4_act_s.ptr(), sc.nvfp4_act_rs.ptr(), t3, m_pad_bt).map_err(|er| er.to_string())
                            }
                        }
                    })?;
                    t_o += time_op(&|| {
                        if let BarkLinear::Nvfp4(ref op) = layer.o_proj {
                            let o_a_rs = if o_direct { 0 } else { sc.nvfp4_act_rs.ptr() };
                            let o_a_sc = if o_direct { 1.0 / o_dx } else { 1.0 };
                            if resid_n64_ok {
                                self.kernels.nvfp4_tma128_128x64_resid_nosk(&self.stream, &am1024_nv, &op.tma_64_64, sc.nvfp4_act_s.ptr(), op.s_k128.ptr(), o_a_rs, op.row_scale.ptr(), sc.x.ptr(), t3, h, h, o_a_sc, 1.0).map_err(|er| er.to_string())
                            } else {
                                self.kernels.nvfp4_tma128_bf16(&self.stream, true, &am1024_nv, &op.tma_64_128, sc.nvfp4_act_s.ptr(), op.s_k128.ptr(), o_a_rs, op.row_scale.ptr(), sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, h, o_a_sc, 1.0).map_err(|er| er.to_string())
                            }
                        } else { Err("expected Nvfp4 o_proj".into()) }
                    })?;
                    t_ln += time_op(&|| self.kernels.layernorm_nvfp4_d1024(&self.stream, sc.x.ptr(), layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), sc.nvfp4_act_q.ptr(), sc.nvfp4_act_s.ptr(), sc.nvfp4_act_rs.ptr(), t3, m_pad_bt, eps, rot_act).map_err(|er| er.to_string()))?;
                    t_conv_pw += time_op(&|| {
                        if let BarkLinear::Nvfp4(ref pw1) = layer.conv_pw1 {
                            if use_pw1_glu_nv {
                                self.kernels.nvfp4_tma128_128x64_glu(&self.stream, &am1024_nv, &pw1.tma_64_64, sc.nvfp4_act_s.ptr(), pw1.s_k128.ptr(), sc.nvfp4_act_rs.ptr(), pw1.row_scale.ptr(), sc.conv_u.ptr(), t3, h, h, 1.0).map_err(|er| er.to_string())
                            } else {
                                self.kernels.nvfp4_tma128_bf16(&self.stream, true, &am1024_nv, &pw1.tma_64_128, sc.nvfp4_act_s.ptr(), pw1.s_k128.ptr(), sc.nvfp4_act_rs.ptr(), pw1.row_scale.ptr(), sc.conv_u.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, 2 * h, h, 1.0, 0.0).map_err(|er| er.to_string())
                            }
                        } else { Err("expected Nvfp4 conv_pw1".into()) }
                    })?;
                    t_conv_dw += time_op(&|| self.kernels.glu_fast_128x64_nvfp4_ex(&self.stream, use_pw1_glu_nv, use_rht16, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.nvfp4_act_q.ptr(), sc.nvfp4_act_s.ptr(), t3, vt3, h, 1, m_pad_bt, conv_dx).map_err(|er| er.to_string()))?;
                    t_conv_pw += time_op(&|| {
                        if let BarkLinear::Nvfp4(ref pw2) = layer.conv_pw2 {
                            if resid_n64_ok {
                                self.kernels.nvfp4_tma128_128x64_resid_nosk(&self.stream, &am1024_nv, &pw2.tma_64_64, sc.nvfp4_act_s.ptr(), pw2.s_k128.ptr(), 0, pw2.row_scale.ptr(), sc.x.ptr(), t3, h, h, 1.0 / conv_dx, 1.0).map_err(|er| er.to_string())
                            } else {
                                self.kernels.nvfp4_tma128_bf16(&self.stream, true, &am1024_nv, &pw2.tma_64_128, sc.nvfp4_act_s.ptr(), pw2.s_k128.ptr(), 0, pw2.row_scale.ptr(), sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, h, 1.0 / conv_dx, 1.0).map_err(|er| er.to_string())
                            }
                        } else { Err("expected Nvfp4 conv_pw2".into()) }
                    })?;
                } else {
                    let am_mx = am1024_mx64.as_ref().unwrap();
                    let pm_mx = pm1024_mx64.as_ref().unwrap();
                    t_ln += time_op(&|| self.kernels.layernorm_mxfp8_d1024_k64(&self.stream, sc.x.ptr(), layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), sc.act_q.ptr(), 0, t3, eps, sc.act_s_k64.ptr(), m_pad_bt).map_err(|er| er.to_string()))?;
                    t_qkv += time_op(&|| {
                        let qkv = layer.qkv_mxfp8.as_ref().ok_or("missing qkv_mxfp8")?;
                        self.kernels.mxfp8_tma64_qkv_f16(&self.stream, am_mx, &qkv.tma_64_128, sc.act_s_k64.ptr(), qkv.s_k64.ptr(), sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, 3 * h, h).map_err(|er| er.to_string())?;
                        if let BarkLinear::Mxfp8 { q: ref wq, s_k64: ref ws, .. } = layer.rel_k_proj {
                            let bm64 = BarkSm120Kernels::encode_tma_map_64(wq.ptr(), h, h, 64).map_err(|er| er.to_string())?;
                            self.kernels.mxfp8_tma64_64x64_f16(&self.stream, pm_mx, &bm64, sc.pos_s_k64.ptr(), ws.ptr(), sc.rel_k.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), n_pos, h, h).map_err(|er| er.to_string())
                        } else { Err("expected Mxfp8 rel_k".into()) }
                    })?;
                    t_fa += time_op(&|| {
                        if use_fa4_f16 {
                            self.kernels.rel_fa4_f16(&self.stream, 1, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), layer.bias_u_f16.ptr(), layer.bias_v_f16.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.act_q.ptr(), 0, sc.act_s_k64.ptr(), m_pad_bt, t3, vt3, nh, scale_log2e, 1).map_err(|er| er.to_string())
                        } else {
                            self.kernels.rel_bd_hmma(&self.stream, sc.q.ptr(), layer.bias_v.ptr(), sc.rel_k.ptr(), sc.bd_raw.ptr(), t3, vt3, nh).map_err(|er| er.to_string())?;
                            self.kernels.rel_flash_attn(&self.stream, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), layer.bias_u.ptr(), sc.bd_raw.ptr(), sc.norm.ptr(), t3, vt3, nh, scale_log2e).map_err(|er| er.to_string())?;
                            self.kernels.mxfp8_quant_k64(&self.stream, sc.norm.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, h, sc.act_s_k64.ptr(), m_pad_bt).map_err(|er| er.to_string())
                        }
                    })?;
                    t_o += time_op(&|| {
                        if let BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_128: ref bm, .. } = layer.o_proj {
                            self.kernels.mxfp8_tma64_bf16(&self.stream, true, am_mx, bm, sc.act_s_k64.ptr(), ws.ptr(), sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, h, 1.0).map_err(|er| er.to_string())
                        } else { Err("expected Mxfp8 o_proj".into()) }
                    })?;
                    t_ln += time_op(&|| self.kernels.layernorm_mxfp8_d1024_k64(&self.stream, sc.x.ptr(), layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), sc.act_q.ptr(), 0, t3, eps, sc.act_s_k64.ptr(), m_pad_bt).map_err(|er| er.to_string()))?;
                    t_conv_pw += time_op(&|| {
                        if let BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_128: ref bm, .. } = layer.conv_pw1 {
                            self.kernels.mxfp8_tma64_bf16(&self.stream, true, am_mx, bm, sc.act_s_k64.ptr(), ws.ptr(), sc.conv_u.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, 2 * h, h, 0.0).map_err(|er| er.to_string())
                        } else { Err("expected Mxfp8 conv_pw1".into()) }
                    })?;
                    t_conv_dw += time_op(&|| self.kernels.glu_fast_128x64_mxfp8(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.act_q.ptr(), 0, sc.act_s_k64.ptr(), t3, vt3, h, 1, m_pad_bt).map_err(|er| er.to_string()))?;
                    t_conv_pw += time_op(&|| {
                        if let BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_128: ref bm, .. } = layer.conv_pw2 {
                            self.kernels.mxfp8_tma64_bf16(&self.stream, true, am_mx, bm, sc.act_s_k64.ptr(), ws.ptr(), sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, h, 1.0).map_err(|er| er.to_string())
                        } else { Err("expected Mxfp8 conv_pw2".into()) }
                    })?;
                }
                t_ln += time_op(&|| self.kernels.layernorm_nvfp4_d1024(&self.stream, sc.x.ptr(), layer.norm_ff2_w.ptr(), layer.norm_ff2_b.ptr(), sc.nvfp4_act_q.ptr(), sc.nvfp4_act_s.ptr(), sc.nvfp4_act_rs.ptr(), t3, m_pad_bt, eps, rot_ffn).map_err(|er| er.to_string()))?;
                t_ffn += time_op(&|| {
                    if let (BarkLinear::Nvfp4(ref w1), BarkLinear::Nvfp4(ref w2)) = (&layer.ff2_w1, &layer.ff2_w2) {
                        let bm1 = if matches!(silu_mode, 1 | 5) { &w1.tma_64_256 } else { &w1.tma_64_128 };
                        self.kernels.nvfp4_tma128_silu_q_mode(&self.stream, silu_mode, &am1024_nv, bm1, sc.nvfp4_act_s.ptr(), w1.s_k128.ptr(), sc.nvfp4_act_rs.ptr(), w1.row_scale.ptr(), sc.nvfp4_ff_q.ptr(), sc.nvfp4_ff_s.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, inter, h, 1.0, ff_dx).map_err(|er| er.to_string())?;
                        self.kernels.nvfp4_tma128_bf16(&self.stream, true, &am4096_nv, &w2.tma_64_128, sc.nvfp4_ff_s.ptr(), w2.s_k128.ptr(), 0, w2.row_scale.ptr(), sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, inter, 1.0 / ff_dx, 0.5).map_err(|er| er.to_string())
                    } else { Err("expected Nvfp4 ff2".into()) }
                })?;
                if use_ln_fuse && li + 1 < self.weights.layers.len() {
                    let nxt = &self.weights.layers[li + 1];
                    t_ln += time_op(&|| self.kernels.layernorm_out_ff1_nvfp4_d1024(&self.stream, sc.x.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), nxt.norm_ff1_w.ptr(), nxt.norm_ff1_b.ptr(), sc.nvfp4_act_q.ptr(), sc.nvfp4_act_s.ptr(), sc.nvfp4_act_rs.ptr(), t3, m_pad_bt, eps, rot_ffn).map_err(|er| er.to_string()))?;
                } else {
                    t_ln += time_op(&|| self.kernels.layernorm_bf16_d1024_inplace(&self.stream, sc.x.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), t3, eps).map_err(|er| er.to_string()))?;
                }
            }
        } else if use_fused_fp8 {
            let am1024_128 = BarkSm120Kernels::encode_tma_map_128(sc.act_q.ptr(), t3, h, 128).map_err(|er| er.to_string())?;
            let am1024_64 = BarkSm120Kernels::encode_tma_map_128(sc.act_q.ptr(), t3, h, 64).map_err(|er| er.to_string())?;
            let am4096_128 = BarkSm120Kernels::encode_tma_map_128(sc.ff_q.ptr(), t3, inter, 128).map_err(|er| er.to_string())?;
            let am4096_64 = BarkSm120Kernels::encode_tma_map_128(sc.ff_q.ptr(), t3, inter, 64).map_err(|er| er.to_string())?;
            let pm1024_128 = BarkSm120Kernels::encode_tma_map_128(sc.pos_q.ptr(), n_pos, h, 128).map_err(|er| er.to_string())?;
            let pm1024_64 = BarkSm120Kernels::encode_tma_map_128(sc.pos_q.ptr(), n_pos, h, 64).map_err(|er| er.to_string())?;
            for (li, layer) in self.weights.layers.iter().enumerate() {
                if !use_ln_fuse || li == 0 {
                    t_ln += time_op(&|| self.kernels.layernorm_mxfp8_d1024(&self.stream, sc.x.ptr(), layer.norm_ff1_w.ptr(), layer.norm_ff1_b.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, eps).map_err(|er| er.to_string()))?;
                }
                t_ffn += time_op(&|| {
                    self.run_mxfp8_tma_silu_q(&layer.ff1_w1, &am1024_128, &am1024_64, sc.act_s.ptr(), sc.ff_q.ptr(), sc.ff_s.ptr(), t3, inter, h, fp8_mode)?;
                    self.run_mxfp8_tma(&layer.ff1_w2, &am4096_128, &am4096_64, sc.ff_s.ptr(), sc.x.ptr(), t3, h, inter, 0.5, fp8_mode)
                })?;
                t_ln += time_op(&|| self.kernels.layernorm_mxfp8_d1024(&self.stream, sc.x.ptr(), layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, eps).map_err(|er| er.to_string()))?;
                t_qkv += time_op(&|| {
                    if let Some(ref qkv) = layer.qkv_mxfp8 {
                        let pick = Self::pick_tma_variant(t3, 3 * h, h, fp8_mode);
                        let (qp, am, bm) = match pick {
                            4 => (4, &am1024_64, &qkv.tma_64),
                            3 => (3, &am1024_64, &qkv.tma_128),
                            6 => (6, &am1024_128, &qkv.tma_64),
                            _ => (1, &am1024_128, &qkv.tma_128),
                        };
                        self.kernels.mxfp8_tma_qkv(&self.stream, qp, am, bm, sc.act_s.ptr(), qkv.s.ptr(), sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), t3, 3 * h, h).map_err(|er| er.to_string())?;
                    }
                    self.run_mxfp8_tma(&layer.rel_k_proj, &pm1024_128, &pm1024_64, sc.pos_s.ptr(), sc.rel_k.ptr(), n_pos, h, h, 0.0, fp8_mode)
                })?;
                if fa_mode == 5 {
                    t_fa += time_op(&|| {
                        self.kernels.rel_fa4_hmma_tma_b128(&self.stream, true, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, nh, scale_log2e, 1).map_err(|er| er.to_string())
                    })?;
                    t_o += time_op(&|| self.run_mxfp8_tma(&layer.o_proj, &am1024_128, &am1024_64, sc.act_s.ptr(), sc.x.ptr(), t3, h, h, 1.0, fp8_mode))?;
                } else if fa_mode >= 2 {
                    t_fa += time_op(&|| {
                        self.kernels.fa4_pack_kvr(&self.stream, sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), sc.fa4_k_q.ptr(), sc.fa4_k_s.ptr(), sc.fa4_v_q.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_q.ptr(), sc.fa4_r_s.ptr(), t3, vt3, t_pad, nh, 1).map_err(|er| er.to_string())?;
                        let use_b16 = fa_mode == 4 || (fa_mode == 2 && vt3 <= 160);
                        if use_b16 {
                            self.kernels.rel_fa4_qmma_b16(&self.stream, true, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), sc.fa4_k_q.ptr(), sc.fa4_k_s.ptr(), sc.fa4_v_q.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_q.ptr(), sc.fa4_r_s.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, t_pad, nh, scale_log2e, 1).map_err(|er| er.to_string())
                        } else {
                            self.kernels.rel_fa4_qmma_tma_b128(&self.stream, true, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.fa4_k_s.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_s.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, t_pad, nh, scale_log2e, 1).map_err(|er| er.to_string())
                        }
                    })?;
                    t_o += time_op(&|| self.run_mxfp8_tma(&layer.o_proj, &am1024_128, &am1024_64, sc.act_s.ptr(), sc.x.ptr(), t3, h, h, 1.0, fp8_mode))?;
                } else if fa_mode == 1 {
                    t_fa += time_op(&|| {
                        self.kernels
                            .rel_flash_attn_fused_bd_mxfp8(
                                &self.stream, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(),
                                layer.bias_u.ptr(), layer.bias_v.ptr(), sc.act_q.ptr(), sc.act_s.ptr(),
                                t3, vt3, nh, scale_log2e, 1,
                            )
                            .map_err(|er| er.to_string())
                    })?;
                    t_o += time_op(&|| {
                        self.run_mxfp8_tma(&layer.o_proj, &am1024_128, &am1024_64, sc.act_s.ptr(), sc.x.ptr(), t3, h, h, 1.0, fp8_mode)
                    })?;
                } else {
                    t_bd += time_op(&|| self.kernels.rel_bd_hmma(&self.stream, sc.q.ptr(), layer.bias_v.ptr(), sc.rel_k.ptr(), sc.bd_raw.ptr(), t3, vt3, nh).map_err(|er| er.to_string()))?;
                    t_fa += time_op(&|| self.kernels.rel_flash_attn(&self.stream, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), layer.bias_u.ptr(), sc.bd_raw.ptr(), sc.norm.ptr(), t3, vt3, nh, scale_log2e).map_err(|er| er.to_string()))?;
                    t_o += time_op(&|| {
                        self.kernels.mxfp8_quant(&self.stream, sc.norm.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, h).map_err(|er| er.to_string())?;
                        self.run_mxfp8_tma(&layer.o_proj, &am1024_128, &am1024_64, sc.act_s.ptr(), sc.x.ptr(), t3, h, h, 1.0, fp8_mode)
                    })?;
                }
                t_ln += time_op(&|| self.kernels.layernorm_mxfp8_d1024(&self.stream, sc.x.ptr(), layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, eps).map_err(|er| er.to_string()))?;
                t_conv_pw += time_op(&|| {
                    if use_glu_v3 == 2 {
                        let (ws, t64) = match &layer.conv_pw1 {
                            BarkLinear::Mxfp8 { s, tma_64, .. } => (s.ptr(), tma_64),
                            BarkLinear::Mxfp8Slice { s_ptr, tma_64, .. } => (*s_ptr, tma_64),
                            _ => return Err("expected Mxfp8 linear".into()),
                        };
                        self.kernels.mxfp8_tma_128x64_glu(&self.stream, &am1024_128, t64, sc.act_s.ptr(), ws, sc.conv_u.ptr(), t3, h, h).map_err(|er| er.to_string())
                    } else {
                        self.run_mxfp8_tma(&layer.conv_pw1, &am1024_128, &am1024_64, sc.act_s.ptr(), sc.conv_u.ptr(), t3, 2 * h, h, 0.0, fp8_mode)
                    }
                })?;
                t_conv_dw += time_op(&|| {
                    if use_glu_v3 > 0 {
                        self.kernels.glu_conv_dw_bn_silu_fused_v3(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, h, conv_k, 1, 1, use_glu_v3 == 2).map_err(|er| er.to_string())
                    } else if use_glu_v2 {
                        self.kernels.glu_conv_dw_bn_silu_fused_v2(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, h, conv_k, 1).map_err(|er| er.to_string())
                    } else {
                        self.kernels.glu_conv_dw_bn_silu_fused(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, h, conv_k, 1).map_err(|er| er.to_string())
                    }
                })?;
                t_conv_pw += time_op(&|| self.run_mxfp8_tma(&layer.conv_pw2, &am1024_128, &am1024_64, sc.act_s.ptr(), sc.x.ptr(), t3, h, h, 1.0, fp8_mode))?;
                t_ln += time_op(&|| self.kernels.layernorm_mxfp8_d1024(&self.stream, sc.x.ptr(), layer.norm_ff2_w.ptr(), layer.norm_ff2_b.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, eps).map_err(|er| er.to_string()))?;
                t_ffn += time_op(&|| {
                    self.run_mxfp8_tma_silu_q(&layer.ff2_w1, &am1024_128, &am1024_64, sc.act_s.ptr(), sc.ff_q.ptr(), sc.ff_s.ptr(), t3, inter, h, fp8_mode)?;
                    self.run_mxfp8_tma(&layer.ff2_w2, &am4096_128, &am4096_64, sc.ff_s.ptr(), sc.x.ptr(), t3, h, inter, 0.5, fp8_mode)
                })?;
                if use_ln_fuse && li + 1 < self.weights.layers.len() {
                    let nxt = &self.weights.layers[li + 1];
                    t_ln += time_op(&|| self.kernels.layernorm_out_ff1_mxfp8_d1024(&self.stream, sc.x.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), nxt.norm_ff1_w.ptr(), nxt.norm_ff1_b.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, eps).map_err(|er| er.to_string()))?;
                } else {
                    t_ln += time_op(&|| self.kernels.layernorm_bf16_d1024_inplace(&self.stream, sc.x.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), t3, eps).map_err(|er| er.to_string()))?;
                }
            }
        } else {
            for layer in &self.weights.layers {
                t_ln += time_op(&|| self.kernels.layernorm(&self.stream, sc.x.ptr(), layer.norm_ff1_w.ptr(), layer.norm_ff1_b.ptr(), sc.norm.ptr(), t3, h, eps).map_err(|er| er.to_string()))?;
                t_ffn += time_op(&|| {
                    self.run_linear(&layer.ff1_w1, sc.norm.ptr(), sc.ff_h.ptr(), t3, inter, h, ACT_SILU)?;
                    self.run_linear(&layer.ff1_w2, sc.ff_h.ptr(), sc.tmp_d.ptr(), t3, h, inter, ACT_NONE)
                })?;
                t_ln += time_op(&|| self.kernels.residual_scale_layernorm(&self.stream, sc.x.ptr(), sc.tmp_d.ptr(), layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), sc.norm.ptr(), t3, h, 0.5, eps).map_err(|er| er.to_string()))?;
                t_qkv += time_op(&|| {
                    self.run_linear(&layer.q_proj, sc.norm.ptr(), sc.q.ptr(), t3, h, h, ACT_NONE)?;
                    self.run_linear(&layer.k_proj, sc.norm.ptr(), sc.k.ptr(), t3, h, h, ACT_NONE)?;
                    self.run_linear(&layer.v_proj, sc.norm.ptr(), sc.v.ptr(), t3, h, h, ACT_NONE)?;
                    self.run_linear(&layer.rel_k_proj, sc.pos_emb.ptr(), sc.rel_k.ptr(), n_pos, h, h, ACT_NONE)
                })?;
                if fa_mode == 5 {
                    t_fa += time_op(&|| {
                        self.kernels.rel_fa4_hmma_tma_b128(&self.stream, false, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.norm.ptr(), 0, t3, vt3, nh, scale_log2e, 1).map_err(|er| er.to_string())
                    })?;
                } else if fa_mode >= 2 {
                    t_fa += time_op(&|| {
                        self.kernels.fa4_pack_kvr(&self.stream, sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), sc.fa4_k_q.ptr(), sc.fa4_k_s.ptr(), sc.fa4_v_q.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_q.ptr(), sc.fa4_r_s.ptr(), t3, vt3, t_pad, nh, 1).map_err(|er| er.to_string())?;
                        let use_b16 = fa_mode == 4 || (fa_mode == 2 && vt3 <= 160);
                        if use_b16 {
                            self.kernels.rel_fa4_qmma_b16(&self.stream, false, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), sc.fa4_k_q.ptr(), sc.fa4_k_s.ptr(), sc.fa4_v_q.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_q.ptr(), sc.fa4_r_s.ptr(), sc.norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, 1).map_err(|er| er.to_string())
                        } else {
                            self.kernels.rel_fa4_qmma_tma_b128(&self.stream, false, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.fa4_k_s.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_s.ptr(), sc.norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, 1).map_err(|er| er.to_string())
                        }
                    })?;
                } else if fa_mode == 1 {
                    t_fa += time_op(&|| self.kernels.rel_flash_attn_fused_bd_bf16(&self.stream, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), sc.norm.ptr(), t3, vt3, nh, scale_log2e, 1).map_err(|er| er.to_string()))?;
                } else {
                    t_bd += time_op(&|| self.kernels.rel_bd_hmma(&self.stream, sc.q.ptr(), layer.bias_v.ptr(), sc.rel_k.ptr(), sc.bd_raw.ptr(), t3, vt3, nh).map_err(|er| er.to_string()))?;
                    t_fa += time_op(&|| self.kernels.rel_flash_attn(&self.stream, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), layer.bias_u.ptr(), sc.bd_raw.ptr(), sc.norm.ptr(), t3, vt3, nh, scale_log2e).map_err(|er| er.to_string()))?;
                }
                t_o += time_op(&|| self.run_linear(&layer.o_proj, sc.norm.ptr(), sc.tmp_d.ptr(), t3, h, h, ACT_NONE))?;
                t_ln += time_op(&|| self.kernels.residual_scale_layernorm(&self.stream, sc.x.ptr(), sc.tmp_d.ptr(), layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), sc.norm.ptr(), t3, h, 1.0, eps).map_err(|er| er.to_string()))?;
                t_conv_pw += time_op(&|| self.run_linear(&layer.conv_pw1, sc.norm.ptr(), sc.conv_u.ptr(), t3, 2 * h, h, ACT_NONE))?;
                t_conv_dw += time_op(&|| {
                    if use_glu_v3 > 0 {
                        self.kernels.glu_conv_dw_bn_silu_fused_v3(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.norm.ptr(), 0, t3, vt3, h, conv_k, 1, 0, false).map_err(|er| er.to_string())
                    } else if use_glu_v2 {
                        self.kernels.glu_conv_dw_bn_silu_fused_v2(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.norm.ptr(), 0, t3, vt3, h, conv_k, 1).map_err(|er| er.to_string())
                    } else {
                        self.kernels.glu_conv_dw_bn_silu_fused(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.norm.ptr(), 0, t3, vt3, h, conv_k, 1).map_err(|er| er.to_string())
                    }
                })?;
                t_conv_pw += time_op(&|| self.run_linear(&layer.conv_pw2, sc.norm.ptr(), sc.tmp_d.ptr(), t3, h, h, ACT_NONE))?;
                t_ln += time_op(&|| self.kernels.residual_scale_layernorm(&self.stream, sc.x.ptr(), sc.tmp_d.ptr(), layer.norm_ff2_w.ptr(), layer.norm_ff2_b.ptr(), sc.norm.ptr(), t3, h, 1.0, eps).map_err(|er| er.to_string()))?;
                t_ffn += time_op(&|| {
                    self.run_linear(&layer.ff2_w1, sc.norm.ptr(), sc.ff_h.ptr(), t3, inter, h, ACT_SILU)?;
                    self.run_linear(&layer.ff2_w2, sc.ff_h.ptr(), sc.tmp_d.ptr(), t3, h, inter, ACT_NONE)
                })?;
                t_ln += time_op(&|| self.kernels.residual_scale_layernorm(&self.stream, sc.x.ptr(), sc.tmp_d.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), sc.x.ptr(), t3, h, 0.5, eps).map_err(|er| er.to_string()))?;
            }
        }
        let sum = sub_ms + t_ln + t_ffn + t_qkv + t_bd + t_fa + t_o + t_conv_pw + t_conv_dw;
        let peak_tf = self.precision.peak_tflops();
        let l24 = 24.0 * t3 as f64;
        let ffn_gf = l24 * 4.0 * (2.0 * h as f64 * inter as f64) / 1e9;
        let qkv_gf = (l24 * 3.0 + 24.0 * n_pos as f64) * (2.0 * h as f64 * h as f64) / 1e9;
        let o_gf = l24 * (2.0 * h as f64 * h as f64) / 1e9;
        let cpw_gf = l24 * 3.0 * (2.0 * h as f64 * h as f64) / 1e9;
        let bd_gf = 24.0 * nh as f64 * (2.0 * t3 as f64 * n_pos as f64 * 128.0) / 1e9;
        let fa_gf = 24.0 * nh as f64 * (4.0 * vt3 as f64 * vt3 as f64 * 128.0) / 1e9;
        let enc_gf = 1.2582912 * t3 as f64 + 0.000196608 * (t3 * t3) as f64 + 0.0217 * t3 as f64;
        let enc_tf = enc_gf / sum;
        println!(
            "ROOFLINE {:?}/{:?} T={vt3} (mode={fp8_mode}): sum={sum:.3}ms | {enc_tf:.1} TF ({:.1}% of {peak_tf:.1} TF)",
            self.format, self.precision, 100.0 * enc_tf / peak_tf
        );
        println!("  sub     ={sub_ms:6.3}ms ({:4.1}%)", 100.0 * sub_ms / sum);
        println!("  ln      ={t_ln:6.3}ms ({:4.1}%)", 100.0 * t_ln / sum);
        println!("  ffn     ={t_ffn:6.3}ms ({:4.1}%) | {:5.1} TF ({:4.1}% of {peak_tf:.1} TF)", 100.0 * t_ffn / sum, ffn_gf / t_ffn, 100.0 * (ffn_gf / t_ffn) / peak_tf);
        println!("  qkv+rel ={t_qkv:6.3}ms ({:4.1}%) | {:5.1} TF ({:4.1}% of {peak_tf:.1} TF)", 100.0 * t_qkv / sum, qkv_gf / t_qkv, 100.0 * (qkv_gf / t_qkv) / peak_tf);
        println!("  bd_hmma ={t_bd:6.3}ms ({:4.1}%) | {:5.1} TF ({:4.1}% of 144.0 TF)", 100.0 * t_bd / sum, bd_gf / t_bd, 100.0 * (bd_gf / t_bd) / 144.0);
        println!("  fa_hmma ={t_fa:6.3}ms ({:4.1}%) | {:5.1} TF ({:4.1}% of 144.0 TF)", 100.0 * t_fa / sum, fa_gf / t_fa, 100.0 * (fa_gf / t_fa) / 144.0);
        println!("  o_proj  ={t_o:6.3}ms ({:4.1}%) | {:5.1} TF ({:4.1}% of {peak_tf:.1} TF)", 100.0 * t_o / sum, o_gf / t_o, 100.0 * (o_gf / t_o) / peak_tf);
        println!("  conv_pw ={t_conv_pw:6.3}ms ({:4.1}%) | {:5.1} TF ({:4.1}% of {peak_tf:.1} TF)", 100.0 * t_conv_pw / sum, cpw_gf / t_conv_pw, 100.0 * (cpw_gf / t_conv_pw) / peak_tf);
        println!("  conv_dw ={t_conv_dw:6.3}ms ({:4.1}%)", 100.0 * t_conv_dw / sum);
        let wt_gb = (self.vram_weights_bytes() as f64 - 35e6).max(1.0) / 1e9;
        let mbu = (wt_gb / (sum / 1000.0)) / 642.7 * 100.0;
        println!("  wt_MBU  ={:.1}% of 642.7 GB/s (wt={:.1} MB)", mbu, wt_gb * 1e3);
        Ok(())
    }

    fn run_linear(
        &self,
        lin: &BarkLinear,
        a: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        act: i32,
    ) -> Result<(), String> {
        match lin {
            BarkLinear::Bf16(w) => self
                .kernels
                .bf16_gemm(&self.stream, a, w.ptr(), 0, c, m, n, k, act)
                .map_err(|e| e.to_string()),
            BarkLinear::Levels2 {
                codes,
                lut8,
                packed,
                lut_prmt4,
                lut_stride_u4,
                ..
            } => {
                let lmode = Self::levels2_mode();
                if lmode == -1 {
                    if let (Some(c_old), Some(l_old)) = (codes, lut8) {
                        return self
                            .kernels
                            .levels2_gemm(&self.stream, a, c_old.ptr(), l_old.ptr(), c, m, n, k, act)
                            .map_err(|e| e.to_string());
                    }
                }
                self.kernels
                    .bf16_to_fp16(&self.stream, a, self.scratch.l2_a_f16.ptr(), m * k)
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .levels2_prmt_gemm(
                        &self.stream,
                        lmode.max(0),
                        self.scratch.l2_a_f16.ptr(),
                        packed.ptr(),
                        lut_prmt4.ptr(),
                        *lut_stride_u4,
                        c,
                        m,
                        n,
                        k,
                        act,
                    )
                    .map_err(|e| e.to_string())
            }
            BarkLinear::Mxfp8 { q, s, .. } => {
                let (aq, a_s) = if k > self.config.encoder_config.hidden_size {
                    (self.scratch.ff_q.ptr(), self.scratch.ff_s.ptr())
                } else {
                    (self.scratch.act_q.ptr(), self.scratch.act_s.ptr())
                };
                self.kernels
                    .mxfp8_quant(&self.stream, a, aq, a_s, m, k)
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .mxfp8_gemm(&self.stream, aq, a_s, q.ptr(), s.ptr(), c, m, n, k, act)
                    .map_err(|e| e.to_string())
            }
            BarkLinear::Mxfp8Slice { q_ptr, s_ptr, .. } => {
                let (aq, a_s) = if k > self.config.encoder_config.hidden_size {
                    (self.scratch.ff_q.ptr(), self.scratch.ff_s.ptr())
                } else {
                    (self.scratch.act_q.ptr(), self.scratch.act_s.ptr())
                };
                self.kernels
                    .mxfp8_quant(&self.stream, a, aq, a_s, m, k)
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .mxfp8_gemm(&self.stream, aq, a_s, *q_ptr, *s_ptr, c, m, n, k, act)
                    .map_err(|e| e.to_string())
            }
            BarkLinear::Nvfp4(_) | BarkLinear::Nvfp4Slice { .. } => {
                Err("Nvfp4 linear must run through OMMA.SF TMA path".into())
            }
        }
    }

    fn run_linear_prequant(
        &self,
        lin: &BarkLinear,
        a_bf16: u64,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        act: i32,
    ) -> Result<(), String> {
        match lin {
            BarkLinear::Mxfp8 { q, s, .. } => self
                .kernels
                .mxfp8_gemm(
                    &self.stream,
                    self.scratch.act_q.ptr(),
                    self.scratch.act_s.ptr(),
                    q.ptr(),
                    s.ptr(),
                    c,
                    m,
                    n,
                    k,
                    act,
                )
                .map_err(|e| e.to_string()),
            BarkLinear::Mxfp8Slice { q_ptr, s_ptr, .. } => self
                .kernels
                .mxfp8_gemm(
                    &self.stream,
                    self.scratch.act_q.ptr(),
                    self.scratch.act_s.ptr(),
                    *q_ptr,
                    *s_ptr,
                    c,
                    m,
                    n,
                    k,
                    act,
                )
                .map_err(|e| e.to_string()),
            BarkLinear::Levels2 {
                codes,
                lut8,
                packed,
                lut_prmt4,
                lut_stride_u4,
                ..
            } => {
                let lmode = Self::levels2_mode();
                if lmode == -1 {
                    if let (Some(c_old), Some(l_old)) = (codes, lut8) {
                        return self
                            .kernels
                            .levels2_gemm(&self.stream, a_bf16, c_old.ptr(), l_old.ptr(), c, m, n, k, act)
                            .map_err(|e| e.to_string());
                    }
                }
                self.kernels
                    .levels2_prmt_gemm(
                        &self.stream,
                        lmode.max(0),
                        self.scratch.l2_a_f16.ptr(),
                        packed.ptr(),
                        lut_prmt4.ptr(),
                        *lut_stride_u4,
                        c,
                        m,
                        n,
                        k,
                        act,
                    )
                    .map_err(|e| e.to_string())
            }
            other => self.run_linear(other, a_bf16, c, m, n, k, act),
        }
    }

    /// Run encoder only and return projected `[T_enc, 640]` FP32 features (for numerical parity checks!).
    pub fn encode_pcm_debug(&mut self, pcm_16k: &[f32]) -> Result<(Vec<f32>, usize, f64), String> {
        let feats = self.frontend.extract(pcm_16k, self.leading_pad_samples);
        if feats.valid_frames == 0 {
            return Ok((Vec::new(), 0, 0.0));
        }
        if feats.n_frames > self.scratch.max_t_mel {
            self.scratch = ScratchBufs::alloc(&self.config, feats.n_frames, &self.frontend)?;
        }
        let mel_bytes = unsafe {
            std::slice::from_raw_parts(feats.data.as_ptr() as *const u8, feats.data.len() * 4)
        };
        self.scratch
            .mel_f32
            .copy_from_host(mel_bytes)
            .map_err(|e| e.to_string())?;

        self.ev_start.record(&self.stream).map_err(|e| e.to_string())?;
        let t_enc = self.launch_encoder(feats.n_frames, feats.valid_frames)?;
        self.ev_enc_end.record(&self.stream).map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let enc_ms = Event::elapsed_ms(&self.ev_start, &self.ev_enc_end).map_err(|e| e.to_string())? as f64;

        let hd = self.config.decoder_hidden_size;
        let mut raw = vec![0u8; t_enc * hd * 2];
        let ep_slice = DeviceBuf::alloc(t_enc * hd * 2).map_err(|e| e.to_string())?;
        nemochonk_cuda::memcpy_d2d_async(
            ep_slice.ptr(),
            self.scratch.enc_proj.ptr(),
            t_enc * hd * 2,
            Some(&self.stream),
        )
        .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        ep_slice.copy_to_host(&mut raw).map_err(|e| e.to_string())?;
        let out: Vec<f32> = raw
            .chunks_exact(2)
            .map(|c| crate::bark_format::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        Ok((out, t_enc, enc_ms))
    }

    fn launch_encoder(&self, n_frames: usize, valid_mel: usize) -> Result<usize, String> {
        let e = &self.config.encoder_config;
        let h = e.hidden_size;
        let inter = e.intermediate_size;
        let nh = e.num_attention_heads;
        let hd = self.config.decoder_hidden_size;
        let conv_k = e.conv_kernel_size;
        let eps = 1e-5f32;

        let t1 = (n_frames - 1) / 2 + 1;
        let vt1 = (valid_mel - 1) / 2 + 1;
        let t2 = (t1 - 1) / 2 + 1;
        let vt2 = (vt1 - 1) / 2 + 1;
        let t3 = (t2 - 1) / 2 + 1;
        let vt3 = (vt2 - 1) / 2 + 1;
        if t3 > self.scratch.max_t_enc {
            return Err(format!("encoded len {t3} exceeds scratch {}", self.scratch.max_t_enc));
        }

        let s = &self.weights.subsampling;
        let sc = &self.scratch;
        let use_sub_v3 = Self::sub_v3();
        let use_sub_f16 = Self::sub_f16();
        let sub_fp8 = if self.precision == BarkPrecision::Mxfp8 { Self::sub_fp8_mask() } else { 0 };
        if use_sub_v3 || Self::sub_v2() {
            let pure_sub_f16 = use_sub_f16 && sub_fp8 == 0 && (t2 * 32).div_ceil(128) * 2 >= 24;
            let use_f16_tma = Self::f16_tma();
            if pure_sub_f16 {
                self.kernels
                    .subsampling_conv0_conv2_tfc_f16_b(&self.stream, sc.mel_f32.ptr(), s.conv0_w.ptr(), s.conv0_b.ptr(), s.conv2_w.ptr(), s.conv2_b.ptr(), sc.sub_b1.ptr(), n_frames, valid_mel, t1, vt1, t2, vt2, 1)
                    .map_err(|err| err.to_string())?;
                if Self::fuse_c35() && t3 >= 16 {
                    self.kernels
                        .subsampling_conv3_conv5_dw_f16_b(&self.stream, sc.sub_b1.ptr(), s.conv3_w_f16.ptr(), s.conv3_b.ptr(), s.conv5_w.ptr(), s.conv5_b.ptr(), sc.sub_b2.ptr(), t2, vt2, t3, vt3, 1)
                        .map_err(|err| err.to_string())?;
                } else {
                    let c3_tiles = (t2 * 32).div_ceil(128) * 2;
                    if use_f16_tma && c3_tiles >= 256 {
                        self.kernels
                            .f16_tma_128_3s(&self.stream, c3_tiles < 384, sc.sub_b1.ptr(), s.conv3_w_f16.ptr(), s.conv3_b.ptr(), sc.sub_b0.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t2 * 32, 256, 256, ACT_BIAS_RELU, false)
                            .map_err(|err| err.to_string())?;
                    } else {
                        self.kernels
                            .f16_pure_gemm_128(&self.stream, sc.sub_b1.ptr(), s.conv3_w_f16.ptr(), s.conv3_b.ptr(), sc.sub_b0.ptr(), t2 * 32, 256, 256, ACT_BIAS_RELU, false)
                            .map_err(|err| err.to_string())?;
                    }
                    self.kernels
                        .subsampling_conv5_tfc_dw_f16_b(&self.stream, sc.sub_b0.ptr(), s.conv5_w.ptr(), s.conv5_b.ptr(), sc.sub_b2.ptr(), t2, vt2, t3, vt3, 1)
                        .map_err(|err| err.to_string())?;
                }
                let lin_f16_ok = t3.div_ceil(128) * h.div_ceil(128) >= 48;
                let c6_tiles = (t3 * 16).div_ceil(128) * 2;
                if use_f16_tma && c6_tiles >= 48 {
                    self.kernels
                        .f16_tma_128_3s(&self.stream, true, sc.sub_b2.ptr(), s.conv6_w_f16.ptr(), s.conv6_b.ptr(), sc.sub_b1.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3 * 16, 256, 256, ACT_BIAS_RELU, lin_f16_ok)
                        .map_err(|err| err.to_string())?;
                } else {
                    self.kernels
                        .f16_pure_gemm_128(&self.stream, sc.sub_b2.ptr(), s.conv6_w_f16.ptr(), s.conv6_b.ptr(), sc.sub_b1.ptr(), t3 * 16, 256, 256, ACT_BIAS_RELU, lin_f16_ok)
                        .map_err(|err| err.to_string())?;
                }
                if lin_f16_ok {
                    if use_f16_tma {
                        self.kernels
                            .f16_tma_128_3s(&self.stream, true, sc.sub_b1.ptr(), s.linear_w_tfc_f16.ptr(), s.linear_b.ptr(), sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, 256 * 16, ACT_BIAS, false)
                            .map_err(|err| err.to_string())?;
                    } else {
                        self.kernels
                            .f16_pure_gemm_128(&self.stream, sc.sub_b1.ptr(), s.linear_w_tfc_f16.ptr(), s.linear_b.ptr(), sc.x.ptr(), t3, h, 256 * 16, ACT_BIAS, false)
                            .map_err(|err| err.to_string())?;
                    }
                } else {
                    self.kernels
                        .bf16_gemm(&self.stream, sc.sub_b1.ptr(), s.linear_w_tfc.ptr(), s.linear_b.ptr(), sc.x.ptr(), t3, h, 256 * 16, ACT_BIAS)
                        .map_err(|err| err.to_string())?;
                }
            } else {
            if use_sub_v3 {
                self.kernels
                    .subsampling_conv0_conv2_conv3_tfc_b(&self.stream, sc.mel_f32.ptr(), s.conv0_w.ptr(), s.conv0_b.ptr(), s.conv2_w.ptr(), s.conv2_b.ptr(), s.conv3_w.ptr(), s.conv3_b.ptr(), sc.sub_b0.ptr(), n_frames, valid_mel, t1, vt1, t2, vt2, 1)
                    .map_err(|err| err.to_string())?;
            } else {
                self.kernels
                    .subsampling_conv0_conv2_tfc_b(&self.stream, sc.mel_f32.ptr(), s.conv0_w.ptr(), s.conv0_b.ptr(), s.conv2_w.ptr(), s.conv2_b.ptr(), sc.sub_b1.ptr(), n_frames, valid_mel, t1, vt1, t2, vt2, 1)
                    .map_err(|err| err.to_string())?;
                self.kernels
                    .bf16_gemm(&self.stream, sc.sub_b1.ptr(), s.conv3_w.ptr(), s.conv3_b.ptr(), sc.sub_b0.ptr(), t2 * 32, 256, 256, ACT_BIAS_RELU)
                    .map_err(|err| err.to_string())?;
            }
            self.kernels
                .subsampling_conv5_tfc_dw_b(&self.stream, sc.sub_b0.ptr(), s.conv5_w.ptr(), s.conv5_b.ptr(), sc.sub_b2.ptr(), t2, vt2, t3, vt3, 1)
                .map_err(|err| err.to_string())?;
            if (sub_fp8 & 1) != 0 {
                if let Some(ref c6) = s.conv6_mxfp8 {
                    let m6 = t3 * 16;
                    let sm6 = BarkSm120Kernels::encode_tma_map_128(sc.ff_q.ptr(), m6, 256, 64).map_err(|er| er.to_string())?;
                    self.kernels.mxfp8_quant(&self.stream, sc.sub_b2.ptr(), sc.ff_q.ptr(), sc.ff_s.ptr(), m6, 256).map_err(|er| er.to_string())?;
                    self.kernels.mxfp8_tma_bias_relu(&self.stream, 3, &sm6, &c6.tma_128, sc.ff_s.ptr(), c6.s.ptr(), s.conv6_b.ptr(), sc.sub_b1.ptr(), m6, 256, 256).map_err(|er| er.to_string())?;
                } else {
                    self.kernels
                        .bf16_gemm(&self.stream, sc.sub_b2.ptr(), s.conv6_w.ptr(), s.conv6_b.ptr(), sc.sub_b1.ptr(), t3 * 16, 256, 256, ACT_BIAS_RELU)
                        .map_err(|err| err.to_string())?;
                }
            } else {
                self.kernels
                    .bf16_gemm(&self.stream, sc.sub_b2.ptr(), s.conv6_w.ptr(), s.conv6_b.ptr(), sc.sub_b1.ptr(), t3 * 16, 256, 256, ACT_BIAS_RELU)
                    .map_err(|err| err.to_string())?;
            }
            if (sub_fp8 & 2) != 0 {
                if let Some(ref lin) = s.linear_mxfp8 {
                    let sml = BarkSm120Kernels::encode_tma_map_128(sc.ff_q.ptr(), t3, 256 * 16, 64).map_err(|er| er.to_string())?;
                    self.kernels.mxfp8_quant(&self.stream, sc.sub_b1.ptr(), sc.ff_q.ptr(), sc.ff_s.ptr(), t3, 256 * 16).map_err(|er| er.to_string())?;
                    self.kernels.mxfp8_tma_bias(&self.stream, 3, &sml, &lin.tma_128, sc.ff_s.ptr(), lin.s.ptr(), s.linear_b.ptr(), sc.x.ptr(), t3, h, 256 * 16).map_err(|er| er.to_string())?;
                } else {
                    self.kernels
                        .bf16_gemm(&self.stream, sc.sub_b1.ptr(), s.linear_w_tfc.ptr(), s.linear_b.ptr(), sc.x.ptr(), t3, h, 256 * 16, ACT_BIAS)
                        .map_err(|err| err.to_string())?;
                }
            } else {
                self.kernels
                    .bf16_gemm(&self.stream, sc.sub_b1.ptr(), s.linear_w_tfc.ptr(), s.linear_b.ptr(), sc.x.ptr(), t3, h, 256 * 16, ACT_BIAS)
                    .map_err(|err| err.to_string())?;
            }
            }
        } else {
        self.kernels
            .subsampling_conv0_relu(
                &self.stream,
                sc.mel_f32.ptr(),
                s.conv0_w.ptr(),
                s.conv0_b.ptr(),
                sc.sub_b0.ptr(),
                n_frames,
                valid_mel,
                t1,
                vt1,
            )
            .map_err(|err| err.to_string())?;
        self.kernels
            .subsampling_dw_conv(
                &self.stream,
                sc.sub_b0.ptr(),
                s.conv2_w.ptr(),
                s.conv2_b.ptr(),
                sc.sub_b1.ptr(),
                256,
                t1,
                vt1,
                64,
                t2,
                vt2,
                32,
            )
            .map_err(|err| err.to_string())?;
        // Pointwise conv3 on HMMA Tensor Cores: [t2, 256, 32] -> [t2*32, 256] -> GEMM -> [t2, 256, 32]
        // Note: sub_b0 is sized for t1*256*64 (4x larger than sub_b1=t2*256*32!).
        // Use second half of sub_b0 as GEMM output buffer to avoid aliasing.
        let pw3_elems = t2 * 256 * 32;
        let pw3_tmp = sc.sub_b0.ptr() + (pw3_elems * 2) as u64;
        self.kernels
            .tcf_to_tfc(&self.stream, sc.sub_b1.ptr(), sc.sub_b0.ptr(), t2, 256, 32)
            .map_err(|err| err.to_string())?;
        self.kernels
            .bf16_gemm(
                &self.stream,
                sc.sub_b0.ptr(),
                s.conv3_w.ptr(),
                0,
                pw3_tmp,
                t2 * 32,
                256,
                256,
                ACT_NONE,
            )
            .map_err(|err| err.to_string())?;
        self.kernels
            .tfc_to_tcf_bias_relu(
                &self.stream,
                pw3_tmp,
                s.conv3_b.ptr(),
                sc.sub_b0.ptr(),
                t2,
                vt2,
                256,
                32,
            )
            .map_err(|err| err.to_string())?;
        self.kernels
            .subsampling_dw_conv(
                &self.stream,
                sc.sub_b0.ptr(),
                s.conv5_w.ptr(),
                s.conv5_b.ptr(),
                sc.sub_b2.ptr(),
                256,
                t2,
                vt2,
                32,
                t3,
                vt3,
                16,
            )
            .map_err(|err| err.to_string())?;
        // Pointwise conv6 on HMMA Tensor Cores: [t3, 256, 16] -> [t3*16, 256] -> GEMM -> [t3, 256, 16]
        self.kernels
            .tcf_to_tfc(&self.stream, sc.sub_b2.ptr(), sc.sub_b1.ptr(), t3, 256, 16)
            .map_err(|err| err.to_string())?;
        self.kernels
            .bf16_gemm(
                &self.stream,
                sc.sub_b1.ptr(),
                s.conv6_w.ptr(),
                0,
                sc.sub_b2.ptr(),
                t3 * 16,
                256,
                256,
                ACT_NONE,
            )
            .map_err(|err| err.to_string())?;
        self.kernels
            .tfc_to_tcf_bias_relu(
                &self.stream,
                sc.sub_b2.ptr(),
                s.conv6_b.ptr(),
                sc.sub_b0.ptr(),
                t3,
                vt3,
                256,
                16,
            )
            .map_err(|err| err.to_string())?;

        // Subsampling linear: [t3, 4096] -> [t3, 1024] + bias
        self.kernels
            .bf16_gemm(
                &self.stream,
                sc.sub_b0.ptr(),
                s.linear_w.ptr(),
                s.linear_b.ptr(),
                sc.x.ptr(),
                t3,
                h,
                256 * 16,
                ACT_BIAS,
            )
            .map_err(|err| err.to_string())?;
        }

        // Relative positional embedding: [2*t3 - 1, 1024]
        self.kernels
            .rel_pos_embed(&self.stream, self.weights.inv_freq.ptr(), sc.pos_emb.ptr(), t3, h)
            .map_err(|err| err.to_string())?;

        let n_pos = 2 * t3 - 1;
        let t_pad = (t3 + 63) & !63;
        let r_stride = n_pos + 256;
        let scale_log2e = (1.0f32 / (self.config.head_dim() as f32).sqrt()) * std::f32::consts::LOG2_E;
        let fp8_mode = Self::mxfp8_mode();
        let fa_mode = self.effective_fa_mode(1, vt3);
        let use_glu_v2 = Self::glu_v2();
        let use_glu_v3 = Self::glu_v3();
        let use_ln_fuse = Self::ln_fuse();
        let use_m129 = Self::m129_fold();
        let fa4_km = if fa_mode >= 5 {
            Some(BarkSm120Kernels::encode_tma_map_128_nol2(sc.k.ptr(), t3, nh * 256, 32).map_err(|er| er.to_string())?)
        } else if fa_mode >= 2 {
            Some(BarkSm120Kernels::encode_tma_map_128(sc.fa4_k_q.ptr(), nh * t_pad, 128, 64).map_err(|er| er.to_string())?)
        } else { None };
        let fa4_vm = if fa_mode >= 5 {
            Some(BarkSm120Kernels::encode_tma_map_128_nol2(sc.v.ptr(), t3, nh * 256, 32).map_err(|er| er.to_string())?)
        } else if fa_mode >= 2 {
            Some(BarkSm120Kernels::encode_tma_map_128(sc.fa4_v_q.ptr(), nh * t_pad, 128, 64).map_err(|er| er.to_string())?)
        } else { None };
        let fa4_rm = if fa_mode >= 5 {
            Some(BarkSm120Kernels::encode_tma_map_128_nol2(sc.rel_k.ptr(), n_pos, nh * 256, 32).map_err(|er| er.to_string())?)
        } else if fa_mode >= 2 {
            Some(BarkSm120Kernels::encode_tma_map_128(sc.fa4_r_q.ptr(), nh * r_stride, 128, 64).map_err(|er| er.to_string())?)
        } else { None };

        if self.precision == BarkPrecision::Nvfp4 && h == 1024 {
            let m_pad_bt = t3.next_multiple_of(128);
            let m_pad_pos = n_pos.next_multiple_of(128);
            let am1024_nv = BarkSm120Kernels::encode_tma_map_64(sc.nvfp4_act_q.ptr(), t3, h / 2, 128).map_err(|er| er.to_string())?;
            let am4096_nv = BarkSm120Kernels::encode_tma_map_64(sc.nvfp4_ff_q.ptr(), t3, inter / 2, 128).map_err(|er| er.to_string())?;
            let pm1024_nv = BarkSm120Kernels::encode_tma_map_64(sc.nvfp4_pos_q.ptr(), n_pos, h / 2, 128).map_err(|er| er.to_string())?;
            let am1024_mx64 = if self.weights.nvfp4_mode != crate::config::BarkNvfp4Mode::Full {
                Some(BarkSm120Kernels::encode_tma_map_64(sc.act_q.ptr(), t3, h, 128).map_err(|er| er.to_string())?)
            } else { None };
            let pm1024_mx64 = if self.weights.nvfp4_mode != crate::config::BarkNvfp4Mode::Full {
                Some(BarkSm120Kernels::encode_tma_map_64(sc.pos_q.ptr(), n_pos, h, 64).map_err(|er| er.to_string())?)
            } else { None };
            self.run_nvfp4_encoder_layers(
                sc.x.ptr(), sc.norm.ptr(), sc.q.ptr(), sc.k.ptr(), sc.v.ptr(),
                sc.pos_emb.ptr(), sc.rel_k.ptr(), sc.bd_raw.ptr(), sc.conv_u.ptr(),
                sc.nvfp4_act_q.ptr(), sc.nvfp4_act_s.ptr(), sc.nvfp4_act_rs.ptr(),
                sc.nvfp4_ff_q.ptr(), sc.nvfp4_ff_s.ptr(),
                sc.nvfp4_pos_q.ptr(), sc.nvfp4_pos_s.ptr(), sc.nvfp4_pos_rs.ptr(),
                sc.act_q.ptr(), sc.act_s.ptr(), sc.act_s_k64.ptr(),
                sc.ff_q.ptr(), sc.ff_s_k64.ptr(),
                sc.pos_q.ptr(), sc.pos_s.ptr(), sc.pos_s_k64.ptr(),
                sc.sk_part.ptr(), sc.sk_cnt.ptr(),
                &am1024_nv, &am4096_nv, &pm1024_nv,
                am1024_mx64.as_ref(), pm1024_mx64.as_ref(),
                fa4_km.as_ref(), fa4_vm.as_ref(), fa4_rm.as_ref(),
                t3, t3, vt3, n_pos, 1, m_pad_bt, m_pad_pos,
                h, inter, nh, conv_k, eps, scale_log2e, fa_mode, use_ln_fuse,
            )?;
        } else if self.precision == BarkPrecision::Mxfp8 && fp8_mode >= 0 && h == 1024 {
            // R2 Superhuman Fused BK=128 TMA QMMA.SF encoder (+ Bark-100MFU BK=64 1D TMA-SF for m >= 256!).
            let use_bk64 = Self::mxfp8_bk64()
                && fp8_mode == 0
                && t3 >= 256
                && inter.is_multiple_of(256)
                && h.is_multiple_of(128)
                && t3.div_ceil(128) * inter.div_ceil(128) <= 16384;
            let use_fa4_f16 = fa_mode == 6 && use_bk64 && nh * 128 == h;
            let fa_mode_eff = if fa_mode == 6 && !use_fa4_f16 { 5 } else { fa_mode };
            let m_pad_bt = t3.next_multiple_of(128);
            let m_pad_pos = n_pos.next_multiple_of(64);
            let a_sk64 = if use_bk64 { sc.act_s_k64.ptr() } else { 0 };
            let a_s_dst = if use_bk64 { 0 } else { sc.act_s.ptr() };
            let f_s_dst = if use_bk64 { 0 } else { sc.ff_s.ptr() };
            let am1024_128 = BarkSm120Kernels::encode_tma_map_128(sc.act_q.ptr(), t3, h, 128).map_err(|er| er.to_string())?;
            let am1024_64 = BarkSm120Kernels::encode_tma_map_128(sc.act_q.ptr(), t3, h, 64).map_err(|er| er.to_string())?;
            let am4096_128 = BarkSm120Kernels::encode_tma_map_128(sc.ff_q.ptr(), t3, inter, 128).map_err(|er| er.to_string())?;
            let am4096_64 = BarkSm120Kernels::encode_tma_map_128(sc.ff_q.ptr(), t3, inter, 64).map_err(|er| er.to_string())?;
            let am1024_64_128 = if use_bk64 { Some(BarkSm120Kernels::encode_tma_map_64(sc.act_q.ptr(), t3, h, 128).map_err(|er| er.to_string())?) } else { None };
            let am4096_64_128 = if use_bk64 { Some(BarkSm120Kernels::encode_tma_map_64(sc.ff_q.ptr(), t3, inter, 128).map_err(|er| er.to_string())?) } else { None };
            let pm1024_128 = BarkSm120Kernels::encode_tma_map_128(sc.pos_q.ptr(), n_pos, h, 128).map_err(|er| er.to_string())?;
            let pm1024_64 = BarkSm120Kernels::encode_tma_map_128(sc.pos_q.ptr(), n_pos, h, 64).map_err(|er| er.to_string())?;
            let pm1024_64_64 = if use_fa4_f16 { Some(BarkSm120Kernels::encode_tma_map_64(sc.pos_q.ptr(), n_pos, h, 64).map_err(|er| er.to_string())?) } else { None };
            // Quantize pos_emb ONCE outside the 24-layer loop (kills 23 redundant quant launches!).
            if use_fa4_f16 {
                self.kernels
                    .mxfp8_quant_k64(&self.stream, sc.pos_emb.ptr(), sc.pos_q.ptr(), sc.pos_s.ptr(), n_pos, h, sc.pos_s_k64.ptr(), m_pad_pos)
                    .map_err(|er| er.to_string())?;
            } else {
                self.kernels
                    .mxfp8_quant(&self.stream, sc.pos_emb.ptr(), sc.pos_q.ptr(), sc.pos_s.ptr(), n_pos, h)
                    .map_err(|er| er.to_string())?;
            }

            for (li, layer) in self.weights.layers.iter().enumerate() {
                if !use_ln_fuse || li == 0 {
                    self.kernels
                        .layernorm_mxfp8_d1024_k64(&self.stream, sc.x.ptr(), layer.norm_ff1_w.ptr(), layer.norm_ff1_b.ptr(), sc.act_q.ptr(), a_s_dst, t3, eps, a_sk64, m_pad_bt)
                        .map_err(|er| er.to_string())?;
                }
                if use_bk64 {
                    if let (BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_256: ref bm, .. }, BarkLinear::Mxfp8 { s_k64: ref ws2, tma_64_128: ref bm2, .. }) = (&layer.ff1_w1, &layer.ff1_w2) {
                        self.kernels.mxfp8_tma64_silu_q(&self.stream, am1024_64_128.as_ref().unwrap(), bm, sc.act_s_k64.ptr(), ws.ptr(), sc.ff_q.ptr(), f_s_dst, sc.ff_s_k64.ptr(), t3, inter, h).map_err(|er| er.to_string())?;
                        self.kernels.mxfp8_tma64_bf16(&self.stream, true, am4096_64_128.as_ref().unwrap(), bm2, sc.ff_s_k64.ptr(), ws2.ptr(), sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, inter, 0.5).map_err(|er| er.to_string())?;
                    } else { return Err("expected Mxfp8".into()); }
                } else {
                    self.run_mxfp8_tma_silu_q_ex(&layer.ff1_w1, &am1024_128, &am1024_64, sc.act_q.ptr(), sc.act_s.ptr(), sc.ff_q.ptr(), sc.ff_s.ptr(), t3, inter, h, fp8_mode, use_m129)?;
                    self.run_mxfp8_tma_ex(&layer.ff1_w2, &am4096_128, &am4096_64, sc.ff_q.ptr(), sc.ff_s.ptr(), sc.x.ptr(), t3, h, inter, 0.5, fp8_mode, use_m129)?;
                }

                self.kernels
                    .layernorm_mxfp8_d1024_k64(&self.stream, sc.x.ptr(), layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), sc.act_q.ptr(), a_s_dst, t3, eps, a_sk64, m_pad_bt)
                    .map_err(|er| er.to_string())?;
                if let Some(ref qkv) = layer.qkv_mxfp8 {
                    if use_fa4_f16 {
                        self.kernels
                            .mxfp8_tma64_qkv_f16(&self.stream, am1024_64_128.as_ref().unwrap(), &qkv.tma_64_128, sc.act_s_k64.ptr(), qkv.s_k64.ptr(), sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, 3 * h, h)
                            .map_err(|er| er.to_string())?;
                    } else if use_bk64 {
                        self.kernels
                            .mxfp8_tma64_qkv(&self.stream, am1024_64_128.as_ref().unwrap(), &qkv.tma_64_128, sc.act_s_k64.ptr(), qkv.s_k64.ptr(), sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, 3 * h, h)
                            .map_err(|er| er.to_string())?;
                    } else if use_m129 && t3 == 129 && fp8_mode == 0 {
                        self.kernels
                            .mxfp8_tma_m129_qkv(&self.stream, &am1024_128, &qkv.tma_64, sc.act_q.ptr(), sc.act_s.ptr(), qkv.s.ptr(), sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), t3, 3 * h, h)
                            .map_err(|er| er.to_string())?;
                    } else {
                        let pick = Self::pick_tma_variant(t3, 3 * h, h, fp8_mode);
                        let (qp, am, bm) = match pick {
                            4 => (4, &am1024_64, &qkv.tma_64),
                            3 => (3, &am1024_64, &qkv.tma_128),
                            6 => (6, &am1024_128, &qkv.tma_64),
                            _ => (1, &am1024_128, &qkv.tma_128),
                        };
                        self.kernels
                            .mxfp8_tma_qkv(&self.stream, qp, am, bm, sc.act_s.ptr(), qkv.s.ptr(), sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), t3, 3 * h, h)
                            .map_err(|er| er.to_string())?;
                    }
                }
                if use_fa4_f16 {
                    if let BarkLinear::Mxfp8 { q: ref wq, s_k64: ref ws, .. } = layer.rel_k_proj {
                        let bm64 = BarkSm120Kernels::encode_tma_map_64(wq.ptr(), h, h, 64).map_err(|er| er.to_string())?;
                        self.kernels
                            .mxfp8_tma64_64x64_f16(&self.stream, pm1024_64_64.as_ref().unwrap(), &bm64, sc.pos_s_k64.ptr(), ws.ptr(), sc.rel_k.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), n_pos, h, h)
                            .map_err(|er| er.to_string())?;
                    } else { return Err("expected Mxfp8".into()); }
                    self.kernels
                        .rel_fa4_f16(&self.stream, 1, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), layer.bias_u_f16.ptr(), layer.bias_v_f16.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.act_q.ptr(), a_s_dst, a_sk64, m_pad_bt, t3, vt3, nh, scale_log2e, 1)
                        .map_err(|er| er.to_string())?;
                } else {
                self.run_mxfp8_tma(&layer.rel_k_proj, &pm1024_128, &pm1024_64, sc.pos_s.ptr(), sc.rel_k.ptr(), n_pos, h, h, 0.0, fp8_mode)?;
                if fa_mode_eff == 5 {
                    self.kernels
                        .rel_fa4_hmma_tma_b128_k64(&self.stream, true, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, nh, scale_log2e, 1, a_sk64, m_pad_bt)
                        .map_err(|er| er.to_string())?;
                } else if fa_mode_eff >= 2 {
                    self.kernels
                        .fa4_pack_kvr(&self.stream, sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), sc.fa4_k_q.ptr(), sc.fa4_k_s.ptr(), sc.fa4_v_q.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_q.ptr(), sc.fa4_r_s.ptr(), t3, vt3, t_pad, nh, 1)
                        .map_err(|er| er.to_string())?;
                    let use_b16 = fa_mode_eff == 4 || (fa_mode_eff == 2 && vt3 <= 160);
                    if use_b16 {
                        self.kernels
                            .rel_fa4_qmma_b16(&self.stream, true, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), sc.fa4_k_q.ptr(), sc.fa4_k_s.ptr(), sc.fa4_v_q.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_q.ptr(), sc.fa4_r_s.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, t_pad, nh, scale_log2e, 1)
                            .map_err(|er| er.to_string())?;
                    } else {
                        self.kernels
                            .rel_fa4_qmma_tma_b128(&self.stream, true, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.fa4_k_s.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_s.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, t_pad, nh, scale_log2e, 1)
                            .map_err(|er| er.to_string())?;
                    }
                    if use_bk64 {
                        self.kernels.pack_sf_k64(&self.stream, sc.act_s.ptr(), sc.act_s_k64.ptr(), t3, m_pad_bt, h).map_err(|er| er.to_string())?;
                    }
                } else if fa_mode_eff == 1 {
                    self.kernels
                        .rel_flash_attn_fused_bd_mxfp8_k64(&self.stream, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, nh, scale_log2e, 1, a_sk64, m_pad_bt)
                        .map_err(|er| er.to_string())?;
                } else {
                    self.kernels
                        .rel_bd_hmma(&self.stream, sc.q.ptr(), layer.bias_v.ptr(), sc.rel_k.ptr(), sc.bd_raw.ptr(), t3, vt3, nh)
                        .map_err(|er| er.to_string())?;
                    self.kernels
                        .rel_flash_attn(&self.stream, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), layer.bias_u.ptr(), sc.bd_raw.ptr(), sc.norm.ptr(), t3, vt3, nh, scale_log2e)
                        .map_err(|er| er.to_string())?;
                    self.kernels
                        .mxfp8_quant_k64(&self.stream, sc.norm.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, h, a_sk64, m_pad_bt)
                        .map_err(|er| er.to_string())?;
                }
                }
                if use_bk64 {
                    if let BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_128: ref bm, .. } = layer.o_proj {
                        self.kernels.mxfp8_tma64_bf16(&self.stream, true, am1024_64_128.as_ref().unwrap(), bm, sc.act_s_k64.ptr(), ws.ptr(), sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, h, 1.0).map_err(|er| er.to_string())?;
                    } else { return Err("expected Mxfp8".into()); }
                } else {
                    self.run_mxfp8_tma_ex(&layer.o_proj, &am1024_128, &am1024_64, sc.act_q.ptr(), sc.act_s.ptr(), sc.x.ptr(), t3, h, h, 1.0, fp8_mode, use_m129)?;
                }

                self.kernels
                    .layernorm_mxfp8_d1024_k64(&self.stream, sc.x.ptr(), layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), sc.act_q.ptr(), a_s_dst, t3, eps, a_sk64, m_pad_bt)
                    .map_err(|er| er.to_string())?;
                if use_glu_v3 == 2 {
                    let (ws, t64) = match &layer.conv_pw1 {
                        BarkLinear::Mxfp8 { s, tma_64, .. } => (s.ptr(), tma_64),
                        BarkLinear::Mxfp8Slice { s_ptr, tma_64, .. } => (*s_ptr, tma_64),
                        _ => return Err("expected Mxfp8 linear".into()),
                    };
                    self.kernels
                        .mxfp8_tma_128x64_glu(&self.stream, &am1024_128, t64, sc.act_s.ptr(), ws, sc.conv_u.ptr(), t3, h, h)
                        .map_err(|er| er.to_string())?;
                } else if use_bk64 {
                    if let BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_128: ref bm, .. } = layer.conv_pw1 {
                        self.kernels.mxfp8_tma64_bf16(&self.stream, false, am1024_64_128.as_ref().unwrap(), bm, sc.act_s_k64.ptr(), ws.ptr(), sc.conv_u.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, 2 * h, h, 0.0).map_err(|er| er.to_string())?;
                    } else { return Err("expected Mxfp8".into()); }
                } else {
                    self.run_mxfp8_tma_ex(&layer.conv_pw1, &am1024_128, &am1024_64, sc.act_q.ptr(), sc.act_s.ptr(), sc.conv_u.ptr(), t3, 2 * h, h, 0.0, fp8_mode, use_m129)?;
                }
                if use_glu_v3 == 1 && conv_k == 9 && h.is_multiple_of(128) {
                    self.kernels
                        .glu_fast_128x64_mxfp8(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.act_q.ptr(), a_s_dst, a_sk64, t3, vt3, h, 1, m_pad_bt)
                        .map_err(|er| er.to_string())?;
                } else if use_glu_v3 > 0 {
                    self.kernels
                        .glu_conv_dw_bn_silu_fused_v3_k64(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, h, conv_k, 1, 1, use_glu_v3 == 2, a_sk64, m_pad_bt)
                        .map_err(|er| er.to_string())?;
                } else if use_glu_v2 {
                    self.kernels
                        .glu_conv_dw_bn_silu_fused_v2(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, h, conv_k, 1)
                        .map_err(|er| er.to_string())?;
                    if use_bk64 {
                        self.kernels.pack_sf_k64(&self.stream, sc.act_s.ptr(), sc.act_s_k64.ptr(), t3, m_pad_bt, h).map_err(|er| er.to_string())?;
                    }
                } else {
                    self.kernels
                        .glu_conv_dw_bn_silu_fused(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, vt3, h, conv_k, 1)
                        .map_err(|er| er.to_string())?;
                    if use_bk64 {
                        self.kernels.pack_sf_k64(&self.stream, sc.act_s.ptr(), sc.act_s_k64.ptr(), t3, m_pad_bt, h).map_err(|er| er.to_string())?;
                    }
                }
                if use_bk64 {
                    if let BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_128: ref bm, .. } = layer.conv_pw2 {
                        self.kernels.mxfp8_tma64_bf16(&self.stream, true, am1024_64_128.as_ref().unwrap(), bm, sc.act_s_k64.ptr(), ws.ptr(), sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, h, 1.0).map_err(|er| er.to_string())?;
                    } else { return Err("expected Mxfp8".into()); }
                } else {
                    self.run_mxfp8_tma_ex(&layer.conv_pw2, &am1024_128, &am1024_64, sc.act_q.ptr(), sc.act_s.ptr(), sc.x.ptr(), t3, h, h, 1.0, fp8_mode, use_m129)?;
                }

                self.kernels
                    .layernorm_mxfp8_d1024_k64(&self.stream, sc.x.ptr(), layer.norm_ff2_w.ptr(), layer.norm_ff2_b.ptr(), sc.act_q.ptr(), a_s_dst, t3, eps, a_sk64, m_pad_bt)
                    .map_err(|er| er.to_string())?;
                if use_bk64 {
                    if let (BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_256: ref bm, .. }, BarkLinear::Mxfp8 { s_k64: ref ws2, tma_64_128: ref bm2, .. }) = (&layer.ff2_w1, &layer.ff2_w2) {
                        self.kernels.mxfp8_tma64_silu_q(&self.stream, am1024_64_128.as_ref().unwrap(), bm, sc.act_s_k64.ptr(), ws.ptr(), sc.ff_q.ptr(), f_s_dst, sc.ff_s_k64.ptr(), t3, inter, h).map_err(|er| er.to_string())?;
                        self.kernels.mxfp8_tma64_bf16(&self.stream, true, am4096_64_128.as_ref().unwrap(), bm2, sc.ff_s_k64.ptr(), ws2.ptr(), sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, inter, 0.5).map_err(|er| er.to_string())?;
                    } else { return Err("expected Mxfp8".into()); }
                } else {
                    self.run_mxfp8_tma_silu_q_ex(&layer.ff2_w1, &am1024_128, &am1024_64, sc.act_q.ptr(), sc.act_s.ptr(), sc.ff_q.ptr(), sc.ff_s.ptr(), t3, inter, h, fp8_mode, use_m129)?;
                    self.run_mxfp8_tma_ex(&layer.ff2_w2, &am4096_128, &am4096_64, sc.ff_q.ptr(), sc.ff_s.ptr(), sc.x.ptr(), t3, h, inter, 0.5, fp8_mode, use_m129)?;
                }
                if use_ln_fuse && li + 1 < self.weights.layers.len() {
                    let nxt = &self.weights.layers[li + 1];
                    self.kernels
                        .layernorm_out_ff1_mxfp8_d1024_k64(&self.stream, sc.x.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), nxt.norm_ff1_w.ptr(), nxt.norm_ff1_b.ptr(), sc.act_q.ptr(), a_s_dst, t3, eps, a_sk64, m_pad_bt)
                        .map_err(|er| er.to_string())?;
                } else {
                    self.kernels
                        .layernorm_bf16_d1024_inplace(&self.stream, sc.x.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), t3, eps)
                        .map_err(|er| er.to_string())?;
                }
            }
        } else {
        let is_l2_f16 = self.format == BarkFormat::BarkLevelsPlus
            && self.precision == BarkPrecision::Native
            && Self::levels2_mode() >= 0;
        let l2_mode = Self::levels2_mode().max(0);
        let l2_fuse = is_l2_f16 && use_ln_fuse && h == 1024;
        let use_l2_tma = l2_fuse
            && Self::l2_tma()
            && l2_mode == 0
            && t3 >= 256
            && h.is_multiple_of(256)
            && inter.is_multiple_of(256)
            && t3.div_ceil(128) * inter.div_ceil(128) <= 16384;
        let l2_amap = if use_l2_tma { Some(BarkSm120Kernels::encode_tma_map_128_nol2(sc.l2_a_f16.ptr(), t3, h * 2, 128).map_err(|err| err.to_string())?) } else { None };
        let l2_fmap = if use_l2_tma { Some(BarkSm120Kernels::encode_tma_map_128_nol2(sc.ff_h.ptr(), t3, inter * 2, 128).map_err(|err| err.to_string())?) } else { None };
        let use_l2_fa4_f16 = fa_mode == 6 && use_l2_tma && nh * 128 == h;
        let l2_pmap = if use_l2_fa4_f16 { Some(BarkSm120Kernels::encode_tma_map_128_nol2(sc.l2_pos_f16.ptr(), n_pos, h * 2, 128).map_err(|err| err.to_string())?) } else { None };
        if is_l2_f16 {
            self.kernels
                .bf16_to_fp16(&self.stream, sc.pos_emb.ptr(), sc.l2_pos_f16.ptr(), n_pos * h)
                .map_err(|err| err.to_string())?;
        }
        if l2_fuse {
            let l0 = &self.weights.layers[0];
            self.kernels
                .layernorm_bf16_fp16_d1024(&self.stream, sc.x.ptr(), l0.norm_ff1_w.ptr(), l0.norm_ff1_b.ptr(), sc.l2_a_f16.ptr(), t3, eps)
                .map_err(|err| err.to_string())?;
        }
        for (li, layer) in self.weights.layers.iter().enumerate() {
            if use_l2_tma {
                let amap = l2_amap.as_ref().unwrap();
                let fmap = l2_fmap.as_ref().unwrap();
                let get_l2 = |lin: &BarkLinear| -> Result<(u64, u64, usize), String> {
                    if let BarkLinear::Levels2 { w_k64: Some(ref wk), ref lut_prmt4, lut_stride_u4, .. } = lin {
                        Ok((wk.ptr(), lut_prmt4.ptr(), *lut_stride_u4))
                    } else { Err("expected Levels2 w_k64".into()) }
                };
                let (w, lp, ls) = get_l2(&layer.ff1_w1)?;
                self.kernels.levels2_tma_silu16(&self.stream, amap, w, lp, ls, sc.ff_h.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, inter, h).map_err(|err| err.to_string())?;
                let (w, lp, ls) = get_l2(&layer.ff1_w2)?;
                self.kernels.levels2_tma_bf16(&self.stream, true, fmap, w, lp, ls, sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, inter, 0.5).map_err(|err| err.to_string())?;
                self.kernels.layernorm_bf16_fp16_d1024(&self.stream, sc.x.ptr(), layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), sc.l2_a_f16.ptr(), t3, eps).map_err(|err| err.to_string())?;
                if let Some(ref ql2) = layer.qkv_l2 {
                    if use_l2_fa4_f16 {
                        self.kernels.levels2_tma_qkv_f16(&self.stream, amap, ql2.w_k64.ptr(), ql2.lut_prmt4.ptr(), ql2.lut_stride_u4, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, 3 * h, h).map_err(|err| err.to_string())?;
                    } else {
                        self.kernels.levels2_tma_qkv(&self.stream, amap, ql2.w_k64.ptr(), ql2.lut_prmt4.ptr(), ql2.lut_stride_u4, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, 3 * h, h).map_err(|err| err.to_string())?;
                    }
                } else {
                    for (lin, dst) in [(&layer.q_proj, sc.q.ptr()), (&layer.k_proj, sc.k.ptr()), (&layer.v_proj, sc.v.ptr())] {
                        let (w, lp, ls) = get_l2(lin)?;
                        self.kernels.levels2_tma_bf16(&self.stream, true, amap, w, lp, ls, dst, sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, h, 0.0).map_err(|err| err.to_string())?;
                    }
                }
                if use_l2_fa4_f16 {
                    let (w, lp, ls) = get_l2(&layer.rel_k_proj)?;
                    self.kernels.levels2_tma_f16(&self.stream, l2_pmap.as_ref().unwrap(), w, lp, ls, sc.rel_k.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), n_pos, h, h).map_err(|err| err.to_string())?;
                    self.kernels.rel_fa4_f16(&self.stream, 2, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), layer.bias_u_f16.ptr(), layer.bias_v_f16.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.l2_a_f16.ptr(), 0, 0, 0, t3, vt3, nh, scale_log2e, 1).map_err(|err| err.to_string())?;
                } else {
                if let BarkLinear::Levels2 { ref packed, ref lut_prmt4, lut_stride_u4, .. } = layer.rel_k_proj {
                    self.kernels.levels2_prmt_gemm(&self.stream, l2_mode, sc.l2_pos_f16.ptr(), packed.ptr(), lut_prmt4.ptr(), lut_stride_u4, sc.rel_k.ptr(), n_pos, h, h, ACT_NONE).map_err(|err| err.to_string())?;
                }
                if fa_mode == 5 {
                    self.kernels.rel_fa4_hmma_tma_b128(&self.stream, false, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.norm.ptr(), 0, t3, vt3, nh, scale_log2e, 1).map_err(|er| er.to_string())?;
                } else if fa_mode >= 2 {
                    self.kernels.fa4_pack_kvr(&self.stream, sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), sc.fa4_k_q.ptr(), sc.fa4_k_s.ptr(), sc.fa4_v_q.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_q.ptr(), sc.fa4_r_s.ptr(), t3, vt3, t_pad, nh, 1).map_err(|er| er.to_string())?;
                    let use_b16 = fa_mode == 4 || (fa_mode == 2 && vt3 <= 160);
                    if use_b16 {
                        self.kernels.rel_fa4_qmma_b16(&self.stream, false, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), sc.fa4_k_q.ptr(), sc.fa4_k_s.ptr(), sc.fa4_v_q.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_q.ptr(), sc.fa4_r_s.ptr(), sc.norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, 1).map_err(|er| er.to_string())?;
                    } else {
                        self.kernels.rel_fa4_qmma_tma_b128(&self.stream, false, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.fa4_k_s.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_s.ptr(), sc.norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, 1).map_err(|er| er.to_string())?;
                    }
                } else if fa_mode == 1 {
                    self.kernels.rel_flash_attn_fused_bd_bf16(&self.stream, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), sc.norm.ptr(), t3, vt3, nh, scale_log2e, 1).map_err(|err| err.to_string())?;
                } else {
                    self.kernels.rel_bd_hmma(&self.stream, sc.q.ptr(), layer.bias_v.ptr(), sc.rel_k.ptr(), sc.bd_raw.ptr(), t3, vt3, nh).map_err(|err| err.to_string())?;
                    self.kernels.rel_flash_attn(&self.stream, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), layer.bias_u.ptr(), sc.bd_raw.ptr(), sc.norm.ptr(), t3, vt3, nh, scale_log2e).map_err(|err| err.to_string())?;
                }
                self.kernels.bf16_to_fp16(&self.stream, sc.norm.ptr(), sc.l2_a_f16.ptr(), t3 * h).map_err(|err| err.to_string())?;
                }
                let (w, lp, ls) = get_l2(&layer.o_proj)?;
                self.kernels.levels2_tma_bf16(&self.stream, true, amap, w, lp, ls, sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, h, 1.0).map_err(|err| err.to_string())?;
                self.kernels.layernorm_bf16_fp16_d1024(&self.stream, sc.x.ptr(), layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), sc.l2_a_f16.ptr(), t3, eps).map_err(|err| err.to_string())?;
                let (w, lp, ls) = get_l2(&layer.conv_pw1)?;
                self.kernels.levels2_tma_bf16(&self.stream, false, amap, w, lp, ls, sc.conv_u.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, 2 * h, h, 0.0).map_err(|err| err.to_string())?;
                if conv_k == 9 && h.is_multiple_of(128) {
                    self.kernels.glu_fast_128x64_f16(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.l2_a_f16.ptr(), t3, vt3, h, 1).map_err(|err| err.to_string())?;
                } else {
                    self.kernels.glu_conv_dw_bn_silu_fused_v3(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.l2_a_f16.ptr(), 0, t3, vt3, h, conv_k, 1, 2, false).map_err(|err| err.to_string())?;
                }
                let (w, lp, ls) = get_l2(&layer.conv_pw2)?;
                self.kernels.levels2_tma_bf16(&self.stream, true, amap, w, lp, ls, sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, h, 1.0).map_err(|err| err.to_string())?;
                self.kernels.layernorm_bf16_fp16_d1024(&self.stream, sc.x.ptr(), layer.norm_ff2_w.ptr(), layer.norm_ff2_b.ptr(), sc.l2_a_f16.ptr(), t3, eps).map_err(|err| err.to_string())?;
                let (w, lp, ls) = get_l2(&layer.ff2_w1)?;
                self.kernels.levels2_tma_silu16(&self.stream, amap, w, lp, ls, sc.ff_h.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, inter, h).map_err(|err| err.to_string())?;
                let (w, lp, ls) = get_l2(&layer.ff2_w2)?;
                self.kernels.levels2_tma_bf16(&self.stream, true, fmap, w, lp, ls, sc.x.ptr(), sc.sk_part.ptr(), sc.sk_cnt.ptr(), t3, h, inter, 0.5).map_err(|err| err.to_string())?;
                if li + 1 < self.weights.layers.len() {
                    let nxt = &self.weights.layers[li + 1];
                    self.kernels.resid_ln_out_ff1_fp16_d1024(&self.stream, sc.x.ptr(), 0, layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), nxt.norm_ff1_w.ptr(), nxt.norm_ff1_b.ptr(), sc.l2_a_f16.ptr(), t3, 0.0, eps).map_err(|err| err.to_string())?;
                } else {
                    self.kernels.layernorm_bf16_d1024_inplace(&self.stream, sc.x.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), t3, eps).map_err(|err| err.to_string())?;
                }
                continue;
            }
            if l2_fuse {
                let run_l2 = |lin: &BarkLinear, a_f16: u64, c: u64, m: usize, n: usize, k: usize, act: i32| -> Result<(), String> {
                    if let BarkLinear::Levels2 { ref packed, ref lut_prmt4, lut_stride_u4, .. } = lin {
                        self.kernels.levels2_prmt_gemm(&self.stream, l2_mode, a_f16, packed.ptr(), lut_prmt4.ptr(), *lut_stride_u4, c, m, n, k, act).map_err(|err| err.to_string())
                    } else {
                        Err("expected Levels2 linear".into())
                    }
                };
                run_l2(&layer.ff1_w1, sc.l2_a_f16.ptr(), sc.ff_h.ptr(), t3, inter, h, ACT_SILU_FP16)?;
                run_l2(&layer.ff1_w2, sc.ff_h.ptr(), sc.tmp_d.ptr(), t3, h, inter, ACT_NONE)?;
                self.kernels.residual_scale_layernorm_fp16_d1024(&self.stream, sc.x.ptr(), sc.tmp_d.ptr(), layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), sc.l2_a_f16.ptr(), t3, 0.5, eps).map_err(|err| err.to_string())?;
                run_l2(&layer.q_proj, sc.l2_a_f16.ptr(), sc.q.ptr(), t3, h, h, ACT_NONE)?;
                run_l2(&layer.k_proj, sc.l2_a_f16.ptr(), sc.k.ptr(), t3, h, h, ACT_NONE)?;
                run_l2(&layer.v_proj, sc.l2_a_f16.ptr(), sc.v.ptr(), t3, h, h, ACT_NONE)?;
                run_l2(&layer.rel_k_proj, sc.l2_pos_f16.ptr(), sc.rel_k.ptr(), n_pos, h, h, ACT_NONE)?;
                if fa_mode == 5 {
                    self.kernels.rel_fa4_hmma_tma_b128(&self.stream, false, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.norm.ptr(), 0, t3, vt3, nh, scale_log2e, 1).map_err(|er| er.to_string())?;
                } else if fa_mode >= 2 {
                    self.kernels.fa4_pack_kvr(&self.stream, sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), sc.fa4_k_q.ptr(), sc.fa4_k_s.ptr(), sc.fa4_v_q.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_q.ptr(), sc.fa4_r_s.ptr(), t3, vt3, t_pad, nh, 1).map_err(|er| er.to_string())?;
                    let use_b16 = fa_mode == 4 || (fa_mode == 2 && vt3 <= 160);
                    if use_b16 {
                        self.kernels.rel_fa4_qmma_b16(&self.stream, false, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), sc.fa4_k_q.ptr(), sc.fa4_k_s.ptr(), sc.fa4_v_q.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_q.ptr(), sc.fa4_r_s.ptr(), sc.norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, 1).map_err(|er| er.to_string())?;
                    } else {
                        self.kernels.rel_fa4_qmma_tma_b128(&self.stream, false, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.fa4_k_s.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_s.ptr(), sc.norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, 1).map_err(|er| er.to_string())?;
                    }
                } else if fa_mode == 1 {
                    self.kernels.rel_flash_attn_fused_bd_bf16(&self.stream, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), sc.norm.ptr(), t3, vt3, nh, scale_log2e, 1).map_err(|err| err.to_string())?;
                } else {
                    self.kernels.rel_bd_hmma(&self.stream, sc.q.ptr(), layer.bias_v.ptr(), sc.rel_k.ptr(), sc.bd_raw.ptr(), t3, vt3, nh).map_err(|err| err.to_string())?;
                    self.kernels.rel_flash_attn(&self.stream, sc.q.ptr(), sc.k.ptr(), sc.v.ptr(), layer.bias_u.ptr(), sc.bd_raw.ptr(), sc.norm.ptr(), t3, vt3, nh, scale_log2e).map_err(|err| err.to_string())?;
                }
                self.kernels.bf16_to_fp16(&self.stream, sc.norm.ptr(), sc.l2_a_f16.ptr(), t3 * h).map_err(|err| err.to_string())?;
                run_l2(&layer.o_proj, sc.l2_a_f16.ptr(), sc.tmp_d.ptr(), t3, h, h, ACT_NONE)?;
                self.kernels.residual_scale_layernorm_fp16_d1024(&self.stream, sc.x.ptr(), sc.tmp_d.ptr(), layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), sc.l2_a_f16.ptr(), t3, 1.0, eps).map_err(|err| err.to_string())?;
                run_l2(&layer.conv_pw1, sc.l2_a_f16.ptr(), sc.conv_u.ptr(), t3, 2 * h, h, ACT_NONE)?;
                self.kernels.glu_conv_dw_bn_silu_fused_v3(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.l2_a_f16.ptr(), 0, t3, vt3, h, conv_k, 1, 2, false).map_err(|err| err.to_string())?;
                run_l2(&layer.conv_pw2, sc.l2_a_f16.ptr(), sc.tmp_d.ptr(), t3, h, h, ACT_NONE)?;
                self.kernels.residual_scale_layernorm_fp16_d1024(&self.stream, sc.x.ptr(), sc.tmp_d.ptr(), layer.norm_ff2_w.ptr(), layer.norm_ff2_b.ptr(), sc.l2_a_f16.ptr(), t3, 1.0, eps).map_err(|err| err.to_string())?;
                run_l2(&layer.ff2_w1, sc.l2_a_f16.ptr(), sc.ff_h.ptr(), t3, inter, h, ACT_SILU_FP16)?;
                run_l2(&layer.ff2_w2, sc.ff_h.ptr(), sc.tmp_d.ptr(), t3, h, inter, ACT_NONE)?;
                if li + 1 < self.weights.layers.len() {
                    let nxt = &self.weights.layers[li + 1];
                    self.kernels.resid_ln_out_ff1_fp16_d1024(&self.stream, sc.x.ptr(), sc.tmp_d.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), nxt.norm_ff1_w.ptr(), nxt.norm_ff1_b.ptr(), sc.l2_a_f16.ptr(), t3, 0.5, eps).map_err(|err| err.to_string())?;
                } else {
                    self.kernels.residual_scale_layernorm(&self.stream, sc.x.ptr(), sc.tmp_d.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), sc.x.ptr(), t3, h, 0.5, eps).map_err(|err| err.to_string())?;
                }
                continue;
            }
            // 1) FFN1 (0.5 residual): norm_ff1 -> W1+SiLU -> W2
            self.kernels
                .layernorm(
                    &self.stream,
                    sc.x.ptr(),
                    layer.norm_ff1_w.ptr(),
                    layer.norm_ff1_b.ptr(),
                    sc.norm.ptr(),
                    t3,
                    h,
                    eps,
                )
                .map_err(|err| err.to_string())?;
            self.run_linear(&layer.ff1_w1, sc.norm.ptr(), sc.ff_h.ptr(), t3, inter, h, ACT_SILU)?;
            self.run_linear(&layer.ff1_w2, sc.ff_h.ptr(), sc.tmp_d.ptr(), t3, h, inter, ACT_NONE)?;

            // Fused x += 0.5 * ff1; norm = LN_att(x) (discards dead tmp_d from L2!)
            self.kernels
                .residual_scale_layernorm(
                    &self.stream,
                    sc.x.ptr(),
                    sc.tmp_d.ptr(),
                    layer.norm_att_w.ptr(),
                    layer.norm_att_b.ptr(),
                    sc.norm.ptr(),
                    t3,
                    h,
                    0.5,
                    eps,
                )
                .map_err(|err| err.to_string())?;

            // 2) Relative Multi-Head Self-Attention (quantize/convert `norm` ONCE for Q, K, V!)
            if self.precision == BarkPrecision::Mxfp8 {
                self.kernels
                    .mxfp8_quant(
                        &self.stream,
                        sc.norm.ptr(),
                        sc.act_q.ptr(),
                        sc.act_s.ptr(),
                        t3,
                        h,
                    )
                    .map_err(|err| err.to_string())?;
            } else if is_l2_f16 {
                self.kernels
                    .bf16_to_fp16(&self.stream, sc.norm.ptr(), sc.l2_a_f16.ptr(), t3 * h)
                    .map_err(|err| err.to_string())?;
            }
            self.run_linear_prequant(&layer.q_proj, sc.norm.ptr(), sc.q.ptr(), t3, h, h, ACT_NONE)?;
            self.run_linear_prequant(&layer.k_proj, sc.norm.ptr(), sc.k.ptr(), t3, h, h, ACT_NONE)?;
            self.run_linear_prequant(&layer.v_proj, sc.norm.ptr(), sc.v.ptr(), t3, h, h, ACT_NONE)?;
            if is_l2_f16 {
                if let BarkLinear::Levels2 { ref packed, ref lut_prmt4, lut_stride_u4, .. } = layer.rel_k_proj {
                    self.kernels
                        .levels2_prmt_gemm(&self.stream, Self::levels2_mode().max(0), sc.l2_pos_f16.ptr(), packed.ptr(), lut_prmt4.ptr(), lut_stride_u4, sc.rel_k.ptr(), n_pos, h, h, ACT_NONE)
                        .map_err(|err| err.to_string())?;
                } else {
                    self.run_linear(&layer.rel_k_proj, sc.pos_emb.ptr(), sc.rel_k.ptr(), n_pos, h, h, ACT_NONE)?;
                }
            } else {
                self.run_linear(&layer.rel_k_proj, sc.pos_emb.ptr(), sc.rel_k.ptr(), n_pos, h, h, ACT_NONE)?;
            }

            if fa_mode == 5 {
                self.kernels
                    .rel_fa4_hmma_tma_b128(&self.stream, false, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.norm.ptr(), 0, t3, vt3, nh, scale_log2e, 1)
                    .map_err(|er| er.to_string())?;
            } else if fa_mode >= 2 {
                self.kernels
                    .fa4_pack_kvr(&self.stream, sc.k.ptr(), sc.v.ptr(), sc.rel_k.ptr(), sc.fa4_k_q.ptr(), sc.fa4_k_s.ptr(), sc.fa4_v_q.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_q.ptr(), sc.fa4_r_s.ptr(), t3, vt3, t_pad, nh, 1)
                    .map_err(|er| er.to_string())?;
                let use_b16 = fa_mode == 4 || (fa_mode == 2 && vt3 <= 160);
                if use_b16 {
                    self.kernels
                        .rel_fa4_qmma_b16(&self.stream, false, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), sc.fa4_k_q.ptr(), sc.fa4_k_s.ptr(), sc.fa4_v_q.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_q.ptr(), sc.fa4_r_s.ptr(), sc.norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, 1)
                        .map_err(|er| er.to_string())?;
                } else {
                    self.kernels
                        .rel_fa4_qmma_tma_b128(&self.stream, false, sc.q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), sc.fa4_k_s.ptr(), sc.fa4_v_lv.ptr(), sc.fa4_v_iv.ptr(), sc.fa4_r_s.ptr(), sc.norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, 1)
                        .map_err(|er| er.to_string())?;
                }
            } else if fa_mode == 1 {
                self.kernels
                    .rel_flash_attn_fused_bd_bf16(
                        &self.stream,
                        sc.q.ptr(),
                        sc.k.ptr(),
                        sc.v.ptr(),
                        sc.rel_k.ptr(),
                        layer.bias_u.ptr(),
                        layer.bias_v.ptr(),
                        sc.norm.ptr(),
                        t3,
                        vt3,
                        nh,
                        scale_log2e,
                        1,
                    )
                    .map_err(|err| err.to_string())?;
            } else {
                self.kernels
                    .rel_bd_hmma(
                        &self.stream,
                        sc.q.ptr(),
                        layer.bias_v.ptr(),
                        sc.rel_k.ptr(),
                        sc.bd_raw.ptr(),
                        t3,
                        vt3,
                        nh,
                    )
                    .map_err(|err| err.to_string())?;
                self.kernels
                    .rel_flash_attn(
                        &self.stream,
                        sc.q.ptr(),
                        sc.k.ptr(),
                        sc.v.ptr(),
                        layer.bias_u.ptr(),
                        sc.bd_raw.ptr(),
                        sc.norm.ptr(),
                        t3,
                        vt3,
                        nh,
                        scale_log2e,
                    )
                    .map_err(|err| err.to_string())?;
            }
            if fp8_mode == -3 && self.precision == BarkPrecision::Mxfp8 && h == 1024 {
                // tma_nofuse: run non-fused BF16 LN/SiLU/GLU + TMA GEMM to isolate mode=0 vs mode=old parity!
                let am1024_128 = BarkSm120Kernels::encode_tma_map_128(sc.act_q.ptr(), t3, h, 128).map_err(|er| er.to_string())?;
                let am1024_64 = BarkSm120Kernels::encode_tma_map_128(sc.act_q.ptr(), t3, h, 64).map_err(|er| er.to_string())?;
                self.kernels
                    .mxfp8_quant(&self.stream, sc.norm.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, h)
                    .map_err(|er| er.to_string())?;
                self.run_mxfp8_tma(&layer.o_proj, &am1024_128, &am1024_64, sc.act_s.ptr(), sc.tmp_d.ptr(), t3, h, h, 0.0, 0)?;
            } else {
                self.run_linear(&layer.o_proj, sc.norm.ptr(), sc.tmp_d.ptr(), t3, h, h, ACT_NONE)?;
            }

            // Fused x += attn; norm = LN_conv(x)
            self.kernels
                .residual_scale_layernorm(
                    &self.stream,
                    sc.x.ptr(),
                    sc.tmp_d.ptr(),
                    layer.norm_conv_w.ptr(),
                    layer.norm_conv_b.ptr(),
                    sc.norm.ptr(),
                    t3,
                    h,
                    1.0,
                    eps,
                )
                .map_err(|err| err.to_string())?;

            // 3) Convolution Module: pw1 -> fused GLU+dw_conv+BN+SiLU -> pw2
            self.run_linear(&layer.conv_pw1, sc.norm.ptr(), sc.conv_u.ptr(), t3, 2 * h, h, ACT_NONE)?;
            if use_glu_v3 > 0 {
                self.kernels
                    .glu_conv_dw_bn_silu_fused_v3(&self.stream, sc.conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), sc.norm.ptr(), 0, t3, vt3, h, conv_k, 1, 0, false)
                    .map_err(|err| err.to_string())?;
            } else if use_glu_v2 {
                self.kernels
                    .glu_conv_dw_bn_silu_fused_v2(
                        &self.stream,
                        sc.conv_u.ptr(),
                        layer.conv_dw.ptr(),
                        layer.bn_scale.ptr(),
                        layer.bn_bias.ptr(),
                        sc.norm.ptr(),
                        0,
                        t3,
                        vt3,
                        h,
                        conv_k,
                        1,
                    )
                    .map_err(|err| err.to_string())?;
            } else {
                self.kernels
                    .glu_conv_dw_bn_silu_fused(
                        &self.stream,
                        sc.conv_u.ptr(),
                        layer.conv_dw.ptr(),
                        layer.bn_scale.ptr(),
                        layer.bn_bias.ptr(),
                        sc.norm.ptr(),
                        0,
                        t3,
                        vt3,
                        h,
                        conv_k,
                        1,
                    )
                    .map_err(|err| err.to_string())?;
            }
            self.run_linear(&layer.conv_pw2, sc.norm.ptr(), sc.tmp_d.ptr(), t3, h, h, ACT_NONE)?;

            // Fused x += conv; norm = LN_ff2(x)
            self.kernels
                .residual_scale_layernorm(
                    &self.stream,
                    sc.x.ptr(),
                    sc.tmp_d.ptr(),
                    layer.norm_ff2_w.ptr(),
                    layer.norm_ff2_b.ptr(),
                    sc.norm.ptr(),
                    t3,
                    h,
                    1.0,
                    eps,
                )
                .map_err(|err| err.to_string())?;

            // 4) FFN2 (0.5 residual) + norm_out
            self.run_linear(&layer.ff2_w1, sc.norm.ptr(), sc.ff_h.ptr(), t3, inter, h, ACT_SILU)?;
            self.run_linear(&layer.ff2_w2, sc.ff_h.ptr(), sc.tmp_d.ptr(), t3, h, inter, ACT_NONE)?;
            self.kernels
                .residual_scale_layernorm(
                    &self.stream,
                    sc.x.ptr(),
                    sc.tmp_d.ptr(),
                    layer.norm_out_w.ptr(),
                    layer.norm_out_b.ptr(),
                    sc.x.ptr(),
                    t3,
                    h,
                    0.5,
                    eps,
                )
                .map_err(|err| err.to_string())?;
        }
        }

        // Encoder projector: [t3, 1024] -> [t3, 640] + bias
        if (sub_fp8 & 4) != 0 {
            if let Some(ref ep) = self.weights.decoder.enc_proj_mxfp8 {
                let am = BarkSm120Kernels::encode_tma_map_128(sc.act_q.ptr(), t3, h, 64).map_err(|err| err.to_string())?;
                self.kernels.mxfp8_quant(&self.stream, sc.x.ptr(), sc.act_q.ptr(), sc.act_s.ptr(), t3, h).map_err(|err| err.to_string())?;
                self.kernels.mxfp8_tma_bias(&self.stream, 3, &am, &ep.tma_128, sc.act_s.ptr(), ep.s.ptr(), self.weights.decoder.enc_proj_b.ptr(), sc.enc_proj.ptr(), t3, hd, h).map_err(|err| err.to_string())?;
                return Ok(vt3);
            }
        }
        self.kernels
            .bf16_gemm(
                &self.stream,
                sc.x.ptr(),
                self.weights.decoder.enc_proj_w.ptr(),
                self.weights.decoder.enc_proj_b.ptr(),
                sc.enc_proj.ptr(),
                t3,
                hd,
                h,
                ACT_BIAS,
            )
            .map_err(|err| err.to_string())?;
        Ok(vt3)
    }

    fn launch_tdt_decode_ptr(&self, ep_ptr: u64, vt3: usize, max_out: usize) -> Result<(), String> {
        let d = &self.weights.decoder;
        let dec_env = std::env::var("BARK_DEC_MODE").unwrap_or_default();
        let use_bf16_joint = dec_env == "i8_bf16joint";
        if dec_env != "bf16" {
            if let Some(ref i8) = d.i8 {
                if use_bf16_joint {
                    return self
                        .kernels
                        .tdt_greedy_decode_i8_bf16joint(
                            &self.stream,
                            ep_ptr,
                            vt3,
                            self.config.decoder_hidden_size,
                            self.config.vocab_size,
                            self.config.blank_token_id,
                            &self.config.durations,
                            self.config.max_symbols_per_step,
                            max_out,
                            i8.ptrs_dev.ptr(),
                            d.joint_w.ptr(),
                            self.scratch.tdt_ws.ptr(),
                            self.scratch.tdt_tokens.ptr(),
                            self.scratch.tdt_frames.ptr(),
                            self.scratch.tdt_durs.ptr(),
                            self.scratch.tdt_count.ptr(),
                            self.kernels.max_tdt_ctas,
                        )
                        .map_err(|e| e.to_string());
                }
                return self
                    .kernels
                    .tdt_greedy_decode_i8_dp4a(
                        &self.stream,
                        ep_ptr,
                        vt3,
                        self.config.decoder_hidden_size,
                        self.config.vocab_size,
                        self.config.blank_token_id,
                        &self.config.durations,
                        self.config.max_symbols_per_step,
                        max_out,
                        i8.ptrs_dev.ptr(),
                        self.scratch.tdt_ws.ptr(),
                        self.scratch.tdt_tokens.ptr(),
                        self.scratch.tdt_frames.ptr(),
                        self.scratch.tdt_durs.ptr(),
                        self.scratch.tdt_count.ptr(),
                        self.kernels.max_tdt_ctas,
                    )
                    .map_err(|e| e.to_string());
            }
        }
        if dec_env != "bf16" {
            if let Some(ref fp8) = d.fp8 {
                return self
                    .kernels
                    .tdt_greedy_decode_fp8(
                        &self.stream,
                        ep_ptr,
                        vt3,
                        self.config.decoder_hidden_size,
                        self.config.vocab_size,
                        self.config.blank_token_id,
                        &self.config.durations,
                        self.config.max_symbols_per_step,
                        max_out,
                        fp8.ptrs_dev.ptr(),
                        self.scratch.tdt_ws.ptr(),
                        self.scratch.tdt_tokens.ptr(),
                        self.scratch.tdt_frames.ptr(),
                        self.scratch.tdt_durs.ptr(),
                        self.scratch.tdt_count.ptr(),
                        self.kernels.max_tdt_ctas,
                    )
                    .map_err(|e| e.to_string());
            }
        }
        self.kernels
            .tdt_greedy_decode(
                &self.stream,
                ep_ptr,
                vt3,
                self.config.decoder_hidden_size,
                self.config.vocab_size,
                self.config.blank_token_id,
                &self.config.durations,
                self.config.max_symbols_per_step,
                max_out,
                d.emb.ptr(),
                d.w_ih0.ptr(),
                d.w_hh0.ptr(),
                d.b0.ptr(),
                d.w_ih1.ptr(),
                d.w_hh1.ptr(),
                d.b1.ptr(),
                d.dec_proj_w.ptr(),
                d.dec_proj_b.ptr(),
                d.joint_w.ptr(),
                d.joint_b.ptr(),
                self.scratch.tdt_ws.ptr(),
                self.scratch.tdt_tokens.ptr(),
                self.scratch.tdt_frames.ptr(),
                self.scratch.tdt_durs.ptr(),
                self.scratch.tdt_count.ptr(),
                self.kernels.max_tdt_ctas,
            )
            .map_err(|e| e.to_string())
    }

    fn launch_tdt_decode(&self, vt3: usize, max_out: usize) -> Result<(), String> {
        self.launch_tdt_decode_ptr(self.scratch.enc_proj.ptr(), vt3, max_out)
    }

    fn launch_encoder_and_decode(
        &self,
        n_frames: usize,
        valid_frames: usize,
        max_out: usize,
    ) -> Result<(), String> {
        let vt3 = self.launch_encoder(n_frames, valid_frames)?;
        self.launch_tdt_decode(vt3, max_out)
    }

    /// Transcribe a single chunk (`pcm_16k` without pause splitting) on GPU — including GPU FFT-512 log-mel!
    pub fn transcribe_pcm_single_pass(
        &mut self,
        pcm_16k: &[f32],
    ) -> Result<TranscriptResult, String> {
        self._ctx.set_current().map_err(|e| e.to_string())?;
        let t_total = Instant::now();
        let audio_duration_s = pcm_16k.len() as f32 / SAMPLE_RATE as f32;
        let total_len = self.leading_pad_samples + pcm_16k.len();
        let valid_frames = total_len / HOP_LENGTH;
        if valid_frames == 0 {
            return Ok(TranscriptResult {
                text: String::new(),
                tokens: Vec::new(),
                audio_duration_s,
                frontend_ms: 0.0,
                encoder_ms: 0.0,
                decode_ms: 0.0,
                total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
                realtime_factor: 0.0,
            });
        }
        let n_frames = 1 + total_len / HOP_LENGTH;
        if n_frames > self.scratch.max_t_mel || pcm_16k.len() > self.scratch.max_pcm {
            self.graphs.clear();
            self.scratch = ScratchBufs::alloc(&self.config, n_frames, &self.frontend)?;
        }

        let t_fe = Instant::now();
        let pcm_bytes = unsafe {
            std::slice::from_raw_parts(pcm_16k.as_ptr() as *const u8, pcm_16k.len() * 4)
        };
        if !pcm_16k.is_empty() {
            nemochonk_cuda::memcpy_h2d_async(
                self.scratch.pcm_f32.ptr(),
                pcm_bytes.as_ptr(),
                pcm_bytes.len(),
                Some(&self.stream),
            )
            .map_err(|e| e.to_string())?;
        }
        self.kernels
            .stft_mel_sparse(
                &self.stream,
                self.scratch.pcm_f32.ptr(),
                pcm_16k.len(),
                self.leading_pad_samples,
                self.scratch.fe_window.ptr(),
                self.scratch.fe_tw_re.ptr(),
                self.scratch.fe_tw_im.ptr(),
                self.scratch.fe_mel.ptr(),
                self.scratch.fe_mel_rng.ptr(),
                self.scratch.mel_f32.ptr(),
                n_frames,
                valid_frames,
                1,
            )
            .map_err(|e| e.to_string())?;
        self.kernels
            .mel_norm(&self.stream, self.scratch.mel_f32.ptr(), valid_frames)
            .map_err(|e| e.to_string())?;
        // Async zero 64-byte TDT barrier header before decoder starts.
        nemochonk_cuda::memcpy_h2d_async(
            self.scratch.tdt_ws.ptr(),
            self.scratch.zero_hdr.as_ptr(),
            64,
            Some(&self.stream),
        )
        .map_err(|e| e.to_string())?;
        let frontend_ms = t_fe.elapsed().as_secs_f64() * 1000.0;

        let vt1 = (valid_frames - 1) / 2 + 1;
        let vt2 = (vt1 - 1) / 2 + 1;
        let vt3 = (vt2 - 1) / 2 + 1;
        let max_out = vt3 * self.config.max_symbols_per_step;

        if self.use_cuda_graph {
            let key = (n_frames, valid_frames);
            if !self.graphs.contains_key(&key) {
                self.stream
                    .begin_capture(CaptureMode::ThreadLocal)
                    .map_err(|e| e.to_string())?;
                let cap_res = self.launch_encoder_and_decode(n_frames, valid_frames, max_out);
                if let Err(err) = cap_res {
                    let _ = self.stream.end_capture();
                    return Err(err);
                }
                let graph = self.stream.end_capture().map_err(|e| e.to_string())?;
                let exec = graph.instantiate().map_err(|e| e.to_string())?;
                let _ = exec.upload(&self.stream);
                self.stream.synchronize().map_err(|e| e.to_string())?;
                if self.graphs.len() >= 16 {
                    self.graphs.clear();
                }
                self.graphs.insert(key, exec);
            }
            self.ev_start.record(&self.stream).map_err(|e| e.to_string())?;
            let exec = &self.graphs[&key];
            exec.launch(&self.stream).map_err(|e| e.to_string())?;
            self.ev_dec_end.record(&self.stream).map_err(|e| e.to_string())?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
        } else {
            self.ev_start.record(&self.stream).map_err(|e| e.to_string())?;
            let _ = self.launch_encoder(n_frames, valid_frames)?;
            self.ev_enc_end.record(&self.stream).map_err(|e| e.to_string())?;
            self.launch_tdt_decode(vt3, max_out)?;
            self.ev_dec_end.record(&self.stream).map_err(|e| e.to_string())?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
        }

        let (encoder_ms, decode_ms) = if self.use_cuda_graph {
            (
                Event::elapsed_ms(&self.ev_start, &self.ev_dec_end).map_err(|e| e.to_string())? as f64,
                0.0,
            )
        } else {
            (
                Event::elapsed_ms(&self.ev_start, &self.ev_enc_end).map_err(|e| e.to_string())? as f64,
                Event::elapsed_ms(&self.ev_enc_end, &self.ev_dec_end).map_err(|e| e.to_string())? as f64,
            )
        };

        let mut cnt_buf = [0u8; 4];
        nemochonk_cuda::memcpy_dtoh_async(
            cnt_buf.as_mut_ptr(),
            self.scratch.tdt_count.ptr(),
            4,
            Some(&self.stream),
        )
        .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let n_out = (i32::from_le_bytes(cnt_buf).max(0) as usize).min(max_out);

        let mut toks_raw = vec![0u8; n_out * 4];
        let mut frms_raw = vec![0u8; n_out * 4];
        let mut durs_raw = vec![0u8; n_out * 4];
        if n_out > 0 {
            nemochonk_cuda::memcpy_dtoh_async(
                toks_raw.as_mut_ptr(),
                self.scratch.tdt_tokens.ptr(),
                n_out * 4,
                Some(&self.stream),
            )
            .map_err(|e| e.to_string())?;
            nemochonk_cuda::memcpy_dtoh_async(
                frms_raw.as_mut_ptr(),
                self.scratch.tdt_frames.ptr(),
                n_out * 4,
                Some(&self.stream),
            )
            .map_err(|e| e.to_string())?;
            nemochonk_cuda::memcpy_dtoh_async(
                durs_raw.as_mut_ptr(),
                self.scratch.tdt_durs.ptr(),
                n_out * 4,
                Some(&self.stream),
            )
            .map_err(|e| e.to_string())?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
        }

        let frame_s = (8 * HOP_LENGTH) as f32 / SAMPLE_RATE as f32;
        let mut ids = Vec::with_capacity(n_out);
        let mut tokens = Vec::with_capacity(n_out);
        for i in 0..n_out {
            let id = u32::from_le_bytes(toks_raw[i * 4..i * 4 + 4].try_into().unwrap());
            let frame = u32::from_le_bytes(frms_raw[i * 4..i * 4 + 4].try_into().unwrap());
            let dur = u32::from_le_bytes(durs_raw[i * 4..i * 4 + 4].try_into().unwrap());
            let text = self
                .vocab
                .pieces
                .get(id as usize)
                .cloned()
                .unwrap_or_default();
            ids.push(id);
            tokens.push(TranscriptToken {
                id,
                text,
                frame,
                duration_frames: dur,
                timestamp_s: (frame as f32 * frame_s - self.leading_pad_samples as f32 / SAMPLE_RATE as f32).max(0.0),
            });
        }
        let text = self.vocab.decode_ids(&ids);
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let realtime_factor = if total_ms > 0.0 {
            (audio_duration_s as f64 * 1000.0) / total_ms
        } else {
            0.0
        };

        Ok(TranscriptResult {
            text,
            tokens,
            audio_duration_s,
            frontend_ms,
            encoder_ms,
            decode_ms,
            total_ms,
            realtime_factor,
        })
    }

    /// Transcribe arbitrary-length mono 16 kHz PCM audio (pause-splitting at > `max_chunk_s`).
    pub fn transcribe_pcm(&mut self, pcm_16k: &[f32]) -> Result<TranscriptResult, String> {
        let chunks = split_at_pauses(pcm_16k, self.max_chunk_s, self.min_chunk_s);
        if chunks.len() == 1 {
            return self.transcribe_pcm_single_pass(chunks[0]);
        }
        let t_total = Instant::now();
        let mut texts = Vec::with_capacity(chunks.len());
        let mut all_tokens = Vec::new();
        let mut frontend_ms = 0.0;
        let mut encoder_ms = 0.0;
        let mut decode_ms = 0.0;
        let mut offset_s = 0.0f32;
        for chunk in chunks {
            let r = self.transcribe_pcm_single_pass(chunk)?;
            if !r.text.is_empty() {
                texts.push(r.text);
            }
            for mut tok in r.tokens {
                tok.timestamp_s += offset_s;
                all_tokens.push(tok);
            }
            frontend_ms += r.frontend_ms;
            encoder_ms += r.encoder_ms;
            decode_ms += r.decode_ms;
            offset_s += chunk.len() as f32 / SAMPLE_RATE as f32;
        }
        let audio_duration_s = pcm_16k.len() as f32 / SAMPLE_RATE as f32;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let realtime_factor = if total_ms > 0.0 {
            (audio_duration_s as f64 * 1000.0) / total_ms
        } else {
            0.0
        };
        Ok(TranscriptResult {
            text: texts.join(" "),
            tokens: all_tokens,
            audio_duration_s,
            frontend_ms,
            encoder_ms,
            decode_ms,
            total_ms,
            realtime_factor,
        })
    }

    pub fn transcribe_wav(&mut self, path: impl AsRef<Path>) -> Result<TranscriptResult, String> {
        let wav = load_wav(path.as_ref())?;
        let pcm = resample_linear(&wav.samples, wav.sample_rate, SAMPLE_RATE as u32);
        self.transcribe_pcm(&pcm)
    }

    pub fn transcribe_wav_bytes(&mut self, wav_bytes: &[u8]) -> Result<TranscriptResult, String> {
        self._ctx.set_current().map_err(|e| e.to_string())?;
        let wav = crate::audio::parse_wav_bytes(wav_bytes)?;
        let pcm = resample_linear(&wav.samples, wav.sample_rate, SAMPLE_RATE as u32);
        self.transcribe_pcm(&pcm)
    }

    /// Benchmark equal-length batched inference (`B=1, 8, 32`) on `pcm_16k`.
    /// Runs GPU STFT+mel for each item, a single batched `[B*T, D]` Conformer encoder pass
    /// (zero extra weight reads!), and `B` L2-pinned TDT greedy decodes.
    /// Returns `(enc_ms, dec_ms, total_ms, item0_text, item0_ids)` (100%-synced median of 3).
    pub fn bench_batch(
        &mut self,
        pcm_16k: &[f32],
        batch: usize,
    ) -> Result<(f64, f64, f64, String, Vec<u32>), String> {
        let e = &self.config.encoder_config;
        let h = e.hidden_size;
        let inter = e.intermediate_size;
        let nh = e.num_attention_heads;
        let hd = self.config.decoder_hidden_size;
        let conv_k = e.conv_kernel_size;
        let eps = 1e-5f32;
        let total_len = self.leading_pad_samples + pcm_16k.len();
        let valid_mel = total_len / HOP_LENGTH;
        let n_frames = 1 + total_len / HOP_LENGTH;
        let t1 = (n_frames - 1) / 2 + 1;
        let vt1 = (valid_mel - 1) / 2 + 1;
        let t2 = (t1 - 1) / 2 + 1;
        let vt2 = (vt1 - 1) / 2 + 1;
        let t3 = (t2 - 1) / 2 + 1;
        let vt3 = (vt2 - 1) / 2 + 1;
        let bt = batch * t3;
        let n_pos = 2 * t3 - 1;
        let bd_stride = (n_pos + 7) & !7;
        let max_out = vt3 * self.config.max_symbols_per_step;
        let scale_log2e = (1.0f32 / (self.config.head_dim() as f32).sqrt()) * std::f32::consts::LOG2_E;

        let a = |bytes: usize| DeviceBuf::alloc(bytes.max(16)).map_err(|err| err.to_string());
        let pcm_f32 = a(batch * pcm_16k.len() * 4)?;
        let mel_f32 = a(batch * n_frames * e.num_mel_bins * 4)?;
        let sub_b0 = a(batch * t1 * 256 * 64 * 2)?;
        let sub_b1 = a(batch * t2 * 256 * 32 * 2)?;
        let sub_b2 = a(batch * t3 * 256 * 16 * 2)?;
        let x = a(bt * h * 2)?;
        let norm = a(bt * h * 2)?;
        let ff_h = a(bt * inter * 2)?;
        let tmp_d = a(bt * h * 2)?;
        let q = a(bt * h * 2)?;
        let k = a(bt * h * 2)?;
        let v = a(bt * h * 2)?;
        let pos_emb = a(n_pos * h * 2)?;
        let rel_k = a(n_pos * h * 2)?;
        let bd_raw = a(batch * nh * t3 * bd_stride * 2)?;
        let conv_u = a(bt * 2 * h * 2)?;
        let enc_proj = a(bt * hd * 2)?;
        let act_q = a(bt.max(n_pos) * h)?;
        let act_s = a(bt.max(n_pos) * (h / 32))?;
        let ff_q = a(bt * inter)?;
        let ff_s = a(bt * (inter / 32))?;
        let pos_q = a(n_pos * h)?;
        let pos_s = a(n_pos * (h / 32))?;
        let l2_a_f16 = a((n_pos * h).max(bt * inter) * 2)?;
        let l2_pos_f16 = a(n_pos * h * 2)?;
        let t_pad = (t3 + 63) & !63;
        let r_stride = n_pos + 256;
        let fa_mode = self.effective_fa_mode(batch, vt3);
        let fa4_k_q = if (2..5).contains(&fa_mode) { Some(a(batch * nh * t_pad * 128)?) } else { None };
        let fa4_k_s = if (2..5).contains(&fa_mode) { Some(a(batch * nh * t_pad * 4)?) } else { None };
        let fa4_v_q = if (2..5).contains(&fa_mode) { Some(a(batch * nh * t_pad * 128)?) } else { None };
        let fa4_v_lv = if (2..5).contains(&fa_mode) { Some(a(batch * nh * t_pad * 4)?) } else { None };
        let fa4_v_iv = if (2..5).contains(&fa_mode) { Some(a(batch * nh * t_pad * 4)?) } else { None };
        let fa4_r_q = if (2..5).contains(&fa_mode) { Some(a(nh * r_stride * 128)?) } else { None };
        let fa4_r_s = if (2..5).contains(&fa_mode) { Some(a(nh * r_stride * 4)?) } else { None };
        let fa4_km = if fa_mode >= 5 {
            Some(BarkSm120Kernels::encode_tma_map_128_nol2(k.ptr(), bt, nh * 256, 32).map_err(|err| err.to_string())?)
        } else if let Some(ref b) = fa4_k_q {
            Some(BarkSm120Kernels::encode_tma_map_128(b.ptr(), batch * nh * t_pad, 128, 64).map_err(|err| err.to_string())?)
        } else { None };
        let fa4_vm = if fa_mode >= 5 {
            Some(BarkSm120Kernels::encode_tma_map_128_nol2(v.ptr(), bt, nh * 256, 32).map_err(|err| err.to_string())?)
        } else if let Some(ref b) = fa4_v_q {
            Some(BarkSm120Kernels::encode_tma_map_128(b.ptr(), batch * nh * t_pad, 128, 64).map_err(|err| err.to_string())?)
        } else { None };
        let fa4_rm = if fa_mode >= 5 {
            Some(BarkSm120Kernels::encode_tma_map_128_nol2(rel_k.ptr(), n_pos, nh * 256, 32).map_err(|err| err.to_string())?)
        } else if let Some(ref b) = fa4_r_q {
            Some(BarkSm120Kernels::encode_tma_map_128(b.ptr(), nh * r_stride, 128, 64).map_err(|err| err.to_string())?)
        } else { None };
        let fp8_mode = Self::mxfp8_mode();
        let l2_mode = Self::levels2_mode();
        let use_glu_v2 = Self::glu_v2();
        let use_glu_v3 = Self::glu_v3();
        let use_sub_v3 = Self::sub_v3();
        let sub_fp8 = if self.precision == BarkPrecision::Mxfp8 { Self::sub_fp8_mask() } else { 0 };
        let use_ln_fuse = Self::ln_fuse();
        let use_m129 = Self::m129_fold();

        let pcm_bytes = unsafe {
            std::slice::from_raw_parts(pcm_16k.as_ptr() as *const u8, pcm_16k.len() * 4)
        };
        for bi in 0..batch {
            nemochonk_cuda::memcpy_h2d_async(
                pcm_f32.ptr() + (bi * pcm_16k.len() * 4) as u64,
                pcm_bytes.as_ptr(),
                pcm_bytes.len(),
                Some(&self.stream),
            )
            .map_err(|err| err.to_string())?;
        }
        self.stream.synchronize().map_err(|err| err.to_string())?;

        let run_lin_b = |lin: &BarkLinear, inp: u64, out: u64, m: usize, n: usize, kk: usize, act: i32| -> Result<(), String> {
            match lin {
                BarkLinear::Bf16(w) => self.kernels.bf16_gemm(&self.stream, inp, w.ptr(), 0, out, m, n, kk, act).map_err(|err| err.to_string()),
                BarkLinear::Levels2 { codes, lut8, packed, lut_prmt4, lut_stride_u4, .. } => {
                    if l2_mode == -1 {
                        if let (Some(co), Some(lo)) = (codes, lut8) {
                            return self.kernels.levels2_gemm(&self.stream, inp, co.ptr(), lo.ptr(), out, m, n, kk, act).map_err(|err| err.to_string());
                        }
                    }
                    self.kernels.bf16_to_fp16(&self.stream, inp, l2_a_f16.ptr(), m * kk).map_err(|err| err.to_string())?;
                    self.kernels.levels2_prmt_gemm(&self.stream, l2_mode.max(0), l2_a_f16.ptr(), packed.ptr(), lut_prmt4.ptr(), *lut_stride_u4, out, m, n, kk, act).map_err(|err| err.to_string())
                }
                BarkLinear::Mxfp8 { q: wq, s: ws, .. } => {
                    let (aq, a_s) = if kk > h { (ff_q.ptr(), ff_s.ptr()) } else { (act_q.ptr(), act_s.ptr()) };
                    self.kernels.mxfp8_quant(&self.stream, inp, aq, a_s, m, kk).map_err(|err| err.to_string())?;
                    self.kernels.mxfp8_gemm(&self.stream, aq, a_s, wq.ptr(), ws.ptr(), out, m, n, kk, act).map_err(|err| err.to_string())
                }
                BarkLinear::Mxfp8Slice { q_ptr, s_ptr, .. } => {
                    let (aq, a_s) = if kk > h { (ff_q.ptr(), ff_s.ptr()) } else { (act_q.ptr(), act_s.ptr()) };
                    self.kernels.mxfp8_quant(&self.stream, inp, aq, a_s, m, kk).map_err(|err| err.to_string())?;
                    self.kernels.mxfp8_gemm(&self.stream, aq, a_s, *q_ptr, *s_ptr, out, m, n, kk, act).map_err(|err| err.to_string())
                }
                BarkLinear::Nvfp4(_) | BarkLinear::Nvfp4Slice { .. } => {
                    Err("Nvfp4 linear must run through OMMA.SF TMA path".into())
                }
            }
        };
        let run_lin_preq_b = |lin: &BarkLinear, inp: u64, out: u64, m: usize, n: usize, kk: usize, act: i32| -> Result<(), String> {
            match lin {
                BarkLinear::Mxfp8 { q: wq, s: ws, .. } => self.kernels.mxfp8_gemm(&self.stream, act_q.ptr(), act_s.ptr(), wq.ptr(), ws.ptr(), out, m, n, kk, act).map_err(|err| err.to_string()),
                BarkLinear::Mxfp8Slice { q_ptr, s_ptr, .. } => self.kernels.mxfp8_gemm(&self.stream, act_q.ptr(), act_s.ptr(), *q_ptr, *s_ptr, out, m, n, kk, act).map_err(|err| err.to_string()),
                BarkLinear::Levels2 { codes, lut8, packed, lut_prmt4, lut_stride_u4, .. } => {
                    if l2_mode == -1 {
                        if let (Some(co), Some(lo)) = (codes, lut8) {
                            return self.kernels.levels2_gemm(&self.stream, inp, co.ptr(), lo.ptr(), out, m, n, kk, act).map_err(|err| err.to_string());
                        }
                    }
                    self.kernels.levels2_prmt_gemm(&self.stream, l2_mode.max(0), l2_a_f16.ptr(), packed.ptr(), lut_prmt4.ptr(), *lut_stride_u4, out, m, n, kk, act).map_err(|err| err.to_string())
                }
                other => run_lin_b(other, inp, out, m, n, kk, act),
            }
        };

        let use_bk64 = Self::mxfp8_bk64()
            && fp8_mode == 0
            && bt >= 256
            && inter.is_multiple_of(256)
            && h.is_multiple_of(128)
            && bt.div_ceil(128) * inter.div_ceil(128) <= 16384;
        let m_pad_bt = bt.next_multiple_of(128);
        let m_pad_pos = n_pos.next_multiple_of(64);
        let act_s_k64 = a((h / 64) * m_pad_bt * 2)?;
        let ff_s_k64 = a((inter / 64) * m_pad_bt * 2)?;
        let pos_s_k64 = a((h / 64) * n_pos.next_multiple_of(128) * 2)?;
        let sk_part = a(48 * 128 * 256 * 4)?;
        let sk_cnt = a(16384 * 4)?;
        let nv_act_q = a(bt * (h / 2))?;
        let nv_act_s = a((h / 128) * m_pad_bt * 8)?;
        let nv_act_rs = a(bt * 4)?;
        let nv_ff_q = a(bt * (inter / 2))?;
        let nv_ff_s = a((inter / 128) * m_pad_bt * 8)?;
        let nv_pos_q = a(n_pos * (h / 2))?;
        let nv_pos_s = a((h / 128) * n_pos.next_multiple_of(128) * 8)?;
        let nv_pos_rs = a(n_pos * 4)?;
        let is_nvfp4 = self.precision == BarkPrecision::Nvfp4;
        if use_bk64 || is_nvfp4 || (Self::l2_tma() && l2_mode == 0 && bt >= 256) {
            let z_sk = vec![0u8; 16384 * 4];
            sk_cnt.copy_from_host(&z_sk).map_err(|err| err.to_string())?;
            let z_a = vec![0u8; (h / 64) * m_pad_bt * 2];
            act_s_k64.copy_from_host(&z_a).map_err(|err| err.to_string())?;
            let z_f = vec![0u8; (inter / 64) * m_pad_bt * 2];
            ff_s_k64.copy_from_host(&z_f).map_err(|err| err.to_string())?;
            let z_p = vec![0u8; (h / 64) * n_pos.next_multiple_of(128) * 2];
            pos_s_k64.copy_from_host(&z_p).map_err(|err| err.to_string())?;
            if is_nvfp4 {
                nv_act_s.copy_from_host(&vec![0u8; (h / 128) * m_pad_bt * 8]).map_err(|err| err.to_string())?;
                nv_ff_s.copy_from_host(&vec![0u8; (inter / 128) * m_pad_bt * 8]).map_err(|err| err.to_string())?;
                nv_pos_s.copy_from_host(&vec![0u8; (h / 128) * n_pos.next_multiple_of(128) * 8]).map_err(|err| err.to_string())?;
            }
        }
        let use_fa4_f16_pro = self.precision == BarkPrecision::Mxfp8 && fp8_mode >= 0 && h == 1024 && fa_mode == 6 && use_bk64 && nh * 128 == h;
        let fa_mode_pro = if fa_mode == 6 && !use_fa4_f16_pro { 5 } else { fa_mode };
        let a_sk64 = if use_bk64 { act_s_k64.ptr() } else { 0 };
        let a_s_dst = if use_bk64 { 0 } else { act_s.ptr() };
        let f_s_dst = if use_bk64 { 0 } else { ff_s.ptr() };
        let am1024_128 = BarkSm120Kernels::encode_tma_map_128(act_q.ptr(), bt, h, 128).map_err(|err| err.to_string())?;
        let am1024_64 = BarkSm120Kernels::encode_tma_map_128(act_q.ptr(), bt, h, 64).map_err(|err| err.to_string())?;
        let am4096_128 = BarkSm120Kernels::encode_tma_map_128(ff_q.ptr(), bt, inter, 128).map_err(|err| err.to_string())?;
        let am4096_64 = BarkSm120Kernels::encode_tma_map_128(ff_q.ptr(), bt, inter, 64).map_err(|err| err.to_string())?;
        let am1024_64_128 = if use_bk64 { Some(BarkSm120Kernels::encode_tma_map_64(act_q.ptr(), bt, h, 128).map_err(|err| err.to_string())?) } else { None };
        let am4096_64_128 = if use_bk64 { Some(BarkSm120Kernels::encode_tma_map_64(ff_q.ptr(), bt, inter, 128).map_err(|err| err.to_string())?) } else { None };
        let pm1024_128 = BarkSm120Kernels::encode_tma_map_128(pos_q.ptr(), n_pos, h, 128).map_err(|err| err.to_string())?;
        let pm1024_64 = BarkSm120Kernels::encode_tma_map_128(pos_q.ptr(), n_pos, h, 64).map_err(|err| err.to_string())?;
        let pm1024_64_64 = if use_fa4_f16_pro { Some(BarkSm120Kernels::encode_tma_map_64(pos_q.ptr(), n_pos, h, 64).map_err(|err| err.to_string())?) } else { None };
        let rel_k_maps_64: Vec<Option<nemochonk_cuda::CUtensorMap>> = if use_fa4_f16_pro {
            self.weights.layers.iter().map(|layer| {
                if let BarkLinear::Mxfp8 { q: ref wq, .. } = layer.rel_k_proj {
                    BarkSm120Kernels::encode_tma_map_64(wq.ptr(), h, h, 64).ok()
                } else { None }
            }).collect()
        } else { Vec::new() };

        let mut enc_times = Vec::new();
        let mut dec_times = Vec::new();
        let mut tot_times = Vec::new();
        let mut item0_ids = Vec::new();
        let mut item0_text = String::new();

        let b_toks = a(batch * max_out * 4)?;
        let b_frms = a(batch * max_out * 4)?;
        let b_durs = a(batch * max_out * 4)?;
        let b_cnts = a(batch * 4)?;
        let dec_env = std::env::var("BARK_DEC_MODE").unwrap_or_default();
        let use_imma_batch_dec = (dec_env.is_empty() || dec_env == "imma_batch")
            && (4..=32).contains(&batch)
            && self.weights.decoder.i8.is_some();
        let use_batched_dec = !use_imma_batch_dec
            && batch >= 16
            && self.weights.decoder.i8.is_some()
            && !matches!(dec_env.as_str(), "bf16" | "i8_bf16joint" | "i8_seq");
        let imma_ws = if use_imma_batch_dec {
            Some(a(2048 + (6 * 32 * hd + 32 * 4 * hd + 96 + 4 * 2 * 32 * 64) * 4 + 3 * 32 * hd + 256)?)
        } else {
            None
        };

        let use_sub_v2 = Self::sub_v2();
        for iter in 0..4 {
            let t_wall = Instant::now();
            self.kernels.stft_mel_sparse(&self.stream, pcm_f32.ptr(), pcm_16k.len(), self.leading_pad_samples, self.scratch.fe_window.ptr(), self.scratch.fe_tw_re.ptr(), self.scratch.fe_tw_im.ptr(), self.scratch.fe_mel.ptr(), self.scratch.fe_mel_rng.ptr(), mel_f32.ptr(), n_frames, valid_mel, batch).map_err(|err| err.to_string())?;
            self.kernels.mel_norm_fast(&self.stream, mel_f32.ptr(), n_frames, valid_mel, batch).map_err(|err| err.to_string())?;
            self.ev_start.record(&self.stream).map_err(|err| err.to_string())?;
            let s = &self.weights.subsampling;
            if use_sub_v3 || use_sub_v2 {
                let use_sub_f16 = Self::sub_f16();
                let pure_sub_f16 = use_sub_f16 && sub_fp8 == 0 && (batch * t2 * 32).div_ceil(128) * 2 >= 48;
                let use_f16_tma = Self::f16_tma();
                if pure_sub_f16 {
                    self.kernels.subsampling_conv0_conv2_tfc_f16_b(&self.stream, mel_f32.ptr(), s.conv0_w.ptr(), s.conv0_b.ptr(), s.conv2_w.ptr(), s.conv2_b.ptr(), sub_b1.ptr(), n_frames, valid_mel, t1, vt1, t2, vt2, batch).map_err(|err| err.to_string())?;
                    if Self::fuse_c35() && t3 >= 16 {
                        self.kernels.subsampling_conv3_conv5_dw_f16_b(&self.stream, sub_b1.ptr(), s.conv3_w_f16.ptr(), s.conv3_b.ptr(), s.conv5_w.ptr(), s.conv5_b.ptr(), sub_b2.ptr(), t2, vt2, t3, vt3, batch).map_err(|err| err.to_string())?;
                    } else {
                        if use_f16_tma {
                            self.kernels.f16_tma_128_3s(&self.stream, false, sub_b1.ptr(), s.conv3_w_f16.ptr(), s.conv3_b.ptr(), sub_b0.ptr(), self.scratch.sk_part.ptr(), self.scratch.sk_cnt.ptr(), batch * t2 * 32, 256, 256, ACT_BIAS_RELU, false).map_err(|err| err.to_string())?;
                        } else {
                            self.kernels.f16_pure_gemm_128(&self.stream, sub_b1.ptr(), s.conv3_w_f16.ptr(), s.conv3_b.ptr(), sub_b0.ptr(), batch * t2 * 32, 256, 256, ACT_BIAS_RELU, false).map_err(|err| err.to_string())?;
                        }
                        self.kernels.subsampling_conv5_tfc_dw_f16_b(&self.stream, sub_b0.ptr(), s.conv5_w.ptr(), s.conv5_b.ptr(), sub_b2.ptr(), t2, vt2, t3, vt3, batch).map_err(|err| err.to_string())?;
                    }
                    let lin_f16_ok = bt.div_ceil(128) * h.div_ceil(128) >= 48;
                    if use_f16_tma && (batch * t3 * 16).div_ceil(128) * 2 >= 48 {
                        self.kernels.f16_tma_128_3s(&self.stream, true, sub_b2.ptr(), s.conv6_w_f16.ptr(), s.conv6_b.ptr(), sub_b1.ptr(), self.scratch.sk_part.ptr(), self.scratch.sk_cnt.ptr(), batch * t3 * 16, 256, 256, ACT_BIAS_RELU, lin_f16_ok).map_err(|err| err.to_string())?;
                    } else {
                        self.kernels.f16_pure_gemm_128(&self.stream, sub_b2.ptr(), s.conv6_w_f16.ptr(), s.conv6_b.ptr(), sub_b1.ptr(), batch * t3 * 16, 256, 256, ACT_BIAS_RELU, lin_f16_ok).map_err(|err| err.to_string())?;
                    }
                    if lin_f16_ok {
                        if use_f16_tma {
                            self.kernels.f16_tma_128_3s(&self.stream, true, sub_b1.ptr(), s.linear_w_tfc_f16.ptr(), s.linear_b.ptr(), x.ptr(), self.scratch.sk_part.ptr(), self.scratch.sk_cnt.ptr(), bt, h, 4096, ACT_BIAS, false).map_err(|err| err.to_string())?;
                        } else {
                            self.kernels.f16_pure_gemm_128(&self.stream, sub_b1.ptr(), s.linear_w_tfc_f16.ptr(), s.linear_b.ptr(), x.ptr(), bt, h, 4096, ACT_BIAS, false).map_err(|err| err.to_string())?;
                        }
                    } else {
                        self.kernels.bf16_gemm(&self.stream, sub_b1.ptr(), s.linear_w_tfc.ptr(), s.linear_b.ptr(), x.ptr(), bt, h, 4096, ACT_BIAS).map_err(|err| err.to_string())?;
                    }
                } else {
                if use_sub_v3 {
                    self.kernels.subsampling_conv0_conv2_conv3_tfc_b(&self.stream, mel_f32.ptr(), s.conv0_w.ptr(), s.conv0_b.ptr(), s.conv2_w.ptr(), s.conv2_b.ptr(), s.conv3_w.ptr(), s.conv3_b.ptr(), sub_b0.ptr(), n_frames, valid_mel, t1, vt1, t2, vt2, batch).map_err(|err| err.to_string())?;
                } else {
                    self.kernels.subsampling_conv0_conv2_tfc_b(&self.stream, mel_f32.ptr(), s.conv0_w.ptr(), s.conv0_b.ptr(), s.conv2_w.ptr(), s.conv2_b.ptr(), sub_b1.ptr(), n_frames, valid_mel, t1, vt1, t2, vt2, batch).map_err(|err| err.to_string())?;
                    self.kernels.bf16_gemm(&self.stream, sub_b1.ptr(), s.conv3_w.ptr(), s.conv3_b.ptr(), sub_b0.ptr(), batch * t2 * 32, 256, 256, ACT_BIAS_RELU).map_err(|err| err.to_string())?;
                }
                self.kernels.subsampling_conv5_tfc_dw_b(&self.stream, sub_b0.ptr(), s.conv5_w.ptr(), s.conv5_b.ptr(), sub_b2.ptr(), t2, vt2, t3, vt3, batch).map_err(|err| err.to_string())?;
                if (sub_fp8 & 1) != 0 {
                    if let Some(ref c6) = s.conv6_mxfp8 {
                        let m6 = batch * t3 * 16;
                        let v6 = if m6 >= 4096 { 1 } else { 3 };
                        let br6 = if v6 == 1 { 128 } else { 64 };
                        let sm6 = BarkSm120Kernels::encode_tma_map_128(ff_q.ptr(), m6, 256, br6).map_err(|err| err.to_string())?;
                        self.kernels.mxfp8_quant(&self.stream, sub_b2.ptr(), ff_q.ptr(), ff_s.ptr(), m6, 256).map_err(|err| err.to_string())?;
                        self.kernels.mxfp8_tma_bias_relu(&self.stream, v6, &sm6, &c6.tma_128, ff_s.ptr(), c6.s.ptr(), s.conv6_b.ptr(), sub_b1.ptr(), m6, 256, 256).map_err(|err| err.to_string())?;
                    } else {
                        self.kernels.bf16_gemm(&self.stream, sub_b2.ptr(), s.conv6_w.ptr(), s.conv6_b.ptr(), sub_b1.ptr(), batch * t3 * 16, 256, 256, ACT_BIAS_RELU).map_err(|err| err.to_string())?;
                    }
                } else {
                    self.kernels.bf16_gemm(&self.stream, sub_b2.ptr(), s.conv6_w.ptr(), s.conv6_b.ptr(), sub_b1.ptr(), batch * t3 * 16, 256, 256, ACT_BIAS_RELU).map_err(|err| err.to_string())?;
                }
                if (sub_fp8 & 2) != 0 {
                    if let Some(ref lin) = s.linear_mxfp8 {
                        let sml = BarkSm120Kernels::encode_tma_map_128(ff_q.ptr(), bt, 4096, 64).map_err(|err| err.to_string())?;
                        self.kernels.mxfp8_quant(&self.stream, sub_b1.ptr(), ff_q.ptr(), ff_s.ptr(), bt, 4096).map_err(|err| err.to_string())?;
                        self.kernels.mxfp8_tma_bias(&self.stream, 3, &sml, &lin.tma_128, ff_s.ptr(), lin.s.ptr(), s.linear_b.ptr(), x.ptr(), bt, h, 4096).map_err(|err| err.to_string())?;
                    } else {
                        self.kernels.bf16_gemm(&self.stream, sub_b1.ptr(), s.linear_w_tfc.ptr(), s.linear_b.ptr(), x.ptr(), bt, h, 4096, ACT_BIAS).map_err(|err| err.to_string())?;
                    }
                } else {
                    self.kernels.bf16_gemm(&self.stream, sub_b1.ptr(), s.linear_w_tfc.ptr(), s.linear_b.ptr(), x.ptr(), bt, h, 4096, ACT_BIAS).map_err(|err| err.to_string())?;
                }
                }
            } else {
                let pw3_elems = batch * t2 * 256 * 32;
                let pw3_tmp = sub_b0.ptr() + (pw3_elems * 2) as u64;
                self.kernels.subsampling_conv0_relu_b(&self.stream, mel_f32.ptr(), s.conv0_w.ptr(), s.conv0_b.ptr(), sub_b0.ptr(), n_frames, valid_mel, t1, vt1, batch).map_err(|err| err.to_string())?;
                self.kernels.subsampling_dw_conv_b(&self.stream, sub_b0.ptr(), s.conv2_w.ptr(), s.conv2_b.ptr(), sub_b1.ptr(), 256, t1, vt1, 64, t2, vt2, 32, batch).map_err(|err| err.to_string())?;
                self.kernels.tcf_to_tfc(&self.stream, sub_b1.ptr(), sub_b0.ptr(), batch * t2, 256, 32).map_err(|err| err.to_string())?;
                self.kernels.bf16_gemm(&self.stream, sub_b0.ptr(), s.conv3_w.ptr(), 0, pw3_tmp, batch * t2 * 32, 256, 256, ACT_NONE).map_err(|err| err.to_string())?;
                self.kernels.tfc_to_tcf_bias_relu_b(&self.stream, pw3_tmp, s.conv3_b.ptr(), sub_b0.ptr(), t2, vt2, 256, 32, batch).map_err(|err| err.to_string())?;
                self.kernels.subsampling_dw_conv_b(&self.stream, sub_b0.ptr(), s.conv5_w.ptr(), s.conv5_b.ptr(), sub_b2.ptr(), 256, t2, vt2, 32, t3, vt3, 16, batch).map_err(|err| err.to_string())?;
                self.kernels.tcf_to_tfc(&self.stream, sub_b2.ptr(), sub_b1.ptr(), batch * t3, 256, 16).map_err(|err| err.to_string())?;
                self.kernels.bf16_gemm(&self.stream, sub_b1.ptr(), s.conv6_w.ptr(), 0, sub_b2.ptr(), batch * t3 * 16, 256, 256, ACT_NONE).map_err(|err| err.to_string())?;
                self.kernels.tfc_to_tcf_bias_relu_b(&self.stream, sub_b2.ptr(), s.conv6_b.ptr(), sub_b0.ptr(), t3, vt3, 256, 16, batch).map_err(|err| err.to_string())?;
                self.kernels.bf16_gemm(&self.stream, sub_b0.ptr(), s.linear_w.ptr(), s.linear_b.ptr(), x.ptr(), bt, h, 4096, ACT_BIAS).map_err(|err| err.to_string())?;
            }
            self.kernels.rel_pos_embed(&self.stream, self.weights.inv_freq.ptr(), pos_emb.ptr(), t3, h).map_err(|err| err.to_string())?;

            if self.precision == BarkPrecision::Nvfp4 && h == 1024 {
                let m_pad_pos_nv = n_pos.next_multiple_of(128);
                let am1024_nv = BarkSm120Kernels::encode_tma_map_64(nv_act_q.ptr(), bt, h / 2, 128).map_err(|err| err.to_string())?;
                let am4096_nv = BarkSm120Kernels::encode_tma_map_64(nv_ff_q.ptr(), bt, inter / 2, 128).map_err(|err| err.to_string())?;
                let pm1024_nv = BarkSm120Kernels::encode_tma_map_64(nv_pos_q.ptr(), n_pos, h / 2, 128).map_err(|err| err.to_string())?;
                let am1024_mx64 = if self.weights.nvfp4_mode != crate::config::BarkNvfp4Mode::Full {
                    Some(BarkSm120Kernels::encode_tma_map_64(act_q.ptr(), bt, h, 128).map_err(|err| err.to_string())?)
                } else { None };
                let pm1024_mx64 = if self.weights.nvfp4_mode != crate::config::BarkNvfp4Mode::Full {
                    Some(BarkSm120Kernels::encode_tma_map_64(pos_q.ptr(), n_pos, h, 64).map_err(|err| err.to_string())?)
                } else { None };
                self.run_nvfp4_encoder_layers(
                    x.ptr(), norm.ptr(), q.ptr(), k.ptr(), v.ptr(),
                    pos_emb.ptr(), rel_k.ptr(), bd_raw.ptr(), conv_u.ptr(),
                    nv_act_q.ptr(), nv_act_s.ptr(), nv_act_rs.ptr(),
                    nv_ff_q.ptr(), nv_ff_s.ptr(),
                    nv_pos_q.ptr(), nv_pos_s.ptr(), nv_pos_rs.ptr(),
                    act_q.ptr(), act_s.ptr(), act_s_k64.ptr(),
                    ff_q.ptr(), ff_s_k64.ptr(),
                    pos_q.ptr(), pos_s.ptr(), pos_s_k64.ptr(),
                    sk_part.ptr(), sk_cnt.ptr(),
                    &am1024_nv, &am4096_nv, &pm1024_nv,
                    am1024_mx64.as_ref(), pm1024_mx64.as_ref(),
                    fa4_km.as_ref(), fa4_vm.as_ref(), fa4_rm.as_ref(),
                    bt, t3, vt3, n_pos, batch, m_pad_bt, m_pad_pos_nv,
                    h, inter, nh, conv_k, eps, scale_log2e, fa_mode, use_ln_fuse,
                )?;
            } else if self.precision == BarkPrecision::Mxfp8 && fp8_mode >= 0 && h == 1024 {
                if use_fa4_f16_pro {
                    self.kernels.mxfp8_quant_k64(&self.stream, pos_emb.ptr(), pos_q.ptr(), pos_s.ptr(), n_pos, h, pos_s_k64.ptr(), m_pad_pos).map_err(|err| err.to_string())?;
                } else {
                    self.kernels.mxfp8_quant(&self.stream, pos_emb.ptr(), pos_q.ptr(), pos_s.ptr(), n_pos, h).map_err(|err| err.to_string())?;
                }
                for (li, layer) in self.weights.layers.iter().enumerate() {
                    if !use_ln_fuse || li == 0 {
                        self.kernels.layernorm_mxfp8_d1024_k64(&self.stream, x.ptr(), layer.norm_ff1_w.ptr(), layer.norm_ff1_b.ptr(), act_q.ptr(), a_s_dst, bt, eps, a_sk64, m_pad_bt).map_err(|err| err.to_string())?;
                    }
                    if use_bk64 {
                        if let (BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_256: ref bm, .. }, BarkLinear::Mxfp8 { s_k64: ref ws2, tma_64_128: ref bm2, .. }) = (&layer.ff1_w1, &layer.ff1_w2) {
                            self.kernels.mxfp8_tma64_silu_q(&self.stream, am1024_64_128.as_ref().unwrap(), bm, act_s_k64.ptr(), ws.ptr(), ff_q.ptr(), f_s_dst, ff_s_k64.ptr(), bt, inter, h).map_err(|err| err.to_string())?;
                            self.kernels.mxfp8_tma64_bf16(&self.stream, true, am4096_64_128.as_ref().unwrap(), bm2, ff_s_k64.ptr(), ws2.ptr(), x.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, h, inter, 0.5).map_err(|err| err.to_string())?;
                        } else { return Err("expected Mxfp8".into()); }
                    } else {
                        self.run_mxfp8_tma_silu_q_ex(&layer.ff1_w1, &am1024_128, &am1024_64, act_q.ptr(), act_s.ptr(), ff_q.ptr(), ff_s.ptr(), bt, inter, h, fp8_mode, use_m129)?;
                        self.run_mxfp8_tma_ex(&layer.ff1_w2, &am4096_128, &am4096_64, ff_q.ptr(), ff_s.ptr(), x.ptr(), bt, h, inter, 0.5, fp8_mode, use_m129)?;
                    }

                    self.kernels.layernorm_mxfp8_d1024_k64(&self.stream, x.ptr(), layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), act_q.ptr(), a_s_dst, bt, eps, a_sk64, m_pad_bt).map_err(|err| err.to_string())?;
                    if let Some(ref qkv) = layer.qkv_mxfp8 {
                        if use_fa4_f16_pro {
                            self.kernels.mxfp8_tma64_qkv_f16(&self.stream, am1024_64_128.as_ref().unwrap(), &qkv.tma_64_128, act_s_k64.ptr(), qkv.s_k64.ptr(), q.ptr(), k.ptr(), v.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, 3 * h, h).map_err(|err| err.to_string())?;
                        } else if use_bk64 {
                            self.kernels.mxfp8_tma64_qkv(&self.stream, am1024_64_128.as_ref().unwrap(), &qkv.tma_64_128, act_s_k64.ptr(), qkv.s_k64.ptr(), q.ptr(), k.ptr(), v.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, 3 * h, h).map_err(|err| err.to_string())?;
                        } else if use_m129 && bt == 129 && fp8_mode == 0 {
                            self.kernels.mxfp8_tma_m129_qkv(&self.stream, &am1024_128, &qkv.tma_64, act_q.ptr(), act_s.ptr(), qkv.s.ptr(), q.ptr(), k.ptr(), v.ptr(), bt, 3 * h, h).map_err(|err| err.to_string())?;
                        } else {
                            let pick = Self::pick_tma_variant(bt, 3 * h, h, fp8_mode);
                            let (qp, am, bm) = match pick {
                                4 => (4, &am1024_64, &qkv.tma_64),
                                3 => (3, &am1024_64, &qkv.tma_128),
                                6 => (6, &am1024_128, &qkv.tma_64),
                                _ => (1, &am1024_128, &qkv.tma_128),
                            };
                            self.kernels.mxfp8_tma_qkv(&self.stream, qp, am, bm, act_s.ptr(), qkv.s.ptr(), q.ptr(), k.ptr(), v.ptr(), bt, 3 * h, h).map_err(|err| err.to_string())?;
                        }
                    }
                    if use_fa4_f16_pro {
                        if let BarkLinear::Mxfp8 { s_k64: ref ws, .. } = layer.rel_k_proj {
                            self.kernels.mxfp8_tma64_64x64_f16(&self.stream, pm1024_64_64.as_ref().unwrap(), rel_k_maps_64[li].as_ref().unwrap(), pos_s_k64.ptr(), ws.ptr(), rel_k.ptr(), sk_part.ptr(), sk_cnt.ptr(), n_pos, h, h).map_err(|err| err.to_string())?;
                        } else { return Err("expected Mxfp8".into()); }
                        self.kernels.rel_fa4_f16(&self.stream, 1, q.ptr(), k.ptr(), v.ptr(), rel_k.ptr(), layer.bias_u_f16.ptr(), layer.bias_v_f16.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), act_q.ptr(), a_s_dst, a_sk64, m_pad_bt, t3, vt3, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                    } else {
                    self.run_mxfp8_tma(&layer.rel_k_proj, &pm1024_128, &pm1024_64, pos_s.ptr(), rel_k.ptr(), n_pos, h, h, 0.0, fp8_mode)?;
                    if fa_mode_pro == 5 {
                        self.kernels.rel_fa4_hmma_tma_b128_k64(&self.stream, true, q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), act_q.ptr(), act_s.ptr(), t3, vt3, nh, scale_log2e, batch, a_sk64, m_pad_bt).map_err(|err| err.to_string())?;
                    } else if fa_mode_pro >= 2 {
                        self.kernels.fa4_pack_kvr(&self.stream, k.ptr(), v.ptr(), rel_k.ptr(), fa4_k_q.as_ref().unwrap().ptr(), fa4_k_s.as_ref().unwrap().ptr(), fa4_v_q.as_ref().unwrap().ptr(), fa4_v_lv.as_ref().unwrap().ptr(), fa4_v_iv.as_ref().unwrap().ptr(), fa4_r_q.as_ref().unwrap().ptr(), fa4_r_s.as_ref().unwrap().ptr(), t3, vt3, t_pad, nh, batch).map_err(|err| err.to_string())?;
                        let use_b16 = fa_mode_pro == 4 || (fa_mode_pro == 2 && batch == 1 && vt3 <= 160);
                        if use_b16 {
                            self.kernels.rel_fa4_qmma_b16(&self.stream, true, q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_k_q.as_ref().unwrap().ptr(), fa4_k_s.as_ref().unwrap().ptr(), fa4_v_q.as_ref().unwrap().ptr(), fa4_v_lv.as_ref().unwrap().ptr(), fa4_v_iv.as_ref().unwrap().ptr(), fa4_r_q.as_ref().unwrap().ptr(), fa4_r_s.as_ref().unwrap().ptr(), act_q.ptr(), act_s.ptr(), t3, vt3, t_pad, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                        } else {
                            self.kernels.rel_fa4_qmma_tma_b128(&self.stream, true, q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), fa4_k_s.as_ref().unwrap().ptr(), fa4_v_lv.as_ref().unwrap().ptr(), fa4_v_iv.as_ref().unwrap().ptr(), fa4_r_s.as_ref().unwrap().ptr(), act_q.ptr(), act_s.ptr(), t3, vt3, t_pad, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                        }
                        if use_bk64 {
                            self.kernels.pack_sf_k64(&self.stream, act_s.ptr(), act_s_k64.ptr(), bt, m_pad_bt, h).map_err(|err| err.to_string())?;
                        }
                    } else if fa_mode_pro == 1 {
                        self.kernels.rel_flash_attn_fused_bd_mxfp8_k64(&self.stream, q.ptr(), k.ptr(), v.ptr(), rel_k.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), act_q.ptr(), act_s.ptr(), t3, vt3, nh, scale_log2e, batch, a_sk64, m_pad_bt).map_err(|err| err.to_string())?;
                    } else {
                        self.kernels.rel_bd_hmma_b(&self.stream, q.ptr(), layer.bias_v.ptr(), rel_k.ptr(), bd_raw.ptr(), t3, vt3, nh, batch).map_err(|err| err.to_string())?;
                        self.kernels.rel_flash_attn_b(&self.stream, q.ptr(), k.ptr(), v.ptr(), layer.bias_u.ptr(), bd_raw.ptr(), norm.ptr(), t3, vt3, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                        self.kernels.mxfp8_quant_k64(&self.stream, norm.ptr(), act_q.ptr(), act_s.ptr(), bt, h, a_sk64, m_pad_bt).map_err(|err| err.to_string())?;
                    }
                    }
                    if use_bk64 {
                        if let BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_128: ref bm, .. } = layer.o_proj {
                            self.kernels.mxfp8_tma64_bf16(&self.stream, true, am1024_64_128.as_ref().unwrap(), bm, act_s_k64.ptr(), ws.ptr(), x.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, h, h, 1.0).map_err(|err| err.to_string())?;
                        } else { return Err("expected Mxfp8".into()); }
                    } else {
                        self.run_mxfp8_tma_ex(&layer.o_proj, &am1024_128, &am1024_64, act_q.ptr(), act_s.ptr(), x.ptr(), bt, h, h, 1.0, fp8_mode, use_m129)?;
                    }

                    self.kernels.layernorm_mxfp8_d1024_k64(&self.stream, x.ptr(), layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), act_q.ptr(), a_s_dst, bt, eps, a_sk64, m_pad_bt).map_err(|err| err.to_string())?;
                    let use_pw1_glu = use_bk64 && use_glu_v3 == 1 && Self::pw1_glu() && conv_k == 9 && h.is_multiple_of(128) && (bt.div_ceil(128) * (h / 64)).is_multiple_of(48);
                    if use_pw1_glu {
                        if let BarkLinear::Mxfp8 { ref q, s_k64: ref ws, .. } = layer.conv_pw1 {
                            let bm64 = BarkSm120Kernels::encode_tma_map_64(q.ptr(), 2 * h, h, 64).map_err(|err| err.to_string())?;
                            self.kernels.mxfp8_tma64_128x64_glu(&self.stream, am1024_64_128.as_ref().unwrap(), &bm64, act_s_k64.ptr(), ws.ptr(), conv_u.ptr(), bt, h, h).map_err(|err| err.to_string())?;
                        } else { return Err("expected Mxfp8".into()); }
                        self.kernels.glu_fast_128x64_pregated_mxfp8(&self.stream, conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), act_q.ptr(), a_s_dst, a_sk64, t3, vt3, h, batch, m_pad_bt).map_err(|err| err.to_string())?;
                    } else {
                    if use_glu_v3 == 2 {
                        let (ws, t64) = match &layer.conv_pw1 {
                            BarkLinear::Mxfp8 { s, tma_64, .. } => (s.ptr(), tma_64),
                            BarkLinear::Mxfp8Slice { s_ptr, tma_64, .. } => (*s_ptr, tma_64),
                            _ => return Err("expected Mxfp8 linear".into()),
                        };
                        self.kernels.mxfp8_tma_128x64_glu(&self.stream, &am1024_128, t64, act_s.ptr(), ws, conv_u.ptr(), bt, h, h).map_err(|err| err.to_string())?;
                    } else if use_bk64 {
                        if let BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_128: ref bm, .. } = layer.conv_pw1 {
                            self.kernels.mxfp8_tma64_bf16(&self.stream, false, am1024_64_128.as_ref().unwrap(), bm, act_s_k64.ptr(), ws.ptr(), conv_u.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, 2 * h, h, 0.0).map_err(|err| err.to_string())?;
                        } else { return Err("expected Mxfp8".into()); }
                    } else {
                        self.run_mxfp8_tma_ex(&layer.conv_pw1, &am1024_128, &am1024_64, act_q.ptr(), act_s.ptr(), conv_u.ptr(), bt, 2 * h, h, 0.0, fp8_mode, use_m129)?;
                    }
                    if use_glu_v3 == 1 && conv_k == 9 && h.is_multiple_of(128) {
                        self.kernels.glu_fast_128x64_mxfp8(&self.stream, conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), act_q.ptr(), a_s_dst, a_sk64, t3, vt3, h, batch, m_pad_bt).map_err(|err| err.to_string())?;
                    } else if use_glu_v3 > 0 {
                        self.kernels.glu_conv_dw_bn_silu_fused_v3_k64(&self.stream, conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), act_q.ptr(), act_s.ptr(), t3, vt3, h, conv_k, batch, 1, use_glu_v3 == 2, a_sk64, m_pad_bt).map_err(|err| err.to_string())?;
                    } else if use_glu_v2 {
                        self.kernels.glu_conv_dw_bn_silu_fused_v2(&self.stream, conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), act_q.ptr(), act_s.ptr(), t3, vt3, h, conv_k, batch).map_err(|err| err.to_string())?;
                        if use_bk64 {
                            self.kernels.pack_sf_k64(&self.stream, act_s.ptr(), act_s_k64.ptr(), bt, m_pad_bt, h).map_err(|err| err.to_string())?;
                        }
                    } else {
                        self.kernels.glu_conv_dw_bn_silu_fused(&self.stream, conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), act_q.ptr(), act_s.ptr(), t3, vt3, h, conv_k, batch).map_err(|err| err.to_string())?;
                        if use_bk64 {
                            self.kernels.pack_sf_k64(&self.stream, act_s.ptr(), act_s_k64.ptr(), bt, m_pad_bt, h).map_err(|err| err.to_string())?;
                        }
                    }
                    }
                    if use_bk64 {
                        if let BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_128: ref bm, .. } = layer.conv_pw2 {
                            self.kernels.mxfp8_tma64_bf16(&self.stream, true, am1024_64_128.as_ref().unwrap(), bm, act_s_k64.ptr(), ws.ptr(), x.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, h, h, 1.0).map_err(|err| err.to_string())?;
                        } else { return Err("expected Mxfp8".into()); }
                    } else {
                        self.run_mxfp8_tma_ex(&layer.conv_pw2, &am1024_128, &am1024_64, act_q.ptr(), act_s.ptr(), x.ptr(), bt, h, h, 1.0, fp8_mode, use_m129)?;
                    }

                    self.kernels.layernorm_mxfp8_d1024_k64(&self.stream, x.ptr(), layer.norm_ff2_w.ptr(), layer.norm_ff2_b.ptr(), act_q.ptr(), a_s_dst, bt, eps, a_sk64, m_pad_bt).map_err(|err| err.to_string())?;
                    if use_bk64 {
                        if let (BarkLinear::Mxfp8 { s_k64: ref ws, tma_64_256: ref bm, .. }, BarkLinear::Mxfp8 { s_k64: ref ws2, tma_64_128: ref bm2, .. }) = (&layer.ff2_w1, &layer.ff2_w2) {
                            self.kernels.mxfp8_tma64_silu_q(&self.stream, am1024_64_128.as_ref().unwrap(), bm, act_s_k64.ptr(), ws.ptr(), ff_q.ptr(), f_s_dst, ff_s_k64.ptr(), bt, inter, h).map_err(|err| err.to_string())?;
                            self.kernels.mxfp8_tma64_bf16(&self.stream, true, am4096_64_128.as_ref().unwrap(), bm2, ff_s_k64.ptr(), ws2.ptr(), x.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, h, inter, 0.5).map_err(|err| err.to_string())?;
                        } else { return Err("expected Mxfp8".into()); }
                    } else {
                        self.run_mxfp8_tma_silu_q_ex(&layer.ff2_w1, &am1024_128, &am1024_64, act_q.ptr(), act_s.ptr(), ff_q.ptr(), ff_s.ptr(), bt, inter, h, fp8_mode, use_m129)?;
                        self.run_mxfp8_tma_ex(&layer.ff2_w2, &am4096_128, &am4096_64, ff_q.ptr(), ff_s.ptr(), x.ptr(), bt, h, inter, 0.5, fp8_mode, use_m129)?;
                    }
                    if use_ln_fuse && li + 1 < self.weights.layers.len() {
                        let nxt = &self.weights.layers[li + 1];
                        self.kernels.layernorm_out_ff1_mxfp8_d1024_k64(&self.stream, x.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), nxt.norm_ff1_w.ptr(), nxt.norm_ff1_b.ptr(), act_q.ptr(), a_s_dst, bt, eps, a_sk64, m_pad_bt).map_err(|err| err.to_string())?;
                    } else {
                        self.kernels.layernorm_bf16_d1024_inplace(&self.stream, x.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), bt, eps).map_err(|err| err.to_string())?;
                    }
                }
            } else {
                let is_l2_f16 = self.format == BarkFormat::BarkLevelsPlus
                    && self.precision == BarkPrecision::Native
                    && l2_mode >= 0;
                let l2_fuse = is_l2_f16 && use_ln_fuse && h == 1024;
                let use_l2_tma = l2_fuse
                    && Self::l2_tma()
                    && l2_mode == 0
                    && bt >= 256
                    && h.is_multiple_of(256)
                    && inter.is_multiple_of(256)
                    && bt.div_ceil(128) * inter.div_ceil(128) <= 16384;
                let use_l2_fa4_f16 = fa_mode == 6 && use_l2_tma && nh * 128 == h;
                let l2_amap = if use_l2_tma { Some(BarkSm120Kernels::encode_tma_map_128_nol2(l2_a_f16.ptr(), bt, h * 2, 128).map_err(|err| err.to_string())?) } else { None };
                let l2_fmap = if use_l2_tma { Some(BarkSm120Kernels::encode_tma_map_128_nol2(ff_h.ptr(), bt, inter * 2, 128).map_err(|err| err.to_string())?) } else { None };
                let l2_pmap = if use_l2_fa4_f16 { Some(BarkSm120Kernels::encode_tma_map_128_nol2(l2_pos_f16.ptr(), n_pos, h * 2, 128).map_err(|err| err.to_string())?) } else { None };
                if is_l2_f16 {
                    self.kernels.bf16_to_fp16(&self.stream, pos_emb.ptr(), l2_pos_f16.ptr(), n_pos * h).map_err(|err| err.to_string())?;
                }
                if l2_fuse {
                    let l0 = &self.weights.layers[0];
                    self.kernels.layernorm_bf16_fp16_d1024(&self.stream, x.ptr(), l0.norm_ff1_w.ptr(), l0.norm_ff1_b.ptr(), l2_a_f16.ptr(), bt, eps).map_err(|err| err.to_string())?;
                }
                for (li, layer) in self.weights.layers.iter().enumerate() {
                    if use_l2_tma {
                        let amap = l2_amap.as_ref().unwrap();
                        let fmap = l2_fmap.as_ref().unwrap();
                        let get_l2 = |lin: &BarkLinear| -> Result<(u64, u64, usize), String> {
                            if let BarkLinear::Levels2 { w_k64: Some(ref wk), ref lut_prmt4, lut_stride_u4, .. } = lin {
                                Ok((wk.ptr(), lut_prmt4.ptr(), *lut_stride_u4))
                            } else { Err("expected Levels2 w_k64".into()) }
                        };
                        let (w, lp, ls) = get_l2(&layer.ff1_w1)?;
                        self.kernels.levels2_tma_silu16(&self.stream, amap, w, lp, ls, ff_h.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, inter, h).map_err(|err| err.to_string())?;
                        let (w, lp, ls) = get_l2(&layer.ff1_w2)?;
                        self.kernels.levels2_tma_bf16(&self.stream, true, fmap, w, lp, ls, x.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, h, inter, 0.5).map_err(|err| err.to_string())?;
                        self.kernels.layernorm_bf16_fp16_d1024(&self.stream, x.ptr(), layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), l2_a_f16.ptr(), bt, eps).map_err(|err| err.to_string())?;
                        if let Some(ref ql2) = layer.qkv_l2 {
                            if use_l2_fa4_f16 {
                                self.kernels.levels2_tma_qkv_f16(&self.stream, amap, ql2.w_k64.ptr(), ql2.lut_prmt4.ptr(), ql2.lut_stride_u4, q.ptr(), k.ptr(), v.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, 3 * h, h).map_err(|err| err.to_string())?;
                            } else {
                                self.kernels.levels2_tma_qkv(&self.stream, amap, ql2.w_k64.ptr(), ql2.lut_prmt4.ptr(), ql2.lut_stride_u4, q.ptr(), k.ptr(), v.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, 3 * h, h).map_err(|err| err.to_string())?;
                            }
                        } else {
                            for (lin, dst) in [(&layer.q_proj, q.ptr()), (&layer.k_proj, k.ptr()), (&layer.v_proj, v.ptr())] {
                                let (w, lp, ls) = get_l2(lin)?;
                                self.kernels.levels2_tma_bf16(&self.stream, true, amap, w, lp, ls, dst, sk_part.ptr(), sk_cnt.ptr(), bt, h, h, 0.0).map_err(|err| err.to_string())?;
                            }
                        }
                        if use_l2_fa4_f16 {
                            let (w, lp, ls) = get_l2(&layer.rel_k_proj)?;
                            self.kernels.levels2_tma_f16(&self.stream, l2_pmap.as_ref().unwrap(), w, lp, ls, rel_k.ptr(), sk_part.ptr(), sk_cnt.ptr(), n_pos, h, h).map_err(|err| err.to_string())?;
                            self.kernels.rel_fa4_f16(&self.stream, 2, q.ptr(), k.ptr(), v.ptr(), rel_k.ptr(), layer.bias_u_f16.ptr(), layer.bias_v_f16.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), l2_a_f16.ptr(), 0, 0, 0, t3, vt3, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                        } else {
                        if let BarkLinear::Levels2 { ref packed, ref lut_prmt4, lut_stride_u4, .. } = layer.rel_k_proj {
                            self.kernels.levels2_prmt_gemm(&self.stream, l2_mode.max(0), l2_pos_f16.ptr(), packed.ptr(), lut_prmt4.ptr(), lut_stride_u4, rel_k.ptr(), n_pos, h, h, ACT_NONE).map_err(|err| err.to_string())?;
                        }
                        if fa_mode == 5 {
                            self.kernels.rel_fa4_hmma_tma_b128(&self.stream, false, q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), norm.ptr(), 0, t3, vt3, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                        } else if fa_mode >= 2 {
                            self.kernels.fa4_pack_kvr(&self.stream, k.ptr(), v.ptr(), rel_k.ptr(), fa4_k_q.as_ref().unwrap().ptr(), fa4_k_s.as_ref().unwrap().ptr(), fa4_v_q.as_ref().unwrap().ptr(), fa4_v_lv.as_ref().unwrap().ptr(), fa4_v_iv.as_ref().unwrap().ptr(), fa4_r_q.as_ref().unwrap().ptr(), fa4_r_s.as_ref().unwrap().ptr(), t3, vt3, t_pad, nh, batch).map_err(|err| err.to_string())?;
                            let use_b16 = fa_mode == 4 || (fa_mode == 2 && batch == 1 && vt3 <= 160);
                            if use_b16 {
                                self.kernels.rel_fa4_qmma_b16(&self.stream, false, q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_k_q.as_ref().unwrap().ptr(), fa4_k_s.as_ref().unwrap().ptr(), fa4_v_q.as_ref().unwrap().ptr(), fa4_v_lv.as_ref().unwrap().ptr(), fa4_v_iv.as_ref().unwrap().ptr(), fa4_r_q.as_ref().unwrap().ptr(), fa4_r_s.as_ref().unwrap().ptr(), norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                            } else {
                                self.kernels.rel_fa4_qmma_tma_b128(&self.stream, false, q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), fa4_k_s.as_ref().unwrap().ptr(), fa4_v_lv.as_ref().unwrap().ptr(), fa4_v_iv.as_ref().unwrap().ptr(), fa4_r_s.as_ref().unwrap().ptr(), norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                            }
                        } else if fa_mode == 1 {
                            self.kernels.rel_flash_attn_fused_bd_bf16(&self.stream, q.ptr(), k.ptr(), v.ptr(), rel_k.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), norm.ptr(), t3, vt3, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                        } else {
                            self.kernels.rel_bd_hmma_b(&self.stream, q.ptr(), layer.bias_v.ptr(), rel_k.ptr(), bd_raw.ptr(), t3, vt3, nh, batch).map_err(|err| err.to_string())?;
                            self.kernels.rel_flash_attn_b(&self.stream, q.ptr(), k.ptr(), v.ptr(), layer.bias_u.ptr(), bd_raw.ptr(), norm.ptr(), t3, vt3, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                        }
                        self.kernels.bf16_to_fp16(&self.stream, norm.ptr(), l2_a_f16.ptr(), bt * h).map_err(|err| err.to_string())?;
                        }
                        let (w, lp, ls) = get_l2(&layer.o_proj)?;
                        self.kernels.levels2_tma_bf16(&self.stream, true, amap, w, lp, ls, x.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, h, h, 1.0).map_err(|err| err.to_string())?;
                        self.kernels.layernorm_bf16_fp16_d1024(&self.stream, x.ptr(), layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), l2_a_f16.ptr(), bt, eps).map_err(|err| err.to_string())?;
                        let (w, lp, ls) = get_l2(&layer.conv_pw1)?;
                        if Self::pw1_glu() && conv_k == 9 && h.is_multiple_of(128) && (bt.div_ceil(128) * (h / 64)).is_multiple_of(48) {
                            self.kernels.levels2_tma_128x64_glu(&self.stream, amap, w, lp, ls, conv_u.ptr(), bt, h, h).map_err(|err| err.to_string())?;
                            self.kernels.glu_fast_128x64_pregated_f16(&self.stream, conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), l2_a_f16.ptr(), t3, vt3, h, batch).map_err(|err| err.to_string())?;
                        } else {
                            self.kernels.levels2_tma_bf16(&self.stream, false, amap, w, lp, ls, conv_u.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, 2 * h, h, 0.0).map_err(|err| err.to_string())?;
                            if conv_k == 9 && h.is_multiple_of(128) {
                                self.kernels.glu_fast_128x64_f16(&self.stream, conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), l2_a_f16.ptr(), t3, vt3, h, batch).map_err(|err| err.to_string())?;
                            } else {
                                self.kernels.glu_conv_dw_bn_silu_fused_v3(&self.stream, conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), l2_a_f16.ptr(), 0, t3, vt3, h, conv_k, batch, 2, false).map_err(|err| err.to_string())?;
                            }
                        }
                        let (w, lp, ls) = get_l2(&layer.conv_pw2)?;
                        self.kernels.levels2_tma_bf16(&self.stream, true, amap, w, lp, ls, x.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, h, h, 1.0).map_err(|err| err.to_string())?;
                        self.kernels.layernorm_bf16_fp16_d1024(&self.stream, x.ptr(), layer.norm_ff2_w.ptr(), layer.norm_ff2_b.ptr(), l2_a_f16.ptr(), bt, eps).map_err(|err| err.to_string())?;
                        let (w, lp, ls) = get_l2(&layer.ff2_w1)?;
                        self.kernels.levels2_tma_silu16(&self.stream, amap, w, lp, ls, ff_h.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, inter, h).map_err(|err| err.to_string())?;
                        let (w, lp, ls) = get_l2(&layer.ff2_w2)?;
                        self.kernels.levels2_tma_bf16(&self.stream, true, fmap, w, lp, ls, x.ptr(), sk_part.ptr(), sk_cnt.ptr(), bt, h, inter, 0.5).map_err(|err| err.to_string())?;
                        if li + 1 < self.weights.layers.len() {
                            let nxt = &self.weights.layers[li + 1];
                            self.kernels.resid_ln_out_ff1_fp16_d1024(&self.stream, x.ptr(), 0, layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), nxt.norm_ff1_w.ptr(), nxt.norm_ff1_b.ptr(), l2_a_f16.ptr(), bt, 0.0, eps).map_err(|err| err.to_string())?;
                        } else {
                            self.kernels.layernorm_bf16_d1024_inplace(&self.stream, x.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), bt, eps).map_err(|err| err.to_string())?;
                        }
                        continue;
                    }
                    if l2_fuse {
                        let run_l2 = |lin: &BarkLinear, a_f16: u64, c: u64, m: usize, n: usize, kk: usize, act: i32| -> Result<(), String> {
                            if let BarkLinear::Levels2 { ref packed, ref lut_prmt4, lut_stride_u4, .. } = lin {
                                self.kernels.levels2_prmt_gemm(&self.stream, l2_mode.max(0), a_f16, packed.ptr(), lut_prmt4.ptr(), *lut_stride_u4, c, m, n, kk, act).map_err(|err| err.to_string())
                            } else {
                                Err("expected Levels2 linear".into())
                            }
                        };
                        run_l2(&layer.ff1_w1, l2_a_f16.ptr(), ff_h.ptr(), bt, inter, h, ACT_SILU_FP16)?;
                        run_l2(&layer.ff1_w2, ff_h.ptr(), tmp_d.ptr(), bt, h, inter, ACT_NONE)?;
                        self.kernels.residual_scale_layernorm_fp16_d1024(&self.stream, x.ptr(), tmp_d.ptr(), layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), l2_a_f16.ptr(), bt, 0.5, eps).map_err(|err| err.to_string())?;
                        run_l2(&layer.q_proj, l2_a_f16.ptr(), q.ptr(), bt, h, h, ACT_NONE)?;
                        run_l2(&layer.k_proj, l2_a_f16.ptr(), k.ptr(), bt, h, h, ACT_NONE)?;
                        run_l2(&layer.v_proj, l2_a_f16.ptr(), v.ptr(), bt, h, h, ACT_NONE)?;
                        run_l2(&layer.rel_k_proj, l2_pos_f16.ptr(), rel_k.ptr(), n_pos, h, h, ACT_NONE)?;
                        if fa_mode == 5 {
                            self.kernels.rel_fa4_hmma_tma_b128(&self.stream, false, q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), norm.ptr(), 0, t3, vt3, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                        } else if fa_mode >= 2 {
                            self.kernels.fa4_pack_kvr(&self.stream, k.ptr(), v.ptr(), rel_k.ptr(), fa4_k_q.as_ref().unwrap().ptr(), fa4_k_s.as_ref().unwrap().ptr(), fa4_v_q.as_ref().unwrap().ptr(), fa4_v_lv.as_ref().unwrap().ptr(), fa4_v_iv.as_ref().unwrap().ptr(), fa4_r_q.as_ref().unwrap().ptr(), fa4_r_s.as_ref().unwrap().ptr(), t3, vt3, t_pad, nh, batch).map_err(|err| err.to_string())?;
                            let use_b16 = fa_mode == 4 || (fa_mode == 2 && batch == 1 && vt3 <= 160);
                            if use_b16 {
                                self.kernels.rel_fa4_qmma_b16(&self.stream, false, q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_k_q.as_ref().unwrap().ptr(), fa4_k_s.as_ref().unwrap().ptr(), fa4_v_q.as_ref().unwrap().ptr(), fa4_v_lv.as_ref().unwrap().ptr(), fa4_v_iv.as_ref().unwrap().ptr(), fa4_r_q.as_ref().unwrap().ptr(), fa4_r_s.as_ref().unwrap().ptr(), norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                            } else {
                                self.kernels.rel_fa4_qmma_tma_b128(&self.stream, false, q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), fa4_k_s.as_ref().unwrap().ptr(), fa4_v_lv.as_ref().unwrap().ptr(), fa4_v_iv.as_ref().unwrap().ptr(), fa4_r_s.as_ref().unwrap().ptr(), norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                            }
                        } else if fa_mode == 1 {
                            self.kernels.rel_flash_attn_fused_bd_bf16(&self.stream, q.ptr(), k.ptr(), v.ptr(), rel_k.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), norm.ptr(), t3, vt3, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                        } else {
                            self.kernels.rel_bd_hmma_b(&self.stream, q.ptr(), layer.bias_v.ptr(), rel_k.ptr(), bd_raw.ptr(), t3, vt3, nh, batch).map_err(|err| err.to_string())?;
                            self.kernels.rel_flash_attn_b(&self.stream, q.ptr(), k.ptr(), v.ptr(), layer.bias_u.ptr(), bd_raw.ptr(), norm.ptr(), t3, vt3, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                        }
                        self.kernels.bf16_to_fp16(&self.stream, norm.ptr(), l2_a_f16.ptr(), bt * h).map_err(|err| err.to_string())?;
                        run_l2(&layer.o_proj, l2_a_f16.ptr(), tmp_d.ptr(), bt, h, h, ACT_NONE)?;
                        self.kernels.residual_scale_layernorm_fp16_d1024(&self.stream, x.ptr(), tmp_d.ptr(), layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), l2_a_f16.ptr(), bt, 1.0, eps).map_err(|err| err.to_string())?;
                        run_l2(&layer.conv_pw1, l2_a_f16.ptr(), conv_u.ptr(), bt, 2 * h, h, ACT_NONE)?;
                        self.kernels.glu_conv_dw_bn_silu_fused_v3(&self.stream, conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), l2_a_f16.ptr(), 0, t3, vt3, h, conv_k, batch, 2, false).map_err(|err| err.to_string())?;
                        run_l2(&layer.conv_pw2, l2_a_f16.ptr(), tmp_d.ptr(), bt, h, h, ACT_NONE)?;
                        self.kernels.residual_scale_layernorm_fp16_d1024(&self.stream, x.ptr(), tmp_d.ptr(), layer.norm_ff2_w.ptr(), layer.norm_ff2_b.ptr(), l2_a_f16.ptr(), bt, 1.0, eps).map_err(|err| err.to_string())?;
                        run_l2(&layer.ff2_w1, l2_a_f16.ptr(), ff_h.ptr(), bt, inter, h, ACT_SILU_FP16)?;
                        run_l2(&layer.ff2_w2, ff_h.ptr(), tmp_d.ptr(), bt, h, inter, ACT_NONE)?;
                        if li + 1 < self.weights.layers.len() {
                            let nxt = &self.weights.layers[li + 1];
                            self.kernels.resid_ln_out_ff1_fp16_d1024(&self.stream, x.ptr(), tmp_d.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), nxt.norm_ff1_w.ptr(), nxt.norm_ff1_b.ptr(), l2_a_f16.ptr(), bt, 0.5, eps).map_err(|err| err.to_string())?;
                        } else {
                            self.kernels.residual_scale_layernorm(&self.stream, x.ptr(), tmp_d.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), x.ptr(), bt, h, 0.5, eps).map_err(|err| err.to_string())?;
                        }
                        continue;
                    }
                    self.kernels.layernorm(&self.stream, x.ptr(), layer.norm_ff1_w.ptr(), layer.norm_ff1_b.ptr(), norm.ptr(), bt, h, eps).map_err(|err| err.to_string())?;
                    run_lin_b(&layer.ff1_w1, norm.ptr(), ff_h.ptr(), bt, inter, h, ACT_SILU)?;
                    run_lin_b(&layer.ff1_w2, ff_h.ptr(), tmp_d.ptr(), bt, h, inter, ACT_NONE)?;
                    self.kernels.residual_scale_layernorm(&self.stream, x.ptr(), tmp_d.ptr(), layer.norm_att_w.ptr(), layer.norm_att_b.ptr(), norm.ptr(), bt, h, 0.5, eps).map_err(|err| err.to_string())?;
                    if self.precision == BarkPrecision::Mxfp8 {
                        self.kernels.mxfp8_quant(&self.stream, norm.ptr(), act_q.ptr(), act_s.ptr(), bt, h).map_err(|err| err.to_string())?;
                    } else if is_l2_f16 {
                        self.kernels.bf16_to_fp16(&self.stream, norm.ptr(), l2_a_f16.ptr(), bt * h).map_err(|err| err.to_string())?;
                    }
                    run_lin_preq_b(&layer.q_proj, norm.ptr(), q.ptr(), bt, h, h, ACT_NONE)?;
                    run_lin_preq_b(&layer.k_proj, norm.ptr(), k.ptr(), bt, h, h, ACT_NONE)?;
                    run_lin_preq_b(&layer.v_proj, norm.ptr(), v.ptr(), bt, h, h, ACT_NONE)?;
                    if is_l2_f16 {
                        if let BarkLinear::Levels2 { ref packed, ref lut_prmt4, lut_stride_u4, .. } = layer.rel_k_proj {
                            self.kernels.levels2_prmt_gemm(&self.stream, l2_mode.max(0), l2_pos_f16.ptr(), packed.ptr(), lut_prmt4.ptr(), lut_stride_u4, rel_k.ptr(), n_pos, h, h, ACT_NONE).map_err(|err| err.to_string())?;
                        } else {
                            run_lin_b(&layer.rel_k_proj, pos_emb.ptr(), rel_k.ptr(), n_pos, h, h, ACT_NONE)?;
                        }
                    } else {
                        run_lin_b(&layer.rel_k_proj, pos_emb.ptr(), rel_k.ptr(), n_pos, h, h, ACT_NONE)?;
                    }
                    if fa_mode == 5 {
                        self.kernels.rel_fa4_hmma_tma_b128(&self.stream, false, q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), norm.ptr(), 0, t3, vt3, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                    } else if fa_mode >= 2 {
                        self.kernels.fa4_pack_kvr(&self.stream, k.ptr(), v.ptr(), rel_k.ptr(), fa4_k_q.as_ref().unwrap().ptr(), fa4_k_s.as_ref().unwrap().ptr(), fa4_v_q.as_ref().unwrap().ptr(), fa4_v_lv.as_ref().unwrap().ptr(), fa4_v_iv.as_ref().unwrap().ptr(), fa4_r_q.as_ref().unwrap().ptr(), fa4_r_s.as_ref().unwrap().ptr(), t3, vt3, t_pad, nh, batch).map_err(|err| err.to_string())?;
                        let use_b16 = fa_mode == 4 || (fa_mode == 2 && batch == 1 && vt3 <= 160);
                        if use_b16 {
                            self.kernels.rel_fa4_qmma_b16(&self.stream, false, q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_k_q.as_ref().unwrap().ptr(), fa4_k_s.as_ref().unwrap().ptr(), fa4_v_q.as_ref().unwrap().ptr(), fa4_v_lv.as_ref().unwrap().ptr(), fa4_v_iv.as_ref().unwrap().ptr(), fa4_r_q.as_ref().unwrap().ptr(), fa4_r_s.as_ref().unwrap().ptr(), norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                        } else {
                            self.kernels.rel_fa4_qmma_tma_b128(&self.stream, false, q.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), fa4_km.as_ref().unwrap(), fa4_vm.as_ref().unwrap(), fa4_rm.as_ref().unwrap(), fa4_k_s.as_ref().unwrap().ptr(), fa4_v_lv.as_ref().unwrap().ptr(), fa4_v_iv.as_ref().unwrap().ptr(), fa4_r_s.as_ref().unwrap().ptr(), norm.ptr(), 0, t3, vt3, t_pad, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                        }
                    } else if fa_mode == 1 {
                        self.kernels.rel_flash_attn_fused_bd_bf16(&self.stream, q.ptr(), k.ptr(), v.ptr(), rel_k.ptr(), layer.bias_u.ptr(), layer.bias_v.ptr(), norm.ptr(), t3, vt3, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                    } else {
                        self.kernels.rel_bd_hmma_b(&self.stream, q.ptr(), layer.bias_v.ptr(), rel_k.ptr(), bd_raw.ptr(), t3, vt3, nh, batch).map_err(|err| err.to_string())?;
                        self.kernels.rel_flash_attn_b(&self.stream, q.ptr(), k.ptr(), v.ptr(), layer.bias_u.ptr(), bd_raw.ptr(), norm.ptr(), t3, vt3, nh, scale_log2e, batch).map_err(|err| err.to_string())?;
                    }
                    run_lin_b(&layer.o_proj, norm.ptr(), tmp_d.ptr(), bt, h, h, ACT_NONE)?;
                    self.kernels.residual_scale_layernorm(&self.stream, x.ptr(), tmp_d.ptr(), layer.norm_conv_w.ptr(), layer.norm_conv_b.ptr(), norm.ptr(), bt, h, 1.0, eps).map_err(|err| err.to_string())?;
                    run_lin_b(&layer.conv_pw1, norm.ptr(), conv_u.ptr(), bt, 2 * h, h, ACT_NONE)?;
                    if use_glu_v3 > 0 {
                        self.kernels.glu_conv_dw_bn_silu_fused_v3(&self.stream, conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), norm.ptr(), 0, t3, vt3, h, conv_k, batch, 0, false).map_err(|err| err.to_string())?;
                    } else if use_glu_v2 {
                        self.kernels.glu_conv_dw_bn_silu_fused_v2(&self.stream, conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), norm.ptr(), 0, t3, vt3, h, conv_k, batch).map_err(|err| err.to_string())?;
                    } else {
                        self.kernels.glu_conv_dw_bn_silu_fused(&self.stream, conv_u.ptr(), layer.conv_dw.ptr(), layer.bn_scale.ptr(), layer.bn_bias.ptr(), norm.ptr(), 0, t3, vt3, h, conv_k, batch).map_err(|err| err.to_string())?;
                    }
                    run_lin_b(&layer.conv_pw2, norm.ptr(), tmp_d.ptr(), bt, h, h, ACT_NONE)?;
                    self.kernels.residual_scale_layernorm(&self.stream, x.ptr(), tmp_d.ptr(), layer.norm_ff2_w.ptr(), layer.norm_ff2_b.ptr(), norm.ptr(), bt, h, 1.0, eps).map_err(|err| err.to_string())?;
                    run_lin_b(&layer.ff2_w1, norm.ptr(), ff_h.ptr(), bt, inter, h, ACT_SILU)?;
                    run_lin_b(&layer.ff2_w2, ff_h.ptr(), tmp_d.ptr(), bt, h, inter, ACT_NONE)?;
                    self.kernels.residual_scale_layernorm(&self.stream, x.ptr(), tmp_d.ptr(), layer.norm_out_w.ptr(), layer.norm_out_b.ptr(), x.ptr(), bt, h, 0.5, eps).map_err(|err| err.to_string())?;
                }
            }
            if (sub_fp8 & 4) != 0 {
                if let Some(ref ep) = self.weights.decoder.enc_proj_mxfp8 {
                    let am = BarkSm120Kernels::encode_tma_map_128(act_q.ptr(), bt, h, 64).map_err(|err| err.to_string())?;
                    self.kernels.mxfp8_quant(&self.stream, x.ptr(), act_q.ptr(), act_s.ptr(), bt, h).map_err(|err| err.to_string())?;
                    self.kernels.mxfp8_tma_bias(&self.stream, 3, &am, &ep.tma_128, act_s.ptr(), ep.s.ptr(), self.weights.decoder.enc_proj_b.ptr(), enc_proj.ptr(), bt, hd, h).map_err(|err| err.to_string())?;
                } else {
                    self.kernels.bf16_gemm(&self.stream, x.ptr(), self.weights.decoder.enc_proj_w.ptr(), self.weights.decoder.enc_proj_b.ptr(), enc_proj.ptr(), bt, hd, h, ACT_BIAS).map_err(|err| err.to_string())?;
                }
            } else if Self::sub_f16() && bt.div_ceil(128) * hd.div_ceil(128) >= 48 {
                self.kernels.bf16_to_fp16(&self.stream, x.ptr(), l2_a_f16.ptr(), bt * h).map_err(|err| err.to_string())?;
                if Self::f16_tma() {
                    self.kernels.f16_tma_128_3s(&self.stream, true, l2_a_f16.ptr(), self.weights.decoder.enc_proj_w_f16.ptr(), self.weights.decoder.enc_proj_b.ptr(), enc_proj.ptr(), self.scratch.sk_part.ptr(), self.scratch.sk_cnt.ptr(), bt, hd, h, ACT_BIAS, false).map_err(|err| err.to_string())?;
                } else {
                    self.kernels.f16_pure_gemm_128(&self.stream, l2_a_f16.ptr(), self.weights.decoder.enc_proj_w_f16.ptr(), self.weights.decoder.enc_proj_b.ptr(), enc_proj.ptr(), bt, hd, h, ACT_BIAS, false).map_err(|err| err.to_string())?;
                }
            } else {
                self.kernels.bf16_gemm(&self.stream, x.ptr(), self.weights.decoder.enc_proj_w.ptr(), self.weights.decoder.enc_proj_b.ptr(), enc_proj.ptr(), bt, hd, h, ACT_BIAS).map_err(|err| err.to_string())?;
            }
            self.ev_enc_end.record(&self.stream).map_err(|err| err.to_string())?;

            if use_imma_batch_dec {
                let i8 = self.weights.decoder.i8.as_ref().unwrap();
                let ws = imma_ws.as_ref().unwrap();
                nemochonk_cuda::memcpy_h2d_async(ws.ptr(), self.scratch.zero_hdr.as_ptr(), 64, Some(&self.stream)).map_err(|err| err.to_string())?;
                self.kernels.tdt_greedy_decode_i8_batch_imma(
                    &self.stream,
                    enc_proj.ptr(),
                    t3,
                    vt3,
                    hd,
                    self.config.vocab_size,
                    self.config.blank_token_id,
                    &self.config.durations,
                    self.config.max_symbols_per_step,
                    max_out,
                    i8.ptrs_dev.ptr(),
                    ws.ptr(),
                    b_toks.ptr(),
                    b_frms.ptr(),
                    b_durs.ptr(),
                    b_cnts.ptr(),
                    batch,
                ).map_err(|err| err.to_string())?;
                if iter == 0 {
                    self.stream.synchronize().map_err(|err| err.to_string())?;
                    let mut cb = [0u8; 4];
                    nemochonk_cuda::memcpy_dtoh_async(cb.as_mut_ptr(), b_cnts.ptr(), 4, Some(&self.stream)).map_err(|err| err.to_string())?;
                    self.stream.synchronize().map_err(|err| err.to_string())?;
                    let n_out = (i32::from_le_bytes(cb).max(0) as usize).min(max_out);
                    let mut tr = vec![0u8; n_out * 4];
                    if n_out > 0 {
                        nemochonk_cuda::memcpy_dtoh_async(tr.as_mut_ptr(), b_toks.ptr(), n_out * 4, Some(&self.stream)).map_err(|err| err.to_string())?;
                        self.stream.synchronize().map_err(|err| err.to_string())?;
                    }
                    item0_ids = tr.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                    item0_text = self.vocab.decode_ids(&item0_ids);
                }
            } else if use_batched_dec {
                let i8 = self.weights.decoder.i8.as_ref().unwrap();
                self.kernels.tdt_greedy_decode_i8_batched(
                    &self.stream,
                    enc_proj.ptr(),
                    t3,
                    vt3,
                    hd,
                    self.config.vocab_size,
                    self.config.blank_token_id,
                    &self.config.durations,
                    self.config.max_symbols_per_step,
                    max_out,
                    i8.ptrs_dev.ptr(),
                    b_toks.ptr(),
                    b_frms.ptr(),
                    b_durs.ptr(),
                    b_cnts.ptr(),
                    batch,
                ).map_err(|err| err.to_string())?;
                if iter == 0 {
                    self.stream.synchronize().map_err(|err| err.to_string())?;
                    let mut cb = [0u8; 4];
                    nemochonk_cuda::memcpy_dtoh_async(cb.as_mut_ptr(), b_cnts.ptr(), 4, Some(&self.stream)).map_err(|err| err.to_string())?;
                    self.stream.synchronize().map_err(|err| err.to_string())?;
                    let n_out = (i32::from_le_bytes(cb).max(0) as usize).min(max_out);
                    let mut tr = vec![0u8; n_out * 4];
                    if n_out > 0 {
                        nemochonk_cuda::memcpy_dtoh_async(tr.as_mut_ptr(), b_toks.ptr(), n_out * 4, Some(&self.stream)).map_err(|err| err.to_string())?;
                        self.stream.synchronize().map_err(|err| err.to_string())?;
                    }
                    item0_ids = tr.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                    item0_text = self.vocab.decode_ids(&item0_ids);
                }
            } else {
            for bi in 0..batch {
                nemochonk_cuda::memcpy_h2d_async(self.scratch.tdt_ws.ptr(), self.scratch.zero_hdr.as_ptr(), 64, Some(&self.stream)).map_err(|err| err.to_string())?;
                let ep_ptr = enc_proj.ptr() + (bi * t3 * hd * 2) as u64;
                self.launch_tdt_decode_ptr(ep_ptr, vt3, max_out)?;
                if iter == 0 && bi == 0 {
                    self.stream.synchronize().map_err(|err| err.to_string())?;
                    let mut cb = [0u8; 4];
                    nemochonk_cuda::memcpy_dtoh_async(cb.as_mut_ptr(), self.scratch.tdt_count.ptr(), 4, Some(&self.stream)).map_err(|err| err.to_string())?;
                    self.stream.synchronize().map_err(|err| err.to_string())?;
                    let n_out = (i32::from_le_bytes(cb).max(0) as usize).min(max_out);
                    let mut tr = vec![0u8; n_out * 4];
                    if n_out > 0 {
                        nemochonk_cuda::memcpy_dtoh_async(tr.as_mut_ptr(), self.scratch.tdt_tokens.ptr(), n_out * 4, Some(&self.stream)).map_err(|err| err.to_string())?;
                        self.stream.synchronize().map_err(|err| err.to_string())?;
                    }
                    item0_ids = tr.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                    item0_text = self.vocab.decode_ids(&item0_ids);
                }
            }
            }
            self.ev_dec_end.record(&self.stream).map_err(|err| err.to_string())?;
            self.stream.synchronize().map_err(|err| err.to_string())?;
            if iter >= 1 {
                enc_times.push(Event::elapsed_ms(&self.ev_start, &self.ev_enc_end).map_err(|err| err.to_string())? as f64);
                dec_times.push(Event::elapsed_ms(&self.ev_enc_end, &self.ev_dec_end).map_err(|err| err.to_string())? as f64);
                tot_times.push(t_wall.elapsed().as_secs_f64() * 1000.0);
            }
        }
        enc_times.sort_by(|x, y| x.partial_cmp(y).unwrap());
        dec_times.sort_by(|x, y| x.partial_cmp(y).unwrap());
        tot_times.sort_by(|x, y| x.partial_cmp(y).unwrap());
        Ok((enc_times[1], dec_times[1], tot_times[1], item0_text, item0_ids))
    }

    /// Per-projection and per-layer NVFP4 -> MXFP8 sensitivity sweep on `pcm_10s`.
    /// Loads a shadow MXFP8 `BarkWeights` copy (~724 MB) and swaps individual projection
    /// groups or layers in-place to pinpoint exact sources of cosine/token drift.
    pub fn sweep_nvfp4_sensitivity(
        &mut self,
        model_dir: &Path,
        pcm_10s: &[f32],
        ref_ep: &[f32],
        ref_ids: &[u32],
    ) -> Result<(), String> {
        if self.precision != BarkPrecision::Nvfp4 {
            return Err("sweep_nvfp4_sensitivity requires BarkPrecision::Nvfp4".into());
        }
        let mut mx_weights = BarkWeights::load(
            model_dir,
            &self.config,
            BarkFormat::SafetensorsPro,
            BarkPrecision::Mxfp8,
            &self.kernels,
            &self.stream,
        )?;
        let n_layers = self.weights.layers.len();
        let cos_and_max = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut mx = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                let d = (x - y).abs();
                if d > mx { mx = d; }
            }
            let c = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 0.0 };
            (c, mx)
        };
        let swap_proj = |a: &mut crate::weights::EncoderLayerWeights, b: &mut crate::weights::EncoderLayerWeights, tag: &str| {
            match tag {
                "ff1" => { std::mem::swap(&mut a.ff1_w1, &mut b.ff1_w1); std::mem::swap(&mut a.ff1_w2, &mut b.ff1_w2); }
                "ff2" => { std::mem::swap(&mut a.ff2_w1, &mut b.ff2_w1); std::mem::swap(&mut a.ff2_w2, &mut b.ff2_w2); }
                "qkv" => {
                    std::mem::swap(&mut a.q_proj, &mut b.q_proj);
                    std::mem::swap(&mut a.k_proj, &mut b.k_proj);
                    std::mem::swap(&mut a.v_proj, &mut b.v_proj);
                    std::mem::swap(&mut a.qkv_mxfp8, &mut b.qkv_mxfp8);
                    std::mem::swap(&mut a.qkv_nvfp4, &mut b.qkv_nvfp4);
                }
                "rel_k" => std::mem::swap(&mut a.rel_k_proj, &mut b.rel_k_proj),
                "o_proj" => std::mem::swap(&mut a.o_proj, &mut b.o_proj),
                "conv_pw1" => std::mem::swap(&mut a.conv_pw1, &mut b.conv_pw1),
                "conv_pw2" => std::mem::swap(&mut a.conv_pw2, &mut b.conv_pw2),
                _ => {}
            }
        };
        let all_tags = ["ff1", "ff2", "qkv", "rel_k", "o_proj", "conv_pw1", "conv_pw2"];
        let prev_graph = self.use_cuda_graph;
        self.use_cuda_graph = false;
        let eval_case = |eng: &mut Self, label: &str| -> Result<(), String> {
            let (ep, _t, enc_ms) = eng.encode_pcm_debug(pcm_10s)?;
            let (cos, max_abs) = cos_and_max(&ep, ref_ep);
            let r = eng.transcribe_pcm_single_pass(pcm_10s)?;
            let got_ids: Vec<u32> = r.tokens.iter().map(|t| t.id).collect();
            let exact = got_ids == ref_ids;
            println!(
                "  {label:14} cos={cos:.6} max_abs={max_abs:7.4} exact={exact:<5} n_tok={:2}/{} enc={enc_ms:.3}ms",
                got_ids.len(), ref_ids.len()
            );
            Ok(())
        };
        println!(
            "=== NVFP4 Sensitivity Sweep (mode={}, rht16={}, h64={}, o_direct={}, o_dx={}, ff_dx={}, conv_dx={}) ===",
            self.weights.nvfp4_mode.as_str(),
            BarkPrecision::nvfp4_rht16(),
            BarkPrecision::nvfp4_h64(),
            BarkPrecision::nvfp4_o_direct(),
            BarkPrecision::nvfp4_o_dx(),
            BarkPrecision::nvfp4_ff_dx(),
            BarkPrecision::nvfp4_conv_dx(),
        );
        eval_case(self, "ALL_NVFP4")?;
        let groups: &[(&str, &[&str])] = &[
            ("mx_ff1", &["ff1"]),
            ("mx_ff2", &["ff2"]),
            ("mx_qkv", &["qkv"]),
            ("mx_rel_k", &["rel_k"]),
            ("mx_o_proj", &["o_proj"]),
            ("mx_conv_pw1", &["conv_pw1"]),
            ("mx_conv_pw2", &["conv_pw2"]),
            ("mx_all_attn", &["qkv", "rel_k", "o_proj"]),
            ("mx_all_conv", &["conv_pw1", "conv_pw2"]),
            ("mx_all_ffn", &["ff1", "ff2"]),
        ];
        for &(name, tags) in groups {
            for li in 0..n_layers {
                for &t in tags { swap_proj(&mut self.weights.layers[li], &mut mx_weights.layers[li], t); }
            }
            eval_case(self, name)?;
            for li in 0..n_layers {
                for &t in tags { swap_proj(&mut self.weights.layers[li], &mut mx_weights.layers[li], t); }
            }
        }
        if std::env::var("BARK_SENS_LAYERS").as_deref() != Ok("0") {
            println!("--- Per-layer NVFP4 -> MXFP8 ---");
            for li in 0..n_layers {
                for &t in &all_tags { swap_proj(&mut self.weights.layers[li], &mut mx_weights.layers[li], t); }
                eval_case(self, &format!("mx_L{li:02}"))?;
                for &t in &all_tags { swap_proj(&mut self.weights.layers[li], &mut mx_weights.layers[li], t); }
            }
        }
        for li in 0..n_layers {
            for &t in &all_tags { swap_proj(&mut self.weights.layers[li], &mut mx_weights.layers[li], t); }
        }
        eval_case(self, "ALL_MXFP8")?;
        for li in 0..n_layers {
            for &t in &all_tags { swap_proj(&mut self.weights.layers[li], &mut mx_weights.layers[li], t); }
        }
        self.use_cuda_graph = prev_graph;
        Ok(())
    }
}
