//! Pure-Rust WAV loader + exact Parakeet/Bark-3.0 log-mel spectrogram frontend.
//!
//! Matches `transformers.ParakeetFeatureExtractor` and `bark_coreml.py`'s `Frontend`:
//! - Optional `0.25 s` (`4000` samples @ 16 kHz) leading zero silence (evaluated Bark-3.0 setting)
//! - Pre-emphasis `0.97`: `y[0] = x[0]`, `y[t] = x[t] - 0.97 * x[t-1]`
//! - Centered constant zero-padding `(256, 256)` for `n_fft = 512`, `hop_length = 160`
//! - Symmetric Hann window `win_length = 400` (`periodic=False`), centered at offset `56`
//! - Exact radix-2 RFFT-512 (computed in `f64` for < 1e-6 parity with NumPy/PyTorch)
//! - Slaney-scale, Slaney-area-normalized mel filterbank `[128, 257]` (`0..8000 Hz`)
//! - `ln(power @ mel^T + 2^-24)`
//! - Per-mel-bin Bessel-corrected (`N - 1`) normalization over `[0, valid_frames)` with `eps = 1e-5`
//! - Frames `t >= valid_frames` zeroed.

use std::f64::consts::PI;
use std::fs;
use std::path::Path;

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 512;
pub const N_BINS: usize = N_FFT / 2 + 1;
pub const WIN_LENGTH: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 128;
pub const PREEMPH: f32 = 0.97;
pub const LOG_ZERO_GUARD: f32 = 1.0 / (1u32 << 24) as f32; // 2^-24
pub const NORM_EPS: f32 = 1e-5;
pub const DEFAULT_LEADING_PAD_SAMPLES: usize = 4000; // 0.25 s @ 16 kHz

#[derive(Debug, Clone)]
pub struct WavAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Load a RIFF/WAVE file (`pcm_s16le`, `pcm_s24le`, `pcm_s32le`, or `ieee_float32`),
/// downmixing multi-channel audio to mono `f32` in `[-1, 1]`.
pub fn load_wav(path: &Path) -> Result<WavAudio, String> {
    let data = fs::read(path).map_err(|e| format!("read WAV {}: {e}", path.display()))?;
    parse_wav_bytes(&data)
}

/// Parse WAV bytes directly from memory (useful for HTTP `/v1/audio/transcriptions`).
pub fn parse_wav_bytes(data: &[u8]) -> Result<WavAudio, String> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("invalid WAV header (expected RIFF/WAVE)".into());
    }
    let mut pos = 12usize;
    let mut fmt_code: u16 = 0;
    let mut channels: usize = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut have_fmt = false;
    let mut audio_slice: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(data.len());
        let chunk = &data[pos..end];
        if id == b"fmt " {
            if chunk.len() < 16 {
                return Err("truncated WAV fmt chunk".into());
            }
            fmt_code = u16::from_le_bytes(chunk[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(chunk[2..4].try_into().unwrap()) as usize;
            sample_rate = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(chunk[14..16].try_into().unwrap());
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): read SubFormat GUID first two bytes.
            if fmt_code == 0xFFFE && chunk.len() >= 26 {
                fmt_code = u16::from_le_bytes(chunk[24..26].try_into().unwrap());
            }
            have_fmt = true;
        } else if id == b"data" {
            audio_slice = Some(chunk);
            break;
        }
        pos = end + (size & 1);
    }

    if !have_fmt {
        return Err("WAV missing fmt chunk".into());
    }
    let raw = audio_slice.ok_or_else(|| "WAV missing data chunk".to_string())?;
    if channels == 0 || sample_rate == 0 {
        return Err("WAV has zero channels or sample_rate".into());
    }

    let bytes_per_sample = (bits_per_sample / 8) as usize;
    let frame_bytes = channels * bytes_per_sample;
    if frame_bytes == 0 {
        return Err("WAV has invalid bits_per_sample".into());
    }
    let n_frames = raw.len() / frame_bytes;
    let mut out = Vec::with_capacity(n_frames);
    let inv_ch = 1.0f32 / (channels as f32);

    match (fmt_code, bits_per_sample) {
        (1, 16) => {
            for f in 0..n_frames {
                let mut sum = 0.0f32;
                let base = f * frame_bytes;
                for c in 0..channels {
                    let s = i16::from_le_bytes([raw[base + 2 * c], raw[base + 2 * c + 1]]);
                    sum += s as f32 / 32768.0;
                }
                out.push(sum * inv_ch);
            }
        }
        (1, 24) => {
            for f in 0..n_frames {
                let mut sum = 0.0f32;
                let base = f * frame_bytes;
                for c in 0..channels {
                    let p = base + 3 * c;
                    let raw24 = ((raw[p] as i32) << 8)
                        | ((raw[p + 1] as i32) << 16)
                        | ((raw[p + 2] as i32) << 24);
                    sum += (raw24 >> 8) as f32 / 8_388_608.0;
                }
                out.push(sum * inv_ch);
            }
        }
        (1, 32) => {
            for f in 0..n_frames {
                let mut sum = 0.0f32;
                let base = f * frame_bytes;
                for c in 0..channels {
                    let p = base + 4 * c;
                    let s = i32::from_le_bytes(raw[p..p + 4].try_into().unwrap());
                    sum += s as f32 / 2_147_483_648.0;
                }
                out.push(sum * inv_ch);
            }
        }
        (3, 32) => {
            for f in 0..n_frames {
                let mut sum = 0.0f32;
                let base = f * frame_bytes;
                for c in 0..channels {
                    let p = base + 4 * c;
                    let s = f32::from_le_bytes(raw[p..p + 4].try_into().unwrap());
                    sum += s;
                }
                out.push(sum * inv_ch);
            }
        }
        _ => {
            return Err(format!(
                "unsupported WAV format_code={fmt_code} bits={bits_per_sample}"
            ));
        }
    }

    Ok(WavAudio {
        samples: out,
        sample_rate,
    })
}

/// Linearly resample mono audio to `dst_sr` (zero-copy clone when `src_sr == dst_sr`).
pub fn resample_linear(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = src_sr as f64 / dst_sr as f64;
    let out_len = ((samples.len() as f64) / ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let s0 = samples[idx.min(samples.len() - 1)];
        let s1 = samples[(idx + 1).min(samples.len() - 1)];
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

#[derive(Debug, Clone)]
pub struct LogMelFeatures {
    /// Row-major `[n_frames, 128]`.
    pub data: Vec<f32>,
    pub n_frames: usize,
    pub valid_frames: usize,
}

/// Precomputed Slaney mel filterbank, centered Hann window, and radix-2 FFT twiddles.
pub struct MelFrontend {
    /// Flattened `[128, 257]` (`mel_filters[m * 257 + k]`).
    pub mel_filters: Vec<f32>,
    /// Compact non-zero spans `(start_bin, end_bin)` per mel band for fast dot product.
    mel_spans: [(usize, usize); N_MELS],
    /// Centered symmetric Hann window of length `512` (non-zero in `56..456`).
    window: [f64; N_FFT],
    /// Precomputed bit-reversal permutation for `N_FFT = 512`.
    bit_rev: [u16; N_FFT],
    /// Precomputed radix-2 twiddles (`cos`, `sin`) per stage.
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
}

impl MelFrontend {
    pub fn window_f32(&self) -> Vec<f32> {
        self.window.iter().map(|&v| v as f32).collect()
    }
    pub fn tw_re_f32(&self) -> Vec<f32> {
        self.tw_re.iter().map(|&v| v as f32).collect()
    }
    pub fn tw_im_f32(&self) -> Vec<f32> {
        self.tw_im.iter().map(|&v| v as f32).collect()
    }
}

impl Default for MelFrontend {
    fn default() -> Self {
        Self::new()
    }
}

impl MelFrontend {
    pub fn new() -> Self {
        let mel_filters = build_slaney_mel_filters(SAMPLE_RATE, N_FFT, N_MELS);
        let mut mel_spans = [(0usize, 0usize); N_MELS];
        for (m, span) in mel_spans.iter_mut().enumerate() {
            let row = &mel_filters[m * N_BINS..(m + 1) * N_BINS];
            let mut s = N_BINS;
            let mut e = 0usize;
            for (k, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    if s == N_BINS {
                        s = k;
                    }
                    e = k + 1;
                }
            }
            *span = if s < e { (s, e) } else { (0, 0) };
        }

        let mut window = [0.0f64; N_FFT];
        let off = (N_FFT - WIN_LENGTH) / 2;
        for i in 0..WIN_LENGTH {
            // Symmetric Hann window matching np.hanning(400) / torch.hann_window(400, periodic=False).
            let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / (WIN_LENGTH - 1) as f64).cos();
            window[off + i] = w as f32 as f64;
        }

        let mut bit_rev = [0u16; N_FFT];
        let log_n = N_FFT.trailing_zeros();
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = (i.reverse_bits() >> (usize::BITS - log_n)) as u16;
        }

        let mut tw_re = Vec::with_capacity(N_FFT);
        let mut tw_im = Vec::with_capacity(N_FFT);
        let mut len = 2usize;
        while len <= N_FFT {
            let half = len / 2;
            let ang_step = -2.0 * PI / (len as f64);
            for k in 0..half {
                let ang = ang_step * (k as f64);
                tw_re.push(ang.cos());
                tw_im.push(ang.sin());
            }
            len <<= 1;
        }

        Self {
            mel_filters,
            mel_spans,
            window,
            bit_rev,
            tw_re,
            tw_im,
        }
    }

    #[inline]
    fn fft512(&self, re: &mut [f64; N_FFT], im: &mut [f64; N_FFT]) {
        for i in 0..N_FFT {
            let j = self.bit_rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        let mut tw_off = 0usize;
        while len <= N_FFT {
            let half = len / 2;
            let mut start = 0usize;
            while start < N_FFT {
                for k in 0..half {
                    let wr = self.tw_re[tw_off + k];
                    let wi = self.tw_im[tw_off + k];
                    let i0 = start + k;
                    let i1 = i0 + half;
                    let tr = wr * re[i1] - wi * im[i1];
                    let ti = wr * im[i1] + wi * re[i1];
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                }
                start += len;
            }
            tw_off += half;
            len <<= 1;
        }
    }

    /// Extract normalized `[n_frames, 128]` log-mel features from `pcm_16k`
    /// after prepending `leading_pad_samples` zeros (pass `DEFAULT_LEADING_PAD_SAMPLES = 4000`
    /// for evaluated Bark-3.0 parity, or `0` if already padded).
    pub fn extract(&self, pcm_16k: &[f32], leading_pad_samples: usize) -> LogMelFeatures {
        let total_len = leading_pad_samples + pcm_16k.len();
        if total_len == 0 {
            return LogMelFeatures {
                data: Vec::new(),
                n_frames: 0,
                valid_frames: 0,
            };
        }

        // Pre-emphasis on padded waveform.
        let mut pre = vec![0.0f32; total_len];
        for (i, &s) in pcm_16k.iter().enumerate() {
            let idx = leading_pad_samples + i;
            if idx == 0 {
                pre[0] = s;
            } else {
                let prev = if i == 0 { 0.0 } else { pcm_16k[i - 1] };
                pre[idx] = s - PREEMPH * prev;
            }
        }

        let pad = N_FFT / 2;
        let padded_len = total_len + 2 * pad;
        let n_frames = 1 + (padded_len - N_FFT) / HOP_LENGTH;
        let valid_frames = total_len / HOP_LENGTH;

        let mut feats = vec![0.0f32; n_frames * N_MELS];
        let mut re = [0.0f64; N_FFT];
        let mut im = [0.0f64; N_FFT];
        let mut power = [0.0f32; N_BINS];

        for t in 0..n_frames {
            let base = t * HOP_LENGTH;
            for i in 0..N_FFT {
                let src_idx = base + i;
                let sample = if src_idx >= pad && src_idx < pad + total_len {
                    pre[src_idx - pad] as f64
                } else {
                    0.0
                };
                re[i] = sample * self.window[i];
                im[i] = 0.0;
            }
            self.fft512(&mut re, &mut im);
            for k in 0..N_BINS {
                let r = re[k];
                let ii = im[k];
                power[k] = (r * r + ii * ii) as f32;
            }
            let out_row = &mut feats[t * N_MELS..(t + 1) * N_MELS];
            for (m, dst) in out_row.iter_mut().enumerate() {
                let (ks, ke) = self.mel_spans[m];
                let wrow = &self.mel_filters[m * N_BINS..];
                let mut acc = 0.0f32;
                for k in ks..ke {
                    acc += power[k] * wrow[k];
                }
                *dst = (acc + LOG_ZERO_GUARD).ln();
            }
        }

        // Per-feature Bessel-corrected (N - 1) normalization over [0, valid_frames).
        if valid_frames > 0 {
            let inv_n = 1.0f32 / (valid_frames as f32);
            let denom = (valid_frames.saturating_sub(1)).max(1) as f32;
            for m in 0..N_MELS {
                let mut sum = 0.0f32;
                for t in 0..valid_frames {
                    sum += feats[t * N_MELS + m];
                }
                let mean = sum * inv_n;
                let mut var_sum = 0.0f32;
                for t in 0..valid_frames {
                    let d = feats[t * N_MELS + m] - mean;
                    var_sum += d * d;
                }
                let std = (var_sum / denom).sqrt();
                let inv_std = 1.0f32 / (std + NORM_EPS);
                for t in 0..valid_frames {
                    feats[t * N_MELS + m] = (feats[t * N_MELS + m] - mean) * inv_std;
                }
            }
        }
        // Zero out any trailing invalid frames.
        for t in valid_frames..n_frames {
            let row = &mut feats[t * N_MELS..(t + 1) * N_MELS];
            row.fill(0.0);
        }

        LogMelFeatures {
            data: feats,
            n_frames,
            valid_frames,
        }
    }
}

/// Exact Slaney mel filterbank matching `librosa.filters.mel(..., norm="slaney")` to `3.7e-9`.
pub fn build_slaney_mel_filters(sr: usize, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let f_sp = 200.0f64 / 3.0f64;
    let min_log_hz = 1000.0f64;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0f64;

    let hz_to_mel = |f: f64| -> f64 {
        if f >= min_log_hz {
            min_log_mel + (f.max(1e-30) / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |m: f64| -> f64 {
        if m >= min_log_mel {
            min_log_hz * (logstep * (m - min_log_mel)).exp()
        } else {
            f_sp * m
        }
    };

    let n_bins = n_fft / 2 + 1;
    let fft_step = (sr as f64) / (n_fft as f64);
    let m_min = hz_to_mel(0.0);
    let m_max = hz_to_mel((sr as f64) * 0.5);
    let n_pts = n_mels + 2;
    let mut mel_f = vec![0.0f64; n_pts];
    for (i, slot) in mel_f.iter_mut().enumerate() {
        let m = m_min + (m_max - m_min) * (i as f64) / ((n_pts - 1) as f64);
        *slot = mel_to_hz(m);
    }

    let mut weights = vec![0.0f32; n_mels * n_bins];
    for i in 0..n_mels {
        let f0 = mel_f[i];
        let f1 = mel_f[i + 1];
        let f2 = mel_f[i + 2];
        let d_lo = f1 - f0;
        let d_hi = f2 - f1;
        let enorm = 2.0f64 / (f2 - f0);
        for k in 0..n_bins {
            let freq = (k as f64) * fft_step;
            let lower = (freq - f0) / d_lo;
            let upper = (f2 - freq) / d_hi;
            let w = lower.min(upper).max(0.0) * enorm;
            weights[i * n_bins + k] = w as f32;
        }
    }
    weights
}

/// Split long audio (> `max_s`) at the quietest 200 ms pause inside `[min_s, max_s]`,
/// matching `bark_coreml.py`'s `segments()`.
pub fn split_at_pauses(pcm_16k: &[f32], max_s: f64, min_s: f64) -> Vec<&[f32]> {
    let max_samples = (max_s * SAMPLE_RATE as f64) as usize;
    let min_samples = (min_s * SAMPLE_RATE as f64) as usize;
    if pcm_16k.len() <= max_samples || max_samples <= min_samples {
        return vec![pcm_16k];
    }
    let fr = SAMPLE_RATE / 100; // 10 ms frames
    let n_fr = pcm_16k.len() / fr;
    let mut energy = vec![0.0f32; n_fr];
    for (i, slot) in energy.iter_mut().enumerate() {
        let slice = &pcm_16k[i * fr..(i + 1) * fr];
        let sum: f32 = slice.iter().map(|&v| v * v).sum();
        *slot = sum / (fr as f32);
    }
    // 20-frame (200 ms) box smooth.
    let mut smooth = vec![0.0f32; n_fr];
    let win = 20usize;
    let half = win / 2;
    for (i, slot) in smooth.iter_mut().enumerate() {
        let lo = i.saturating_sub(half);
        let hi = (i + half).min(n_fr);
        let sum: f32 = energy[lo..hi].iter().sum();
        *slot = sum / ((win) as f32);
    }

    let mut out = Vec::new();
    let mut start = 0usize;
    while pcm_16k.len() - start > max_samples {
        let lo = (start + min_samples) / fr;
        let hi = ((start + max_samples) / fr).min(n_fr);
        let mut best_i = lo;
        let mut best_e = f32::INFINITY;
        for (i, &e) in smooth[lo..hi].iter().enumerate() {
            if e < best_e {
                best_e = e;
                best_i = lo + i;
            }
        }
        let cut = (best_i * fr + fr / 2).min(pcm_16k.len());
        out.push(&pcm_16k[start..cut]);
        start = cut;
    }
    if start < pcm_16k.len() {
        out.push(&pcm_16k[start..]);
    }
    out
}
