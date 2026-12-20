//! CUDA-event GPU phase timer + host wait timers, split by prefill/decode.

use crate::ops::EResult;
use nemochonk_cuda::{Event, Stream};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    DenseTrunk,
    VramMoe,
    PcieDmaWait,
    NvmeWait,
    RouterNorm,
    RouterHostWait,
    HostPrep,
    MtpDraft,
    MtpVerify,
}

pub const NUM_PHASES: usize = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Prefill = 0,
    Decode = 1,
}

#[derive(Debug, Clone)]
pub struct Profiler {
    pub enabled: bool,
    /// Only calibration needs per-slot latents; timing alone must not change the measured path.
    pub(crate) collect_saliency: bool,
    ms: [[f64; NUM_PHASES]; 2],
    stage: Stage,
    pub mtp_drafts: u64,
    pub mtp_accepted: u64,
    pub mtp_rounds: u64,
    pub decode_tokens: u64,
    pub prefill_tokens: u64,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub total_secs: f64,
    pub graph_capture: Duration,
    /// Net observed free-memory decrease across graph capture batches.
    pub graph_vram_delta: i64,
    pub vram_free_min: usize,
    pub ram_avail_min: u64,
}

impl Profiler {
    pub fn new(enabled: bool) -> Self {
        let free = nemochonk_cuda::mem_get_info().map(|(f, _)| f).unwrap_or(0);
        let ram = nemochonk_cuda::mem_available_bytes().unwrap_or(0) as u64;
        Profiler {
            enabled,
            collect_saliency: false,
            ms: [[0.0; NUM_PHASES]; 2],
            stage: Stage::Prefill,
            mtp_drafts: 0,
            mtp_accepted: 0,
            mtp_rounds: 0,
            decode_tokens: 0,
            prefill_tokens: 0,
            prefill_secs: 0.0,
            decode_secs: 0.0,
            total_secs: 0.0,
            graph_capture: Duration::ZERO,
            graph_vram_delta: 0,
            vram_free_min: free,
            ram_avail_min: ram,
        }
    }
    pub fn set_stage(&mut self, stage: Stage) {
        self.stage = stage;
    }
    pub fn stage(&self) -> Stage {
        self.stage
    }
    pub fn add(&mut self, phase: Phase, d: Duration) {
        self.ms[self.stage as usize][phase as usize] += d.as_secs_f64() * 1000.0;
    }
    pub fn phase_ms(&self, stage: Stage, phase: Phase) -> f64 {
        self.ms[stage as usize][phase as usize]
    }
    pub fn total_stage_ms(&self, stage: Stage) -> f64 {
        self.ms[stage as usize].iter().sum()
    }
    pub fn sample_headroom(&mut self) {
        if let Ok((free, _)) = nemochonk_cuda::mem_get_info() {
            self.vram_free_min = self.vram_free_min.min(free);
        }
        if let Ok(av) = nemochonk_cuda::mem_available_bytes() {
            self.ram_avail_min = self.ram_avail_min.min(av as u64);
        }
    }
    pub fn acceptance_rate(&self) -> f64 {
        if self.mtp_drafts == 0 {
            0.0
        } else {
            self.mtp_accepted as f64 / self.mtp_drafts as f64
        }
    }
}

/// Pre-allocated CUDA events for accurate per-segment GPU kernel timing.
/// Events are recorded on the compute stream; `flush` synchronizes once and
/// folds all completed segments into the profiler.
pub struct GpuTimers {
    events: Vec<Event>,
    cursor: usize,
    pairs: Vec<(Phase, usize, usize)>,
    max_pairs: usize,
}

impl GpuTimers {
    pub fn new(max_pairs: usize) -> EResult<GpuTimers> {
        let mut events = Vec::with_capacity(max_pairs * 2);
        for _ in 0..max_pairs * 2 {
            events.push(Event::new()?);
        }
        Ok(GpuTimers {
            events,
            cursor: 0,
            pairs: Vec::with_capacity(max_pairs),
            max_pairs,
        })
    }
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.pairs.clear();
        self.max_pairs = self.events.len() / 2;
    }
    pub fn begin(&mut self, stream: &Stream) -> Option<usize> {
        if self.pairs.len() >= self.max_pairs || self.cursor + 2 > self.events.len() {
            return None;
        }
        let idx = self.cursor;
        if self.events[idx].record(stream).is_err() {
            return None;
        }
        self.cursor += 1;
        Some(idx)
    }
    pub fn end(&mut self, phase: Phase, start: usize, stream: &Stream) {
        if self.cursor >= self.events.len() || self.pairs.len() >= self.max_pairs {
            return;
        }
        let idx = self.cursor;
        if self.events[idx].record(stream).is_ok() {
            self.cursor += 1;
            self.pairs.push((phase, start, idx));
        }
    }
    pub fn flush(&mut self, stream: &Stream, prof: &mut Profiler) -> EResult<()> {
        if self.pairs.is_empty() {
            self.cursor = 0;
            return Ok(());
        }
        if !prof.enabled {
            self.pairs.clear();
            self.cursor = 0;
            return Ok(());
        }
        stream.synchronize()?;
        for (phase, s, e) in self.pairs.drain(..) {
            let ms = Event::elapsed_ms(&self.events[s], &self.events[e])?;
            if ms.is_finite() && ms > 0.0 {
                prof.add(phase, Duration::from_secs_f64((ms as f64) / 1000.0));
            }
        }
        self.cursor = 0;
        Ok(())
    }
}
