//! Per-phase timing and engine statistics.

use std::time::Duration;

#[derive(Debug, Clone, Copy)]
pub enum Phase {
    DenseTrunk,
    VramMoe,
    PcieDmaWait,
    NvmeWait,
    RouterNorm,
    MtpDraft,
    MtpVerify,
}

pub const NUM_PHASES: usize = 7;

#[derive(Debug, Clone)]
pub struct Profiler {
    pub enabled: bool,
    ms: [f64; NUM_PHASES],
    pub mtp_drafts: u64,
    pub mtp_accepted: u64,
    pub mtp_rounds: u64,
    pub decode_tokens: u64,
    pub prefill_tokens: u64,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub total_secs: f64,
    pub vram_free_min: usize,
    pub ram_avail_min: u64,
}

impl Profiler {
    pub fn new(enabled: bool) -> Self {
        let free = nemochonk_cuda::mem_get_info().map(|(f, _)| f).unwrap_or(0);
        let ram = nemochonk_cuda::mem_available_bytes().unwrap_or(0) as u64;
        Profiler {
            enabled,
            ms: [0.0; NUM_PHASES],
            mtp_drafts: 0,
            mtp_accepted: 0,
            mtp_rounds: 0,
            decode_tokens: 0,
            prefill_tokens: 0,
            prefill_secs: 0.0,
            decode_secs: 0.0,
            total_secs: 0.0,
            vram_free_min: free,
            ram_avail_min: ram,
        }
    }
    pub fn add(&mut self, phase: Phase, d: Duration) {
        self.ms[phase as usize] += d.as_secs_f64() * 1000.0;
    }
    pub fn phase_ms(&self, phase: Phase) -> f64 {
        self.ms[phase as usize]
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
