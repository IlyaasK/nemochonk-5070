//! `%smid` GPC/TPC Topology & Light-Load L2 Latency Probe (`GpuTopology`).
//!
//! Ported from Opus 5.6's `k_where` (`02_deepseek_nsa` §5.2).
//! On Blackwell SM120, blocks of a full-GPU launch dispatch deterministically
//! GPC by GPC (rising `%smid` within a GPC, dropping at each GPC boundary).
//! SMs inside harvested GPCs (fewer SMs) or late TPCs get measurably more L2 BW
//! and lower light-load read latency (`r = 0.84–0.90`).
//!
//! Cached once per device ordinal so runtime overhead is zero after init.

use crate::{CUdevice, DeviceBuf, Function, Result, Stream};
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

/// Cached per-device SM/GPC topology and light-load L2 read latencies.
#[derive(Debug, Clone)]
pub struct GpuTopology {
    pub num_blocks: usize,
    pub num_gpcs: usize,
    /// Physical `%smid` assigned to logical block index `b`.
    pub smid_of_block: Vec<u32>,
    /// Detected GPC index for logical block index `b`.
    pub gpc_of_block: Vec<u8>,
    /// Number of active SMs in each GPC.
    pub gpc_sm_counts: Vec<usize>,
    /// Light-load L2 read latency (cycles) measured on logical block index `b`.
    pub latency_clk_of_block: Vec<u32>,
}

static TOPO_CACHE: OnceLock<Mutex<[Option<GpuTopology>; 16]>> = OnceLock::new();

fn cache() -> &'static Mutex<[Option<GpuTopology>; 16]> {
    TOPO_CACHE.get_or_init(|| Mutex::new(std::array::from_fn(|_| None)))
}

impl GpuTopology {
    /// Return cached topology for `device_ordinal` if already probed.
    pub fn cached(device_ordinal: CUdevice) -> Option<Self> {
        let idx = usize::try_from(device_ordinal).ok()?;
        if idx >= 16 {
            return None;
        }
        cache().lock().ok()?[idx].clone()
    }

    /// Probe `%smid`, GPC boundaries, and light-load L2 read latency across all
    /// `num_sms` blocks using `sm120_gpu_topology_probe_kernel` (`engine_ops.cubin`).
    /// Cached once per device ordinal.
    pub fn probe_or_cached(
        device_ordinal: CUdevice,
        num_sms: usize,
        smax_bytes: i32,
        probe_fn: &Function,
        stream: &Stream,
    ) -> Result<Self> {
        let idx = usize::try_from(device_ordinal).unwrap_or(0).min(15);
        if let Some(existing) = cache().lock().unwrap()[idx].clone() {
            if existing.num_blocks == num_sms {
                return Ok(existing);
            }
        }
        let g = num_sms.max(1);
        let d_smids = DeviceBuf::alloc(g * 4)?;
        let d_lats = DeviceBuf::alloc(g * 4)?;
        // Small 4 MiB random buffer fits cleanly inside L2 for light-load read latency probe.
        let probe_elems = 1 << 20; // 4 MiB u32
        let d_l2 = DeviceBuf::alloc(probe_elems * 4)?;
        let mut h_init = vec![0u32; probe_elems];
        let mut x = 0x1234_5678_9ABC_DEF1u64;
        for v in &mut h_init {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *v = (x as u32) | 1;
        }
        d_l2.copy_from_host(unsafe {
            std::slice::from_raw_parts(h_init.as_ptr() as *const u8, h_init.len() * 4)
        })?;

        if smax_bytes > 0 {
            let _ = probe_fn.set_max_dynamic_shared(smax_bytes);
        }
        let mut p_sm = d_smids.ptr();
        let mut p_lat = d_lats.ptr();
        let mut p_l2 = d_l2.ptr();
        let mut p_mask = (probe_elems - 1) as u32;
        let mut params: [*mut c_void; 4] = [
            (&mut p_sm as *mut u64).cast(),
            (&mut p_lat as *mut u64).cast(),
            (&mut p_l2 as *mut u64).cast(),
            (&mut p_mask as *mut u32).cast(),
        ];
        probe_fn.launch(
            (g as u32, 1, 1),
            (256, 1, 1),
            smax_bytes.max(0) as u32,
            Some(stream),
            &mut params,
        )?;
        stream.synchronize()?;

        let mut smids = vec![0u32; g];
        let mut lats = vec![0u32; g];
        d_smids.copy_to_host(unsafe {
            std::slice::from_raw_parts_mut(smids.as_mut_ptr() as *mut u8, g * 4)
        })?;
        d_lats.copy_to_host(unsafe {
            std::slice::from_raw_parts_mut(lats.as_mut_ptr() as *mut u8, g * 4)
        })?;

        let mut gpc_of_block = vec![0u8; g];
        let mut cur_gpc = 0usize;
        for k in 1..g {
            if smids[k] < smids[k - 1] {
                cur_gpc += 1;
            }
            gpc_of_block[k] = cur_gpc as u8;
        }
        let num_gpcs = cur_gpc + 1;
        let mut gpc_sm_counts = vec![0usize; num_gpcs];
        for &gp in &gpc_of_block {
            gpc_sm_counts[gp as usize] += 1;
        }

        let topo = GpuTopology {
            num_blocks: g,
            num_gpcs,
            smid_of_block: smids,
            gpc_of_block,
            gpc_sm_counts,
            latency_clk_of_block: lats,
        };
        cache().lock().unwrap()[idx] = Some(topo.clone());
        Ok(topo)
    }

    /// Block indices ordered from fastest light-load L2 latency (and smaller
    /// harvested GPC tie-break) to slowest — ideal for assigning heaviest work
    /// units in persistent / sparse kernels.
    pub fn fast_sm_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.num_blocks).collect();
        order.sort_by_key(|&b| {
            let gpc_sz = self.gpc_sm_counts[self.gpc_of_block[b] as usize];
            (self.latency_clk_of_block[b], gpc_sz, b)
        });
        order
    }

    /// Compute per-block timing offsets directly from measured light-load L2 read
    /// latencies (centered at median, scaled by `ns_per_clk_or_weight`). Prefer this
    /// over monotonic TPC assumptions on GB205 where GPC latency is non-monotonic
    /// (GPC3 fastest 294-316 clk, GPC1 slowest 333-354 clk, 59.6 clk spread!).
    pub fn place_offsets_measured(&self, weight_per_clk: f64) -> Vec<f64> {
        if self.latency_clk_of_block.is_empty() {
            return Vec::new();
        }
        let mut sorted = self.latency_clk_of_block.clone();
        sorted.sort_unstable();
        let med = sorted[sorted.len() / 2] as f64;
        self.latency_clk_of_block
            .iter()
            .map(|&clk| (clk as f64 - med) * weight_per_clk)
            .collect()
    }

    /// Compute per-block timing offsets (`PlaceCost`-style) from GPC SM counts
    /// and intra-GPC position (calibrated per chip via `gb205_silicon_truth.md`).
    pub fn place_offsets(&self, tpc: f64, half: f64, small_gpc: f64) -> Vec<f64> {
        let full_gpc = self.gpc_sm_counts.iter().copied().max().unwrap_or(16);
        let mut pos_in_gpc = vec![0usize; self.num_gpcs];
        let mut out = vec![0.0f64; self.num_blocks];
        for (b, slot) in out.iter_mut().enumerate().take(self.num_blocks) {
            let g = self.gpc_of_block[b] as usize;
            let p = pos_in_gpc[g];
            pos_in_gpc[g] += 1;
            let q = p / 2; // TPC index inside GPC
            let is_small = self.gpc_sm_counts[g] < full_gpc;
            *slot = -tpc * ((q % 4) as f64)
                - half * ((q / 4) as f64)
                - if is_small { small_gpc } else { 0.0 };
        }
        out
    }

    /// True if GPC SM counts are asymmetric (e.g. GB202 `2×14 + 10×16`, or any
    /// harvested GB205 GPCs).
    pub fn has_asymmetric_gpcs(&self) -> bool {
        let Some(&first) = self.gpc_sm_counts.first() else {
            return false;
        };
        self.gpc_sm_counts.iter().any(|&c| c != first)
    }
}
