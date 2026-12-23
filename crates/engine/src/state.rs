//! KV caches (NVFP4 K/V + FP8 indexer K), GDP recurrent states, and MTP rollback snapshots.

use crate::ops::{EngineOps, EResult, Gpu};
use nemochonk_cuda::{DeviceBuf, PinnedBuf};
use std::sync::Arc;

#[cfg(test)]
mod active_tests;

pub const DSA_MAIN_LAYERS: usize = 8;
pub const DSA_MTP_LAYER: usize = 8;
pub const GDP_LAYERS: usize = 32;
pub const MAX_VERIFY: usize = 8;
/// Number of saved rollback snapshots per GDP layer (`MAX_VERIFY - 1`):
/// row `M - 1` (last node) already resides in live GDP state when accepted!
pub const MAX_SNAPS: usize = MAX_VERIFY - 1;
pub const MAX_CONTEXT: usize = 1 << 20;
pub const COARSE_THRESHOLD: usize = 131_072;
pub const COARSE_BLOCK: usize = 32;
pub(crate) const STAGE_ROWS: usize = 48;
pub(crate) const STAGE_HALF_ROWS: usize = STAGE_ROWS / 2;
const STAGE_TOKENS: usize = STAGE_ROWS * 2048;
const KV_PAYLOAD: usize = 320;

pub const KV_BYTES_PER_TOKEN: usize = 452; // 128 + 32 + 128 + 32 + 132
pub const S_ELEMS: usize = 24 * 64 * 128;
pub const CONV_Q_ELEMS: usize = 3072 * 3;
pub const CONV_K_ELEMS: usize = 9216 * 3;
pub const CONV_V_ELEMS: usize = 4608 * 3;
pub const CONV_ELEMS: usize = CONV_Q_ELEMS + CONV_K_ELEMS + CONV_V_ELEMS;
const S_BYTES: usize = S_ELEMS * 4;

pub type CacheOffsets = CachePtrs;

#[derive(Debug, Clone, Copy)]
pub struct CachePtrs {
    pub k_q: u64,
    pub k_s: u64,
    pub v_q: u64,
    pub v_s: u64,
    pub idx: u64,
    pub idx_coarse: u64,
}

impl CachePtrs {
    fn planes(base: u64, capacity: usize, idx: u64, idx_coarse: u64) -> Self {
        let k_s = base + (capacity * 128) as u64;
        let v_q = k_s + (capacity * 32) as u64;
        let v_s = v_q + (capacity * 128) as u64;
        Self { k_q: base, k_s, v_q, v_s, idx, idx_coarse }
    }

    fn offset(self, n: usize) -> Self {
        let q = (n * 128) as u64;
        let s = (n * 32) as u64;
        Self {
            k_q: self.k_q + q, k_s: self.k_s + s,
            v_q: self.v_q + q, v_s: self.v_s + s,
            idx: self.idx, idx_coarse: self.idx_coarse,
        }
    }
}

/// One allocation plan for both the startup budget and the actual buffers.
/// During prefill the stage may overwrite every decode line. In decode the
/// same storage holds disjoint per-layer sets and a shared 4 x 2048 spill area.
pub(crate) struct KvPlan {
    pub host: usize,
    pub device: usize,
    stride: usize,
    coarse_stride: usize,
    capacity: usize,
    slots: usize,
}

impl KvPlan {
    pub fn new(ctx: usize, mtp: bool, active: bool) -> Self {
        let layers = DSA_MAIN_LAYERS + usize::from(mtp);
        let stride = align256(ctx * if active { 132 } else { KV_BYTES_PER_TOKEN });
        let coarse_stride = if active && ctx > COARSE_THRESHOLD {
            align256(ctx.div_ceil(COARSE_BLOCK) * 132)
        } else {
            0
        };
        let capacity = if active { ctx.min(STAGE_TOKENS) } else { 0 };
        let slots = (capacity.saturating_sub(MAX_VERIFY * 2048) / layers) & !3;
        let map = if active && ctx > capacity { ctx * 4 } else { 0 };
        Self {
            host: if active { layers * ctx * KV_PAYLOAD } else { 0 },
            device: layers * (stride + slots * 4)
                + DSA_MAIN_LAYERS * coarse_stride
                + capacity * KV_PAYLOAD
                + map,
            stride, coarse_stride, capacity, slots,
        }
    }
}

pub(crate) struct KvStage {
    planes: CachePtrs,
    tags: u64,
    slots: usize,
    lines: usize,
    capacity: usize,
}

impl KvStage {
    pub(crate) fn invalidate(&self, gpu: &Gpu) -> EResult<()> {
        if self.lines != 0 {
            gpu.zero_f32(self.tags, self.lines)?;
        }
        Ok(())
    }

    /// Ordered immediately after append, including K/V-only MTP catch-up.
    /// Return a single visible copy when possible. Otherwise the selection
    /// must be staged after top-k and before each attention wave.
    pub(crate) fn prepare(
        &self, gpu: &Gpu, src: CachePtrs, layer: usize, start: usize, end: usize, rows: usize,
    ) -> EResult<Option<CachePtrs>> {
        if rows != 0 && end <= self.capacity &&
            (self.slots == 0 || rows > MAX_VERIFY || end - rows < 2048)
        {
            self.invalidate(gpu)?;
            gpu.dsa_stage_visible(src, self.planes, end)?;
            return Ok(Some(self.planes));
        }
        if rows > MAX_VERIFY {
            self.invalidate(gpu)?;
        } else if self.slots != 0 {
            let tags = self.tags + (layer * self.slots * 4) as u64;
            gpu.dsa_cache_prepare(tags, self.slots, start, end)?;
        }
        Ok(None)
    }

    pub(crate) fn selected(
        &self, gpu: &Gpu, src: CachePtrs, layer: usize, indices: u64,
        n: usize, keys: usize, decode: bool,
    ) -> EResult<CachePtrs> {
        debug_assert!(indices != 0 && n != 0);
        if decode {
            debug_assert!(n <= MAX_VERIFY && self.slots != 0);
            let base = layer * self.slots;
            let dst = self.planes.offset(base);
            gpu.dsa_stage_selected(src, dst, indices, n, self.tags + (base * 4) as u64,
                                   self.slots, self.lines - base)?;
            Ok(dst)
        } else {
            debug_assert!(n <= STAGE_ROWS && keys > self.capacity);
            let map = self.tags + (self.lines * 4) as u64;
            gpu.zero_f32(map, keys)?;
            gpu.dsa_stage_selected(src, self.planes, indices, n, map, 0, 0)?;
            Ok(self.planes)
        }
    }

    /// Double-buffered async prefill staging into half `buf_idx` (0 or 1) on
    /// `gpu.stage_stream`, reusing the existing 30 MiB staging arena with 0 extra VRAM.
    pub(crate) fn stage_half_async(
        &self, gpu: &Gpu, src: CachePtrs, indices: u64, n: usize, keys: usize, buf_idx: usize,
    ) -> EResult<CachePtrs> {
        debug_assert!(buf_idx < 2 && n <= STAGE_HALF_ROWS && keys > self.capacity);
        let dst = self.planes.offset(buf_idx * (self.capacity / 2));
        let map = self.tags + (self.lines * 4) as u64;
        gpu.dsa_stage_selected_async(src, dst, indices, n, map, keys, buf_idx)?;
        Ok(dst)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GdpPtrs {
    pub s: u64,
    pub q_conv: u64,
    pub k_conv: u64,
    pub v_conv: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct GdpSnapPtrs {
    pub s: u64,
    pub q_conv: u64,
    pub k_conv: u64,
    pub v_conv: u64,
}

pub struct StateManager {
    pub ctx: usize,
    pub has_mtp: bool,
    kv_buf: DeviceBuf,
    kv_host: Option<PinnedBuf>,
    pub(crate) stage: Option<KvStage>,
    cache_offs: Vec<CacheOffsets>,
    state_buf: DeviceBuf,
    gdp_offs: Vec<GdpPtrs>,
    // Retain the owning allocation even when snapshots occupy scratch regions.
    snap_buf: Option<Arc<DeviceBuf>>,
    snap_offs: Vec<GdpSnapPtrs>,
    snap_bases: [u64; 3],
    snap_split1: usize,
    snap_split2: usize,
    snap_shared: bool,
}

fn align256(x: usize) -> usize {
    (x + 255) & !255
}

pub fn state_bytes() -> usize {
    align256(GDP_LAYERS * align256(GDP_LAYER_BYTES))
}

pub(crate) const GDP_LAYER_BYTES: usize = S_BYTES + CONV_ELEMS * 4;
pub(crate) const KV_WIDTHS: [usize; 5] = [128, 32, 128, 32, 132];

impl GdpPtrs {
    pub(crate) fn at(s: u64) -> Self {
        let q_conv = s + S_BYTES as u64;
        let k_conv = q_conv + (CONV_Q_ELEMS * 4) as u64;
        let v_conv = k_conv + (CONV_K_ELEMS * 4) as u64;
        Self { s, q_conv, k_conv, v_conv }
    }
}

pub fn snapshot_layer_bytes() -> usize {
    let s_snap = MAX_SNAPS * S_BYTES;
    let conv_snap = MAX_SNAPS * CONV_ELEMS * 4;
    align256(s_snap + conv_snap)
}

pub fn snapshot_bytes() -> usize {
    align256(GDP_LAYERS * snapshot_layer_bytes())
}

pub fn kv_bytes(ctx: usize, with_mtp: bool) -> usize {
    KvPlan::new(ctx, with_mtp, false).device
}

impl StateManager {
    pub fn new(gpu: &Gpu, ctx: usize, with_mtp: bool) -> EResult<StateManager> {
        Self::allocate(gpu, ctx, with_mtp, false, None)
    }

    pub(crate) fn allocate(
        gpu: &Gpu,
        ctx: usize,
        with_mtp: bool,
        active: bool,
        scratch: Option<&crate::scratch::Scratch>,
    ) -> EResult<StateManager> {
        if !(1..=MAX_CONTEXT).contains(&ctx) {
            return Err("invalid KV capacity".into());
        }
        let layers = DSA_MAIN_LAYERS + usize::from(with_mtp);
        let plan = KvPlan::new(ctx, with_mtp, active);
        let kv_buf = DeviceBuf::alloc(plan.device)?;
        let kv_host = active.then(|| PinnedBuf::alloc(plan.host)).transpose()?;
        let mapped = kv_host.as_ref().map(|buf|
            buf.device_mapped_ptr().ok_or("active KV allocation is not mapped")
        ).transpose()?;
        let coarse_base = kv_buf.ptr() + (layers * plan.stride) as u64;
        let stage = active.then(|| {
            let base = coarse_base + (DSA_MAIN_LAYERS * plan.coarse_stride) as u64;
            KvStage {
                planes: CachePtrs::planes(base, plan.capacity, 0, 0),
                tags: base + (plan.capacity * KV_PAYLOAD) as u64,
                slots: plan.slots,
                lines: layers * plan.slots,
                capacity: plan.capacity,
            }
        });
        if let Some(s) = &stage {
            s.invalidate(gpu)?;
        }
        let mut cache_offs = Vec::with_capacity(layers);
        for l in 0..layers {
            let b = kv_buf.ptr() + (l * plan.stride) as u64;
            let (payload, idx) = match &mapped {
                Some(m) => (m.ptr + (l * ctx * KV_PAYLOAD) as u64, b),
                None => (b, b + (ctx * KV_PAYLOAD) as u64),
            };
            let idx_coarse = if plan.coarse_stride != 0 && l < DSA_MAIN_LAYERS {
                coarse_base + (l * plan.coarse_stride) as u64
            } else {
                0
            };
            cache_offs.push(CachePtrs::planes(payload, ctx, idx, idx_coarse));
        }

        let st_total = state_bytes();
        let state_buf = DeviceBuf::alloc(st_total)?;
        // Persisting L2 cap defaults to 0: pinning 30 MiB starved dense_int8/moe_absvq/DSA
        // of 62% of the 48 MiB L2 cache (A/B: L2=0 boosted 86K 8,483->8,987 tok/s,
        // 1M 5,610->5,811 tok/s, and V3 auto decode 83.33->90.10 tok/s agg / 104.25 p2!).
        let l2_mb: usize = std::env::var("NEMOCHONK_PERSIST_L2_MB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let _ = nemochonk_cuda::set_persisting_l2_cache_size(l2_mb << 20);
        let st_base = state_buf.ptr();
        let mut gdp_offs = Vec::with_capacity(GDP_LAYERS);
        for l in 0..GDP_LAYERS {
            gdp_offs.push(GdpPtrs::at(st_base + (l * GDP_LAYER_BYTES) as u64));
        }
        // Zero recurrent states.
        let zeros = vec![0u8; st_total];
        gpu.h2d(st_base, &zeros, &gpu.compute)?;
        gpu.compute.synchronize()?;

        let (snap_buf, snap_offs, snap_bases, snap_split1, snap_split2, snap_shared) = if with_mtp {
            let (sb, bases, split1, split2, shared) = match scratch.and_then(|s| s.snapshot_regions()) {
                Some((buf, bases, s1, s2)) => (buf, bases, s1, s2, true),
                None => {
                    let buf = Arc::new(DeviceBuf::alloc(snapshot_bytes())?);
                    let b0 = buf.ptr();
                    (buf, [b0, b0, b0], GDP_LAYERS, GDP_LAYERS, false)
                }
            };
            let s_snap = MAX_SNAPS * S_BYTES;
            let layer_bytes = snapshot_layer_bytes();
            let mut offs = Vec::with_capacity(GDP_LAYERS);
            for l in 0..GDP_LAYERS {
                let b = if l < split1 {
                    bases[0] + (l * layer_bytes) as u64
                } else if l < split2 {
                    bases[1] + ((l - split1) * layer_bytes) as u64
                } else {
                    bases[2] + ((l - split2) * layer_bytes) as u64
                };
                let s = b;
                let q_conv = s + s_snap as u64;
                let k_conv = q_conv + (MAX_SNAPS * CONV_Q_ELEMS * 4) as u64;
                let v_conv = k_conv + (MAX_SNAPS * CONV_K_ELEMS * 4) as u64;
                offs.push(GdpSnapPtrs {
                    s,
                    q_conv,
                    k_conv,
                    v_conv,
                });
            }
            (Some(sb), offs, bases, split1, split2, shared)
        } else {
            (None, Vec::new(), [0; 3], 0, 0, false)
        };

        Ok(StateManager {
            ctx,
            has_mtp: with_mtp,
            kv_buf,
            kv_host,
            stage,
            cache_offs,
            state_buf,
            gdp_offs,
            snap_buf,
            snap_offs,
            snap_bases,
            snap_split1,
            snap_split2,
            snap_shared,
        })
    }

    pub fn kv_ptr(&self, cache_idx: usize) -> CachePtrs {
        self.cache_offs[cache_idx]
    }
    pub fn rebuild_coarse_indexers(&self, gpu: &Gpu, n_keys: usize) -> EResult<()> {
        if n_keys == 0 {
            return Ok(());
        }
        for l in 0..DSA_MAIN_LAYERS {
            let cp = self.cache_offs[l];
            if cp.idx_coarse != 0 {
                gpu.dsa_indexer_coarse_pool32(cp.idx, cp.idx_coarse, 0, n_keys, n_keys)?;
            }
        }
        Ok(())
    }

    pub fn kv_host_bytes(&self) -> usize {
        self.kv_host.as_ref().map_or(0, PinnedBuf::len)
    }

    /// Translate a mapped plane to its CPU offset. Host and device
    /// addresses need not be identical. The caller fences compute first.
    pub(crate) fn host_plane(&self, plane: usize, ptr: u64) -> Option<(&PinnedBuf, usize)> {
        let host = self.kv_host.as_ref()?;
        (plane % 5 != 4).then(|| (host, (ptr - self.cache_offs[0].k_q) as usize))
    }

    /// Plane starts in the same layer-major order used by packed prefixes.
    /// Never copy the unused tail of any ctx-strided plane.
    pub(crate) fn kv_planes(&self) -> impl Iterator<Item = u64> + '_ {
        self.cache_offs.iter().flat_map(|p| [p.k_q, p.k_s, p.v_q, p.v_s, p.idx])
    }

    pub fn gdp_ptr(&self, gdp_idx: usize) -> GdpPtrs {
        self.gdp_offs[gdp_idx]
    }

    pub fn snap_ptr(&self, gdp_idx: usize) -> Option<GdpSnapPtrs> {
        self.snap_offs.get(gdp_idx).copied()
    }

    /// Restore all GDP states (S + conv q/k/v) from snapshot row `row` (0..MAX_SNAPS).
    pub fn restore_gdp_snapshot(&self, gpu: &Gpu, row: usize) -> EResult<()> {
        if row >= MAX_SNAPS {
            return Err("snapshot row out of range".into());
        }
        if self.snap_offs.is_empty() {
            return Err("GDP snapshots disabled".into());
        }
        gpu.gdp_snapshot_restore(
            self.snap_bases,
            self.snap_split1,
            self.snap_split2,
            self.state_buf.ptr(),
            row,
        )
    }

    pub fn kv_len_bytes(&self) -> usize {
        self.kv_buf.len()
    }
    pub fn state_len_bytes(&self) -> usize {
        self.state_buf.len()
    }
    /// Additional VRAM; scratch-shared regions are already charged to scratch.
    pub fn snap_len_bytes(&self) -> usize {
        if self.snap_shared {
            0
        } else {
            self.snap_buf.as_ref().map_or(0, |b| b.len())
        }
    }
    pub fn raw_kv(&self) -> &DeviceBuf {
        &self.kv_buf
    }
    pub fn raw_state(&self) -> &DeviceBuf {
        &self.state_buf
    }
}

#[test]
fn gdp_restore_all_regions_byte_exact() -> EResult<()> {
    let _guard = crate::tests::ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    check_restore(&gpu, StateManager::new(&gpu, 16, true)?)?;
    let scratch = crate::scratch::Scratch::alloc(512, 16, 8)?;
    let shared = StateManager::allocate(&gpu, 16, true, false, Some(&scratch))?;
    assert_eq!(shared.snap_len_bytes(), 0);
    let base = shared.snap_ptr(0).unwrap().s;
    assert!(base >= scratch.p(scratch.layout.streams) + (MAX_VERIFY * 3 * 3072 * 4) as u64);
    drop(scratch);
    check_restore(&gpu, shared)
}

#[cfg(test)]
fn check_restore(gpu: &Gpu, state: StateManager) -> EResult<()> {
    let lb = snapshot_layer_bytes();
    let mut input = vec![0u8; snapshot_bytes()];
    for (i, word) in input.chunks_exact_mut(4).enumerate() {
        word.copy_from_slice(&(i as u32).wrapping_mul(0x9e3779b9).to_ne_bytes());
    }
    for layer in 0..GDP_LAYERS {
        let dst = state.snap_ptr(layer).unwrap().s;
        gpu.h2d(dst, &input[layer * lb..(layer + 1) * lb], &gpu.compute)?;
    }
    let mut actual = vec![0; state_bytes()];
    for row in 0..MAX_SNAPS {
        state.restore_gdp_snapshot(gpu, row)?;
        gpu.compute.synchronize()?;
        state.state_buf.copy_to_host(&mut actual)?;
        for layer in 0..GDP_LAYERS {
            let a = state.snap_ptr(layer).unwrap();
            let b = state.gdp_ptr(layer);
            for (src, dst, n) in [(a.s, b.s, S_ELEMS), (a.q_conv, b.q_conv, CONV_Q_ELEMS),
                    (a.k_conv, b.k_conv, CONV_K_ELEMS), (a.v_conv, b.v_conv, CONV_V_ELEMS)] {
                let i = layer * lb + (src - a.s) as usize + row * n * 4;
                let j = (dst - state.state_buf.ptr()) as usize;
                assert!(input[i..i+n*4] == actual[j..j+n*4], "layer {layer}, row {row}, offset {j}");
            }
        }
    }
    assert!(state.restore_gdp_snapshot(gpu, MAX_SNAPS).is_err());
    Ok(())
}
