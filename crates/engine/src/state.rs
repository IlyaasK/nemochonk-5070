//! KV caches (NVFP4 K/V + FP8 indexer K), GDP recurrent states, and MTP rollback snapshots.

use crate::ops::{EResult, Gpu};
use nemochonk_cuda::DeviceBuf;
use std::sync::Arc;

pub const DSA_MAIN_LAYERS: usize = 8;
pub const DSA_MTP_LAYER: usize = 8;
pub const GDP_LAYERS: usize = 32;
pub const MAX_VERIFY: usize = 4;

pub const KV_BYTES_PER_TOKEN: usize = 452; // 128 + 32 + 128 + 32 + 132
pub const S_ELEMS: usize = 24 * 64 * 128;
pub const CONV_Q_ELEMS: usize = 3072 * 3;
pub const CONV_K_ELEMS: usize = 9216 * 3;
pub const CONV_V_ELEMS: usize = 4608 * 3;
pub const CONV_ELEMS: usize = CONV_Q_ELEMS + CONV_K_ELEMS + CONV_V_ELEMS;
const S_BYTES: usize = S_ELEMS * 4;

#[derive(Debug, Clone, Copy)]
pub struct CacheOffsets {
    pub k_q: u64,
    pub k_s: u64,
    pub v_q: u64,
    pub v_s: u64,
    pub idx: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct CachePtrs {
    pub k_q: u64,
    pub k_s: u64,
    pub v_q: u64,
    pub v_s: u64,
    pub idx: u64,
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
    cache_offs: Vec<CacheOffsets>,
    state_buf: DeviceBuf,
    gdp_offs: Vec<GdpPtrs>,
    // Retain the owning allocation even when snapshots occupy a scratch tail.
    snap_buf: Option<Arc<DeviceBuf>>,
    snap_offs: Vec<GdpSnapPtrs>,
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

pub fn snapshot_bytes() -> usize {
    let s_snap = MAX_VERIFY * S_BYTES;
    let conv_snap = MAX_VERIFY * CONV_ELEMS * 4;
    align256(GDP_LAYERS * align256(s_snap + conv_snap))
}

pub fn kv_bytes(ctx: usize, with_mtp: bool) -> usize {
    let layers = if with_mtp {
        DSA_MAIN_LAYERS + 1
    } else {
        DSA_MAIN_LAYERS
    };
    let per = align256(
        ctx * 128 + ctx * 16 * 2 + ctx * 128 + ctx * 16 * 2 + ctx * 132,
    );
    layers * per
}

impl StateManager {
    pub fn new(gpu: &Gpu, ctx: usize, with_mtp: bool) -> EResult<StateManager> {
        Self::allocate(gpu, ctx, with_mtp, None)
    }

    pub(crate) fn allocate(
        gpu: &Gpu,
        ctx: usize,
        with_mtp: bool,
        scratch: Option<&crate::scratch::Scratch>,
    ) -> EResult<StateManager> {
        let layers = if with_mtp {
            DSA_MAIN_LAYERS + 1
        } else {
            DSA_MAIN_LAYERS
        };
        let per = align256(
            ctx * 128 + ctx * 16 * 2 + ctx * 128 + ctx * 16 * 2 + ctx * 132,
        );
        let kv_total = layers * per;
        let kv_buf = DeviceBuf::alloc(kv_total)?;
        let kv_base = kv_buf.ptr() as u64;
        let mut cache_offs = Vec::with_capacity(layers);
        for l in 0..layers {
            let b = kv_base + (l * per) as u64;
            let k_q = b;
            let k_s = k_q + (ctx * 128) as u64;
            let v_q = k_s + (ctx * 32) as u64;
            let v_s = v_q + (ctx * 128) as u64;
            let idx = v_s + (ctx * 32) as u64;
            cache_offs.push(CacheOffsets {
                k_q,
                k_s,
                v_q,
                v_s,
                idx,
            });
        }

        let st_total = state_bytes();
        let state_buf = DeviceBuf::alloc(st_total)?;
        let st_base = state_buf.ptr() as u64;
        let mut gdp_offs = Vec::with_capacity(GDP_LAYERS);
        for l in 0..GDP_LAYERS {
            gdp_offs.push(GdpPtrs::at(st_base + (l * GDP_LAYER_BYTES) as u64));
        }
        // Zero recurrent states.
        let zeros = vec![0u8; st_total];
        gpu.h2d(st_base, &zeros, &gpu.compute)?;
        gpu.compute.synchronize()?;

        let (snap_buf, snap_offs) = if with_mtp {
            let (sb, base) = match scratch.and_then(|s| s.snapshot_storage()) {
                Some(shared) => shared,
                None => {
                    let buf = Arc::new(DeviceBuf::alloc(snapshot_bytes())?);
                    let base = buf.ptr();
                    (buf, base)
                }
            };
            let s_snap = MAX_VERIFY * S_BYTES;
            let conv_snap = MAX_VERIFY * CONV_ELEMS * 4;
            let layer_bytes = align256(s_snap + conv_snap);
            let mut offs = Vec::with_capacity(GDP_LAYERS);
            for l in 0..GDP_LAYERS {
                let b = base + (l * layer_bytes) as u64;
                let s = b;
                let q_conv = s + s_snap as u64;
                let k_conv = q_conv + (MAX_VERIFY * CONV_Q_ELEMS * 4) as u64;
                let v_conv = k_conv + (MAX_VERIFY * CONV_K_ELEMS * 4) as u64;
                offs.push(GdpSnapPtrs {
                    s,
                    q_conv,
                    k_conv,
                    v_conv,
                });
            }
            (Some(sb), offs)
        } else {
            (None, Vec::new())
        };

        Ok(StateManager {
            ctx,
            has_mtp: with_mtp,
            kv_buf,
            cache_offs,
            state_buf,
            gdp_offs,
            snap_buf,
            snap_offs,
        })
    }

    pub fn kv_ptr(&self, cache_idx: usize) -> CachePtrs {
        let o = self.cache_offs[cache_idx];
        CachePtrs {
            k_q: o.k_q,
            k_s: o.k_s,
            v_q: o.v_q,
            v_s: o.v_s,
            idx: o.idx,
        }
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

    /// Restore all GDP states (S + conv q/k/v) from snapshot row `row` (0..MAX_VERIFY).
    pub fn restore_gdp_snapshot(&self, gpu: &Gpu, row: usize) -> EResult<()> {
        if row >= MAX_VERIFY {
            return Err("snapshot row out of range".into());
        }
        let base = self.snap_offs.first().ok_or("GDP snapshots disabled")?.s;
        gpu.gdp_snapshot_restore(base, self.state_buf.ptr(), row)
    }

    pub fn kv_len_bytes(&self) -> usize {
        self.kv_buf.len()
    }
    pub fn state_len_bytes(&self) -> usize {
        self.state_buf.len()
    }
    /// Additional VRAM; a shared tail is already charged to scratch.
    pub fn snap_len_bytes(&self) -> usize {
        self.snap_buf.as_ref()
            .filter(|b| b.ptr() == self.snap_offs[0].s)
            .map_or(0, |b| b.len())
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
    let shared = StateManager::allocate(&gpu, 16, true, Some(&scratch))?;
    assert_eq!(shared.snap_len_bytes(), 0);
    let base = shared.snap_ptr(0).unwrap().s;
    assert!(base >= scratch.p(scratch.layout.streams) + (512 * 3 * 3072 * 4));
    assert!(base + snapshot_bytes() as u64 <= scratch.p(scratch.layout.embed));
    drop(scratch);
    check_restore(&gpu, shared)
}

#[cfg(test)]
fn check_restore(gpu: &Gpu, state: StateManager) -> EResult<()> {
    let snap = state.snap_ptr(0).unwrap().s;
    let mut input = vec![0u8; snapshot_bytes()];
    for (i, word) in input.chunks_exact_mut(4).enumerate() {
        word.copy_from_slice(&(i as u32).wrapping_mul(0x9e3779b9).to_ne_bytes());
    }
    gpu.h2d(snap, &input, &gpu.compute)?;
    let mut actual = vec![0; state_bytes()];
    for row in 0..MAX_VERIFY {
        state.restore_gdp_snapshot(gpu, row)?;
        gpu.compute.synchronize()?;
        state.state_buf.copy_to_host(&mut actual)?;
        for layer in 0..GDP_LAYERS {
            let a = state.snap_ptr(layer).unwrap();
            let b = state.gdp_ptr(layer);
            for (src, dst, n) in [(a.s, b.s, S_ELEMS), (a.q_conv, b.q_conv, CONV_Q_ELEMS),
                    (a.k_conv, b.k_conv, CONV_K_ELEMS), (a.v_conv, b.v_conv, CONV_V_ELEMS)] {
                let i = (src - snap) as usize + row * n * 4;
                let j = (dst - state.state_buf.ptr()) as usize;
                assert!(input[i..i+n*4] == actual[j..j+n*4], "layer {layer}, row {row}, offset {j}");
            }
        }
    }
    assert!(state.restore_gdp_snapshot(gpu, MAX_VERIFY).is_err());
    Ok(())
}