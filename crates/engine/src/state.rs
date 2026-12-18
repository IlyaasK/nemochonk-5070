//! KV caches (NVFP4 K/V + FP8 indexer K), GDP recurrent states, and MTP rollback snapshots.

use crate::ops::{EResult, Gpu};
use nemochonk_cuda::DeviceBuf;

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
    snap_buf: Option<DeviceBuf>,
    snap_offs: Vec<GdpSnapPtrs>,
}

fn align256(x: usize) -> usize {
    (x + 255) & !255
}

pub fn state_bytes() -> usize {
    align256(GDP_LAYERS * align256(S_BYTES + CONV_ELEMS * 4))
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

        let s_size = 32usize;
        let st_total = state_bytes();
        let state_buf = DeviceBuf::alloc(st_total)?;
        let st_base = state_buf.ptr() as u64;
        let mut gdp_offs = Vec::with_capacity(GDP_LAYERS);
        for l in 0..GDP_LAYERS {
            let b = st_base + (l * (S_BYTES + CONV_ELEMS * 4)) as u64;
            let s = b;
            let q_conv = s + S_BYTES as u64;
            let k_conv = q_conv + (CONV_Q_ELEMS * 4) as u64;
            let v_conv = k_conv + (CONV_K_ELEMS * 4) as u64;
            gdp_offs.push(GdpPtrs {
                s,
                q_conv,
                k_conv,
                v_conv,
            });
        }
        // Zero recurrent states.
        let zeros = vec![0u8; st_total];
        gpu.h2d(st_base, &zeros, &gpu.compute)?;
        gpu.compute.synchronize()?;
        let _ = s_size;

        let (snap_buf, snap_offs) = if with_mtp {
            let total = snapshot_bytes();
            let sb = DeviceBuf::alloc(total)?;
            let base = sb.ptr() as u64;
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
        for l in 0..GDP_LAYERS {
            let st = self.gdp_offs[l];
            let sp = self.snap_offs[l];
            let s_off = (row * S_BYTES) as u64;
            gpu.gdp_state_copy(sp.s + s_off, st.s, S_ELEMS)?;
            let q_off = (row * CONV_Q_ELEMS * 4) as u64;
            let k_off = (row * CONV_K_ELEMS * 4) as u64;
            let v_off = (row * CONV_V_ELEMS * 4) as u64;
            gpu.gdp_state_copy(sp.q_conv + q_off, st.q_conv, CONV_Q_ELEMS)?;
            gpu.gdp_state_copy(sp.k_conv + k_off, st.k_conv, CONV_K_ELEMS)?;
            gpu.gdp_state_copy(sp.v_conv + v_off, st.v_conv, CONV_V_ELEMS)?;
        }
        Ok(())
    }

    pub fn kv_len_bytes(&self) -> usize {
        self.kv_buf.len()
    }
    pub fn state_len_bytes(&self) -> usize {
        self.state_buf.len()
    }
    pub fn snap_len_bytes(&self) -> usize {
        self.snap_buf.as_ref().map_or(0, |b| b.len())
    }
    pub fn raw_kv(&self) -> &DeviceBuf {
        &self.kv_buf
    }
    pub fn raw_state(&self) -> &DeviceBuf {
        &self.state_buf
    }
}
