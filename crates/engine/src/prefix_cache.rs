//! A checkpoint covers main rows [0,F), but only MTP rows [0,F-1).
//! MTP row F-1 consumes *the next token*. Never reuse that row across a fork.
//! The live history borrows the engine's KV; only a switch needs a packed copy.

mod disk;
mod session;
#[cfg(test)]
mod tests;

use crate::ops::{EResult, Gpu};
use crate::scratch::DIM;
use crate::state::{
    self, StateManager, DSA_MAIN_LAYERS, GDP_LAYER_BYTES, KV_BYTES_PER_TOKEN, KV_WIDTHS,
};
use crate::{EngineConfig, MIB};
use nemochonk_cuda::{mem_available_bytes, PinnedBuf};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::Arc;

const LIVE_LIMIT: usize = 6;
const HOST_FLOOR: u64 = 6144 * MIB;
const STAGE_BYTES: usize = 4 * GDP_LAYER_BYTES;
const HIDDEN_BYTES: usize = DIM * 2;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum PrefixTier {
    Live,
    Host,
    Disk,
}

#[derive(Clone, Copy, Eq, PartialEq, Default)]
struct Key {
    tag: [u8; 32],
    mtp: bool,
}

impl Key {
    fn new(model: &[u8; 32], cfg: &EngineConfig, mtp: bool) -> Self {
        // The pack header digest includes the checkpoint revision, safetensors
        // index and per-layer REAP masks. Include execution geometry separately:
        // the same engine can switch prefill math or disable MTP per request.
        let mut h = Sha256::new();
        h.update(model);
        h.update([
            mtp as u8,
            cfg.mtp as u8,
            cfg.imma_prefill as u8,
        ]);
        for v in [
            cfg.ctx,
            cfg.chunk_size,
            cfg.prefill_group_chunks,
            state::state_bytes(),
            DSA_MAIN_LAYERS,
            DIM,
        ]
        .into_iter()
        .chain(KV_WIDTHS)
        {
            h.update((v as u64).to_le_bytes());
        }
        Self {
            tag: h.finalize().into(),
            mtp,
        }
    }

    fn kv_bytes(self, frontier: usize) -> usize {
        (DSA_MAIN_LAYERS + usize::from(self.mtp)) * KV_BYTES_PER_TOKEN * frontier
    }
}

struct StateImage {
    frontier: usize,
    recurrent: Vec<u8>,
    last_h_final: Option<Vec<u8>>,
}

impl StateImage {
    fn mtp_pos(&self) -> usize {
        if self.last_h_final.is_some() {
            self.frontier - 1
        } else {
            0
        }
    }

    fn bytes(&self) -> usize {
        self.recurrent.len() + self.last_h_final.as_ref().map_or(0, Vec::len)
    }
}

/// Four independent D2H slots. A blocking read after *each* GDP layer
/// serializes the CPU and GPU and delays outstanding expert prefetches.
/// The host waits only on the layer four positions back, not on the whole
/// compute stream. Checkpoints themselves are always pageable.
struct Lane {
    buf: PinnedBuf,
    ready: nemochonk_cuda::Event,
    offset: Option<usize>,
}

impl Lane {
    fn new() -> EResult<Self> {
        Ok(Self {
            buf: PinnedBuf::alloc_with_flags(GDP_LAYER_BYTES, 0)?,
            ready: nemochonk_cuda::Event::new_sync()?,
            offset: None,
        })
    }

    fn drain(&mut self, dst: &mut [u8]) -> EResult<()> {
        if let Some(off) = self.offset {
            self.ready.synchronize()?;
            dst[off..off + GDP_LAYER_BYTES].copy_from_slice(self.buf.as_slice());
            self.offset = None;
        }
        Ok(())
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        if self.offset.is_some() {
            let _ = self.ready.synchronize();
        }
    }
}

struct Fork {
    bytes: Vec<u8>,
    lanes: [Lane; 4],
    layers: u32,
}

/// During prompt prefill this window stages the penultimate GDP frontier.
/// Outside prefill, KV transfers can borrow an idle lane instead.
pub(crate) struct TailCapture {
    pub end: usize,
    fork: RefCell<Fork>,
}

impl TailCapture {
    fn new() -> EResult<Self> {
        let lanes = [Lane::new()?, Lane::new()?, Lane::new()?, Lane::new()?];
        Ok(Self {
            end: 0,
            fork: RefCell::new(Fork {
                bytes: Vec::new(),
                lanes,
                layers: 0,
            }),
        })
    }

    fn arm(&mut self, end: usize) {
        self.end = end;
        let fork = self.fork.get_mut();
        fork.layers = 0;
        fork.bytes = vec![0; state::state_bytes()];
    }

    pub fn save_layer(&self, gpu: &Gpu, layer: usize, ptr: u64) -> EResult<()> {
        let Fork {
            bytes,
            lanes,
            layers,
        } = &mut *self.fork.borrow_mut();
        let lane = &mut lanes[layer % 4];
        lane.drain(bytes)?;
        gpu.d2h(lane.buf.as_mut_slice(), ptr, &gpu.compute)?;
        if let Err(e) = lane.ready.record(&gpu.compute) {
            gpu.compute.synchronize()?;
            return Err(e.into());
        }
        lane.offset = Some(layer * GDP_LAYER_BYTES);
        *layers |= 1 << layer;
        Ok(())
    }

    fn finish(&mut self) -> EResult<Vec<u8>> {
        let fork = self.fork.get_mut();
        if fork.layers.count_ones() != state::GDP_LAYERS as u32 {
            return Err("incomplete GDP prefix checkpoint".into());
        }
        for lane in &mut fork.lanes {
            lane.drain(&mut fork.bytes)?;
        }
        self.end = 0;
        Ok(std::mem::take(&mut fork.bytes))
    }

    fn kv_stage(&mut self) -> &mut PinnedBuf {
        debug_assert_eq!(self.end, 0);
        &mut self.fork.get_mut().lanes[0].buf
    }
}

#[derive(Default, Clone)]
struct History {
    key: Key,
    tokens: Vec<u32>,
    images: VecDeque<Arc<StateImage>>,
    sections: Vec<usize>,
    repeat: usize,
}

impl History {
    fn matching(&self, key: Key, prompt: &[u32]) -> usize {
        if self.key != key || self.images.is_empty() {
            return 0;
        }
        // Always leave at least one token for a fresh forward/readout.
        let common = self
            .tokens
            .iter()
            .zip(&prompt[..prompt.len() - 1])
            .take_while(|(a, b)| a == b)
            .count();
        self.images
            .iter()
            .rev()
            .find(|i| i.frontier <= common)
            .map_or(0, |i| i.frontier)
    }

    fn truncate(&mut self, f: usize) {
        self.tokens.truncate(f);
        self.images.retain(|i| i.frontier <= f);
        self.sections.retain(|&end| end <= f);
        if self.repeat > f {
            self.repeat = 0;
        }
    }

    fn bytes(&self) -> usize {
        self.tokens.capacity() * 4 + self.images.iter().map(|i| i.bytes()).sum::<usize>()
    }
}

/// One plane-packed allocation serves every saved frontier on this branch.
/// The unused last MTP row is zero, never a token from another request.
struct KvPrefix {
    frontier: usize,
    data: Vec<u8>,
}

impl KvPrefix {
    fn planes(cap: usize, f: usize, mtp: bool) -> impl Iterator<Item = (usize, usize, usize)> {
        let mut offset = 0;
        (0..DSA_MAIN_LAYERS + usize::from(mtp))
            .flat_map(|layer| KV_WIDTHS.map(|w| (layer, w)))
            .map(move |(layer, width)| {
                let start = offset;
                offset += cap * width;
                let valid = f - usize::from(layer == DSA_MAIN_LAYERS);
                (start, valid * width, (f - valid) * width)
            })
    }

    fn capture(
        gpu: &Gpu,
        states: &StateManager,
        key: Key,
        f: usize,
        stage: &mut PinnedBuf,
    ) -> EResult<Self> {
        let mut data = vec![0; key.kv_bytes(f)];
        // Host copies are synchronous and outside CUDA stream ordering.
        // Placement is deliberately absent from Key and the packed format.
        if states.stage.is_some() {
            gpu.compute.synchronize()?;
        }
        for (i, (ptr, (off, len, _))) in states.kv_planes().zip(Self::planes(f, f, key.mtp)).enumerate() {
            if let Some((buf, start)) = states.host_plane(i, ptr) {
                data[off..off + len].copy_from_slice(&buf.as_slice()[start..start + len]);
                continue;
            }
            for (i, dst) in data[off..off + len].chunks_mut(stage.len()).enumerate() {
                let src = ptr + (i * stage.len()) as u64;
                let bytes = &mut stage.as_mut_slice()[..dst.len()];
                gpu.d2h(bytes, src, &gpu.compute)?;
                gpu.compute.synchronize()?;
                dst.copy_from_slice(bytes);
            }
        }
        Ok(Self { frontier: f, data })
    }

    fn restore(
        &self,
        gpu: &Gpu,
        states: &StateManager,
        key: Key,
        f: usize,
        stage: &mut PinnedBuf,
    ) -> EResult<()> {
        if let Some(cache) = &states.stage {
            cache.invalidate(gpu)?;
            gpu.compute.synchronize()?;
        }
        for (i, (ptr, (off, len, _))) in states
            .kv_planes()
            .zip(Self::planes(self.frontier, f, key.mtp))
            .enumerate()
        {
            if let Some((buf, start)) = states.host_plane(i, ptr) {
                buf.write_bytes(start, &self.data[off..off + len])?;
                continue;
            }
            for (i, src) in self.data[off..off + len].chunks(stage.len()).enumerate() {
                let dst = ptr + (i * stage.len()) as u64;
                let bytes = &mut stage.as_mut_slice()[..src.len()];
                bytes.copy_from_slice(src);
                gpu.h2d(dst, bytes, &gpu.compute)?;
                gpu.compute.synchronize()?;
            }
        }
        Ok(())
    }
}

struct Parked {
    history: History,
    kv: KvPrefix,
}

impl Parked {
    fn bytes(&self) -> usize {
        self.history.bytes() + self.kv.data.len()
    }
}

#[derive(Default)]
pub(super) struct PrefixCache {
    model: [u8; 32],
    pub(super) active: bool,
    pub(super) stable_math: bool,
    live: History,
    host: VecDeque<Parked>,
    budget: usize,
    disk: Option<disk::Disk>,
    // The only pinned storage is a bounded transfer window, allocated lazily.
    window: Option<TailCapture>,
}

impl PrefixCache {
    pub(super) fn new(cfg: &EngineConfig, model_header: &[u8]) -> EResult<Self> {
        let budget = if cfg.no_prefix_cache {
            0
        } else {
            cfg.prefix_cache_mib
                .checked_mul(1 << 20)
                .ok_or("prefix cache size overflow")?
        };
        let disk = match cfg.prefix_cache_dir.as_deref().filter(|_| budget > 0) {
            Some(path) => Some(disk::Disk::open(path, cfg.prefix_cache_disk_gb, cfg.ctx)?),
            None => None,
        };
        Ok(Self {
            model: Sha256::digest(model_header).into(),
            budget,
            disk,
            ..Self::default()
        })
    }

    pub(super) fn invalidate(&mut self) {
        self.active = false;
        self.stable_math = false;
        self.window = None;
        self.live = History::default();
    }

    fn admit(&mut self, bytes: usize) -> bool {
        self.admit_with(bytes, || mem_available_bytes().unwrap_or_default())
    }

    fn admit_with(&mut self, bytes: usize, available: impl Fn() -> u64) -> bool {
        let needed = HOST_FLOOR.saturating_add(bytes as u64);
        while available() < needed {
            if self.host.pop_front().is_none() && self.live.images.pop_front().is_none() {
                return false;
            }
        }
        true
    }

    fn stage_ready(&mut self) -> bool {
        if self.window.is_none() && self.admit(STAGE_BYTES) {
            self.window = TailCapture::new().ok();
        }
        self.window.is_some()
    }

    pub(super) fn capture(&self) -> Option<&TailCapture> {
        self.window.as_ref().filter(|w| w.end != 0)
    }

    fn prepare_tail(&mut self, n: usize) {
        if self.active
            && self.stage_ready()
            && self.admit(state::state_bytes() + HIDDEN_BYTES + n * 4)
        {
            self.window.as_mut().unwrap().arm(n);
        }
    }

    fn save(
        &mut self,
        gpu: &Gpu,
        states: &StateManager,
        ids: &[u32],
        h: u64,
        tail: bool,
    ) -> EResult<()> {
        if !self.active || ids.is_empty() {
            return Ok(());
        }
        let f = ids.len();
        let recurrent = if tail {
            let Some(capture) = self.window.as_mut().filter(|w| w.end != 0) else {
                return Ok(());
            };
            debug_assert_eq!(capture.end, f + 1);
            let bytes = capture.finish()?;
            if !self.admit(HIDDEN_BYTES + f * 4) {
                return Ok(());
            }
            bytes
        } else {
            if !self.admit(states.state_len_bytes() + HIDDEN_BYTES + f * 4) {
                return Ok(());
            }
            let mut data = vec![0; states.state_len_bytes()];
            gpu.d2h(&mut data, states.raw_state().ptr(), &gpu.compute)?;
            data
        };
        let mut last_h_final = self.live.key.mtp.then(|| vec![0; HIDDEN_BYTES]);
        if let Some(data) = &mut last_h_final {
            gpu.d2h(data, h, &gpu.compute)?;
        }
        gpu.compute.synchronize()?;
        debug_assert!(ids.starts_with(&self.live.tokens));
        self.live.tokens.reserve_exact(f - self.live.tokens.len());
        self.live
            .tokens
            .extend_from_slice(&ids[self.live.tokens.len()..]);
        if self.live.images.back().is_some_and(|i| i.frontier == f) {
            self.live.images.pop_back();
        }
        if self.live.images.len() == LIVE_LIMIT {
            // Keep system/tools across many turns, even when the client has
            // dozens of historical assistant messages.
            let stale = self
                .live
                .images
                .iter()
                .position(|i| !self.live.sections.contains(&i.frontier));
            self.live.images.remove(stale.unwrap_or(0));
        }
        self.live.images.push_back(Arc::new(StateImage {
            frontier: f,
            recurrent,
            last_h_final,
        }));
        Ok(())
    }

    /// Park only on a branch switch. Appending to the live sequence never
    /// copies its KV prefix. A single packed image covers all its breakpoints.
    fn park(&mut self, gpu: &Gpu, states: &StateManager) -> EResult<()> {
        let key = self.live.key;
        let f = self.live.tokens.len();
        let kv_bytes = key.kv_bytes(f);
        // A live hit may still need one of the older cuts. Trim a separate
        // view, never the live ring, to fit the history budget.
        if self.live.images.is_empty() || self.budget < kv_bytes + state::state_bytes() {
            return Ok(());
        }
        if !self.stage_ready() || !self.admit(f * 4) {
            return Ok(());
        }
        let mut history = self.live.clone();
        while history.bytes() + kv_bytes > self.budget {
            let stale = history
                .images
                .iter()
                .position(|i| i.frontier != history.repeat);
            if history.images.remove(stale.unwrap_or(0)).is_none() {
                return Ok(());
            }
        }
        if history.images.is_empty() {
            return Ok(());
        }
        let mut used = self.host.iter().map(Parked::bytes).sum::<usize>();
        while used + history.bytes() + kv_bytes > self.budget {
            let Some(entry) = self.host.pop_front() else {
                break;
            };
            used -= entry.bytes();
        }
        if !self.admit(kv_bytes) {
            return Ok(());
        }
        let kv = KvPrefix::capture(
            gpu,
            states,
            key,
            f,
            self.window.as_mut().unwrap().kv_stage(),
        )?;
        self.host.push_back(Parked { history, kv });
        Ok(())
    }

    fn begin(
        &mut self,
        gpu: &Gpu,
        states: &StateManager,
        cfg: &EngineConfig,
        ids: &[u32],
        mtp: bool,
    ) -> EResult<Option<(PrefixTier, Arc<StateImage>)>> {
        self.active = true;
        let key = Key::new(&self.model, cfg, mtp);
        let live = self.live.matching(key, ids);
        let mut best = live;
        let mut source = None;
        for (i, entry) in self.host.iter().enumerate().rev() {
            let f = entry.history.matching(key, ids);
            if f > best {
                best = f;
                source = Some(i);
            }
        }
        // Detach the prospective hit before admitting the outgoing branch:
        // parking can evict LRU entries, including the one about to be used.
        let mut parked = source.and_then(|i| self.host.remove(i));
        if parked.is_some() && !self.stage_ready() {
            parked = None;
            best = live;
        }
        let mut tier = if parked.is_some() {
            PrefixTier::Host
        } else {
            PrefixTier::Live
        };
        if let Some(disk) = &self.disk {
            let candidates = disk.candidates(key, ids, best);
            for (id, f) in candidates {
                let cost = key.kv_bytes(f) + state::state_bytes() + HIDDEN_BYTES + f * 4;
                if self.stage_ready() && self.admit(cost) {
                    if let Some(entry) = self.disk.as_mut().unwrap().load(id, key, &ids[..f]) {
                        tier = PrefixTier::Disk;
                        best = f;
                        parked = Some(entry);
                        break;
                    }
                }
            }
        }
        // A reconfiguration is not a conversation switch. In particular do
        // not park a previous math/grouping experiment in the current LRU.
        let repeat = live + 1 == ids.len() && self.live.tokens.starts_with(ids);
        let branch = !repeat && !ids.starts_with(&self.live.tokens);
        if self.live.key == key && (branch || parked.is_some()) {
            self.park(gpu, states)?;
        }
        if let Some(entry) = parked {
            entry.kv.restore(
                gpu,
                states,
                key,
                best,
                self.window.as_mut().unwrap().kv_stage(),
            )?;
            states.rebuild_coarse_indexers(gpu, best)?;
            self.live = entry.history;
        } else if best > 0 && best < self.live.tokens.len() {
            // Re-pool the potentially truncated boundary 32-token block cleanly.
            let boundary = (best - 1) & !31;
            for l in 0..crate::state::DSA_MAIN_LAYERS {
                let cp = states.kv_ptr(l);
                if cp.idx_coarse != 0 {
                    gpu.dsa_indexer_coarse_pool32(cp.idx, cp.idx_coarse, boundary, best - boundary, best)?;
                }
            }
        }
        self.live.truncate(best);
        self.live.key = key;
        let Some(image) = self.live.images.back().cloned() else {
            self.live.tokens.clear();
            return Ok(None);
        };
        gpu.h2d(states.raw_state().ptr(), &image.recurrent, &gpu.compute)?;
        gpu.compute.synchronize()?;
        Ok(Some((tier, image)))
    }

    fn persist(&mut self, gpu: &Gpu, states: &StateManager) -> EResult<()> {
        let Some(disk) = &self.disk else {
            return Ok(());
        };
        let key = self.live.key;
        let f = self.live.tokens.len();
        if !self.active
            || self
                .live
                .images
                .iter()
                .all(|i| disk.contains(key, &self.live.tokens[..i.frontier]))
        {
            return Ok(());
        }
        if !self.stage_ready()
            || !self.admit(key.kv_bytes(f) + f * 4)
            || self.live.images.is_empty()
        {
            return Ok(());
        }
        let kv = KvPrefix::capture(
            gpu,
            states,
            key,
            f,
            self.window.as_mut().unwrap().kv_stage(),
        )?;
        let disk = self.disk.as_mut().unwrap();
        for image in &self.live.images {
            if let Err(err) = disk.save(key, &self.live.tokens[..image.frontier], image, &kv) {
                eprintln!("prefix cache: disk write skipped: {err}");
                break;
            }
        }
        Ok(())
    }
}
