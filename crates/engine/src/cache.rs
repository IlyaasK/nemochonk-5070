//! Engine-owned two-class VRAM hot-expert cache (exact record-sized slabs) and
//! pinned-RAM source tracking.

use crate::ops::{EResult, Gpu};
use nemochonk_cuda::{DeviceBuf, Event, Stream};
use nemochonk_store::{ExpertLedger, ExpertStore, NUM_CLASSES};

pub const CLASS_ABSVQ: usize = 0;
pub const CLASS_MXFP4: usize = 1;
pub const RECORD_SIZE_ABSVQ: usize = 1_818_624;
pub const RECORD_SIZE_MXFP4: usize = 2_285_568;
pub const RECORD_SIZES: [usize; 2] = [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4];

/// Per-(layer, expert) LFU admission table geometry.
pub const LFU_LAYERS: usize = 28;
pub const LFU_EXPERTS: usize = 512;
pub const LFU_N: usize = LFU_LAYERS * LFU_EXPERTS;
/// Never admit a 1-hit cold miss into the hot VRAM pool.
pub const LFU_ADMIT_MIN: u16 = 2;
/// Hysteresis: a candidate must have at least 3x the victim's LFU score.
pub const LFU_HYSTERESIS: u32 = 3;
/// Halve all LFU scores every this many decode tokens/steps.
pub const LFU_HALVE_PERIOD: u64 = 512;

#[derive(Debug, Default, Clone)]
pub struct CacheStats {
    pub requests: u64,
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub nvme_misses: u64,
    pub dma_bytes: u64,
    /// One host round trip per streamed MoE boundary, not expert traffic.
    pub group_bytes_per_direction: u64,
    pub max_group_chunks: usize,
    pub nvme_bytes: u64,
    pub cpu_lane_experts: u64,
    /// Low-weight NVMe-miss tail experts pruned by opt-in `--dynamic-topk`.
    pub dynamic_dropped: u64,
    /// Sum of per-token normalized probability mass dropped by `--dynamic-topk`.
    pub dynamic_dropped_mass_sum: f64,
    /// Number of token-layer evaluations where `--dynamic-topk` pruned >= 1 slot.
    pub dynamic_pruned_tokens: u64,
    /// Silent NVMe re-fetches caused by a resident expert being evicted before
    /// its queued prefill wave reached DMA (should remain 0).
    pub nvme_resubmits: u64,
}

fn lfu_key_index(layer: usize, expert: usize) -> usize {
    layer * LFU_EXPERTS + expert
}

/// Map a persistent hot-profile score (f32 route-EMA count) to the u16 LFU
/// scale so prewarmed hot residents start with earned admission protection.
/// A floor of 2 keeps 1-hit noise out (candidates need 6+ hits), while the
/// logarithmic spread keeps the genuinely hottest profile experts protected
/// from short-burst eviction.
pub fn lfu_seed_from_profile(profile_score: f32) -> u16 {
    let s = profile_score.max(0.0) as f64;
    let v = 2.0 + 2.0 * (1.0 + s).ln();
    v.clamp(2.0, 4.0) as u16
}

enum Promotion {
    Hot(usize),
    Ram(usize),
}

type LfuVictimSearch = (Option<(usize, u16)>, Option<u16>);

// The plan is consumed one layer at a time. Only cold starts accumulate
// counts across groups. A warm, single-chunk prompt uses its route counts.
struct PrefillPlan {
    tokens: usize,
    history: Option<Vec<u32>>,
    plan: [Option<Promotion>; LFU_EXPERTS],
}

impl PrefillPlan {
    fn new(history: Option<Vec<u32>>) -> Box<Self> {
        Box::new(Self { tokens: 0, history, plan: std::array::from_fn(|_| None) })
    }
}

fn mapped_slot(slot: u16) -> Option<usize> {
    (slot != u16::MAX).then_some(slot as usize)
}

pub struct HotCache {
    cold: Option<Box<PrefillPlan>>,
    bufs: Option<[DeviceBuf; 2]>,
    bases: [u64; 2],
    record_sizes: [usize; 2],
    slots: [usize; 2],
    layer_class: [u8; 28],
    map: Vec<u16>,
    slot_owner: [Vec<u32>; 2],
    slot_tick: [Vec<u64>; 2],
    /// When the two tiers cover a class, preserve its VRAM-only records.
    protected: [Vec<bool>; 2],
    free: [Vec<usize>; 2],
    /// Saturating LFU score per (layer, expert), decimated by halving every
    /// `LFU_HALVE_PERIOD` decode steps.
    lfu: Vec<u16>,
    /// Keys referenced/admitted in the current decode MoE block; never evict
    /// a slot that an in-flight launch in this block still points at.
    block_active: Vec<u32>,
    epoch: u32,
    route_epoch: [u32; LFU_EXPERTS],
    staged: [u64; LFU_EXPERTS],
    /// Cached lower bound on the lowest non-protected resident LFU score per
    /// class so non-qualifying misses reject in O(1) without scanning slabs.
    class_min: [Option<u16>; 2],
    tick: u64,
}

impl HotCache {
    /// Allocate exact two-class slabs inside `budget_bytes`.
    ///
    /// The CPU lane still stages up to ten experts per token. GPU prefill
    /// uses separate wave slots, but also benefits from MXFP4 residency.
    pub fn new(
        _gpu: &Gpu,
        budget_bytes: usize,
        layer_classes: &[u8; 28],
        record_sizes: [usize; 2],
        requested_chunk: usize,
        mtp: bool,
    ) -> EResult<HotCache> {
        let mut layer_counts = [0usize; 2];
        for &c in layer_classes {
            layer_counts[c as usize] += 1;
        }
        let [c0, c1] = Self::capacity(budget_bytes, layer_counts, record_sizes, requested_chunk, mtp)?;
        let buf0 = DeviceBuf::alloc(c0 * record_sizes[0])?;
        let buf1 = DeviceBuf::alloc(c1 * record_sizes[1])?;
        let bases = [buf0.ptr(), buf1.ptr()];
        let slots = [c0, c1];
        let mut cache = HotCache::from_parts(
            Some([buf0, buf1]),
            bases,
            record_sizes,
            slots,
            *layer_classes,
        );
        cache.free = slots.map(|n| (0..n).rev().collect());
        Ok(cache)
    }

    pub(crate) fn capacity(
        budget_bytes: usize,
        layer_counts: [usize; 2],
        record_sizes: [usize; 2],
        chunk: usize,
        mtp: bool,
    ) -> EResult<[usize; 2]> {
        // Keep V1's proven [26, 2] target bit-identical; for V3 ([18, 10]) or
        // other splits, allocate proportional equal-slots-per-layer coverage.
        let target_c1 = if layer_counts == [26, 2] {
            (chunk.max(1) * 10).min(384)
        } else {
            let denom = layer_counts[0] as u128 * record_sizes[0] as u128
                + layer_counts[1] as u128 * record_sizes[1] as u128;
            (budget_bytes as u128 * layer_counts[1] as u128)
                .checked_div(denom)
                .map_or_else(|| (chunk.max(1) * 10).min(384), |v| v as usize)
        };
        Self::slab_slots(budget_bytes, target_c1, record_sizes, mtp)
    }

    fn slab_slots(
        budget_bytes: usize,
        target_c1: usize,
        record_sizes: [usize; 2],
        mtp: bool,
    ) -> EResult<[usize; 2]> {
        let [r0, r1] = record_sizes;
        let min_c1 = if mtp { 40 } else { 10 };
        let mut c1 = target_c1.max(min_c1);
        while c1 * r1 + 10 * r0 > budget_bytes {
            if c1 == min_c1 {
                return Err(format!(
                    "VRAM hot-expert budget {budget_bytes} too small for 2-class slabs"
                )
                .into());
            }
            c1 = c1.saturating_sub(10).max(min_c1);
        }
        let c0 = (budget_bytes - c1 * r1) / r0;
        Ok([c0, c1])
    }

    fn from_parts(
        bufs: Option<[DeviceBuf; 2]>,
        bases: [u64; 2],
        record_sizes: [usize; 2],
        slots: [usize; 2],
        layer_class: [u8; 28],
    ) -> HotCache {
        assert!(slots.iter().all(|&n| n < u16::MAX as usize));
        HotCache {
            bufs,
            bases,
            record_sizes,
            slots,
            layer_class,
            map: vec![u16::MAX; LFU_N],
            slot_owner: [vec![u32::MAX; slots[0]], vec![u32::MAX; slots[1]]],
            slot_tick: [vec![0; slots[0]], vec![0; slots[1]]],
            protected: [vec![false; slots[0]], vec![false; slots[1]]],
            free: [Vec::new(), Vec::new()],
            cold: None,
            lfu: vec![0u16; LFU_N],
            block_active: vec![0; LFU_N],
            epoch: 1,
            route_epoch: [0; LFU_EXPERTS],
            staged: [0; LFU_EXPERTS],
            class_min: [None, None],
            tick: 0,
        }
    }

    #[cfg(test)]
    fn new_for_test(slots: [usize; 2], layer_classes: &[u8; 28]) -> HotCache {
        let bases = [
            0,
            slots[0] as u64 * RECORD_SIZE_ABSVQ as u64,
        ];
        let mut cache = HotCache::from_parts(None, bases, RECORD_SIZES, slots, *layer_classes);
        cache.free = slots.map(|n| (0..n).rev().collect());
        cache
    }

    pub fn slots_total(&self) -> usize {
        self.slots[0] + self.slots[1]
    }
    pub fn slots_class(&self, class: usize) -> usize {
        self.slots[class]
    }
    pub fn bytes(&self) -> usize {
        self.bufs
            .as_ref()
            .map_or(0, |b| b[0].len() + b[1].len())
    }
    pub fn class_of_layer(&self, layer: usize) -> usize {
        self.layer_class[layer] as usize
    }
    pub fn record_size(&self, class: usize) -> usize {
        self.record_sizes[class]
    }
    pub fn slot_ptr(&self, layer: usize, slot: usize) -> u64 {
        let class = self.class_of_layer(layer);
        self.bases[class] + (slot * self.record_sizes[class]) as u64
    }
    pub fn slot_ptr_class(&self, class: usize, slot: usize) -> u64 {
        self.bases[class] + (slot * self.record_sizes[class]) as u64
    }

    pub fn get(&self, layer: usize, expert: usize) -> Option<usize> {
        if layer >= LFU_LAYERS || expert >= LFU_EXPERTS { return None; }
        mapped_slot(self.map[lfu_key_index(layer, expert)])
    }

    /// Protect the sole copy of a prewarmed expert.
    pub fn protect(&mut self, layer: usize, expert: usize) -> bool {
        let class = self.class_of_layer(layer);
        let Some(slot) = self.get(layer, expert) else {
            return false;
        };
        if let Some(p) = self.protected[class].get_mut(slot) {
            *p = true;
            true
        } else {
            false
        }
    }

    pub fn is_protected(&self, layer: usize, expert: usize) -> bool {
        let class = self.class_of_layer(layer);
        self.get(layer, expert)
            .and_then(|s| self.protected[class].get(s))
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub fn lfu_score(&self, layer: usize, expert: usize) -> u16 {
        if layer >= LFU_LAYERS || expert >= LFU_EXPERTS {
            return 0;
        }
        self.lfu[lfu_key_index(layer, expert)]
    }

    /// Saturating LFU bump; returns the new score.
    #[inline]
    pub fn bump_lfu(&mut self, layer: usize, expert: usize) -> u16 {
        if layer >= LFU_LAYERS || expert >= LFU_EXPERTS {
            return 0;
        }
        let idx = lfu_key_index(layer, expert);
        let s = self.lfu[idx].saturating_add(1);
        self.lfu[idx] = s;
        s
    }

    pub fn seed_lfu(&mut self, layer: usize, expert: usize, score: u16) {
        if layer >= LFU_LAYERS || expert >= LFU_EXPERTS {
            return;
        }
        let idx = lfu_key_index(layer, expert);
        if score > self.lfu[idx] {
            self.lfu[idx] = score;
            let class = self.class_of_layer(layer);
            self.class_min[class] = None;
        }
    }

    pub fn seed_lfu_profile(&mut self, layer: usize, expert: usize, profile_score: f32) {
        self.seed_lfu(layer, expert, lfu_seed_from_profile(profile_score));
    }

    pub(crate) fn begin_cold_prefill(&mut self) {
        self.cold = Some(PrefillPlan::new(Some(vec![0; LFU_N])));
    }

    /// Retain short-prompt reads in RAM without changing prewarmed VRAM.
    /// An active cold-start plan already learns from these routes.
    pub(crate) fn begin_prompt(&mut self, tokens: usize, chunk: usize) {
        if self.cold.is_none() && tokens <= chunk.min(512) {
            self.cold = Some(PrefillPlan::new(None));
        }
    }

    /// Keep learning across short requests until a full prefill group has
    /// run. Retire only at a request boundary, after all DMA plans are consumed.
    pub(crate) fn finish_prefill(&mut self, tokens: usize) {
        if let Some(cold) = &mut self.cold {
            cold.tokens = cold.tokens.saturating_add(tokens);
            if cold.history.is_none() || cold.tokens >= 4096 {
                self.cold = None;
            }
        }
    }

    /// Consider all routes before choosing victims. Staying within the layer
    /// avoids stealing from unseen layers and overwriting queued hot reads.
    pub(crate) fn plan_prefill<T>(
        &mut self,
        ledger: &ExpertLedger,
        layer: usize,
        buckets: &[Vec<T>],
    ) {
        let Some(cold) = &mut self.cold else { return };
        let prompt = cold.history.is_none();
        let class = ledger.class_of_layer(layer);
        let mut ram = Vec::new();
        let mut hot = Vec::new();
        let mut candidates = Vec::new();
        for (expert, routes) in buckets.iter().enumerate() {
            cold.plan[expert] = None;
            let key = lfu_key_index(layer, expert);
            let mut hits = routes.len() as u32;
            if let Some(history) = &mut cold.history {
                hits = hits.saturating_add(history[key]);
                history[key] = hits;
            }
            if let Some(slot) = mapped_slot(self.map[key]) {
                if prompt {
                    continue;
                }
                if hits > 0 {
                    self.lfu[key] = self.lfu[key].max(LFU_ADMIT_MIN);
                } else if self.lfu[key] == 0 && !self.protected[class][slot] {
                    hot.push(expert);
                }
            } else if ledger.is_prefill_resident(layer, expert) {
                if hits == 0 {
                    ram.push(expert);
                }
            } else if !routes.is_empty() && (prompt || hits >= 2) {
                candidates.push((hits, expert));
            }
        }
        // Partition once, keeping staging order and all accumulation order intact.
        if candidates.is_empty() || (hot.is_empty() && ram.is_empty()) {
            return;
        }
        let n_hot = hot.len().min(candidates.len());
        if prompt {
            // Victims are consumed from the back. Spend low EMA first,
            // breaking ties in favor of retaining earlier prewarm slots.
            ram.sort_unstable_by_key(|&e| {
                let nemochonk_store::ExpertState::Ram(slot) = ledger.state(layer, e) else {
                    unreachable!("prefill resident must own a RAM slot")
                };
                (std::cmp::Reverse(ledger.ema_score(layer, e).to_bits()), slot)
            });
        }
        if n_hot < candidates.len() {
            candidates.select_nth_unstable_by(n_hot, |a, b| b.cmp(a));
        }
        let (best, rest) = candidates.split_at_mut(n_hot);
        let n_ram = ram.len().min(rest.len());
        if n_ram < rest.len() {
            rest.select_nth_unstable_by(n_ram, |a, b| b.cmp(a));
        }
        for (&(_, expert), victim) in best.iter().zip(hot.into_iter().rev()) {
            cold.plan[expert] = Some(Promotion::Hot(victim));
        }
        for (&(_, expert), victim) in rest.iter().zip(ram.into_iter().rev()) {
            cold.plan[expert] = Some(Promotion::Ram(victim));
        }
    }

    /// Redirect the ordinary staging DMA, or exchange RAM slot roles in place.
    pub(crate) fn prefill_destination(
        &mut self,
        store: &mut ExpertStore,
        layer: usize,
        expert: usize,
    ) -> Option<u64> {
        match self.cold.as_mut()?.plan[expert].take()? {
            Promotion::Ram(victim) => {
                store.promote_scan(layer, expert, victim);
                None
            }
            Promotion::Hot(victim) => {
                let class = self.class_of_layer(layer);
                let old = &mut self.map[lfu_key_index(layer, victim)];
                let slot = mapped_slot(std::mem::replace(old, u16::MAX))?;
                let key = lfu_key_index(layer, expert);
                self.map[key] = slot as u16;
                self.slot_owner[class][slot] = key as u32;
                self.lfu[key] = LFU_ADMIT_MIN;
                self.class_min[class] = None;
                Some(self.slot_ptr(layer, slot))
            }
        }
    }

    /// Halve every LFU score (periodic aging so old traffic cannot lock in).
    pub fn halve_lfu(&mut self) {
        for s in &mut self.lfu {
            *s >>= 1;
        }
        for v in self.class_min.iter_mut().flatten() {
            *v >>= 1;
        }
    }

    fn touch(&mut self, class: usize, slot: usize) {
        self.tick += 1;
        self.slot_tick[class][slot] = self.tick;
    }

    /// Lowest-LFU non-protected/non-active resident slot in `class`; ties
    /// break by oldest access tick (LRU), then lowest slot index. Also returns
    /// the lowest score across all non-protected residents (including active
    /// ones) as a safe lower bound for `class_min`.
    fn choose_lfu_victim(&self, class: usize) -> Option<LfuVictimSearch> {
        let mut best: Option<(u16, u64, usize)> = None;
        let mut overall_min: Option<u16> = None;
        for slot in 0..self.slots[class] {
            let key = self.slot_owner[class][slot];
            if key == u32::MAX || self.protected[class][slot] {
                continue;
            }
            let key = key as usize;
            let score = self.lfu[key];
            overall_min = Some(match overall_min {
                None => score,
                Some(m) => m.min(score),
            });
            if self.block_active[key] == self.epoch {
                continue;
            }
            let tick = self.slot_tick[class][slot];
            let better = match best {
                None => true,
                Some((bs, bt, bslot)) => {
                    score < bs
                        || (score == bs && (tick < bt || (tick == bt && slot < bslot)))
                }
            };
            if better {
                best = Some((score, tick, slot));
            }
        }
        Some((best.map(|(score, _, slot)| (slot, score)), overall_min))
    }

    /// Start a new decode MoE block; clears the in-block eviction guard set.
    pub fn begin_decode_block(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.block_active.fill(0);
            self.route_epoch.fill(0);
            self.epoch = 1;
        }
    }

    /// Count LFU once per block. A first visit invalidates the previous
    /// block's address; subsequent visits reuse the same staged record.
    pub fn note_route(&mut self, layer: usize, expert: usize) -> u64 {
        if self.route_epoch[expert] != self.epoch {
            self.route_epoch[expert] = self.epoch;
            self.staged[expert] = 0;
            self.bump_lfu(layer, expert);
        }
        self.staged[expert]
    }

    pub fn stage_route(&mut self, expert: usize, dest: u64) {
        self.staged[expert] = dest;
    }

    /// Mark a resident key as referenced by the current decode block so a
    /// same-block admission cannot evict a slot whose pointer is already queued.
    pub fn mark_active(&mut self, layer: usize, expert: usize) {
        self.block_active[lfu_key_index(layer, expert)] = self.epoch;
    }

    /// Return slot in the layer's class slab, allocating or evicting LRU.
    /// Used for prewarm and rare overflow hot-bypass; runtime decode misses use
    /// `try_admit` so 1-hit cold misses never evict prewarmed hot residents.
    pub fn reserve(&mut self, layer: usize, expert: usize) -> EResult<usize> {
        let class = self.class_of_layer(layer);
        let key = lfu_key_index(layer, expert);
        if let Some(slot) = mapped_slot(self.map[key]) {
            self.touch(class, slot);
            return Ok(slot);
        }
        let slot = if let Some(s) = self.free[class].pop() {
            self.slot_owner[class][s] = u32::MAX;
            s
        } else {
            let mut victim: Option<(u64, usize)> = None;
            for s in 0..self.slots[class] {
                if self.slot_owner[class][s] == u32::MAX
                    || self.protected[class][s]
                    || self.block_active[self.slot_owner[class][s] as usize] == self.epoch
                {
                    continue;
                }
                let tick = self.slot_tick[class][s];
                let better = match victim {
                    None => true,
                    Some((vt, vs)) => tick < vt || (tick == vt && s < vs),
                };
                if better {
                    victim = Some((tick, s));
                }
            }
            let Some((_, s)) = victim else {
                return Err(format!("hot cache class {class} has no evictable slot").into());
            };
            let old_key = self.slot_owner[class][s];
            self.map[old_key as usize] = u16::MAX;
            self.slot_owner[class][s] = u32::MAX;
            s
        };
        self.map[key] = slot as u16;
        self.slot_owner[class][slot] = key as u32;
        self.block_active[key] = self.epoch;
        self.class_min[class] = None;
        self.touch(class, slot);
        Ok(slot)
    }

    /// LFU + 3x hysteresis admission for a runtime decode miss. Returns
    /// `Some(slot)` only if `allow_admit` is set (`!ram_only`), the candidate's
    /// LFU score is at least `LFU_ADMIT_MIN` (never 1-hit wonders), and it is
    /// at least 3x the lowest non-protected resident's score (or a free slot is
    /// available). Otherwise returns `None` without evicting anything so the
    /// caller can stage the record transiently in `pf_stage`.
    pub fn try_admit(&mut self, layer: usize, expert: usize, allow_admit: bool) -> Option<usize> {
        if !allow_admit {
            return None;
        }
        let score = self.lfu_score(layer, expert);
        if score < LFU_ADMIT_MIN {
            return None;
        }
        let class = self.class_of_layer(layer);
        let key = lfu_key_index(layer, expert);
        if let Some(slot) = mapped_slot(self.map[key]) {
            self.block_active[key] = self.epoch;
            self.touch(class, slot);
            return Some(slot);
        }
        if let Some(slot) = self.free[class].pop() {
            self.map[key] = slot as u16;
            self.slot_owner[class][slot] = key as u32;
            self.block_active[key] = self.epoch;
            if let Some(m) = self.class_min[class] {
                if score < m {
                    self.class_min[class] = Some(score);
                }
            }
            self.touch(class, slot);
            return Some(slot);
        }
        // Fast O(1) reject using the cached lower bound on the victim's score.
        if let Some(min) = self.class_min[class] {
            if (score as u32) < LFU_HYSTERESIS.saturating_mul(min as u32) {
                return None;
            }
        }
        let (victim, overall_min) = self.choose_lfu_victim(class)?;
        self.class_min[class] = overall_min;
        let (victim_slot, victim_score) = victim?;
        if (score as u32) < LFU_HYSTERESIS.saturating_mul(victim_score as u32) {
            return None;
        }
        let old_key = self.slot_owner[class][victim_slot];
        self.map[old_key as usize] = u16::MAX;
        self.map[key] = victim_slot as u16;
        self.slot_owner[class][victim_slot] = key as u32;
        self.block_active[key] = self.epoch;
        // The old victim's score is a safe lower bound for the new minimum.
        self.class_min[class] = Some(match overall_min {
            Some(m) => m.min(victim_score),
            None => victim_score,
        });
        self.touch(class, victim_slot);
        Some(victim_slot)
    }
}

/// Pinned RAM source slots for async PCIe H2D copies. New NVMe allocations
/// skip pinned slots; release happens once the copy event completes.
pub struct RamPins {
    pub slots: [Vec<u32>; NUM_CLASSES],
    event: Event,
    armed: bool,
}

impl RamPins {
    pub fn new() -> EResult<RamPins> {
        Ok(RamPins {
            slots: [Vec::new(), Vec::new()],
            event: Event::new_sync()?,
            armed: false,
        })
    }
    pub fn add(&mut self, class: usize, slot: u32) {
        self.slots[class].push(slot);
    }
    pub fn is_empty(&self) -> bool {
        self.slots[0].is_empty() && self.slots[1].is_empty()
    }
    pub fn event(&self) -> &Event {
        &self.event
    }
    pub fn arm(&mut self, dma: &Stream) -> EResult<()> {
        if !self.is_empty() {
            self.event.record(dma)?;
            self.armed = true;
        }
        Ok(())
    }
    pub fn release(&mut self, store: &mut ExpertStore, wait: bool) -> EResult<()> {
        if !self.armed {
            return Ok(());
        }
        if wait {
            self.event.synchronize()?;
        } else if !self.event.query()? {
            return Ok(());
        }
        for class in 0..NUM_CLASSES {
            for slot in self.slots[class].drain(..) {
                store.unpin_ram_slot(class, slot)?;
            }
        }
        self.armed = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_slab_target_fits_equal_slots_per_layer() {
        let budget = 60 * (26 * RECORD_SIZE_ABSVQ + 2 * RECORD_SIZE_MXFP4);
        let balanced = HotCache::slab_slots(budget, 120, RECORD_SIZES, true).unwrap();
        assert_eq!(balanced, [1560, 120]);
        let legacy = HotCache::slab_slots(budget, 384, RECORD_SIZES, true).unwrap();
        assert!(balanced.iter().sum::<usize>() > legacy.iter().sum::<usize>());

        // A partial record cannot fund an extra slot in either slab.
        assert_eq!(HotCache::slab_slots(budget - 1, 120, RECORD_SIZES, true).unwrap(), [1559, 120]);
        for (mtp, floor) in [(false, 10), (true, 40)] {
            let minimum = 10 * RECORD_SIZE_ABSVQ + floor * RECORD_SIZE_MXFP4;
            assert_eq!(HotCache::slab_slots(minimum, 120, RECORD_SIZES, mtp).unwrap(), [10, floor]);
            assert!(HotCache::slab_slots(minimum - 1, 120, RECORD_SIZES, mtp).is_err());
        }
        // V3 proportional [18, 10] slab sizing gives equal slots per layer across both classes.
        let v3_sizes = [2_015_232, 1_622_016];
        let v3_budget = 80 * (18 * v3_sizes[0] + 10 * v3_sizes[1]);
        assert_eq!(HotCache::capacity(v3_budget, [18, 10], v3_sizes, 512, true).unwrap(), [1440, 800]);
    }

    fn test_cache(slots: [usize; 2]) -> HotCache {
        let mut classes = [0u8; 28];
        for c in classes.iter_mut().skip(26) {
            *c = 1;
        }
        HotCache::new_for_test(slots, &classes)
    }

    fn fill_hot(cache: &mut HotCache, layer: usize, scores: &[u16]) -> Vec<usize> {
        let mut slots = Vec::new();
        for (expert, &score) in scores.iter().enumerate() {
            let slot = cache.reserve(layer, expert).expect("reserve");
            cache.seed_lfu(layer, expert, score);
            slots.push(slot);
        }
        slots
    }

    #[test]
    fn cold_prefill_protects_routed_slots_and_prioritizes_repeat_hits() {
        let ledger = ExpertLedger::new(
            [0; LFU_LAYERS], RECORD_SIZES, [0; 2], [0; 2], nemochonk_store::LedgerSettings::default(),
        );
        let mut cache = test_cache([4, 1]);
        fill_hot(&mut cache, 0, &[0, 0, 0, 3]);
        assert!(cache.protect(0, 2));
        let mut buckets = vec![Vec::new(); LFU_EXPERTS];
        buckets[0].push(());
        buckets[4].push(());
        cache.plan_prefill(&ledger, 0, &buckets);
        assert!(cache.cold.is_none());
        cache.begin_cold_prefill();
        cache.plan_prefill(&ledger, 0, &buckets);
        assert!(cache.cold.as_ref().unwrap().plan.iter().all(Option::is_none));
        buckets[0].clear();
        buckets[5] = vec![(); 5];
        cache.plan_prefill(&ledger, 0, &buckets);
        let plan = &cache.cold.as_ref().unwrap().plan;
        assert!(matches!(plan[5], Some(Promotion::Hot(1))));
        assert!(plan[4].is_none());
        assert_eq!(cache.lfu_score(0, 0), LFU_ADMIT_MIN);
        cache.finish_prefill(4096);
        cache.plan_prefill(&ledger, 0, &buckets);
        assert!(cache.cold.is_none());
    }

    #[test]
    fn short_prompt_retention_is_single_chunk_and_leaves_vram_untouched() {
        let ledger = ExpertLedger::new(
            [0; LFU_LAYERS], RECORD_SIZES, [0; 2], [0; 2], nemochonk_store::LedgerSettings::default(),
        );
        let mut cache = test_cache([2, 1]);
        fill_hot(&mut cache, 0, &[0, 0]);
        let mut buckets = vec![Vec::new(); LFU_EXPERTS];
        buckets[0].push(());
        buckets[2] = vec![(); 3];
        for (tokens, chunk) in [(513, 1024), (257, 256), (28_744, 512)] {
            cache.begin_prompt(tokens, chunk);
            assert!(cache.cold.is_none());
        }
        for tokens in [70, 512] {
            cache.begin_prompt(tokens, 512);
            cache.plan_prefill(&ledger, 0, &buckets);
            assert!(cache.cold.as_ref().unwrap().plan.iter().all(Option::is_none));
            assert_eq!(cache.lfu_score(0, 0), 0);
            cache.finish_prefill(tokens);
            assert!(cache.cold.is_none());
        }
        cache.begin_prompt(70, 512);
        cache.finish_prefill(0);
        assert!(cache.cold.is_none());
    }

    #[test]
    fn short_prompt_exchanges_scan_roles_by_demand_without_moving_records() -> EResult<()> {
        let _guard = crate::tests::ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _gpu = Gpu::new()?;
        let path = nemochonk_model::test_checkpoint_dir().join("experts.nchk");
        let mut store = ExpertStore::open(
            nemochonk_store::StoreConfig::new(path)
                .with_slots([6, 1], [0, 0]).with_budgets(16 << 20, 0),
        )?;
        let layer = (0..LFU_LAYERS).find(|&l| store.ledger().class_of_layer(l) == 0).unwrap();
        store.submit_prefetch(layer, &[0, 1, 2])?;
        store.drain(100_000)?;
        store.reserve_streaming(0, &[(layer, 0), (layer, 1), (layer, 2)]);
        store.seed_ema(layer, 1, 10.0);
        let mut cache = test_cache([1, 1]);
        let mut buckets = vec![Vec::new(); LFU_EXPERTS];
        buckets[0].push(());
        buckets[4].push(());
        cache.begin_prompt(70, 512);
        cache.plan_prefill(store.ledger(), layer, &buckets);
        assert!(matches!(cache.cold.as_ref().unwrap().plan[4], Some(Promotion::Ram(2))));
        buckets[3] = vec![(); 3];
        buckets[5] = vec![(); 2];
        cache.plan_prefill(store.ledger(), layer, &buckets);
        let plan = &cache.cold.as_ref().unwrap().plan;
        assert!(plan[4].is_none());
        store.submit_prefetch(layer, &[3, 4, 5])?;
        store.drain(100_000)?;
        let before: Vec<_> = (0..6).map(|e| store.state(layer, e)).collect();
        for e in [3, 4, 5] {
            assert_eq!(cache.prefill_destination(&mut store, layer, e), None);
        }
        for (e, state) in before.into_iter().enumerate() {
            assert_eq!(store.state(layer, e), state);
            assert_eq!(store.ledger().is_prefill_resident(layer, e), matches!(e, 0 | 3 | 5));
        }
        Ok(())
    }

    #[test]
    fn cold_prefill_survives_short_turns_until_cumulative_threshold() {
        let mut cache = test_cache([4, 1]);
        cache.begin_cold_prefill();
        cache.begin_prompt(28, 512);
        let ledger = ExpertLedger::new(
            [0; LFU_LAYERS], RECORD_SIZES, [0; 2], [0; 2], nemochonk_store::LedgerSettings::default(),
        );
        fill_hot(&mut cache, 0, &[0, 0, 0, 0]);
        let mut buckets = vec![Vec::new(); LFU_EXPERTS];
        buckets[4].push(());
        cache.plan_prefill(&ledger, 0, &buckets);
        cache.finish_prefill(28);
        cache.finish_prefill(64);
        cache.finish_prefill(100);
        cache.plan_prefill(&ledger, 0, &buckets);
        assert!(matches!(cache.cold.as_ref().unwrap().plan[4], Some(Promotion::Hot(_))));
        cache.finish_prefill(3903);
        assert_eq!(cache.cold.as_ref().unwrap().tokens, 4095);
        cache.finish_prefill(1);
        assert!(cache.cold.is_none());
        cache.finish_prefill(25);
        assert!(cache.cold.is_none());
    }

    #[test]
    fn hot_cache_one_hit_cold_miss_never_evicts_hot_residents() {
        let mut cache = test_cache([4, 1]);
        let hot_slots = fill_hot(&mut cache, 0, &[8, 12, 10, 6]);
        cache.begin_decode_block();
        // First-ever miss: LFU becomes 1 (< LFU_ADMIT_MIN), must never admit.
        let score = cache.bump_lfu(0, 42);
        assert_eq!(score, 1);
        assert_eq!(cache.try_admit(0, 42, true), None);
        assert_eq!(cache.get(0, 42), None);
        for (expert, &slot) in hot_slots.iter().enumerate() {
            assert_eq!(cache.get(0, expert), Some(slot), "hot resident {expert} evicted");
        }
        // ram-only mode refuses admission even for a would-be-hot candidate.
        cache.seed_lfu(0, 42, 64);
        assert_eq!(cache.try_admit(0, 42, false), None);
        for (expert, &slot) in hot_slots.iter().enumerate() {
            assert_eq!(cache.get(0, expert), Some(slot));
        }
    }

    #[test]
    fn hot_cache_hot_candidate_with_3x_score_promotes_and_evicts_lowest_lfu() {
        let mut cache = test_cache([4, 1]);
        let hot_slots = fill_hot(&mut cache, 0, &[8, 4, 12, 6]);
        cache.begin_decode_block();
        let victim_slot = hot_slots[1];
        // 11 bumps -> score 11 < 3 * victim_score(4) = 12: still rejected.
        for i in 1..=11u16 {
            let score = cache.bump_lfu(0, 42);
            assert_eq!(score, i);
            assert_eq!(cache.try_admit(0, 42, true), None);
            assert_eq!(cache.get(0, 1), Some(victim_slot));
        }
        // 12th hit reaches 3x the lowest-LFU resident and promotes.
        let score = cache.bump_lfu(0, 42);
        assert_eq!(score, 12);
        let admitted = cache.try_admit(0, 42, true).expect("candidate should promote");
        assert_eq!(admitted, victim_slot, "must evict lowest-LFU (LRU tie-break) slot");
        assert_eq!(cache.get(0, 1), None);
        assert_eq!(cache.get(0, 42), Some(victim_slot));
        for expert in [0usize, 2, 3] {
            assert_eq!(cache.get(0, expert), Some(hot_slots[expert]));
        }
    }

    #[test]
    fn hot_cache_lfu_halving_decay_works() {
        let mut cache = test_cache([4, 1]);
        cache.seed_lfu(0, 0, 16);
        cache.seed_lfu(0, 1, 9);
        cache.seed_lfu(0, 2, 7);
        cache.seed_lfu(0, 3, 1);
        cache.halve_lfu();
        assert_eq!(cache.lfu_score(0, 0), 8);
        assert_eq!(cache.lfu_score(0, 1), 4);
        assert_eq!(cache.lfu_score(0, 2), 3);
        assert_eq!(cache.lfu_score(0, 3), 0);
        cache.halve_lfu();
        assert_eq!(cache.lfu_score(0, 0), 4);
        assert_eq!(cache.lfu_score(0, 1), 2);
        assert_eq!(cache.lfu_score(0, 2), 1);
        // Profile seeding gives nonzero earned protection even from a zeroed profile.
        assert!(lfu_seed_from_profile(0.0) >= 2);
        assert!(lfu_seed_from_profile(1000.0) >= lfu_seed_from_profile(0.0));
    }
}

#[test]
fn decode_epoch_wrap_invalidates_old_routes_and_guards() {
    let mut hot = HotCache::new_for_test([1, 1], &[0; 28]);
    hot.mark_active(0, 2);
    assert_eq!(hot.note_route(0, 2), 0);
    hot.stage_route(2, 123);
    assert_eq!(hot.note_route(0, 2), 123);
    hot.epoch = u32::MAX;
    hot.begin_decode_block();
    assert_ne!(hot.block_active[2], hot.epoch);
    assert_eq!(hot.note_route(0, 2), 0);
    assert_eq!(hot.lfu[2], 2);
}
