//! Host-owned 3-tier exclusive expert residence ledger (28 MoE layers × 512 experts).
//!
//! Hard rule: an expert only becomes `Ram`/`Vram` when the host explicitly
//! completes its NVMe CQE / CUDA DMA event. Prefetch hints and submissions only
//! move an expert to `InFlightNvme` / `InFlightDma`.

use crate::StoreError;
use nemochonk_model::pack::NchkHeader;
use nemochonk_model::config::ExpertFormat;

pub const NUM_LAYERS: usize = 28;
pub const NUM_EXPERTS: usize = 512;
pub const NUM_EXPERT_IDS: usize = NUM_LAYERS * NUM_EXPERTS;
const NO_OWNER: u32 = u32::MAX;
const _: () = assert!(NUM_EXPERT_IDS < NO_OWNER as usize);

fn owner_id(id: u32) -> Option<usize> {
    (id != NO_OWNER).then_some(id as usize)
}

pub const NUM_CLASSES: usize = 2;
pub const CLASS_ABSVQ: usize = 0;
pub const CLASS_MXFP4: usize = 1;
pub const RECORD_SIZE_ABSVQ: usize = 1_818_624;
pub const RECORD_SIZE_MXFP4: usize = 2_285_568;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertState {
    NvmeOnly,
    Ram(u32),
    Vram(u32),
    InFlightNvme(u32),
    InFlightDma(u32),
}

impl ExpertState {
    pub fn is_resident(self) -> bool {
        matches!(self, ExpertState::Ram(_) | ExpertState::Vram(_))
    }
    pub fn is_in_flight(self) -> bool {
        matches!(self, ExpertState::InFlightNvme(_) | ExpertState::InFlightDma(_))
    }
}

#[derive(Debug, Clone)]
pub struct LedgerSettings {
    /// EMA multiplier applied once per `step()`.
    pub hotness_decay: f32,
    pub promote_threshold: f32,
    pub demote_threshold: f32,
    /// Minimum ticks between transitions of one expert (hysteresis cooldown).
    pub cooldown_ticks: u64,
    /// EMA bump applied on a prefetch hint.
    pub prefetch_hint_weight: f32,
    /// Cold-miss masking threshold: experts requested with routing weight
    /// below this are not fetched from NVMe. `0.0` = exact mode (no masking).
    pub cold_miss_mask_threshold: f32,
}

impl Default for LedgerSettings {
    fn default() -> Self {
        LedgerSettings {
            hotness_decay: 0.95,
            promote_threshold: 0.5,
            demote_threshold: 0.2,
            cooldown_ticks: 8,
            prefetch_hint_weight: 0.25,
            cold_miss_mask_threshold: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromotionPlan {
    pub layer: usize,
    pub expert: u32,
    pub vram_slot: u32,
    pub ram_slot: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidenceCounts {
    pub nvme_only: usize,
    pub ram: usize,
    pub vram: usize,
    pub in_flight_nvme: usize,
    pub in_flight_dma: usize,
}

#[derive(Debug, Clone)]
pub struct ExpertLedger {
    layer_class: [u8; NUM_LAYERS],
    record_sizes: [usize; NUM_CLASSES],
    settings: LedgerSettings,
    states: Vec<ExpertState>,
    ram_owner: [Vec<u32>; NUM_CLASSES],
    ram_free: [Vec<u32>; NUM_CLASSES],
    probation: [Vec<u32>; NUM_CLASSES],
    probation_index: [Vec<usize>; NUM_CLASSES],
    scan_slots: [usize; NUM_CLASSES],
    decoding: bool,
    hand: [usize; NUM_CLASSES],
    victim_start: [usize; NUM_CLASSES],
    decode_hits: Vec<u16>,
    ram_pinned: [Vec<bool>; NUM_CLASSES],
    vram_owner: [Vec<u32>; NUM_CLASSES],
    vram_free: [Vec<u32>; NUM_CLASSES],
    /// Fixed `[28][512] -> i32 slot_id` table (host mirror); `-1` = not VRAM.
    indirection: Vec<i32>,
    ema: Vec<f32>,
    last_change: Vec<u64>,
    dma_src_ram: Vec<u32>,
    tick: u64,
}

#[inline]
pub fn expert_eid(layer: usize, expert: usize) -> usize {
    layer * NUM_EXPERTS + expert
}

#[inline]
fn layer_of_eid(eid: usize) -> usize {
    eid / NUM_EXPERTS
}

#[inline]
fn expert_of_eid(eid: usize) -> usize {
    eid % NUM_EXPERTS
}

impl ExpertLedger {
    /// Build a ledger for the 28 MoE layers in `header` (order = header layer order).
    pub fn from_header(
        header: &NchkHeader,
        ram_slots: [u32; NUM_CLASSES],
        vram_slots: [u32; NUM_CLASSES],
        settings: LedgerSettings,
    ) -> Result<Self, StoreError> {
        if header.layers.len() != NUM_LAYERS {
            return Err(StoreError::Invalid(format!(
                "expected {NUM_LAYERS} MoE layers, header has {}",
                header.layers.len()
            )));
        }
        let mut layer_class = [0u8; NUM_LAYERS];
        let mut record_sizes = [0usize; NUM_CLASSES];
        for (i, layer) in header.layers.iter().enumerate() {
            let fmt = ExpertFormat::from_u32(layer.format_w1)?;
            let class = match fmt {
                ExpertFormat::AbsVq4d256 => CLASS_ABSVQ,
                ExpertFormat::Mxfp4 | ExpertFormat::AbsVq8d256 => CLASS_MXFP4,
                other => {
                    return Err(StoreError::Invalid(format!(
                        "layer {i}: unsupported W1 format {}",
                        other.as_str()
                    )))
                }
            };
            let rs = layer.record_size as usize;
            if record_sizes[class] != 0 && record_sizes[class] != rs {
                return Err(StoreError::Invalid(format!(
                    "layer {i}: inconsistent record size {rs} vs {} for class {class}",
                    record_sizes[class]
                )));
            }
            record_sizes[class] = rs;
            layer_class[i] = class as u8;
        }
        for (class, &sz) in record_sizes.iter().enumerate() {
            if sz == 0 {
                return Err(StoreError::Invalid(format!(
                    "no layers in slab class {class}"
                )));
            }
        }
        if header.layers.iter().any(|l| l.num_experts as usize != NUM_EXPERTS) {
            return Err(StoreError::Invalid("header experts-per-layer != 512".into()));
        }
        Ok(Self::new(
            layer_class,
            record_sizes,
            ram_slots,
            vram_slots,
            settings,
        ))
    }

    /// Deterministic constructor used by tests and custom layouts.
    pub fn new(
        layer_class: [u8; NUM_LAYERS],
        record_sizes: [usize; NUM_CLASSES],
        ram_slots: [u32; NUM_CLASSES],
        vram_slots: [u32; NUM_CLASSES],
        settings: LedgerSettings,
    ) -> Self {
        let mut owner_ram = Vec::new();
        let mut free_ram = Vec::new();
        let mut pinned_ram = Vec::new();
        let mut owner_vram = Vec::new();
        let mut free_vram = Vec::new();
        for c in 0..NUM_CLASSES {
            owner_ram.push(vec![NO_OWNER; ram_slots[c] as usize]);
            let mut rfree: Vec<u32> = (0..ram_slots[c]).collect();
            rfree.reverse();
            free_ram.push(rfree);
            pinned_ram.push(vec![false; ram_slots[c] as usize]);
            owner_vram.push(vec![NO_OWNER; vram_slots[c] as usize]);
            let mut vfree: Vec<u32> = (0..vram_slots[c]).collect();
            vfree.reverse();
            free_vram.push(vfree);
        }
        ExpertLedger {
            layer_class,
            record_sizes,
            settings,
            states: vec![ExpertState::NvmeOnly; NUM_EXPERT_IDS],
            ram_owner: owner_ram.try_into().unwrap(),
            ram_free: free_ram.try_into().unwrap(),
            probation: Default::default(),
            probation_index: Default::default(),
            scan_slots: [0; NUM_CLASSES],
            decoding: false,
            hand: [0; NUM_CLASSES],
            victim_start: [0; NUM_CLASSES],
            decode_hits: vec![0; NUM_EXPERT_IDS],
            ram_pinned: pinned_ram.try_into().unwrap(),
            vram_owner: owner_vram.try_into().unwrap(),
            vram_free: free_vram.try_into().unwrap(),
            indirection: vec![-1; NUM_EXPERT_IDS],
            ema: vec![0.0; NUM_EXPERT_IDS],
            last_change: vec![0; NUM_EXPERT_IDS],
            dma_src_ram: vec![u32::MAX; NUM_EXPERT_IDS],
            tick: 0,
        }
    }

    pub fn settings(&self) -> &LedgerSettings {
        &self.settings
    }

    pub fn settings_mut(&mut self) -> &mut LedgerSettings {
        &mut self.settings
    }

    pub fn cold_miss_mask_threshold(&self) -> f32 {
        self.settings.cold_miss_mask_threshold
    }

    pub fn set_cold_miss_mask_threshold(&mut self, threshold: f32) {
        self.settings.cold_miss_mask_threshold = threshold.max(0.0);
    }

    pub fn class_of_layer(&self, layer: usize) -> usize {
        self.layer_class[layer] as usize
    }

    pub fn record_size(&self, class: usize) -> usize {
        self.record_sizes[class]
    }

    pub fn ram_slots(&self, class: usize) -> usize {
        self.ram_owner[class].len()
    }

    /// Pin a resident RAM slot so eviction cannot overwrite it while a DMA/CPU
    /// consumer is reading from it. Returns true if the slot is Ram and pinned.
    pub fn pin_ram_slot(&mut self, class: usize, slot: u32) -> bool {
        let Some(slot_ref) = self.ram_owner[class].get(slot as usize) else {
            return false;
        };
        let Some(eid) = owner_id(*slot_ref) else {
            return false;
        };
        if !matches!(self.states[eid], ExpertState::Ram(s) if s == slot) {
            return false;
        }
        self.ram_pinned[class][slot as usize] = true;
        true
    }

    pub fn unpin_ram_slot(&mut self, class: usize, slot: u32) -> bool {
        if let Some(p) = self.ram_pinned[class].get_mut(slot as usize) {
            *p = false;
            true
        } else {
            false
        }
    }

    pub fn is_ram_slot_pinned(&self, class: usize, slot: u32) -> bool {
        self.ram_pinned[class]
            .get(slot as usize)
            .copied()
            .unwrap_or(false)
    }

    pub fn vram_slots(&self, class: usize) -> usize {
        self.vram_owner[class].len()
    }

    pub fn tick_count(&self) -> u64 {
        self.tick
    }

    pub fn state(&self, layer: usize, expert: usize) -> ExpertState {
        self.states[expert_eid(layer, expert)]
    }

    pub fn state_eid(&self, eid: usize) -> ExpertState {
        self.states[eid]
    }

    pub fn ema_score(&self, layer: usize, expert: usize) -> f32 {
        self.ema[expert_eid(layer, expert)]
    }

    pub fn indirection_table(&self) -> &[i32] {
        &self.indirection
    }

    pub fn indirection_device_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.indirection.len() * 4);
        for &v in &self.indirection {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    }

    pub fn ram_owner_of_slot(&self, class: usize, slot: u32) -> Option<usize> {
        self.ram_owner[class].get(slot as usize).copied().and_then(owner_id)
    }

    pub fn vram_owner_of_slot(&self, class: usize, slot: u32) -> Option<usize> {
        self.vram_owner[class].get(slot as usize).copied().and_then(owner_id)
    }

    pub fn step(&mut self) -> u64 {
        self.tick += 1;
        if self.tick.is_multiple_of(8) {
            for hits in &mut self.decode_hits {
                *hits >>= 1;
            }
        }
        let decay = self.settings.hotness_decay;
        for v in &mut self.ema {
            *v *= decay;
        }
        self.tick
    }

    pub fn record_access(&mut self, layer: usize, expert: usize) {
        let eid = expert_eid(layer, expert);
        self.ema[eid] = (self.ema[eid] + 1.0).min(1.0e6);
    }

    /// Seed EMA from a persisted hotness profile so prewarmed RAM/VRAM
    /// residents are never treated as zero-EMA eviction victims.
    pub fn seed_ema(&mut self, layer: usize, expert: usize, score: f32) {
        if layer >= NUM_LAYERS || expert >= NUM_EXPERTS {
            return;
        }
        let eid = expert_eid(layer, expert);
        let s = score.clamp(0.0, 1.0e6);
        if s > self.ema[eid] {
            self.ema[eid] = s;
        }
    }

    /// Frequency-weighted access bump (e.g. number of routed tokens for an
    /// expert in a prefill chunk) so one-token cold stragglers cannot evict
    /// genuinely hot experts.
    pub fn record_access_weighted(&mut self, layer: usize, expert: usize, weight: f32) {
        let eid = expert_eid(layer, expert);
        self.ema[eid] = (self.ema[eid] + weight.max(0.0)).min(1.0e6);
    }

    pub fn record_access_weighted_batch(&mut self, layer: usize, experts: &[(u32, f32)]) {
        for &(e, w) in experts {
            if (e as usize) < NUM_EXPERTS {
                self.record_access_weighted(layer, e as usize, w);
            }
        }
    }

    pub fn record_access_batch(&mut self, layer: usize, experts: &[u32]) {
        for &e in experts {
            if (e as usize) < NUM_EXPERTS {
                self.record_access(layer, e as usize);
            }
        }
    }

    /// Score demand on the RAM tier, not total router traffic. A VRAM
    /// admission leaves a redundant copy that can be reclaimed at no I/O
    /// cost. Never change residency here: the current batch still owns DMA.
    pub(crate) fn record_decode(
        &mut self, layer: usize, experts: &[u32], is_hot: impl Fn(usize) -> bool,
    ) {
        if self.probation[self.class_of_layer(layer)].is_empty() {
            self.record_access_batch(layer, experts);
            return;
        }
        let i = expert_eid(layer, 0);
        let scores = &mut self.ema[i..i + NUM_EXPERTS];
        // One decay per visit, independent of layer count and batch depth.
        for s in scores.iter_mut() {
            *s *= self.settings.hotness_decay;
        }
        for &e in experts {
            let e = e as usize;
            if let Some(s) = scores.get_mut(e) {
                *s = if is_hot(e) { 0.0 } else { *s + 1.0 };
            }
        }
    }

    pub fn record_prefetch_hint(&mut self, layer: usize, expert: usize) {
        let w = self.settings.prefetch_hint_weight;
        if w > 0.0 {
            let eid = expert_eid(layer, expert);
            self.ema[eid] = (self.ema[eid] + w).min(1.0e6);
        }
    }

    pub fn record_prefetch_hint_batch(&mut self, layer: usize, experts: &[u32]) {
        for &e in experts {
            if (e as usize) < NUM_EXPERTS {
                self.record_prefetch_hint(layer, e as usize);
            }
        }
    }

    /// Freeze the resident set after prewarm. The remaining slots form a
    /// FIFO for scans, speculative reads and first-touch decode misses.
    pub(crate) fn reserve_streaming(&mut self, class: usize, tail: &[(usize, usize)]) {
        let mut slots: Vec<_> = self.ram_free[class].iter().rev().copied().collect();
        self.scan_slots[class] = slots.len();
        // Decode and wide prefill prefixes can use the least popular
        // prewarm tail. Ordinary prefill waves stay inside scan_slots.
        for &(layer, expert) in tail {
            if let ExpertState::Ram(slot) = self.state(layer, expert) {
                debug_assert_eq!(self.class_of_layer(layer), class);
                slots.push(slot);
            }
        }
        let mut index = vec![usize::MAX; self.ram_slots(class)];
        for (i, &slot) in slots.iter().enumerate() {
            index[slot as usize] = i;
        }
        self.probation[class] = slots;
        self.probation_index[class] = index;
    }

    pub(crate) fn set_decoding(&mut self, decoding: bool) {
        self.decoding = decoding;
        self.hand.fill(0);
    }

    /// Only actual decode demand counts for admission, not prefill or hints.
    /// Promote in place by exchanging slot roles, never the record bytes.
    pub(crate) fn note_decode(&mut self, layer: usize, expert: usize) {
        let class = self.class_of_layer(layer);
        if self.probation[class].is_empty() {
            return;
        }
        let eid = expert_eid(layer, expert);
        let hits = self.decode_hits[eid].saturating_add(1);
        self.decode_hits[eid] = hits;
        if hits < 2 {
            return;
        }
        let ExpertState::Ram(slot) = self.states[eid] else { return };
        let index = self.probation_index[class][slot as usize];
        if index == usize::MAX {
            return;
        }
        let mut best = hits / 2;
        let mut victim = None;
        let owners = &self.ram_owner[class];
        for offset in 0..owners.len() {
            let s = (self.victim_start[class] + offset) % owners.len();
            let Some(other) = owner_id(owners[s]) else { continue };
            let score = self.decode_hits[other];
            if score >= best || self.ram_pinned[class][s]
                || !matches!(self.states[other], ExpertState::Ram(_))
                || self.probation_index[class][s] != usize::MAX
            {
                continue;
            }
            best = score;
            victim = Some(s as u32);
            if best == 0 {
                break;
            }
        }
        if let Some(s) = victim {
            self.probation[class][index] = s;
            self.probation_index[class][slot as usize] = usize::MAX;
            self.probation_index[class][s as usize] = index;
            self.victim_start[class] = s as usize + 1;
        }
    }

    /// Includes the prewarm tail that becomes probationary only in decode.
    pub fn is_prefill_resident(&self, layer: usize, expert: usize) -> bool {
        let class = self.class_of_layer(layer);
        let ExpertState::Ram(slot) = self.state(layer, expert) else { return false };
        !self.probation[class].is_empty()
            && self.probation_index[class][slot as usize] >= self.scan_slots[class]
    }

    pub(crate) fn promote_scan(&mut self, layer: usize, expert: usize, victim: usize) {
        let class = self.class_of_layer(layer);
        if self.decoding || !self.is_prefill_resident(layer, victim) {
            return;
        }
        let ExpertState::Ram(slot) = self.state(layer, expert) else { return };
        let ExpertState::Ram(other) = self.state(layer, victim) else { return };
        let i = self.probation_index[class][slot as usize];
        if i >= self.scan_slots[class] || self.ram_pinned[class][other as usize] {
            return;
        }
        let j = self.probation_index[class][other as usize];
        self.probation[class][i] = other;
        if j != usize::MAX {
            self.probation[class][j] = slot;
        }
        self.probation_index[class].swap(slot as usize, other as usize);
    }

    pub(crate) fn alloc_stream_slot(&mut self, class: usize) -> Option<u32> {
        let n = self.scan_slots[class];
        if n == 0 || !self.ram_free[class].is_empty() {
            return self.alloc_ram_slot(class, None);
        }
        if self.decoding {
            return self.decode_victim(class);
        }
        self.scan_victim(class, n, None)
    }

    /// Rotate over a bounded sample instead of scanning the entire slab
    /// on every miss. If a window is all pinned or in flight, continue
    /// until a valid victim is found or the whole slab has been visited.
    fn decode_victim(&mut self, class: usize) -> Option<u32> {
        const SAMPLE: usize = 128;
        let owners = &self.ram_owner[class];
        let mut i = self.hand[class] % owners.len();
        let mut best = None;
        for visited in 1..=owners.len() {
            let s = i;
            i += 1;
            if i == owners.len() { i = 0; }
            if let Some(eid) = owner_id(owners[s]) {
                if !self.ram_pinned[class][s] && self.states[eid] == ExpertState::Ram(s as u32) {
                    // On ties spend the probationary slot first. Keep the
                    // decision deterministic regardless of CQE ordering.
                    let protected = self.probation_index[class][s] == usize::MAX;
                    let key = (self.ema[eid], protected, eid, s);
                    if best.is_none_or(|old| key < old) {
                        best = Some(key);
                    }
                }
            }
            if visited >= SAMPLE && best.is_some() { break; }
        }
        let (_, _, eid, s) = best?;
        self.hand[class] = i;
        self.states[eid] = ExpertState::NvmeOnly;
        self.ram_owner[class][s] = NO_OWNER;
        self.last_change[eid] = self.tick;
        Some(s as u32)
    }

    /// The only allocator running before the final router fence. Exclude
    /// *all* current-layer slots (including unobserved suffix hits) until
    /// the wave scheduler can acquire its normal DMA pins.
    pub(crate) fn alloc_prefix_slot(&mut self, layer: usize, extra: usize) -> Option<u32> {
        let class = self.class_of_layer(layer);
        let n = self.scan_slots[class];
        if self.decoding || n == 0 {
            return None;
        }
        if let Some(slot) = self.ram_free[class].pop() {
            return Some(slot);
        }
        let limit = n.saturating_add(extra).min(self.probation[class].len());
        self.scan_victim(class, limit, Some(layer))
    }

    fn scan_victim(&mut self, class: usize, n: usize, protect: Option<usize>) -> Option<u32> {
        self.hand[class] %= n;
        for _ in 0..n {
            let slot = self.probation[class][self.hand[class]];
            self.hand[class] = (self.hand[class] + 1) % n;
            let s = slot as usize;
            let Some(eid) = owner_id(self.ram_owner[class][s]) else { continue };
            if protect == Some(layer_of_eid(eid)) || self.ram_pinned[class][s]
                || self.states[eid] != ExpertState::Ram(slot)
            {
                continue;
            }
            self.states[eid] = ExpertState::NvmeOnly;
            self.ram_owner[class][s] = NO_OWNER;
            self.last_change[eid] = self.tick;
            return Some(slot);
        }
        None
    }

    /// Allocate a free RAM slot for `class`, evicting the coldest `Ram`
    /// resident (excluding `protected`) if necessary.
    pub fn alloc_ram_slot(&mut self, class: usize, protected: Option<usize>) -> Option<u32> {
        if let Some(slot) = self.ram_free[class].pop() {
            debug_assert!(self.ram_owner[class][slot as usize] == NO_OWNER);
            return Some(slot);
        }
        // Winning policy (Variant A): lowest-EMA eviction with deterministic
        // eid tie-break, flat +1 per unique expert access, no prefill seed.
        let mut victim: Option<(usize, u32, f32)> = None;
        for (slot, owner) in self.ram_owner[class].iter().enumerate() {
            let Some(eid) = owner_id(*owner) else { continue };
            if Some(eid) == protected || self.ram_pinned[class][slot] {
                continue;
            }
            if !matches!(self.states[eid], ExpertState::Ram(s) if s == slot as u32) {
                continue;
            }
            let score = self.ema[eid];
            let better = match victim {
                None => true,
                Some((ve, vs, vscore)) => {
                    score < vscore
                        || (score == vscore
                            && (eid < ve || (eid == ve && (slot as u32) < vs)))
                }
            };
            if better {
                victim = Some((eid, slot as u32, score));
            }
        }
        let (eid, slot, _) = victim?;
        self.states[eid] = ExpertState::NvmeOnly;
        self.ram_owner[class][slot as usize] = NO_OWNER;
        self.ram_pinned[class][slot as usize] = false;
        self.last_change[eid] = self.tick;
        Some(slot)
    }

    /// Return a slot that failed to enter service (must have no owner).
    pub fn free_ram_slot(&mut self, class: usize, slot: u32) {
        if let Some(slot_ref) = self.ram_owner[class].get(slot as usize) {
            if *slot_ref == NO_OWNER && !self.ram_free[class].contains(&slot) {
                if let Some(p) = self.ram_pinned[class].get_mut(slot as usize) {
                    *p = false;
                }
                self.ram_free[class].push(slot);
            }
        }
    }

    /// Release a resident, unpinned `Ram` expert back to `NvmeOnly` and return
    /// its slot to the class free list. Refuses pinned slots or non-Ram states.
    /// Returns true iff the expert was released.
    pub fn release_ram_expert(&mut self, layer: usize, expert: usize) -> bool {
        if layer >= NUM_LAYERS || expert >= NUM_EXPERTS {
            return false;
        }
        let eid = expert_eid(layer, expert);
        let ExpertState::Ram(slot) = self.states[eid] else {
            return false;
        };
        let class = self.layer_class[layer] as usize;
        let slot_idx = slot as usize;
        if self.ram_owner_of_slot(class, slot) != Some(eid) {
            return false;
        }
        if self.ram_pinned[class]
            .get(slot_idx)
            .copied()
            .unwrap_or(false)
        {
            return false;
        }
        self.states[eid] = ExpertState::NvmeOnly;
        self.ram_owner[class][slot_idx] = NO_OWNER;
        self.ram_pinned[class][slot_idx] = false;
        if !self.ram_free[class].contains(&slot) {
            self.ram_free[class].push(slot);
        }
        self.last_change[eid] = self.tick;
        true
    }

    /// Allocate a free VRAM slot for `class`. If none is free, evict a `Vram`
    /// resident (lowest EMA), honoring cooldown and optional hysteresis.
    pub fn alloc_vram_slot(
        &mut self,
        class: usize,
        protected: Option<usize>,
        respect_cooldown: bool,
        require_demote_hysteresis: bool,
    ) -> Option<u32> {
        if let Some(slot) = self.vram_free[class].pop() {
            debug_assert!(self.vram_owner[class][slot as usize] == NO_OWNER);
            return Some(slot);
        }
        let mut victim: Option<(usize, u32, f32)> = None;
        for (slot, owner) in self.vram_owner[class].iter().enumerate() {
            let Some(eid) = owner_id(*owner) else { continue };
            if Some(eid) == protected {
                continue;
            }
            if !matches!(self.states[eid], ExpertState::Vram(s) if s == slot as u32) {
                continue;
            }
            if respect_cooldown
                && self.tick.saturating_sub(self.last_change[eid]) < self.settings.cooldown_ticks
            {
                continue;
            }
            let score = self.ema[eid];
            if require_demote_hysteresis && score > self.settings.demote_threshold {
                continue;
            }
            let better = match victim {
                None => true,
                Some((ve, vs, vscore)) => {
                    score < vscore || (score == vscore && (eid < ve || (eid == ve && (slot as u32) < vs)))
                }
            };
            if better {
                victim = Some((eid, slot as u32, score));
            }
        }
        let (eid, slot, _) = victim?;
        self.states[eid] = ExpertState::NvmeOnly;
        self.indirection[eid] = -1;
        self.vram_owner[class][slot as usize] = NO_OWNER;
        self.last_change[eid] = self.tick;
        Some(slot)
    }

    pub fn free_vram_slot(&mut self, class: usize, slot: u32) {
        if let Some(slot_ref) = self.vram_owner[class].get(slot as usize) {
            if *slot_ref == NO_OWNER && !self.vram_free[class].contains(&slot) {
                self.vram_free[class].push(slot);
            }
        }
    }

    /// Explicitly evict a `Vram` expert (used by maintenance). Returns true if evicted.
    pub fn evict_vram_expert(&mut self, layer: usize, expert: usize) -> bool {
        let eid = expert_eid(layer, expert);
        if let ExpertState::Vram(slot) = self.states[eid] {
            let class = self.layer_class[layer] as usize;
            self.states[eid] = ExpertState::NvmeOnly;
            self.indirection[eid] = -1;
            self.vram_owner[class][slot as usize] = NO_OWNER;
            self.vram_free[class].push(slot);
            self.last_change[eid] = self.tick;
            true
        } else {
            false
        }
    }

    pub fn begin_nvme_read(&mut self, layer: usize, expert: usize, ram_slot: u32) -> bool {
        let eid = expert_eid(layer, expert);
        let class = self.layer_class[layer] as usize;
        if self.states[eid] != ExpertState::NvmeOnly {
            return false;
        }
        if self.ram_owner_of_slot(class, ram_slot).is_some() {
            return false;
        }
        self.ram_owner[class][ram_slot as usize] = eid as u32;
        self.states[eid] = ExpertState::InFlightNvme(ram_slot);
        true
    }

    pub fn complete_nvme_read(&mut self, layer: usize, expert: usize, ram_slot: u32) -> bool {
        let eid = expert_eid(layer, expert);
        if self.states[eid] != ExpertState::InFlightNvme(ram_slot) {
            return false;
        }
        let class = self.layer_class[layer] as usize;
        if self.ram_owner_of_slot(class, ram_slot) != Some(eid) {
            return false;
        }
        self.states[eid] = ExpertState::Ram(ram_slot);
        self.last_change[eid] = self.tick;
        true
    }

    pub fn fail_nvme_read(&mut self, layer: usize, expert: usize, ram_slot: u32) -> bool {
        let eid = expert_eid(layer, expert);
        if self.states[eid] != ExpertState::InFlightNvme(ram_slot) {
            return false;
        }
        let class = self.layer_class[layer] as usize;
        self.states[eid] = ExpertState::NvmeOnly;
        if self.ram_owner_of_slot(class, ram_slot) == Some(eid) {
            self.ram_owner[class][ram_slot as usize] = NO_OWNER;
            self.ram_free[class].push(ram_slot);
        }
        self.last_change[eid] = self.tick;
        true
    }

    pub fn begin_dma(
        &mut self,
        layer: usize,
        expert: usize,
        vram_slot: u32,
        ram_slot: u32,
    ) -> bool {
        let eid = expert_eid(layer, expert);
        let class = self.layer_class[layer] as usize;
        if self.states[eid] != ExpertState::Ram(ram_slot) {
            return false;
        }
        if self.ram_owner_of_slot(class, ram_slot) != Some(eid) {
            return false;
        }
        if self.vram_owner_of_slot(class, vram_slot).is_some() {
            return false;
        }
        self.vram_owner[class][vram_slot as usize] = eid as u32;
        self.dma_src_ram[eid] = ram_slot;
        self.states[eid] = ExpertState::InFlightDma(vram_slot);
        true
    }

    pub fn complete_dma(&mut self, layer: usize, expert: usize, vram_slot: u32) -> bool {
        let eid = expert_eid(layer, expert);
        if self.states[eid] != ExpertState::InFlightDma(vram_slot) {
            return false;
        }
        let class = self.layer_class[layer] as usize;
        if self.vram_owner_of_slot(class, vram_slot) != Some(eid) {
            return false;
        }
        self.states[eid] = ExpertState::Vram(vram_slot);
        self.indirection[eid] = vram_slot as i32;
        let ram_slot = self.dma_src_ram[eid];
        if ram_slot != u32::MAX
            && self.ram_owner_of_slot(class, ram_slot) == Some(eid)
        {
            self.ram_owner[class][ram_slot as usize] = NO_OWNER;
            self.ram_free[class].push(ram_slot);
        }
        self.dma_src_ram[eid] = u32::MAX;
        self.last_change[eid] = self.tick;
        true
    }

    pub fn fail_dma(&mut self, layer: usize, expert: usize, vram_slot: u32) -> bool {
        let eid = expert_eid(layer, expert);
        if self.states[eid] != ExpertState::InFlightDma(vram_slot) {
            return false;
        }
        let class = self.layer_class[layer] as usize;
        let ram_slot = self.dma_src_ram[eid];
        self.states[eid] = if ram_slot != u32::MAX {
            ExpertState::Ram(ram_slot)
        } else {
            ExpertState::NvmeOnly
        };
        if self.vram_owner_of_slot(class, vram_slot) == Some(eid) {
            self.vram_owner[class][vram_slot as usize] = NO_OWNER;
            self.vram_free[class].push(vram_slot);
        }
        self.dma_src_ram[eid] = u32::MAX;
        self.last_change[eid] = self.tick;
        true
    }

    /// Background promotion planning: pick hot `Ram` experts (EMA >= promote
    /// threshold, cooldown elapsed), reserve a VRAM slot (free or cold victim
    /// with EMA <= demote threshold) and transition them to `InFlightDma`.
    pub fn plan_promotions(&mut self, max: usize) -> Vec<PromotionPlan> {
        let mut candidates: Vec<(f32, usize)> = Vec::new();
        for eid in 0..NUM_EXPERT_IDS {
            if !matches!(self.states[eid], ExpertState::Ram(_)) {
                continue;
            }
            let score = self.ema[eid];
            if score < self.settings.promote_threshold {
                continue;
            }
            if self.tick.saturating_sub(self.last_change[eid]) < self.settings.cooldown_ticks {
                continue;
            }
            candidates.push((score, eid));
        }
        candidates.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        let mut plans = Vec::new();
        for (_, eid) in candidates {
            if plans.len() >= max {
                break;
            }
            let layer = layer_of_eid(eid);
            let expert = expert_of_eid(eid);
            let class = self.layer_class[layer] as usize;
            let ExpertState::Ram(ram_slot) = self.states[eid] else {
                continue;
            };
            let Some(vram_slot) = self.alloc_vram_slot(class, Some(eid), true, true) else {
                continue;
            };
            if self.begin_dma(layer, expert, vram_slot, ram_slot) {
                plans.push(PromotionPlan {
                    layer,
                    expert: expert as u32,
                    vram_slot,
                    ram_slot,
                });
            } else {
                self.free_vram_slot(class, vram_slot);
            }
        }
        plans
    }

    /// Background cold eviction: demote `Vram` experts whose EMA <= demote
    /// threshold and whose cooldown has elapsed. Returns `(layer, expert)`.
    pub fn plan_evictions(&mut self, max: usize) -> Vec<(usize, usize)> {
        let mut candidates: Vec<(f32, usize)> = Vec::new();
        for eid in 0..NUM_EXPERT_IDS {
            if !matches!(self.states[eid], ExpertState::Vram(_)) {
                continue;
            }
            if self.tick.saturating_sub(self.last_change[eid]) < self.settings.cooldown_ticks {
                continue;
            }
            let score = self.ema[eid];
            if score > self.settings.demote_threshold {
                continue;
            }
            candidates.push((score, eid));
        }
        candidates.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        let mut evicted = Vec::new();
        for (_, eid) in candidates {
            if evicted.len() >= max {
                break;
            }
            let layer = layer_of_eid(eid);
            let expert = expert_of_eid(eid);
            if self.evict_vram_expert(layer, expert) {
                evicted.push((layer, expert));
            }
        }
        evicted
    }

    pub fn resident_counts(&self) -> ResidenceCounts {
        let mut c = ResidenceCounts::default();
        for &s in &self.states {
            match s {
                ExpertState::NvmeOnly => c.nvme_only += 1,
                ExpertState::Ram(_) => c.ram += 1,
                ExpertState::Vram(_) => c.vram += 1,
                ExpertState::InFlightNvme(_) => c.in_flight_nvme += 1,
                ExpertState::InFlightDma(_) => c.in_flight_dma += 1,
            }
        }
        c
    }
}
