//! Engine-owned two-class VRAM hot-expert cache (exact record-sized slabs) and
//! pinned-RAM source tracking.

use crate::ops::{EResult, Gpu};
use nemochonk_cuda::{DeviceBuf, Event, Stream};
use nemochonk_store::{ExpertStore, NUM_CLASSES};
use std::collections::{HashMap, VecDeque};

pub const CLASS_ABSVQ: usize = 0;
pub const CLASS_MXFP4: usize = 1;
pub const RECORD_SIZE_ABSVQ: usize = 1_818_624;
pub const RECORD_SIZE_MXFP4: usize = 2_285_568;
pub const RECORD_SIZES: [usize; 2] = [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4];

#[derive(Debug, Default, Clone)]
pub struct CacheStats {
    pub requests: u64,
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub nvme_misses: u64,
    pub dma_bytes: u64,
    pub nvme_bytes: u64,
    pub cpu_lane_experts: u64,
    /// Silent NVMe re-fetches caused by a resident expert being evicted before
    /// its queued prefill wave reached DMA (should remain 0).
    pub nvme_resubmits: u64,
}

fn key_of(layer: usize, expert: usize) -> u64 {
    ((layer as u64) << 32) | expert as u64
}

pub struct HotCache {
    bufs: [DeviceBuf; 2],
    bases: [u64; 2],
    slots: [usize; 2],
    layer_class: [u8; 28],
    map: HashMap<u64, u32>,
    slot_tick: [Vec<u64>; 2],
    /// `ram_only` protection: experts loaded into VRAM at prewarm without a
    /// backing RAM copy must never be evicted by runtime RAM->VRAM staging.
    protected: [Vec<bool>; 2],
    free: [Vec<usize>; 2],
    lru: [VecDeque<(u64, u64)>; 2],
    tick: u64,
}

impl HotCache {
    /// Allocate exact two-class slabs inside `budget_bytes`.
    ///
    /// Class 1 (the 2 MXFP4 layers, 2,285,568 B/record) is sized to cover
    /// `10 * min(requested_chunk, 384/10)` co-resident experts while keeping the
    /// total slot count above the old uniform-slot layout (~2,700 slots plain).
    pub fn new(
        _gpu: &Gpu,
        budget_bytes: usize,
        layer_classes: &[u8; 28],
        requested_chunk: usize,
        mtp: bool,
    ) -> EResult<HotCache> {
        let min_c1 = if mtp { 40usize } else { 10usize };
        let mut c1 = (requested_chunk.max(1) * 10).min(384).max(min_c1);
        let min_c0 = 10usize;
        while c1 >= min_c1 && c1 * RECORD_SIZE_MXFP4 + min_c0 * RECORD_SIZE_ABSVQ > budget_bytes {
            if c1 == min_c1 {
                break;
            }
            c1 = c1.saturating_sub(10).max(min_c1);
        }
        if c1 * RECORD_SIZE_MXFP4 + min_c0 * RECORD_SIZE_ABSVQ > budget_bytes {
            return Err(format!(
                "VRAM hot-expert budget {budget_bytes} too small for 2-class slabs"
            )
            .into());
        }
        let c0 = (budget_bytes - c1 * RECORD_SIZE_MXFP4) / RECORD_SIZE_ABSVQ;
        if c0 < min_c0 {
            return Err("VRAM hot-expert budget too small for AbsVQ slab".into());
        }
        let buf0 = DeviceBuf::alloc(c0 * RECORD_SIZE_ABSVQ)?;
        let buf1 = DeviceBuf::alloc(c1 * RECORD_SIZE_MXFP4)?;
        let bases = [buf0.ptr() as u64, buf1.ptr() as u64];
        let slots = [c0, c1];
        let mut free = [Vec::new(), Vec::new()];
        for class in 0..2 {
            free[class] = (0..slots[class]).rev().collect();
        }
        Ok(HotCache {
            bufs: [buf0, buf1],
            bases,
            slots,
            layer_class: *layer_classes,
            map: HashMap::with_capacity((c0 + c1) * 2),
            slot_tick: [vec![0; c0], vec![0; c1]],
            protected: [vec![false; c0], vec![false; c1]],
            free,
            lru: [
                VecDeque::with_capacity(c0 * 4),
                VecDeque::with_capacity(c1 * 4),
            ],
            tick: 0,
        })
    }

    pub fn slots_total(&self) -> usize {
        self.slots[0] + self.slots[1]
    }
    pub fn slots_class(&self, class: usize) -> usize {
        self.slots[class]
    }
    pub fn bytes(&self) -> usize {
        self.bufs[0].len() + self.bufs[1].len()
    }
    pub fn class_of_layer(&self, layer: usize) -> usize {
        self.layer_class[layer] as usize
    }
    pub fn record_size_for_class(class: usize) -> usize {
        RECORD_SIZES[class]
    }
    pub fn slot_ptr(&self, layer: usize, slot: usize) -> u64 {
        let class = self.class_of_layer(layer);
        self.bases[class] + (slot * RECORD_SIZES[class]) as u64
    }
    pub fn slot_ptr_class(&self, class: usize, slot: usize) -> u64 {
        self.bases[class] + (slot * RECORD_SIZES[class]) as u64
    }

    pub fn get(&self, layer: usize, expert: usize) -> Option<usize> {
        self.map.get(&key_of(layer, expert)).map(|&s| s as usize)
    }

    /// Mark a resident hot expert as non-evictable (used by `--ram-only`
    /// prewarm for experts whose RAM slot was released after H2D).
    pub fn protect(&mut self, layer: usize, expert: usize) -> bool {
        let class = self.class_of_layer(layer);
        let Some(&slot) = self.map.get(&key_of(layer, expert)) else {
            return false;
        };
        let slot = slot as usize;
        if let Some(p) = self.protected[class].get_mut(slot) {
            *p = true;
            true
        } else {
            false
        }
    }

    pub fn is_protected(&self, layer: usize, expert: usize) -> bool {
        let class = self.class_of_layer(layer);
        self.map
            .get(&key_of(layer, expert))
            .and_then(|&s| self.protected[class].get(s as usize))
            .copied()
            .unwrap_or(false)
    }

    fn touch(&mut self, class: usize, key: u64, slot: usize) {
        self.tick += 1;
        self.slot_tick[class][slot] = self.tick;
        self.lru[class].push_back((self.tick, key));
    }

    /// Return slot in the layer's class slab, allocating or evicting LRU.
    pub fn reserve(&mut self, layer: usize, expert: usize) -> EResult<usize> {
        let class = self.class_of_layer(layer);
        let key = key_of(layer, expert);
        if let Some(&slot) = self.map.get(&key) {
            let slot = slot as usize;
            self.touch(class, key, slot);
            return Ok(slot);
        }
        let slot = if let Some(s) = self.free[class].pop() {
            s
        } else {
            loop {
                let Some((t, old_key)) = self.lru[class].pop_front() else {
                    return Err(format!("hot cache class {class} has no evictable slot").into());
                };
                if let Some(&old_slot) = self.map.get(&old_key) {
                    let old_slot = old_slot as usize;
                    if self.slot_tick[class][old_slot] == t {
                        if self.protected[class][old_slot] {
                            continue;
                        }
                        self.map.remove(&old_key);
                        break old_slot;
                    }
                }
            }
        };
        self.map.insert(key, slot as u32);
        self.touch(class, key, slot);
        Ok(slot)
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
            event: Event::new()?,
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
