//! Engine-owned VRAM hot-expert cache using uniform maximum-record slots and O(1) LRU.

use crate::ops::{EResult, Gpu};
use nemochonk_cuda::DeviceBuf;
use std::collections::{HashMap, VecDeque};

// Uniform slot size accommodates both AbsVQ (1,818,624 B) and MXFP4 (2,285,568 B) records.
pub const SLOT_SIZE: usize = 2_285_568;

#[derive(Debug, Default, Clone)]
pub struct CacheStats {
    pub requests: u64,
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub nvme_misses: u64,
    pub dma_bytes: u64,
    pub nvme_bytes: u64,
}

fn key_of(layer: usize, expert: usize) -> u64 {
    ((layer as u64) << 32) | expert as u64
}

pub struct HotCache {
    buf: DeviceBuf,
    base: u64,
    slots: usize,
    map: HashMap<u64, usize>,
    slot_tick: Vec<u64>,
    free: Vec<usize>,
    lru: VecDeque<(u64, u64)>,
    tick: u64,
}

impl HotCache {
    pub fn new(gpu: &Gpu, budget_bytes: usize) -> EResult<HotCache> {
        let slots = budget_bytes / SLOT_SIZE;
        if slots == 0 {
            return Err("VRAM hot-expert budget is too small for even one expert slot".into());
        }
        let bytes = slots * SLOT_SIZE;
        let buf = DeviceBuf::alloc(bytes)?;
        let base = buf.ptr() as u64;
        let mut free = Vec::with_capacity(slots);
        for i in (0..slots).rev() {
            free.push(i);
        }
        let _ = gpu;
        Ok(HotCache {
            buf,
            base,
            slots,
            map: HashMap::with_capacity(slots * 2),
            slot_tick: vec![0; slots],
            free,
            lru: VecDeque::with_capacity(slots * 4),
            tick: 0,
        })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }
    pub fn bytes(&self) -> usize {
        self.buf.len()
    }
    pub fn slot_ptr(&self, slot: usize) -> u64 {
        self.base + (slot * SLOT_SIZE) as u64
    }

    pub fn get(&self, layer: usize, expert: usize) -> Option<usize> {
        self.map.get(&key_of(layer, expert)).copied()
    }

    fn touch(&mut self, key: u64, slot: usize) {
        self.tick += 1;
        self.slot_tick[slot] = self.tick;
        self.lru.push_back((self.tick, key));
    }

    /// Return slot for (layer, expert), allocating or evicting LRU as needed.
    pub fn reserve(&mut self, layer: usize, expert: usize) -> EResult<usize> {
        let key = key_of(layer, expert);
        if let Some(&slot) = self.map.get(&key) {
            self.touch(key, slot);
            return Ok(slot);
        }
        let slot = if let Some(s) = self.free.pop() {
            s
        } else {
            loop {
                let Some((t, old_key)) = self.lru.pop_front() else {
                    return Err("hot cache has no evictable slot".into());
                };
                if let Some(&old_slot) = self.map.get(&old_key) {
                    if self.slot_tick[old_slot] == t {
                        self.map.remove(&old_key);
                        break old_slot;
                    }
                }
            }
        };
        self.map.insert(key, slot);
        self.touch(key, slot);
        Ok(slot)
    }
}
