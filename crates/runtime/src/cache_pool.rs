//! Unified fungible byte-slab cache allocator modeled on `ekzhang/resin`'s `CachePool`.
//!
//! All KV cache flavors (full-context, sliding-window with guard bands, draft KV,
//! Engram token rings) and private/checkpointed recurrent states (GDP, GDN, Mamba-2,
//! Inkling-2 `sconv`) share one flat pool of equal-sized physical slabs.
//! Slab 0 is reserved as the null/padding slab; live slabs are 1-indexed.

#![forbid(unsafe_code)]

use std::fmt;

pub type GroupId = usize;
pub type SlabId = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvGroupFamily {
    /// Paged token-indexed history (full attention, SWA ring, draft KV, Engram ring).
    History,
    /// Fixed per-sequence recurrent state (GDP, GDN, Mamba-2, sconv) with snapshots.
    State,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvRetention {
    FullContext,
    /// Cyclic sliding window storing `window_tokens` slots while reading at most
    /// `read_window_tokens` keys per query. Guard band `window - read_window + 1`
    /// allows speculative verification without overwriting readable history.
    SlidingWindow {
        window_tokens: usize,
        read_window_tokens: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvGroupLayout {
    pub block_tokens: usize,
    pub blocks_per_slab: usize,
    pub family: KvGroupFamily,
    pub retention: KvRetention,
}

impl KvGroupLayout {
    /// Maximum tokens that may be appended in a single chunk/verify pass
    /// without aliasing slots still readable by the earliest query in the pass.
    pub fn max_write_tokens(&self) -> Option<usize> {
        match self.retention {
            KvRetention::FullContext => None,
            KvRetention::SlidingWindow {
                window_tokens,
                read_window_tokens,
            } => Some(window_tokens.saturating_sub(read_window_tokens) + 1),
        }
    }

    /// Fixed number of blocks required to hold a sliding window's resident ring.
    pub fn window_resident_blocks(&self) -> Option<usize> {
        match self.retention {
            KvRetention::FullContext => None,
            KvRetention::SlidingWindow { window_tokens, .. } => {
                if window_tokens <= 1 {
                    Some(1)
                } else {
                    Some(1 + (window_tokens - 1).div_ceil(self.block_tokens.max(1)))
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageHandle {
    pub group: GroupId,
    pub slab: SlabId,
    pub slot: u32,
    pub generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachePoolError {
    InvalidGroup(GroupId),
    OutOfSlabs,
    StaleHandle(PageHandle),
    NotShared(PageHandle),
}

impl fmt::Display for CachePoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CachePoolError::InvalidGroup(g) => write!(f, "invalid cache group {g}"),
            CachePoolError::OutOfSlabs => write!(f, "cache pool exhausted (no free slabs)"),
            CachePoolError::StaleHandle(h) => write!(f, "stale or freed page handle {h:?}"),
            CachePoolError::NotShared(h) => write!(f, "page handle is not shared {h:?}"),
        }
    }
}

impl std::error::Error for CachePoolError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotMode {
    Free,
    Mutable,
    Shared,
}

#[derive(Debug, Clone)]
struct SlotState {
    mode: SlotMode,
    refs: u32,
}

#[derive(Debug, Clone)]
struct SlabState {
    group: Option<GroupId>,
    generation: u64,
    used_slots: usize,
    slots: Vec<SlotState>,
}

/// Unified fungible byte-slab allocator with COW page sharing and generation checks.
pub struct CachePool {
    groups: Vec<KvGroupLayout>,
    /// 1-indexed physical slabs (`slabs[0]` is reserved null/padding slab).
    slabs: Vec<SlabState>,
    free_slabs: Vec<SlabId>,
    /// Per-group list of bound slabs that still have at least one free slot.
    partial_slabs: Vec<Vec<SlabId>>,
    next_generation: u64,
}

impl CachePool {
    pub fn new(slab_capacity: usize, groups: Vec<KvGroupLayout>) -> Self {
        let mut slabs = Vec::with_capacity(slab_capacity + 1);
        // Slab 0: reserved null/padding slab.
        slabs.push(SlabState {
            group: None,
            generation: 0,
            used_slots: 0,
            slots: Vec::new(),
        });
        let mut free_slabs = Vec::with_capacity(slab_capacity);
        for id in (1..=slab_capacity as SlabId).rev() {
            free_slabs.push(id);
        }
        for _ in 0..slab_capacity {
            slabs.push(SlabState {
                group: None,
                generation: 0,
                used_slots: 0,
                slots: Vec::new(),
            });
        }
        let partial_slabs = vec![Vec::new(); groups.len()];
        CachePool {
            groups,
            slabs,
            free_slabs,
            partial_slabs,
            next_generation: 1,
        }
    }

    pub fn slab_capacity(&self) -> usize {
        self.slabs.len().saturating_sub(1)
    }

    pub fn free_slab_count(&self) -> usize {
        self.free_slabs.len()
    }

    pub fn group_layout(&self, group: GroupId) -> Option<&KvGroupLayout> {
        self.groups.get(group)
    }

    /// Allocate one exclusive mutable page in `group`, binding a new fungible
    /// slab if no partial slab has free slots.
    pub fn alloc_mutable(&mut self, group: GroupId) -> Result<PageHandle, CachePoolError> {
        let layout = *self
            .groups
            .get(group)
            .ok_or(CachePoolError::InvalidGroup(group))?;
        let bps = layout.blocks_per_slab.max(1);

        let slab_id = if let Some(&sid) = self.partial_slabs[group].last() {
            sid
        } else {
            let sid = self.free_slabs.pop().ok_or(CachePoolError::OutOfSlabs)?;
            let gen = self.next_generation;
            self.next_generation += 1;
            let st = &mut self.slabs[sid as usize];
            st.group = Some(group);
            st.generation = gen;
            st.used_slots = 0;
            st.slots.clear();
            st.slots.resize(
                bps,
                SlotState {
                    mode: SlotMode::Free,
                    refs: 0,
                },
            );
            self.partial_slabs[group].push(sid);
            sid
        };

        let st = &mut self.slabs[slab_id as usize];
        let slot_idx = st
            .slots
            .iter()
            .position(|s| s.mode == SlotMode::Free)
            .expect("partial slab must have a free slot");
        st.slots[slot_idx] = SlotState {
            mode: SlotMode::Mutable,
            refs: 1,
        };
        st.used_slots += 1;
        let gen = st.generation;
        if st.used_slots == st.slots.len() {
            if let Some(pos) = self.partial_slabs[group].iter().position(|&x| x == slab_id) {
                self.partial_slabs[group].swap_remove(pos);
            }
        }
        Ok(PageHandle {
            group,
            slab: slab_id,
            slot: slot_idx as u32,
            generation: gen,
        })
    }

    /// Transition a mutable page to immutable shared (prefix-cacheable) mode.
    pub fn mark_shared(&mut self, h: PageHandle) -> Result<(), CachePoolError> {
        let slot = self.slot_mut(h)?;
        slot.mode = SlotMode::Shared;
        Ok(())
    }

    /// Increment reference count on a shared page (O(1) prefix sharing).
    pub fn retain_shared(&mut self, h: PageHandle) -> Result<(), CachePoolError> {
        let slot = self.slot_mut(h)?;
        if slot.mode != SlotMode::Shared {
            return Err(CachePoolError::NotShared(h));
        }
        slot.refs = slot.refs.saturating_add(1);
        Ok(())
    }

    /// Copy-on-write reclaim: if `h` has `refs == 1`, reclaim exclusive write
    /// access in place (0 copy!); otherwise release one ref and allocate a fresh
    /// mutable page (returning `(new_handle, needs_copy)`).
    pub fn cow_reclaim(&mut self, h: PageHandle) -> Result<(PageHandle, bool), CachePoolError> {
        let is_unique = {
            let slot = self.slot_mut(h)?;
            slot.refs == 1
        };
        if is_unique {
            let slot = self.slot_mut(h)?;
            slot.mode = SlotMode::Mutable;
            return Ok((h, false));
        }
        let fresh = self.alloc_mutable(h.group)?;
        self.release(h)?;
        Ok((fresh, true))
    }

    /// Release one reference; frees the slot and returns the slab to the
    /// fungible pool when its last slot is released.
    pub fn release(&mut self, h: PageHandle) -> Result<(), CachePoolError> {
        let group = h.group;
        let st = self
            .slabs
            .get_mut(h.slab as usize)
            .ok_or(CachePoolError::StaleHandle(h))?;
        if st.group != Some(group) || st.generation != h.generation {
            return Err(CachePoolError::StaleHandle(h));
        }
        let total_slots = st.slots.len();
        let slot = st
            .slots
            .get_mut(h.slot as usize)
            .ok_or(CachePoolError::StaleHandle(h))?;
        if slot.mode == SlotMode::Free || slot.refs == 0 {
            return Err(CachePoolError::StaleHandle(h));
        }
        slot.refs -= 1;
        if slot.refs == 0 {
            let was_full = st.used_slots == total_slots;
            slot.mode = SlotMode::Free;
            st.used_slots -= 1;
            if st.used_slots == 0 {
                if let Some(pos) = self.partial_slabs[group].iter().position(|&x| x == h.slab) {
                    self.partial_slabs[group].swap_remove(pos);
                }
                st.group = None;
                st.slots.clear();
                self.free_slabs.push(h.slab);
            } else if was_full {
                self.partial_slabs[group].push(h.slab);
            }
        }
        Ok(())
    }

    fn slot_mut(&mut self, h: PageHandle) -> Result<&mut SlotState, CachePoolError> {
        let st = self
            .slabs
            .get_mut(h.slab as usize)
            .ok_or(CachePoolError::StaleHandle(h))?;
        if st.group != Some(h.group) || st.generation != h.generation {
            return Err(CachePoolError::StaleHandle(h));
        }
        let slot = st
            .slots
            .get_mut(h.slot as usize)
            .ok_or(CachePoolError::StaleHandle(h))?;
        if slot.mode == SlotMode::Free || slot.refs == 0 {
            return Err(CachePoolError::StaleHandle(h));
        }
        Ok(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fungible_slab_rebind_cow_and_guard_band() {
        let swa = KvGroupLayout {
            block_tokens: 64,
            blocks_per_slab: 2,
            family: KvGroupFamily::History,
            retention: KvRetention::SlidingWindow {
                window_tokens: 2063,
                read_window_tokens: 2048,
            },
        };
        assert_eq!(swa.max_write_tokens(), Some(16));
        let full = KvGroupLayout {
            block_tokens: 64,
            blocks_per_slab: 4,
            family: KvGroupFamily::History,
            retention: KvRetention::FullContext,
        };
        let mut pool = CachePool::new(2, vec![swa, full]);
        let p0 = pool.alloc_mutable(0).unwrap();
        let p1 = pool.alloc_mutable(0).unwrap();
        assert_eq!(p0.slab, p1.slab);
        assert_eq!(pool.free_slab_count(), 1);

        // Share p0, retain a second ref, COW must allocate new page; release old, next COW is in-place.
        pool.mark_shared(p0).unwrap();
        pool.retain_shared(p0).unwrap();
        let (p0_cow, copied) = pool.cow_reclaim(p0).unwrap();
        assert!(copied);
        assert_ne!(p0_cow.slab, p0.slab);
        assert_eq!(pool.free_slab_count(), 0);
        let (p0_reclaimed, copied2) = pool.cow_reclaim(p0).unwrap();
        assert!(!copied2);
        assert_eq!(p0_reclaimed, p0);

        // Free all group-0 pages -> slabs return to fungible pool and rebind to group 1 with new generation.
        pool.release(p0_reclaimed).unwrap();
        pool.release(p1).unwrap();
        pool.release(p0_cow).unwrap();
        assert_eq!(pool.free_slab_count(), 2);

        let g1 = pool.alloc_mutable(1).unwrap();
        assert_eq!(g1.group, 1);
        assert!(pool.release(p0).is_err(), "stale handle must be rejected");
    }
}
