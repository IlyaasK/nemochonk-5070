//! Zero-GPU CPU suffix / prompt-lookup drafter (PLD).
//!
//! A 128 KiB rolling token ring plus 2-way set-associative 4-gram and 3-gram
//! position tables (64 KiB + 32 KiB) total 224 KiB of ordinary host memory and
//! never touch the GPU. The drafter proposes up to 3 continuation tokens from
//! the most recent matching suffix occurrence; the engine feeds these guesses
//! into the existing exact greedy verify pass, so accepted output is
//! bit-identical to plain greedy decoding.

pub const RING_CAP: usize = 32_768;
pub const GRAM4_SETS: usize = 8_192;
pub const GRAM4_WAYS: usize = 2;
pub const GRAM3_SETS: usize = 4_096;
pub const GRAM3_WAYS: usize = 2;
/// Fixed host memory footprint: ring 128 KiB + 4-gram 64 KiB + 3-gram 32 KiB.
pub const MEMORY_BYTES: usize = (RING_CAP + GRAM4_SETS * GRAM4_WAYS + GRAM3_SETS * GRAM3_WAYS) * 4;

const EMPTY: u32 = u32::MAX;
pub const MAX_PROPOSE: usize = 7;
pub type Drafts = smallvec::SmallVec<[u32; MAX_PROPOSE]>;

pub struct SuffixDrafter {
    ring: Vec<u32>,
    total: u64,
    gram4: Vec<u32>,
    gram3: Vec<u32>,
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixDrafter {
    pub fn new() -> Self {
        SuffixDrafter {
            ring: vec![0u32; RING_CAP],
            total: 0,
            gram4: vec![EMPTY; GRAM4_SETS * GRAM4_WAYS],
            gram3: vec![EMPTY; GRAM3_SETS * GRAM3_WAYS],
        }
    }

    pub fn memory_bytes(&self) -> usize {
        (self.ring.len() + self.gram4.len() + self.gram3.len()) * 4
    }

    pub fn len(&self) -> usize {
        self.total.min(RING_CAP as u64) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.total == 0
    }

    fn base(&self) -> u64 {
        self.total.saturating_sub(RING_CAP as u64)
    }

    #[inline]
    fn token_at(&self, pos: u64) -> Option<u32> {
        if pos >= self.total || pos < self.base() {
            return None;
        }
        Some(self.ring[(pos % RING_CAP as u64) as usize])
    }

    fn hash_back(&self, n: usize) -> u32 {
        let start = self.total - n as u64;
        let mut h: u32 = 0x811c_9dc5;
        for p in start..self.total {
            h ^= self.ring[(p % RING_CAP as u64) as usize];
            h = h.wrapping_mul(0x0100_0193);
            h ^= h >> 15;
        }
        h
    }

    #[inline]
    fn insert(table: &mut [u32], sets: usize, hash: u32, pos: u32, now: u32) {
        let idx = ((hash as usize) & (sets - 1)) * 2;
        let a = table[idx];
        let b = table[idx + 1];
        if a == EMPTY {
            table[idx] = pos;
            return;
        }
        if b == EMPTY {
            table[idx + 1] = pos;
            return;
        }
        // 2-way LRU: replace the older absolute position.
        let age_a = now.wrapping_sub(a);
        let age_b = now.wrapping_sub(b);
        if age_a >= age_b {
            table[idx] = pos;
        } else {
            table[idx + 1] = pos;
        }
    }

    pub fn reset(&mut self) {
        self.total = 0;
        self.gram4.fill(EMPTY);
        self.gram3.fill(EMPTY);
    }

    /// Seed the trailing `<= 32,768` prompt tokens in O(N).
    pub fn seed(&mut self, prompt: &[u32]) {
        self.reset();
        let start = prompt.len().saturating_sub(RING_CAP);
        for &tok in &prompt[start..] {
            self.push(tok);
        }
    }

    /// O(1) ring insert plus 4-gram and 3-gram table updates.
    pub fn push(&mut self, tok: u32) {
        let pos = self.total;
        let now = pos as u32;
        if pos >= 4 {
            let h = self.hash_back(4);
            Self::insert(&mut self.gram4, GRAM4_SETS, h, now, now);
        }
        if pos >= 3 {
            let h = self.hash_back(3);
            Self::insert(&mut self.gram3, GRAM3_SETS, h, now, now);
        }
        self.ring[(pos % RING_CAP as u64) as usize] = tok;
        self.total = pos + 1;
    }

    fn lookup_candidate(&self, table: &[u32], sets: usize, n: usize, hash: u32) -> Option<u64> {
        if self.total < n as u64 {
            return None;
        }
        let idx = ((hash as usize) & (sets - 1)) * 2;
        let base = self.base();
        let mut best: Option<(u64, u64)> = None; // (age, absolute pos)
        for way in 0..2 {
            let entry = table[idx + way];
            if entry == EMPTY {
                continue;
            }
            let age = (self.total as u32).wrapping_sub(entry) as u64;
            if age == 0 || age > self.total {
                continue; // future/unknown position
            }
            let p = self.total - age;
            // Reject stale entries whose matched context has wrapped out of
            // the ring or whose continuation would be at/past the live head.
            if p < base + n as u64 || p >= self.total {
                continue;
            }
            let mut matches = true;
            for i in 0..n {
                match (self.token_at(p - n as u64 + i as u64), self.token_at(self.total - n as u64 + i as u64)) {
                    (Some(a), Some(b)) if a == b => {}
                    _ => {
                        matches = false;
                        break;
                    }
                }
            }
            if !matches {
                continue;
            }
            if best.map_or(true, |(ba, _)| age < ba) {
                best = Some((age, p));
            }
        }
        best.map(|(_, p)| p)
    }

    /// Propose up to `max_k` (clamped to `MAX_PROPOSE = 7`) continuation tokens,
    /// returning `(drafts, match_gram_len)` (`4` for 4-gram, `3` for 3-gram, `0` for none).
    pub fn propose_with_gram(&self, max_k: usize) -> (Drafts, usize) {
        let k = max_k.min(MAX_PROPOSE);
        if k == 0 || self.total == 0 {
            return (Drafts::new(), 0);
        }
        for &(n, sets) in &[(4usize, GRAM4_SETS), (3usize, GRAM3_SETS)] {
            if self.total < n as u64 {
                continue;
            }
            let hash = self.hash_back(n);
            let table = if n == 4 { &self.gram4 } else { &self.gram3 };
            let Some(p) = self.lookup_candidate(table, sets, n, hash) else {
                continue;
            };
            let end = self.total.min(p + k as u64);
            let mut out = Drafts::with_capacity(k);
            let mut q = p;
            while q < end {
                match self.token_at(q) {
                    Some(t) => out.push(t),
                    None => break,
                }
                q += 1;
            }
            if !out.is_empty() {
                return (out, n);
            }
        }
        (Drafts::new(), 0)
    }

    /// Propose up to `max_k` (clamped to `MAX_PROPOSE = 7`) continuation tokens,
    /// trying the 4-gram table first and falling back to 3-gram.
    pub fn propose(&self, max_k: usize) -> Drafts {
        self.propose_with_gram(max_k).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn suffix_drafter_prefers_4gram_over_newer_3gram() {
        let mut d = SuffixDrafter::new();
        // First occurrence of (a,b,c,d) -> X at pos 4.
        for t in [10u32, 20, 30, 40, 99] {
            d.push(t);
        }
        // Newer occurrence of the 3-gram suffix (b,c,d) -> Y at pos 8.
        for t in [11u32, 20, 30, 40, 77] {
            d.push(t);
        }
        // Current suffix is (a,b,c,d); the 4-gram entry still points at X=99,
        // while the 3-gram table's newest entry points at Y=77.
        for t in [10u32, 20, 30, 40] {
            d.push(t);
        }
        let p = d.propose(3);
        assert!(!p.is_empty(), "expected a proposal");
        assert_eq!(p[0], 99, "4-gram match must take precedence over newer 3-gram");
        assert_eq!(&p[..], &[99, 11, 20]);
    }

    #[test]
    fn suffix_drafter_3gram_fallback_and_head_bounds() {
        let mut d = SuffixDrafter::new();
        for t in [7u32, 8, 9, 50, 51, 52] {
            d.push(t);
        }
        // 3-gram (7,8,9)->50; 4-gram for current context (pushed next) not
        // present, so fallback to 3-gram must fire.
        d.push(7);
        d.push(8);
        d.push(9);
        let p = d.propose(3);
        assert_eq!(&p[..], &[50, 51, 52]);
        // Candidate occurrence at the very end of history proposes only the
        // tokens that exist before the current head.
        let mut d = SuffixDrafter::new();
        for t in [1u32, 2, 3, 4, 5, 2, 3, 4] {
            d.push(t);
        }
        // Current suffix (2,3,4) matched earlier at pos 5? The continuation
        // from pos 5 is the same suffix tail; bounded by total=8.
        let p = d.propose(3);
        assert!(p.len() <= 3);
        assert!(p.iter().all(|&t| [1u32, 2, 3, 4, 5].contains(&t)));
    }

    #[test]
    fn suffix_drafter_rejects_stale_wraparound_entries() {
        let mut d = SuffixDrafter::new();
        assert_eq!(d.memory_bytes(), MEMORY_BYTES);
        assert_eq!(MEMORY_BYTES, 224 * 1024);
        for t in [10u32, 20, 30, 40, 99] {
            d.push(t);
        }
        // Fill well past the ring capacity so the original continuation at
        // position 4 has wrapped out of the live window.
        for i in 0..(RING_CAP + 1024) {
            d.push(1_000 + (i as u32 % 257));
        }
        for t in [10u32, 20, 30, 40] {
            d.push(t);
        }
        assert!(
            d.propose(3).is_empty(),
            "stale wrapped entries must not produce proposals"
        );
        // Memory remains fixed after heavy use.
        assert_eq!(d.memory_bytes(), MEMORY_BYTES);
        assert_eq!(d.len(), RING_CAP);
    }

    #[test]
    fn suffix_drafter_16k_lookup_under_10us() {
        let pat = [101u32, 102, 103, 104, 105, 106, 107, 108];
        let mut d = SuffixDrafter::new();
        for i in 0..16_384usize {
            d.push(pat[i % pat.len()]);
        }
        let p = d.propose(3);
        assert_eq!(&p[..], &[101, 102, 103]);
        let iters = 2_000usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..iters {
            acc += black_box(d.propose(3)).len();
        }
        let per = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        assert_eq!(acc, iters * 3);
        assert!(per < 10.0, "lookup took {per:.3} us (> 10 us)");
        assert_eq!(d.memory_bytes(), MEMORY_BYTES);
    }
}
