//! Zero-cost Prompt & Generation N-gram Suffix Lookup Decoder (PLD) for Muse-Glimmer.
//!
//! Indexes 4-gram and 3-gram continuations from the prompt and generated stream in O(1)
//! per token (< 5 us/round on CPU), allowing lossless extension of DFlash2 drafts up to
//! `MAX_VERIFY_COLS - 1` (31 tokens) in one PCIe verification pass with 0.0 ms GPU cost.

use std::collections::HashMap;

pub struct PldIndex {
    /// Last seen position after each 4-gram `(t0, t1, t2, t3)`.
    gram4: HashMap<[u32; 4], usize>,
    /// Last seen position after each 3-gram `(t0, t1, t2)`.
    gram3: HashMap<[u32; 3], usize>,
    history: Vec<u32>,
}

impl Default for PldIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl PldIndex {
    pub fn new() -> Self {
        PldIndex {
            gram4: HashMap::with_capacity(4096),
            gram3: HashMap::with_capacity(4096),
            history: Vec::with_capacity(4096),
        }
    }

    pub fn clear(&mut self) {
        self.gram4.clear();
        self.gram3.clear();
        self.history.clear();
    }

    /// Ingest a slice of committed tokens (prompt or accepted generation tokens).
    pub fn extend(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push(tok);
        }
    }

    #[inline]
    pub fn push(&mut self, tok: u32) {
        self.history.push(tok);
        let len = self.history.len();
        if len >= 4 {
            // Index the 3-gram ending at len-2 -> continuation starts at len-1
            let g3 = [
                self.history[len - 4],
                self.history[len - 3],
                self.history[len - 2],
            ];
            self.gram3.insert(g3, len - 1);
        }
        if len >= 5 {
            let g4 = [
                self.history[len - 5],
                self.history[len - 4],
                self.history[len - 3],
                self.history[len - 2],
            ];
            self.gram4.insert(g4, len - 1);
        }
    }

    /// Try to extend `drafts` (given the anchor `cur_tok` preceding `drafts[0]`)
    /// up to `max_extra` additional tokens using exact 4-gram (preferred) or 3-gram
    /// suffix matches from `history`. Returns the number of tokens appended.
    pub fn extend_drafts(&self, cur_tok: u32, drafts: &mut Vec<u32>, max_extra: usize) -> usize {
        if max_extra == 0 || self.history.len() < 4 {
            return 0;
        }
        // Build the last 4 tokens of the speculative frontier `[..., cur_tok, drafts...]`.
        let mut tail = [0u32; 4];
        let total_spec = 1 + drafts.len();
        let avail = self.history.len() + total_spec;
        if avail < 4 {
            return 0;
        }
        let get_at_end = |back: usize| -> u32 {
            // back = 0 is the very last token of `drafts` (or `cur_tok` if `drafts` is empty)
            if back < drafts.len() {
                drafts[drafts.len() - 1 - back]
            } else if back == drafts.len() {
                cur_tok
            } else {
                let h_back = back - drafts.len() - 1;
                self.history[self.history.len() - 1 - h_back]
            }
        };
        for i in 0..4 {
            tail[3 - i] = get_at_end(i);
        }

        let start_idx = self
            .gram4
            .get(&tail)
            .copied()
            .or_else(|| self.gram3.get(&[tail[1], tail[2], tail[3]]).copied());

        let Some(pos) = start_idx else {
            return 0;
        };
        let avail_cont = self.history.len().saturating_sub(pos);
        let take = avail_cont.min(max_extra);
        if take == 0 {
            return 0;
        }
        drafts.extend_from_slice(&self.history[pos..pos + take]);
        take
    }

    /// Adaptive Suffix/Prompt-Match Burst (glimmer-bar style): if the last `min_match`
    /// committed tokens (`>= 6..8`) match verbatim earlier in prompt/output history and
    /// have at least `min_cont` continuation tokens, return up to `max_draft` continuation
    /// tokens so the runner can skip DFlash2 (0.0 ms draft!) and burst-verify in 1 PCIe pass!
    pub fn burst_draft(
        &self,
        min_match: usize,
        min_cont: usize,
        max_draft: usize,
    ) -> Option<Vec<u32>> {
        let n = self.history.len();
        if n < min_match + min_cont || min_match < 4 || max_draft == 0 {
            return None;
        }
        let tail4 = [
            self.history[n - 4],
            self.history[n - 3],
            self.history[n - 2],
            self.history[n - 1],
        ];
        // Fast O(1) filter via 4-gram table: most recent match position for the last 4 tokens.
        // Note: `gram4` maps 4-gram ending at `pos - 1` -> `pos`, so `pos <= n - 1`.
        let pos = *self.gram4.get(&tail4)?;
        if pos < min_match || pos >= n {
            return None;
        }
        // Verify full `min_match`-token exact suffix match!
        let m_start = pos - min_match;
        let h_start = n - min_match;
        if m_start >= h_start {
            return None;
        }
        if self.history[m_start..pos] != self.history[h_start..n] {
            return None;
        }
        let avail = n.saturating_sub(pos);
        if avail < min_cont {
            return None;
        }
        let take = avail.min(max_draft);
        Some(self.history[pos..pos + take].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pld_extends_matching_4gram_suffix() {
        let mut pld = PldIndex::new();
        pld.extend(&[10, 20, 30, 40, 50, 60, 70, 80]);
        let mut drafts = vec![20, 30, 40];
        let added = pld.extend_drafts(10, &mut drafts, 8);
        assert_eq!(added, 4);
        assert_eq!(drafts, vec![20, 30, 40, 50, 60, 70, 80]);
    }
}
