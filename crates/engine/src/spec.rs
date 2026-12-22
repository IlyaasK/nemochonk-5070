//! Speculative decoding: ASCII draft shortlist, lossless M <= 8 verification
//! trees (MTP + suffix PLD), and stochastic draft chain sampling.

use crate::forward::TreeSpec;
use crate::ops::{EResult, EngineOps};
use crate::pld;
use crate::profiler::Phase;
use crate::scratch::{DIM, LOGIT_ROWS, VOCAB};
use crate::{state, Engine, GenOptions, GIB};
use nemochonk_cuda as cuda;
use nemochonk_tokenizer::Tekken;
use smallvec::SmallVec;
use std::time::Instant;

// Independent RNG key tag for stochastic MTP draft sampling (seed ^ DRAFT_TAG);
// accept/residual/bonus streams use disjoint tags inside gpu_spec_verify_kernel.
pub(crate) const DRAFT_TAG: u64 = 0x4452414654303031;
pub(crate) const DRAFT_SHORTLIST_CAP: usize = 98_304;

pub(crate) struct DraftShortlist {
    pub(crate) ids: Vec<u32>,
    pub(crate) reverse: Vec<i32>,
    pub(crate) device_ids: cuda::DeviceBuf,
    pub(crate) device_reverse: cuda::DeviceBuf,
}

impl DraftShortlist {
    pub(crate) fn new(tokenizer: &Tekken, cap: usize) -> EResult<Self> {
        let mut ids = Vec::with_capacity(cap / 2);
        let mut reverse = vec![-1; VOCAB];
        for (id, col) in reverse.iter_mut().take(cap).enumerate() {
            if id < tokenizer.num_special_tokens() || tokenizer.token_bytes(id as u32)?.is_ascii() {
                *col = ids.len() as i32;
                ids.push(id as u32);
            }
        }
        let device_ids = cuda::DeviceBuf::alloc(ids.len() * 4)?;
        let device_reverse = cuda::DeviceBuf::alloc(reverse.len() * 4)?;
        // Both maps consist of initialized, padding-free 32-bit integers.
        unsafe {
            device_ids.copy_from_host(std::slice::from_raw_parts(
                ids.as_ptr().cast(),
                ids.len() * 4,
            ))?;
            device_reverse.copy_from_host(std::slice::from_raw_parts(
                reverse.as_ptr().cast(),
                reverse.len() * 4,
            ))?;
        }
        Ok(Self {
            ids,
            reverse,
            device_ids,
            device_reverse,
        })
    }
}

/// Decide from q alone. Conditioning inclusion on the sampled token would
/// change the proposal law while the verifier still divides by q.
pub(crate) fn stochastic_draft_gate(peak: f32, ram_bytes: u64) -> (bool, bool) {
    let (keep, continue_at) = if ram_bytes <= 8 * GIB {
        (0.75, 0.95)
    } else {
        (0.55, 0.85)
    };
    (peak >= keep, peak >= continue_at)
}

fn tree_extend_margin(ram_bytes: u64) -> f32 {
    if ram_bytes > 10 * GIB {
        3.5
    } else if ram_bytes > 8 * GIB {
        4.5
    } else {
        6.5
    }
}

fn tree_branch_margin(ram_bytes: u64) -> f32 {
    if ram_bytes > 10 * GIB {
        1.6
    } else {
        0.0
    }
}

/// Lossless M <= 8 speculative verification tree rooted at `last_tok` (node 0).
/// Nodes are stored in strict topological order (`parent[i] < i` for `i > 0`).
#[derive(Debug, Clone)]
pub(crate) struct SpecTree {
    pub(crate) tokens: [u32; LOGIT_ROWS],
    pub(crate) parent: [i8; LOGIT_ROWS],
    pub(crate) len: usize,
}

impl SpecTree {
    pub(crate) fn new(root_tok: u32) -> Self {
        let mut tokens = [0u32; LOGIT_ROWS];
        let mut parent = [-1i8; LOGIT_ROWS];
        tokens[0] = root_tok;
        parent[0] = -1;
        Self {
            tokens,
            parent,
            len: 1,
        }
    }

    pub(crate) fn push(&mut self, parent: usize, tok: u32) -> usize {
        assert!(self.len < LOGIT_ROWS && parent < self.len);
        let id = self.len;
        self.tokens[id] = tok;
        self.parent[id] = parent as i8;
        self.len += 1;
        id
    }

    pub(crate) fn is_linear(&self) -> bool {
        (1..self.len).all(|i| self.parent[i] as usize == i - 1)
    }

    pub(crate) fn to_tree_spec(&self) -> Option<TreeSpec> {
        if self.is_linear() {
            return None;
        }
        let mut parent_packed = 0xFu32;
        for i in 1..self.len {
            parent_packed |= ((self.parent[i] as u32) & 0xF) << (4 * i);
        }
        let mut mask_packed = 0u64;
        for i in 0..self.len {
            let mut m = 0u8;
            let mut cur = i as i8;
            while cur >= 0 {
                m |= 1u8 << (cur as u32);
                cur = self.parent[cur as usize];
            }
            mask_packed |= (m as u64) << (8 * i);
        }
        Some(TreeSpec {
            parent_packed,
            mask_packed,
        })
    }

    /// Walk exact greedy target predictions from root 0. Returns
    /// `(winning_node_path, accepted_draft_tokens, correction_or_bonus_token)`.
    pub(crate) fn walk_greedy(
        &self,
        preds: &[u32],
    ) -> (SmallVec<[usize; LOGIT_ROWS]>, pld::Drafts, u32) {
        let mut path = SmallVec::<[usize; LOGIT_ROWS]>::new();
        let mut accepted = pld::Drafts::new();
        let mut cur = 0usize;
        path.push(0);
        loop {
            let pred = preds[cur];
            let next_node = ((cur + 1)..self.len)
                .find(|&c| self.parent[c] as usize == cur && self.tokens[c] == pred);
            match next_node {
                Some(c) => {
                    path.push(c);
                    accepted.push(pred);
                    cur = c;
                }
                None => return (path, accepted, pred),
            }
        }
    }

    pub(crate) fn is_contiguous(path: &[usize]) -> bool {
        path.iter().enumerate().all(|(s, &node)| node == s)
    }

    pub(crate) fn nodes_packed(path: &[usize]) -> u32 {
        let mut packed = 0u32;
        for (s, &node) in path.iter().enumerate() {
            packed |= ((node as u32) & 0xF) << (4 * s);
        }
        packed
    }
}

/// Rollback/catch-up bookkeeping for speculative MTP: after accepting `r`
/// drafts, the main state resumes at `base_pos + r + 1` and the MTP stream
/// catches up over the accepted drafts followed by the correction/bonus token.
pub(crate) fn spec_rollback_plan(
    base_pos: usize,
    r: usize,
    drafts: &[u32],
    next_tok: u32,
) -> (usize, Vec<u32>) {
    let mut catch_toks = Vec::with_capacity(r + 1);
    catch_toks.extend_from_slice(&drafts[..r]);
    catch_toks.push(next_tok);
    (base_pos + r + 1, catch_toks)
}

impl Engine {
    /// Both draft samplers pack the token and confidence into one transfer.
    pub(crate) fn read_draft(&self) -> EResult<(u32, f32)> {
        let mut bytes = [0; 8];
        let result = self.scratch.p(self.scratch.layout.sample_id);
        self.gpu.d2h(&mut bytes, result, &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        let col = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        let token = self
            .shortlist
            .as_ref()
            .filter(|_| self.draft_vocab < VOCAB)
            .map_or(col, |s| s.ids[col as usize]);
        Ok((token, f32::from_le_bytes(bytes[4..].try_into().unwrap())))
    }

    /// Read `{ id, margin, second_id }` (12 bytes) written by `argmax_top2`.
    pub(crate) fn read_draft_top2(&self) -> EResult<(u32, f32, u32)> {
        let mut bytes = [0u8; 12];
        let result = self.scratch.p(self.scratch.layout.sample_id);
        self.gpu.d2h(&mut bytes, result, &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        let map_col = |col: u32| -> u32 {
            self.shortlist
                .as_ref()
                .filter(|_| self.draft_vocab < VOCAB)
                .map_or(col, |s| s.ids.get(col as usize).copied().unwrap_or(VOCAB as u32))
        };
        let col1 = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let margin = f32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let col2 = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        Ok((map_col(col1), margin, map_col(col2)))
    }

    pub(crate) fn read_argmax_rows(&self, rows: usize) -> EResult<[u32; LOGIT_ROWS]> {
        let mut bytes = [0u8; LOGIT_ROWS * 4];
        self.gpu.d2h(
            &mut bytes[..rows * 4],
            self.scratch.p(self.scratch.layout.sample_id),
            &self.gpu.compute,
        )?;
        self.gpu.compute.synchronize()?;
        let mut out = [0u32; LOGIT_ROWS];
        for (slot, chunk) in out.iter_mut().take(rows).zip(bytes.chunks_exact(4)) {
            *slot = u32::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(out)
    }

    /// Compact non-contiguous winning tree path rows into contiguous KV and
    /// `h_final` slots `[base_pos .. base_pos + path.len()]`.
    pub(crate) fn compact_winning_path(&mut self, base_pos: usize, path: &[usize]) -> EResult<()> {
        if SpecTree::is_contiguous(path) {
            return Ok(());
        }
        let nodes_packed = SpecTree::nodes_packed(path);
        for layer in 0..state::DSA_MAIN_LAYERS {
            let cp = self.states.kv_ptr(layer);
            self.gpu.dsa_kv_compact_tree(
                cp,
                base_pos,
                path.len(),
                nodes_packed,
            )?;
            if cp.idx_coarse != 0 {
                self.gpu.dsa_indexer_coarse_pool32(
                    cp.idx,
                    cp.idx_coarse,
                    base_pos,
                    path.len(),
                    base_pos + path.len(),
                )?;
            }
        }
        if let Some(stage) = &self.states.stage {
            stage.invalidate(&self.gpu)?;
        }
        let h_final = self.scratch.p(self.scratch.layout.h_final);
        for (s, &node) in path.iter().enumerate() {
            if node != s {
                self.gpu.d2d(
                    h_final + (s * DIM * 2) as u64,
                    h_final + (node * DIM * 2) as u64,
                    DIM * 2,
                    &self.gpu.compute,
                )?;
            }
        }
        Ok(())
    }

    /// Unified lossless greedy drafter supporting linear depth-7 chains and
    /// 2-branch trees (`PLD + MTP` and uncertain-root `MTP top-2`), M <= 8.
    pub(crate) fn draft_spec_tree(
        &mut self,
        last_tok: u32,
        max_drafts: usize,
        pld_active: bool,
        can_branch: bool,
    ) -> EResult<(SpecTree, bool)> {
        let mut tree = SpecTree::new(last_tok);
        if max_drafts == 0 {
            return Ok((tree, false));
        }
        let cap_drafts = max_drafts.min(LOGIT_ROWS - 1);
        let (pld_props, pld_gram) = if pld_active {
            self.pld_drafter.propose_with_gram(cap_drafts)
        } else {
            (pld::Drafts::new(), 0)
        };
        let t_draft = Instant::now();
        let lay = self.scratch.layout;
        let result = self.scratch.p(lay.sample_id);
        let (keep_margin, continue_margin) = if self.ram_budget_bytes <= 10 * GIB {
            (1.5, 4.0)
        } else {
            (0.5, 2.0)
        };
        self.gpu.argmax_top2(self.scratch.p(lay.logits), self.draft_vocab, result)?;
        let (m1, margin1, a1) = self.read_draft_top2()?;

        if !pld_props.is_empty() {
            self.pld_steps += 1;
            let low_ram = self.ram_budget_bytes <= 8 * GIB;
            if pld_props[0] == m1 {
                // Both suffix match and MTP agree on token 1: high confidence.
                let pld_cap = if pld_gram >= 4 {
                    if self.pld_streak >= 1 || !low_ram {
                        cap_drafts
                    } else {
                        5.min(cap_drafts)
                    }
                } else if (!low_ram && self.pld_streak >= 1) || self.pld_streak >= 2 {
                    5.min(cap_drafts)
                } else {
                    3.min(cap_drafts)
                };
                let mut cur = 0usize;
                for &tok in pld_props.iter().take(pld_cap) {
                    cur = tree.push(cur, tok);
                }
                self.pld_proposed += (tree.len - 1) as u64;
                self.prof.add(Phase::MtpDraft, t_draft.elapsed());
                return Ok((tree, true));
            }
            if !can_branch || margin1 < keep_margin || cap_drafts < 2 {
                let pld_cap = if pld_gram >= 4 && self.pld_streak >= 2 {
                    cap_drafts
                } else {
                    3.min(cap_drafts)
                };
                let mut cur = 0usize;
                for &tok in pld_props.iter().take(pld_cap) {
                    cur = tree.push(cur, tok);
                }
                self.pld_proposed += (tree.len - 1) as u64;
                self.prof.add(Phase::MtpDraft, t_draft.elapsed());
                return Ok((tree, true));
            }
            if low_ram && pld_gram < 4 && self.pld_streak == 0 {
                let mut cur = 0usize;
                for &tok in pld_props.iter().take(3.min(cap_drafts)) {
                    cur = tree.push(cur, tok);
                }
                self.pld_proposed += (tree.len - 1) as u64;
                self.prof.add(Phase::MtpDraft, t_draft.elapsed());
                return Ok((tree, true));
            }
            // Unified 2-branch PLD + MTP tree: Branch A = PLD, Branch B = MTP.
            let mtp_cap = if low_ram
                || (pld_gram >= 4 && self.pld_streak >= 1 && pld_props.len() >= 5)
            {
                2
            } else {
                3
            }
            .min(cap_drafts - 1);
            let mut mtp_branch = SmallVec::<[u32; 3]>::new();
            mtp_branch.push(m1);
            let mut cur_tok = m1;
            let mut cur_margin = margin1;
            while mtp_branch.len() < mtp_cap && cur_margin >= continue_margin {
                let pos = self.mtp_pos;
                self.run_mtp_forward(1, pos, &[cur_tok], self.scratch.p(lay.mtp_h_in), true)?;
                self.gpu.d2d(
                    self.scratch.p(lay.mtp_h_in),
                    self.scratch.p(lay.mtp_h_out),
                    DIM * 2,
                    &self.gpu.compute,
                )?;
                self.mtp_pos += 1;
                self.gpu.argmax_top2(self.scratch.p(lay.logits), self.draft_vocab, result)?;
                let (tok, margin, _) = self.read_draft_top2()?;
                if margin < keep_margin {
                    break;
                }
                mtp_branch.push(tok);
                cur_tok = tok;
                cur_margin = margin;
            }
            let a_max = if low_ram {
                if pld_gram >= 4 && self.pld_streak >= 1 { 4 } else { 2 }
            } else if pld_gram >= 4 {
                if self.pld_streak >= 1 { 5 } else { 4 }
            } else {
                3
            };
            let a_len = pld_props
                .len()
                .min(a_max)
                .min(cap_drafts - mtp_branch.len());
            let mut cur = 0usize;
            for &tok in &pld_props[..a_len] {
                cur = tree.push(cur, tok);
            }
            let mut b_cur = 0usize;
            for &tok in &mtp_branch {
                b_cur = tree.push(b_cur, tok);
            }
            self.pld_proposed += a_len as u64;
            self.prof.add(Phase::MtpDraft, t_draft.elapsed());
            return Ok((tree, true));
        }

        // Pure MTP linear depth 1..=7 or Top-2 uncertain-root tree (M <= 8).
        if margin1 < keep_margin {
            self.prof.add(Phase::MtpDraft, t_draft.elapsed());
            return Ok((tree, false));
        }
        let ext_margin = tree_extend_margin(self.ram_budget_bytes);
        let b_margin = tree_branch_margin(self.ram_budget_bytes);
        let want_top2 = can_branch
            && cap_drafts >= 3
            && b_margin > 0.0
            && margin1 < b_margin
            && a1 != m1
            && (a1 as usize) < VOCAB;
        let root_mtp_pos = self.mtp_pos;
        if want_top2 {
            // lay.streams[0..DIM*2] is dead before run_main_forward and untouched by forward_mtp.
            self.gpu.d2d(
                self.scratch.p(lay.streams),
                self.scratch.p(lay.mtp_h_in),
                DIM * 2,
                &self.gpu.compute,
            )?;
        }
        let a_cap = if want_top2 {
            cap_drafts.min(4)
        } else {
            cap_drafts
        };
        let mut cur = tree.push(0, m1);
        let mut cur_tok = m1;
        let mut cur_margin = margin1;
        let mut depth = 1usize;
        while depth < a_cap {
            let req = if depth < 3 { continue_margin } else { ext_margin };
            if cur_margin < req {
                break;
            }
            let pos = self.mtp_pos;
            self.run_mtp_forward(1, pos, &[cur_tok], self.scratch.p(lay.mtp_h_in), true)?;
            self.gpu.d2d(
                self.scratch.p(lay.mtp_h_in),
                self.scratch.p(lay.mtp_h_out),
                DIM * 2,
                &self.gpu.compute,
            )?;
            self.mtp_pos += 1;
            self.gpu.argmax_top2(self.scratch.p(lay.logits), self.draft_vocab, result)?;
            let (tok, margin, _) = self.read_draft_top2()?;
            let keep_req = if depth < 3 { keep_margin } else { ext_margin };
            if margin < keep_req {
                break;
            }
            cur = tree.push(cur, tok);
            cur_tok = tok;
            cur_margin = margin;
            depth += 1;
        }
        if want_top2 && tree.len < 1 + cap_drafts {
            self.gpu.d2d(
                self.scratch.p(lay.mtp_h_in),
                self.scratch.p(lay.streams),
                DIM * 2,
                &self.gpu.compute,
            )?;
            self.mtp_pos = root_mtp_pos;
            let mut b_cur = tree.push(0, a1);
            let mut b_tok = a1;
            let b_ext = (1 + cap_drafts - tree.len).min(2);
            for _ in 0..b_ext {
                let pos = self.mtp_pos;
                self.run_mtp_forward(1, pos, &[b_tok], self.scratch.p(lay.mtp_h_in), true)?;
                self.gpu.d2d(
                    self.scratch.p(lay.mtp_h_in),
                    self.scratch.p(lay.mtp_h_out),
                    DIM * 2,
                    &self.gpu.compute,
                )?;
                self.mtp_pos += 1;
                self.gpu.argmax_top2(self.scratch.p(lay.logits), self.draft_vocab, result)?;
                let (tok, margin, _) = self.read_draft_top2()?;
                if margin < continue_margin {
                    break;
                }
                b_cur = tree.push(b_cur, tok);
                b_tok = tok;
                if margin < ext_margin {
                    break;
                }
            }
        }
        self.prof.add(Phase::MtpDraft, t_draft.elapsed());
        Ok((tree, false))
    }

    /// Normalize MTP logits into `mtp_draft_probs[slot]` and sample one draft
    /// token with the independent draft RNG stream (seed ^ DRAFT_TAG).
    /// Return the token and the peak probability of the whole proposal.
    pub(crate) fn sample_draft_from_logits(
        &mut self,
        slot: usize,
        opts: &GenOptions,
    ) -> EResult<(u32, f32)> {
        let lay = self.scratch.layout;
        let probs = self.scratch.p(lay.mtp_draft_probs) + (slot * self.draft_vocab * 4) as u64;
        self.draft_rng_counter = self.draft_rng_counter.wrapping_add(1);
        self.gpu.sample_draft_with_peak(
            self.scratch.p(lay.logits),
            probs,
            self.draft_vocab,
            opts.temperature,
            opts.top_p,
            opts.seed ^ DRAFT_TAG,
            self.draft_rng_counter,
            self.scratch.p(lay.sample_id),
        )?;
        self.read_draft()
    }

    pub(crate) fn draft_chain_stochastic(
        &mut self,
        opts: &GenOptions,
        max_drafts: usize,
    ) -> EResult<pld::Drafts> {
        let lay = self.scratch.layout;
        let depth = max_drafts.min(LOGIT_ROWS - 1);
        let ext_peak = if self.ram_budget_bytes <= 8 * GIB { 0.995 } else { 0.92 };
        let mut drafts = pld::Drafts::new();
        for slot in 0..depth {
            let (tok, peak) = self.sample_draft_from_logits(slot, opts)?;
            let (keep, more) = if slot < 3 {
                let (k, m) = stochastic_draft_gate(peak, self.ram_budget_bytes);
                let m = if slot == 2 { m && peak >= ext_peak } else { m };
                (k, m)
            } else {
                (peak >= ext_peak, peak >= ext_peak)
            };
            if !keep {
                break;
            }
            drafts.push(tok);
            if !more || drafts.len() == depth {
                break;
            }
            let pos = self.mtp_pos;
            let h_in = self.scratch.p(lay.mtp_h_in);
            self.run_mtp_forward(1, pos, &[tok], h_in, true)?;
            self.gpu.d2d(
                self.scratch.p(lay.mtp_h_in),
                self.scratch.p(lay.mtp_h_out),
                DIM * 2,
                &self.gpu.compute,
            )?;
            self.mtp_pos += 1;
        }
        Ok(drafts)
    }
}
