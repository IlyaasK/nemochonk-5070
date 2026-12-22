//! Prefill orchestration, main/MTP forward dispatch, streaming UTF-8 decode,
//! and end-to-end generation loops.

use crate::forward::{ForwardCtx, GroupChunkSpec, LogitsMode, PrefillMath, TreeSpec};
use crate::ops::EResult;
use crate::pld;
use crate::profiler::{Phase, Stage};
use crate::scratch::{DIM, LOGIT_ROWS, TOPK, VOCAB};
use crate::spec::{spec_rollback_plan, SpecTree};
use crate::staging::HostGroup;
use crate::{Engine, GenFinish, GenOptions, GeneratedToken, Generation, InferenceAffinity};
use nemochonk_tokenizer::{ChatMessage, ReasoningEffort, RenderRequest, Tekken};
use smallvec::SmallVec;
use std::cell::Cell;
use std::time::Instant;

struct TextStream {
    pending: Vec<u8>,
    text: String,
}

impl TextStream {
    fn new() -> Self {
        TextStream {
            pending: Vec::new(),
            text: String::new(),
        }
    }
    fn flush_lossy(&mut self) -> String {
        let mut out = append_utf8(&mut self.pending);
        if !self.pending.is_empty() {
            out.push('\u{FFFD}');
            self.pending.clear();
        }
        out
    }
    fn push(&mut self, tok: &Tekken, id: u32, skip_control: bool) -> String {
        if let Some(sp) = tok.special_token(id) {
            if sp.is_control && skip_control {
                return String::new();
            }
            let mut out = self.flush_lossy();
            out.push_str(&sp.text);
            return out;
        }
        if let Ok(bytes) = tok.token_bytes(id) {
            self.pending.extend_from_slice(bytes);
        }
        append_utf8(&mut self.pending)
    }
    fn finish(&mut self) -> String {
        self.flush_lossy()
    }
}

fn append_utf8(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    while !pending.is_empty() {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(unsafe { std::str::from_utf8_unchecked(&pending[..valid]) });
                }
                match e.error_len() {
                    Some(bad) => {
                        out.push('\u{FFFD}');
                        pending.drain(..valid + bad);
                    }
                    None => {
                        pending.drain(..valid);
                        break;
                    }
                }
            }
        }
    }
    out
}

macro_rules! forward_ctx {
    ($self:expr, math = $math:expr, capture = $capture:expr, q39 = $q39:expr, short_verify = $sv:expr, tree = $tree:expr) => {
        ForwardCtx {
            gpu: &$self.gpu,
            weights: &$self.weights,
            scratch: &$self.scratch,
            states: &$self.states,
            store: &mut $self.store,
            hot: &mut $self.hot,
            pins: &mut $self.pins,
            router_event: &$self.router_event,
            down_event: &$self.down_event,
            stage_dma_done: &$self.stage_dma_done,
            stage_compute_done: &$self.stage_compute_done,
            staging: &mut $self.staging,
            wave_pins: &mut $self.wave_pins,
            timers: &mut $self.timers,
            prof: &mut $self.prof,
            stats: &mut $self.cache_stats,
            dynamic_topk: $self.config.dynamic_topk,
            nvme_tail_threshold: $self.config.nvme_tail_threshold,
            expert_masks: $self.expert_masks_dev.ptr(),
            router_host_ids: &$self.router_host_ids,
            router_host_weights: &$self.router_host_weights,
            group_router_host_ids: &$self.group_router_host_ids,
            group_router_host_weights: &$self.group_router_host_weights,
            math: $math,
            capture: $capture,
            prefill_q39_combine: $q39,
            short_verify: $sv,
            tree: $tree,
            imma_cache: Cell::new(None),
            decode_graphs: &mut $self.decode_graphs,
        }
    };
}

impl Engine {
    /// Prefill a token sequence without sampling or decoding. Used by
    /// `reap-profile` to accumulate expert saliency over calibration text.
    pub fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> EResult<usize> {
        self.prefix.invalidate();
        if prompt_ids.is_empty() {
            return Err("prefill prompt is empty".into());
        }
        if prompt_ids.len() > self.config.ctx {
            return Err("prefill prompt exceeds context capacity".into());
        }
        let _affinity = InferenceAffinity::enter();
        self.reset_sequence(true)?;
        if !self.prof.enabled {
            self.prof.sample_headroom();
        }
        self.prof.set_stage(Stage::Prefill);
        let lay = self.scratch.layout;
        let chunk = self.chunk_size.max(1);
        let n = prompt_ids.len();
        let (group_cap, mut host) = self.prefill_plan(n)?;
        let use_group = group_cap > 1 && n > chunk;
        let mut start = 0usize;
        while start < n {
            if use_group {
                let rem_chunks = (n - start).div_ceil(chunk);
                let g_max = group_cap.min(rem_chunks);
                let mut specs = Vec::with_capacity(g_max);
                let mut p = start;
                for _ in 0..g_max {
                    let m = chunk.min(n - p);
                    // Match chunk-major's legacy path for <=8-row tail chunks.
                    if m <= 8 {
                        break;
                    }
                    specs.push(GroupChunkSpec {
                        start: p,
                        rows: m,
                        is_last_prompt: p + m == n,
                    });
                    p += m;
                }
                if specs.len() >= 2 {
                    self.run_main_forward_group(&specs, prompt_ids, host.as_mut())?;
                    self.main_pos = p;
                    start = p;
                    continue;
                }
            }
            let m = chunk.min(n - start);
            self.gather_embed(&prompt_ids[start..start + m], self.scratch.p(lay.embed))?;
            self.run_main_forward(m, start, false, LogitsMode::None, n > chunk, None)?;
            self.main_pos = start + m;
            start += m;
        }
        self.gpu.compute.synchronize()?;
        self.hot.finish_prefill(n);
        Ok(n)
    }

    pub(crate) fn reset_sequence(&mut self, calibration: bool) -> EResult<()> {
        self.prefix.invalidate();
        self.prepare_sequence(calibration)?;
        self.clear_recurrent()
    }

    pub(crate) fn clear_recurrent(&self) -> EResult<()> {
        if let Some(stage) = &self.states.stage {
            stage.invalidate(&self.gpu)?;
        }
        self.gpu
            .zero_f32(self.states.raw_state().ptr(), self.states.state_len_bytes() / 4)
    }

    pub(crate) fn prepare_sequence(&mut self, calibration: bool) -> EResult<()> {
        // Discard any single-prompt plan left by an interrupted prefill.
        self.hot.finish_prefill(0);
        self.prof.collect_saliency = calibration && self.prof.enabled;
        self.gpu.make_current()?;
        self.pins.release(&mut self.store, true)?;
        self.store.set_decoding(false);

        self.main_pos = 0;
        self.mtp_pos = 0;
        self.rng_counter = 0;
        self.draft_rng_counter = 0;
        Ok(())
    }

    pub(crate) fn gather_embed(&self, tokens: &[u32], dst: u64) -> EResult<()> {
        self.weights
            .gather_embed(&self.gpu, tokens, dst, &self.gpu.compute)
    }

    pub(crate) fn run_main_forward(
        &mut self,
        rows: usize,
        pos0: usize,
        save_snapshots: bool,
        logits_mode: LogitsMode,
        prefill_q39_combine: bool,
        tree: Option<TreeSpec>,
    ) -> EResult<()> {
        let stable = self.prefix.stable_math;
        let short_verify = !stable
            && tree.is_none()
            && matches!(logits_mode, LogitsMode::AllRows { greedy: true })
            && rows < 4;
        let math = if stable {
            PrefillMath::Stable
        } else {
            PrefillMath::main(self.config.imma_prefill)
        };
        {
            let mut ctx = forward_ctx!(
                self,
                math = math,
                capture = self.prefix.capture(),
                q39 = stable || prefill_q39_combine,
                short_verify = short_verify,
                tree = tree
            );
            ctx.forward_main(rows, pos0, save_snapshots, logits_mode)?;
        }
        if self.prof.enabled {
            self.timers.flush(&self.gpu.compute, &mut self.prof)?;
        }
        Ok(())
    }

    pub(crate) fn prefill_plan(&self, n: usize) -> EResult<(usize, Option<HostGroup>)> {
        let router_cap = self.group_router_host_ids.len() / (self.scratch.m_cap * TOPK * 4);
        let requested = self.config.prefill_group_chunks.clamp(1, router_cap);
        HostGroup::plan(
            &self.scratch,
            requested,
            n,
            self.config.imma_prefill && !self.prefix.stable_math,
        )
    }

    pub(crate) fn run_main_forward_group(
        &mut self,
        specs: &[GroupChunkSpec],
        prompt_ids: &[u32],
        host: Option<&mut HostGroup>,
    ) -> EResult<()> {
        let math = if self.prefix.stable_math {
            PrefillMath::Stable
        } else {
            PrefillMath::main(self.config.imma_prefill)
        };
        {
            let mut ctx = forward_ctx!(
                self,
                math = math,
                capture = self.prefix.capture(),
                q39 = true,
                short_verify = false,
                tree = None
            );
            if specs.len() > ctx.scratch.group_cap_chunks {
                ctx.forward_streamed_group(specs, prompt_ids, host.ok_or("missing host group")?)?;
            } else {
                ctx.forward_main_group(specs, prompt_ids)?;
            }
        }
        if self.prof.enabled {
            self.timers.flush(&self.gpu.compute, &mut self.prof)?;
        }
        // Once per prefill group: age ExpertLedger EMA and keep maintenance live.
        let _ = self.store.maintenance_tick()?;
        Ok(())
    }

    fn run_group_chunk_readout(
        &mut self,
        tok_off: usize,
        rows: usize,
        logits_mode: LogitsMode,
        streamed: bool,
    ) -> EResult<()> {
        let t = self.prof.enabled.then(Instant::now);
        let math = if self.prefix.stable_math {
            PrefillMath::Stable
        } else {
            PrefillMath::main(self.config.imma_prefill)
        };
        {
            let mut ctx = forward_ctx!(
                self,
                math = math,
                capture = self.prefix.capture(),
                q39 = false,
                short_verify = false,
                tree = None
            );
            ctx.finalize_group_chunk(tok_off, rows, logits_mode, streamed)?;
        }
        if let Some(t) = t {
            self.prof.add(Phase::DenseTrunk, t.elapsed());
        }
        Ok(())
    }

    pub(crate) fn finalize_group_prefill(
        &mut self,
        specs: &[GroupChunkSpec],
        prompt_ids: &[u32],
        use_mtp: bool,
    ) -> EResult<()> {
        let mut tok_off = 0usize;
        for spec in specs.iter() {
            let is_last = spec.is_last_prompt;
            if !use_mtp && !is_last {
                tok_off += spec.rows;
                continue;
            }
            let mode = if is_last {
                LogitsMode::LastRow
            } else {
                LogitsMode::None
            };
            self.run_group_chunk_readout(
                tok_off,
                spec.rows,
                mode,
                specs.len() > self.scratch.group_cap_chunks,
            )?;
            tok_off += spec.rows;
            if use_mtp && !is_last {
                let toks = &prompt_ids[spec.start + 1..=spec.start + spec.rows];
                let h_in = self.scratch.p(self.scratch.layout.h_final);
                self.run_mtp_forward(spec.rows, spec.start, toks, h_in, false)?;
                self.mtp_pos = spec.start + spec.rows;
            }
        }
        Ok(())
    }

    fn read_logits_row0(&mut self) -> EResult<Vec<f32>> {
        let lay = self.scratch.layout;
        let mut bytes = vec![0u8; VOCAB * 4];
        self.gpu
            .d2h(&mut bytes, self.scratch.p(lay.logits), &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        let mut out = Vec::with_capacity(VOCAB);
        for c in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }

    /// Run one fresh sequence and capture its last prompt row before sampling
    /// or MTP can reuse the logits buffer. Only verification pays for readback.
    pub fn prefill_logits(&mut self, ids: &[u32]) -> EResult<Vec<f32>> {
        let opts = GenOptions {
            max_tokens: 1,
            temperature: 0.0,
            ..GenOptions::default()
        };
        let previous = std::mem::replace(&mut self.capture_prefill_logits, true);
        self.prefix.invalidate();
        let result = self.generate_stream_inner(ids, &opts, &mut |_| true, false);
        self.capture_prefill_logits = previous;
        result?;
        Ok(std::mem::take(&mut self.last_prefill_logits))
    }

    pub(crate) fn run_mtp_forward(
        &mut self,
        rows: usize,
        mtp_pos0: usize,
        tokens: &[u32],
        h_in: u64,
        compute_logits: bool,
    ) -> EResult<()> {
        self.run_mtp_suffix(rows, mtp_pos0, tokens, h_in, usize::from(compute_logits))
    }

    pub(crate) fn run_mtp_suffix(
        &mut self,
        rows: usize,
        mtp_pos0: usize,
        tokens: &[u32],
        h_in: u64,
        query_rows: usize,
    ) -> EResult<()> {
        let math = if self.prefix.stable_math {
            PrefillMath::Stable
        } else {
            PrefillMath::mtp(self.config.imma_prefill)
        };
        let mut ctx = forward_ctx!(
            self,
            math = math,
            capture = None,
            q39 = false,
            short_verify = false,
            tree = None
        );
        let short = self.shortlist.as_ref().filter(|_| self.draft_vocab < VOCAB);
        ctx.forward_mtp(rows, mtp_pos0, tokens, h_in, query_rows, short)
    }

    fn read_u32_device(&self, ptr: u64) -> EResult<u32> {
        let mut v = [0u8; 4];
        self.gpu.d2h(&mut v, ptr, &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        Ok(u32::from_le_bytes(v))
    }

    fn read_spec_result(&self) -> EResult<(u32, u32)> {
        let mut v = [0u8; 8];
        self.gpu.d2h(
            &mut v,
            self.scratch.p(self.scratch.layout.spec_result),
            &self.gpu.compute,
        )?;
        self.gpu.compute.synchronize()?;
        let accepted = i32::from_le_bytes(v[0..4].try_into().unwrap());
        let next_tok = u32::from_le_bytes(v[4..8].try_into().unwrap());
        if accepted < 0 {
            return Err("gpu_spec_verify returned negative accepted count".into());
        }
        Ok((accepted as u32, next_tok))
    }

    fn argmax_logits_row(&mut self, row: usize) -> EResult<u32> {
        let lay = self.scratch.layout;
        let ptr = self.scratch.p(lay.logits) + (row * VOCAB * 4) as u64;
        self.gpu.argmax_f32(
            ptr,
            VOCAB,
            self.scratch.p(lay.sample_id),
            self.scratch.p(lay.sample_max),
        )?;
        self.read_u32_device(self.scratch.p(lay.sample_id))
    }

    fn sample_logits_row(&mut self, row: usize, opts: &GenOptions) -> EResult<u32> {
        if opts.temperature <= 0.0 || opts.top_p <= 0.0 {
            return self.argmax_logits_row(row);
        }
        let lay = self.scratch.layout;
        let ptr = self.scratch.p(lay.logits) + (row * VOCAB * 4) as u64;
        self.rng_counter = self.rng_counter.wrapping_add(1);
        self.gpu.sample_top_p(
            ptr,
            self.scratch.p(lay.probs),
            VOCAB,
            opts.temperature,
            opts.top_p,
            opts.seed,
            self.rng_counter,
            self.scratch.p(lay.sample_id),
        )?;
        self.read_u32_device(self.scratch.p(lay.sample_id))
    }

    fn emit_token(
        tokenizer: &Tekken,
        id: u32,
        emitted: &mut Vec<u32>,
        text_state: &mut TextStream,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
        cancelled: &mut bool,
    ) {
        let delta = text_state.push(tokenizer, id, true);
        text_state.text.push_str(&delta);
        emitted.push(id);
        let ev = GeneratedToken { id, text: delta };
        if !on_token(&ev) {
            *cancelled = true;
        }
    }

    pub fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
    ) -> EResult<Generation> {
        let result = self.generate_stream_inner(prompt_ids, opts, on_token, true);
        if result
            .as_ref()
            .is_ok_and(|g| g.finish == GenFinish::Cancelled)
            || result.is_err()
        {
            self.prefix.invalidate();
        }
        result
    }

    fn generate_stream_inner(
        &mut self,
        prompt_ids: &[u32],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
        generation: bool,
    ) -> EResult<Generation> {
        if prompt_ids.is_empty() {
            return Err("prompt is empty".into());
        }
        if prompt_ids.len() > self.config.ctx {
            return Err("prompt exceeds context capacity".into());
        }
        let _affinity = InferenceAffinity::enter();
        let t_all = Instant::now();
        if opts.max_tokens == 0 {
            return Ok(Generation {
                tokens: Vec::new(),
                text: String::new(),
                prompt_tokens: prompt_ids.len(),
                cached_tokens: 0,
                cache_tier: None,
                decode_tokens: 0,
                prefill_secs: 0.0,
                decode_secs: 0.0,
                used_mtp: false,
                finish: GenFinish::Length,
                stats: self.stats(),
            });
        }
        let n = prompt_ids.len();
        let use_mtp = self.config.mtp && self.states.has_mtp && opts.use_mtp.unwrap_or(true);
        let greedy = opts.temperature <= 0.0 || opts.top_p <= 0.0;
        self.prof.set_stage(Stage::Prefill);
        let t_prefill = Instant::now();
        let cache_tier = self.start_prompt(prompt_ids, use_mtp, generation)?;
        let cached_tokens = self.main_pos;
        let suffix_len = n - cached_tokens;
        self.hot.begin_prompt(suffix_len, self.chunk_size);
        let lay = self.scratch.layout;
        self.pld_drafter.seed(prompt_ids);
        self.pld_streak = 0;
        self.last_prefill_logits.clear();

        let mut emitted: Vec<u32> = Vec::with_capacity(opts.max_tokens);
        let mut text_state = TextStream::new();
        let mut cancelled = false;
        let mut stop = false;

        // ---------------- Prefill ----------------
        let last = self.prefill_suffix(prompt_ids, &opts.prefix_breakpoints, use_mtp)?;
        let last_chunk_start = last.start;
        let last_chunk_m = last.rows;
        if self.capture_prefill_logits {
            self.last_prefill_logits = self.read_logits_row0()?;
        }
        let t0 = self.sample_logits_row(0, opts)?;
        self.draft_vocab = VOCAB;
        let mut recent_oov = 0u32;
        if let Some(short) = self.shortlist.as_ref().filter(|_| use_mtp) {
            let non_ascii = prompt_ids
                .iter()
                .filter(|&&id| {
                    self.tokenizer.special_token(id).is_none()
                        && !self.tokenizer.token_bytes(id).is_ok_and(<[u8]>::is_ascii)
                })
                .count();
            if non_ascii * 8 <= prompt_ids.len() {
                self.draft_vocab = short.ids.len();
                recent_oov = u32::from(short.reverse[t0 as usize] < 0);
            }
        }
        self.pld_drafter.push(t0);
        Self::emit_token(
            self.tokenizer.as_ref(),
            t0,
            &mut emitted,
            &mut text_state,
            on_token,
            &mut cancelled,
        );
        let mut last_emitted = Some(t0);
        if cancelled
            || t0 == nemochonk_tokenizer::token_ids::EOS
            || emitted.len() >= opts.max_tokens
        {
            stop = true;
        }
        if self.prefix.active && !cancelled {
            self.save_prompt(prompt_ids, last_chunk_m)?;
            // Even a one-token response must leave all shifted KV through
            // n-2 ready. It has no draft query to evaluate.
            if use_mtp && stop && last_chunk_m > 1 {
                self.run_mtp_forward(
                    last_chunk_m - 1,
                    last_chunk_start,
                    &prompt_ids[last_chunk_start + 1..],
                    self.scratch.p(lay.h_final),
                    false,
                )?;
                self.mtp_pos = n - 1;
            }
        }
        if use_mtp && !stop {
            let t_prime = Instant::now();
            let m = last_chunk_m;
            let mut toks = Vec::with_capacity(m);
            toks.extend_from_slice(&prompt_ids[last_chunk_start + 1..]);
            toks.push(t0);
            let h_in = self.scratch.p(lay.h_final);
            self.run_mtp_forward(m, last_chunk_start, &toks, h_in, true)?;
            self.mtp_pos = last_chunk_start + m;
            let src = self.scratch.p(lay.mtp_h_out) + ((m - 1) * DIM * 2) as u64;
            self.gpu
                .d2d(self.scratch.p(lay.mtp_h_in), src, DIM * 2, &self.gpu.compute)?;
            self.prof.add(Phase::MtpDraft, t_prime.elapsed());
        }
        let prefill_secs = t_prefill.elapsed().as_secs_f64();

        // ---------------- Decode ----------------
        self.prof.set_stage(Stage::Decode);
        self.hot.finish_prefill(suffix_len);
        let mut last_row = 0;
        self.store.set_decoding(true);
        let t_decode = Instant::now();
        if !stop {
            if use_mtp {
                let mut last_tok = t0;
                while emitted.len() < opts.max_tokens {
                    let base_pos = self.main_pos;
                    let max_drafts = self
                        .config
                        .ctx
                        .saturating_sub(base_pos + 1)
                        .min(LOGIT_ROWS - 1);
                    if max_drafts == 0 {
                        break;
                    }
                    let pld_active = self.config.pld && greedy;
                    // Never straddle the 2048 dense->sparse DSA threshold with a branch.
                    let can_branch = base_pos >= 2048 || base_pos + LOGIT_ROWS <= 2048;
                    let (tree, used_pld) = if greedy {
                        self.draft_spec_tree(last_tok, max_drafts, pld_active, can_branch)?
                    } else {
                        let t_draft = Instant::now();
                        let drafts = self.draft_chain_stochastic(opts, max_drafts)?;
                        self.prof.add(Phase::MtpDraft, t_draft.elapsed());
                        let mut tr = SpecTree::new(last_tok);
                        let mut cur = 0usize;
                        for &tok in &drafts {
                            cur = tr.push(cur, tok);
                        }
                        (tr, false)
                    };
                    let mv = tree.len;
                    let k = mv - 1;
                    let tree_spec = tree.to_tree_spec();
                    self.gather_embed(&tree.tokens[..mv], self.scratch.p(lay.embed))?;
                    self.run_main_forward(
                        mv,
                        base_pos,
                        k != 0,
                        LogitsMode::AllRows { greedy },
                        false,
                        tree_spec,
                    )?;
                    let t_verify = Instant::now();
                    let (path, accepted_drafts, next_tok) = if greedy {
                        if tree.is_linear() && k <= 3 {
                            self.gpu.greedy_verify(
                                self.scratch.p(lay.logits),
                                VOCAB,
                                &tree.tokens[1..mv],
                                self.scratch.p(lay.spec_result),
                            )?;
                            let (accepted, next) = self.read_spec_result()?;
                            let r = accepted as usize;
                            let mut path = SmallVec::<[usize; LOGIT_ROWS]>::new();
                            for s in 0..=r {
                                path.push(s);
                            }
                            let mut acc = pld::Drafts::new();
                            acc.extend_from_slice(&tree.tokens[1..=r]);
                            (path, acc, next)
                        } else {
                            self.gpu.argmax_rows(
                                self.scratch.p(lay.logits),
                                VOCAB,
                                mv,
                                self.scratch.p(lay.sample_id),
                            )?;
                            let preds = self.read_argmax_rows(mv)?;
                            tree.walk_greedy(&preds[..mv])
                        }
                    } else if k == 0 {
                        let next = self.sample_logits_row(0, opts)?;
                        let mut path = SmallVec::<[usize; LOGIT_ROWS]>::new();
                        path.push(0);
                        (path, pld::Drafts::new(), next)
                    } else {
                        self.rng_counter = self.rng_counter.wrapping_add(1);
                        let round_counter = self.rng_counter;
                        let rev = self
                            .shortlist
                            .as_ref()
                            .filter(|_| self.draft_vocab < VOCAB)
                            .map_or(0, |s| s.device_reverse.ptr());
                        if k <= 3 {
                            let mut dargs = [0u32; 3];
                            dargs[..k].copy_from_slice(&tree.tokens[1..mv]);
                            self.gpu.spec_verify(
                                self.scratch.p(lay.logits),
                                self.scratch.p(lay.mtp_draft_probs),
                                dargs[0],
                                dargs[1],
                                dargs[2],
                                k,
                                VOCAB,
                                self.draft_vocab,
                                rev,
                                opts.temperature,
                                opts.top_p,
                                opts.seed,
                                round_counter,
                                self.scratch.p(lay.spec_probs),
                                self.scratch.p(lay.spec_result),
                            )?;
                        } else {
                            self.gpu.spec_verify_multi(
                                self.scratch.p(lay.logits),
                                self.scratch.p(lay.mtp_draft_probs),
                                &tree.tokens[1..mv],
                                VOCAB,
                                self.draft_vocab,
                                rev,
                                opts.temperature,
                                opts.top_p,
                                opts.seed,
                                round_counter,
                                self.scratch.p(lay.spec_probs),
                                self.scratch.p(lay.spec_result),
                            )?;
                        }
                        let (accepted, next) = self.read_spec_result()?;
                        let r = accepted as usize;
                        if r > k {
                            return Err("spec verify accepted count exceeds k".into());
                        }
                        let mut path = SmallVec::<[usize; LOGIT_ROWS]>::new();
                        for s in 0..=r {
                            path.push(s);
                        }
                        let mut acc = pld::Drafts::new();
                        acc.extend_from_slice(&tree.tokens[1..=r]);
                        (path, acc, next)
                    };
                    let r = accepted_drafts.len();
                    self.prof.add(Phase::MtpVerify, t_verify.elapsed());
                    self.decode_runtime_step(r + 1)?;
                    self.prof.mtp_drafts += k as u64;
                    self.prof.mtp_accepted += r as u64;
                    self.prof.mtp_rounds += 1;
                    if used_pld {
                        if SpecTree::is_contiguous(&path) {
                            self.pld_accepted += r as u64;
                            if r >= 3 {
                                self.pld_streak = self.pld_streak.saturating_add(1);
                            } else if r < 2 {
                                self.pld_streak = 0;
                            }
                        } else {
                            self.pld_streak = 0;
                        }
                    }

                    // Emit accepted drafts then correction/bonus token.
                    for &tok in &accepted_drafts {
                        if emitted.len() >= opts.max_tokens {
                            break;
                        }
                        Self::emit_token(
                            self.tokenizer.as_ref(),
                            tok,
                            &mut emitted,
                            &mut text_state,
                            on_token,
                            &mut cancelled,
                        );
                        self.pld_drafter.push(tok);
                        last_emitted = Some(tok);
                        if cancelled
                            || tok == nemochonk_tokenizer::token_ids::EOS
                            || emitted.len() >= opts.max_tokens
                        {
                            stop = true;
                            break;
                        }
                    }
                    if !stop && emitted.len() < opts.max_tokens {
                        Self::emit_token(
                            self.tokenizer.as_ref(),
                            next_tok,
                            &mut emitted,
                            &mut text_state,
                            on_token,
                            &mut cancelled,
                        );
                        self.pld_drafter.push(next_tok);
                        last_emitted = Some(next_tok);
                        if cancelled
                            || next_tok == nemochonk_tokenizer::token_ids::EOS
                            || emitted.len() >= opts.max_tokens
                        {
                            stop = true;
                        }
                    }
                    if stop {
                        if !cancelled && self.prefix.active {
                            let committed = n + emitted.len() - 1;
                            let row = committed - base_pos - 1;
                            self.compact_winning_path(base_pos, &path[..=row])?;
                            last_row = self.close_verify(
                                base_pos,
                                committed,
                                &accepted_drafts,
                                path[row],
                                mv,
                            )?;
                        }
                        break;
                    }

                    // Widen only between rounds so the verifier sees the same
                    // support as the proposal that produced every row.
                    if let Some(short) = self.shortlist.as_ref().filter(|_| self.draft_vocab < VOCAB) {
                        for &token in &emitted[emitted.len() - r - 1..] {
                            recent_oov = (recent_oov << 1)
                                | u32::from(short.reverse[token as usize] < 0);
                            if recent_oov.count_ones() >= 8 {
                                self.draft_vocab = VOCAB;
                                break;
                            }
                        }
                    }
                    // Compact winning tree path, roll back main GDP state to
                    // win_node (skipping restore when win_node == mv - 1), and
                    // catch up MTP cache from base_pos.
                    let t_catch = Instant::now();
                    let win_node = path[r];
                    self.compact_winning_path(base_pos, &path)?;
                    let (new_pos, catch_toks) =
                        spec_rollback_plan(base_pos, r, &accepted_drafts, next_tok);
                    if k != 0 && win_node < mv - 1 {
                        self.states.restore_gdp_snapshot(&self.gpu, win_node)?;
                    }
                    self.main_pos = new_pos;
                    last_row = r;
                    let h_in = self.scratch.p(lay.h_final);
                    self.run_mtp_forward(r + 1, base_pos, &catch_toks, h_in, true)?;
                    self.mtp_pos = new_pos;
                    let src = self.scratch.p(lay.mtp_h_out) + (r * DIM * 2) as u64;
                    self.gpu
                        .d2d(self.scratch.p(lay.mtp_h_in), src, DIM * 2, &self.gpu.compute)?;
                    self.prof.add(Phase::MtpDraft, t_catch.elapsed());
                    last_tok = next_tok;
                    if self.prof.enabled {
                        self.prof.sample_headroom();
                    }
                }
            } else {
                let mut pending = t0;
                while emitted.len() < opts.max_tokens {
                    if self.main_pos >= self.config.ctx {
                        break;
                    }
                    self.gather_embed(&[pending], self.scratch.p(lay.embed))?;
                    self.run_main_forward(
                        1,
                        self.main_pos,
                        false,
                        LogitsMode::LastRow,
                        false,
                        None,
                    )?;
                    self.main_pos += 1;
                    let next = self.sample_logits_row(0, opts)?;
                    Self::emit_token(
                        self.tokenizer.as_ref(),
                        next,
                        &mut emitted,
                        &mut text_state,
                        on_token,
                        &mut cancelled,
                    );
                    self.pld_drafter.push(next);
                    last_emitted = Some(next);
                    if cancelled
                        || next == nemochonk_tokenizer::token_ids::EOS
                        || emitted.len() >= opts.max_tokens
                    {
                        break;
                    }
                    pending = next;
                    self.decode_runtime_step(1)?;
                    if self.prof.enabled {
                        self.prof.sample_headroom();
                    }
                }
            }
        }
        self.pins.release(&mut self.store, true)?;
        if !cancelled {
            self.save_turn(prompt_ids, &emitted, last_row)?;
        }
        let decode_secs = t_decode.elapsed().as_secs_f64();
        let tail = text_state.finish();
        if !tail.is_empty() {
            text_state.text.push_str(&tail);
        }
        let decode_tokens = emitted.len().saturating_sub(1);
        let finish = if cancelled {
            GenFinish::Cancelled
        } else if last_emitted == Some(nemochonk_tokenizer::token_ids::EOS) {
            GenFinish::Stop
        } else {
            GenFinish::Length
        };
        let total_secs = t_all.elapsed().as_secs_f64();
        self.prof.prefill_tokens += suffix_len as u64;
        self.prof.decode_tokens += decode_tokens as u64;
        self.prof.prefill_secs += prefill_secs;
        self.prof.decode_secs += decode_secs;
        self.prof.total_secs += total_secs;
        self.prof.sample_headroom();
        let stats = self.stats();
        Ok(Generation {
            tokens: emitted,
            text: text_state.text,
            prompt_tokens: n,
            cached_tokens,
            cache_tier,
            decode_tokens,
            prefill_secs,
            decode_secs,
            used_mtp: use_mtp,
            finish,
            stats,
        })
    }

    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        effort: Option<ReasoningEffort>,
    ) -> EResult<nemochonk_tokenizer::ChatRender> {
        let req = RenderRequest::new(messages.to_vec()).with_reasoning_effort(effort);
        let r = self.tokenizer.render_mistral5(&req)?;
        Ok(r)
    }

    pub fn chat_stream(
        &mut self,
        messages: &[ChatMessage],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
    ) -> EResult<Generation> {
        let render = self.render_chat(messages, opts.reasoning_effort)?;
        let mut options = opts.clone();
        options.prefix_breakpoints.extend(render.prefix_breakpoints);
        self.generate_stream(&render.token_ids, &options, on_token)
    }
}
