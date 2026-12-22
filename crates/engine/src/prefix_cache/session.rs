//! Sequence transitions. No checkpoint is published to another request until
//! generate_stream succeeds. A failed forward may have overwritten any suffix.
use super::{PrefixTier, HIDDEN_BYTES};
use crate::forward::{GroupChunkSpec, LogitsMode};
use crate::ops::EResult;
use crate::Engine;

impl Engine {
    pub(crate) fn start_prompt(
        &mut self,
        ids: &[u32],
        mtp: bool,
        greedy: bool,
        generation: bool,
    ) -> EResult<Option<PrefixTier>> {
        self.prepare_sequence(false)?;
        let hit = if generation && !self.config.no_prefix_cache {
            self.prefix
                .begin(&self.gpu, &self.states, &self.config, ids, mtp)?
        } else {
            self.prefix.invalidate();
            None
        };
        // A fresh reference generation and a resumed one must use the same
        // reductions, even when prefix storage is disabled. Calibration and
        // verify-prefill deliberately measure the original whole-batch paths.
        self.prefix.stable_math = generation && !self.config.imma_prefill && !self.config.cpu_lane;
        let Some((tier, image)) = hit else {
            self.clear_recurrent()?;
            return Ok(None);
        };
        self.main_pos = image.frontier;
        self.mtp_pos = image.mtp_pos();
        if let Some(hidden) = &image.last_h_final {
            // The shifted MTP stream ends one earlier than the main model.
            // KV-only bridge, using the *new* successor, never a cached draft.
            let h = self.scratch.p(self.scratch.layout.mtp_h_in);
            self.gpu.h2d(h, hidden, &self.gpu.compute)?;
            self.gpu.compute.synchronize()?;
            self.run_mtp_forward(
                1,
                self.mtp_pos,
                &ids[self.main_pos..=self.main_pos],
                h,
                false,
                !greedy,
            )?;
            self.mtp_pos = self.main_pos;
        }
        Ok(Some(tier))
    }

    /// Advance from the restored frontier, ending a segment at each reusable
    /// template marker. Return the final chunk for sampling and MTP priming.
    pub(crate) fn prefill_suffix(
        &mut self,
        ids: &[u32],
        breaks: &[usize],
        mtp: bool,
        greedy: bool,
    ) -> EResult<GroupChunkSpec> {
        let n = ids.len();
        let chunk = self.chunk_size.max(1);
        let lay = self.scratch.layout;
        let mut cuts = Vec::new();
        if self.prefix.active {
            self.prefix.live.repeat = n - 1;
            self.prefix.live.sections = breaks
                .iter()
                .copied()
                .filter(|&f| f > 0 && f < n)
                .take(2)
                .collect();
            cuts.extend(
                breaks
                    .iter()
                    .copied()
                    .filter(|&f| self.main_pos < f && f < n),
            );
            cuts.sort_unstable();
            cuts.dedup();
            let last = cuts.last().copied().unwrap_or(self.main_pos);
            let tail_rows = (n - last - 1) % chunk + 1;
            if tail_rows > 1 {
                self.prefix.prepare_tail(n);
            } else if last < n - 1 {
                // A singleton final batch needs no GDP fork.
                cuts.push(n - 1);
            }
        }
        cuts.push(n);
        let (cap, mut host) = self.prefill_plan(n - self.main_pos)?;
        for end in cuts {
            while self.main_pos < end {
                let start = self.main_pos;
                let mut batch = Vec::new();
                if cap > 1 && end - start > chunk {
                    let mut p = start;
                    while batch.len() < cap && p < end {
                        let rows = chunk.min(end - p);
                        if rows <= 8 {
                            break;
                        }
                        batch.push(GroupChunkSpec {
                            start: p,
                            rows,
                            is_last_prompt: p + rows == n,
                        });
                        p += rows;
                    }
                }
                let last = if batch.len() >= 2 {
                    self.run_main_forward_group(&batch, ids, host.as_mut())?;
                    self.finalize_group_prefill(&batch, ids, mtp, greedy)?;
                    *batch.last().unwrap()
                } else {
                    let rows = chunk.min(end - start);
                    let is_last_prompt = start + rows == n;
                    self.gather_embed(&ids[start..start + rows], self.scratch.p(lay.embed))?;
                    let mode = if is_last_prompt {
                        LogitsMode::LastRow
                    } else {
                        LogitsMode::None
                    };
                    self.run_main_forward(rows, start, false, mode, n > chunk, None)?;
                    if mtp && !is_last_prompt {
                        self.run_mtp_forward(
                            rows,
                            start,
                            &ids[start + 1..=start + rows],
                            self.scratch.p(lay.h_final),
                            false,
                            !greedy,
                        )?;
                        self.mtp_pos = start + rows;
                    }
                    GroupChunkSpec {
                        start,
                        rows,
                        is_last_prompt,
                    }
                };
                self.main_pos = last.start + last.rows;
                if last.is_last_prompt {
                    return Ok(last);
                }
                if self.main_pos == end {
                    let h = self.scratch.p(lay.h_final) + ((last.rows - 1) * HIDDEN_BYTES) as u64;
                    self.prefix
                        .save(&self.gpu, &self.states, &ids[..end], h, false)?;
                }
            }
        }
        Err("empty prefill suffix".into())
    }

    pub(crate) fn save_prompt(&mut self, ids: &[u32], rows: usize) -> EResult<()> {
        let h = self.scratch.p(self.scratch.layout.h_final) + ((rows - 1) * HIDDEN_BYTES) as u64;
        if rows > 1 {
            self.prefix.save(
                &self.gpu,
                &self.states,
                &ids[..ids.len() - 1],
                h - HIDDEN_BYTES as u64,
                true,
            )?;
        }
        self.prefix.save(&self.gpu, &self.states, ids, h, false)
    }

    /// Stop can fall *inside* the accepted drafts. The last emitted token is
    /// pending, not an input: exactly emitted.len()-1 decode rows are committed.
    pub(crate) fn close_verify(
        &mut self,
        base: usize,
        committed: usize,
        drafts: &[u32],
        snap_row: usize,
        mv: usize,
        greedy: bool,
    ) -> EResult<usize> {
        let row = committed - base - 1;
        if mv > 1 && snap_row < mv - 1 {
            self.states.restore_gdp_snapshot(&self.gpu, snap_row)?;
        }
        self.main_pos = committed;
        if row > 0 {
            // Replace any speculative MTP KV with the teacher-forced tokens.
            let h = self.scratch.p(self.scratch.layout.h_final);
            self.run_mtp_forward(row, base, &drafts[..row], h, false, !greedy)?;
        }
        self.mtp_pos = committed - 1;
        Ok(row)
    }

    pub(crate) fn save_turn(
        &mut self,
        ids: &[u32],
        emitted: &[u32],
        last_row: usize,
    ) -> EResult<()> {
        if !self.prefix.active {
            return Ok(());
        }
        if self.main_pos > ids.len() {
            let count = self.main_pos - ids.len();
            debug_assert_eq!(count, emitted.len() - 1);
            let mut tokens = Vec::with_capacity(self.main_pos);
            tokens.extend_from_slice(ids);
            tokens.extend_from_slice(&emitted[..count]);
            let h = self.scratch.p(self.scratch.layout.h_final) + (last_row * HIDDEN_BYTES) as u64;
            self.prefix
                .save(&self.gpu, &self.states, &tokens, h, false)?;
        }
        self.prefix.persist(&self.gpu, &self.states)
    }
}
