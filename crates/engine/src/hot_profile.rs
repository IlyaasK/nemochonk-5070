//! Persistent expert popularity profile (28 × 512 × f32 = 57,344 B).

use crate::ops::EResult;
use std::path::{Path, PathBuf};

pub const PROFILE_LAYERS: usize = 28;
pub const PROFILE_EXPERTS: usize = 512;
pub const PROFILE_N: usize = PROFILE_LAYERS * PROFILE_EXPERTS;
pub const PROFILE_BYTES: usize = PROFILE_N * 4;

#[derive(Debug, Clone)]
pub struct HotProfile {
    pub scores: Vec<f32>,
    pub path: PathBuf,
}

impl HotProfile {
    pub fn default_path(model_dir: &Path) -> PathBuf {
        model_dir.join("hot_profile.bin")
    }

    pub fn load(path: &Path) -> HotProfile {
        let mut scores = vec![0.0f32; PROFILE_N];
        if let Ok(bytes) = std::fs::read(path) {
            if bytes.len() == PROFILE_BYTES {
                for i in 0..PROFILE_N {
                    let b = &bytes[i * 4..i * 4 + 4];
                    scores[i] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
        }
        HotProfile {
            scores,
            path: path.to_path_buf(),
        }
    }

    pub fn save(&self) -> EResult<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut bytes = Vec::with_capacity(PROFILE_BYTES);
        for v in &self.scores {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let tmp = self.path.with_extension("bin.tmp");
        std::fs::write(&tmp, &bytes)?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }

    pub fn score(&self, layer: usize, expert: usize) -> f32 {
        self.scores[layer * PROFILE_EXPERTS + expert]
    }

    /// Fold raw GPU route hit counters (u32 LE, 28×512) into the persistent EMA.
    pub fn fold_counters(&mut self, counter_bytes: &[u8]) {
        for i in 0..PROFILE_N {
            let c = u32::from_le_bytes([
                counter_bytes[i * 4],
                counter_bytes[i * 4 + 1],
                counter_bytes[i * 4 + 2],
                counter_bytes[i * 4 + 3],
            ]);
            self.scores[i] = self.scores[i] * 0.95 + c as f32;
        }
    }

    /// Rank all (layer, expert) pairs in the given layer subset by score desc.
    /// Ties are spread deterministically across layers/experts so a zeroed
    /// profile still prewarms uniformly.
    pub fn rank_for_layers(&self, layers: &[usize]) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize, f32, u64)> = Vec::with_capacity(layers.len() * PROFILE_EXPERTS);
        for &layer in layers {
            for expert in 0..PROFILE_EXPERTS {
                let score = self.score(layer, expert);
                let u = (layer as u64) * 512 + expert as u64;
                let tie = u.wrapping_mul(0x9E3779B97F4A7C15) >> 32;
                v.push((layer, expert, score, tie));
            }
        }
        v.sort_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.3.cmp(&b.3))
        });
        v.into_iter().map(|(l, e, _, _)| (l, e)).collect()
    }

    pub fn nonzero_count(&self) -> usize {
        self.scores.iter().filter(|&&v| v > 0.0).count()
    }
}
