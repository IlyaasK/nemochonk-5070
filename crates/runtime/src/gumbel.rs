//! Deterministic SplitMix64 Shared-Gumbel coupling sampler.
//!
//! Matches `capy-flash`'s lossless speculative verification rule: both the
//! drafter (e.g. DFlash2 candidate selector) and the target verifier draw the
//! exact same deterministic Gumbel noise `gumbel_noise(seed, pos, token_id)`,
//! guaranteeing the exact target distribution and seed-identical text with or
//! without speculation.

#![forbid(unsafe_code)]

#[derive(Debug, Clone, Copy)]
pub struct SampleConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SampleConfig {
    fn default() -> Self {
        SampleConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
        }
    }
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministic standard Gumbel(0, 1) variate `-ln(-ln(u))` keyed by `(seed, pos, token_id)`.
#[inline]
pub fn gumbel_noise(seed: u64, pos: u64, token_id: u32) -> f32 {
    let h = splitmix64(
        seed ^ splitmix64(pos.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (token_id as u64)),
    );
    // Map upper 53 bits strictly into (0, 1) avoiding 0 and 1.
    let u = ((h >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64));
    (-(-u.ln()).ln()) as f32
}

/// Sample one token ID from `logits` using greedy argmax (`temperature <= 0`)
/// or exact Shared-Gumbel coupling over top-k / min-p / top-p filtered logits.
pub fn sample_shared_gumbel(logits: &[f32], pos: u64, cfg: SampleConfig) -> u32 {
    assert!(!logits.is_empty(), "empty logits");
    if cfg.temperature <= 0.0 {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        return best_id;
    }

    let inv_t = 1.0f32 / cfg.temperature;
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        return 0;
    }

    // Build candidate list when top_k / top_p / min_p filtering is active.
    let filter_active =
        (cfg.top_k > 0 && cfg.top_k < logits.len()) || cfg.top_p < 1.0 || cfg.min_p > 0.0;
    if !filter_active {
        let mut best_id = 0u32;
        let mut best_score = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let score = (v - max_logit) * inv_t + gumbel_noise(cfg.seed, pos, i as u32);
            if score > best_score {
                best_score = score;
                best_id = i as u32;
            }
        }
        return best_id;
    }

    let mut cands: Vec<(u32, f32)> = if cfg.top_k > 0 && cfg.top_k < logits.len() {
        let mut all: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, &v)| v.is_finite())
            .map(|(i, &v)| (i as u32, v))
            .collect();
        let k = cfg.top_k.min(all.len());
        all.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        all.truncate(k);
        all
    } else {
        // Pre-prune probabilities well below 1e-9 before sorting.
        let cutoff = max_logit - 21.0 * cfg.temperature;
        logits
            .iter()
            .enumerate()
            .filter(|(_, &v)| v.is_finite() && v >= cutoff)
            .map(|(i, &v)| (i as u32, v))
            .collect()
    };

    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if cands.is_empty() {
        return 0;
    }

    let mut probs: Vec<f64> = Vec::with_capacity(cands.len());
    let mut sum = 0.0f64;
    for &(_, v) in &cands {
        let w = (((v - max_logit) * inv_t) as f64).exp();
        probs.push(w);
        sum += w;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return cands[0].0;
    }

    let p_max = probs[0] / sum;
    let min_p_thresh = (cfg.min_p as f64) * p_max;
    let mut keep = 0usize;
    let mut cum = 0.0f64;
    for &w in &probs {
        let p = w / sum;
        if keep > 0 && cfg.min_p > 0.0 && p < min_p_thresh {
            break;
        }
        keep += 1;
        cum += p;
        if cfg.top_p < 1.0 && cum >= cfg.top_p as f64 {
            break;
        }
    }

    let mut best_id = cands[0].0;
    let mut best_score = f32::NEG_INFINITY;
    for &(id, v) in &cands[..keep] {
        let score = (v - max_logit) * inv_t + gumbel_noise(cfg.seed, pos, id);
        if score > best_score {
            best_score = score;
            best_id = id;
        }
    }
    best_id
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_gumbel_is_deterministic_and_greedy_exact() {
        let logits = vec![-2.0, 1.5, 3.25, 3.25, 0.0];
        let g = sample_shared_gumbel(&logits, 42, SampleConfig::default());
        assert_eq!(g, 2, "ties break to lowest token ID");

        let cfg = SampleConfig {
            temperature: 0.8,
            top_k: 4,
            top_p: 0.95,
            min_p: 0.01,
            seed: 12345,
        };
        let a = sample_shared_gumbel(&logits, 7, cfg);
        let b = sample_shared_gumbel(&logits, 7, cfg);
        assert_eq!(a, b);
    }
}
