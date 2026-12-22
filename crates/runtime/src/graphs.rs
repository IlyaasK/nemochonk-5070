//! Bounded CUDA decode graph cache (`DECODE_GRAPH_CAP = 192`).

use nemochonk_cuda as cuda;
use std::collections::HashMap;

/// Maximum cached decode graphs (bounds CUDA driver graph metadata to ~35 MiB).
pub const DECODE_GRAPH_CAP: usize = 192;

/// Cached CUDA graphs for static decode segments, keyed by
/// `(segment_id, rows, flag_a, flag_b)`.
///
/// Set `NEMOCHONK_NO_GRAPHS=1` to bypass graph capture/replay for A/B checks.
pub struct DecodeGraphs {
    enabled: bool,
    cache: HashMap<(u8, u8, bool, bool), cuda::GraphExec>,
}

impl DecodeGraphs {
    pub fn new() -> Self {
        let disabled = std::env::var("NEMOCHONK_NO_GRAPHS")
            .ok()
            .is_some_and(|v| v != "0" && !v.is_empty());
        Self {
            enabled: !disabled,
            cache: HashMap::new(),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn get(&self, key: &(u8, u8, bool, bool)) -> Option<&cuda::GraphExec> {
        self.cache.get(key)
    }

    pub fn can_insert(&self) -> bool {
        self.cache.len() < DECODE_GRAPH_CAP
    }

    pub fn insert(&mut self, key: (u8, u8, bool, bool), exec: cuda::GraphExec) {
        self.cache.insert(key, exec);
    }
}

impl Default for DecodeGraphs {
    fn default() -> Self {
        Self::new()
    }
}
