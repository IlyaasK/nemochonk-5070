//! Per-thread P-core affinity guard (restores caller's CPU mask on drop).

pub struct InferenceAffinity(libc::cpu_set_t);

impl InferenceAffinity {
    pub fn enter() -> Option<Self> {
        static FAST: std::sync::LazyLock<Vec<usize>> = std::sync::LazyLock::new(|| {
            let mut freqs = Vec::new();
            if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let Some(id) = name
                        .to_str()
                        .and_then(|s| s.strip_prefix("cpu"))
                        .and_then(|s| s.parse::<usize>().ok())
                    else {
                        continue;
                    };
                    let path = entry.path().join("cpufreq/cpuinfo_max_freq");
                    if let Some(khz) = std::fs::read_to_string(path)
                        .ok()
                        .and_then(|s| s.trim().parse::<u64>().ok())
                    {
                        freqs.push((id, khz));
                    }
                }
            }
            let peak = freqs.iter().map(|&(_, f)| f).max().unwrap_or(0);
            freqs
                .into_iter()
                .filter(|&(_, f)| f * 100 >= peak * 95)
                .map(|(id, _)| id)
                .collect()
        });
        if FAST.is_empty() {
            return None;
        }
        unsafe {
            let mut old: libc::cpu_set_t = std::mem::zeroed();
            let mut mask: libc::cpu_set_t = std::mem::zeroed();
            let size = std::mem::size_of_val(&old);
            if libc::sched_getaffinity(0, size, &mut old) != 0 {
                return None;
            }
            for &id in FAST.iter() {
                if id < libc::CPU_SETSIZE as usize && libc::CPU_ISSET(id, &old) {
                    libc::CPU_SET(id, &mut mask);
                }
            }
            if libc::CPU_COUNT(&mask) == 0 || libc::sched_setaffinity(0, size, &mask) != 0 {
                return None;
            }
            Some(Self(old))
        }
    }
}

impl Drop for InferenceAffinity {
    fn drop(&mut self) {
        unsafe {
            libc::sched_setaffinity(0, std::mem::size_of_val(&self.0), &self.0);
        }
    }
}
