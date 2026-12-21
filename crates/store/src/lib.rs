//! 3-tier expert store: VRAM / pinned DDR5 RAM / io_uring O_DIRECT NVMe.
//!
//! Safety rules enforced here:
//! - VRAM allocations keep >= 1 GiB free (`nemochonk-cuda` floor).
//! - Pinned RAM allocations keep >= 4 GiB MemAvailable.
//! - The host marks an expert resident in RAM/VRAM only after its io_uring CQE
//!   / CUDA DMA event has been observed complete.

pub mod cpu_lane;
pub mod dma;
pub mod io_uring_store;
pub mod ledger;

pub use cpu_lane::{
    execute_cpu_experts_multi, expert_batch_forward, expert_forward, start_cpu_experts_async,
    warm_cpu_pool, CpuExpertJob, CpuExpertTask, ExpertLayout, MAX_CPU_EXPERT_TOKENS,
};
pub use dma::{CompletedBatch, DmaManager, DmaOp};
pub use io_uring_store::{IoUringFile, ReadReq};
pub use ledger::{
    expert_eid, ExpertLedger, ExpertState, LedgerSettings, PromotionPlan, ResidenceCounts,
    CLASS_ABSVQ, CLASS_MXFP4, NUM_CLASSES, NUM_EXPERTS, NUM_EXPERT_IDS, NUM_LAYERS,
    RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4,
};

use nemochonk_cuda as cuda;
use nemochonk_model::config::ExpertFormat;
use nemochonk_model::pack::{
    expert_offset, NchkHeader, FLAG_REAP_SUBSET, NCHK_HEADER_BYTES,
};
use std::collections::VecDeque;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const INDIRECTION_BYTES: usize = NUM_EXPERT_IDS * 4;

#[derive(Debug)]
pub enum StoreError {
    Io(std::io::Error),
    Model(nemochonk_model::ModelError),
    Cuda(String),
    Invalid(String),
    DmaBusy,
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::Io(e) => write!(f, "I/O error: {e}"),
            StoreError::Model(e) => write!(f, "model error: {e}"),
            StoreError::Cuda(m) => write!(f, "CUDA error: {m}"),
            StoreError::Invalid(m) => write!(f, "invalid store usage: {m}"),
            StoreError::DmaBusy => write!(f, "DMA manager: both double-buffer banks busy"),
        }
    }
}

impl std::error::Error for StoreError {}

impl From<std::io::Error> for StoreError {
    fn from(e: std::io::Error) -> Self {
        StoreError::Io(e)
    }
}
impl From<nemochonk_model::ModelError> for StoreError {
    fn from(e: nemochonk_model::ModelError) -> Self {
        StoreError::Model(e)
    }
}
impl From<cuda::CudaError> for StoreError {
    fn from(e: cuda::CudaError) -> Self {
        StoreError::Cuda(e.to_string())
    }
}

pub type Result<T, E = StoreError> = std::result::Result<T, E>;

#[derive(Debug, Clone)]
pub struct StoreConfig {
    pub nchk_path: PathBuf,
    /// Budget for pinned RAM; actual slot allocation must fit inside it and
    /// leave >= 4 GiB MemAvailable.
    pub ram_budget_bytes: u64,
    /// Budget for VRAM (slots + fixed indirection table); must leave
    /// >= 1 GiB VRAM free. 0 disables the VRAM tier / DMA manager.
    pub vram_budget_bytes: u64,
    /// Optional explicit slot counts per slab class; otherwise derived from budgets.
    pub ram_slots: Option<[u32; NUM_CLASSES]>,
    pub vram_slots: Option<[u32; NUM_CLASSES]>,
    /// Staging slots per bank per slab class (2 banks; e.g. 16 -> 2x16=32).
    pub bank_slots: usize,
    /// io_uring queue depth (16..32 typical).
    pub io_queue_depth: u32,
    pub ledger: LedgerSettings,
}

impl StoreConfig {
    pub fn new(nchk_path: impl Into<PathBuf>) -> Self {
        StoreConfig {
            nchk_path: nchk_path.into(),
            ram_budget_bytes: 0,
            vram_budget_bytes: 0,
            ram_slots: None,
            vram_slots: None,
            bank_slots: 16,
            io_queue_depth: 32,
            ledger: LedgerSettings::default(),
        }
    }

    pub fn with_budgets(mut self, ram_budget_bytes: u64, vram_budget_bytes: u64) -> Self {
        self.ram_budget_bytes = ram_budget_bytes;
        self.vram_budget_bytes = vram_budget_bytes;
        self
    }

    pub fn with_slots(mut self, ram_slots: [u32; NUM_CLASSES], vram_slots: [u32; NUM_CLASSES]) -> Self {
        self.ram_slots = Some(ram_slots);
        self.vram_slots = Some(vram_slots);
        self
    }

    pub fn with_bank_slots(mut self, bank_slots: usize) -> Self {
        self.bank_slots = bank_slots;
        self
    }

    pub fn with_io_queue_depth(mut self, io_queue_depth: u32) -> Self {
        self.io_queue_depth = io_queue_depth;
        self
    }

    pub fn with_ledger(mut self, ledger: LedgerSettings) -> Self {
        self.ledger = ledger;
        self
    }

    /// Compute conservative budgets from current MemAvailable and free VRAM
    /// (10 GiB RAM tier / 9.5 GiB VRAM budget from docs/THEORY.md, floors kept).
    pub fn safe_defaults(nchk_path: impl Into<PathBuf>) -> Result<Self> {
        let avail = cuda::mem_available_bytes()?;
        let ram_room = avail
            .saturating_sub(cuda::MIN_AVAILABLE_RAM as u64)
            .saturating_sub(256 << 20);
        let ram_budget = ram_room.min(10u64 << 30);
        let vram_budget = match cuda::mem_get_info() {
            Ok((free, _total)) => (free as u64)
                .saturating_sub(cuda::MIN_FREE_VRAM as u64)
                .saturating_sub(256 << 20)
                .min(10_200_547_328u64),
            Err(_) => 0,
        };
        Ok(StoreConfig::new(nchk_path).with_budgets(ram_budget, vram_budget))
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefetchReport {
    pub nvme_submitted: usize,
    pub dma_submitted: usize,
    pub skipped_resident: usize,
    pub skipped_inflight: usize,
    pub skipped_masked: usize,
    pub skipped_missing: usize,
    pub nvme_deferred: usize,
    pub dma_deferred: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompletionReport {
    pub nvme_completed: usize,
    pub nvme_failed: usize,
    pub dma_submitted: usize,
    pub dma_batches_completed: usize,
    pub dma_ops_completed: usize,
    pub dma_ops_failed: usize,
}

impl CompletionReport {
    fn merge(&mut self, o: CompletionReport) {
        self.nvme_completed += o.nvme_completed;
        self.nvme_failed += o.nvme_failed;
        self.dma_submitted += o.dma_submitted;
        self.dma_batches_completed += o.dma_batches_completed;
        self.dma_ops_completed += o.dma_ops_completed;
        self.dma_ops_failed += o.dma_ops_failed;
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MaintenanceReport {
    pub promoted: usize,
    pub evictions: usize,
    pub dma_submitted: usize,
}

fn read_header(path: &Path) -> Result<NchkHeader> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    let mut buf = [0u8; NCHK_HEADER_BYTES];
    f.read_exact(&mut buf)?;
    let header = NchkHeader::decode(&buf)?;
    let mut expected = NCHK_HEADER_BYTES as u64;
    for layer in &header.layers {
        let kept = if header.flags & FLAG_REAP_SUBSET != 0 {
            layer.kept_experts() as u64
        } else {
            layer.num_experts as u64
        };
        expected = expected
            .checked_add(kept * layer.record_size as u64)
            .ok_or_else(|| StoreError::Invalid("nchk size overflow".into()))?;
    }
    if file_len != expected {
        return Err(StoreError::Invalid(format!(
            "nchk file length {file_len} != header-implied {expected}"
        )));
    }
    Ok(header)
}

fn derive_layer_layout(header: &NchkHeader) -> Result<([usize; NUM_CLASSES], [usize; NUM_CLASSES])> {
    if header.layers.len() != NUM_LAYERS {
        return Err(StoreError::Invalid(format!(
            "expected {NUM_LAYERS} MoE layers, got {}",
            header.layers.len()
        )));
    }
    let mut record_sizes = [0usize; NUM_CLASSES];
    // Actual kept experts per slab class (REAP subset files carry fewer than 512).
    let mut kept_class = [0usize; NUM_CLASSES];
    for (i, layer) in header.layers.iter().enumerate() {
        if layer.num_experts as usize != NUM_EXPERTS {
            return Err(StoreError::Invalid("layer num_experts != 512".into()));
        }
        let format = ExpertFormat::from_u32(layer.format_w1)?;
        let class = match format {
            ExpertFormat::AbsVq4d256 => CLASS_ABSVQ,
            ExpertFormat::Mxfp4 => CLASS_MXFP4,
            other => {
                return Err(StoreError::Invalid(format!(
                    "layer {i}: unsupported W1 format {}",
                    other.as_str()
                )))
            }
        };
        let rs = layer.record_size as usize;
        if record_sizes[class] != 0 && record_sizes[class] != rs {
            return Err(StoreError::Invalid(format!(
                "inconsistent record size for class {class}"
            )));
        }
        record_sizes[class] = rs;
        let kept = if header.flags & FLAG_REAP_SUBSET != 0 {
            layer.kept_experts()
        } else {
            layer.num_experts as usize
        };
        if kept == 0 {
            return Err(StoreError::Invalid(format!(
                "layer {i} keeps zero experts"
            )));
        }
        kept_class[class] += kept;
    }
    if record_sizes.iter().any(|&r| r == 0) {
        return Err(StoreError::Invalid("missing slab class in header".into()));
    }
    Ok((record_sizes, kept_class))
}

fn slots_for_budget(
    budget: u64,
    record_sizes: [usize; NUM_CLASSES],
    traffic_units: [usize; NUM_CLASSES],
    caps: [usize; NUM_CLASSES],
) -> [u32; NUM_CLASSES] {
    let mut slots = [0u32; NUM_CLASSES];
    if budget == 0 {
        return slots;
    }
    let caps = [caps[0], caps[1]];
    // Guarantee one slot per class when the budget and cap allow it.
    let mut spent = 0u64;
    for c in 0..NUM_CLASSES {
        if caps[c] > 0 && spent + record_sizes[c] as u64 <= budget {
            slots[c] = 1;
            spent += record_sizes[c] as u64;
        }
    }
    // Distribute remaining bytes proportionally to traffic weight
    // (kept experts x record size), never exceeding the class cap.
    let w = [
        traffic_units[0] as u64 * record_sizes[0] as u64,
        traffic_units[1] as u64 * record_sizes[1] as u64,
    ];
    let wsum = w[0].saturating_add(w[1]);
    if wsum > 0 && budget > spent {
        let remaining = budget - spent;
        let cap_room0 = caps[0].saturating_sub(slots[0] as usize) as u64;
        let add0 = ((remaining as u128 * w[0] as u128 / wsum as u128) as u64
            / record_sizes[0] as u64)
            .min(cap_room0);
        slots[0] += add0 as u32;
        spent += add0 * record_sizes[0] as u64;
        let cap_room1 = caps[1].saturating_sub(slots[1] as usize) as u64;
        let add1 = ((budget - spent) / record_sizes[1] as u64).min(cap_room1);
        slots[1] += add1 as u32;
        spent += add1 * record_sizes[1] as u64;
    }
    // Fill any small remainder into class 0, then class 1, respecting caps.
    loop {
        let left = budget.saturating_sub(spent);
        if (slots[0] as usize) < caps[0] && left >= record_sizes[0] as u64 {
            slots[0] += 1;
            spent += record_sizes[0] as u64;
        } else if (slots[1] as usize) < caps[1] && left >= record_sizes[1] as u64 {
            slots[1] += 1;
            spent += record_sizes[1] as u64;
        } else {
            break;
        }
    }
    slots
}

/// Preserve the traffic-proportional split unless it would duplicate one
/// class while leaving a hole in the other that fits in the same budget.
fn ram_slots_with_coverage(
    budget: u64,
    sizes: [usize; NUM_CLASSES],
    kept: [usize; NUM_CLASSES],
    hot: [usize; NUM_CLASSES],
) -> [u32; NUM_CLASSES] {
    let slots = slots_for_budget(budget, sizes, kept, kept);
    let need: [usize; NUM_CLASSES] =
        std::array::from_fn(|c| kept[c].saturating_sub(hot[c]).max(1));
    if (0..NUM_CLASSES).any(|c| (slots[c] as usize) < need[c])
        && (need[0] * sizes[0] + need[1] * sizes[1]) as u64 <= budget
    {
        let c = if (slots[0] as usize) < need[0] { 0 } else { 1 };
        let mut balanced = slots;
        balanced[c] = need[c] as u32;
        let left = budget - (need[c] * sizes[c]) as u64;
        balanced[1 - c] = (left / sizes[1 - c] as u64).min(kept[1 - c] as u64) as u32;
        return balanced;
    }
    slots
}

/// 3-tier expert store and prefetcher.
pub struct ExpertStore {
    // Field order matters for Drop: ring/registered buffers must be released
    // before the pinned RAM arenas they reference are freed.
    uring: IoUringFile,
    header: NchkHeader,
    config: StoreConfig,
    ledger: ExpertLedger,
    ram_arenas: [cuda::PinnedBuf; 2],
    ram_reg_base: [u32; 2],
    dma: Option<DmaManager>,
    indirection_dev: Option<cuda::DeviceBuf>,
    pending_nvme: usize,
    dma_queue: VecDeque<(usize, usize)>,
    dma_deferred: VecDeque<(usize, usize)>,
    batches: [Vec<DmaOp>; 2],
}

/// A successful submission hands the vector to the bank. On failure it
/// stays here so all reservations can be unwound before retrying.
fn submit_pending(
    dma: &mut DmaManager,
    ledger: &mut ExpertLedger,
    class: usize,
    ops: &mut Vec<DmaOp>,
    mut defer: impl FnMut((usize, usize)),
) -> Result<usize> {
    let count = ops.len();
    if count == 0 {
        return Ok(0);
    }
    match dma.submit_reusable(class, ops) {
        Ok(_) => Ok(count),
        Err(err) => {
            for op in ops.drain(..).rev() {
                let eid = op.tag as usize;
                let key = (eid / NUM_EXPERTS, eid % NUM_EXPERTS);
                ledger.fail_dma(key.0, key.1, op.dst_slot);
                defer(key);
            }
            match err {
                StoreError::DmaBusy => Ok(0),
                _ => Err(err),
            }
        }
    }
}

/// Bound the busy wait even if the device or I/O queue stalls.
pub fn poll_backoff() {
    let start = std::time::Instant::now();
    while start.elapsed() < Duration::from_micros(15) {
        std::hint::spin_loop();
    }
    std::thread::yield_now();
}

impl ExpertStore {
    pub fn open(config: StoreConfig) -> Result<Self> {
        Self::open_with_hot_coverage(config, [0; NUM_CLASSES])
    }

    /// `hot` excludes GPU slots needed as replaceable working space.
    pub fn open_with_hot_coverage(config: StoreConfig, hot: [usize; NUM_CLASSES]) -> Result<Self> {
        cuda::init()?;
        let header = read_header(&config.nchk_path)?;
        let (record_sizes, kept_class) = derive_layer_layout(&header)?;

        let ram_slots = match config.ram_slots {
            Some(s) => s,
            None => ram_slots_with_coverage(config.ram_budget_bytes, record_sizes, kept_class, hot),
        };
        if ram_slots.iter().any(|&s| s == 0) {
            return Err(StoreError::Invalid(format!(
                "RAM budget {} is too small; need >= 1 slot per slab class (record sizes {:?})",
                config.ram_budget_bytes, record_sizes
            )));
        }
        let ram_actual: u64 = (0..NUM_CLASSES)
            .map(|c| ram_slots[c] as u64 * record_sizes[c] as u64)
            .sum();
        if ram_actual > config.ram_budget_bytes {
            return Err(StoreError::Invalid(format!(
                "pinned RAM slots require {ram_actual} B > ram_budget_bytes {}",
                config.ram_budget_bytes
            )));
        }

        let vram_slots = config.vram_slots.unwrap_or_else(|| {
            slots_for_budget(
                config.vram_budget_bytes,
                record_sizes,
                [10, 1],
                [usize::MAX, usize::MAX],
            )
        });
        let vram_enabled = vram_slots.iter().any(|&s| s > 0) || config.vram_budget_bytes > 0;
        let mut vram_actual: u64 = 0;
        if vram_enabled {
            if vram_slots.iter().any(|&s| s < 2) {
                return Err(StoreError::Invalid(format!(
                    "VRAM tier needs >= 2 slots per slab class for double-buffered staging (got {vram_slots:?})"
                )));
            }
            vram_actual = (0..NUM_CLASSES)
                .map(|c| vram_slots[c] as u64 * record_sizes[c] as u64)
                .sum::<u64>()
                + INDIRECTION_BYTES as u64;
            if vram_actual > config.vram_budget_bytes {
                return Err(StoreError::Invalid(format!(
                    "VRAM slots+table require {vram_actual} B > vram_budget_bytes {}",
                    config.vram_budget_bytes
                )));
            }
        }

        // Safety watchdogs before any allocation.
        let avail = cuda::mem_available_bytes()?;
        let ram_room = avail.saturating_sub(cuda::MIN_AVAILABLE_RAM as u64);
        if config.ram_budget_bytes > ram_room {
            return Err(StoreError::Invalid(format!(
                "ram_budget_bytes {} would leave < 4 GiB MemAvailable (avail={avail})",
                config.ram_budget_bytes
            )));
        }
        if ram_actual > ram_room {
            return Err(StoreError::Invalid(format!(
                "pinning {ram_actual} B would leave < 4 GiB MemAvailable (avail={avail})"
            )));
        }
        cuda::check_ram_floor(ram_actual as usize)?;
        if vram_enabled {
            let (free, _total) = cuda::mem_get_info()?;
            let room = (free as u64).saturating_sub(cuda::MIN_FREE_VRAM as u64);
            if config.vram_budget_bytes > room || vram_actual > room {
                return Err(StoreError::Invalid(format!(
                    "VRAM budget {}/actual {} would leave < 1 GiB free (free={free})",
                    config.vram_budget_bytes, vram_actual
                )));
            }
            cuda::check_vram_floor(vram_actual as usize)?;
        }

        let ledger = ExpertLedger::from_header(
            &header,
            ram_slots,
            if vram_enabled { vram_slots } else { [0, 0] },
            config.ledger.clone(),
        )?;

        // Allocate pinned RAM arenas first (4K-aligned per slot).
        let arena_bytes: [usize; NUM_CLASSES] = [
            ram_slots[0] as usize * record_sizes[0],
            ram_slots[1] as usize * record_sizes[1],
        ];
        let ram0 = cuda::PinnedBuf::alloc(arena_bytes[0])?;
        let ram1 = match cuda::PinnedBuf::alloc(arena_bytes[1]) {
            Ok(b) => b,
            Err(e) => return Err(e.into()),
        };
        if ram0.as_ptr() as usize % 4096 != 0 || ram1.as_ptr() as usize % 4096 != 0 {
            return Err(StoreError::Invalid(
                "PinnedBuf allocation is not 4K aligned".into(),
            ));
        }

        let qd = config.io_queue_depth.clamp(1, 128);
        let mut uring = IoUringFile::open_direct(&config.nchk_path, qd)?;
        let mut addrs: Vec<*const u8> = Vec::new();
        let mut lens: Vec<usize> = Vec::new();
        for c in 0..NUM_CLASSES {
            let arena_ptr = if c == 0 { ram0.as_ptr() } else { ram1.as_ptr() };
            for slot in 0..ram_slots[c] as usize {
                addrs.push(unsafe { arena_ptr.add(slot * record_sizes[c]) });
                lens.push(record_sizes[c]);
            }
        }
        // Fixed-buffer registration is preferred; fall back transparently to
        // plain pinned-buffer reads if RLIMIT_MEMLOCK cannot cover the arena.
        let _fixed_registered = uring.register_buffers_or_fallback(&addrs, &lens)?;
        let ram_reg_base = [0u32, ram_slots[0]];

        let (dma, indirection_dev) = if vram_enabled {
            let manager = DmaManager::new(vram_slots, record_sizes, config.bank_slots)?;
            let table = cuda::DeviceBuf::alloc(INDIRECTION_BYTES)?;
            let init_bytes = ledger.indirection_device_bytes();
            table.copy_from_host(&init_bytes)?;
            (Some(manager), Some(table))
        } else {
            (None, None)
        };

        Ok(ExpertStore {
            uring,
            header,
            config,
            ledger,
            ram_arenas: [ram0, ram1],
            ram_reg_base,
            dma,
            indirection_dev,
            pending_nvme: 0,
            dma_queue: VecDeque::new(),
            dma_deferred: VecDeque::new(),
            batches: Default::default(),
        })
    }

    pub fn header(&self) -> &NchkHeader {
        &self.header
    }

    pub fn config(&self) -> &StoreConfig {
        &self.config
    }

    pub fn ledger(&self) -> &ExpertLedger {
        &self.ledger
    }

    pub fn io_queue_depth(&self) -> usize {
        self.uring.entries() as usize
    }

    /// Pin a resident RAM slot so new NVMe allocations cannot evict it while
    /// the engine copies/reads its record.
    pub fn pin_ram_slot(&mut self, class: usize, slot: u32) -> Result<bool> {
        Ok(self.ledger.pin_ram_slot(class, slot))
    }

    pub fn unpin_ram_slot(&mut self, class: usize, slot: u32) -> Result<()> {
        self.ledger.unpin_ram_slot(class, slot);
        Ok(())
    }

    /// Release a resident, unpinned RAM expert back to `NvmeOnly`, returning
    /// its slot to the free list and dropping any stale queued DMA copy.
    /// Returns true iff the expert was released.
    pub fn release_ram_expert(&mut self, layer: usize, expert: usize) -> bool {
        if layer >= NUM_LAYERS || expert >= NUM_EXPERTS {
            return false;
        }
        if !self.ledger.release_ram_expert(layer, expert) {
            return false;
        }
        self.dma_queue.retain(|&(l, e)| !(l == layer && e == expert));
        true
    }

    /// Block until at least one NVMe completion arrives (then process all
    /// ready CQEs). Does not wait for the queue to drain.
    pub fn wait_completions(&mut self) -> Result<CompletionReport> {
        self.poll_completions_inner(true)
    }

    pub fn state(&self, layer: usize, expert: usize) -> ExpertState {
        self.ledger.state(layer, expert)
    }

    pub fn expert_offset(&self, layer: usize, expert: usize) -> Option<u64> {
        if layer >= NUM_LAYERS || expert >= NUM_EXPERTS {
            return None;
        }
        expert_offset(&self.header.layers[layer], expert as u32, self.header.flags)
    }

    pub fn ram_slot_slice(&self, class: usize, slot: u32) -> Result<&[u8]> {
        let rs = self.ledger.record_size(class);
        let arena = &self.ram_arenas[class];
        let start = slot as usize * rs;
        let end = start + rs;
        if end > arena.len() {
            return Err(StoreError::Invalid(format!(
                "ram slot {slot} out of range for class {class}"
            )));
        }
        Ok(&arena.as_slice()[start..end])
    }

    pub fn ram_slot_addr(&self, class: usize, slot: u32) -> Result<usize> {
        let rs = self.ledger.record_size(class);
        if slot as usize >= self.ledger.ram_slots(class) {
            return Err(StoreError::Invalid("ram slot out of range".into()));
        }
        Ok(self.ram_arenas[class].as_ptr() as usize + slot as usize * rs)
    }

    pub fn vram_slot_copy_out(&mut self, class: usize, slot: u32, dst: &mut [u8]) -> Result<()> {
        let dma = self
            .dma
            .as_mut()
            .ok_or_else(|| StoreError::Invalid("VRAM tier disabled".into()))?;
        dma.copy_out_slot(class, slot, dst)?;
        Ok(())
    }

    pub fn indirection_table(&self) -> &[i32] {
        self.ledger.indirection_table()
    }

    /// Publish the current host ledger before a device consumer needs it.
    /// Eviction can change the table even before replacement DMA completes.
    pub fn flush_indirection(&mut self) -> Result<()> {
        if let Some(dev) = &self.indirection_dev {
            dev.copy_from_host(&self.ledger.indirection_device_bytes())?;
        }
        Ok(())
    }

    /// Stable address only. Call flush_indirection before reading its contents.
    pub fn indirection_device_ptr(&self) -> Option<u64> {
        self.indirection_dev.as_ref().map(|b| b.ptr())
    }

    pub fn uses_fixed_buffers(&self) -> bool {
        self.uring.is_kernel_registered()
    }

    pub fn copy_indirection_from_device(&mut self, dst: &mut [u8]) -> Result<()> {
        self.flush_indirection()?;
        let dev = self
            .indirection_dev
            .as_ref()
            .ok_or_else(|| StoreError::Invalid("VRAM tier disabled".into()))?;
        if dst.len() < INDIRECTION_BYTES {
            return Err(StoreError::Invalid(
                "indirection dst buffer too small".into(),
            ));
        }
        dev.copy_to_host(&mut dst[..INDIRECTION_BYTES])?;
        Ok(())
    }

    pub fn pending_nvme(&self) -> usize {
        self.pending_nvme
    }

    pub fn dma_queue_len(&self) -> usize {
        self.dma_queue.len()
    }

    pub fn resident_counts(&self) -> ResidenceCounts {
        self.ledger.resident_counts()
    }

    pub fn reserve_streaming(&mut self, class: usize, ranked: &[(usize, usize)]) {
        self.ledger.reserve_streaming(class, &ranked[ranked.len() - ranked.len() / 3..]);
    }

    pub fn set_decoding(&mut self, decoding: bool) {
        self.ledger.set_decoding(decoding);
    }

    pub fn promote_scan(&mut self, layer: usize, expert: usize, victim: usize) {
        self.ledger.promote_scan(layer, expert, victim);
    }

    pub fn note_decode(&mut self, layer: usize, expert: usize) {
        self.ledger.note_decode(layer, expert);
    }

    pub fn record_access(&mut self, layer: usize, experts: &[u32]) {
        self.ledger.record_access_batch(layer, experts);
    }

    pub fn record_decode(
        &mut self, layer: usize, experts: &[u32], is_hot: impl Fn(usize) -> bool,
    ) {
        self.ledger.record_decode(layer, experts, is_hot);
    }

    pub fn seed_ema(&mut self, layer: usize, expert: usize, score: f32) {
        self.ledger.seed_ema(layer, expert, score);
    }

    pub fn record_access_weighted(&mut self, layer: usize, experts: &[(u32, f32)]) {
        self.ledger.record_access_weighted_batch(layer, experts);
    }

    pub fn submit_prefetch(&mut self, layer: usize, experts: &[u32]) -> Result<PrefetchReport> {
        let weighted: smallvec::SmallVec<[_; 80]> = experts.iter().map(|&e| (e, 1.0)).collect();
        self.submit_prefetch_weighted(layer, &weighted)
    }

    pub fn submit_prefetch_weighted(
        &mut self,
        layer: usize,
        experts: &[(u32, f32)],
    ) -> Result<PrefetchReport> {
        self.submit_reads(layer, experts, None)
    }

    pub fn submit_prefix(&mut self, layer: usize, experts: &[u32], extra: usize) -> Result<PrefetchReport> {
        let weighted: smallvec::SmallVec<[_; 80]> = experts.iter().map(|&e| (e, 1.0)).collect();
        self.submit_reads(layer, &weighted, Some(extra))
    }

    fn submit_reads(
        &mut self, layer: usize, experts: &[(u32, f32)], prefix: Option<usize>,
    ) -> Result<PrefetchReport> {
        if layer >= NUM_LAYERS {
            return Err(StoreError::Invalid(format!("bad layer {layer}")));
        }
        let mut rep = PrefetchReport::default();
        let qd = self.uring.entries() as usize;
        let threshold = self.ledger.cold_miss_mask_threshold();
        let mut read_reqs = smallvec::SmallVec::<[ReadReq; 80]>::new();

        for &(expert, weight) in experts {
            if expert as usize >= NUM_EXPERTS {
                return Err(StoreError::Invalid(format!("bad expert {expert}")));
            }
            let expert = expert as usize;
            let eid = expert_eid(layer, expert);
            let state = self.ledger.state(layer, expert);
            match state {
                ExpertState::Vram(_) => {
                    self.ledger.record_prefetch_hint(layer, expert);
                    rep.skipped_resident += 1;
                }
                ExpertState::Ram(_) => {
                    self.ledger.record_prefetch_hint(layer, expert);
                    rep.skipped_resident += 1;
                    if self.dma.is_some()
                        && !self.dma_queue.iter().any(|&(l, e)| l == layer && e == expert)
                    {
                        self.dma_queue.push_back((layer, expert));
                    }
                }
                ExpertState::InFlightNvme(_) | ExpertState::InFlightDma(_) => {
                    rep.skipped_inflight += 1;
                }
                ExpertState::NvmeOnly => {
                    if weight < threshold {
                        rep.skipped_masked += 1;
                        continue;
                    }
                    if self.pending_nvme + read_reqs.len() >= qd {
                        rep.nvme_deferred += 1;
                        continue;
                    }
                    let Some(offset) = self.expert_offset(layer, expert) else {
                        rep.skipped_missing += 1;
                        continue;
                    };
                    let class = self.ledger.class_of_layer(layer);
                    let slot = match prefix {
                        Some(extra) => self.ledger.alloc_prefix_slot(layer, extra),
                        None => self.ledger.alloc_stream_slot(class),
                    };
                    let Some(ram_slot) = slot else {
                        rep.nvme_deferred += 1;
                        continue;
                    };
                    if !self.ledger.begin_nvme_read(layer, expert, ram_slot) {
                        self.ledger.free_ram_slot(class, ram_slot);
                        return Err(StoreError::Invalid(
                            "ledger begin_nvme_read rejected state transition".into(),
                        ));
                    }
                    let len = self.ledger.record_size(class) as u32;
                    let dst_buf_idx = self.ram_reg_base[class] + ram_slot;
                    let user_data = ((eid as u64) << 32) | ram_slot as u64;
                    read_reqs.push(ReadReq {
                        offset,
                        len,
                        dst_buf_idx,
                        user_data,
                    });
                    self.ledger.record_prefetch_hint(layer, expert);
                }
            }
        }

        if !read_reqs.is_empty() {
            let submitted = match self.uring.submit_reads(&read_reqs) {
                Ok(n) => n,
                Err(e) => {
                    for r in read_reqs.iter().rev() {
                        let ud = r.user_data;
                        let eid = (ud >> 32) as usize;
                        let ram_slot = (ud & 0xffff_ffff) as u32;
                        self.ledger
                            .fail_nvme_read(eid / NUM_EXPERTS, eid % NUM_EXPERTS, ram_slot);
                    }
                    return Err(e);
                }
            };
            for r in read_reqs[submitted..].iter().rev() {
                let ud = r.user_data;
                let eid = (ud >> 32) as usize;
                let ram_slot = (ud & 0xffff_ffff) as u32;
                self.ledger
                    .fail_nvme_read(eid / NUM_EXPERTS, eid % NUM_EXPERTS, ram_slot);
                rep.nvme_deferred += 1;
            }
            self.pending_nvme += submitted;
            rep.nvme_submitted += submitted;
        }

        let (submitted, remaining) = self.schedule_dma_queue()?;
        rep.dma_submitted += submitted;
        rep.dma_deferred = remaining;
        Ok(rep)
    }

    /// Submit queued Ram->VRAM H2D DMA batches; returns (ops submitted, queue remaining).
    fn schedule_dma_queue(&mut self) -> Result<(usize, usize)> {
        if self.dma.is_none() {
            self.dma_queue.clear();
            return Ok((0, 0));
        }
        if self.dma_queue.is_empty() {
            return Ok((0, 0));
        }
        let work = &mut self.dma_queue;
        let ram_base_ptrs = [
            self.ram_arenas[0].as_ptr() as usize,
            self.ram_arenas[1].as_ptr() as usize,
        ];
        let dma = self.dma.as_mut().unwrap();
        let ledger = &mut self.ledger;
        let deferred = &mut self.dma_deferred;
        let mut submitted = 0usize;
        let mut blocked = [false; 2];
        let batch_ops = &mut self.batches;

        while let Some((layer, expert)) = work.pop_front() {
            if layer >= NUM_LAYERS || expert >= NUM_EXPERTS {
                continue;
            }
            let eid = expert_eid(layer, expert);
            let class = ledger.class_of_layer(layer);
            if blocked[class] {
                deferred.push_back((layer, expert));
                continue;
            }
            let ExpertState::Ram(ram_slot) = ledger.state(layer, expert) else {
                continue;
            };
            let cap = dma.bank_slots(class);
            if batch_ops[class].len() >= cap {
                let n = submit_pending(dma, ledger, class, &mut batch_ops[class],
                    |key| deferred.push_front(key))?;
                submitted += n;
                if n == 0 {
                    blocked[class] = true;
                    deferred.push_back((layer, expert));
                    continue;
                }
            }
            match ledger.alloc_vram_slot(class, Some(eid), true, false) {
                Some(vram_slot) => {
                    if ledger.begin_dma(layer, expert, vram_slot, ram_slot) {
                        let len = ledger.record_size(class);
                        let src_addr = ram_base_ptrs[class] + ram_slot as usize * len;
                        batch_ops[class].push(DmaOp {
                            dst_slot: vram_slot,
                            src_addr,
                            len,
                            tag: eid as u64,
                        });
                    } else {
                        ledger.free_vram_slot(class, vram_slot);
                        deferred.push_back((layer, expert));
                    }
                }
                None => deferred.push_back((layer, expert)),
            }
        }
        for class in 0..2 {
            submitted += submit_pending(dma, ledger, class, &mut batch_ops[class],
                |key| deferred.push_front(key))?;
        }
        std::mem::swap(work, deferred);
        Ok((submitted, self.dma_queue.len()))
    }

    pub fn poll_completions(&mut self) -> Result<CompletionReport> {
        self.poll_completions_inner(false)
    }

    fn handle_nvme_cqe(
        &mut self,
        ud: u64,
        res: i32,
        rep: &mut CompletionReport,
        ready: &mut Vec<(usize, usize)>,
    ) {
        if self.pending_nvme == 0 {
            rep.nvme_failed += 1;
            return;
        }
        self.pending_nvme -= 1;
        let ram_slot = (ud & 0xffff_ffff) as u32;
        let eid = (ud >> 32) as usize;
        if eid >= NUM_EXPERT_IDS {
            rep.nvme_failed += 1;
            return;
        }
        let layer = eid / NUM_EXPERTS;
        let expert = eid % NUM_EXPERTS;
        let class = self.ledger.class_of_layer(layer);
        let expected = self.ledger.record_size(class) as i32;
        if res == expected && self.ledger.complete_nvme_read(layer, expert, ram_slot) {
            rep.nvme_completed += 1;
            if self.dma.is_some() {
                ready.push((layer, expert));
            }
        } else {
            self.ledger.fail_nvme_read(layer, expert, ram_slot);
            rep.nvme_failed += 1;
        }
    }

    fn poll_completions_inner(&mut self, wait_one: bool) -> Result<CompletionReport> {
        let mut rep = CompletionReport::default();
        let mut ready: Vec<(usize, usize)> = Vec::new();
        let mut ud_buf = [0u64; 256];
        let mut res_buf = [0i32; 256];
        loop {
            let n = self.uring.drain_cqes(&mut ud_buf, &mut res_buf)?;
            if n > 0 {
                for i in 0..n {
                    self.handle_nvme_cqe(ud_buf[i], res_buf[i], &mut rep, &mut ready);
                }
                continue;
            }
            // `ready` is the optional store-owned DMA queue. When the engine
            // drives DMA it stays empty even after successful reads. Return
            // on actual I/O progress so those H2Ds overlap the slower CQEs.
            if wait_one && self.pending_nvme > 0 && rep.nvme_completed == 0 && rep.nvme_failed == 0 {
                let (ud, res) = self.uring.wait_cqe()?;
                self.handle_nvme_cqe(ud, res, &mut rep, &mut ready);
                continue;
            }
            break;
        }
        for (layer, expert) in ready {
            if !self.dma_queue.iter().any(|&(l, e)| l == layer && e == expert) {
                self.dma_queue.push_back((layer, expert));
            }
        }
        let (dsub, _remaining) = self.schedule_dma_queue()?;
        rep.dma_submitted += dsub;
        if let Some(dma) = &mut self.dma {
            dma.drain_completed(|ops| {
                rep.dma_batches_completed += 1;
                for op in ops {
                    let eid = op.tag as usize;
                    if eid >= NUM_EXPERT_IDS {
                        rep.dma_ops_failed += 1;
                        continue;
                    }
                    let layer = eid / NUM_EXPERTS;
                    let expert = eid % NUM_EXPERTS;
                    if self.ledger.complete_dma(layer, expert, op.dst_slot) {
                        rep.dma_ops_completed += 1;
                    } else {
                        rep.dma_ops_failed += 1;
                    }
                }
            })?;
        }
        Ok(rep)
    }

    /// Drive NVMe CQEs + CUDA events to completion.
    pub fn drain(&mut self, max_iters: usize) -> Result<CompletionReport> {
        let mut total = CompletionReport::default();
        for _ in 0..max_iters {
            let rep = self.poll_completions_inner(true)?;
            total.merge(rep);
            let counts = self.ledger.resident_counts();
            let dma_inflight = self.dma.as_ref().map_or(0, |d| d.in_flight_count());
            if counts.in_flight_nvme == 0
                && counts.in_flight_dma == 0
                && self.dma_queue.is_empty()
                && dma_inflight == 0
                && self.pending_nvme == 0
            {
                return Ok(total);
            }
            if self.pending_nvme == 0 {
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
                let rep = self.poll_completions()?;
                total.merge(rep);
                poll_backoff();
            }
        }
        Err(StoreError::Invalid("drain exceeded max_iters".into()))
    }

    /// Background maintenance step: poll completions, decay hotness, promote
    /// hot RAM experts into VRAM and demote cold VRAM experts (hysteresis +
    /// cooldown enforced by the ledger).
    pub fn maintenance_tick(&mut self) -> Result<MaintenanceReport> {
        let _ = self.poll_completions()?;
        self.ledger.step();
        let mut rep = MaintenanceReport::default();
        let plans = self.ledger.plan_promotions(64);
        let mut deferred: Vec<(usize, usize)> = Vec::new();
        if !plans.is_empty() && self.dma.is_some() {
            let ram_base_ptrs = [
                self.ram_arenas[0].as_ptr() as usize,
                self.ram_arenas[1].as_ptr() as usize,
            ];
            let dma = self.dma.as_mut().unwrap();
            let ledger = &mut self.ledger;
            let batches = &mut self.batches;
            for p in plans {
                let class = ledger.class_of_layer(p.layer);
                let len = ledger.record_size(class);
                let ram_slot = p.ram_slot;
                let src_addr = ram_base_ptrs[class] + ram_slot as usize * len;
                batches[class].push(DmaOp {
                    dst_slot: p.vram_slot,
                    src_addr,
                    len,
                    tag: expert_eid(p.layer, p.expert as usize) as u64,
                });
                let cap = dma.bank_slots(class);
                if batches[class].len() >= cap {
                    rep.dma_submitted +=
                        submit_pending(dma, ledger, class, &mut batches[class], |key| deferred.push(key))?;
                }
            }
            for class in 0..2 {
                rep.dma_submitted +=
                    submit_pending(dma, ledger, class, &mut batches[class], |key| deferred.push(key))?;
            }
            rep.promoted = rep.dma_submitted;
        }
        for entry in deferred {
            if !self.dma_queue.contains(&entry) {
                self.dma_queue.push_back(entry);
            }
        }
        let evicted = self.ledger.plan_evictions(64);
        if !evicted.is_empty() {
            rep.evictions = evicted.len();
        }
        Ok(rep)
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::path::PathBuf;
    use std::sync::Mutex;

    pub fn with_cuda<R>(f: impl FnOnce() -> R) -> R {
        static LOCK: Mutex<()> = Mutex::new(());
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        nemochonk_cuda::init().expect("cuda init");
        let dev = nemochonk_cuda::Device::get(0).expect("cuda device 0");
        let _ctx = nemochonk_cuda::Context::primary(&dev).expect("primary context");
        f()
    }

    pub fn experts_path() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("NEMOCHONK_EXPERTS_NCHK") {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Some(pb);
            }
        }
        let model = PathBuf::from(
            "/home/ilyaas/models/nemochonk-nano-siphon-5090-8d90b7b0/experts.nchk",
        );
        if model.exists() {
            return Some(model);
        }
        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../experts.nchk");
        if repo.exists() {
            return Some(repo);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{expert_eid, ExpertLedger, ExpertState, LedgerSettings};
    use std::fs::File;
    use std::os::unix::fs::FileExt;

    fn dummy_header() -> NchkHeader {
        let mut layers = Vec::with_capacity(NUM_LAYERS);
        let mut offset = NCHK_HEADER_BYTES as u64;
        for i in 0..NUM_LAYERS {
            let is_mxfp4 = i == 8 || i == 9;
            let format_w1 = if is_mxfp4 {
                ExpertFormat::Mxfp4.as_u32()
            } else {
                ExpertFormat::AbsVq4d256.as_u32()
            };
            let rs = if is_mxfp4 {
                RECORD_SIZE_MXFP4 as u32
            } else {
                RECORD_SIZE_ABSVQ as u32
            };
            let (w1w, w1s) = if is_mxfp4 {
                ExpertFormat::Mxfp4.main_w1_layout().unwrap()
            } else {
                ExpertFormat::AbsVq4d256.main_w1_layout().unwrap()
            };
            let (w2w, w2s) = ExpertFormat::AbsVq8d16.main_w2_layout().unwrap();
            layers.push(nemochonk_model::pack::LayerMeta {
                block_index: i as u32,
                raw_layer: i as u32,
                offset,
                record_size: rs,
                num_experts: 512,
                format_w1,
                format_w2: ExpertFormat::AbsVq8d16.as_u32(),
                group_shift: 8,
                w1_weight_bytes: w1w as u32,
                w1_scale_bytes: w1s as u32,
                w2_weight_bytes: w2w as u32,
                w2_scale_bytes: w2s as u32,
                w1_rows: 4096,
                w2_rows: 768,
                w1_k: 768,
                w2_k: 4096,
                subset_mask: nemochonk_model::pack::FULL_MASK,
            });
            offset += 512 * rs as u64;
        }
        NchkHeader {
            version: 1,
            flags: 0,
            num_layers: NUM_LAYERS as u32,
            num_experts: NUM_EXPERTS as u32,
            record_align: 4096,
            checkpoint_revision: [0u8; 40],
            index_sha256: [0u8; 32],
            total_size: offset,
            layers,
        }
    }

    #[test]
    fn ledger_enforces_in_flight_and_indirection_rules() {
        let header = dummy_header();
        let settings = LedgerSettings::default();
        let mut ledger =
            ExpertLedger::from_header(&header, [2, 1], [2, 1], settings).unwrap();
        assert_eq!(ledger.state(0, 3), ExpertState::NvmeOnly);

        // In-flight NVMe is not resident and has no indirection entry.
        let slot = ledger.alloc_ram_slot(0, None).unwrap();
        assert!(ledger.begin_nvme_read(0, 3, slot));
        assert_eq!(ledger.state(0, 3), ExpertState::InFlightNvme(slot));
        assert_eq!(ledger.indirection_table()[expert_eid(0, 3)], -1);
        // Completing with wrong slot must fail.
        assert!(!ledger.complete_nvme_read(0, 3, slot + 1));
        assert!(ledger.complete_nvme_read(0, 3, slot));
        assert_eq!(ledger.state(0, 3), ExpertState::Ram(slot));

        // DMA in flight does not publish VRAM residency or indirection.
        let vslot = ledger.alloc_vram_slot(0, Some(expert_eid(0, 3)), false, false).unwrap();
        assert!(ledger.begin_dma(0, 3, vslot, slot));
        assert_eq!(ledger.state(0, 3), ExpertState::InFlightDma(vslot));
        assert_eq!(ledger.indirection_table()[expert_eid(0, 3)], -1);
        assert_eq!(ledger.resident_counts().vram, 0);
        assert!(ledger.complete_dma(0, 3, vslot));
        assert_eq!(ledger.state(0, 3), ExpertState::Vram(vslot));
        assert_eq!(ledger.indirection_table()[expert_eid(0, 3)], vslot as i32);
        // Promoting frees the RAM source slot.
        assert_eq!(ledger.ram_owner_of_slot(0, slot), None);
        assert_eq!(ledger.resident_counts().ram, 0);
        assert_eq!(ledger.resident_counts().vram, 1);

        // Eviction clears indirection and returns slot to free pool.
        assert!(ledger.evict_vram_expert(0, 3));
        assert_eq!(ledger.state(0, 3), ExpertState::NvmeOnly);
        assert_eq!(ledger.indirection_table()[expert_eid(0, 3)], -1);
    }

    #[test]
    fn ledger_ram_lru_eviction_and_failure_recovery() {
        let header = dummy_header();
        let mut ledger =
            ExpertLedger::from_header(&header, [1, 1], [0, 0], LedgerSettings::default()).unwrap();
        // Only one RAM slot in class 0.
        let s0 = ledger.alloc_ram_slot(0, None).unwrap();
        assert!(ledger.begin_nvme_read(0, 1, s0));
        assert!(ledger.complete_nvme_read(0, 1, s0));
        ledger.record_access(0, 1);
        ledger.record_access(0, 1);
        // New expert evicts the colder resident (expert 1) from RAM.
        let s1 = ledger.alloc_ram_slot(0, None).unwrap();
        assert_eq!(s0, s1);
        assert_eq!(ledger.state(0, 1), ExpertState::NvmeOnly);
        assert!(ledger.begin_nvme_read(0, 2, s1));
        assert!(ledger.fail_nvme_read(0, 2, s1));
        assert_eq!(ledger.state(0, 2), ExpertState::NvmeOnly);
        assert_eq!(ledger.ram_owner_of_slot(0, s1), None);
        // Failed DMA returns expert to Ram and frees the VRAM slot.
        let s = ledger.alloc_ram_slot(0, None).unwrap();
        assert!(ledger.begin_nvme_read(0, 2, s));
        assert!(ledger.complete_nvme_read(0, 2, s));
        // vram slots class 0 is 0 => plan_promotions cannot allocate; use new ledger
        let _ = s;
    }

    #[test]
    fn ledger_hysteresis_cooldown_and_background_plans() {
        let header = dummy_header();
        let settings = LedgerSettings {
            hotness_decay: 0.95,
            promote_threshold: 0.5,
            demote_threshold: 0.2,
            cooldown_ticks: 4,
            prefetch_hint_weight: 0.25,
            cold_miss_mask_threshold: 0.0,
        };
        let mut ledger =
            ExpertLedger::from_header(&header, [1, 1], [1, 1], settings).unwrap();
        let rs = ledger.alloc_ram_slot(0, None).unwrap();
        assert!(ledger.begin_nvme_read(0, 10, rs));
        assert!(ledger.complete_nvme_read(0, 10, rs));
        for _ in 0..3 {
            ledger.record_access(0, 10);
        }
        // Before cooldown elapses no promotion.
        ledger.step();
        ledger.step();
        assert!(ledger.plan_promotions(4).is_empty());
        ledger.step();
        ledger.step();
        let plans = ledger.plan_promotions(4);
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].layer, 0);
        assert_eq!(plans[0].expert, 10);
        let vram_slot = plans[0].vram_slot;
        assert_eq!(ledger.state(0, 10), ExpertState::InFlightDma(vram_slot));
        assert!(ledger.complete_dma(0, 10, vram_slot));
        assert_eq!(ledger.state(0, 10), ExpertState::Vram(vram_slot));
        assert_eq!(ledger.indirection_table()[expert_eid(0, 10)], vram_slot as i32);

        // Cooldown blocks immediate eviction.
        assert!(ledger.plan_evictions(4).is_empty());
        // Accessing keeps it hot so it stays above demote threshold.
        ledger.record_access(0, 10);
        for _ in 0..4 {
            ledger.step();
        }
        assert!(ledger.plan_evictions(4).is_empty());
        assert_eq!(ledger.state(0, 10), ExpertState::Vram(vram_slot));

        // Decay until below demote threshold, then cooldown-elapsed eviction.
        for _ in 0..80 {
            ledger.step();
        }
        let evicted = ledger.plan_evictions(4);
        assert_eq!(evicted, vec![(0, 10)]);
        assert_eq!(ledger.state(0, 10), ExpertState::NvmeOnly);
        assert_eq!(ledger.indirection_table()[expert_eid(0, 10)], -1);
    }

    #[test]
    fn ledger_cold_miss_threshold_default_exact() {
        let header = dummy_header();
        let ledger = ExpertLedger::from_header(
            &header,
            [1, 1],
            [0, 0],
            LedgerSettings::default(),
        )
        .unwrap();
        assert_eq!(ledger.cold_miss_mask_threshold(), 0.0);
    }

    #[test]
    fn real_io_uring_random_expert_reads_byte_accurate_and_measure_gbps() {
        let Some(path) = test_support::experts_path() else {
            eprintln!("skipping: experts.nchk not found");
            return;
        };
        test_support::with_cuda(|| {
            let header = read_header(&path).expect("header");
            // Test host RLIMIT_MEMLOCK is 8 MiB: 4 x 1,818,624 B = 7.27 MB fits
            // registered fixed buffers. Production store QD=16..32 requires a
            // larger memlock limit or transparently uses the plain-read fallback.
            let wave_qd = 4usize;
            let rec = RECORD_SIZE_ABSVQ;
            let arena = cuda::PinnedBuf::alloc(rec * wave_qd).expect("pin arena");
            assert_eq!(arena.as_ptr() as usize % 4096, 0);
            let mut addrs = Vec::with_capacity(wave_qd);
            let mut lens = Vec::with_capacity(wave_qd);
            for i in 0..wave_qd {
                addrs.push(unsafe { arena.as_ptr().add(i * rec) });
                lens.push(rec);
            }
            let mut file = IoUringFile::open_direct(&path, 16).expect("open O_DIRECT");
            file.register_buffers(&addrs, &lens).expect("register buffers");
            assert!(file.is_kernel_registered());
            assert_eq!(file.registered_count(), wave_qd);
            let ref_file = File::open(&path).expect("ref file");

            // Deterministic pseudo-random expert selection across AbsVQ layers.
            let absvq_layers: Vec<usize> = header
                .layers
                .iter()
                .enumerate()
                .filter(|(_, l)| l.record_size as usize == rec)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(absvq_layers.len(), 26);
            let mut st = 0x9e3779b97f4a7c15u64;
            let mut rng = || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                st
            };
            let n_reads = 64usize;
            let mut tasks = Vec::with_capacity(n_reads);
            for _ in 0..n_reads {
                let layer = absvq_layers[rng() as usize % absvq_layers.len()];
                let expert = (rng() as usize % NUM_EXPERTS) as u32;
                let meta = &header.layers[layer];
                let offset = expert_offset(meta, expert, header.flags).expect("offset");
                tasks.push((layer, expert, offset, rec as u32));
            }

            let mut total_ns: u128 = 0;
            let mut total_bytes: u64 = 0;
            let mut wave_tasks: Vec<(usize, u32, u64, u32)> = Vec::new();
            for chunk in tasks.chunks(wave_qd) {
                wave_tasks.clear();
                let t0 = std::time::Instant::now();
                let reqs: Vec<_> = chunk
                    .iter()
                    .enumerate()
                    .map(|(slot, &(layer, expert, offset, len))| {
                        wave_tasks.push((layer, expert, offset, len));
                        (offset, len, slot as u32)
                    })
                    .collect();
                let submitted = file.submit_reads_simple(&reqs).expect("submit");
                assert_eq!(submitted, reqs.len());
                for _ in 0..reqs.len() {
                    let (_ud, res) = file.wait_cqe().expect("wait cqe");
                    assert_eq!(res as usize, rec, "io_uring read result");
                }
                total_ns += t0.elapsed().as_nanos();
                // Byte accuracy against buffered pread reference (outside timed region).
                for (slot, &(layer, _expert, offset, len)) in wave_tasks.iter().enumerate() {
                    let mut refbuf = vec![0u8; len as usize];
                    ref_file
                        .read_exact_at(&mut refbuf, offset)
                        .expect("pread ref");
                    let got = &arena.as_slice()[slot * rec..slot * rec + len as usize];
                    assert_eq!(got.len(), refbuf.len());
                    assert!(
                        got == refbuf.as_slice(),
                        "byte mismatch layer {layer} offset {offset}"
                    );
                    total_bytes += len as u64;
                }
            }
            let secs = total_ns as f64 / 1e9;
            let gbps = total_bytes as f64 / secs / 1e9;
            eprintln!(
                "real O_DIRECT io_uring fixed-buffer random expert reads: {} bytes in {:.4} s = {:.2} GB/s (in-flight QD={}, ring entries=16)",
                total_bytes, secs, gbps, wave_qd
            );
            assert!(gbps > 0.05, "implausibly slow io_uring: {gbps:.3} GB/s");
        });
    }

    #[test]
    fn io_uring_plain_pinned_fallback_exceeds_memlock() {
        let Some(path) = test_support::experts_path() else {
            eprintln!("skipping: experts.nchk not found");
            return;
        };
        test_support::with_cuda(|| {
            let header = read_header(&path).unwrap();
            let rec = RECORD_SIZE_ABSVQ;
            let slots = 8usize; // 14.55 MB > 8 MiB RLIMIT_MEMLOCK -> fallback path here
            let arena = cuda::PinnedBuf::alloc(rec * slots).unwrap();
            let mut addrs = Vec::with_capacity(slots);
            for i in 0..slots {
                addrs.push(unsafe { arena.as_ptr().add(i * rec) });
            }
            let lens = vec![rec; slots];
            let mut file = IoUringFile::open_direct(&path, 16).unwrap();
            let fixed = file.register_buffers_or_fallback(&addrs, &lens).unwrap();
            eprintln!("large registration fixed_buffers={fixed}");
            let meta = &header.layers[0];
            let mut reqs = Vec::new();
            let mut expect = Vec::new();
            for (i, expert) in [4u32, 17, 99, 400].iter().enumerate() {
                let off = expert_offset(meta, *expert, header.flags).unwrap();
                reqs.push((off, rec as u32, i as u32));
                expect.push((off, expert));
            }
            assert_eq!(file.submit_reads_simple(&reqs).unwrap(), reqs.len());
            for _ in 0..reqs.len() {
                let (_ud, res) = file.wait_cqe().unwrap();
                assert_eq!(res as usize, rec);
            }
            let ref_file = File::open(&path).unwrap();
            for (slot, &(off, _expert)) in expect.iter().enumerate() {
                let mut refbuf = vec![0u8; rec];
                ref_file.read_exact_at(&mut refbuf, off).unwrap();
                assert_eq!(&arena.as_slice()[slot * rec..(slot + 1) * rec], refbuf.as_slice());
            }
        });
    }

    #[test]
    fn real_io_uring_qd16_random_expert_reads_measure_gbps() {
        let Some(path) = test_support::experts_path() else {
            eprintln!("skipping: experts.nchk not found");
            return;
        };
        test_support::with_cuda(|| {
            let header = read_header(&path).expect("header");
            let qd = 16usize;
            let rec = RECORD_SIZE_ABSVQ;
            let arena = cuda::PinnedBuf::alloc(rec * qd).expect("pin arena");
            let mut addrs = Vec::with_capacity(qd);
            for i in 0..qd {
                addrs.push(unsafe { arena.as_ptr().add(i * rec) });
            }
            let lens = vec![rec; qd];
            let mut file = IoUringFile::open_direct(&path, 32).expect("open O_DIRECT");
            let fixed = file
                .register_buffers_or_fallback(&addrs, &lens)
                .expect("register buffers");
            let absvq_layers: Vec<usize> = header
                .layers
                .iter()
                .enumerate()
                .filter(|(_, l)| l.record_size as usize == rec)
                .map(|(i, _)| i)
                .collect();
            let mut st = 0x243f6a8885a308d3u64;
            let mut rng = || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                st
            };
            let n_reads = 64usize;
            let mut tasks = Vec::with_capacity(n_reads);
            for _ in 0..n_reads {
                let layer = absvq_layers[rng() as usize % absvq_layers.len()];
                let expert = (rng() as usize % NUM_EXPERTS) as u32;
                let meta = &header.layers[layer];
                let offset = expert_offset(meta, expert, header.flags).expect("offset");
                tasks.push((layer, offset, rec as u32));
            }
            let ref_file = File::open(&path).expect("ref file");
            let mut total_ns: u128 = 0;
            let mut total_bytes: u64 = 0;
            let mut wave: Vec<(usize, u64, u32)> = Vec::with_capacity(qd);
            for chunk in tasks.chunks(qd) {
                wave.clear();
                let t0 = std::time::Instant::now();
                let reqs: Vec<_> = chunk
                    .iter()
                    .enumerate()
                    .map(|(slot, &(layer, offset, len))| {
                        wave.push((layer, offset, len));
                        (offset, len, slot as u32)
                    })
                    .collect();
                assert_eq!(file.submit_reads_simple(&reqs).unwrap(), reqs.len());
                for _ in 0..reqs.len() {
                    let (_ud, res) = file.wait_cqe().unwrap();
                    assert_eq!(res as usize, rec);
                }
                total_ns += t0.elapsed().as_nanos();
                for (slot, &(layer, offset, len)) in wave.iter().enumerate() {
                    let mut refbuf = vec![0u8; len as usize];
                    ref_file.read_exact_at(&mut refbuf, offset).unwrap();
                    let got = &arena.as_slice()[slot * rec..slot * rec + len as usize];
                    assert_eq!(got, refbuf.as_slice(), "byte mismatch layer {layer}");
                    total_bytes += len as u64;
                }
            }
            let secs = total_ns as f64 / 1e9;
            let gbps = total_bytes as f64 / secs / 1e9;
            eprintln!(
                "real O_DIRECT io_uring random expert reads (QD={qd}, fixed_buffers={fixed}): {} bytes in {:.4} s = {:.2} GB/s",
                total_bytes, secs, gbps
            );
            assert!(gbps > 0.05);
        });
    }

    #[test]
    fn store_large_ram_fallback_prefetch_byte_accurate() {
        let Some(path) = test_support::experts_path() else {
            eprintln!("skipping: experts.nchk not found");
            return;
        };
        test_support::with_cuda(|| {
            let ram_slots = [4u32, 2u32];
            let ram_budget = 4 * RECORD_SIZE_ABSVQ as u64 + 2 * RECORD_SIZE_MXFP4 as u64;
            let cfg = StoreConfig::new(&path)
                .with_budgets(ram_budget, 0)
                .with_slots(ram_slots, [0, 0])
                .with_io_queue_depth(16);
            let mut store = ExpertStore::open(cfg).unwrap();
            eprintln!("store fixed_buffers={}", store.uses_fixed_buffers());
            store.submit_prefetch(0, &[1, 2, 3, 4]).unwrap();
            store.drain(10_000).unwrap();
            for e in [1usize, 2, 3, 4] {
                match store.state(0, e) {
                    ExpertState::Ram(slot) => {
                        let refbuf = read_expert_reference(&path, 0, e as u32);
                        assert_eq!(
                            store.ram_slot_slice(CLASS_ABSVQ, slot).unwrap(),
                            refbuf.as_slice()
                        );
                    }
                    other => panic!("expert {e} not Ram: {other:?}"),
                }
            }
            store.submit_prefetch(8, &[5, 6]).unwrap();
            store.drain(10_000).unwrap();
            for e in [5usize, 6] {
                match store.state(8, e) {
                    ExpertState::Ram(slot) => {
                        let refbuf = read_expert_reference(&path, 8, e as u32);
                        assert_eq!(
                            store.ram_slot_slice(CLASS_MXFP4, slot).unwrap(),
                            refbuf.as_slice()
                        );
                    }
                    other => panic!("layer8 expert {e} not Ram: {other:?}"),
                }
            }
        });
    }

    #[test]
    fn io_uring_peek_and_wait_cqe_and_alignment_errors() {
        let Some(path) = test_support::experts_path() else {
            eprintln!("skipping: experts.nchk not found");
            return;
        };
        test_support::with_cuda(|| {
            let header = read_header(&path).unwrap();
            let rec = header.layers[0].record_size as usize;
            let buf = cuda::PinnedBuf::alloc(rec * 4).unwrap();
            let mut file = IoUringFile::open_direct(&path, 8).unwrap();
            // Misaligned pointer rejected before touching the kernel.
            let bad_addr = unsafe { buf.as_ptr().add(1) };
            assert!(file
                .register_buffers(&[bad_addr], &[rec])
                .is_err());
            let addrs: Vec<_> = (0..4)
                .map(|i| unsafe { buf.as_ptr().add(i * rec) })
                .collect();
            let lens = vec![rec; 4];
            file.register_buffers(&addrs, &lens).unwrap();
            // Unaligned offset rejected.
            assert!(file.submit_reads_simple(&[(123, rec as u32, 0)]).is_err());
            let meta = &header.layers[0];
            let offs: Vec<u64> = (0..4)
                .map(|e| expert_offset(meta, e, header.flags).unwrap())
                .collect();
            let reqs: Vec<_> = offs
                .iter()
                .enumerate()
                .map(|(i, &o)| (o, rec as u32, i as u32))
                .collect();
            assert_eq!(file.submit_reads_simple(&reqs).unwrap(), 4);
            let (_ud, res) = file.wait_cqe().unwrap();
            assert_eq!(res as usize, rec);
            let mut got = 0;
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while got < 3 && std::time::Instant::now() < deadline {
                if let Some((_ud, res)) = file.peek_cqe().unwrap() {
                    assert_eq!(res as usize, rec);
                    got += 1;
                } else {
                    std::thread::sleep(Duration::from_micros(50));
                }
            }
            assert_eq!(got, 3);
            assert!(file.peek_cqe().unwrap().is_none());
        });
    }

    #[test]
    fn io_uring_batch_drain_cqes_and_fixed_file() {
        let Some(path) = test_support::experts_path() else {
            eprintln!("skipping: experts.nchk not found");
            return;
        };
        test_support::with_cuda(|| {
            let header = read_header(&path).unwrap();
            let rec = header.layers[0].record_size as usize;
            let buf = cuda::PinnedBuf::alloc(rec * 4).unwrap();
            let mut file = IoUringFile::open_direct(&path, 8).unwrap();
            let file_registered = file.is_file_registered();
            eprintln!("io_uring fixed_file_registered={file_registered}");
            let addrs: Vec<_> = (0..4)
                .map(|i| unsafe { buf.as_ptr().add(i * rec) })
                .collect();
            let lens = vec![rec; 4];
            file.register_buffers(&addrs, &lens).unwrap();
            let meta = &header.layers[0];
            let reqs: Vec<_> = (0..4u32)
                .map(|e| (expert_offset(meta, e, header.flags).unwrap(), rec as u32, e))
                .collect();
            assert_eq!(file.submit_reads_simple(&reqs).unwrap(), 4);
            let mut uds = [0u64; 8];
            let mut ress = [0i32; 8];
            let mut total = 0usize;
            let mut non_empty_calls = 0usize;
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while total < 4 && std::time::Instant::now() < deadline {
                let n = file.drain_cqes(&mut uds, &mut ress).unwrap();
                if n > 0 {
                    non_empty_calls += 1;
                    for i in 0..n {
                        assert_eq!(ress[i] as usize, rec);
                    }
                    total += n;
                } else {
                    std::thread::sleep(Duration::from_micros(50));
                }
            }
            assert_eq!(total, 4, "batch CQE drain missed completions");
            assert!(non_empty_calls >= 1);
            assert_eq!(
                file.drain_cqes(&mut uds, &mut ress).unwrap(),
                0,
                "CQ must be empty after draining all completions"
            );
        });
    }

    fn tiny_store_config(path: &Path, vram_slots: Option<[u32; 2]>) -> StoreConfig {
        let [r0, r1] = [RECORD_SIZE_ABSVQ as u64, RECORD_SIZE_MXFP4 as u64];
        let ram_slots = [2u32, 2u32];
        let ram_budget = 2 * r0 + 2 * r1;
        let (vram_budget, vslots) = match vram_slots {
            Some(slots) => {
                let bytes = slots[0] as u64 * r0 + slots[1] as u64 * r1 + INDIRECTION_BYTES as u64;
                (bytes, slots)
            }
            None => (0u64, [0u32, 0]),
        };
        let mut cfg = StoreConfig::new(path)
            .with_budgets(ram_budget, vram_budget)
            .with_slots(ram_slots, vslots)
            .with_bank_slots(2)
            .with_io_queue_depth(16);
        cfg.ledger = LedgerSettings {
            cooldown_ticks: 0,
            ..LedgerSettings::default()
        };
        cfg
    }

    fn read_expert_reference(path: &Path, layer: usize, expert: u32) -> Vec<u8> {
        let header = read_header(path).unwrap();
        let meta = &header.layers[layer];
        let off = expert_offset(meta, expert, header.flags).unwrap();
        let len = meta.record_size as usize;
        let mut buf = vec![0u8; len];
        let f = File::open(path).unwrap();
        f.read_exact_at(&mut buf, off).unwrap();
        buf
    }

    #[test]
    fn store_real_file_prefetch_states_byte_accuracy_and_masking() {
        let Some(path) = test_support::experts_path() else {
            eprintln!("skipping: experts.nchk not found");
            return;
        };
        test_support::with_cuda(|| {
            let cfg = tiny_store_config(&path, None);
            let mut store = ExpertStore::open(cfg).unwrap();
            let rep = store
                .submit_prefetch(0, &[5, 7, 5, 509])
                .expect("prefetch");
            // Two RAM slots per class: 3rd unique expert is deferred until a
            // slot frees; the duplicate 5 is deduped as in-flight.
            assert_eq!(rep.nvme_submitted, 2);
            assert_eq!(rep.skipped_inflight, 1);
            assert_eq!(rep.nvme_deferred, 1);
            assert_eq!(store.pending_nvme(), 2);
            // Host must not publish residency before CQEs land.
            assert!(matches!(store.state(0, 5), ExpertState::InFlightNvme(_)));
            let done = store.drain(10_000).expect("drain");
            assert_eq!(done.nvme_completed, 2);
            assert_eq!(done.nvme_failed, 0);
            store.drain(10_000).unwrap();
            // Re-prefetching resident experts dedupes them.
            let rep2 = store.submit_prefetch(0, &[5, 7]).unwrap();
            assert_eq!(rep2.nvme_submitted, 0);
            assert_eq!(rep2.skipped_resident, 2);
            // With 2 RAM slots, reading 509 must evict the coldest resident
            // (expert 5, lower eid tie-break) into NvmeOnly.
            let rep_more = store.submit_prefetch(0, &[509]).unwrap();
            assert_eq!(rep_more.nvme_submitted, 1);
            store.drain(10_000).unwrap();
            assert_eq!(store.state(0, 5), ExpertState::NvmeOnly);
            for e in [7usize, 509] {
                match store.state(0, e) {
                    ExpertState::Ram(slot) => {
                        let refbuf = read_expert_reference(&path, 0, e as u32);
                        let got = store.ram_slot_slice(CLASS_ABSVQ, slot).unwrap();
                        assert_eq!(got, refbuf.as_slice(), "class0 expert {e}");
                    }
                    other => panic!("expert {e} not Ram: {other:?}"),
                }
            }

            // MXFP4 slab class (layer index 8 = block 13): exact byte accuracy.
            let rep3 = store.submit_prefetch(8, &[3]).unwrap();
            assert_eq!(rep3.nvme_submitted, 1);
            store.drain(10_000).unwrap();
            match store.state(8, 3) {
                ExpertState::Ram(slot) => {
                    let refbuf = read_expert_reference(&path, 8, 3);
                    let got = store.ram_slot_slice(CLASS_MXFP4, slot).unwrap();
                    assert_eq!(got, refbuf.as_slice(), "class1 expert 3");
                }
                other => panic!("layer 8 expert 3 not Ram: {other:?}"),
            }
        });
    }

    #[test]
    fn wait_without_store_dma_publishes_each_completed_read() {
        let Some(path) = test_support::experts_path() else { return };
        test_support::with_cuda(|| {
            let mut store = ExpertStore::open(tiny_store_config(&path, None)).unwrap();
            let ids = [13, 42];
            store.submit_prefetch(0, &ids).unwrap();
            let mut published = 0;
            while published < ids.len() {
                let report = store.wait_completions().unwrap();
                assert_eq!(report.nvme_failed, 0);
                assert!(report.nvme_completed > 0);
                assert_eq!(report.dma_submitted, 0);
                published += report.nvme_completed;
                assert_eq!(store.pending_nvme(), ids.len() - published);
                let ready = ids.iter().filter(|&&e| matches!(store.state(0, e as usize), ExpertState::Ram(_)));
                assert_eq!(ready.count(), published);
            }
        });
    }

    #[test]
    fn store_cold_miss_mask_threshold_masks_low_weight_reads() {
        let Some(path) = test_support::experts_path() else {
            eprintln!("skipping: experts.nchk not found");
            return;
        };
        test_support::with_cuda(|| {
            let mut cfg = tiny_store_config(&path, None);
            cfg.ledger.cold_miss_mask_threshold = 0.25;
            let mut store = ExpertStore::open(cfg).unwrap();
            let rep = store
                .submit_prefetch_weighted(1, &[(10, 0.1), (11, 0.5), (12, 0.25)])
                .unwrap();
            assert_eq!(rep.skipped_masked, 1);
            assert_eq!(rep.nvme_submitted, 2);
            store.drain(10_000).unwrap();
            assert_eq!(store.state(1, 10), ExpertState::NvmeOnly);
            assert!(matches!(store.state(1, 11), ExpertState::Ram(_)));
            assert!(matches!(store.state(1, 12), ExpertState::Ram(_)));
        });
    }

    #[test]
    fn device_indirection_is_lazy_until_explicit_read() {
        let Some(path) = test_support::experts_path() else { return };
        test_support::with_cuda(|| {
            let mut store = ExpertStore::open(tiny_store_config(&path, Some([4, 4]))).unwrap();
            let initial = store.ledger().indirection_device_bytes();
            store.submit_prefetch(0, &[0, 0]).unwrap();
            store.drain(10_000).unwrap();
            let mut actual = vec![0; INDIRECTION_BYTES];
            store.indirection_dev.as_ref().unwrap().copy_to_host(&mut actual).unwrap();
            assert!(actual == initial);
            assert_ne!(store.indirection_table()[0], -1);
            store.copy_indirection_from_device(&mut actual).unwrap();
            assert!(actual == store.ledger().indirection_device_bytes());
        });
    }

    #[test]
    fn store_tiny_vram_dma_indirection_and_eviction() {
        let Some(path) = test_support::experts_path() else {
            eprintln!("skipping: experts.nchk not found");
            return;
        };
        test_support::with_cuda(|| {
            // Tiny VRAM: [4,4] slots = ~16.4 MB + 57 KB table (<64 MB).
            let cfg = tiny_store_config(&path, Some([4, 4]));
            let mut store = ExpertStore::open(cfg).unwrap();
            store.flush_indirection().unwrap();
            let ptr_before = store.indirection_device_ptr().expect("indirection device ptr");
            let rep = store.submit_prefetch(0, &[0, 1]).unwrap();
            assert_eq!(rep.nvme_submitted, 2);
            let done = store.drain(10_000).unwrap();
            assert_eq!(done.nvme_completed, 2);
            assert_eq!(done.dma_ops_completed, 2);
            for e in [0usize, 1] {
                match store.state(0, e) {
                    ExpertState::Vram(slot) => {
                        assert_eq!(store.indirection_table()[expert_eid(0, e)], slot as i32);
                        let refbuf = read_expert_reference(&path, 0, e as u32);
                        let mut got = vec![0u8; refbuf.len()];
                        store
                            .vram_slot_copy_out(CLASS_ABSVQ, slot, &mut got)
                            .unwrap();
                        assert_eq!(got, refbuf, "VRAM bytes expert {e}");
                    }
                    other => panic!("expert {e} not Vram: {other:?}"),
                }
            }
            // Device indirection table matches host mirror; pointer stays fixed.
            let mut dev_table = vec![0u8; INDIRECTION_BYTES];
            store.copy_indirection_from_device(&mut dev_table).unwrap();
            assert_eq!(dev_table, store.ledger().indirection_device_bytes());
            store.flush_indirection().unwrap();
            assert_eq!(store.indirection_device_ptr().unwrap(), ptr_before);
            // Re-prefetch a resident VRAM expert is deduped, pointer still fixed.
            let rep2 = store.submit_prefetch(0, &[0]).unwrap();
            assert_eq!(rep2.skipped_resident, 1);
            assert_eq!(rep2.nvme_submitted, 0);
            store.drain(10_000).unwrap();
            store.flush_indirection().unwrap();
            assert_eq!(store.indirection_device_ptr().unwrap(), ptr_before);

            // MXFP4 class prefetch into VRAM.
            store.submit_prefetch(8, &[0, 1]).unwrap();
            let done = store.drain(10_000).unwrap();
            assert_eq!(done.dma_ops_completed, 2);
            for e in [0usize, 1] {
                match store.state(8, e) {
                    ExpertState::Vram(slot) => {
                        let refbuf = read_expert_reference(&path, 8, e as u32);
                        let mut got = vec![0u8; refbuf.len()];
                        store
                            .vram_slot_copy_out(CLASS_MXFP4, slot, &mut got)
                            .unwrap();
                        assert_eq!(got, refbuf, "MXFP4 VRAM expert {e}");
                    }
                    other => panic!("layer8 expert {e} not Vram: {other:?}"),
                }
            }

            // More class-0 experts than VRAM slots forces eviction; indirection
            // table is updated and old entries become -1.
            for batch in [&[2u32, 3][..], &[4, 5][..]] {
                let rep = store.submit_prefetch(0, batch).unwrap();
                assert_eq!(rep.nvme_submitted, batch.len());
                store.drain(10_000).unwrap();
            }
            let counts = store.resident_counts();
            assert!(counts.vram <= 8);
            let mut vram_seen = 0;
            for e in 0..6usize {
                match store.state(0, e) {
                    ExpertState::Vram(slot) => {
                        vram_seen += 1;
                        assert_eq!(store.indirection_table()[expert_eid(0, e)], slot as i32);
                    }
                    _ => assert_eq!(store.indirection_table()[expert_eid(0, e)], -1),
                }
            }
            assert!(vram_seen >= 4);
            store.flush_indirection().unwrap();
            assert_eq!(store.indirection_device_ptr().unwrap(), ptr_before);
        });
    }

    #[test]
    fn store_maintenance_evicts_cold_keeps_hot() {
        let Some(path) = test_support::experts_path() else {
            eprintln!("skipping: experts.nchk not found");
            return;
        };
        test_support::with_cuda(|| {
            let mut cfg = tiny_store_config(&path, Some([4, 4]));
            cfg.ledger = LedgerSettings {
                hotness_decay: 0.5,
                promote_threshold: 0.5,
                demote_threshold: 0.2,
                cooldown_ticks: 1,
                prefetch_hint_weight: 0.1,
                cold_miss_mask_threshold: 0.0,
            };
            let mut store = ExpertStore::open(cfg).unwrap();
            store.submit_prefetch(0, &[0, 1]).unwrap();
            store.drain(10_000).unwrap();
            assert!(matches!(store.state(0, 0), ExpertState::Vram(_)));
            assert!(matches!(store.state(0, 1), ExpertState::Vram(_)));
            // Make expert 0 hot; expert 1 stays cold (prefetch hint 0.1).
            store.record_access(0, &[0, 0, 0, 0]);
            let rep = store.maintenance_tick().unwrap();
            assert_eq!(rep.evictions, 1);
            assert!(matches!(store.state(0, 0), ExpertState::Vram(_)));
            assert_eq!(store.state(0, 1), ExpertState::NvmeOnly);
            assert_eq!(store.indirection_table()[expert_eid(0, 1)], -1);
        });
    }

    #[test]
    fn seed_ema_protects_prewarmed_slots_from_cold_eviction() {
        let mut ledger = ExpertLedger::new(
            [0u8; NUM_LAYERS],
            [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4],
            [2, 2],
            [2, 2],
            LedgerSettings::default(),
        );
        for e in 0..2usize {
            let slot = ledger.alloc_ram_slot(0, None).unwrap();
            assert!(ledger.begin_nvme_read(0, e, slot));
            assert!(ledger.complete_nvme_read(0, e, slot));
        }
        // Prewarmed expert 0 has positive seeded EMA; cold expert 1 has 0.
        ledger.seed_ema(0, 0, 3.0);
        ledger.seed_ema(0, 1, 0.0);
        assert_eq!(ledger.ema_score(0, 0), 3.0);
        assert_eq!(ledger.ema_score(0, 1), 0.0);
        // Allocating a third slot must evict expert 1 (0 EMA), never expert 0.
        let _slot = ledger.alloc_ram_slot(0, None).unwrap();
        assert!(matches!(ledger.state(0, 0), ExpertState::Ram(_)));
        assert_eq!(ledger.state(0, 1), ExpertState::NvmeOnly);
        // Frequency-weighted access bumps by token count, not flat +1.
        ledger.record_access_weighted(0, 0, 2.5);
        assert!((ledger.ema_score(0, 0) - 5.5).abs() < 1e-6);
    }

    #[test]
    fn prefill_swaps_scan_role_without_moving_or_unpinning_data() {
        for tail in [false, true] {
            let mut ledger = ExpertLedger::new(
                [0; NUM_LAYERS], [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4],
                [2, 0], [0; 2], LedgerSettings::default(),
            );
            let fetch = |l: &mut ExpertLedger, expert| {
                let slot = l.alloc_stream_slot(0).unwrap();
                assert!(l.begin_nvme_read(0, expert, slot));
                assert!(l.complete_nvme_read(0, expert, slot));
                slot
            };
            let old = fetch(&mut ledger, 0);
            ledger.reserve_streaming(0, if tail { &[(0, 0)] } else { &[] });
            let new = fetch(&mut ledger, 1);
            assert!(ledger.pin_ram_slot(0, old));
            ledger.promote_scan(0, 1, 0);
            assert!(!ledger.is_prefill_resident(0, 1));
            assert!(ledger.unpin_ram_slot(0, old));
            assert!(ledger.pin_ram_slot(0, new));
            ledger.promote_scan(0, 1, 0);
            assert!(ledger.is_prefill_resident(0, 1));
            assert!(ledger.is_ram_slot_pinned(0, new));
            assert_eq!(ledger.state(0, 0), ExpertState::Ram(old));
            assert_eq!(ledger.state(0, 1), ExpertState::Ram(new));
            assert_eq!(fetch(&mut ledger, 2), old);
            assert!(ledger.unpin_ram_slot(0, new));
            assert_eq!(fetch(&mut ledger, 3), old);
        }
    }

    #[test]
    fn decode_reclaims_mirrors_and_skips_pinned_windows() {
        let mut l = ExpertLedger::new(
            [0; NUM_LAYERS], [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4],
            [257, 0], [0; 2], LedgerSettings::default(),
        );
        l.reserve_streaming(0, &[]);
        for e in 0..257 {
            let s = l.alloc_stream_slot(0).unwrap();
            assert!(l.begin_nvme_read(0, e, s));
            assert!(l.complete_nvme_read(0, e, s));
            l.seed_ema(0, e, 1.0);
        }
        l.set_decoding(true);
        l.record_decode(0, &[7, 7, 8, 8, 9], |e| e == 8);
        let decay = LedgerSettings::default().hotness_decay;
        assert_eq!(l.ema_score(0, 7), decay + 2.);
        assert_eq!(l.ema_score(0, 8), 0.);
        assert_eq!(l.ema_score(0, 9), decay + 1.);
        assert_eq!(l.ema_score(0, 10), decay);
        let s = l.alloc_stream_slot(0).unwrap();
        assert_eq!(l.state(0, 8), ExpertState::NvmeOnly);
        assert!(l.begin_nvme_read(0, 300, s)); // in flight
        for i in 0..257 {
            if i != s { assert!(l.pin_ram_slot(0, i)); }
        }
        assert_eq!(l.alloc_stream_slot(0), None);
        let ExpertState::Ram(slot) = l.state(0, 7) else { panic!() };
        assert!(l.unpin_ram_slot(0, slot));
        assert_eq!(l.alloc_stream_slot(0), Some(slot));
        assert!(l.complete_nvme_read(0, 300, s));
    }

    #[test]
    fn streaming_scans_preserve_26_layers_and_promote_repeat_decode_hits() {
        const HOT: usize = 200;
        let mut ledger = ExpertLedger::new(
            [0; NUM_LAYERS], [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4],
            [(26 * HOT + 80) as u32, 0], [0; 2], LedgerSettings::default(),
        );
        let fetch = |l: &mut ExpertLedger, layer, expert| {
            let slot = l.alloc_stream_slot(0).unwrap();
            assert!(l.begin_nvme_read(layer, expert, slot));
            assert!(l.complete_nvme_read(layer, expert, slot));
        };
        for layer in 0..26 {
            for e in 0..HOT {
                fetch(&mut ledger, layer, e);
            }
        }
        ledger.reserve_streaming(0, &[(0, HOT - 1)]);
        for _ in 0..3 {
            for layer in 0..26 {
                for e in 0..HOT {
                    assert!(matches!(ledger.state(layer, e), ExpertState::Ram(_)));
                }
                for e in HOT..512 {
                    if ledger.state(layer, e) == ExpertState::NvmeOnly {
                        fetch(&mut ledger, layer, e);
                    }
                }
            }
        }
        ledger.set_decoding(true);
        ledger.note_decode(25, 511);
        assert!(matches!(ledger.state(0, 0), ExpertState::Ram(_)));
        ledger.note_decode(25, 511);
        for e in HOT..512 {
            fetch(&mut ledger, 0, e);
        }
        assert!(matches!(ledger.state(25, 511), ExpertState::Ram(_)));
        assert_eq!(ledger.state(0, HOT - 1), ExpertState::NvmeOnly);
        ledger.set_decoding(false);
        for e in HOT..512 {
            fetch(&mut ledger, 1, e);
        }
        assert!(matches!(ledger.state(25, 511), ExpertState::Ram(_)));
    }

    #[test]
    fn prefix_protects_future_routes_and_yields_to_normal_scan() {
        let mut l = ExpertLedger::new(
            [0; NUM_LAYERS], [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4],
            [5, 0], [0; 2], LedgerSettings::default(),
        );
        let publish = |l: &mut ExpertLedger, layer, e, slot| {
            assert!(l.begin_nvme_read(layer, e, slot));
            assert!(l.complete_nvme_read(layer, e, slot));
        };
        for (layer, e) in [(2, 11), (3, 13), (1, 17)] {
            let slot = l.alloc_stream_slot(0).unwrap();
            publish(&mut l, layer, e, slot);
        }
        l.reserve_streaming(0, &[(2, 11), (3, 13), (1, 17)]);
        let ExpertState::Ram(pinned) = l.state(3, 13) else { panic!() };
        assert!(l.pin_ram_slot(0, pinned));
        let a = l.alloc_prefix_slot(2, 0).unwrap();
        let b = l.alloc_prefix_slot(2, 0).unwrap();
        assert!(l.begin_nvme_read(2, 20, a));
        publish(&mut l, 2, 21, b);
        assert_eq!(l.alloc_prefix_slot(2, 0), None);
        let c = l.alloc_prefix_slot(2, 3).unwrap();
        assert_eq!(l.state(1, 17), ExpertState::NvmeOnly);
        assert!(l.complete_nvme_read(2, 20, a));
        publish(&mut l, 2, 22, c);
        assert_eq!(l.alloc_prefix_slot(2, 3), None);
        for e in [11, 20, 21, 22] {
            assert!(matches!(l.state(2, e), ExpertState::Ram(_)));
        }
        assert!(l.is_ram_slot_pinned(0, pinned));
        assert!(l.unpin_ram_slot(0, pinned));
        assert!([a, b].contains(&l.alloc_stream_slot(0).unwrap()));
        l.set_decoding(true);
        assert_eq!(l.alloc_prefix_slot(2, 3), None);
    }

    #[test]
    fn busy_streaming_ring_defers_and_reuses_failed_reads_without_evicting_residents() {
        let mut ledger = ExpertLedger::new(
            [1; NUM_LAYERS], [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4],
            [0, 3], [0; 2], LedgerSettings::default(),
        );
        let resident = ledger.alloc_stream_slot(1).unwrap();
        assert!(ledger.begin_nvme_read(0, 0, resident));
        assert!(ledger.complete_nvme_read(0, 0, resident));
        ledger.reserve_streaming(1, &[]);
        let pinned = ledger.alloc_stream_slot(1).unwrap();
        assert!(ledger.begin_nvme_read(1, 1, pinned));
        assert!(ledger.complete_nvme_read(1, 1, pinned));
        assert!(ledger.pin_ram_slot(1, pinned));
        let pending = ledger.alloc_stream_slot(1).unwrap();
        assert!(ledger.begin_nvme_read(1, 2, pending));
        assert_eq!(ledger.alloc_stream_slot(1), None);
        assert!(ledger.fail_nvme_read(1, 2, pending));
        assert_eq!(ledger.alloc_stream_slot(1), Some(pending));
        assert!(ledger.begin_nvme_read(1, 3, pending));
        assert!(ledger.unpin_ram_slot(1, pinned));
        assert_eq!(ledger.alloc_stream_slot(1), Some(pinned));
        assert_eq!(ledger.state(1, 1), ExpertState::NvmeOnly);
        assert_eq!(ledger.state(0, 0), ExpertState::Ram(resident));
    }

    #[test]
    fn class1_pin_budget_312_slots_never_deadlocks_with_512_experts() {
        // Class-1 MXFP4 RAM tier at --ram-gb 7.5 has ~312 slots for 512
        // experts per layer. With a 48-slot reserve the pin budget is 264;
        // fetching all remaining 200 experts in 16-wide waves must always
        // find an allocatable slot and never deadlock.
        let ram_slots = 312usize;
        let mut ledger = ExpertLedger::new(
            [1u8; NUM_LAYERS],
            [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4],
            [8, ram_slots as u32],
            [2, 2],
            LedgerSettings::default(),
        );
        for e in 0..ram_slots {
            let slot = ledger.alloc_ram_slot(1, None).unwrap();
            assert!(ledger.begin_nvme_read(0, e, slot));
            assert!(ledger.complete_nvme_read(0, e, slot));
        }
        let pin_budget = ram_slots - 48;
        assert_eq!(pin_budget, 264);
        let mut pinned: Vec<u32> = Vec::new();
        let mut fetched = 0usize;
        for wave_start in (ram_slots..NUM_EXPERTS).step_by(16) {
            let end = (wave_start + 16).min(NUM_EXPERTS);
            let mut wave_slots = Vec::new();
            for e in wave_start..end {
                let unpinned_avail = ram_slots - pinned.len();
                assert!(
                    unpinned_avail >= 48,
                    "reserve violated before expert {e}: pinned={}",
                    pinned.len()
                );
                let slot = ledger
                    .alloc_ram_slot(1, None)
                    .expect("NVMe slot allocation must not fail/deadlock");
                assert!(ledger.begin_nvme_read(0, e, slot));
                assert!(ledger.complete_nvme_read(0, e, slot));
                assert!(ledger.pin_ram_slot(1, slot));
                pinned.push(slot);
                wave_slots.push(slot);
                assert!(pinned.len() <= pin_budget);
                assert!(matches!(ledger.state(0, e), ExpertState::Ram(_)));
            }
            fetched += wave_slots.len();
            // DMA done for this wave releases its pins.
            for slot in wave_slots {
                assert!(ledger.unpin_ram_slot(1, slot));
                if let Some(pos) = pinned.iter().position(|&s| s == slot) {
                    pinned.swap_remove(pos);
                }
            }
        }
        assert_eq!(fetched, NUM_EXPERTS - ram_slots);
        assert!(pinned.is_empty());
    }

    #[test]
    fn ledger_release_ram_expert_frees_slot_for_reuse_and_accounts() {
        let header = dummy_header();
        let mut ledger =
            ExpertLedger::from_header(&header, [2, 1], [0, 0], LedgerSettings::default()).unwrap();
        // Fill both class-0 slots.
        for e in 0..2usize {
            let s = ledger.alloc_ram_slot(0, None).unwrap();
            assert!(ledger.begin_nvme_read(0, e, s));
            assert!(ledger.complete_nvme_read(0, e, s));
        }
        assert_eq!(ledger.resident_counts().ram, 2);
        // Release expert 0; its slot returns to the free pool.
        assert!(ledger.release_ram_expert(0, 0));
        assert_eq!(ledger.state(0, 0), ExpertState::NvmeOnly);
        assert_eq!(ledger.resident_counts().ram, 1);
        // Double release is a clean no-op.
        assert!(!ledger.release_ram_expert(0, 0));
        // Pinned slots cannot be released.
        let pinned_slot = match ledger.state(0, 1) {
            ExpertState::Ram(s) => s,
            other => panic!("expert 1 not Ram: {other:?}"),
        };
        assert!(ledger.pin_ram_slot(0, pinned_slot));
        assert!(!ledger.release_ram_expert(0, 1));
        assert_eq!(ledger.state(0, 1), ExpertState::Ram(pinned_slot));
        assert!(ledger.unpin_ram_slot(0, pinned_slot));
        assert!(ledger.release_ram_expert(0, 1));
        assert_eq!(ledger.resident_counts().ram, 0);
        // Slot accounting: no owners, both slots reused by fresh experts.
        for s in 0..2u32 {
            assert_eq!(ledger.ram_owner_of_slot(0, s), None);
            assert!(!ledger.is_ram_slot_pinned(0, s));
        }
        let mut reused = Vec::new();
        for e in 10..12usize {
            let s = ledger.alloc_ram_slot(0, None).unwrap();
            assert!(ledger.begin_nvme_read(0, e, s));
            assert!(ledger.complete_nvme_read(0, e, s));
            reused.push(s);
        }
        reused.sort_unstable();
        assert_eq!(reused, vec![0, 1]);
        assert_eq!(ledger.resident_counts().ram, 2);
        // Invalid layer/expert are rejected cleanly.
        assert!(!ledger.release_ram_expert(NUM_LAYERS, 0));
        assert!(!ledger.release_ram_expert(0, NUM_EXPERTS));
    }

    #[test]
    fn store_release_ram_expert_frees_slot_and_reuses_it() {
        let Some(path) = test_support::experts_path() else {
            eprintln!("skipping: experts.nchk not found");
            return;
        };
        test_support::with_cuda(|| {
            let cfg = tiny_store_config(&path, None);
            let mut store = ExpertStore::open(cfg).unwrap();
            store.submit_prefetch(0, &[10, 11]).unwrap();
            store.drain(10_000).unwrap();
            let slot10 = match store.state(0, 10) {
                ExpertState::Ram(s) => s,
                other => panic!("expert 10 not Ram: {other:?}"),
            };
            assert!(store.release_ram_expert(0, 10));
            assert_eq!(store.state(0, 10), ExpertState::NvmeOnly);
            assert_eq!(store.ledger().ram_owner_of_slot(CLASS_ABSVQ, slot10), None);
            assert_eq!(store.resident_counts().ram, 1);
            // Pinned resident is refused.
            let slot11 = match store.state(0, 11) {
                ExpertState::Ram(s) => s,
                other => panic!("expert 11 not Ram: {other:?}"),
            };
            assert!(store.pin_ram_slot(CLASS_ABSVQ, slot11).unwrap());
            assert!(!store.release_ram_expert(0, 11));
            assert!(matches!(store.state(0, 11), ExpertState::Ram(_)));
            store.unpin_ram_slot(CLASS_ABSVQ, slot11).unwrap();
            // Prefetching a fresh expert reuses the freed slot without evicting 11.
            let rep = store.submit_prefetch(0, &[12]).unwrap();
            assert_eq!(rep.nvme_submitted, 1);
            store.drain(10_000).unwrap();
            match store.state(0, 12) {
                ExpertState::Ram(s) => assert_eq!(s, slot10, "freed slot must be reused"),
                other => panic!("expert 12 not Ram: {other:?}"),
            }
            assert!(matches!(store.state(0, 11), ExpertState::Ram(_)));
            assert_eq!(store.resident_counts().ram, 2);
            // Released expert bytes are no longer considered resident.
            assert!(store.release_ram_expert(0, 12));
            assert_eq!(store.state(0, 12), ExpertState::NvmeOnly);
            assert_eq!(store.resident_counts().ram, 1);
        });
    }

    #[test]
    fn prewarm_covers_both_classes_before_mirroring() {
        let sizes = [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4];
        let kept = [9984, 768];
        let hot = [1081, 304];
        let budget = (8741 * sizes[0] + 673 * sizes[1]) as u64;
        let slots = ram_slots_with_coverage(budget, sizes, kept, hot);
        for c in 0..2 {
            assert!(slots[c] as usize + hot[c] >= kept[c]);
        }
        assert!((slots[0] as usize * sizes[0] + slots[1] as usize * sizes[1]) as u64 <= budget);
        let streaming = 10 << 30;
        assert_eq!(ram_slots_with_coverage(streaming, sizes, kept, hot),
                   slots_for_budget(streaming, sizes, kept, kept));
    }

    #[test]
    fn slots_for_budget_uses_kept_counts_and_caps_slots() {
        let rs = [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4];
        // REAP keep=100/layer: class0 = 26*100, class1 = 2*100.
        let kept = [2600usize, 100usize];
        let budget = 4u64 << 30;
        let slots = slots_for_budget(budget, rs, kept, kept);
        assert!(slots[0] > 0 && slots[1] > 0);
        assert!(slots[0] as usize <= kept[0]);
        assert!(slots[1] as usize <= kept[1]);
        let spent = slots[0] as u64 * rs[0] as u64 + slots[1] as u64 * rs[1] as u64;
        assert!(spent <= budget);
        // Huge budget never allocates beyond kept experts.
        let huge = 100u64 << 30;
        assert_eq!(slots_for_budget(huge, rs, kept, kept), [2600, 100]);
        // Byte-weighted distribution over kept experts yields per-class slot
        // counts proportional to kept experts (2600:100 = 26:1 here).
        let slots_big = slots_for_budget(4u64 << 30, rs, [2600, 100], [usize::MAX, usize::MAX]);
        let ratio = slots_big[0] as f64 / slots_big[1] as f64;
        let expected = 2600.0 / 100.0;
        assert!(
            (ratio - expected).abs() / expected < 0.05,
            "ratio {ratio} vs expected {expected}"
        );
        // derive_layer_layout aggregates per-class kept experts from REAP masks.
        let mut header = dummy_header();
        header.flags = FLAG_REAP_SUBSET;
        for layer in &mut header.layers {
            let mut mask = [0u8; 64];
            for e in 0..320u32 {
                mask[(e >> 3) as usize] |= 1 << (e & 7);
            }
            layer.subset_mask = mask;
        }
        let (sizes, kept_class) = derive_layer_layout(&header).unwrap();
        assert_eq!(sizes, rs);
        assert_eq!(kept_class, [26 * 320, 2 * 320]);
    }
}
