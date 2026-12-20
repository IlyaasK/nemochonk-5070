//! NemoChonk-Nano sm_120a CUDA kernels, typed Rust wrappers and smoke test.

use nemochonk_cuda as cuda;
use nemochonk_cuda::{
    CaptureMode, Context, Device, DeviceBuf, Event, Function, Module, PinnedBuf, Stream,
};
use nemochonk_model::codebooks::{
    ABSVQ4D_U8_K256, ABSVQ8D_U8_K16, ABSVQ8D_U8_K256,
};
use std::ffi::c_void;

pub const SMOKE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/smoke.cubin"));
const NORM_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/norm_resid.cubin"));
const DENSE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dense_int8.cubin"));
const MOE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_absvq.cubin"));
const GDP_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gdp.cubin"));
const DSA_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsa.cubin"));
const SAMPLE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sample.cubin"));

pub type KResult<T> = Result<T, Box<dyn std::error::Error>>;

// ---------------------------------------------------------------------------
// Kernel argument packer (heterogeneous values in one aligned buffer)
// ---------------------------------------------------------------------------

#[repr(C, align(8))]
struct ArgBuf {
    bytes: [u8; 256],
}

struct KernelArgs {
    buf: ArgBuf,
    offsets: [usize; 20],
    count: usize,
    len: usize,
}

impl KernelArgs {
    fn from_raw(args: &[RawArg]) -> Self {
        let mut a = Self::new();
        for arg in args {
            match *arg {
                RawArg::Ptr(p) => a.push_ptr(p),
                RawArg::I32(v) => a.push_i32(v),
                RawArg::U32(v) => a.push_u32(v),
                RawArg::F32(v) => a.push_f32(v),
            }
        }
        a
    }

    fn new() -> Self {
        KernelArgs {
            buf: ArgBuf { bytes: [0u8; 256] },
            offsets: [0usize; 20],
            count: 0,
            len: 0,
        }
    }

    fn alloc(&mut self, size: usize, align: usize) -> usize {
        let off = (self.len + align - 1) & !(align - 1);
        assert!(off + size <= self.buf.bytes.len(), "kernel arg buffer overflow");
        assert!(self.count < 20, "too many kernel args");
        self.len = off + size;
        off
    }

    fn push_u64(&mut self, v: u64) {
        let off = self.alloc(8, 8);
        self.buf.bytes[off..off + 8].copy_from_slice(&v.to_le_bytes());
        self.offsets[self.count] = off;
        self.count += 1;
    }

    fn push_ptr(&mut self, p: u64) {
        self.push_u64(p);
    }

    fn push_i32(&mut self, v: i32) {
        let off = self.alloc(4, 4);
        self.buf.bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
        self.offsets[self.count] = off;
        self.count += 1;
    }

    fn push_u32(&mut self, v: u32) {
        let off = self.alloc(4, 4);
        self.buf.bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
        self.offsets[self.count] = off;
        self.count += 1;
    }

    fn push_f32(&mut self, v: f32) {
        self.push_u32(v.to_bits());
    }

    fn launch(
        &mut self,
        func: &Function,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        stream: &Stream,
    ) -> Result<(), cuda::CudaError> {
        let mut ptrs: [*mut c_void; 20] = [std::ptr::null_mut(); 20];
        for i in 0..self.count {
            ptrs[i] = unsafe { self.buf.bytes.as_mut_ptr().add(self.offsets[i]) } as *mut c_void;
        }
        func.launch(grid, block, 0, Some(stream), &mut ptrs[..self.count])
    }
}

// ---------------------------------------------------------------------------
// Kernels: loaded modules + codebooks on a dedicated context/priority stream
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub enum RawArg {
    Ptr(u64),
    I32(i32),
    U32(u32),
    F32(f32),
}

#[derive(Debug, Clone, Copy)]
pub enum RawModule {
    Norm,
    Dense,
    Moe,
    Gdp,
    Dsa,
    Sample,
}

/// Device-side routing for a single expert format. Group offsets address the
/// token, slot and weight arrays, not the record pointer array. Active slots
/// must be unique. W1 and W2 share the same F32 [num_slots,4096] allocation.
pub struct MoeBatch<'a> {
    pub rec_ptrs: &'a DeviceBuf,
    pub group_offs: &'a DeviceBuf,
    pub group_lens: &'a DeviceBuf,
    pub slot_ids: &'a DeviceBuf,
    pub num_groups: usize,
}

// Match PartialStride in dsa.cu. A batched launch can use four waves of
// 48 splits (or up to 256 in total), independent of the KV cache length.
const DSA_SPLITS: u32 = 48;
const DSA_MAX_PARTIALS: usize = 256;
const DSA_PARTIAL_BYTES: usize = DSA_MAX_PARTIALS * 16 * (256 + 4) * size_of::<f32>();
// Match Blocks in sample.cu: four rows of IDs precede the maxima.
const ARGMAX_BLOCKS: u32 = 96;
const SAMPLE_SCRATCH_BYTES: usize = 160 * 1024;

pub struct Kernels {
    m_norm: Module,
    m_dense: Module,
    m_moe: Module,
    m_gdp: Module,
    m_dsa: Module,
    dsa_partials: DeviceBuf,
    m_sample: Module,
    sample_scratch: DeviceBuf,
    pub cb4d: DeviceBuf,
    pub cb8d16: DeviceBuf,
    pub cb8d256: DeviceBuf,
    stream: Stream,
    // Must be dropped last (struct fields drop in declaration order).
    _ctx: Context,
}

fn ceil_div(a: usize, b: usize) -> u32 {
    ((a + b - 1) / b) as u32
}

impl Kernels {
    pub fn new() -> KResult<Kernels> {
        cuda::init()?;
        let device = Device::get(0)?;
        let ctx = Context::new(&device)?;
        let (_least, greatest) = Stream::priority_range()?;
        let stream = Stream::with_priority(greatest)?;
        let m_norm = Module::load_data(NORM_CUBIN)?;
        let m_dense = Module::load_data(DENSE_CUBIN)?;
        let m_moe = Module::load_data(MOE_CUBIN)?;
        let m_gdp = Module::load_data(GDP_CUBIN)?;
        let m_dsa = Module::load_data(DSA_CUBIN)?;
        let m_sample = Module::load_data(SAMPLE_CUBIN)?;

        let cb4d = DeviceBuf::alloc(ABSVQ4D_U8_K256.len())?;
        cb4d.copy_from_host(&ABSVQ4D_U8_K256)?;
        let cb8d16 = DeviceBuf::alloc(ABSVQ8D_U8_K16.len())?;
        cb8d16.copy_from_host(&ABSVQ8D_U8_K16)?;
        let cb8d256 = DeviceBuf::alloc(ABSVQ8D_U8_K256.len())?;
        cb8d256.copy_from_host(&ABSVQ8D_U8_K256)?;

        Ok(Kernels {
            m_norm,
            m_dense,
            m_moe,
            m_gdp,
            m_dsa,
            dsa_partials: DeviceBuf::alloc(DSA_PARTIAL_BYTES)?,
            m_sample,
            sample_scratch: DeviceBuf::alloc(SAMPLE_SCRATCH_BYTES)?,
            cb4d,
            cb8d16,
            cb8d256,
            stream,
            _ctx: ctx,
        })
    }

    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// Launch with pre-uploaded device pointers and typed args. DSA accepts
    /// the original launch shapes and uses grid.y for the query row count.
    pub fn raw_launch(
        &self,
        module: RawModule,
        name: &str,
        args: &[RawArg],
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
    ) -> KResult<()> {
        let m = match module {
            RawModule::Norm => &self.m_norm,
            RawModule::Dense => &self.m_dense,
            RawModule::Moe => &self.m_moe,
            RawModule::Gdp => &self.m_gdp,
            RawModule::Dsa => &self.m_dsa,
            RawModule::Sample => &self.m_sample,
        };
        // Keep the original launch ABI for callers. The wide kernels
        // assign eight values per thread at the model width of 3072.
        let (grid, block) = match (module, name, args) {
            (RawModule::Gdp, "gdp_conv1d_silu_kernel",
             [_, RawArg::Ptr(w), _, _, RawArg::Ptr(0), RawArg::I32(rows), _])
                if *rows > 16 && w & 7 == 0 => {
                let mut params = KernelArgs::from_raw(args);
                return self.run(m, "gdp_conv1d_silu_tiled_kernel",
                    (grid.0, ceil_div(*rows as usize, 16), 1), block, &mut params);
            }
            (
                RawModule::Gdp,
                "gdp_delta_h3_gate_norm_kernel",
                [inputs @ .., RawArg::Ptr(norm), RawArg::Ptr(state), RawArg::Ptr(snapshots),
                 RawArg::Ptr(out), RawArg::I32(rows)],
            ) if (4..=512).contains(rows) => {
                // GDP and DSA never overlap on this stream. Reuse the split
                // buffer for gated FP32 rows instead of rounding to BF16 twice.
                let gated = self.dsa_partials.ptr();
                let mut split = KernelArgs::from_raw(inputs);
                split.push_ptr(*state);
                split.push_ptr(*snapshots);
                split.push_ptr(gated);
                split.push_i32(*rows);
                if *rows >= 16 && *snapshots == 0 {
                    self.run(m, "gdp_delta_h3_wy_kernel", (48, 1, 1), (512, 1, 1), &mut split)?;
                } else {
                    self.run(m, "gdp_delta_h3_split_kernel", (48, 1, 1), (256, 1, 1), &mut split)?;
                }
                let mut merge = KernelArgs::new();
                merge.push_ptr(gated);
                merge.push_ptr(*norm);
                merge.push_ptr(*out);
                return self.run(m, "gdp_gate_norm_kernel", (6 * *rows as u32, 1, 1), (128, 1, 1), &mut merge);
            }
            (
                RawModule::Sample,
                "gpu_argmax_f32_kernel",
                [RawArg::Ptr(logits), RawArg::I32(n), RawArg::Ptr(id), RawArg::Ptr(mx)],
            ) if grid == (1, 1, 1) && *n > 2048 => {
                return self.sample_max(*logits, *n, 1, *id, *mx);
            }
            (
                RawModule::Norm,
                "wide_residual_write_f32_kernel" | "wide_residual_write_kernel",
                _,
            ) => ((grid.0, 6, 1), (64, 1, 1)),
            (
                RawModule::Norm,
                "wide_residual_read_norm_f32_kernel" | "wide_residual_read_norm_kernel"
                | "wide_residual_dual_read_norm_kernel",
                _,
            ) => (grid, (384, 1, 1)),
            (RawModule::Dsa, "dsa_indexer_scores_fp8_kernel", [_, _, _, RawArg::I32(n), ..]) => {
                ((ceil_div(*n as usize, 32), grid.1, 1), (256, 1, 1))
            }
            // Keep the short-batch bitwise path independent of the large
            // tile's register footprint.
            (RawModule::Dsa, "dsa_indexer_scores_fp8_batched_kernel",
             [_, _, _, _, _, RawArg::I32(1..=32), _, _]) => {
                let mut params = KernelArgs::from_raw(args);
                return self.run(m, "dsa_indexer_scores_fp8_exact_kernel", grid, block, &mut params);
            }
            (RawModule::Dsa, "dsa_indexer_topk2048_kernel",
             [_, RawArg::I32(16384..=1_000_000), RawArg::I32(2048), _]) if grid.1 <= 8 => {
                let mut params = KernelArgs::from_raw(args);
                self.run(m, "dsa_topk_hist_kernel", (16, grid.1, 1), (256, 1, 1), &mut params)?;
                return self.run(m, "dsa_topk_finish_kernel", (1, grid.1, 1), (1024, 1, 1), &mut params);
            }
            (RawModule::Dsa, "dsa_indexer_topk2048_kernel", [_, RawArg::I32(n), ..]) => {
                (grid, (if *n >= 8192 { 1024 } else { 256 }, 1, 1))
            }
            (
                RawModule::Dsa,
                "dsa_mqa_attn_nvfp4_kernel",
                [inputs @ .., RawArg::I32(n), RawArg::Ptr(out)],
            ) if *n > 128 && (1..=DSA_SPLITS / 2).contains(&grid.1) => {
                let rows = grid.1;
                let splits = (DSA_SPLITS / rows).min(ceil_div(*n as usize, 16));
                let mut split = KernelArgs::from_raw(inputs);
                split.push_i32(*n);
                split.push_ptr(self.dsa_partials.ptr());
                self.run(m, "dsa_mqa_split_kernel", (splits, rows, 1), (128, 1, 1), &mut split)?;
                let mut merge = KernelArgs::new();
                merge.push_ptr(self.dsa_partials.ptr());
                merge.push_i32(splits as i32);
                merge.push_ptr(*out);
                return self.run(m, "dsa_mqa_merge_kernel", (128, rows, 1), (256, 1, 1), &mut merge);
            }
            _ => (grid, block),
        };
        let mut a = KernelArgs::from_raw(args);
        self.run(m, name, grid, block, &mut a)
    }

    pub fn alloc_device(&self, bytes: usize) -> KResult<DeviceBuf> {
        Ok(DeviceBuf::alloc(bytes)?)
    }

    pub fn sync_stream(&self) -> KResult<()> {
        self.stream.synchronize()?;
        Ok(())
    }

    pub fn read_raw_u8(&self, buf: &DeviceBuf, len: usize) -> KResult<Vec<u8>> {
        let mut v = vec![0u8; len];
        buf.copy_to_host(&mut v)?;
        Ok(v)
    }

    pub fn upload<T: Copy>(&self, data: &[T]) -> KResult<DeviceBuf> {
        let nbytes = std::mem::size_of_val(data);
        if nbytes == 0 {
            return Ok(DeviceBuf::alloc(4)?);
        }
        let buf = DeviceBuf::alloc(nbytes)?;
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, nbytes) };
        buf.copy_from_host(bytes)?;
        Ok(buf)
    }

    pub fn upload_u8(&self, data: &[u8]) -> KResult<DeviceBuf> {
        self.upload(data)
    }

    pub fn read<T: Copy + Default>(&self, buf: &DeviceBuf, count: usize) -> KResult<Vec<T>> {
        let nbytes = count * std::mem::size_of::<T>();
        if nbytes > buf.len() {
            return Err(format!("read {nbytes} bytes exceeds buffer {}", buf.len()).into());
        }
        let mut out = vec![T::default(); count];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, nbytes)
        };
        buf.copy_to_host(bytes)?;
        Ok(out)
    }

    fn run(
        &self,
        module: &Module,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &mut KernelArgs,
    ) -> KResult<()> {
        let func = module.function(name)?;
        args.launch(&func, grid, block, &self.stream)?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // norm_resid.cu
    // -----------------------------------------------------------------------

    pub fn rms_norm_bf16(
        &self,
        x: &[u16],
        w: &[u16],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> KResult<Vec<u16>> {
        if x.len() != rows * dim || w.len() != dim {
            return Err("rms_norm_bf16: bad shape".into());
        }
        let xd = self.upload(x)?;
        let wd = self.upload(w)?;
        let out = DeviceBuf::alloc(rows * dim * 2)?;
        let mut a = KernelArgs::new();
        a.push_ptr(xd.ptr());
        a.push_ptr(wd.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(rows as i32);
        a.push_i32(dim as i32);
        a.push_f32(eps);
        self.run(&self.m_norm, "rms_norm_bf16_kernel", (rows as u32, 1, 1), (32, 1, 1), &mut a)?;
        self.stream.synchronize()?;
        self.read(&out, rows * dim)
    }

    pub fn rms_norm_f32_to_bf16(
        &self,
        x: &[f32],
        w: &[u16],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> KResult<Vec<u16>> {
        if x.len() != rows * dim || w.len() != dim {
            return Err("rms_norm_f32_to_bf16: bad shape".into());
        }
        let xd = self.upload(x)?;
        let wd = self.upload(w)?;
        let out = DeviceBuf::alloc(rows * dim * 2)?;
        let mut a = KernelArgs::new();
        a.push_ptr(xd.ptr());
        a.push_ptr(wd.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(rows as i32);
        a.push_i32(dim as i32);
        a.push_f32(eps);
        self.run(
            &self.m_norm,
            "rms_norm_f32_to_bf16_kernel",
            (rows as u32, 1, 1),
            (32, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&out, rows * dim)
    }

    pub fn wide_residual_read_norm_f32(
        &self,
        streams: &[f32],
        read_logit: &[u16],
        norm_w: &[u16],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> KResult<Vec<u16>> {
        if streams.len() != rows * 3 * dim || read_logit.len() != 3 || norm_w.len() != dim {
            return Err("wide_residual_read_norm_f32: bad shape".into());
        }
        let sd = self.upload(streams)?;
        let rd = self.upload(read_logit)?;
        let wd = self.upload(norm_w)?;
        let out = DeviceBuf::alloc(rows * dim * 2)?;
        let mut a = KernelArgs::new();
        a.push_ptr(sd.ptr());
        a.push_ptr(rd.ptr());
        a.push_ptr(wd.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(rows as i32);
        a.push_i32(dim as i32);
        a.push_f32(eps);
        self.run(
            &self.m_norm,
            "wide_residual_read_norm_f32_kernel",
            (rows as u32, 1, 1),
            (384, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&out, rows * dim)
    }

    pub fn wide_residual_write_f32(
        &self,
        streams_in: &[f32],
        write_logit: &[u16],
        retention_logit: &[u16],
        delta: &[u16],
        extra: Option<&[u16]>,
        rows: usize,
        dim: usize,
        max_forget: f32,
    ) -> KResult<Vec<f32>> {
        if streams_in.len() != rows * 3 * dim
            || write_logit.len() != 3
            || retention_logit.len() != 3
            || delta.len() != rows * dim
        {
            return Err("wide_residual_write_f32: bad shape".into());
        }
        if let Some(e) = extra {
            if e.len() != rows * dim {
                return Err("wide_residual_write_f32: extra shape".into());
            }
        }
        let sin = self.upload(streams_in)?;
        let wl = self.upload(write_logit)?;
        let rl = self.upload(retention_logit)?;
        let dd = self.upload(delta)?;
        let ed = match extra {
            Some(e) => Some(self.upload(e)?),
            None => None,
        };
        let out = DeviceBuf::alloc(rows * 3 * dim * 4)?;
        let mut a = KernelArgs::new();
        a.push_ptr(sin.ptr());
        a.push_ptr(wl.ptr());
        a.push_ptr(rl.ptr());
        a.push_ptr(dd.ptr());
        a.push_ptr(ed.as_ref().map_or(0, |b| b.ptr()));
        a.push_ptr(out.ptr());
        a.push_i32(rows as i32);
        a.push_i32(dim as i32);
        a.push_f32(max_forget);
        self.run(
            &self.m_norm,
            "wide_residual_write_f32_kernel",
            (rows as u32, 6, 1),
            (64, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&out, rows * 3 * dim)
    }

    pub fn layer_norm_bf16(
        &self,
        x: &[u16],
        w: &[u16],
        b: &[u16],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> KResult<Vec<u16>> {
        if x.len() != rows * dim || w.len() != dim || b.len() != dim {
            return Err("layer_norm_bf16: bad shape".into());
        }
        let xd = self.upload(x)?;
        let wd = self.upload(w)?;
        let bd = self.upload(b)?;
        let out = DeviceBuf::alloc(rows * dim * 2)?;
        let mut a = KernelArgs::new();
        a.push_ptr(xd.ptr());
        a.push_ptr(wd.ptr());
        a.push_ptr(bd.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(rows as i32);
        a.push_i32(dim as i32);
        a.push_f32(eps);
        self.run(&self.m_norm, "layer_norm_bf16_kernel", (rows as u32, 1, 1), (32, 1, 1), &mut a)?;
        self.stream.synchronize()?;
        self.read(&out, rows * dim)
    }

    pub fn wide_residual_read_norm(
        &self,
        streams: &[u16],
        read_logit: &[u16],
        norm_w: &[u16],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> KResult<Vec<u16>> {
        if streams.len() != rows * 3 * dim || read_logit.len() != 3 || norm_w.len() != dim {
            return Err("wide_residual_read_norm: bad shape".into());
        }
        let sd = self.upload(streams)?;
        let rd = self.upload(read_logit)?;
        let wd = self.upload(norm_w)?;
        let out = DeviceBuf::alloc(rows * dim * 2)?;
        let mut a = KernelArgs::new();
        a.push_ptr(sd.ptr());
        a.push_ptr(rd.ptr());
        a.push_ptr(wd.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(rows as i32);
        a.push_i32(dim as i32);
        a.push_f32(eps);
        self.run(
            &self.m_norm,
            "wide_residual_read_norm_kernel",
            (rows as u32, 1, 1),
            (384, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&out, rows * dim)
    }

    /// Mix the three BF16 streams once and normalize attention and
    /// shortcut outputs independently. Each result is [rows,dim].
    pub fn wide_residual_dual_read_norm(
        &self,
        streams: &[u16],
        attn_logit: &[u16],
        attn_norm: &[u16],
        sc_logit: &[u16],
        sc_norm: &[u16],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> KResult<(Vec<u16>, Vec<u16>)> {
        if rows == 0
            || dim == 0
            || rows > i32::MAX as usize
            || dim > i32::MAX as usize / 3
            || streams.len() != rows * 3 * dim
            || attn_logit.len() != 3
            || sc_logit.len() != 3
            || attn_norm.len() != dim
            || sc_norm.len() != dim
        {
            return Err("wide_residual_dual_read_norm: bad shape".into());
        }
        let src = self.upload(streams)?;
        let al = self.upload(attn_logit)?;
        let an = self.upload(attn_norm)?;
        let sl = self.upload(sc_logit)?;
        let sn = self.upload(sc_norm)?;
        let attn = DeviceBuf::alloc(rows * dim * 2)?;
        let sc = DeviceBuf::alloc(rows * dim * 2)?;
        let mut args = KernelArgs::new();
        for buf in [&src, &al, &an, &sl, &sn, &attn, &sc] {
            args.push_ptr(buf.ptr());
        }
        args.push_i32(rows as i32);
        args.push_i32(dim as i32);
        args.push_f32(eps);
        self.run(
            &self.m_norm,
            "wide_residual_dual_read_norm_kernel",
            (rows as u32, 1, 1),
            (384, 1, 1),
            &mut args,
        )?;
        self.sync_stream()?;
        Ok((self.read(&attn, rows * dim)?, self.read(&sc, rows * dim)?))
    }

    pub fn wide_residual_write(
        &self,
        streams_in: &[u16],
        write_logit: &[u16],
        retention_logit: &[u16],
        delta: &[u16],
        extra: Option<&[u16]>,
        rows: usize,
        dim: usize,
        max_forget: f32,
    ) -> KResult<Vec<u16>> {
        if streams_in.len() != rows * 3 * dim
            || write_logit.len() != 3
            || retention_logit.len() != 3
            || delta.len() != rows * dim
        {
            return Err("wide_residual_write: bad shape".into());
        }
        if let Some(e) = extra {
            if e.len() != rows * dim {
                return Err("wide_residual_write: extra shape".into());
            }
        }
        let sin = self.upload(streams_in)?;
        let wl = self.upload(write_logit)?;
        let rl = self.upload(retention_logit)?;
        let dd = self.upload(delta)?;
        let ed = match extra {
            Some(e) => Some(self.upload(e)?),
            None => None,
        };
        let out = DeviceBuf::alloc(rows * 3 * dim * 2)?;
        let mut a = KernelArgs::new();
        a.push_ptr(sin.ptr());
        a.push_ptr(wl.ptr());
        a.push_ptr(rl.ptr());
        a.push_ptr(dd.ptr());
        a.push_ptr(ed.as_ref().map_or(0, |b| b.ptr()));
        a.push_ptr(out.ptr());
        a.push_i32(rows as i32);
        a.push_i32(dim as i32);
        a.push_f32(max_forget);
        self.run(
            &self.m_norm,
            "wide_residual_write_kernel",
            (rows as u32, 6, 1),
            (64, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&out, rows * 3 * dim)
    }

    pub fn clamped_relu2_inplace(&self, x: &mut [u16]) -> KResult<()> {
        if x.is_empty() {
            return Ok(());
        }
        let xd = self.upload(x)?;
        let mut a = KernelArgs::new();
        a.push_ptr(xd.ptr());
        a.push_i32(x.len() as i32);
        self.run(
            &self.m_norm,
            "clamped_relu2_inplace_kernel",
            (ceil_div(x.len(), 2048), 1, 1),
            (256, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        let out: Vec<u16> = self.read(&xd, x.len())?;
        x.copy_from_slice(&out);
        Ok(())
    }

    pub fn mtp_embed_concat_norm(
        &self,
        embed: &[u16],
        target: &[u16],
        w_e: &[u16],
        w_h: &[u16],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> KResult<Vec<u16>> {
        if embed.len() != rows * dim
            || target.len() != rows * dim
            || w_e.len() != dim
            || w_h.len() != dim
        {
            return Err("mtp_embed_concat_norm: bad shape".into());
        }
        let ed = self.upload(embed)?;
        let td = self.upload(target)?;
        let we = self.upload(w_e)?;
        let wh = self.upload(w_h)?;
        let out = DeviceBuf::alloc(rows * 2 * dim * 2)?;
        let mut a = KernelArgs::new();
        a.push_ptr(ed.ptr());
        a.push_ptr(td.ptr());
        a.push_ptr(we.ptr());
        a.push_ptr(wh.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(rows as i32);
        a.push_i32(dim as i32);
        a.push_f32(eps);
        self.run(
            &self.m_norm,
            "mtp_embed_concat_norm_kernel",
            (rows as u32, 2, 1),
            (32, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&out, rows * 2 * dim)
    }

    // -----------------------------------------------------------------------
    // dense_int8.cu
    // -----------------------------------------------------------------------

    fn int8_gemv(&self, name: &str, w: &[i8], scales: &[f32], x: &[u16],
                 m: usize, n: usize, k: usize) -> KResult<DeviceBuf> {
        if m == 0 || m > 8 {
            return Err(format!("int8_gemv: M={m} outside supported 1..=8 (use GEMM)").into());
        }
        if w.len() != n * k || scales.len() != n || x.len() != m * k {
            return Err("int8_gemv: bad shape".into());
        }
        let wd = self.upload(w)?;
        let sd = self.upload(scales)?;
        let xd = self.upload(x)?;
        let out = DeviceBuf::alloc(m * n * 4)?;
        let mut a = KernelArgs::new();
        a.push_ptr(wd.ptr());
        a.push_ptr(sd.ptr());
        a.push_ptr(xd.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(m as i32);
        a.push_i32(n as i32);
        a.push_i32(k as i32);
        self.run(&self.m_dense, name, (ceil_div(n, 8), 1, 1), (256, 1, 1), &mut a)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    pub fn int8_gemv_bf16(&self, w: &[i8], scales: &[f32], x: &[u16],
                          m: usize, n: usize, k: usize) -> KResult<Vec<u16>> {
        let out = self.int8_gemv("int8_gemv_bf16_kernel", w, scales, x, m, n, k)?;
        self.read(&out, m * n)
    }

    pub fn int8_gemv_f32(&self, w: &[i8], scales: &[f32], x: &[u16],
                         m: usize, n: usize, k: usize) -> KResult<Vec<f32>> {
        let out = self.int8_gemv("int8_gemv_f32_kernel", w, scales, x, m, n, k)?;
        self.read(&out, m * n)
    }

    fn int8_gemm(&self, name: &str, w: &[i8], scales: &[f32], x: &[u16],
                 m: usize, n: usize, k: usize) -> KResult<DeviceBuf> {
        if w.len() != n * k || scales.len() != n || x.len() != m * k {
            return Err("int8_gemm: bad shape".into());
        }
        let wd = self.upload(w)?;
        let sd = self.upload(scales)?;
        let xd = self.upload(x)?;
        let out = DeviceBuf::alloc(m * n * 4)?;
        let mut a = KernelArgs::new();
        a.push_ptr(wd.ptr());
        a.push_ptr(sd.ptr());
        a.push_ptr(xd.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(m as i32);
        a.push_i32(n as i32);
        a.push_i32(k as i32);
        self.run(
            &self.m_dense,
            name,
            (ceil_div(n, 32), ceil_div(m, 32), 1),
            (128, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        Ok(out)
    }

    pub fn int8_gemm_bf16(&self, w: &[i8], scales: &[f32], x: &[u16],
                          m: usize, n: usize, k: usize) -> KResult<Vec<u16>> {
        let out = self.int8_gemm("int8_gemm_bf16_kernel", w, scales, x, m, n, k)?;
        self.read(&out, m * n)
    }

    pub fn int8_gemm_f32(&self, w: &[i8], scales: &[f32], x: &[u16],
                         m: usize, n: usize, k: usize) -> KResult<Vec<f32>> {
        let out = self.int8_gemm("int8_gemm_f32_kernel", w, scales, x, m, n, k)?;
        self.read(&out, m * n)
    }

    /// Return row-major signed activations [M,K] and FP32 scales [M,K/128].
    pub fn quantize_bf16_to_int8_g128(
        &self, x: &[u16], m: usize, k: usize,
    ) -> KResult<(Vec<i8>, Vec<f32>)> {
        if m == 0 || k == 0 || k % 128 != 0 || m.checked_mul(k) != Some(x.len()) {
            return Err("quantize_bf16_to_int8_g128: expected [M,K] with K divisible by 128".into());
        }
        let groups = x.len() / 128;
        let xd = self.upload(x)?;
        let q = DeviceBuf::alloc(x.len())?;
        let scales = DeviceBuf::alloc(groups * size_of::<f32>())?;
        let mut a = KernelArgs::new();
        a.push_ptr(xd.ptr());
        a.push_ptr(q.ptr());
        a.push_ptr(scales.ptr());
        a.push_i32(m.try_into()?);
        a.push_i32(k.try_into()?);
        self.run(
            &self.m_dense, "quantize_bf16_to_int8_g128_kernel",
            (ceil_div(groups, 8), 1, 1), (128, 1, 1), &mut a,
        )?;
        self.stream.synchronize()?;
        Ok((self.read(&q, x.len())?, self.read(&scales, groups)?))
    }

    fn int8_gemm_imma_g128<T: Copy + Default>(
        &self, name: &str, w: &[i8], w_scale: &[f32], x: &[i8], x_scale: &[f32],
        m: usize, n: usize, k: usize,
    ) -> KResult<Vec<T>> {
        if m == 0 || n == 0 || k == 0 || k % 128 != 0
            || n.checked_mul(k) != Some(w.len()) || w_scale.len() != n
            || m.checked_mul(k) != Some(x.len()) || x_scale.len() != x.len() / 128
        {
            return Err("int8_gemm_imma_g128: bad shape or scale count".into());
        }
        let wd = self.upload(w)?;
        let sw = self.upload(w_scale)?;
        let xd = self.upload(x)?;
        let sx = self.upload(x_scale)?;
        let out = DeviceBuf::alloc(m * n * size_of::<T>())?;
        let mut a = KernelArgs::new();
        a.push_ptr(wd.ptr());
        a.push_ptr(sw.ptr());
        a.push_ptr(xd.ptr());
        a.push_ptr(sx.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(m.try_into()?);
        a.push_i32(n.try_into()?);
        a.push_i32(k.try_into()?);
        // Full 64x128 tiles, two groups per rotation. Subdivide a single
        // wave and respect CUDA's grid.y limit when advancing M first.
        let wide = m % 64 == 0 && n % 128 == 0 && k % 256 == 0
            && (m / 64) * (n / 128) > 48 && n / 128 <= 65535;
        let name = match (wide, size_of::<T>()) {
            (true, 4) => "int8_gemm_imma_g128_f32_wide_kernel",
            (true, _) => "int8_gemm_imma_g128_bf16_wide_kernel",
            _ => name,
        };
        let grid = if wide {
            (ceil_div(m, 64), ceil_div(n, 128), 1)
        } else {
            (ceil_div(n, 64), ceil_div(m, 64), 1)
        };
        self.run(&self.m_dense, name, grid, (128, 1, 1), &mut a)?;
        self.stream.synchronize()?;
        self.read(&out, m * n)
    }

    pub fn int8_gemm_imma_g128_bf16(
        &self, w: &[i8], w_scale: &[f32], x: &[i8], x_scale: &[f32],
        m: usize, n: usize, k: usize,
    ) -> KResult<Vec<u16>> {
        self.int8_gemm_imma_g128("int8_gemm_imma_g128_bf16_kernel", w, w_scale, x, x_scale, m, n, k)
    }

    pub fn int8_gemm_imma_g128_f32(
        &self, w: &[i8], w_scale: &[f32], x: &[i8], x_scale: &[f32],
        m: usize, n: usize, k: usize,
    ) -> KResult<Vec<f32>> {
        self.int8_gemm_imma_g128("int8_gemm_imma_g128_f32_kernel", w, w_scale, x, x_scale, m, n, k)
    }

    fn bf16_gemv(&self, name: &str, w: &[u16], x: &[u16],
                 m: usize, n: usize, k: usize) -> KResult<DeviceBuf> {
        if m == 0 || m > 8 {
            return Err(format!("bf16_gemv: M={m} outside supported 1..=8 (use GEMM)").into());
        }
        if w.len() != n * k || x.len() != m * k {
            return Err("bf16_gemv: bad shape".into());
        }
        let wd = self.upload(w)?;
        let xd = self.upload(x)?;
        let out = DeviceBuf::alloc(m * n * 4)?;
        let mut a = KernelArgs::new();
        a.push_ptr(wd.ptr());
        a.push_ptr(xd.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(m as i32);
        a.push_i32(n as i32);
        a.push_i32(k as i32);
        self.run(&self.m_dense, name, (ceil_div(n, 8), 1, 1), (256, 1, 1), &mut a)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    pub fn bf16_gemv_bf16(&self, w: &[u16], x: &[u16], m: usize, n: usize, k: usize) -> KResult<Vec<u16>> {
        let out = self.bf16_gemv("bf16_gemv_bf16_kernel", w, x, m, n, k)?;
        self.read(&out, m * n)
    }

    pub fn bf16_gemv_f32(&self, w: &[u16], x: &[u16], m: usize, n: usize, k: usize) -> KResult<Vec<f32>> {
        let out = self.bf16_gemv("bf16_gemv_f32_kernel", w, x, m, n, k)?;
        self.read(&out, m * n)
    }

    fn bf16_gemm(&self, name: &str, w: &[u16], x: &[u16],
                 m: usize, n: usize, k: usize) -> KResult<DeviceBuf> {
        if w.len() != n * k || x.len() != m * k {
            return Err("bf16_gemm: bad shape".into());
        }
        let wd = self.upload(w)?;
        let xd = self.upload(x)?;
        let out = DeviceBuf::alloc(m * n * 4)?;
        let mut a = KernelArgs::new();
        a.push_ptr(wd.ptr());
        a.push_ptr(xd.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(m as i32);
        a.push_i32(n as i32);
        a.push_i32(k as i32);
        let (name, grid, threads) = if name == "bf16_gemm_f32_kernel" && k == 3072 && n <= 96 {
            ("bf16_gemm_narrow_f32_kernel", (ceil_div(n, 8), ceil_div(m, 16), 1), 256)
        } else {
            (name, (ceil_div(n, 32), ceil_div(m, 32), 1), 128)
        };
        self.run(&self.m_dense, name, grid, (threads, 1, 1), &mut a)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    pub fn bf16_gemm_bf16(&self, w: &[u16], x: &[u16], m: usize, n: usize, k: usize) -> KResult<Vec<u16>> {
        let out = self.bf16_gemm("bf16_gemm_bf16_kernel", w, x, m, n, k)?;
        self.read(&out, m * n)
    }

    pub fn bf16_gemm_f32(&self, w: &[u16], x: &[u16], m: usize, n: usize, k: usize) -> KResult<Vec<f32>> {
        let out = self.bf16_gemm("bf16_gemm_f32_kernel", w, x, m, n, k)?;
        self.read(&out, m * n)
    }

    // -----------------------------------------------------------------------
    // moe_absvq.cu
    // -----------------------------------------------------------------------

    pub fn moe_router_top10(
        &self,
        gate_w: &[u16],
        router_biases: &[f32],
        x_sc: &[u16],
        m: usize,
        layer: usize,
        routed_scale: f32,
    ) -> KResult<(Vec<i32>, Vec<f32>, Vec<u32>)> {
        if gate_w.len() != 512 * 3072 || router_biases.len() != 512 || x_sc.len() != m * 3072 {
            return Err("moe_router_top10: bad shape".into());
        }
        let gd = self.upload(gate_w)?;
        let bd = self.upload(router_biases)?;
        let xd = self.upload(x_sc)?;
        let ids = DeviceBuf::alloc(m * 10 * 4)?;
        let weights = DeviceBuf::alloc(m * 10 * 4)?;
        let counters = DeviceBuf::alloc(28 * 512 * 4)?;
        let zeros = vec![0u8; 28 * 512 * 4];
        counters.copy_from_host(&zeros)?;
        let mut a = KernelArgs::new();
        a.push_ptr(gd.ptr());
        a.push_ptr(bd.ptr());
        a.push_ptr(xd.ptr());
        a.push_ptr(ids.ptr());
        a.push_ptr(weights.ptr());
        a.push_ptr(counters.ptr());
        a.push_i32(m as i32);
        a.push_i32(layer as i32);
        a.push_f32(routed_scale);
        self.run(
            &self.m_moe,
            "moe_router_top10_kernel",
            (m as u32, 1, 1),
            (256, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        Ok((
            self.read(&ids, m * 10)?,
            self.read(&weights, m * 10)?,
            self.read(&counters, 28 * 512)?,
        ))
    }

    pub fn fwht_256_vec(&self, x_bf16: &[u16], rows: usize, dim: usize) -> KResult<Vec<f32>> {
        if dim % 256 != 0 || x_bf16.len() != rows * dim {
            return Err("fwht_256_vec: bad shape".into());
        }
        let xd = self.upload(x_bf16)?;
        let out = DeviceBuf::alloc(rows * dim * 4)?;
        let mut a = KernelArgs::new();
        a.push_ptr(xd.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(rows as i32);
        a.push_i32(dim as i32);
        self.run(
            &self.m_moe,
            "fwht_256_vec_kernel",
            ((rows * (dim / 256)) as u32, 1, 1),
            (32, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&out, rows * dim)
    }

    /// Enqueue W1 on pre-rotated BF16 tokens, without a host round trip.
    pub fn moe_w1_absvq4d256_batched(
        &self,
        z_rot: &DeviceBuf,
        tok_ids: &DeviceBuf,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots: &DeviceBuf,
    ) -> KResult<()> {
        self.batched_w1(
            "moe_w1_absvq4d256_batched_kernel",
            z_rot,
            tok_ids,
            batch,
            scale_off,
            h_slots,
        )
    }

    /// Use the F32 output of fwht_256_vec directly.
    pub fn moe_w1_absvq4d256_batched_f32(
        &self,
        z_rot: &DeviceBuf,
        tok_ids: &DeviceBuf,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots: &DeviceBuf,
    ) -> KResult<()> {
        self.batched_w1(
            "moe_w1_absvq4d256_batched_f32_kernel",
            z_rot,
            tok_ids,
            batch,
            scale_off,
            h_slots,
        )
    }

    /// AbsVQ-4D-256 batched W1: F32 rotated input, BF16 h_slots output.
    pub fn moe_w1_absvq4d256_batched_bf16(
        &self,
        z_rot: &DeviceBuf,
        tok_ids: &DeviceBuf,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots_bf16: &DeviceBuf,
    ) -> KResult<()> {
        self.batched_w1(
            "moe_w1_absvq4d256_batched_bf16_kernel",
            z_rot,
            tok_ids,
            batch,
            scale_off,
            h_slots_bf16,
        )
    }

    /// Enqueue MXFP4 W1 on unrotated BF16 tokens.
    pub fn moe_w1_mxfp4_batched(
        &self,
        z: &DeviceBuf,
        tok_ids: &DeviceBuf,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots: &DeviceBuf,
    ) -> KResult<()> {
        self.batched_w1(
            "moe_w1_mxfp4_batched_kernel",
            z,
            tok_ids,
            batch,
            scale_off,
            h_slots,
        )
    }

    /// MXFP4 batched W1: BF16 unrotated input and BF16 h_slots output.
    pub fn moe_w1_mxfp4_batched_bf16(
        &self,
        z: &DeviceBuf,
        tok_ids: &DeviceBuf,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots_bf16: &DeviceBuf,
    ) -> KResult<()> {
        self.batched_w1(
            "moe_w1_mxfp4_batched_bf16_kernel",
            z,
            tok_ids,
            batch,
            scale_off,
            h_slots_bf16,
        )
    }

    fn batched_w1(
        &self,
        name: &str,
        z: &DeviceBuf,
        tok_ids: &DeviceBuf,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots: &DeviceBuf,
    ) -> KResult<()> {
        if batch.num_groups == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::new();
        for buf in [
            z,
            tok_ids,
            batch.slot_ids,
            batch.rec_ptrs,
            batch.group_offs,
            batch.group_lens,
        ] {
            a.push_ptr(buf.ptr());
        }
        a.push_u64(scale_off);
        a.push_i32(batch.num_groups as i32);
        a.push_ptr(h_slots.ptr());
        self.run(
            &self.m_moe,
            name,
            (16, batch.num_groups as u32, if batch.num_groups <= 16 { 2 } else { 1 }),
            (512, 1, 1),
            &mut a,
        )
    }

    /// Enqueue W2. Only slots in the batch are overwritten; all others survive.
    pub fn moe_w2_absvq8d16_batched_slots(
        &self,
        h_slots: &DeviceBuf,
        weights: &DeviceBuf,
        batch: &MoeBatch,
        weight_off: u64,
        scale_off: u64,
        z_slots: &DeviceBuf,
    ) -> KResult<()> {
        if batch.num_groups == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::new();
        for buf in [
            h_slots,
            batch.slot_ids,
            weights,
            batch.rec_ptrs,
            batch.group_offs,
            batch.group_lens,
        ] {
            a.push_ptr(buf.ptr());
        }
        a.push_u64(weight_off);
        a.push_u64(scale_off);
        a.push_i32(batch.num_groups as i32);
        a.push_ptr(z_slots.ptr());
        self.run(
            &self.m_moe,
            "moe_w2_absvq8d16_batched_slots_kernel",
            (6, batch.num_groups as u32, if batch.num_groups <= 32 { 4 } else { 1 }),
            (256, 1, 1),
            &mut a,
        )
    }

    /// AbsVQ-8D-16 batched W2 reading BF16 h_slots; writes F32 z_slots.
    pub fn moe_w2_absvq8d16_batched_slots_bf16(
        &self,
        h_slots_bf16: &DeviceBuf,
        weights: &DeviceBuf,
        batch: &MoeBatch,
        weight_off: u64,
        scale_off: u64,
        z_slots: &DeviceBuf,
    ) -> KResult<()> {
        if batch.num_groups == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::new();
        for buf in [
            h_slots_bf16,
            batch.slot_ids,
            weights,
            batch.rec_ptrs,
            batch.group_offs,
            batch.group_lens,
        ] {
            a.push_ptr(buf.ptr());
        }
        a.push_u64(weight_off);
        a.push_u64(scale_off);
        a.push_i32(batch.num_groups as i32);
        a.push_ptr(z_slots.ptr());
        self.run(
            &self.m_moe,
            "moe_w2_absvq8d16_batched_slots_bf16_kernel",
            (6, batch.num_groups as u32, if batch.num_groups <= 32 { 4 } else { 1 }),
            (256, 1, 1),
            &mut a,
        )
    }

    // Grouped W1 gathers the input by token ID. Its output is compact
    // [T,4096] in routing order, ready for grouped W2.
    fn check_group(ids: &[i32], token_count: usize) -> KResult<()> {
        if ids.is_empty()
            || ids.len() > i32::MAX as usize - 31
            || ids.iter().any(|&id| id < 0 || id as usize >= token_count)
        {
            return Err("invalid expert group or token ID".into());
        }
        Ok(())
    }

    /// Apply one AbsVQ expert to selected rows of rotated FP32 input [tokens,768].
    /// Scales are FP16 bit patterns, three per output channel.
    pub fn moe_w1_absvq4d256_grouped(
        &self,
        z_rot_all: &[f32],
        tok_ids: &[i32],
        w1_bytes: &[u8],
        w1_scales: &[u16],
    ) -> KResult<Vec<f32>> {
        if z_rot_all.len() % 768 != 0 || w1_bytes.len() != 4096 * 288 || w1_scales.len() != 4096 * 3
        {
            return Err("moe_w1_absvq4d256_grouped: bad shape".into());
        }
        Self::check_group(tok_ids, z_rot_all.len() / 768)?;
        self.grouped_w1(
            "moe_w1_absvq4d256_grouped_kernel",
            &self.upload(z_rot_all)?,
            tok_ids,
            w1_bytes,
            &self.upload(w1_scales)?,
            Some(&self.cb4d),
        )
    }

    /// Apply one MXFP4 expert to unrotated BF16 rows. Scales are UE8M0.
    pub fn moe_w1_mxfp4_grouped(
        &self,
        z_bf16_all: &[u16],
        tok_ids: &[i32],
        w1_bytes: &[u8],
        w1_scales: &[u8],
    ) -> KResult<Vec<f32>> {
        if z_bf16_all.len() % 768 != 0
            || w1_bytes.len() != 4096 * 384
            || w1_scales.len() != 4096 * 24
        {
            return Err("moe_w1_mxfp4_grouped: bad shape".into());
        }
        Self::check_group(tok_ids, z_bf16_all.len() / 768)?;
        self.grouped_w1(
            "moe_w1_mxfp4_grouped_kernel",
            &self.upload(z_bf16_all)?,
            tok_ids,
            w1_bytes,
            &self.upload(w1_scales)?,
            None,
        )
    }

    fn grouped_w1(
        &self,
        name: &str,
        z: &DeviceBuf,
        tok_ids: &[i32],
        bytes: &[u8],
        scales: &DeviceBuf,
        codebook: Option<&DeviceBuf>,
    ) -> KResult<Vec<f32>> {
        let ids = self.upload(tok_ids)?;
        let w = self.upload(bytes)?;
        let out = DeviceBuf::alloc(tok_ids.len() * 4096 * 4)?;
        let mut args = KernelArgs::new();
        args.push_ptr(z.ptr());
        args.push_ptr(ids.ptr());
        args.push_ptr(w.ptr());
        args.push_ptr(scales.ptr());
        if let Some(cb) = codebook {
            args.push_ptr(cb.ptr());
        }
        args.push_ptr(out.ptr());
        args.push_i32(tok_ids.len() as i32);
        self.run(&self.m_moe, name, (16, 1, 1), (512, 1, 1), &mut args)?;
        self.sync_stream()?;
        self.read(&out, tok_ids.len() * 4096)
    }

    /// Scatter-add weighted outputs of one expert into [tokens,768].
    /// Both h_rot_all [T,4096] and weights [T] follow tok_ids order.
    pub fn moe_w2_absvq8d16_grouped_accum(
        &self,
        h_rot_all: &[f32],
        tok_ids: &[i32],
        weights: &[f32],
        w2_bytes: &[u8],
        w2_scales: &[u16],
        z_out_all: &mut [f32],
    ) -> KResult<()> {
        Self::check_group(tok_ids, z_out_all.len() / 768)?;
        if h_rot_all.len() != tok_ids.len() * 4096
            || weights.len() != tok_ids.len()
            || w2_bytes.len() != 768 * 768
            || w2_scales.len() != 768 * 16
            || z_out_all.len() % 768 != 0
        {
            return Err("moe_w2_absvq8d16_grouped_accum: bad shape".into());
        }
        let h = self.upload(h_rot_all)?;
        let ids = self.upload(tok_ids)?;
        let weights = self.upload(weights)?;
        let w = self.upload(w2_bytes)?;
        let scales = self.upload(w2_scales)?;
        let z = self.upload(z_out_all)?;
        let mut args = KernelArgs::new();
        for buf in [&h, &ids, &weights, &w, &scales, &self.cb8d16, &z] {
            args.push_ptr(buf.ptr());
        }
        args.push_i32(tok_ids.len() as i32);
        self.run(
            &self.m_moe,
            "moe_w2_absvq8d16_grouped_accum_kernel",
            (96, 1, 1),
            (256, 1, 1),
            &mut args,
        )?;
        self.sync_stream()?;
        z_out_all.copy_from_slice(&self.read::<f32>(&z, z_out_all.len())?);
        Ok(())
    }

    /// Non-atomic slot-indexed grouped W2: each routed (token, rank) slot is
    /// written exactly once, making prefill accumulation cache-invariant.
    pub fn moe_w2_absvq8d16_grouped_slots(
        &self,
        h_rot_all: &[f32],
        slot_ids: &[i32],
        weights: &[f32],
        w2_bytes: &[u8],
        w2_scales: &[u16],
        num_slots: usize,
    ) -> KResult<Vec<f32>> {
        let t = slot_ids.len();
        if t == 0
            || num_slots == 0
            || h_rot_all.len() != t * 4096
            || weights.len() != t
            || w2_bytes.len() != 768 * 768
            || w2_scales.len() != 768 * 16
        {
            return Err("moe_w2_absvq8d16_grouped_slots: bad shape".into());
        }
        for &slot in slot_ids {
            if slot < 0 || slot as usize >= num_slots {
                return Err("moe_w2_absvq8d16_grouped_slots: slot out of range".into());
            }
        }
        let h = self.upload(h_rot_all)?;
        let ids = self.upload(slot_ids)?;
        let weights = self.upload(weights)?;
        let w = self.upload(w2_bytes)?;
        let scales = self.upload(w2_scales)?;
        let zeros = vec![0.0f32; num_slots * 768];
        let z = self.upload(&zeros)?;
        let mut args = KernelArgs::new();
        for buf in [&h, &ids, &weights, &w, &scales, &self.cb8d16, &z] {
            args.push_ptr(buf.ptr());
        }
        args.push_i32(t as i32);
        self.run(
            &self.m_moe,
            "moe_w2_absvq8d16_grouped_slots_kernel",
            (96, 1, 1),
            (256, 1, 1),
            &mut args,
        )?;
        self.sync_stream()?;
        self.read(&z, num_slots * 768)
    }

    pub fn moe_w1_absvq4d256(&self, z_rot: &[f32], record: &[u8]) -> KResult<Vec<f32>> {
        self.moe_w1_absvq4d256_single(z_rot, record)
    }

    pub fn moe_w1_mxfp4(&self, z_bf16: &[u16], record: &[u8]) -> KResult<Vec<f32>> {
        self.moe_w1_mxfp4_single(z_bf16, record)
    }

    pub fn moe_w1_absvq8d256(&self, z_rot: &[f32], record: &[u8]) -> KResult<Vec<f32>> {
        self.moe_w1_absvq8d256_single(z_rot, record)
    }

    pub fn moe_w1_absvq4d256_single(&self, z_rot: &[f32], record: &[u8]) -> KResult<Vec<f32>> {
        if z_rot.len() != 768 || record.len() < 4096 * 288 + 4096 * 6 {
            return Err("moe_w1_absvq4d256_single: bad shape".into());
        }
        let zd = self.upload(z_rot)?;
        let rd = self.upload(record)?;
        let out = DeviceBuf::alloc(4096 * 4)?;
        self.moe_w1_absvq4d256_single_dev(&zd, &rd, &out)?;
        self.stream.synchronize()?;
        self.read(&out, 4096)
    }

    pub fn moe_w1_absvq4d256_single_dev(
        &self,
        z_rot: &DeviceBuf,
        record: &DeviceBuf,
        out: &DeviceBuf,
    ) -> KResult<()> {
        let mut a = KernelArgs::new();
        a.push_ptr(z_rot.ptr());
        a.push_ptr(record.ptr());
        a.push_ptr(self.cb4d.ptr());
        a.push_ptr(out.ptr());
        self.run(
            &self.m_moe,
            "moe_w1_absvq4d256_single_kernel",
            (16, 1, 1),
            (256, 1, 1),
            &mut a,
        )
    }

    pub fn moe_w1_absvq4d256_multi(
        &self,
        z_rot: &[f32],
        records: &[&DeviceBuf],
        m: usize,
        e: usize,
    ) -> KResult<Vec<f32>> {
        if z_rot.len() != m * 768 || records.len() != m * e {
            return Err("moe_w1_absvq4d256_multi: bad shape".into());
        }
        let zd = self.upload(z_rot)?;
        let addrs: Vec<u64> = records.iter().map(|r| r.ptr()).collect();
        let ad = self.upload(&addrs)?;
        let out = DeviceBuf::alloc(m * e * 4096 * 4)?;
        let mut a = KernelArgs::new();
        a.push_ptr(zd.ptr());
        a.push_ptr(ad.ptr());
        a.push_ptr(self.cb4d.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(m as i32);
        a.push_i32(e as i32);
        self.run(
            &self.m_moe,
            "moe_w1_absvq4d256_multi_kernel",
            (16, e as u32, m as u32),
            (256, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&out, m * e * 4096)
    }

    pub fn moe_w1_mxfp4_single(&self, z_bf16: &[u16], record: &[u8]) -> KResult<Vec<f32>> {
        if z_bf16.len() != 768 || record.len() < 4096 * 384 + 4096 * 24 {
            return Err("moe_w1_mxfp4_single: bad shape".into());
        }
        let zd = self.upload(z_bf16)?;
        let rd = self.upload(record)?;
        let out = DeviceBuf::alloc(4096 * 4)?;
        let mut a = KernelArgs::new();
        a.push_ptr(zd.ptr());
        a.push_ptr(rd.ptr());
        a.push_ptr(out.ptr());
        self.run(
            &self.m_moe,
            "moe_w1_mxfp4_single_kernel",
            (16, 1, 1),
            (256, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&out, 4096)
    }

    pub fn moe_w1_mxfp4_multi(
        &self,
        z_bf16: &[u16],
        records: &[&DeviceBuf],
        m: usize,
        e: usize,
    ) -> KResult<Vec<f32>> {
        if z_bf16.len() != m * 768 || records.len() != m * e {
            return Err("moe_w1_mxfp4_multi: bad shape".into());
        }
        let zd = self.upload(z_bf16)?;
        let addrs: Vec<u64> = records.iter().map(|r| r.ptr()).collect();
        let ad = self.upload(&addrs)?;
        let out = DeviceBuf::alloc(m * e * 4096 * 4)?;
        let mut a = KernelArgs::new();
        a.push_ptr(zd.ptr());
        a.push_ptr(ad.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(m as i32);
        a.push_i32(e as i32);
        self.run(
            &self.m_moe,
            "moe_w1_mxfp4_multi_kernel",
            (16, e as u32, m as u32),
            (256, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&out, m * e * 4096)
    }

    pub fn moe_w1_absvq8d256_single(&self, z_rot: &[f32], record: &[u8]) -> KResult<Vec<f32>> {
        if z_rot.len() != 768 || record.len() < 4096 * 192 + 4096 * 6 {
            return Err("moe_w1_absvq8d256_single: bad shape".into());
        }
        let zd = self.upload(z_rot)?;
        let rd = self.upload(record)?;
        let out = DeviceBuf::alloc(4096 * 4)?;
        let mut a = KernelArgs::new();
        a.push_ptr(zd.ptr());
        a.push_ptr(rd.ptr());
        a.push_ptr(self.cb8d256.ptr());
        a.push_ptr(out.ptr());
        self.run(
            &self.m_moe,
            "moe_w1_absvq8d256_single_kernel",
            (16, 1, 1),
            (256, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&out, 4096)
    }

    pub fn moe_w1_absvq8d256_multi(
        &self,
        z_rot: &[f32],
        records: &[&DeviceBuf],
        m: usize,
        e: usize,
    ) -> KResult<Vec<f32>> {
        if z_rot.len() != m * 768 || records.len() != m * e {
            return Err("moe_w1_absvq8d256_multi: bad shape".into());
        }
        let zd = self.upload(z_rot)?;
        let addrs: Vec<u64> = records.iter().map(|r| r.ptr()).collect();
        let ad = self.upload(&addrs)?;
        let out = DeviceBuf::alloc(m * e * 4096 * 4)?;
        let mut a = KernelArgs::new();
        a.push_ptr(zd.ptr());
        a.push_ptr(ad.ptr());
        a.push_ptr(self.cb8d256.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(m as i32);
        a.push_i32(e as i32);
        self.run(
            &self.m_moe,
            "moe_w1_absvq8d256_multi_kernel",
            (16, e as u32, m as u32),
            (256, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&out, m * e * 4096)
    }

    pub fn moe_w2_absvq8d16_accum(
        &self,
        h_rot: &[f32],
        record: &DeviceBuf,
        w2_weight_off: usize,
        w2_scale_off: usize,
        weight: f32,
        z_out: &mut [f32],
    ) -> KResult<()> {
        if h_rot.len() != 4096 || z_out.len() != 768 {
            return Err("moe_w2_absvq8d16_accum: bad shape".into());
        }
        let hd = self.upload(h_rot)?;
        let zd = self.upload(z_out)?;
        let mut a = KernelArgs::new();
        a.push_ptr(hd.ptr());
        a.push_ptr(record.ptr());
        a.push_i32(w2_weight_off as i32);
        a.push_i32(w2_scale_off as i32);
        a.push_f32(weight);
        a.push_ptr(self.cb8d16.ptr());
        a.push_ptr(zd.ptr());
        self.run(
            &self.m_moe,
            "moe_w2_absvq8d16_accum_kernel",
            (96, 1, 1),
            (256, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        let out: Vec<f32> = self.read(&zd, 768)?;
        z_out.copy_from_slice(&out);
        Ok(())
    }

    pub fn moe_w2_absvq8d16_accum_multi(
        &self,
        h_rots: &[&[f32]],
        records: &[&DeviceBuf],
        weights: &[f32],
        w2_weight_off: usize,
        w2_scale_off: usize,
        z_out: &mut [f32],
        add_existing: bool,
    ) -> KResult<()> {
        let e = h_rots.len();
        if e == 0 || records.len() != e || weights.len() != e || z_out.len() != 768 {
            return Err("moe_w2_absvq8d16_accum_multi: bad shape".into());
        }
        let mut h_bufs = Vec::with_capacity(e);
        for h in h_rots {
            if h.len() != 4096 {
                return Err("moe_w2_absvq8d16_accum_multi: h len".into());
            }
            h_bufs.push(self.upload(*h)?);
        }
        let h_addrs: Vec<u64> = h_bufs.iter().map(|b| b.ptr()).collect();
        let r_addrs: Vec<u64> = records.iter().map(|r| r.ptr()).collect();
        let ha = self.upload(&h_addrs)?;
        let ra = self.upload(&r_addrs)?;
        let wd = self.upload(weights)?;
        let zd = self.upload(z_out)?;
        let mut a = KernelArgs::new();
        a.push_ptr(ha.ptr());
        a.push_ptr(ra.ptr());
        a.push_ptr(wd.ptr());
        a.push_i32(e as i32);
        a.push_i32(w2_weight_off as i32);
        a.push_i32(w2_scale_off as i32);
        a.push_ptr(self.cb8d16.ptr());
        a.push_ptr(zd.ptr());
        a.push_i32(if add_existing { 1 } else { 0 });
        self.run(
            &self.m_moe,
            "moe_w2_absvq8d16_accum_multi_kernel",
            (96, 1, 1),
            (256, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        let out: Vec<f32> = self.read(&zd, 768)?;
        z_out.copy_from_slice(&out);
        Ok(())
    }

    pub fn mxfp4_quantize_vec(
        &self,
        z_bf16: &[u16],
        rows: usize,
        dim: usize,
    ) -> KResult<(Vec<u8>, Vec<u8>)> {
        if dim % 32 != 0 || z_bf16.len() != rows * dim {
            return Err("mxfp4_quantize_vec: bad shape".into());
        }
        let zd = self.upload(z_bf16)?;
        let bq = DeviceBuf::alloc(rows * (dim / 2))?;
        let bs = DeviceBuf::alloc(rows * (dim / 32))?;
        self.mxfp4_quantize_vec_dev(&zd, &bq, &bs, rows, dim)?;
        self.stream.synchronize()?;
        Ok((
            self.read(&bq, rows * (dim / 2))?,
            self.read(&bs, rows * (dim / 32))?,
        ))
    }

    pub fn mxfp4_quantize_vec_dev(
        &self,
        z: &DeviceBuf,
        bq: &DeviceBuf,
        bs: &DeviceBuf,
        rows: usize,
        dim: usize,
    ) -> KResult<()> {
        let mut a = KernelArgs::new();
        a.push_ptr(z.ptr());
        a.push_ptr(bq.ptr());
        a.push_ptr(bs.ptr());
        a.push_i32(rows as i32);
        a.push_i32(dim as i32);
        self.run(
            &self.m_moe,
            "mxfp4_quantize_vec_kernel",
            ((rows * (dim / 32)) as u32, 1, 1),
            (32, 1, 1),
            &mut a,
        )
    }

    pub fn moe_w1_mxfp4_omma_dev(
        &self,
        record: &DeviceBuf,
        z_bq: &DeviceBuf,
        z_bs: &DeviceBuf,
        out: &DeviceBuf,
        m: usize,
    ) -> KResult<()> {
        let mut a = KernelArgs::new();
        a.push_ptr(record.ptr());
        a.push_ptr(z_bq.ptr());
        a.push_ptr(z_bs.ptr());
        a.push_ptr(out.ptr());
        a.push_i32(m as i32);
        self.run(
            &self.m_moe,
            "moe_w1_mxfp4_omma_kernel",
            (16, ceil_div(m, 8).max(1), 1),
            (256, 1, 1),
            &mut a,
        )
    }

    pub fn moe_w1_mxfp4_omma(&self, z_bf16: &[u16], record: &[u8]) -> KResult<Vec<f32>> {
        if z_bf16.len() % 768 != 0 || record.len() < 4096 * 384 + 4096 * 24 {
            return Err("moe_w1_mxfp4_omma: bad shape".into());
        }
        let m = z_bf16.len() / 768;
        let rd = self.upload(record)?;
        let zd = self.upload(z_bf16)?;
        let bq = DeviceBuf::alloc(m * 384)?;
        let bs = DeviceBuf::alloc(m * 24)?;
        self.mxfp4_quantize_vec_dev(&zd, &bq, &bs, m, 768)?;
        let out = DeviceBuf::alloc(m * 4096 * 4)?;
        self.moe_w1_mxfp4_omma_dev(&rd, &bq, &bs, &out, m)?;
        self.stream.synchronize()?;
        self.read(&out, m * 4096)
    }

    // -----------------------------------------------------------------------
    // gdp.cu
    // -----------------------------------------------------------------------

    pub fn gdp_conv1d_silu(
        &self,
        mixed_qkv: &[u16],
        conv_w: &[u16],
        state: &mut [f32],
        mut snapshots: Option<&mut [f32]>,
        rows: usize,
        channels: usize,
    ) -> KResult<Vec<u16>> {
        if mixed_qkv.len() != rows * channels
            || conv_w.len() != channels * 4
            || state.len() != channels * 3
        {
            return Err("gdp_conv1d_silu: bad shape".into());
        }
        if let Some(s) = snapshots.as_ref() {
            if s.len() != rows * channels * 3 {
                return Err("gdp_conv1d_silu: snapshot shape".into());
            }
        }
        let xd = self.upload(mixed_qkv)?;
        let wd = self.upload(conv_w)?;
        let out = DeviceBuf::alloc(rows * channels * 2)?;
        let stated = self.upload(state)?;
        let snap = match snapshots.as_deref_mut() {
            Some(s) => Some((self.upload(&*s)?, s.len())),
            None => None,
        };
        let mut a = KernelArgs::new();
        a.push_ptr(xd.ptr());
        a.push_ptr(wd.ptr());
        a.push_ptr(out.ptr());
        a.push_ptr(stated.ptr());
        a.push_ptr(snap.as_ref().map_or(0, |(b, _)| b.ptr()));
        a.push_i32(rows as i32);
        a.push_i32(channels as i32);
        let (kernel, tiles) = if snap.is_none() && rows > 16 {
            ("gdp_conv1d_silu_tiled_kernel", ceil_div(rows, 16))
        } else {
            ("gdp_conv1d_silu_kernel", 1)
        };
        self.run(
            &self.m_gdp,
            kernel,
            (ceil_div(channels, 256), tiles, 1),
            (256, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        let new_state: Vec<f32> = self.read(&stated, channels * 3)?;
        state.copy_from_slice(&new_state);
        if let (Some((buf, len)), Some(dst)) = (snap, snapshots) {
            let data: Vec<f32> = self.read(&buf, len)?;
            dst.copy_from_slice(&data);
        }
        self.read(&out, rows * channels)
    }

    pub fn gdp_state_snapshot(&self, state: &[f32]) -> KResult<Vec<f32>> {
        self.gdp_state_copy(state)
    }

    pub fn gdp_state_restore(&self, snapshot: &[f32]) -> KResult<Vec<f32>> {
        self.gdp_state_copy(snapshot)
    }

    fn gdp_state_copy(&self, src: &[f32]) -> KResult<Vec<f32>> {
        let sd = self.upload(src)?;
        let dd = DeviceBuf::alloc(src.len() * 4)?;
        let mut a = KernelArgs::new();
        a.push_ptr(sd.ptr());
        a.push_ptr(dd.ptr());
        a.push_i32(src.len() as i32);
        self.run(
            &self.m_gdp,
            "gdp_state_copy_kernel",
            (ceil_div(src.len(), 256).max(1), 1, 1),
            (256, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        self.read(&dd, src.len())
    }

    pub fn gdp_delta_h3_gate_norm(
        &self,
        q: &[u16],
        k: &[u16],
        v: &[u16],
        gate_raw: &[u16],
        decay: &[f32],
        beta: &[f32],
        a_log: &[u16],
        dt_bias: &[u16],
        o_norm: &[u16],
        state: &mut [f32],
        mut snapshots: Option<&mut [f32]>,
        rows: usize,
    ) -> KResult<Vec<u16>> {
        if q.len() != rows * 24 * 128
            || k.len() != rows * 24 * 3 * 128
            || v.len() != rows * 24 * 3 * 64
            || gate_raw.len() != rows * 24 * 64
            || decay.len() != rows * 24
            || beta.len() != rows * 24 * 3
            || a_log.len() != 24
            || dt_bias.len() != 24
            || o_norm.len() != 24 * 64
            || state.len() != 24 * 64 * 128
        {
            return Err("gdp_delta_h3_gate_norm: bad shape".into());
        }
        if let Some(s) = snapshots.as_ref() {
            if s.len() != rows * 24 * 64 * 128 {
                return Err("gdp_delta_h3_gate_norm: snapshot shape".into());
            }
        }
        let qd = self.upload(q)?;
        let kd = self.upload(k)?;
        let vd = self.upload(v)?;
        let gd = self.upload(gate_raw)?;
        let decd = self.upload(decay)?;
        let betad = self.upload(beta)?;
        let ad = self.upload(a_log)?;
        let dtd = self.upload(dt_bias)?;
        let ond = self.upload(o_norm)?;
        let stated = self.upload(state)?;
        let out = DeviceBuf::alloc(rows * 24 * 64 * 2)?;
        let snap = match snapshots.as_deref_mut() {
            Some(s) => Some((self.upload(&*s)?, s.len())),
            None => None,
        };
        use RawArg::*;
        self.raw_launch(
            RawModule::Gdp, "gdp_delta_h3_gate_norm_kernel",
            &[
                Ptr(qd.ptr()), Ptr(kd.ptr()), Ptr(vd.ptr()), Ptr(gd.ptr()),
                Ptr(decd.ptr()), Ptr(betad.ptr()), Ptr(ad.ptr()), Ptr(dtd.ptr()),
                Ptr(ond.ptr()), Ptr(stated.ptr()), Ptr(snap.as_ref().map_or(0, |(b, _)| b.ptr())),
                Ptr(out.ptr()), I32(rows as i32),
            ],
            (24, 1, 1), (256, 1, 1),
        )?;
        self.stream.synchronize()?;
        let new_state: Vec<f32> = self.read(&stated, state.len())?;
        state.copy_from_slice(&new_state);
        if let (Some((buf, len)), Some(dst)) = (snap, snapshots) {
            let data: Vec<f32> = self.read(&buf, len)?;
            dst.copy_from_slice(&data);
        }
        self.read(&out, rows * 24 * 64)
    }

    // -----------------------------------------------------------------------
    // dsa.cu
    // -----------------------------------------------------------------------

    pub fn dsa_kv_append_nvfp4(
        &self,
        k: &[u16],
        v: &[u16],
        k_q: &mut [u8],
        k_s: &mut [u16],
        v_q: &mut [u8],
        v_s: &mut [u16],
        pos0: usize,
        rows: usize,
    ) -> KResult<()> {
        let cap = k_q.len() / 128;
        if k.len() != rows * 256
            || v.len() != rows * 256
            || k_q.len() != cap * 128
            || k_s.len() != cap * 16
            || v_q.len() != cap * 128
            || v_s.len() != cap * 16
            || pos0 + rows > cap
        {
            return Err("dsa_kv_append_nvfp4: bad shape".into());
        }
        let kd = self.upload(k)?;
        let vd = self.upload(v)?;
        let kqd = self.upload(k_q)?;
        let ksd = self.upload(k_s)?;
        let vqd = self.upload(v_q)?;
        let vsd = self.upload(v_s)?;
        let mut a = KernelArgs::new();
        a.push_ptr(kd.ptr());
        a.push_ptr(vd.ptr());
        a.push_ptr(kqd.ptr());
        a.push_ptr(ksd.ptr());
        a.push_ptr(vqd.ptr());
        a.push_ptr(vsd.ptr());
        a.push_i32(pos0 as i32);
        a.push_i32(rows as i32);
        self.run(
            &self.m_dsa,
            "dsa_kv_append_nvfp4_kernel",
            (rows as u32, 1, 1),
            (64, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        let nkq: Vec<u8> = self.read(&kqd, k_q.len())?;
        let nks: Vec<u16> = self.read(&ksd, k_s.len())?;
        let nvq: Vec<u8> = self.read(&vqd, v_q.len())?;
        let nvs: Vec<u16> = self.read(&vsd, v_s.len())?;
        k_q.copy_from_slice(&nkq);
        k_s.copy_from_slice(&nks);
        v_q.copy_from_slice(&nvq);
        v_s.copy_from_slice(&nvs);
        Ok(())
    }

    /// FP8 indexer K cache: packed 132-byte rows (128 FP8 bytes + 4-byte F32 scale).
    pub fn dsa_indexer_k_append_fp8(
        &self,
        kw: &[u16],
        k_norm_w: &[u16],
        k_norm_b: &[u16],
        k_cache: &mut [u8],
        pos0: usize,
        rows: usize,
    ) -> KResult<()> {
        let cap = k_cache.len() / 132;
        if kw.len() != rows * 132
            || k_norm_w.len() != 128
            || k_norm_b.len() != 128
            || k_cache.len() != cap * 132
            || pos0 + rows > cap
        {
            return Err("dsa_indexer_k_append_fp8: bad shape".into());
        }
        let kwd = self.upload(kw)?;
        let nwd = self.upload(k_norm_w)?;
        let nbd = self.upload(k_norm_b)?;
        let kcd = self.upload(k_cache)?;
        let mut a = KernelArgs::new();
        a.push_ptr(kwd.ptr());
        a.push_ptr(nwd.ptr());
        a.push_ptr(nbd.ptr());
        a.push_ptr(kcd.ptr());
        a.push_i32(pos0 as i32);
        a.push_i32(rows as i32);
        self.run(
            &self.m_dsa,
            "dsa_indexer_k_append_fp8_kernel",
            (rows as u32, 1, 1),
            (32, 1, 1),
            &mut a,
        )?;
        self.stream.synchronize()?;
        let nf: Vec<u8> = self.read(&kcd, k_cache.len())?;
        k_cache.copy_from_slice(&nf);
        Ok(())
    }

    /// k_cache is packed [n_keys, 132] bytes (128 FP8 + F32 scale).
    pub fn dsa_indexer_scores_fp8(
        &self,
        q_idx: &[u16],
        w_h: &[u16],
        k_cache: &[u8],
        n_keys: usize,
        q_pos: usize,
    ) -> KResult<Vec<f32>> {
        if q_idx.len() != 4 * 128 || w_h.len() != 4 || k_cache.len() != n_keys * 132 {
            return Err("dsa_indexer_scores_fp8: bad shape".into());
        }
        let qd = self.upload(q_idx)?;
        let wd = self.upload(w_h)?;
        let kd = self.upload(k_cache)?;
        let out = DeviceBuf::alloc(n_keys * 4)?;
        self.raw_launch(
            RawModule::Dsa,
            "dsa_indexer_scores_fp8_kernel",
            &[
                RawArg::Ptr(qd.ptr()), RawArg::Ptr(wd.ptr()), RawArg::Ptr(kd.ptr()),
                RawArg::I32(n_keys as i32), RawArg::I32(q_pos as i32), RawArg::Ptr(out.ptr()),
            ],
            (ceil_div(n_keys, 32), 1, 1),
            (256, 1, 1),
        )?;
        self.stream.synchronize()?;
        self.read(&out, n_keys)
    }

    /// Score 1..=32 consecutive queries starting at pos0. Each row has
    /// four 128-wide BF16 heads and four BF16 head weights. The result
    /// includes the self score (+MAX) and masks future keys and padding (-MAX).
    pub fn dsa_indexer_scores_fp8_batched(
        &self,
        q_idx: &[u16],
        w_h: &[u16],
        k_cache: &[u8],
        pos0: usize,
        stride: usize,
    ) -> KResult<Vec<f32>> {
        let rows = q_idx.len() / 512;
        let n_keys = k_cache.len() / 132;
        if !(1..=32).contains(&rows)
            || q_idx.len() != rows * 512
            || w_h.len() != rows * 4
            || k_cache.len() != n_keys * 132
            || stride < n_keys
            || stride > i32::MAX as usize
            || pos0.checked_add(rows).is_none_or(|end| end > n_keys)
        {
            return Err("dsa_indexer_scores_fp8_batched: bad shape or position".into());
        }
        let q = self.upload(q_idx)?;
        let w = self.upload(w_h)?;
        let keys = self.upload(k_cache)?;
        let out = DeviceBuf::alloc(rows * stride * 4)?;
        self.raw_launch(
            RawModule::Dsa,
            "dsa_indexer_scores_fp8_batched_kernel",
            &[
                RawArg::Ptr(q.ptr()),
                RawArg::Ptr(w.ptr()),
                RawArg::Ptr(keys.ptr()),
                RawArg::I32(n_keys as i32),
                RawArg::I32(pos0 as i32),
                RawArg::I32(rows as i32),
                RawArg::I32(stride as i32),
                RawArg::Ptr(out.ptr()),
            ],
            (ceil_div(stride, 32), 1, 1),
            (256, 1, 1),
        )?;
        self.sync_stream()?;
        self.read(&out, rows * stride)
    }

    pub fn dsa_indexer_topk2048(&self, scores: &[f32], topk: usize) -> KResult<Vec<i32>> {
        if scores.len() <= topk {
            return Ok(Vec::new());
        }
        let sd = self.upload(scores)?;
        let out = DeviceBuf::alloc(topk * 4)?;
        self.raw_launch(
            RawModule::Dsa,
            "dsa_indexer_topk2048_kernel",
            &[
                RawArg::Ptr(sd.ptr()), RawArg::I32(scores.len() as i32),
                RawArg::I32(topk as i32), RawArg::Ptr(out.ptr()),
            ],
            (1, 1, 1),
            (256, 1, 1),
        )?;
        self.stream.synchronize()?;
        self.read(&out, topk)
    }

    /// Select from consecutive causal prefixes of [queries, stride].
    /// Dense rows have no index list and are represented by -1 in the result.
    pub fn dsa_indexer_topk2048_batched(
        &self,
        scores: &[f32],
        stride: usize,
        pos0: usize,
        queries: usize,
        topk: usize,
    ) -> KResult<Vec<i32>> {
        if !(1..=16).contains(&queries)
            || !(1..=2048).contains(&topk)
            || stride > i32::MAX as usize
            || pos0.checked_add(queries).is_none_or(|end| end > stride)
            || scores.len() != queries * stride
        {
            return Err("dsa_indexer_topk2048_batched: bad shape or position".into());
        }
        let sd = self.upload(scores)?;
        let out = self.upload(&vec![-1i32; queries * topk])?;
        self.raw_launch(
            RawModule::Dsa,
            "dsa_indexer_topk2048_batched_kernel",
            &[
                RawArg::Ptr(sd.ptr()), RawArg::I32(stride as i32), RawArg::I32(pos0 as i32),
                RawArg::I32(queries as i32), RawArg::I32(topk as i32), RawArg::Ptr(out.ptr()),
            ],
            (queries as u32, 1, 1),
            (1024, 1, 1),
        )?;
        self.sync_stream()?;
        self.read(&out, queries * topk)
    }

    /// [queries, 4096] causal attention. Only rows past the dense boundary
    /// consume indices. Use min(48, 192 / queries) splits on the 5070.
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_attn_nvfp4_batched(
        &self,
        q: &[u16],
        k_q: &[u8],
        k_s: &[u16],
        v_q: &[u8],
        v_s: &[u16],
        indices: Option<&[i32]>,
        pos0: usize,
        splits: usize,
    ) -> KResult<Vec<u16>> {
        let rows = q.len() / 4096;
        let cap = k_q.len() / 128;
        if !(1..=16).contains(&rows) || q.len() != rows * 4096
            || !(1..=48).contains(&splits) || rows * splits > DSA_MAX_PARTIALS
            || cap > i32::MAX as usize / 32
            || pos0.checked_add(rows).is_none_or(|end| end > cap)
            || k_q.len() != cap * 128 || v_q.len() != cap * 128
            || k_s.len() != cap * 16 || v_s.len() != cap * 16
        {
            return Err("dsa_mqa_attn_nvfp4_batched: bad shape, splits or position".into());
        }
        let idx = if pos0 + rows > 2048 {
            let list = indices.ok_or("missing sparse indices")?;
            if list.len() != rows * 2048 || list.chunks_exact(2048).enumerate().any(|(t, row)| {
                pos0 + t >= 2048 && row.iter().any(|&i| i > (pos0 + t) as i32)
            }) {
                return Err("dsa_mqa_attn_nvfp4_batched: invalid causal indices".into());
            }
            Some(self.upload(list)?)
        } else {
            None
        };
        let qd = self.upload(q)?;
        let kqd = self.upload(k_q)?;
        let ksd = self.upload(k_s)?;
        let vqd = self.upload(v_q)?;
        let vsd = self.upload(v_s)?;
        let out = DeviceBuf::alloc(q.len() * 2)?;
        let partials = RawArg::Ptr(self.dsa_partials.ptr());
        self.raw_launch(
            RawModule::Dsa,
            "dsa_mqa_attn_nvfp4_batched_split_kernel",
            &[
                RawArg::Ptr(qd.ptr()), RawArg::Ptr(kqd.ptr()), RawArg::Ptr(ksd.ptr()),
                RawArg::Ptr(vqd.ptr()), RawArg::Ptr(vsd.ptr()),
                RawArg::Ptr(idx.as_ref().map_or(0, DeviceBuf::ptr)),
                RawArg::I32(pos0 as i32), partials,
            ],
            (splits as u32, rows as u32, 1),
            (128, 1, 1),
        )?;
        self.raw_launch(
            RawModule::Dsa,
            "dsa_mqa_attn_nvfp4_batched_merge_kernel",
            &[partials, RawArg::I32(splits as i32), RawArg::Ptr(out.ptr())],
            (if splits > 16 { 128 } else { 16 }, rows as u32, 1),
            (256, 1, 1),
        )?;
        self.sync_stream()?;
        self.read(&out, q.len())
    }

    /// Q and output are [rows, 16, 256]. Each row uses the first n_attend
    /// keys or its own [n_attend] index list. Negative indices are masked.
    pub fn dsa_mqa_attn_nvfp4(
        &self,
        q: &[u16],
        k_q: &[u8],
        k_s: &[u16],
        v_q: &[u8],
        v_s: &[u16],
        indices: Option<&[i32]>,
        n_attend: usize,
    ) -> KResult<Vec<u16>> {
        let rows = q.len() / (16 * 256);
        if rows == 0 || q.len() != rows * 16 * 256 {
            return Err("dsa_mqa_attn_nvfp4: bad q shape".into());
        }
        let cap = k_q.len() / 128;
        if k_q.len() != cap * 128 || k_s.len() != cap * 16 || v_q.len() != cap * 128 || v_s.len() != cap * 16 {
            return Err("dsa_mqa_attn_nvfp4: bad kv cache shape".into());
        }
        if let Some(idx) = indices {
            if idx.len() != rows * n_attend {
                return Err("dsa_mqa_attn_nvfp4: indices len".into());
            }
        }
        let qd = self.upload(q)?;
        let kqd = self.upload(k_q)?;
        let ksd = self.upload(k_s)?;
        let vqd = self.upload(v_q)?;
        let vsd = self.upload(v_s)?;
        let idxd = match indices {
            Some(idx) => Some(self.upload(idx)?),
            None => None,
        };
        let out = DeviceBuf::alloc(q.len() * 2)?;
        // grid.y is limited to 65,535 even for a longer prefill.
        const MAX_ROWS: usize = u16::MAX as usize;
        for first in (0..rows).step_by(MAX_ROWS) {
            let offset = (first * 16 * 256 * 2) as u64;
            let indices = idxd.as_ref().map_or(0, |b| b.ptr() + (first * n_attend * 4) as u64);
            self.raw_launch(
                RawModule::Dsa,
                "dsa_mqa_attn_nvfp4_kernel",
                &[
                    RawArg::Ptr(qd.ptr() + offset),
                    RawArg::Ptr(kqd.ptr()),
                    RawArg::Ptr(ksd.ptr()),
                    RawArg::Ptr(vqd.ptr()),
                    RawArg::Ptr(vsd.ptr()),
                    RawArg::Ptr(indices),
                    RawArg::I32(n_attend as i32),
                    RawArg::Ptr(out.ptr() + offset),
                ],
                (16, (rows - first).min(MAX_ROWS) as u32, 1),
                (32, 1, 1),
            )?;
        }
        self.stream.synchronize()?;
        self.read(&out, q.len())
    }

    // -----------------------------------------------------------------------
    // sample.cu
    // -----------------------------------------------------------------------

    fn sample_max(&self, logits: u64, n: i32, rows: u32, id: u64, mx: u64) -> KResult<()> {
        use RawArg::*;
        let s = self.sample_scratch.ptr();
        self.raw_launch(
            RawModule::Sample, "gpu_argmax_f32_kernel",
            &[Ptr(logits), I32(n), Ptr(s), Ptr(s + 16 * u64::from(ARGMAX_BLOCKS))],
            (ARGMAX_BLOCKS, rows, 1), (256, 1, 1),
        )?;
        if id != 0 {
            self.raw_launch(
                RawModule::Sample, "gpu_argmax_merge_kernel", &[Ptr(s), Ptr(id), Ptr(mx)],
                (1, 1, 1), (32, 1, 1),
            )?;
        }
        Ok(())
    }

    // A null token requests just the denominator, not a random draw.
    #[allow(clippy::too_many_arguments)]
    fn sample_cdf(
        &self, probs: u64, n: usize, rows: u32, top_p: f32,
        seed: u64, counter: u64, token: u64, k: usize,
    ) -> KResult<()> {
        use RawArg::*;
        let s = self.sample_scratch.ptr();
        let width = n.div_ceil(2048).next_multiple_of(32).max(64);
        let chunks = ceil_div(n, width);
        self.raw_launch(
            RawModule::Sample, "gpu_sample_top_p_kernel",
            &[Ptr(probs), I32(n as i32), F32(top_p), Ptr(s)],
            (chunks, rows, 1), (256, 1, 1),
        )?;
        self.raw_launch(
            RawModule::Sample, "gpu_sample_from_probs_kernel",
            &[Ptr(probs), I32(n as i32), Ptr(s)],
            (chunks.div_ceil(32), rows, 1), (32, 1, 1),
        )?;
        let mut a = KernelArgs::from_raw(&[Ptr(probs), I32(n as i32), Ptr(s)]);
        a.push_u64(seed);
        a.push_u64(counter);
        a.push_ptr(token);
        a.push_i32(k as i32);
        self.run(&self.m_sample, "gpu_cdf_finish_kernel", (1, rows, 1), (256, 1, 1), &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_distribution(
        &self, logits: u64, probs: u64, n: usize, rows: u32, temp: f32, top_p: f32,
        draw: Option<(u64, u64, u64)>,
    ) -> KResult<()> {
        use RawArg::*;
        let s = self.sample_scratch.ptr();
        self.sample_max(logits, n as i32, rows, 0, 0)?;
        self.raw_launch(
            RawModule::Sample, "gpu_logits_to_probs_kernel",
            &[Ptr(logits), Ptr(probs), I32(n as i32), F32(temp), F32(top_p), Ptr(s)],
            (128, rows, 1), (256, 1, 1),
        )?;
        let cutoff = if temp <= 0.0 || top_p <= 0.0 { 1.0 } else { top_p };
        if cutoff < 1.0 {
            for digit in 0..6 {
                self.raw_launch(
                    RawModule::Sample, "gpu_top_p_digit_kernel",
                    &[Ptr(probs), I32(n as i32), F32(cutoff), Ptr(s), I32(digit)],
                    (64, rows, 1), (128, 1, 1),
                )?;
            }
        }
        let (seed, counter, token) = draw.unwrap_or_default();
        self.sample_cdf(probs, n, rows, cutoff, seed, counter, token, 0)?;
        if draw.is_none() {
            self.raw_launch(
                RawModule::Sample, "gpu_normalize_kernel",
                &[Ptr(probs), I32(n as i32), Ptr(s)], (128, rows, 1), (256, 1, 1),
            )?;
        }
        Ok(())
    }

    pub fn gpu_argmax_f32(&self, logits: &[f32]) -> KResult<(u32, f32)> {
        if logits.is_empty() {
            return Err("gpu_argmax_f32: empty".into());
        }
        let ld = self.upload(logits)?;
        let id = DeviceBuf::alloc(4)?;
        let mx = DeviceBuf::alloc(4)?;
        self.raw_launch(
            RawModule::Sample, "gpu_argmax_f32_kernel",
            &[RawArg::Ptr(ld.ptr()), RawArg::I32(logits.len() as i32),
              RawArg::Ptr(id.ptr()), RawArg::Ptr(mx.ptr())],
            (1, 1, 1), (256, 1, 1),
        )?;
        self.stream.synchronize()?;
        let ids: Vec<u32> = self.read(&id, 1)?;
        let maxv: Vec<f32> = self.read(&mx, 1)?;
        Ok((ids[0], maxv[0]))
    }

    pub fn gpu_sample_top_p(
        &self,
        logits: &[f32],
        temperature: f32,
        top_p: f32,
        seed: u64,
        counter: u64,
    ) -> KResult<u32> {
        if logits.is_empty() {
            return Err("gpu_sample_top_p: empty".into());
        }
        let ld = self.upload(logits)?;
        let tok = DeviceBuf::alloc(4)?;
        if temperature <= 0.0 || top_p <= 0.0 {
            self.sample_max(ld.ptr(), logits.len() as i32, 1, tok.ptr(), 0)?;
        } else {
            let probs = DeviceBuf::alloc(logits.len() * 4)?;
            self.sample_distribution(ld.ptr(), probs.ptr(), logits.len(), 1, temperature, top_p,
                                     Some((seed, counter, tok.ptr())))?;
        }
        self.stream.synchronize()?;
        let ids: Vec<u32> = self.read(&tok, 1)?;
        Ok(ids[0])
    }

    /// Normalized distribution (temperature + exact top-p semantics) matching
    /// gpu_sample_top_p_kernel's logits -> probs computation.
    pub fn gpu_logits_to_probs(
        &self,
        logits: &[f32],
        temperature: f32,
        top_p: f32,
    ) -> KResult<Vec<f32>> {
        if logits.is_empty() {
            return Err("gpu_logits_to_probs: empty".into());
        }
        let ld = self.upload(logits)?;
        let probs = DeviceBuf::alloc(logits.len() * 4)?;
        self.sample_distribution(ld.ptr(), probs.ptr(), logits.len(), 1, temperature, top_p, None)?;
        self.sync_stream()?;
        self.read(&probs, logits.len())
    }

    /// Sample one token from a normalized probability distribution.
    pub fn gpu_sample_from_probs(
        &self,
        probs: &[f32],
        seed: u64,
        counter: u64,
    ) -> KResult<u32> {
        if probs.is_empty() {
            return Err("gpu_sample_from_probs: empty".into());
        }
        let pd = self.upload(probs)?;
        let tok = DeviceBuf::alloc(4)?;
        self.sample_cdf(pd.ptr(), probs.len(), 1, 1.0, seed, counter, tok.ptr(), 0)?;
        self.sync_stream()?;
        let ids: Vec<u32> = self.read(&tok, 1)?;
        Ok(ids[0])
    }

    /// Run GPU speculative verify + residual correction + bonus sampling.
    /// `logits_rows` is [(k+1), n] and `draft_probs` is [k, n] normalized.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_spec_verify(
        &self,
        logits_rows: &[f32],
        k: usize,
        draft_probs: &[f32],
        drafts: &[u32],
        temperature: f32,
        top_p: f32,
        seed: u64,
        round_counter: u64,
    ) -> KResult<(u32, u32)> {
        if k == 0 || k > 3 || drafts.len() != k || draft_probs.len() % k != 0 {
            return Err("gpu_spec_verify: bad shape".into());
        }
        let n = draft_probs.len() / k;
        if n == 0 || logits_rows.len() != (k + 1) * n {
            return Err("gpu_spec_verify: logits/draft probs shape mismatch".into());
        }
        if drafts.iter().any(|&d| d as usize >= n) {
            return Err("gpu_spec_verify: draft out of bounds".into());
        }
        let ld = self.upload(logits_rows)?;
        let qd = self.upload(draft_probs)?;
        let probs = DeviceBuf::alloc(logits_rows.len() * 4)?;
        let ws = DeviceBuf::alloc(n * 4)?;
        let res = DeviceBuf::alloc(8)?;
        let s = self.sample_scratch.ptr();
        self.sample_distribution(ld.ptr(), probs.ptr(), n, (k+1) as u32, temperature, top_p, None)?;
        let d = [
            drafts.first().copied().unwrap_or(0),
            drafts.get(1).copied().unwrap_or(0),
            drafts.get(2).copied().unwrap_or(0),
        ];
        let mut a = KernelArgs::new();
        a.push_ptr(probs.ptr());
        a.push_ptr(qd.ptr());
        a.push_i32(d[0] as i32);
        a.push_i32(d[1] as i32);
        a.push_i32(d[2] as i32);
        a.push_i32(k as i32);
        a.push_i32(n as i32);
        a.push_i32(n as i32); // Full proposal vocabulary.
        a.push_ptr(0);
        a.push_u64(seed);
        a.push_u64(round_counter);
        a.push_ptr(s);
        a.push_ptr(res.ptr());
        self.run(&self.m_sample, "gpu_spec_verify_kernel", (64, 1, 1), (32, 1, 1), &mut a)?;
        use RawArg::*;
        self.raw_launch(
            RawModule::Sample, "gpu_spec_distribution_kernel",
            &[Ptr(probs.ptr()), Ptr(qd.ptr()), I32(k as i32), I32(n as i32), I32(n as i32), Ptr(0),
              Ptr(s), Ptr(res.ptr()), Ptr(ws.ptr())],
            (128, 1, 1), (256, 1, 1),
        )?;
        self.sample_cdf(ws.ptr(), n, 1, 1.0, seed, round_counter, res.ptr(), k)?;
        self.sync_stream()?;
        let raw: Vec<u32> = self.read(&res, 2)?;
        let accepted = raw[0] as i32;
        if accepted < 0 || accepted as usize > k {
            return Err("gpu_spec_verify: invalid accepted count".into());
        }
        Ok((accepted as u32, raw[1]))
    }
}

// ---------------------------------------------------------------------------
// Text smoke test kernels (unchanged from Milestone 1)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SmokeReport {
    pub device_name: String,
    pub compute_capability: (i32, i32),
    pub driver_version: i32,
    pub vram_free_before: usize,
    pub vram_total: usize,
    pub vram_free_after: usize,
    pub add_checked: usize,
    pub add_sample: u32,
    pub mapped_add_ok: bool,
    pub registered_pinned_mapped: bool,
    pub d2d_ok: bool,
    pub graph_launch_ms: f32,
    pub graph_ok: bool,
    pub omma_scale_a: f32,
    pub omma_scale_b: f32,
}

fn write_u32_slice(dst: &mut [u8], values: &[u32]) {
    for (chunk, &v) in dst.chunks_exact_mut(4).zip(values) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
}

fn read_u32_vec(src: &[u8]) -> Vec<u32> {
    src.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn run_smoke() -> std::result::Result<SmokeReport, Box<dyn std::error::Error>> {
    // Global stream capture must not overlap allocations or frees in the
    // other GPU tests. This smoke path creates its own context.
    #[cfg(test)]
    let _guard = tests::lock_test_gpu();
    cuda::init()?;
    let driver_version = cuda::driver_version()?;
    let count = Device::count()?;
    if count < 1 {
        return Err("no CUDA device".into());
    }
    let device = Device::get(0)?;
    let device_name = device.name()?;
    let compute_capability = device.compute_capability()?;

    let _ctx = Context::new(&device)?;
    let (vram_free_before, vram_total) = cuda::mem_get_info()?;
    let (_least_priority, greatest_priority) = Stream::priority_range()?;
    let stream = Stream::with_priority(greatest_priority)?;

    let module = Module::load_data(SMOKE_CUBIN)?;
    let f_add: Function = module.function("smoke_add")?;
    let f_omma: Function = module.function("smoke_omma_mxfp4")?;

    const N: usize = 1024;
    const BYTES: usize = N * 4;
    let host_a: Vec<u32> = (0..N).map(|i| (i as u32) * 3 + 1).collect();
    let host_b: Vec<u32> = (0..N).map(|i| (i as u32) * 5 + 7).collect();
    let expected: Vec<u32> = host_a.iter().zip(&host_b).map(|(a, b)| a + b).collect();

    let mut pinned_a = PinnedBuf::alloc(BYTES)?;
    let mut pinned_b = PinnedBuf::alloc(BYTES)?;
    let mut pinned_out = PinnedBuf::alloc(BYTES)?;
    write_u32_slice(pinned_a.as_mut_slice(), &host_a);
    write_u32_slice(pinned_b.as_mut_slice(), &host_b);

    let dev_a = DeviceBuf::alloc(BYTES)?;
    let dev_b = DeviceBuf::alloc(BYTES)?;
    let dev_out = DeviceBuf::alloc(BYTES)?;
    let dev_out2 = DeviceBuf::alloc(BYTES)?;
    let dev_graph = DeviceBuf::alloc(BYTES)?;

    dev_a.copy_from_host_async(pinned_a.as_slice(), &stream)?;
    dev_b.copy_from_host_async(pinned_b.as_slice(), &stream)?;

    let ev_start = Event::new()?;
    let ev_end = Event::new()?;
    ev_start.record(&stream)?;

    let mut p_a = dev_a.ptr();
    let mut p_b = dev_b.ptr();
    let mut p_out = dev_out.ptr();
    let mut p_n: i32 = N as i32;
    let mut params: [*mut c_void; 4] = [
        (&mut p_a as *mut u64).cast(),
        (&mut p_b as *mut u64).cast(),
        (&mut p_out as *mut u64).cast(),
        (&mut p_n as *mut i32).cast(),
    ];
    f_add.launch((16, 1, 1), (64, 1, 1), 0, Some(&stream), &mut params)?;
    ev_end.record(&stream)?;
    dev_out.copy_to_host_async(pinned_out.as_mut_slice(), &stream)?;
    ev_end.synchronize()?;
    stream.synchronize()?;
    let add_ms = Event::elapsed_ms(&ev_start, &ev_end)?;
    let _ = add_ms;

    let got = read_u32_vec(pinned_out.as_slice());
    if got != expected {
        let idx = got
            .iter()
            .zip(&expected)
            .position(|(g, e)| g != e)
            .unwrap_or(0);
        return Err(format!(
            "smoke_add mismatch at index {idx}: got {}, expected {}",
            got[idx], expected[idx]
        )
        .into());
    }
    if !stream.query()? {
        return Err("stream not idle after synchronize".into());
    }

    dev_out2.copy_from_device(&dev_out)?;
    let mut d2d_bytes = vec![0u8; BYTES];
    dev_out2.copy_to_host(&mut d2d_bytes)?;
    let d2d_ok = read_u32_vec(&d2d_bytes) == expected;

    let mapped_a = pinned_a
        .device_mapped_ptr()
        .ok_or("PinnedBuf::alloc did not produce a device-mapped pointer")?;
    let reg_data = pinned_b.as_slice().to_vec();
    let mut reg_pinned = PinnedBuf::from_vec(reg_data)?;
    let reg_mapped = reg_pinned.device_mapped_ptr();
    let registered_pinned_mapped = reg_mapped.is_some();
    if let Some(m) = reg_mapped {
        let src = pinned_b.as_slice().to_vec();
        reg_pinned.as_mut_slice().copy_from_slice(&src);
        let mut p_ma = mapped_a.ptr;
        let mut p_mb = m.ptr;
        let mut p_o: u64 = dev_out2.ptr();
        let mut p_len: i32 = N as i32;
        let mut params2: [*mut c_void; 4] = [
            (&mut p_ma as *mut u64).cast(),
            (&mut p_mb as *mut u64).cast(),
            (&mut p_o as *mut u64).cast(),
            (&mut p_len as *mut i32).cast(),
        ];
        f_add.launch((16, 1, 1), (64, 1, 1), 0, Some(&stream), &mut params2)?;
        stream.synchronize()?;
    }
    let mut mapped_bytes = vec![0u8; BYTES];
    dev_out2.copy_to_host(&mut mapped_bytes)?;
    let mapped_add_ok = read_u32_vec(&mapped_bytes) == expected;

    let zeros = vec![0u8; BYTES];
    dev_graph.copy_from_host(&zeros)?;
    stream.begin_capture(CaptureMode::Global)?;
    let mut p_a = dev_a.ptr();
    let mut p_b = dev_b.ptr();
    let mut p_g = dev_graph.ptr();
    let mut p_n: i32 = N as i32;
    let mut gparams: [*mut c_void; 4] = [
        (&mut p_a as *mut u64).cast(),
        (&mut p_b as *mut u64).cast(),
        (&mut p_g as *mut u64).cast(),
        (&mut p_n as *mut i32).cast(),
    ];
    f_add.launch((16, 1, 1), (64, 1, 1), 0, Some(&stream), &mut gparams)?;
    let graph = stream.end_capture()?;
    let graph_exec = graph.instantiate()?;
    graph_exec.upload(&stream)?;

    let g_start = Event::new()?;
    let g_end = Event::new()?;
    g_start.record(&stream)?;
    graph_exec.launch(&stream)?;
    g_end.record(&stream)?;
    g_end.synchronize()?;
    stream.synchronize()?;
    let graph_launch_ms = Event::elapsed_ms(&g_start, &g_end)?;
    let mut graph_bytes = vec![0u8; BYTES];
    dev_graph.copy_to_host(&mut graph_bytes)?;
    let graph_ok = read_u32_vec(&graph_bytes) == expected;

    let omma_out = DeviceBuf::alloc(32 * 4 * 4)?;
    let run_omma = |aword: u32, bword: u32, sa: u32, sb: u32| -> Result<f32, cuda::CudaError> {
        let mut p_o = omma_out.ptr();
        let mut p_aw = aword;
        let mut p_bw = bword;
        let mut p_sa = sa;
        let mut p_sb = sb;
        let mut p: [*mut c_void; 5] = [
            (&mut p_o as *mut u64).cast(),
            (&mut p_aw as *mut u32).cast(),
            (&mut p_bw as *mut u32).cast(),
            (&mut p_sa as *mut u32).cast(),
            (&mut p_sb as *mut u32).cast(),
        ];
        f_omma.launch((1, 1, 1), (32, 1, 1), 0, Some(&stream), &mut p)?;
        stream.synchronize()?;
        let mut out_bytes = [0u8; 128 * 4];
        omma_out.copy_to_host(&mut out_bytes)?;
        let mut v = f32::from_le_bytes(out_bytes[0..4].try_into().unwrap());
        for i in 0..128 {
            let x = f32::from_le_bytes(out_bytes[i * 4..i * 4 + 4].try_into().unwrap());
            if i == 0 {
                v = x;
            } else if x != v {
                return Err(cuda::CudaError::Invalid(format!(
                    "OMMA lane {i} value {x} != {v}"
                )));
            }
        }
        Ok(v)
    };
    let omma_scale_a = run_omma(0x2222_2222, 0x2222_2222, 0x0000_807f, 0x0000_7f7f)?;
    let omma_scale_b = run_omma(0x2222_2222, 0x2222_2222, 0x0000_7f7f, 0x0000_807f)?;
    if omma_scale_a != 96.0 || omma_scale_b != 96.0 {
        return Err(format!(
            "OMMA.SF MXFP4 expected 96.0, got a={omma_scale_a} b={omma_scale_b}"
        )
        .into());
    }

    let (vram_free_after, _) = cuda::mem_get_info()?;

    Ok(SmokeReport {
        device_name,
        compute_capability,
        driver_version,
        vram_free_before,
        vram_total,
        vram_free_after,
        add_checked: N,
        add_sample: got[0],
        mapped_add_ok,
        registered_pinned_mapped,
        d2d_ok,
        graph_launch_ms,
        graph_ok,
        omma_scale_a,
        omma_scale_b,
    })
}

#[cfg(test)]
mod tests;
