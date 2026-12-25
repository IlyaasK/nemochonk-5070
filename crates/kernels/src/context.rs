//! Model-agnostic CUDA GPU context and modular kernel helpers.
//!
//! Unlike the legacy monolithic [`crate::Gpu`] (kept intact for NemoChonk-Nano's
//! zero-regression guarantee), new model runners compose [`GpuContext`] with only
//! the cubin modules they actually need (e.g. [`SampleKernels`], `Nvfp4Kernels`,
//! `AttnKernels`, `RecurrentKernels`) — zero unused codebooks or oversized
//! NemoChonk scratch buffers.

use crate::{ceil_div, EResult, ARGMAX_BLOCKS, DENSE_CUBIN, OPS_CUBIN, SAMPLE_CUBIN, SAMPLE_SCRATCH_BYTES};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{Context, Device, Event, Function, Module, Stream};
use std::ffi::c_void;

/// Compact stack-allocated kernel argument builder (up to 24 8-byte slots).
#[repr(C, align(8))]
pub struct KernelArgs {
    vals: [u64; 24],
    count: usize,
}

impl Default for KernelArgs {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelArgs {
    pub fn new() -> Self {
        KernelArgs {
            vals: [0; 24],
            count: 0,
        }
    }

    #[inline]
    pub fn p(&mut self, v: u64) -> &mut Self {
        assert!(self.count < 24);
        self.vals[self.count] = v;
        self.count += 1;
        self
    }

    #[inline]
    pub fn i(&mut self, v: i32) -> &mut Self {
        self.p(v as u32 as u64)
    }

    #[inline]
    pub fn u(&mut self, v: u32) -> &mut Self {
        self.p(v as u64)
    }

    #[inline]
    pub fn f(&mut self, v: f32) -> &mut Self {
        self.p(v.to_bits() as u64)
    }

    pub fn launch(
        &mut self,
        func: &Function,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        stream: &Stream,
    ) -> EResult<()> {
        let mut ptrs: [*mut c_void; 24] = [std::ptr::null_mut(); 24];
        for (ptr, val) in ptrs.iter_mut().zip(self.vals.iter_mut()).take(self.count) {
            *ptr = (val as *mut u64).cast();
        }
        func.launch(grid, block, smem, Some(stream), &mut ptrs[..self.count])?;
        Ok(())
    }

    /// Launch with Programmatic Dependent Launch (`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`)
    /// so dependent consumer CTAs can prefetch constant weights before synchronizing on the producer.
    pub fn launch_pdl(
        &mut self,
        func: &Function,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        stream: &Stream,
    ) -> EResult<()> {
        let mut ptrs: [*mut c_void; 24] = [std::ptr::null_mut(); 24];
        for (ptr, val) in ptrs.iter_mut().zip(self.vals.iter_mut()).take(self.count) {
            *ptr = (val as *mut u64).cast();
        }
        let mut pdl_val = [0u8; 64];
        pdl_val[0] = 1; // programmaticStreamSerializationAllowed = 1
        let mut attrs = [cuda::CUlaunchAttribute {
            id: cuda::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            _pad: 0,
            value: pdl_val,
        }];
        func.launch_ex(
            grid,
            block,
            smem,
            Some(stream),
            &mut attrs,
            &mut ptrs[..self.count],
        )?;
        Ok(())
    }
}

/// Model-agnostic CUDA device/context/streams bundle (zero model-specific VRAM).
pub struct GpuContext {
    pub compute: Stream,
    pub dma: Stream,
    pub stage_stream: Stream,
    pub stage_done: [Event; 2],
    pub compute_done: [Event; 2],
    _ctx: Context,
}

impl GpuContext {
    pub fn new() -> EResult<Self> {
        cuda::init()?;
        let dev = Device::get(0)?;
        let ctx = Context::new(&dev)?;
        let (least, greatest) = Stream::priority_range()?;
        let compute = Stream::with_priority(least)?;
        let dma = Stream::with_priority(greatest)?;
        let stage_stream = Stream::with_priority(greatest)?;
        let stage_done = [Event::new()?, Event::new()?];
        let compute_done = [Event::new()?, Event::new()?];
        Ok(GpuContext {
            compute,
            dma,
            stage_stream,
            stage_done,
            compute_done,
            _ctx: ctx,
        })
    }

    pub fn make_current(&self) -> EResult<()> {
        self._ctx.set_current()?;
        Ok(())
    }

    pub fn h2d(&self, dst: u64, src: &[u8], stream: &Stream) -> EResult<()> {
        cuda::memcpy_h2d_async(dst, src.as_ptr(), src.len(), Some(stream))?;
        Ok(())
    }

    pub fn d2h(&self, dst: &mut [u8], src: u64, stream: &Stream) -> EResult<()> {
        cuda::memcpy_dtoh_async(dst.as_mut_ptr(), src, dst.len(), Some(stream))?;
        Ok(())
    }

    pub fn d2d(&self, dst: u64, src: u64, len: usize, stream: &Stream) -> EResult<()> {
        cuda::memcpy_d2d_async(dst, src, len, Some(stream))?;
        Ok(())
    }

    /// Probe and cache `%smid` GPC boundaries + light-load L2 read latency once per device.
    /// Loads `engine_ops.cubin` on a cold cache only; subsequent calls return the cached topology.
    pub fn gpu_topology(&self, smax_bytes: i32) -> EResult<cuda::GpuTopology> {
        let num_sms = Device::get(0)?.attribute(cuda::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize;
        if let Some(topo) = cuda::GpuTopology::cached(0) {
            if topo.num_blocks == num_sms {
                return Ok(topo);
            }
        }
        let module = Module::load_data(OPS_CUBIN)?;
        let probe_fn = module.function("sm120_gpu_topology_probe_kernel")?;
        Ok(cuda::GpuTopology::probe_or_cached(
            0,
            num_sms,
            smax_bytes,
            &probe_fn,
            &self.compute,
        )?)
    }
}

/// Vocab-generic GPU sampling & greedy-verification kernel module (`sample.cubin`).
pub struct SampleKernels {
    _module: Module,
    gpu_argmax_f32_kernel: Function,
    gpu_argmax_rows_merge_kernel: Function,
    gpu_argmax_merge_kernel: Function,
    gpu_logits_to_probs_kernel: Function,
    gpu_top_p_digit_kernel: Function,
    gpu_sample_top_p_kernel: Function,
    gpu_sample_from_probs_kernel: Function,
    gpu_cdf_finish_kernel: Function,
    scratch: cuda::DeviceBuf,
    max_vocab: usize,
}

impl SampleKernels {
    pub fn new(max_vocab: usize, max_rows: usize) -> EResult<Self> {
        let module = Module::load_data(SAMPLE_CUBIN)?;
        let scratch = cuda::DeviceBuf::alloc(SAMPLE_SCRATCH_BYTES + max_rows * max_vocab * 4)?;
        Ok(SampleKernels {
            gpu_argmax_f32_kernel: module.function("gpu_argmax_f32_kernel")?,
            gpu_argmax_rows_merge_kernel: module.function("gpu_argmax_rows_merge_kernel")?,
            gpu_argmax_merge_kernel: module.function("gpu_argmax_merge_kernel")?,
            gpu_logits_to_probs_kernel: module.function("gpu_logits_to_probs_kernel")?,
            gpu_top_p_digit_kernel: module.function("gpu_top_p_digit_kernel")?,
            gpu_sample_top_p_kernel: module.function("gpu_sample_top_p_kernel")?,
            gpu_sample_from_probs_kernel: module.function("gpu_sample_from_probs_kernel")?,
            gpu_cdf_finish_kernel: module.function("gpu_cdf_finish_kernel")?,
            _module: module,
            scratch,
            max_vocab,
        })
    }

    pub fn max_vocab(&self) -> usize {
        self.max_vocab
    }

    pub fn argmax_f32(
        &self,
        stream: &Stream,
        logits: u64,
        n: usize,
        out_id: u64,
        out_max: u64,
    ) -> EResult<()> {
        let s = self.scratch.ptr();
        KernelArgs::new()
            .p(logits)
            .i(n as i32)
            .p(s)
            .launch(&self.gpu_argmax_f32_kernel, (ARGMAX_BLOCKS, 1, 1), (256, 1, 1), 0, stream)?;
        KernelArgs::new()
            .p(s)
            .p(out_id)
            .p(out_max)
            .launch(&self.gpu_argmax_merge_kernel, (1, 1, 1), (32, 1, 1), 0, stream)
    }

    /// Batched greedy argmax across `rows` rows of `[rows, n]` FP32 logits.
    pub fn argmax_rows_f32(
        &self,
        stream: &Stream,
        logits: u64,
        rows: u32,
        n: usize,
        out_ids: u64,
    ) -> EResult<()> {
        let s = self.scratch.ptr();
        KernelArgs::new()
            .p(logits)
            .i(n as i32)
            .p(s)
            .launch(&self.gpu_argmax_f32_kernel, (ARGMAX_BLOCKS, rows, 1), (256, 1, 1), 0, stream)?;
        KernelArgs::new()
            .p(s)
            .p(out_ids)
            .i(rows as i32)
            .launch(&self.gpu_argmax_rows_merge_kernel, (rows, 1, 1), (32, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_top_p(
        &self,
        stream: &Stream,
        logits: u64,
        probs: u64,
        n: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        counter: u64,
        out_tok: u64,
    ) -> EResult<()> {
        if temperature <= 0.0 || top_p <= 0.0 {
            return self.argmax_f32(stream, logits, n, out_tok, 0);
        }
        let s = self.scratch.ptr();
        KernelArgs::new()
            .p(logits)
            .i(n as i32)
            .p(s)
            .launch(&self.gpu_argmax_f32_kernel, (ARGMAX_BLOCKS, 1, 1), (256, 1, 1), 0, stream)?;
        KernelArgs::new()
            .p(logits)
            .p(probs)
            .i(n as i32)
            .f(temperature)
            .f(top_p)
            .p(s)
            .launch(&self.gpu_logits_to_probs_kernel, (128, 1, 1), (256, 1, 1), 0, stream)?;
        let cutoff = if top_p <= 0.0 { 1.0 } else { top_p };
        if cutoff < 1.0 {
            for digit in 0..6 {
                KernelArgs::new()
                    .p(probs)
                    .i(n as i32)
                    .f(cutoff)
                    .p(s)
                    .i(digit)
                    .launch(&self.gpu_top_p_digit_kernel, (64, 1, 1), (128, 1, 1), 0, stream)?;
            }
        }
        let width = n.div_ceil(2048).next_multiple_of(32).max(64);
        let chunks = ceil_div(n, width);
        KernelArgs::new()
            .p(probs)
            .i(n as i32)
            .f(cutoff)
            .p(s)
            .launch(&self.gpu_sample_top_p_kernel, (chunks, 1, 1), (256, 1, 1), 0, stream)?;
        KernelArgs::new()
            .p(probs)
            .i(n as i32)
            .p(s)
            .launch(
                &self.gpu_sample_from_probs_kernel,
                (chunks.div_ceil(32), 1, 1),
                (32, 1, 1),
                0,
                stream,
            )?;
        KernelArgs::new()
            .p(probs)
            .i(n as i32)
            .p(s)
            .p(seed)
            .p(counter)
            .p(out_tok)
            .i(0)
            .launch(&self.gpu_cdf_finish_kernel, (1, 1, 1), (256, 1, 1), 0, stream)
    }
}

/// Shared BF16 GEMV/GEMM kernel module (`dense_int8.cubin`), used by DFlash2,
/// Inkling-2-Mini attention/DSpark, and Qwen4 GDN/QSA/HC.
pub struct Bf16GemmKernels {
    _module: Module,
    gemv_bf16: Function,
    gemv_f32: Function,
    gemm_bf16: Function,
    gemm_f32: Function,
}

impl Bf16GemmKernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(DENSE_CUBIN)?;
        Ok(Bf16GemmKernels {
            gemv_bf16: module.function("bf16_gemv_bf16_kernel")?,
            gemv_f32: module.function("bf16_gemv_f32_kernel")?,
            gemm_bf16: module.function("bf16_gemm_bf16_kernel")?,
            gemm_f32: module.function("bf16_gemm_f32_kernel")?,
            _module: module,
        })
    }

    /// Computes `out[m, n] = x[m, k] @ w[n, k]^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear(
        &self,
        stream: &Stream,
        w: u64,
        x: u64,
        out: u64,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> EResult<()> {
        let mut a = KernelArgs::new();
        a.p(w).p(x).p(out).i(m as i32).i(n as i32).i(k as i32);
        if m <= 8 {
            let func = if out_f32 { &self.gemv_f32 } else { &self.gemv_bf16 };
            a.launch(func, (ceil_div(n, 8), 1, 1), (256, 1, 1), 0, stream)
        } else {
            let func = if out_f32 { &self.gemm_f32 } else { &self.gemm_bf16 };
            a.launch(
                func,
                (ceil_div(n, 32), ceil_div(m, 32), 1),
                (128, 1, 1),
                0,
                stream,
            )
        }
    }
}

