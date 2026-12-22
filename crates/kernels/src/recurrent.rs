//! Shared Blackwell `sm_120a` Recurrent & State-Space kernel bindings
//! (Qwen4 GDN, Nemotron-3.5 Mamba-2, Inkling-2-Mini sconv & capped SwiGLU).

use crate::context::KernelArgs;
use crate::{ceil_div, EResult};
use nemochonk_cuda::{Function, Module, Stream};

pub const RECURRENT_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/recurrent_sm120.cubin"));

pub struct RecurrentSm120Kernels {
    _module: Module,
    qwen4_gdn_conv1d: Function,
    qwen4_gdn_recurrence: Function,
    qwen4_gdn_sigmoid_norm: Function,
    mamba2_conv1d: Function,
    mamba2_ssm_recurrence: Function,
    mamba2_grouped_norm: Function,
    relu2_inplace: Function,
    inkling2_sconv_static: Function,
    inkling2_sconv_dynamic: Function,
    inkling2_capped_swiglu: Function,
}

impl RecurrentSm120Kernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(RECURRENT_SM120_CUBIN)?;
        Ok(RecurrentSm120Kernels {
            qwen4_gdn_conv1d: module.function("qwen4_gdn_conv1d_silu_kernel")?,
            qwen4_gdn_recurrence: module.function("qwen4_gdn_recurrence_kernel")?,
            qwen4_gdn_sigmoid_norm: module.function("qwen4_gdn_sigmoid_norm_kernel")?,
            mamba2_conv1d: module.function("mamba2_conv1d_silu_kernel")?,
            mamba2_ssm_recurrence: module.function("mamba2_ssm_recurrence_kernel")?,
            mamba2_grouped_norm: module.function("mamba2_grouped_gated_rmsnorm_kernel")?,
            relu2_inplace: module.function("relu2_inplace_bf16_kernel")?,
            inkling2_sconv_static: module.function("inkling2_sconv_static_kernel")?,
            inkling2_sconv_dynamic: module.function("inkling2_sconv_dynamic_kernel")?,
            inkling2_capped_swiglu: module.function("inkling2_capped_swiglu_kernel")?,
            _module: module,
        })
    }

    pub fn qwen4_gdn_conv1d_silu(
        &self,
        stream: &Stream,
        x: u64,
        weight: u64,
        conv_state: u64,
        out: u64,
        t_rows: usize,
        d_conv: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(weight)
            .p(conv_state)
            .p(out)
            .i(t_rows as i32)
            .i(d_conv as i32)
            .launch(
                &self.qwen4_gdn_conv1d,
                (ceil_div(d_conv, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_gdn_recurrence(
        &self,
        stream: &Stream,
        qkv: u64,
        a_in: u64,
        b_in: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        t_rows: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(qkv)
            .p(a_in)
            .p(b_in)
            .p(a_log)
            .p(dt_bias)
            .p(state)
            .p(out)
            .i(t_rows as i32)
            .launch(&self.qwen4_gdn_recurrence, (32, 32, 1), (128, 1, 1), 0, stream)
    }

    pub fn qwen4_gdn_sigmoid_norm(
        &self,
        stream: &Stream,
        o: u64,
        z: u64,
        w: u64,
        out: u64,
        t_rows: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(o)
            .p(z)
            .p(w)
            .p(out)
            .i(t_rows as i32)
            .f(eps)
            .launch(
                &self.qwen4_gdn_sigmoid_norm,
                (32, t_rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_conv1d_silu(
        &self,
        stream: &Stream,
        in_proj: u64,
        weight: u64,
        bias: u64,
        conv_state: u64,
        xbc_out: u64,
        t_rows: usize,
        conv_dim: usize,
        in_proj_stride: usize,
        xbc_offset: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(in_proj)
            .p(weight)
            .p(bias)
            .p(conv_state)
            .p(xbc_out)
            .i(t_rows as i32)
            .i(conv_dim as i32)
            .i(in_proj_stride as i32)
            .i(xbc_offset as i32)
            .launch(
                &self.mamba2_conv1d,
                (ceil_div(conv_dim, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_ssm_recurrence(
        &self,
        stream: &Stream,
        xbc: u64,
        in_proj: u64,
        a_log: u64,
        d_skip: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        t_rows: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(xbc)
            .p(in_proj)
            .p(a_log)
            .p(d_skip)
            .p(dt_bias)
            .p(state)
            .p(out)
            .i(t_rows as i32)
            .launch(
                &self.mamba2_ssm_recurrence,
                (128, 16, 1),
                (128, 1, 1),
                0,
                stream,
            )
    }

    pub fn mamba2_grouped_gated_rmsnorm(
        &self,
        stream: &Stream,
        y: u64,
        in_proj: u64,
        w: u64,
        out: u64,
        t_rows: usize,
        eps: f32,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(y)
            .p(in_proj)
            .p(w)
            .p(out)
            .i(t_rows as i32)
            .f(eps)
            .launch(
                &self.mamba2_grouped_norm,
                (8, t_rows as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn relu2_inplace(&self, stream: &Stream, x: u64, n: usize) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .i(n as i32)
            .launch(&self.relu2_inplace, (ceil_div(n, 256), 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn inkling2_sconv_static(
        &self,
        stream: &Stream,
        x: u64,
        weight: u64,
        state: u64,
        out: u64,
        t_rows: usize,
        channels: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(weight)
            .p(state)
            .p(out)
            .i(t_rows as i32)
            .i(channels as i32)
            .launch(
                &self.inkling2_sconv_static,
                (ceil_div(channels, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn inkling2_sconv_dynamic(
        &self,
        stream: &Stream,
        x: u64,
        static_w: u64,
        dyn_w: u64,
        state: u64,
        out: u64,
        t_rows: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(static_w)
            .p(dyn_w)
            .p(state)
            .p(out)
            .i(t_rows as i32)
            .launch(&self.inkling2_sconv_dynamic, (4, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn inkling2_capped_swiglu(
        &self,
        stream: &Stream,
        w13_out: u64,
        gamma: u64,
        out: u64,
        rows: usize,
        inter: usize,
    ) -> EResult<()> {
        let total = rows * inter;
        KernelArgs::new()
            .p(w13_out)
            .p(gamma)
            .p(out)
            .i(rows as i32)
            .i(inter as i32)
            .launch(
                &self.inkling2_capped_swiglu,
                (ceil_div(total, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }
}
