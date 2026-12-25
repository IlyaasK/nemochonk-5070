//! Zero-bloat raw CUDA Driver API FFI.
//!
//! Loads `libcuda.so.1` with `dlopen` (no CUDA toolkit/runtime link dependency) and
//! exposes the subset needed for direct kernel launch, async copies, pins/mapping,
//! priority streams, events, CUDA graph capture and VRAM/RAM safety floors.

#![allow(clippy::missing_safety_doc)]
#![allow(non_snake_case)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::fmt;
use std::path::Path;
use std::sync::LazyLock;

pub mod telemetry;
pub mod topology;
pub mod vmm;
pub use telemetry::{NvmlSample, NvmlTelemetry, NVML_THROTTLE_SW_POWER_CAP};
pub use topology::GpuTopology;
pub use vmm::{l2_color_enabled_env, L2ColorConfig, L2ColoredArena, L2_COLOR_PAGE_BYTES, L2_COLOR_XOR_ALIGN};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_NOT_READY: CUresult = 600;

pub const CU_STREAM_DEFAULT: c_uint = 0x0;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;

/// Context scheduling policy: spin the host thread while waiting for GPU work
/// instead of yielding/sleeping (lowest wake latency for decode sync points).
pub const CU_CTX_SCHED_SPIN: c_uint = 0x1;

pub const CU_EVENT_DEFAULT: c_uint = 0x0;
pub const CU_EVENT_BLOCKING_SYNC: c_uint = 0x1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;

pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
pub const CU_MEMHOSTALLOC_WRITECOMBINED: c_uint = 0x04;

pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 0x02;

pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_uint = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_uint = 2;

/// `CUlaunchAttributeID` values (CUDA 13.5 `cuda.h`).
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: u32 = 6;
pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 0x06;

/// `extra` buffer tags for `cuLaunchKernel` packed-parameter fast path
/// (bypasses double-copying `void*` parameter pointer arrays).
pub const CU_LAUNCH_PARAM_END: *mut c_void = std::ptr::null_mut();
pub const CU_LAUNCH_PARAM_BUFFER_POINTER: *mut c_void = std::ptr::without_provenance_mut(1);
pub const CU_LAUNCH_PARAM_BUFFER_SIZE: *mut c_void = std::ptr::without_provenance_mut(2);

/// `CUlaunchAttribute` (72 bytes: 4-byte id, 4-byte pad, 64-byte value union).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUlaunchAttribute {
    pub id: u32,
    pub _pad: u32,
    pub value: [u8; 64],
}

/// `CUlaunchConfig` (56 bytes: 7 u32 fields, natural 4-byte pad before the
/// `CUstream` pointer, attrs pointer, numAttrs, trailing 4-byte pad).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUlaunchConfig {
    pub grid_dim_x: u32,
    pub grid_dim_y: u32,
    pub grid_dim_z: u32,
    pub block_dim_x: u32,
    pub block_dim_y: u32,
    pub block_dim_z: u32,
    pub shared_mem_bytes: u32,
    pub h_stream: CUstream,
    pub attrs: *mut CUlaunchAttribute,
    pub num_attrs: u32,
}

pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

/// `CUtensorMap` (cuda.h): 16 opaque u64 words, 128-byte aligned.
pub const CU_TENSOR_MAP_NUM_QWORDS: usize = 16;

#[repr(C, align(128))]
#[derive(Clone, Copy)]
pub struct CUtensorMap {
    pub opaque: [u64; CU_TENSOR_MAP_NUM_QWORDS],
}

impl CUtensorMap {
    pub const ZERO: CUtensorMap = CUtensorMap { opaque: [0; 16] };
}

pub const CU_TENSOR_MAP_DATA_TYPE_UINT8: u32 = 0;
pub const CU_TENSOR_MAP_INTERLEAVE_NONE: u32 = 0;
pub const CU_TENSOR_MAP_SWIZZLE_NONE: u32 = 0;
pub const CU_TENSOR_MAP_SWIZZLE_32B: u32 = 1;
pub const CU_TENSOR_MAP_SWIZZLE_64B: u32 = 2;
pub const CU_TENSOR_MAP_SWIZZLE_128B: u32 = 3;
pub const CU_TENSOR_MAP_L2_PROMOTION_NONE: u32 = 0;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_256B: u32 = 3;
pub const CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE: u32 = 0;

pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;

/// Hard floor: never allocate VRAM leaving less than 1 GiB free.
pub const MIN_FREE_VRAM: usize = 1 << 30;
/// Hard floor: never pin RAM leaving less than 4 GiB MemAvailable.
pub const MIN_AVAILABLE_RAM: usize = 4 << 30;

pub type Result<T, E = CudaError> = std::result::Result<T, E>;

#[derive(Debug, Clone)]
pub enum CudaError {
    Driver(String),
    Api {
        func: &'static str,
        code: CUresult,
        message: String,
    },
    VramFloor {
        free: usize,
        requested: usize,
        floor: usize,
    },
    RamFloor {
        available: u64,
        requested: usize,
        floor: u64,
    },
    Invalid(String),
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CudaError::Driver(m) => write!(f, "CUDA driver error: {m}"),
            CudaError::Api {
                func,
                code,
                message,
            } => write!(f, "{func} failed with CUresult {code} ({message})"),
            CudaError::VramFloor {
                free,
                requested,
                floor,
            } => write!(
                f,
                "VRAM safety floor: free={free} B, requested={requested} B would leave < {floor} B (1 GiB) free"
            ),
            CudaError::RamFloor {
                available,
                requested,
                floor,
            } => write!(
                f,
                "RAM safety floor: MemAvailable={available} B, pinning={requested} B would leave < {floor} B (4 GiB) available"
            ),
            CudaError::Invalid(m) => write!(f, "invalid CUDA usage: {m}"),
        }
    }
}

impl std::error::Error for CudaError {}

type FnCuInit = unsafe extern "C" fn(c_uint) -> CUresult;
type FnOutI32 = unsafe extern "C" fn(*mut c_int) -> CUresult;
type FnDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type FnDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type FnDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult;
type FnCtxCreate = unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult;
type FnCtx = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCtxGetCurrent = unsafe extern "C" fn(*mut CUcontext) -> CUresult;
type FnPrimaryRetain = unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult;
type FnPrimaryRelease = unsafe extern "C" fn(CUdevice) -> CUresult;
type FnPriorityRange = unsafe extern "C" fn(*mut c_int, *mut c_int) -> CUresult;
type FnModuleLoadData = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type FnModuleLoad = unsafe extern "C" fn(*mut CUmodule, *const c_char) -> CUresult;
type FnModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
type FnGetFunction = unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type FnFuncSetAttr = unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult;
type FnFuncGetAttr = unsafe extern "C" fn(*mut c_int, c_int, CUfunction) -> CUresult;
type FnLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CUstream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
type FnLaunchKernelEx = unsafe extern "C" fn(
    *const CUlaunchConfig,
    CUfunction,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
type FnMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnMemFree = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type FnMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult;
type FnHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult;
type FnHostFree = unsafe extern "C" fn(*mut c_void) -> CUresult;
type FnHostGetDevicePtr = unsafe extern "C" fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult;
type FnHostRegister = unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CUresult;
type FnHostUnregister = unsafe extern "C" fn(*mut c_void) -> CUresult;
type FnMemcpy = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type FnMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type FnMemcpyDtoD = unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult;
type FnMemcpyAsyncH2D = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult;
type FnMemcpyAsyncD2H = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult;
type FnMemcpyAsyncD2D = unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult;
type FnStreamCreate = unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult;
type FnStreamCreatePriority = unsafe extern "C" fn(*mut CUstream, c_uint, c_int) -> CUresult;
type FnStream = unsafe extern "C" fn(CUstream) -> CUresult;
type FnStreamQuery = unsafe extern "C" fn(CUstream) -> CUresult;
type FnStreamWaitEvent = unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult;
type FnStreamBeginCapture = unsafe extern "C" fn(CUstream, c_uint) -> CUresult;
type FnStreamEndCapture = unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult;
type FnEventCreate = unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult;
type FnEventRecord = unsafe extern "C" fn(CUevent, CUstream) -> CUresult;
type FnEvent = unsafe extern "C" fn(CUevent) -> CUresult;
type FnEventElapsed = unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult;
type FnGraphInstantiate = unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult;
type FnGraphExecStream = unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult;
type FnGraphDestroy = unsafe extern "C" fn(CUgraph) -> CUresult;
type FnGraphExecDestroy = unsafe extern "C" fn(CUgraphExec) -> CUresult;
type FnTensorMapEncodeTiled = unsafe extern "C" fn(
    *mut CUtensorMap,
    u32,
    u32,
    *mut c_void,
    *const u64,
    *const u64,
    *const u32,
    *const u32,
    u32,
    u32,
    u32,
    u32,
) -> CUresult;
type FnTensorMapReplaceAddress =
    unsafe extern "C" fn(*mut CUtensorMap, *mut c_void) -> CUresult;
type FnGetErrorString = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;

struct Driver {
    _handle: *mut c_void,
    cuInit: FnCuInit,
    cuDriverGetVersion: FnOutI32,
    cuDeviceGetCount: FnOutI32,
    cuDeviceGet: FnDeviceGet,
    cuDeviceGetName: FnDeviceGetName,
    cuDeviceGetAttribute: FnDeviceGetAttribute,
    cuCtxCreate_v2: FnCtxCreate,
    cuCtxDestroy_v2: FnCtx,
    cuCtxSetCurrent: FnCtxSetCurrent,
    cuCtxGetCurrent: FnCtxGetCurrent,
    cuCtxSynchronize: unsafe extern "C" fn() -> CUresult,
    cuCtxSetLimit: unsafe extern "C" fn(c_int, usize) -> CUresult,
    cuCtxResetPersistingL2Cache: unsafe extern "C" fn() -> CUresult,
    cuDevicePrimaryCtxRetain: FnPrimaryRetain,
    cuDevicePrimaryCtxRelease_v2: FnPrimaryRelease,
    cuCtxGetStreamPriorityRange: FnPriorityRange,
    cuModuleLoadData: FnModuleLoadData,
    cuModuleLoad: FnModuleLoad,
    cuModuleUnload: FnModuleUnload,
    cuModuleGetFunction: FnGetFunction,
    cuFuncSetAttribute: FnFuncSetAttr,
    cuFuncGetAttribute: FnFuncGetAttr,
    cuLaunchKernel: FnLaunchKernel,
    cuLaunchKernelEx: FnLaunchKernelEx,
    cuMemAlloc_v2: FnMemAlloc,
    cuMemFree_v2: FnMemFree,
    cuMemGetInfo_v2: FnMemGetInfo,
    cuMemHostAlloc: FnHostAlloc,
    cuMemFreeHost: FnHostFree,
    cuMemHostGetDevicePointer_v2: FnHostGetDevicePtr,
    cuMemHostRegister_v2: FnHostRegister,
    cuMemHostUnregister: FnHostUnregister,
    cuMemcpyHtoD_v2: FnMemcpy,
    cuMemcpyDtoH_v2: FnMemcpyDtoH,
    cuMemcpyDtoD_v2: FnMemcpyDtoD,
    cuMemcpyHtoDAsync_v2: FnMemcpyAsyncH2D,
    cuMemcpyDtoHAsync_v2: FnMemcpyAsyncD2H,
    cuMemcpyDtoDAsync_v2: FnMemcpyAsyncD2D,
    cuStreamCreate: FnStreamCreate,
    cuStreamCreateWithPriority: FnStreamCreatePriority,
    cuStreamSynchronize: FnStream,
    cuStreamQuery: FnStreamQuery,
    cuStreamWaitEvent: FnStreamWaitEvent,
    cuStreamDestroy_v2: FnStream,
    cuEventCreate: FnEventCreate,
    cuEventRecord: FnEventRecord,
    cuEventSynchronize: FnEvent,
    cuEventQuery: FnEvent,
    cuEventElapsedTime: FnEventElapsed,
    cuEventDestroy_v2: FnEvent,
    cuStreamBeginCapture_v2: FnStreamBeginCapture,
    cuStreamEndCapture: FnStreamEndCapture,
    cuGraphInstantiateWithFlags: FnGraphInstantiate,
    cuGraphUpload: FnGraphExecStream,
    cuGraphLaunch: FnGraphExecStream,
    cuGraphDestroy: FnGraphDestroy,
    cuGraphExecDestroy: FnGraphExecDestroy,
    cuTensorMapEncodeTiled: FnTensorMapEncodeTiled,
    cuTensorMapReplaceAddress: FnTensorMapReplaceAddress,
    cuGetErrorString: FnGetErrorString,
}

// Function pointers into libcuda are safe to call from any thread once loaded.
unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 2;

impl Driver {
    fn load() -> std::result::Result<Box<Driver>, String> {
        let lib_name = CString::new("libcuda.so.1").unwrap();
        let handle = unsafe { dlopen(lib_name.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(
                "dlopen(\"libcuda.so.1\") failed (NVIDIA driver not loaded or library missing)"
                    .to_string(),
            );
        }
        macro_rules! sym {
            ($name:literal) => {{
                let cname = CString::new($name).unwrap();
                let p = unsafe { dlsym(handle, cname.as_ptr()) };
                if p.is_null() {
                    return Err(format!("missing CUDA driver symbol {}", $name));
                }
                #[allow(clippy::missing_transmute_annotations)]
                unsafe { std::mem::transmute::<*mut c_void, _>(p) }
            }};
        }
        Ok(Box::new(Driver {
            _handle: handle,
            cuInit: sym!("cuInit"),
            cuDriverGetVersion: sym!("cuDriverGetVersion"),
            cuDeviceGetCount: sym!("cuDeviceGetCount"),
            cuDeviceGet: sym!("cuDeviceGet"),
            cuDeviceGetName: sym!("cuDeviceGetName"),
            cuDeviceGetAttribute: sym!("cuDeviceGetAttribute"),
            cuCtxCreate_v2: sym!("cuCtxCreate_v2"),
            cuCtxDestroy_v2: sym!("cuCtxDestroy_v2"),
            cuCtxSetCurrent: sym!("cuCtxSetCurrent"),
            cuCtxGetCurrent: sym!("cuCtxGetCurrent"),
            cuCtxSynchronize: sym!("cuCtxSynchronize"),
            cuCtxSetLimit: sym!("cuCtxSetLimit"),
            cuCtxResetPersistingL2Cache: sym!("cuCtxResetPersistingL2Cache"),
            cuDevicePrimaryCtxRetain: sym!("cuDevicePrimaryCtxRetain"),
            cuDevicePrimaryCtxRelease_v2: sym!("cuDevicePrimaryCtxRelease_v2"),
            cuCtxGetStreamPriorityRange: sym!("cuCtxGetStreamPriorityRange"),
            cuModuleLoadData: sym!("cuModuleLoadData"),
            cuModuleLoad: sym!("cuModuleLoad"),
            cuModuleUnload: sym!("cuModuleUnload"),
            cuModuleGetFunction: sym!("cuModuleGetFunction"),
            cuFuncSetAttribute: sym!("cuFuncSetAttribute"),
            cuFuncGetAttribute: sym!("cuFuncGetAttribute"),
            cuLaunchKernel: sym!("cuLaunchKernel"),
            cuLaunchKernelEx: sym!("cuLaunchKernelEx"),
            cuMemAlloc_v2: sym!("cuMemAlloc_v2"),
            cuMemFree_v2: sym!("cuMemFree_v2"),
            cuMemGetInfo_v2: sym!("cuMemGetInfo_v2"),
            cuMemHostAlloc: sym!("cuMemHostAlloc"),
            cuMemFreeHost: sym!("cuMemFreeHost"),
            cuMemHostGetDevicePointer_v2: sym!("cuMemHostGetDevicePointer_v2"),
            cuMemHostRegister_v2: sym!("cuMemHostRegister_v2"),
            cuMemHostUnregister: sym!("cuMemHostUnregister"),
            cuMemcpyHtoD_v2: sym!("cuMemcpyHtoD_v2"),
            cuMemcpyDtoH_v2: sym!("cuMemcpyDtoH_v2"),
            cuMemcpyDtoD_v2: sym!("cuMemcpyDtoD_v2"),
            cuMemcpyHtoDAsync_v2: sym!("cuMemcpyHtoDAsync_v2"),
            cuMemcpyDtoHAsync_v2: sym!("cuMemcpyDtoHAsync_v2"),
            cuMemcpyDtoDAsync_v2: sym!("cuMemcpyDtoDAsync_v2"),
            cuStreamCreate: sym!("cuStreamCreate"),
            cuStreamCreateWithPriority: sym!("cuStreamCreateWithPriority"),
            cuStreamSynchronize: sym!("cuStreamSynchronize"),
            cuStreamQuery: sym!("cuStreamQuery"),
            cuStreamWaitEvent: sym!("cuStreamWaitEvent"),
            cuStreamDestroy_v2: sym!("cuStreamDestroy_v2"),
            cuEventCreate: sym!("cuEventCreate"),
            cuEventRecord: sym!("cuEventRecord"),
            cuEventSynchronize: sym!("cuEventSynchronize"),
            cuEventQuery: sym!("cuEventQuery"),
            cuEventElapsedTime: sym!("cuEventElapsedTime"),
            cuEventDestroy_v2: sym!("cuEventDestroy_v2"),
            cuStreamBeginCapture_v2: sym!("cuStreamBeginCapture_v2"),
            cuStreamEndCapture: sym!("cuStreamEndCapture"),
            cuGraphInstantiateWithFlags: sym!("cuGraphInstantiateWithFlags"),
            cuGraphUpload: sym!("cuGraphUpload"),
            cuGraphLaunch: sym!("cuGraphLaunch"),
            cuGraphDestroy: sym!("cuGraphDestroy"),
            cuGraphExecDestroy: sym!("cuGraphExecDestroy"),
            cuTensorMapEncodeTiled: sym!("cuTensorMapEncodeTiled"),
            cuTensorMapReplaceAddress: sym!("cuTensorMapReplaceAddress"),
            cuGetErrorString: sym!("cuGetErrorString"),
        }))
    }
}

static DRIVER: LazyLock<std::result::Result<Box<Driver>, String>> =
    LazyLock::new(Driver::load);

fn driver() -> Result<&'static Driver> {
    match &*DRIVER {
        Ok(d) => Ok(d),
        Err(e) => Err(CudaError::Driver(e.clone())),
    }
}

fn error_message(code: CUresult) -> String {
    let Ok(d) = &*DRIVER else {
        return "unknown".to_string();
    };
    let mut ptr: *const c_char = std::ptr::null();
    let rc = unsafe { (d.cuGetErrorString)(code, &mut ptr) };
    if rc == CUDA_SUCCESS && !ptr.is_null() {
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
    } else {
        "unknown".to_string()
    }
}

fn check(func: &'static str, rc: CUresult) -> Result<()> {
    if rc == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError::Api {
            func,
            code: rc,
            message: error_message(rc),
        })
    }
}

/// Initialize the CUDA driver. Idempotent.
pub fn init() -> Result<()> {
    let d = driver()?;
    check("cuInit", unsafe { (d.cuInit)(0) })
}

/// Encode a 2D row-major `uint8`/`int8` TMA tensor map (`[rows, cols]`).
pub fn encode_tensor_map_2d_u8(
    base: u64,
    rows: usize,
    cols: usize,
    box_rows: u32,
    box_cols: u32,
    swizzle: u32,
) -> Result<CUtensorMap> {
    if !base.is_multiple_of(16) || cols == 0 || rows == 0 || !cols.is_multiple_of(16) {
        return Err(CudaError::Invalid(format!(
            "encode_tensor_map_2d_u8: unaligned or empty tensor base={base:#x} rows={rows} cols={cols}"
        )));
    }
    let mut map = CUtensorMap::ZERO;
    let dims = [cols as u64, rows as u64];
    let strides = [cols as u64];
    let box_dims = [box_cols, box_rows];
    let elem_strides = [1u32, 1u32];
    let d = driver()?;
    check("cuTensorMapEncodeTiled", unsafe {
        (d.cuTensorMapEncodeTiled)(
            &mut map,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            2,
            base as *mut c_void,
            dims.as_ptr(),
            strides.as_ptr(),
            box_dims.as_ptr(),
            elem_strides.as_ptr(),
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    })?;
    Ok(map)
}

/// Update the base device address of an existing `CUtensorMap` on the host.
pub fn replace_tensor_map_address(map: &mut CUtensorMap, base: u64) -> Result<()> {
    let d = driver()?;
    check("cuTensorMapReplaceAddress", unsafe {
        (d.cuTensorMapReplaceAddress)(map, base as *mut c_void)
    })
}

pub fn driver_version() -> Result<i32> {
    let d = driver()?;
    let mut v: c_int = 0;
    check("cuDriverGetVersion", unsafe {
        (d.cuDriverGetVersion)(&mut v)
    })?;
    Ok(v)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Device {
    pub ordinal: CUdevice,
}

impl Device {
    pub fn count() -> Result<i32> {
        init()?;
        let d = driver()?;
        let mut n: c_int = 0;
        check("cuDeviceGetCount", unsafe { (d.cuDeviceGetCount)(&mut n) })?;
        Ok(n)
    }

    pub fn get(ordinal: i32) -> Result<Device> {
        init()?;
        let d = driver()?;
        let mut dev: CUdevice = 0;
        check("cuDeviceGet", unsafe { (d.cuDeviceGet)(&mut dev, ordinal) })?;
        Ok(Device { ordinal: dev })
    }

    pub fn name(&self) -> Result<String> {
        let d = driver()?;
        let mut buf = [0 as c_char; 256];
        check("cuDeviceGetName", unsafe {
            (d.cuDeviceGetName)(buf.as_mut_ptr(), buf.len() as c_int, self.ordinal)
        })?;
        Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned())
    }

    pub fn attribute(&self, attr: c_int) -> Result<i32> {
        let d = driver()?;
        let mut val: c_int = 0;
        check("cuDeviceGetAttribute", unsafe {
            (d.cuDeviceGetAttribute)(&mut val, attr, self.ordinal)
        })?;
        Ok(val)
    }

    pub fn compute_capability(&self) -> Result<(i32, i32)> {
        Ok((
            self.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            self.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        ))
    }
}

#[derive(Debug)]
enum ContextKind {
    Owned,
    Primary(CUdevice),
}

/// CUDA context. Calls returning `Context` make it current on the calling thread.
pub struct Context {
    raw: CUcontext,
    kind: ContextKind,
}

impl Context {
    pub fn new(device: &Device) -> Result<Context> {
        init()?;
        let d = driver()?;
        let mut raw: CUcontext = std::ptr::null_mut();
        let mut rc = unsafe { (d.cuCtxCreate_v2)(&mut raw, CU_CTX_SCHED_SPIN, device.ordinal) };
        if rc != CUDA_SUCCESS {
            // Fall back to the default scheduling policy if the driver rejects
            // the spin flag for this device/context mode.
            raw = std::ptr::null_mut();
            rc = unsafe { (d.cuCtxCreate_v2)(&mut raw, 0, device.ordinal) };
        }
        check("cuCtxCreate_v2", rc)?;
        let ctx = Context {
            raw,
            kind: ContextKind::Owned,
        };
        ctx.set_current()?;
        Ok(ctx)
    }

    pub fn primary(device: &Device) -> Result<Context> {
        init()?;
        let d = driver()?;
        let mut raw: CUcontext = std::ptr::null_mut();
        check("cuDevicePrimaryCtxRetain", unsafe {
            (d.cuDevicePrimaryCtxRetain)(&mut raw, device.ordinal)
        })?;
        let ctx = Context {
            raw,
            kind: ContextKind::Primary(device.ordinal),
        };
        ctx.set_current()?;
        Ok(ctx)
    }

    pub fn raw(&self) -> CUcontext {
        self.raw
    }

    pub fn set_current(&self) -> Result<()> {
        let d = driver()?;
        check("cuCtxSetCurrent", unsafe {
            (d.cuCtxSetCurrent)(self.raw)
        })
    }

    pub fn synchronize(&self) -> Result<()> {
        let d = driver()?;
        check("cuCtxSynchronize", unsafe { (d.cuCtxSynchronize)() })
    }
}

/// Configure persisting L2 cache size limit on the current CUDA context
/// (e.g. `30 << 20` on RTX 5070 48 MiB L2 so 24 MiB of GDP states stay 100% L2-resident
/// with zero DRAM write-backs!). Best-effort no-op only if driver returns error.
pub fn set_persisting_l2_cache_size(bytes: usize) -> Result<()> {
    let d = driver()?;
    check("cuCtxSetLimit(PERSISTING_L2)", unsafe {
        (d.cuCtxSetLimit)(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, bytes)
    })
}

/// Drop all persisting L2 cache lines on the current context (cheap ~1.2 us host call, no sync).
pub fn reset_persisting_l2_cache() -> Result<()> {
    let d = driver()?;
    check("cuCtxResetPersistingL2Cache", unsafe {
        (d.cuCtxResetPersistingL2Cache)()
    })
}

impl Drop for Context {
    fn drop(&mut self) {
        let Ok(d) = driver() else { return };
        let mut cur: CUcontext = std::ptr::null_mut();
        let rc = unsafe { (d.cuCtxGetCurrent)(&mut cur) };
        if rc == CUDA_SUCCESS && cur == self.raw {
            unsafe {
                (d.cuCtxSetCurrent)(std::ptr::null_mut());
            }
        }
        match self.kind {
            ContextKind::Owned => unsafe {
                (d.cuCtxDestroy_v2)(self.raw);
            },
            ContextKind::Primary(dev) => unsafe {
                (d.cuDevicePrimaryCtxRelease_v2)(dev);
            },
        }
    }
}

/// Query `(free, total)` device memory bytes for the current context.
pub fn mem_get_info() -> Result<(usize, usize)> {
    let d = driver()?;
    let mut free: usize = 0;
    let mut total: usize = 0;
    check("cuMemGetInfo_v2", unsafe {
        (d.cuMemGetInfo_v2)(&mut free, &mut total)
    })?;
    Ok((free, total))
}

/// Parse `MemAvailable` from `/proc/meminfo` in bytes.
pub fn mem_available_bytes() -> Result<u64> {
    let text = std::fs::read_to_string("/proc/meminfo")
        .map_err(|e| CudaError::Driver(format!("read /proc/meminfo: {e}")))?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let mut parts = rest.split_whitespace();
            let kb: u64 = parts
                .next()
                .ok_or_else(|| CudaError::Driver("malformed MemAvailable".into()))?
                .parse()
                .map_err(|_| CudaError::Driver("malformed MemAvailable value".into()))?;
            return Ok(kb * 1024);
        }
    }
    Err(CudaError::Driver("MemAvailable missing in /proc/meminfo".into()))
}

/// Refuse a device allocation that would leave less than 1 GiB VRAM free.
pub fn check_vram_floor(requested: usize) -> Result<()> {
    let (free, _total) = mem_get_info()?;
    let needed = requested
        .checked_add(MIN_FREE_VRAM)
        .ok_or_else(|| CudaError::Invalid("VRAM request overflow".into()))?;
    if free < needed {
        return Err(CudaError::VramFloor {
            free,
            requested,
            floor: MIN_FREE_VRAM,
        });
    }
    Ok(())
}

/// Refuse a pin/host allocation that would leave less than 4 GiB MemAvailable.
pub fn check_ram_floor(requested: usize) -> Result<()> {
    let available = mem_available_bytes()?;
    let needed = (requested as u128) + (MIN_AVAILABLE_RAM as u128);
    if (available as u128) < needed {
        return Err(CudaError::RamFloor {
            available,
            requested,
            floor: MIN_AVAILABLE_RAM as u64,
        });
    }
    Ok(())
}

/// Device VRAM allocation, guarded by the 1 GiB free floor.
pub struct DeviceBuf {
    ptr: CUdeviceptr,
    len: usize,
}

impl DeviceBuf {
    pub fn alloc(size: usize) -> Result<DeviceBuf> {
        if size == 0 {
            return Err(CudaError::Invalid("DeviceBuf::alloc(0)".into()));
        }
        check_vram_floor(size)?;
        let d = driver()?;
        let mut ptr: CUdeviceptr = 0;
        check("cuMemAlloc_v2", unsafe {
            (d.cuMemAlloc_v2)(&mut ptr, size)
        })?;
        Ok(DeviceBuf { ptr, len: size })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    pub fn copy_from_host(&self, src: &[u8]) -> Result<()> {
        if src.len() > self.len {
            return Err(CudaError::Invalid(format!(
                "H2D size {} exceeds DeviceBuf {}",
                src.len(),
                self.len
            )));
        }
        let d = driver()?;
        check("cuMemcpyHtoD_v2", unsafe {
            (d.cuMemcpyHtoD_v2)(self.ptr, src.as_ptr() as *const c_void, src.len())
        })?;
        // Legacy memcpy is not ordered with non-blocking streams; make the
        // synchronous contract true before the caller can launch on one.
        check("cuCtxSynchronize", unsafe { (d.cuCtxSynchronize)() })
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() > self.len {
            return Err(CudaError::Invalid(format!(
                "D2H size {} exceeds DeviceBuf {}",
                dst.len(),
                self.len
            )));
        }
        let d = driver()?;
        // Ensure all prior work on non-blocking streams has landed first.
        check("cuCtxSynchronize", unsafe { (d.cuCtxSynchronize)() })?;
        check("cuMemcpyDtoH_v2", unsafe {
            (d.cuMemcpyDtoH_v2)(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len())
        })
    }

    pub fn copy_from_host_async(&self, src: &[u8], stream: &Stream) -> Result<()> {
        if src.len() > self.len {
            return Err(CudaError::Invalid("async H2D exceeds DeviceBuf".into()));
        }
        let d = driver()?;
        check("cuMemcpyHtoDAsync_v2", unsafe {
            (d.cuMemcpyHtoDAsync_v2)(
                self.ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw,
            )
        })
    }

    pub fn copy_to_host_async(&self, dst: &mut [u8], stream: &Stream) -> Result<()> {
        if dst.len() > self.len {
            return Err(CudaError::Invalid("async D2H exceeds DeviceBuf".into()));
        }
        let d = driver()?;
        check("cuMemcpyDtoHAsync_v2", unsafe {
            (d.cuMemcpyDtoHAsync_v2)(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                dst.len(),
                stream.raw,
            )
        })
    }

    pub fn copy_from_device(&self, src: &DeviceBuf) -> Result<()> {
        if src.len > self.len {
            return Err(CudaError::Invalid("D2D copy exceeds destination".into()));
        }
        let d = driver()?;
        check("cuMemcpyDtoD_v2", unsafe {
            (d.cuMemcpyDtoD_v2)(self.ptr, src.ptr, src.len)
        })?;
        check("cuCtxSynchronize", unsafe { (d.cuCtxSynchronize)() })
    }

    pub fn copy_from_device_async(&self, src: &DeviceBuf, stream: &Stream) -> Result<()> {
        if src.len > self.len {
            return Err(CudaError::Invalid("async D2D copy exceeds destination".into()));
        }
        let d = driver()?;
        check("cuMemcpyDtoDAsync_v2", unsafe {
            (d.cuMemcpyDtoDAsync_v2)(self.ptr, src.ptr, src.len, stream.raw)
        })
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            if self.ptr != 0 {
                unsafe {
                    (d.cuMemFree_v2)(self.ptr);
                }
            }
        }
    }
}

/// Device-addressable pointer mapped from pinned host memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceMappedPtr {
    pub ptr: CUdeviceptr,
    pub len: usize,
}

enum PinnedKind {
    HostAlloc,
    Registered { _backing: Vec<u8> },
}

/// Pinned host buffer backed by `cuMemHostAlloc` (portable/mapped) or `cuMemHostRegister`.
pub struct PinnedBuf {
    ptr: *mut u8,
    len: usize,
    kind: PinnedKind,
    mapped: Option<CUdeviceptr>,
}

impl PinnedBuf {
    /// Allocate mapped host memory via `cuMemHostAlloc(PORTABLE | DEVICEMAP)`.
    pub fn alloc(size: usize) -> Result<PinnedBuf> {
        Self::alloc_with_flags(size, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP)
    }

    pub fn alloc_with_flags(size: usize, flags: c_uint) -> Result<PinnedBuf> {
        if size == 0 {
            return Err(CudaError::Invalid("PinnedBuf::alloc(0)".into()));
        }
        check_ram_floor(size)?;
        let d = driver()?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check("cuMemHostAlloc", unsafe {
            (d.cuMemHostAlloc)(&mut ptr, size, flags)
        })?;
        let mut mapped = None;
        if flags & CU_MEMHOSTALLOC_DEVICEMAP != 0 {
            let mut dp: CUdeviceptr = 0;
            let rc = unsafe { (d.cuMemHostGetDevicePointer_v2)(&mut dp, ptr, 0) };
            if rc != CUDA_SUCCESS {
                unsafe {
                    (d.cuMemFreeHost)(ptr);
                }
                check("cuMemHostGetDevicePointer_v2", rc)?;
            }
            mapped = Some(dp);
        }
        Ok(PinnedBuf {
            ptr: ptr as *mut u8,
            len: size,
            kind: PinnedKind::HostAlloc,
            mapped,
        })
    }

    /// Register an owned `Vec<u8>` with `cuMemHostRegister` (portable, mapped).
    pub fn from_vec(mut data: Vec<u8>) -> Result<PinnedBuf> {
        if data.is_empty() {
            return Err(CudaError::Invalid("PinnedBuf::from_vec(empty)".into()));
        }
        check_ram_floor(data.len())?;
        let d = driver()?;
        let ptr = data.as_mut_ptr();
        let len = data.len();
        check("cuMemHostRegister_v2", unsafe {
            (d.cuMemHostRegister_v2)(
                ptr as *mut c_void,
                len,
                CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
            )
        })?;
        let mut mapped = None;
        let mut dp: CUdeviceptr = 0;
        let rc = unsafe { (d.cuMemHostGetDevicePointer_v2)(&mut dp, ptr as *mut c_void, 0) };
        if rc == CUDA_SUCCESS {
            mapped = Some(dp);
        }
        Ok(PinnedBuf {
            ptr,
            len,
            kind: PinnedKind::Registered { _backing: data },
            mapped,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Copy bytes into this pinned buffer through a shared reference. Callers
    /// must serialize access (the engine reuses its embedding staging buffer
    /// only after the previous H2D event has completed).
    pub fn write_bytes(&self, offset: usize, src: &[u8]) -> Result<()> {
        if offset.checked_add(src.len()).is_none_or(|end| end > self.len) {
            return Err(CudaError::Invalid("PinnedBuf::write_bytes out of range".into()));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len());
        }
        Ok(())
    }

    pub fn device_mapped_ptr(&self) -> Option<DeviceMappedPtr> {
        self.mapped.map(|ptr| DeviceMappedPtr { ptr, len: self.len })
    }

    pub fn copy_to_device(&self, dst: &DeviceBuf) -> Result<()> {
        dst.copy_from_host(self.as_slice())
    }

    pub fn copy_from_device(&mut self, src: &DeviceBuf) -> Result<()> {
        src.copy_to_host(self.as_mut_slice())
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        let Ok(d) = driver() else { return };
        match &mut self.kind {
            PinnedKind::HostAlloc => unsafe {
                (d.cuMemFreeHost)(self.ptr as *mut c_void);
            },
            PinnedKind::Registered { _backing } => unsafe {
                (d.cuMemHostUnregister)(self.ptr as *mut c_void);
                // Registered backing Vec is dropped after unregistering.
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureMode {
    Global,
    ThreadLocal,
    Relaxed,
}

impl CaptureMode {
    fn as_cu(self) -> c_uint {
        match self {
            CaptureMode::Global => CU_STREAM_CAPTURE_MODE_GLOBAL,
            CaptureMode::ThreadLocal => CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            CaptureMode::Relaxed => CU_STREAM_CAPTURE_MODE_RELAXED,
        }
    }
}

pub struct Stream {
    raw: CUstream,
}

impl Stream {
    pub fn new(flags: c_uint) -> Result<Stream> {
        let d = driver()?;
        let mut raw: CUstream = std::ptr::null_mut();
        check("cuStreamCreate", unsafe {
            (d.cuStreamCreate)(&mut raw, flags)
        })?;
        Ok(Stream { raw })
    }

    pub fn non_blocking() -> Result<Stream> {
        Stream::new(CU_STREAM_NON_BLOCKING)
    }

    pub fn priority_range() -> Result<(i32, i32)> {
        let d = driver()?;
        let mut least: c_int = 0;
        let mut greatest: c_int = 0;
        check("cuCtxGetStreamPriorityRange", unsafe {
            (d.cuCtxGetStreamPriorityRange)(&mut least, &mut greatest)
        })?;
        Ok((least, greatest))
    }

    /// Create a stream with explicit priority (greatest priority is the most negative
    /// value from `priority_range()`).
    pub fn with_priority(priority: i32) -> Result<Stream> {
        let d = driver()?;
        let mut raw: CUstream = std::ptr::null_mut();
        check("cuStreamCreateWithPriority", unsafe {
            (d.cuStreamCreateWithPriority)(&mut raw, CU_STREAM_NON_BLOCKING, priority)
        })?;
        Ok(Stream { raw })
    }

    pub fn raw(&self) -> CUstream {
        self.raw
    }

    pub fn synchronize(&self) -> Result<()> {
        let d = driver()?;
        check("cuStreamSynchronize", unsafe {
            (d.cuStreamSynchronize)(self.raw)
        })
    }

    pub fn query(&self) -> Result<bool> {
        let d = driver()?;
        let rc = unsafe { (d.cuStreamQuery)(self.raw) };
        if rc == CUDA_SUCCESS {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            check("cuStreamQuery", rc)?;
            unreachable!()
        }
    }

    pub fn wait_event(&self, event: &Event) -> Result<()> {
        let d = driver()?;
        check("cuStreamWaitEvent", unsafe {
            (d.cuStreamWaitEvent)(self.raw, event.raw, 0)
        })
    }

    pub fn begin_capture(&self, mode: CaptureMode) -> Result<()> {
        let d = driver()?;
        check("cuStreamBeginCapture_v2", unsafe {
            (d.cuStreamBeginCapture_v2)(self.raw, mode.as_cu())
        })
    }

    pub fn end_capture(&self) -> Result<Graph> {
        let d = driver()?;
        let mut raw: CUgraph = std::ptr::null_mut();
        check("cuStreamEndCapture", unsafe {
            (d.cuStreamEndCapture)(self.raw, &mut raw)
        })?;
        Ok(Graph { raw })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                (d.cuStreamDestroy_v2)(self.raw);
            }
        }
    }
}

pub struct Event {
    raw: CUevent,
}

impl Event {
    /// Profiler timing event (`CU_EVENT_DEFAULT`, timestamp capture enabled).
    /// Use this only for `GpuTimers`/elapsed-time measurement.
    pub fn new() -> Result<Event> {
        Event::new_with_flags(CU_EVENT_DEFAULT)
    }

    /// Non-profiler synchronization event (`CU_EVENT_DISABLE_TIMING`): skips
    /// hardware timestamp capture so host/GPU sync points are cheaper.
    pub fn new_sync() -> Result<Event> {
        Event::new_with_flags(CU_EVENT_DISABLE_TIMING)
    }

    pub fn new_with_flags(flags: c_uint) -> Result<Event> {
        let d = driver()?;
        let mut raw: CUevent = std::ptr::null_mut();
        check("cuEventCreate", unsafe {
            (d.cuEventCreate)(&mut raw, flags)
        })?;
        Ok(Event { raw })
    }

    pub fn raw(&self) -> CUevent {
        self.raw
    }

    pub fn record(&self, stream: &Stream) -> Result<()> {
        let d = driver()?;
        check("cuEventRecord", unsafe {
            (d.cuEventRecord)(self.raw, stream.raw)
        })
    }

    pub fn synchronize(&self) -> Result<()> {
        let d = driver()?;
        check("cuEventSynchronize", unsafe {
            (d.cuEventSynchronize)(self.raw)
        })
    }

    pub fn query(&self) -> Result<bool> {
        let d = driver()?;
        let rc = unsafe { (d.cuEventQuery)(self.raw) };
        if rc == CUDA_SUCCESS {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            check("cuEventQuery", rc)?;
            unreachable!()
        }
    }

    /// Elapsed milliseconds between two recorded events (`start` then `end`).
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32> {
        let d = driver()?;
        let mut ms: f32 = 0.0;
        check("cuEventElapsedTime", unsafe {
            (d.cuEventElapsedTime)(&mut ms, start.raw, end.raw)
        })?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                (d.cuEventDestroy_v2)(self.raw);
            }
        }
    }
}

/// Captured CUDA graph; instantiate to `GraphExec` before upload/launch.
pub struct Graph {
    raw: CUgraph,
}

impl Graph {
    pub fn instantiate(&self) -> Result<GraphExec> {
        let d = driver()?;
        let mut raw: CUgraphExec = std::ptr::null_mut();
        check("cuGraphInstantiateWithFlags", unsafe {
            (d.cuGraphInstantiateWithFlags)(&mut raw, self.raw, 0)
        })?;
        Ok(GraphExec { raw })
    }

    pub fn raw(&self) -> CUgraph {
        self.raw
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                (d.cuGraphDestroy)(self.raw);
            }
        }
    }
}

pub struct GraphExec {
    raw: CUgraphExec,
}

impl GraphExec {
    pub fn upload(&self, stream: &Stream) -> Result<()> {
        let d = driver()?;
        check("cuGraphUpload", unsafe {
            (d.cuGraphUpload)(self.raw, stream.raw)
        })
    }

    pub fn launch(&self, stream: &Stream) -> Result<()> {
        let d = driver()?;
        check("cuGraphLaunch", unsafe {
            (d.cuGraphLaunch)(self.raw, stream.raw)
        })
    }

    pub fn raw(&self) -> CUgraphExec {
        self.raw
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                (d.cuGraphExecDestroy)(self.raw);
            }
        }
    }
}

pub struct Module {
    raw: CUmodule,
}

impl Module {
    /// Load a cubin image (must remain valid for the duration of the call).
    pub fn load_data(image: &[u8]) -> Result<Module> {
        let d = driver()?;
        let mut raw: CUmodule = std::ptr::null_mut();
        check("cuModuleLoadData", unsafe {
            (d.cuModuleLoadData)(&mut raw, image.as_ptr() as *const c_void)
        })?;
        Ok(Module { raw })
    }

    pub fn load(path: &Path) -> Result<Module> {
        let d = driver()?;
        let cpath = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| CudaError::Invalid("module path contains NUL".into()))?;
        let mut raw: CUmodule = std::ptr::null_mut();
        check("cuModuleLoad", unsafe {
            (d.cuModuleLoad)(&mut raw, cpath.as_ptr())
        })?;
        Ok(Module { raw })
    }

    pub fn function(&self, name: &str) -> Result<Function> {
        let d = driver()?;
        let cname = CString::new(name)
            .map_err(|_| CudaError::Invalid("function name contains NUL".into()))?;
        let mut raw: CUfunction = std::ptr::null_mut();
        check("cuModuleGetFunction", unsafe {
            (d.cuModuleGetFunction)(&mut raw, self.raw, cname.as_ptr())
        })?;
        Ok(Function { raw })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                (d.cuModuleUnload)(self.raw);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Function {
    raw: CUfunction,
}

impl Function {
    pub fn raw(&self) -> CUfunction {
        self.raw
    }

    pub fn set_attribute(&self, attr: c_int, value: c_int) -> Result<()> {
        let d = driver()?;
        check("cuFuncSetAttribute", unsafe {
            (d.cuFuncSetAttribute)(self.raw, attr, value)
        })
    }

    pub fn attribute(&self, attr: c_int) -> Result<i32> {
        let d = driver()?;
        let mut val: c_int = 0;
        check("cuFuncGetAttribute", unsafe {
            (d.cuFuncGetAttribute)(&mut val, attr, self.raw)
        })?;
        Ok(val)
    }

    pub fn set_max_dynamic_shared(&self, bytes: i32) -> Result<()> {
        self.set_attribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes)
    }

    /// Launch the kernel. Each entry in `params` must point to the storage of one
    /// kernel argument (as cuLaunchKernel expects).
    pub fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        stream: Option<&Stream>,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let d = driver()?;
        let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.raw);
        let params_ptr = if params.is_empty() {
            std::ptr::null_mut()
        } else {
            params.as_mut_ptr()
        };
        check("cuLaunchKernel", unsafe {
            (d.cuLaunchKernel)(
                self.raw,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_bytes,
                stream_raw,
                params_ptr,
                std::ptr::null_mut(),
            )
        })
    }

    /// Fast packed-buffer `cuLaunchKernel` using `CU_LAUNCH_PARAM_BUFFER_POINTER`
    /// pointing directly at a caller-owned `#[repr(C)]` argument struct (no
    /// `void*` pointer array double-copy; matches Opus 5.6 `Pkg V` launch path).
    ///
    /// **ABI note**: `size_of::<A>()` must match the kernel's exact CUDA `.param`
    /// bank size (no trailing struct padding). Use `#[repr(C, packed)]` (with
    /// manual internal alignment if needed) when the final parameter is narrower
    /// than the struct's alignment (e.g., `(u64, u64, u32)` -> 20 bytes, not 24).
    pub fn launch_packed_buf<A: Copy>(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        stream: Option<&Stream>,
        args: &mut A,
    ) -> Result<()> {
        let d = driver()?;
        let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.raw);
        let mut size: usize = std::mem::size_of::<A>();
        let mut extra: [*mut c_void; 5] = [
            CU_LAUNCH_PARAM_BUFFER_POINTER,
            (args as *mut A).cast(),
            CU_LAUNCH_PARAM_BUFFER_SIZE,
            (&mut size as *mut usize).cast(),
            CU_LAUNCH_PARAM_END,
        ];
        check("cuLaunchKernel(packed)", unsafe {
            (d.cuLaunchKernel)(
                self.raw,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_bytes,
                stream_raw,
                std::ptr::null_mut(),
                extra.as_mut_ptr(),
            )
        })
    }

    /// Extended launch (`cuLaunchKernelEx`) with an explicit attribute list.
    pub fn launch_ex(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        stream: Option<&Stream>,
        attrs: &mut [CUlaunchAttribute],
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let d = driver()?;
        let params_ptr = if params.is_empty() {
            std::ptr::null_mut()
        } else {
            params.as_mut_ptr()
        };
        let cfg = CUlaunchConfig {
            grid_dim_x: grid.0,
            grid_dim_y: grid.1,
            grid_dim_z: grid.2,
            block_dim_x: block.0,
            block_dim_y: block.1,
            block_dim_z: block.2,
            shared_mem_bytes: shared_bytes,
            h_stream: stream.map_or(std::ptr::null_mut(), |s| s.raw),
            attrs: if attrs.is_empty() {
                std::ptr::null_mut()
            } else {
                attrs.as_mut_ptr()
            },
            num_attrs: attrs.len() as u32,
        };
        check("cuLaunchKernelEx", unsafe {
            (d.cuLaunchKernelEx)(&cfg, self.raw, params_ptr, std::ptr::null_mut())
        })
    }
}

// Raw copy helpers (for mapped pointers / arbitrary device addresses).
pub fn memcpy_h2d_async(
    dst: CUdeviceptr,
    src: *const u8,
    len: usize,
    stream: Option<&Stream>,
) -> Result<()> {
    let d = driver()?;
    check("cuMemcpyHtoDAsync_v2", unsafe {
        (d.cuMemcpyHtoDAsync_v2)(
            dst,
            src as *const c_void,
            len,
            stream.map_or(std::ptr::null_mut(), |s| s.raw),
        )
    })
}

pub fn memcpy_dtoh_async(
    dst: *mut u8,
    src: CUdeviceptr,
    len: usize,
    stream: Option<&Stream>,
) -> Result<()> {
    let d = driver()?;
    check("cuMemcpyDtoHAsync_v2", unsafe {
        (d.cuMemcpyDtoHAsync_v2)(
            dst as *mut c_void,
            src,
            len,
            stream.map_or(std::ptr::null_mut(), |s| s.raw),
        )
    })
}

pub fn memcpy_d2d_async(
    dst: CUdeviceptr,
    src: CUdeviceptr,
    len: usize,
    stream: Option<&Stream>,
) -> Result<()> {
    let d = driver()?;
    check("cuMemcpyDtoDAsync_v2", unsafe {
        (d.cuMemcpyDtoDAsync_v2)(
            dst,
            src,
            len,
            stream.map_or(std::ptr::null_mut(), |s| s.raw),
        )
    })
}

/// Cache-line-aligned direct driver launcher holding a `CUfunction` handle and
/// an inline `#[repr(C)]` argument struct. Passes `CU_LAUNCH_PARAM_BUFFER_POINTER`
/// straight to `cuLaunchKernel` without heap allocations or pointer-array copies
/// (Opus 5.6 `02_deepseek_nsa` `Pkg V`: saves 0.5–0.75 us under busy CPU load).
#[repr(C, align(64))]
pub struct DirectLauncher<A: Copy> {
    pub func: Function,
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub shared_bytes: u32,
    pub args: A,
}

impl<A: Copy> DirectLauncher<A> {
    pub fn new(
        func: Function,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        args: A,
    ) -> Self {
        Self {
            func,
            grid,
            block,
            shared_bytes,
            args,
        }
    }

    #[inline]
    pub fn launch(&mut self, stream: Option<&Stream>) -> Result<()> {
        self.func
            .launch_packed_buf(self.grid, self.block, self.shared_bytes, stream, &mut self.args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meminfo_is_parseable() {
        let avail = mem_available_bytes().expect("MemAvailable");
        assert!(avail > 0);
    }

    #[test]
    fn launch_config_abi_layout() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<CUlaunchAttribute>(), 72);
        assert_eq!(size_of::<CUlaunchConfig>(), 56);
        assert_eq!(offset_of!(CUlaunchConfig, h_stream), 32);
        assert_eq!(offset_of!(CUlaunchConfig, attrs), 40);
        assert_eq!(offset_of!(CUlaunchConfig, num_attrs), 48);
    }
}
