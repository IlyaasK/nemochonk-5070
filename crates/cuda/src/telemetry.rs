//! Zero-link-dependency NVML Power, Clock, Throttle & Energy Telemetry.
//!
//! Dynamically loads `libnvidia-ml.so.1` via `dlopen`. Gracefully returns
//! `None` / `Err` if NVML is absent or a specific counter is unsupported.
//!
//! Key insight from Opus 5.6 dossiers 1 & 3: Blackwell SM clocks collapse
//! under SW Power Cap (`throttle_reasons & 0x4`) after ~27–30 us of heavy
//! HMMA+L2 load! Always log SM clock, power (W), SW power-cap bit (`0x4`),
//! and energy (mJ) alongside latency.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::sync::LazyLock;

pub const NVML_CLOCK_SM: c_int = 1;
pub const NVML_CLOCK_MEM: c_int = 2;
pub const NVML_TEMP_GPU: c_int = 0;
/// `nvmlClocksEventReasonSwPowerCap` bitmask.
pub const NVML_THROTTLE_SW_POWER_CAP: u64 = 0x0000_0000_0000_0004;

type NvmlReturn = c_int;
type NvmlDevice = *mut c_void;

type FnNvmlInit = unsafe extern "C" fn() -> NvmlReturn;
type FnNvmlGetHandle = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> NvmlReturn;
type FnNvmlGetClockInfo = unsafe extern "C" fn(NvmlDevice, c_int, *mut c_uint) -> NvmlReturn;
type FnNvmlGetPowerUsage = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
type FnNvmlGetThrottleReasons = unsafe extern "C" fn(NvmlDevice, *mut u64) -> NvmlReturn;
type FnNvmlGetTotalEnergy = unsafe extern "C" fn(NvmlDevice, *mut u64) -> NvmlReturn;
type FnNvmlGetTemp = unsafe extern "C" fn(NvmlDevice, c_int, *mut c_uint) -> NvmlReturn;

struct NvmlLib {
    get_handle: FnNvmlGetHandle,
    get_clock: FnNvmlGetClockInfo,
    get_power_mw: Option<FnNvmlGetPowerUsage>,
    get_throttle: Option<FnNvmlGetThrottleReasons>,
    get_energy_mj: Option<FnNvmlGetTotalEnergy>,
    get_temp: Option<FnNvmlGetTemp>,
}

unsafe impl Send for NvmlLib {}
unsafe impl Sync for NvmlLib {}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

static NVML: LazyLock<Option<NvmlLib>> = LazyLock::new(|| unsafe {
    let name = CString::new("libnvidia-ml.so.1").ok()?;
    let handle = dlopen(name.as_ptr(), 2);
    if handle.is_null() {
        return None;
    }
    macro_rules! opt_sym {
        ($name:literal) => {{
            let cname = CString::new($name).ok()?;
            let p = dlsym(handle, cname.as_ptr());
            if p.is_null() {
                None
            } else {
                #[allow(clippy::missing_transmute_annotations)]
                Some(std::mem::transmute::<*mut c_void, _>(p))
            }
        }};
    }
    let init: FnNvmlInit = opt_sym!("nvmlInit_v2")?;
    if init() != 0 {
        return None;
    }
    let get_handle: FnNvmlGetHandle = opt_sym!("nvmlDeviceGetHandleByIndex_v2")?;
    let get_clock: FnNvmlGetClockInfo = opt_sym!("nvmlDeviceGetClockInfo")?;
    let get_power_mw = opt_sym!("nvmlDeviceGetPowerUsage");
    let get_throttle = opt_sym!("nvmlDeviceGetCurrentClocksEventReasons")
        .or_else(|| opt_sym!("nvmlDeviceGetCurrentClocksThrottleReasons"));
    let get_energy_mj = opt_sym!("nvmlDeviceGetTotalEnergyConsumption");
    let get_temp = opt_sym!("nvmlDeviceGetTemperature");
    Some(NvmlLib {
        get_handle,
        get_clock,
        get_power_mw,
        get_throttle,
        get_energy_mj,
        get_temp,
    })
});

/// Point-in-time NVML sample for one GPU.
#[derive(Debug, Clone, Copy, Default)]
pub struct NvmlSample {
    pub sm_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub power_w: f32,
    pub throttle_reasons: u64,
    pub sw_power_cap: bool,
    pub energy_mj: u64,
    pub temp_c: u32,
}

impl NvmlSample {
    /// Energy consumed between `before` and `self` in millijoules.
    pub fn delta_energy_mj(self, before: NvmlSample) -> u64 {
        self.energy_mj.saturating_sub(before.energy_mj)
    }
}

/// Lightweight handle for polling NVML telemetry without CUDA context overhead.
pub struct NvmlTelemetry {
    dev: NvmlDevice,
}

unsafe impl Send for NvmlTelemetry {}
unsafe impl Sync for NvmlTelemetry {}

impl NvmlTelemetry {
    pub fn open(device_ordinal: u32) -> Option<Self> {
        let lib = NVML.as_ref()?;
        let mut dev: NvmlDevice = std::ptr::null_mut();
        let rc = unsafe { (lib.get_handle)(device_ordinal, &mut dev) };
        if rc == 0 && !dev.is_null() {
            Some(Self { dev })
        } else {
            None
        }
    }

    pub fn sample(&self) -> NvmlSample {
        let Some(lib) = NVML.as_ref() else {
            return NvmlSample::default();
        };
        let mut out = NvmlSample::default();
        let mut val_u32: c_uint = 0;
        let mut val_u64: u64 = 0;
        unsafe {
            if (lib.get_clock)(self.dev, NVML_CLOCK_SM, &mut val_u32) == 0 {
                out.sm_clock_mhz = val_u32;
            }
            if (lib.get_clock)(self.dev, NVML_CLOCK_MEM, &mut val_u32) == 0 {
                out.mem_clock_mhz = val_u32;
            }
            if let Some(f) = lib.get_power_mw {
                if f(self.dev, &mut val_u32) == 0 {
                    out.power_w = val_u32 as f32 * 0.001;
                }
            }
            if let Some(f) = lib.get_throttle {
                if f(self.dev, &mut val_u64) == 0 {
                    out.throttle_reasons = val_u64;
                    out.sw_power_cap = (val_u64 & NVML_THROTTLE_SW_POWER_CAP) != 0;
                }
            }
            if let Some(f) = lib.get_energy_mj {
                if f(self.dev, &mut val_u64) == 0 {
                    out.energy_mj = val_u64;
                }
            }
            if let Some(f) = lib.get_temp {
                if f(self.dev, NVML_TEMP_GPU, &mut val_u32) == 0 {
                    out.temp_c = val_u32;
                }
            }
        }
        out
    }
}
