use anyhow::{ensure, Context, Result};
use libloading::os::windows::Library;
use speech_api::Device;
use std::{
    ffi::{CStr, OsStr},
    os::windows::ffi::OsStrExt,
    path::Path,
};

// MIGraphX uses the UCRT getenv table. SetEnvironmentVariableW alone only
// updates the Win32 environment, and leaves the compiler using its defaults.
fn set_sdk_option(key: &str, value: &OsStr) -> Result<()> {
    extern "C" {
        fn _wputenv_s(key: *const u16, value: *const u16) -> i32;
    }
    let key_wide: Vec<_> = key.encode_utf16().chain([0]).collect();
    let value_wide: Vec<_> = value.encode_wide().chain([0]).collect();
    // SAFETY: both strings are NUL terminated and live throughout the call.
    let status = unsafe { _wputenv_s(key_wide.as_ptr(), value_wide.as_ptr()) };
    ensure!(status == 0, "setting ROCm option {key} failed ({status})");
    Ok(())
}

// Windows x64 HIP SDK 10.1.0a20260822, hip_runtime_api.h:
// sizeof(hipDeviceProp_tR0600) == 1472, offsetof(gcnArchName) == 1160.
// Keep the unused fields opaque and preserve the native pointer alignment.
#[repr(C, align(8))]
struct DeviceProperties {
    name: [u8; 256],
    fields: [u8; 904],
    architecture: [u8; 256],
    tail: [u8; 56],
}

fn supported(architecture: &CStr) -> bool {
    architecture.to_bytes().split(|&c| c == b':').next() == Some(b"gfx1103")
}

pub fn devices(bin: &Path) -> Result<Vec<Device>> {
    let dll = bin.join("amdhip64_7.dll").canonicalize()?;
    // SAFETY: the pinned HIP SDK exports these C functions with the signatures
    // below. All calls finish before unloading the library. The name buffer
    // belongs to us and the HIP ordinal is bounded by hipGetDeviceCount.
    unsafe {
        let hip = Library::load_with_flags(dll, 0x1100).context("load AMD HIP runtime")?;
        let count = hip.get::<unsafe extern "C" fn(*mut i32) -> i32>(b"hipGetDeviceCount\0")?;
        let properties = hip.get::<unsafe extern "C" fn(*mut DeviceProperties, i32) -> i32>(
            b"hipGetDevicePropertiesR0600\0",
        )?;
        let mut size = 0;
        let status = count(&mut size);
        ensure!(status == 0, "hipGetDeviceCount failed ({status})");
        let mut devices = Vec::new();
        for index in 0..size {
            let mut info = std::mem::MaybeUninit::zeroed();
            let status = properties(info.as_mut_ptr(), index);
            ensure!(
                status == 0,
                "hipGetDeviceProperties({index}) failed ({status})"
            );
            let info = info.assume_init();
            if supported(CStr::from_bytes_until_nul(&info.architecture)?) {
                let name = CStr::from_bytes_until_nul(&info.name)?.to_string_lossy();
                devices.push(Device {
                    id: format!("ROCm.{index}"),
                    label: format!("GPU {index} · {name}"),
                });
            }
        }
        Ok(devices)
    }
}

// Configure process-wide settings for the bundled AMD libraries.
pub fn configure_sdk(root: &Path) -> Result<()> {
    static CONFIGURED: std::sync::Mutex<Option<std::path::PathBuf>> = std::sync::Mutex::new(None);
    let mut configured = CONFIGURED
        .lock()
        .map_err(|_| anyhow::anyhow!("ROCm cache setup interrupted"))?;
    let runtime = root.join("runtime").canonicalize()?;
    if let Some(previous) = configured.as_ref() {
        ensure!(
            previous == &runtime,
            "ROCm runtime changed; restart Speech Desktop"
        );
        return Ok(());
    }
    // MIGraphX emits int64_t(-9223372036854775808) in streaming Clip kernels.
    // Clang computes INT64_MIN correctly but -Werror rejects the literal.
    const KEY: &str = "HIPRTC_COMPILE_OPTIONS_APPEND";
    const FLAG: &str = "-Wno-error=implicitly-unsigned-literal";
    let mut flags = std::env::var_os(KEY).unwrap_or_default();
    if !flags
        .to_string_lossy()
        .split_whitespace()
        .any(|arg| arg == FLAG)
    {
        if !flags.is_empty() {
            flags.push(" ");
        }
        flags.push(FLAG);
        set_sdk_option(KEY, &flags)?;
    }
    // Use the FP32 rocBLAS configuration validated against the SSL reference.
    // MIGraphX reads these options per process, so all models share this mode.
    set_sdk_option("MIGRAPHX_DISABLE_MLIR", OsStr::new("1"))?;
    set_sdk_option("MIGRAPHX_SET_GEMM_PROVIDER", OsStr::new("rocblas"))?;
    let bin = std::path::absolute(root.join("runtime/gfx1103/bin"))?;
    set_sdk_option(
        "ROCBLAS_TENSILE_LIBPATH",
        bin.join("rocblas/library").as_os_str(),
    )?;
    set_sdk_option(
        "HIPBLASLT_TENSILE_LIBPATH",
        bin.join("hipblaslt/library").as_os_str(),
    )?;
    const PROFILE: &str = "gfx1103-rocblas-fp32-v1";
    let miopen = std::path::absolute(root.join("runtime/cache").join(PROFILE).join("miopen"))?;
    for (key, directory) in [
        ("MIOPEN_USER_DB_PATH", miopen.join("db")),
        ("MIOPEN_CUSTOM_CACHE_DIR", miopen.join("kernels")),
    ] {
        std::fs::create_dir_all(&directory).context("create MIOpen cache")?;
        set_sdk_option(key, directory.as_os_str())?;
    }
    *configured = Some(runtime);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exposes_only_installed_kernel_architecture() {
        assert!(supported(c"gfx1103"));
        assert!(supported(c"gfx1103:xnack-"));
        assert!(!supported(c"gfx1100"));
        assert_eq!(std::mem::size_of::<DeviceProperties>(), 1472);
        assert_eq!(std::mem::offset_of!(DeviceProperties, architecture), 1160);
    }
}
