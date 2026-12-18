use anyhow::{ensure, Context, Result};
use libloading::Library;
use speech_api::Device;
use std::ffi::CStr;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[path = "native.rs"]
mod native;

pub struct Runtime {
    api: Arc<native::Api>,
    hip: Arc<Hip>,
    index: i32,
    cache: Option<(PathBuf, u64)>,
}

type HipCount = unsafe extern "C" fn(*mut i32) -> i32;
type HipName = unsafe extern "C" fn(*mut std::ffi::c_char, i32, i32) -> i32;
type HipSelect = unsafe extern "C" fn(i32) -> i32;

pub struct Hip {
    count: HipCount,
    name: HipName,
    driver_version: unsafe extern "C" fn(*mut i32) -> i32,
    select: HipSelect,
    _library: Library,
}

impl Hip {
    fn open(path: &Path) -> Result<Self> {
        // SAFETY: the three HIP entry points use the signatures in hip_runtime_api.h.
        unsafe {
            #[cfg(windows)]
            let library: Library =
                libloading::os::windows::Library::load_with_flags(path, 0x1100)?.into();
            #[cfg(not(windows))]
            let library = Library::new(path)?;
            Ok(Self {
                count: *library.get(b"hipGetDeviceCount\0")?,
                name: *library.get(b"hipDeviceGetName\0")?,
                driver_version: *library.get(b"hipDriverGetVersion\0")?,
                select: *library.get(b"hipSetDevice\0")?,
                _library: library,
            })
        }
    }

    fn count(&self) -> Result<i32> {
        let mut count = 0;
        // SAFETY: count is a valid output pointer.
        let status = unsafe { (self.count)(&mut count) };
        ensure!(status == 0, "hipGetDeviceCount failed ({status})");
        Ok(count)
    }

    fn select(&self, index: i32) -> Result<()> {
        // SAFETY: HIP validates the requested device ordinal.
        let status = unsafe { (self.select)(index) };
        ensure!(status == 0, "hipSetDevice({index}) failed ({status})");
        Ok(())
    }

    fn driver_version(&self) -> Result<i32> {
        let mut version = 0;
        // SAFETY: version is a valid output pointer.
        let status = unsafe { (self.driver_version)(&mut version) };
        ensure!(status == 0, "hipDriverGetVersion failed ({status})");
        Ok(version)
    }

    fn name(&self, index: i32) -> Result<String> {
        let mut name = [0u8; 256];
        // SAFETY: the buffer is writable for the supplied size.
        let status = unsafe { (self.name)(name.as_mut_ptr().cast(), 256, index) };
        ensure!(status == 0, "hipDeviceGetName({index}) failed ({status})");
        Ok(CStr::from_bytes_until_nul(&name)?
            .to_string_lossy()
            .into_owned())
    }
}

fn libraries(root: &Path) -> Result<(PathBuf, PathBuf)> {
    #[cfg(windows)]
    {
        let bin = root.join("runtime/gfx1103/bin").canonicalize()?;
        crate::hip::configure_sdk(root)?;
        Ok((bin.join("migraphx_c.dll"), bin.join("amdhip64_7.dll")))
    }
    #[cfg(not(windows))]
    {
        let directories = [
            std::env::var_os("SPEECH_ROCM_LIB_DIR").map(PathBuf::from),
            Some(root.join("runtime")),
            Some(PathBuf::from("/opt/rocm/lib")),
            Some(PathBuf::from("/opt/rocm/lib64")),
        ];
        let find = |name| {
            directories
                .iter()
                .flatten()
                .map(|dir| dir.join(name))
                .find(|path| path.is_file())
                .unwrap_or_else(|| PathBuf::from(name))
        };
        Ok((find("libmigraphx_c.so"), find("libamdhip64.so")))
    }
}

/// Возвращает устройства HIP для указанного комплекта ROCm.
///
/// # Errors
///
/// Возвращает ошибку загрузки нативного рантайма или перечисления устройств.
pub fn devices(root: &Path) -> Result<Vec<Device>> {
    let (native, hip) = libraries(root)?;
    let _api = native::Api::open(&native)
        .with_context(|| format!("load MIGraphX from {}", native.display()))?;
    #[cfg(windows)]
    return crate::hip::devices(hip.parent().context("missing HIP runtime directory")?);
    #[cfg(not(windows))]
    {
        let hip = Hip::open(&hip)?;
        (0..hip.count()?)
            .map(|index| {
                Ok(Device {
                    id: format!("ROCm.{index}"),
                    label: format!("GPU {index} · {}", hip.name(index)?),
                })
            })
            .collect()
    }
}

fn device_index(device: &str) -> Result<i32> {
    let index = device
        .strip_prefix("ROCm.")
        .context("expected ROCm.<HIP device index>")?
        .parse()?;
    ensure!(index >= 0, "negative HIP device index");
    Ok(index)
}

fn fingerprint_file(path: &Path, hash: &mut DefaultHasher) -> Result<()> {
    let path = path.canonicalize()?;
    let metadata = path.metadata()?;
    path.hash(hash);
    metadata.len().hash(hash);
    metadata.modified()?.hash(hash);
    Ok(())
}

fn runtime_cache(
    root: &Path,
    native: &Path,
    hip_path: &Path,
    hip: &Hip,
    index: i32,
) -> Result<(PathBuf, u64)> {
    let mut hash = DefaultHasher::new();
    "migraphx-msgpack-gpu-offload-copy-fp32-v1".hash(&mut hash);
    index.hash(&mut hash);
    fingerprint_file(native, &mut hash)?;
    hip.driver_version()?.hash(&mut hash);
    hip.name(index)?.hash(&mut hash);
    fingerprint_file(hip_path, &mut hash)?;
    #[cfg(windows)]
    {
        let bin = native.parent().context("missing AMD runtime directory")?;
        let mut files = fs::read_dir(bin)?.collect::<std::io::Result<Vec<_>>>()?;
        files.sort_by_key(|file| file.file_name());
        for file in files {
            if file
                .path()
                .extension()
                .is_some_and(|ext| ext == "dll" || ext == "exe")
            {
                fingerprint_file(&file.path(), &mut hash)?;
            }
        }
    }
    for option in [
        "MIGRAPHX_SET_GEMM_PROVIDER",
        "MIGRAPHX_DISABLE_MLIR",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HIPRTC_COMPILE_OPTIONS_APPEND",
    ] {
        std::env::var_os(option).hash(&mut hash);
    }
    let directory = std::env::var_os("SPEECH_ROCM_GRAPH_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("runtime/cache/native"));
    Ok((directory, hash.finish()))
}

fn cache_path(directory: &Path, runtime: u64, source: &Path) -> Result<PathBuf> {
    let mut hash = DefaultHasher::new();
    runtime.hash(&mut hash);
    fingerprint_file(source, &mut hash)?;
    // Exported GigaAM graphs embed their weights. Also fingerprint sibling
    // sidecars when using exports that keep tensor data in a separate file.
    let mut siblings = fs::read_dir(source.parent().context("missing model directory")?)?
        .collect::<std::io::Result<Vec<_>>>()?;
    siblings.sort_by_key(|file| file.file_name());
    for sibling in siblings {
        if sibling.file_type()?.is_file()
            && sibling.path().extension().is_none_or(|ext| ext != "onnx")
        {
            fingerprint_file(&sibling.path(), &mut hash)?;
        }
    }
    Ok(directory.join(format!("{:016x}.mxr", hash.finish())))
}

impl speech_acoustic::Runtime for Runtime {
    type Graph = native::Graph;
    const EXT: &'static str = "onnx";

    fn new(device: &str, model_dir: &Path) -> Result<Self> {
        let index = device_index(device)?;
        let root = model_dir
            .parent()
            .and_then(Path::parent)
            .context("missing ROCm backend directory")?;
        let (native, hip_path) = libraries(root)?;
        let api = Arc::new(
            native::Api::open(&native)
                .with_context(|| format!("load MIGraphX from {}", native.display()))?,
        );
        let hip = Arc::new(
            Hip::open(&hip_path)
                .with_context(|| format!("load HIP from {}", hip_path.display()))?,
        );
        ensure!(index < hip.count()?, "selected HIP device is unavailable");
        #[cfg(windows)]
        ensure!(
            devices(root)?.iter().any(|d| d.id == device),
            "selected HIP device is unsupported by this package"
        );
        let cache = runtime_cache(root, &native, &hip_path, &hip, index)
            .map_err(|error| eprintln!("MIGraphX cache fingerprint unavailable: {error:#}"))
            .ok();
        Ok(Self {
            api,
            hip,
            index,
            cache,
        })
    }

    fn graph(&mut self, path: &Path) -> Result<Self::Graph> {
        let native_batch = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .is_some_and(|stem| stem.starts_with("encoder_") && !stem.ends_with("_0"));
        let prepared;
        let path = if native_batch {
            prepared = path.with_extension("native.onnx");
            ensure!(
                prepared.is_file(),
                "missing {}; run Python/tools/rocm/prepare_models.py",
                prepared.display()
            );
            &prepared
        } else {
            path
        };
        let cache = self.cache.as_ref().and_then(|(directory, runtime)| {
            cache_path(directory, *runtime, path)
                .map_err(|error| eprintln!("MIGraphX graph fingerprint unavailable: {error:#}"))
                .ok()
        });
        native::Graph::load(
            self.api.clone(),
            self.hip.clone(),
            path,
            self.index,
            cache.as_deref(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_ids_are_explicit_and_provider_specific() {
        assert_eq!(device_index("ROCm.3").unwrap(), 3);
        for invalid in ["Vulkan.0", "CPU", "ROCm", "ROCm.-1", "ROCm.2147483648"] {
            assert!(device_index(invalid).is_err(), "{invalid}");
        }
    }
    #[test]
    #[ignore = "requires installed CTC graph and compatible ROCm hardware"]
    fn native_ctc_head() -> Result<()> {
        use speech_acoustic::{Graph as _, Runtime as _, TensorData as _};
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let device = devices(root)?
            .into_iter()
            .next()
            .context("no compatible GPU")?;
        eprintln!("{}", device.label);
        let model = root.join("models/ctc");
        let mut runtime = Runtime::new(&device.id, &model)?;
        let mut graph = runtime.graph(&model.join("stream_160ms/raw.onnx"))?;
        ensure!(
            graph.devices().contains(&device.id),
            "missing GPU assignment"
        );
        graph.infer()?;
        let tensor = graph.output(0)?;
        ensure!(tensor.dims()? == [1, 4, 61], "unexpected CTC head shape");
        for frame in tensor.floats()?.as_chunks::<61>().0 {
            let sum: f32 = frame.iter().map(|x| x.exp()).sum();
            ensure!((sum - 1.0).abs() < 1e-4, "invalid CTC probabilities: {sum}");
        }
        Ok(())
    }
    #[cfg(windows)]
    #[test]
    #[ignore = "requires bundled MIGraphX and a gfx1103 GPU"]
    fn same_topology_uses_each_models_weights() -> Result<()> {
        use speech_acoustic::{Graph as _, Runtime as _, TensorData as _};
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let device = devices(root)?
            .into_iter()
            .next()
            .context("missing ROCm GPU")?;
        let mut runtime = Runtime::new(&device.id, &root.join("models/test"))?;
        for (model, expected) in [("first", 2.0), ("second", 5.0), ("first", 2.0)] {
            let mut graph =
                runtime.graph(&root.join("tests/data").join(model).join("head.onnx"))?;
            ensure!(
                graph.devices().contains(&device.id),
                "missing GPU assignment"
            );
            graph.infer()?;
            assert_eq!(graph.output(0)?.floats()?, &[expected; 16]);
        }
        Ok(())
    }
}
