use anyhow::{ensure, Context, Result};
use libloading::Library;
use speech_api::Device;
use std::{
    ffi::{c_char, c_void, CStr, CString},
    path::Path,
    ptr,
    sync::Arc,
};

#[repr(C)]
#[derive(Default)]
struct PortInfo {
    kind: i32,
    rank: i32,
    dims: [i64; 8],
}

#[repr(C)]
struct Input {
    data: *const u8,
    size: usize,
}

type Handle = *mut c_void;
type DeviceInfo = unsafe extern "C" fn(i32, *mut c_char, *mut c_char) -> i32;

struct Api {
    error: unsafe extern "C" fn() -> *const c_char,
    count: unsafe extern "C" fn(*mut i32) -> i32,
    device: DeviceInfo,
    open: unsafe extern "C" fn(i32, *const c_char, *mut Handle, *mut i32) -> i32,
    close: unsafe extern "C" fn(Handle),
    port: unsafe extern "C" fn(Handle, i32, i32, *mut PortInfo) -> i32,
    infer: unsafe extern "C" fn(Handle, *const Input, usize) -> i32,
    output: unsafe extern "C" fn(Handle, i32, *mut u8, usize) -> i32,
    _library: Library,
}

impl Api {
    fn load(root: &Path) -> Result<Self> {
        let path = root.join("runtime").join(format!(
            "{}speech_cuda_adapter{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        ));
        let absolute = path.canonicalize().with_context(|| {
            format!(
                "Install the CUDA adapter and NVIDIA TensorRT and CUDA libraries: {}",
                path.display()
            )
        })?;
        // SAFETY: This installation path contains the project's native adapter, which is trusted as executable code.
        #[cfg(windows)]
        let library = unsafe {
            use libloading::os::windows::{
                Library as WindowsLibrary, LOAD_WITH_ALTERED_SEARCH_PATH,
            };
            WindowsLibrary::load_with_flags(absolute, LOAD_WITH_ALTERED_SEARCH_PATH)
                .map(Library::from)
        };
        // SAFETY: The absolute path identifies the project's trusted native library.
        #[cfg(not(windows))]
        let library = unsafe { Library::new(absolute) };
        let library = library.context("Cannot load CUDA adapter")?;
        // SAFETY: These versioned symbols have the signatures defined in adapter.cpp.
        // The library stays loaded for as long as any of these functions can be called.
        unsafe {
            Ok(Self {
                error: *library.get(b"speech_cuda_v1_error")?,
                count: *library.get(b"speech_cuda_v1_count")?,
                device: *library.get(b"speech_cuda_v1_device")?,
                open: *library.get(b"speech_cuda_v1_open")?,
                close: *library.get(b"speech_cuda_v1_close")?,
                port: *library.get(b"speech_cuda_v1_port")?,
                infer: *library.get(b"speech_cuda_v1_infer")?,
                output: *library.get(b"speech_cuda_v1_output")?,
                _library: library,
            })
        }
    }

    fn check(&self, status: i32) -> Result<()> {
        // SAFETY: On this thread the adapter always returns a live, NUL-terminated diagnostic.
        ensure!(
            status == 0,
            "TensorRT: {}",
            unsafe { CStr::from_ptr((self.error)()) }.to_string_lossy()
        );
        Ok(())
    }

    fn device(&self, index: i32) -> Result<(String, String)> {
        let mut name = [0; 256];
        let mut key = [0; 33];
        // SAFETY: Both writable arrays have the sizes required by the adapter.
        self.check(unsafe { (self.device)(index, name.as_mut_ptr(), key.as_mut_ptr()) })?;
        // SAFETY: Success guarantees that the adapter wrote NUL-terminated strings within both arrays.
        let (name, key) = unsafe { (CStr::from_ptr(name.as_ptr()), CStr::from_ptr(key.as_ptr())) };
        Ok((
            name.to_string_lossy().into_owned(),
            key.to_str()?.to_owned(),
        ))
    }
}

/// Перечисляет GPU через нативный CUDA Runtime.
///
/// # Errors
/// Возвращает ошибку загрузки адаптера или диагностику CUDA.
pub fn devices(root: &Path) -> Result<Vec<Device>> {
    let api = Api::load(root)?;
    let mut count = 0;
    // SAFETY: The adapter writes only one i32.
    api.check(unsafe { (api.count)(&mut count) })?;
    (0..count)
        .map(|index| {
            let (name, _) = api.device(index)?;
            Ok(Device {
                id: format!("CUDA.{index}"),
                label: format!("GPU {index} · {name}"),
            })
        })
        .collect()
}

fn device_index(device: &str) -> Result<i32> {
    let index = device
        .strip_prefix("CUDA.")
        .context("expected CUDA.N")?
        .parse()
        .context("invalid CUDA device index")?;
    ensure!(index >= 0, "invalid CUDA device index");
    Ok(index)
}

pub(crate) fn device_key(root: &Path, device: &str) -> Result<String> {
    let (_, key) = Api::load(root)?.device(device_index(device)?)?;
    ensure!(
        key.len() == 32 && key.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "invalid CUDA device UUID"
    );
    Ok(key)
}

pub struct Runtime {
    api: Arc<Api>,
    index: i32,
}

impl speech_acoustic::Runtime for Runtime {
    type Graph = Graph;
    const EXT: &'static str = "engine";

    fn installed(path: &Path) -> bool {
        path.is_file() && path.with_extension("ports").is_file()
    }

    fn new(device: &str, dir: &Path) -> Result<Self> {
        let index = device_index(device)?;
        let root = dir
            .ancestors()
            .nth(4)
            .context("missing CUDA backend directory")?;
        let api = Arc::new(Api::load(root)?);
        let (_, uuid) = api.device(index)?;
        ensure!(
            dir.ancestors()
                .nth(2)
                .and_then(Path::file_name)
                .and_then(|part| part.to_str())
                == Some(uuid.as_str()),
            "TensorRT package belongs to another GPU"
        );
        Ok(Self { api, index })
    }

    fn graph(&mut self, path: &Path) -> Result<Graph> {
        let result = (|| {
            let path = CString::new(path.to_str().context("invalid UTF-8 engine path")?)?;
            let mut handle = ptr::null_mut();
            let mut counts = [0; 2];
            // SAFETY: The path is NUL-terminated and the adapter writes a handle and two counts.
            let status = unsafe {
                (self.api.open)(self.index, path.as_ptr(), &mut handle, counts.as_mut_ptr())
            };
            self.api.check(status)?;
            ensure!(!handle.is_null(), "missing TensorRT graph handle");
            let mut graph = Graph {
                api: self.api.clone(),
                handle,
                counts,
                inputs: Vec::new(),
                outputs: Vec::new(),
                devices: vec![format!("CUDA.{}", self.index)],
            };
            ensure!(
                counts.into_iter().all(|count| (1..=4096).contains(&count)),
                "invalid TensorRT port counts"
            );
            graph.inputs = (0..counts[0])
                .map(|index| graph.port(0, index))
                .collect::<Result<_>>()?;
            Ok(graph)
        })();
        result.with_context(|| format!("TensorRT: {}", path.display()))
    }
}

pub struct Graph {
    api: Arc<Api>,
    handle: Handle,
    counts: [i32; 2],
    inputs: Vec<Tensor>,
    outputs: Vec<Tensor>,
    devices: Vec<String>,
}

impl Graph {
    fn port(&self, group: i32, index: i32) -> Result<Tensor> {
        let mut port = PortInfo::default();
        // SAFETY: The handle is live and port is writable. The group is one of the two graph I/O groups.
        self.api
            .check(unsafe { (self.api.port)(self.handle, group, index, &mut port) })?;
        let dims = port
            .dims
            .get(..usize::try_from(port.rank)?)
            .context("invalid tensor rank")?;
        let n = dims
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(usize::try_from(dim).ok()?))
            .context("invalid tensor shape")?;
        ensure!(n <= 134217728, "oversized tensor");
        let data = match port.kind {
            0 => Data::F(vec![0.; n]),
            1 => Data::I(vec![0; n]),
            _ => anyhow::bail!("unsupported TensorRT data type"),
        };
        Ok(Tensor {
            dims: dims.to_vec(),
            data,
        })
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: This graph uniquely owns the handle and keeps its adapter library loaded.
        unsafe { (self.api.close)(self.handle) };
    }
}
#[derive(Clone)]
pub struct Tensor {
    dims: Vec<i64>,
    data: Data,
}
#[derive(Clone)]
enum Data {
    F(Vec<f32>),
    I(Vec<i64>),
}
impl Tensor {
    fn bytes(&mut self) -> &mut [u8] {
        match &mut self.data {
            Data::F(v) => bytemuck::cast_slice_mut(v),
            Data::I(v) => bytemuck::cast_slice_mut(v),
        }
    }
}
impl speech_acoustic::TensorData for Tensor {
    fn dims(&self) -> Result<Vec<i64>> {
        Ok(self.dims.clone())
    }
    fn floats(&self) -> Result<&[f32]> {
        match &self.data {
            Data::F(v) => Ok(v),
            _ => anyhow::bail!("expected FP32"),
        }
    }
    fn integers(&self) -> Result<&[i64]> {
        match &self.data {
            Data::I(v) => Ok(v),
            _ => anyhow::bail!("expected INT64"),
        }
    }
}
impl Graph {
    fn input(&mut self, i: usize) -> Result<&mut Tensor> {
        self.inputs.get_mut(i).context("missing input")
    }
}
impl speech_acoustic::Graph for Graph {
    type Tensor = Tensor;
    fn devices(&self) -> &[String] {
        &self.devices
    }
    fn width(&self, i: usize) -> Result<usize> {
        Ok((*self
            .inputs
            .get(i)
            .and_then(|t| t.dims.last())
            .context("missing axis")?)
        .try_into()?)
    }
    fn put_f32(&mut self, i: usize, data: &[f32]) -> Result<()> {
        let Data::F(v) = &mut self.input(i)?.data else {
            anyhow::bail!("expected FP32")
        };
        ensure!(v.len() == data.len(), "wrong input size");
        v.copy_from_slice(data);
        Ok(())
    }
    fn scalar(&mut self, i: usize, value: i64) -> Result<()> {
        let Data::I(v) = &mut self.input(i)?.data else {
            anyhow::bail!("expected INT64")
        };
        ensure!(v.len() == 1, "expected scalar");
        v[0] = value;
        Ok(())
    }
    fn infer(&mut self) -> Result<()> {
        let inputs = self
            .inputs
            .iter_mut()
            .map(|tensor| {
                let bytes = tensor.bytes();
                Input {
                    data: bytes.as_ptr(),
                    size: bytes.len(),
                }
            })
            .collect::<Vec<_>>();
        // SAFETY: All input buffers remain borrowed through this synchronous call.
        let status = unsafe { (self.api.infer)(self.handle, inputs.as_ptr(), inputs.len()) };
        self.api.check(status)?;
        self.outputs = (0..self.counts[1])
            .map(|index| {
                let mut tensor = self.port(1, index)?;
                let bytes = tensor.bytes();
                // SAFETY: The graph is live and bytes is writable for its entire length.
                let status = unsafe {
                    (self.api.output)(self.handle, index, bytes.as_mut_ptr(), bytes.len())
                };
                self.api.check(status)?;
                Ok(tensor)
            })
            .collect::<Result<_>>()?;
        Ok(())
    }
    fn output(&self, i: usize) -> Result<Tensor> {
        self.outputs.get(i).cloned().context("missing output")
    }
    fn copy(&mut self, i: usize, t: &Tensor) -> Result<()> {
        let dst = self.input(i)?;
        ensure!(
            match (&dst.data, &t.data) {
                (Data::F(a), Data::F(b)) => a.len() == b.len(),
                (Data::I(a), Data::I(b)) => a.len() == b.len(),
                _ => false,
            },
            "incompatible ports"
        );
        dst.data.clone_from(&t.data);
        Ok(())
    }
    fn carry(&mut self, start: usize) -> Result<()> {
        for i in start..self.inputs.len() {
            self.copy(i, &self.output(i)?)?;
        }
        Ok(())
    }
    fn zero(&mut self, start: usize) -> Result<()> {
        for t in self.inputs.iter_mut().skip(start) {
            t.bytes().fill(0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_adapter() {
        assert!(devices(Path::new("missing-cuda-test")).is_err());
    }
}
