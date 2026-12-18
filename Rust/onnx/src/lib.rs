#![doc = include_str!("../README.md")]

use anyhow::{bail, ensure, Context, Result};
use ort::{
    environment::Environment,
    session::{builder::SessionBuilder, Session, SessionInputValue},
    value::{DynValue, Tensor, TensorElementType, ValueType},
    AsPointer,
};
use speech_acoustic::TensorData;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

struct Host {
    env: Environment,
    plugins: HashMap<&'static str, PathBuf>,
}

static HOST: Mutex<Option<Host>> = Mutex::new(None);

fn host(root: &Path) -> Result<std::sync::MutexGuard<'static, Option<Host>>> {
    let mut state = HOST
        .lock()
        .map_err(|_| anyhow::anyhow!("ONNX Runtime initialization interrupted"))?;
    if state.is_none() {
        let path = root
            .join("runtime")
            .join(library_name("onnxruntime"))
            .canonicalize()
            .context("missing ONNX Runtime host")?;
        let env = ort::init_from(&path)?.build()?;
        *state = Some(Host {
            env,
            plugins: HashMap::new(),
        });
    }
    Ok(state)
}

/// Регистрирует внешнюю библиотеку провайдера в общем окружении процесса.
///
/// Повторный вызов с тем же именем и путём использует имеющуюся регистрацию.
///
/// # Errors
///
/// Возвращает ошибку пути, загрузки хоста, регистрации или смены библиотеки под уже занятым именем.
pub fn environment(root: &Path, registration: &'static str, plugin: &Path) -> Result<Environment> {
    let plugin = plugin
        .canonicalize()
        .with_context(|| format!("Execution provider: {}", plugin.display()))?;
    let mut state = host(root)?;
    let host = state.as_mut().context("missing ONNX Runtime host")?;
    if let Some(old) = host.plugins.get(registration) {
        ensure!(
            old == &plugin,
            "provider library changed; restart Speech Desktop"
        );
    } else {
        host.env
            .register_ep_library(registration, &plugin)
            .with_context(|| format!("register {}", plugin.display()))?;
        host.plugins.insert(registration, plugin);
    }
    Ok(host.env.clone())
}

/// Добавляет платформенные префикс и расширение динамической библиотеки к `stem`.
pub fn library_name(stem: &str) -> String {
    format!(
        "{}{stem}.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    )
}
/// Сессия ONNX Runtime с буферами входов и результатами последнего шага.
pub struct Graph {
    session: Session,
    inputs: Vec<DynValue>,
    outputs: Vec<OrtTensor>,
    devices: Vec<String>,
}

/// Совместно владеет выходным тензором ORT и реализует [`speech_acoustic::TensorData`].
#[derive(Clone)]
pub struct OrtTensor(Arc<DynValue>);

impl TensorData for OrtTensor {
    fn floats(&self) -> Result<&[f32]> {
        Ok(self.0.try_extract_tensor::<f32>()?.1)
    }
    fn integers(&self) -> Result<&[i64]> {
        Ok(self.0.try_extract_tensor::<i64>()?.1)
    }
    fn dims(&self) -> Result<Vec<i64>> {
        Ok(self
            .0
            .dtype()
            .tensor_shape()
            .context("expected ONNX tensor")?
            .to_vec())
    }
}

// ORT exposes graph placement through its native API. Copy the names while
// the session owns the subgraph array and its NUL-terminated strings.
fn assigned_devices(session: &Session, provider: &str, label: &str) -> Result<Vec<String>> {
    let api = ort::api();
    let mut graphs = std::ptr::null();
    let mut count = 0;
    let mut devices = std::collections::BTreeSet::new();
    // SAFETY: all output pointers refer to local variables. After success,
    // ORT guarantees count entries, each valid for the session lifetime.
    unsafe {
        ort::Error::result_from_status((api.Session_GetEpGraphAssignmentInfo)(
            session.ptr(),
            &mut graphs,
            &mut count,
        ))?;
        for index in 0..count {
            let mut name = std::ptr::null();
            ort::Error::result_from_status((api.EpAssignedSubgraph_GetEpName)(
                *graphs.add(index),
                &mut name,
            ))?;
            let name = std::ffi::CStr::from_ptr(name).to_str()?;
            devices.insert(
                if name == provider {
                    label
                } else if name == "CPUExecutionProvider" {
                    "CPU"
                } else {
                    name
                }
                .to_owned(),
            );
        }
    }
    Ok(devices.into_iter().collect())
}

impl Graph {
    /// Открывает статический ONNX-граф с настроенным провайдером и проверяет размещение.
    ///
    /// `provider` — имя execution provider в ORT, `label` — обозначение устройства в отчёте.
    ///
    /// # Errors
    ///
    /// Возвращает ошибку при сбое загрузки, неподдерживаемых именах, размерах или типах входов,
    /// а также при отсутствии назначения энкодера на выбранный провайдер.
    pub fn load(
        mut builder: SessionBuilder,
        path: &Path,
        provider: &str,
        label: &str,
    ) -> Result<Self> {
        let session = builder
            .commit_from_file(path)
            .with_context(|| format!("load {label} graph {}", path.display()))?;
        let mut inputs = Vec::new();
        for (i, port) in session.inputs().iter().enumerate() {
            ensure!(
                port.name() == format!("input_{i}"),
                "unexpected ONNX input {} in {}",
                port.name(),
                path.display()
            );
            let ValueType::Tensor { ty, shape, .. } = port.dtype() else {
                bail!("expected tensor input")
            };
            ensure!(
                shape.iter().all(|&d| d > 0),
                "expected fixed ONNX input dimensions for {}",
                port.name()
            );
            let count = shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d as usize))
                .context("ONNX input too large")?;
            inputs.push(match ty {
                TensorElementType::Float32 => {
                    Tensor::from_array((shape.to_vec(), vec![0f32; count]))?.into_dyn()
                }
                TensorElementType::Int64 => {
                    Tensor::from_array((shape.to_vec(), vec![0i64; count]))?.into_dyn()
                }
                other => bail!("unsupported ONNX port type {other:?}"),
            });
        }
        let devices = assigned_devices(&session, provider, label)?;
        if path
            .file_stem()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("encoder_") || matches!(n, "step" | "step_packed"))
        {
            ensure!(
                devices.iter().any(|name| name == label),
                "no encoder operators assigned to {label} in {}",
                path.display()
            );
        }
        Ok(Graph {
            session,
            inputs,
            outputs: vec![],
            devices,
        })
    }
}
impl speech_acoustic::Graph for Graph {
    type Tensor = OrtTensor;
    fn devices(&self) -> &[String] {
        &self.devices
    }
    fn width(&self, i: usize) -> Result<usize> {
        let shape = self
            .inputs
            .get(i)
            .and_then(|v| v.dtype().tensor_shape())
            .context("missing input tensor")?;
        Ok(usize::try_from(
            *shape.last().context("missing time axis")?,
        )?)
    }
    fn put_f32(&mut self, i: usize, data: &[f32]) -> Result<()> {
        let (_, dst) = self
            .inputs
            .get_mut(i)
            .context("missing input")?
            .try_extract_tensor_mut::<f32>()?;
        ensure!(dst.len() == data.len(), "unexpected ONNX input size");
        dst.copy_from_slice(data);
        Ok(())
    }
    fn scalar(&mut self, i: usize, v: i64) -> Result<()> {
        let (_, dst) = self
            .inputs
            .get_mut(i)
            .context("missing scalar")?
            .try_extract_tensor_mut::<i64>()?;
        ensure!(dst.len() == 1, "expected i64 scalar");
        dst[0] = v;
        Ok(())
    }
    fn infer(&mut self) -> Result<()> {
        let values: Vec<SessionInputValue> = self.inputs.iter().map(Into::into).collect();
        self.outputs = self
            .session
            .run(values.as_slice())?
            .into_iter()
            .map(|(_, v)| OrtTensor(Arc::new(v)))
            .collect();
        Ok(())
    }
    fn output(&self, i: usize) -> Result<OrtTensor> {
        self.outputs.get(i).cloned().context("missing graph output")
    }
    fn copy(&mut self, i: usize, t: &OrtTensor) -> Result<()> {
        if let Ok(src) = t.floats() {
            self.put_f32(i, src)
        } else {
            let src = t.integers()?;
            let (_, dst) = self
                .inputs
                .get_mut(i)
                .context("missing integer input")?
                .try_extract_tensor_mut::<i64>()?;
            ensure!(dst.len() == src.len(), "incompatible integer ports");
            dst.copy_from_slice(src);
            Ok(())
        }
    }
    fn carry(&mut self, start: usize) -> Result<()> {
        for i in start..self.inputs.len() {
            self.copy(i, &self.output(i)?)?;
        }
        Ok(())
    }
    fn zero(&mut self, start: usize) -> Result<()> {
        for dst in &mut self.inputs[start..] {
            if dst.dtype().tensor_type() == Some(TensorElementType::Int64) {
                dst.try_extract_tensor_mut::<i64>()?.1.fill(0);
            } else {
                dst.try_extract_tensor_mut::<f32>()?.1.fill(0.);
            }
        }
        Ok(())
    }
}
