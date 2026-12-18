#![doc = include_str!("../README.md")]

mod graph;
use anyhow::Result;
use graph::Runtime;
use speech_api::{Backend, Batch, Model, Stream};
use std::{collections::BTreeSet, path::PathBuf, sync::Mutex};

static FAILED_DEVICES: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

fn failed_list() -> std::sync::MutexGuard<'static, BTreeSet<String>> {
    FAILED_DEVICES
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

/// Исключает устройство до перезапуска при `CL_BUILD_PROGRAM_FAILURE` в цепочке ошибок.
///
/// Возвращает `true`, если обнаружен этот код ошибки.
pub fn record_build_failure(device: &str, error: &anyhow::Error) -> bool {
    if error.chain().any(|cause| {
        cause
            .to_string()
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(|word| word == "CL_BUILD_PROGRAM_FAILURE")
    }) {
        failed_list().insert(device.to_owned());
        return true;
    }
    false
}

/// Адаптер [`speech_api::Backend`] для OpenVino.
pub struct OpenVino {
    /// Корневой каталог бэкенда, содержащий `models/`.
    pub directory: PathBuf,
    /// Идентификатор из [`devices`], например `CPU` или `GPU.0`.
    pub device: String,
}
impl Backend for OpenVino {
    fn models(&self) -> Result<Vec<Model>> {
        speech_acoustic::models::<Runtime>(&self.directory)
    }
    fn batch(&self, m: &Model, c: u32) -> Result<Box<dyn Batch>> {
        speech_acoustic::batch::<Runtime>(&self.device, m, c)
    }
    fn stream(&self, m: &Model, c: u32) -> Result<Box<dyn Stream>> {
        speech_acoustic::stream::<Runtime>(&self.device, m, c)
    }
}

/// Перечисляет устройства OpenVINO, проверяя компиляцию FP32 MatMul на GPU.
///
/// # Errors
///
/// Возвращает ошибку инициализации OpenVINO, загрузки проверочного графа или перечисления устройств.
pub fn devices() -> Result<Vec<speech_api::Device>> {
    let mut core = openvino::Core::new()?;
    let probe = core.read_model_from_buffer(include_bytes!("gpu_probe.xml"), None)?;
    let mut devices = Vec::new();
    let available: Vec<_> = core
        .available_devices()?
        .into_iter()
        .map(|d| d.to_owned())
        .collect();
    for device in available {
        let id = device.to_string();
        if failed_list().contains(&id) {
            continue;
        }
        if id == "GPU" || id.starts_with("GPU.") {
            let result = core
                .set_property(
                    &device,
                    &openvino::RwPropertyKey::HintInferencePrecision,
                    "f32",
                )
                .and_then(|()| core.compile_model(&probe, device.to_owned()));
            if let Err(error) = result {
                if record_build_failure(&id, &error.into()) {
                    continue;
                }
            }
        }
        let label = core
            .get_property(
                &device,
                &openvino::PropertyKey::Other("FULL_DEVICE_NAME".into()),
            )
            .map(|name| format!("{id} · {}", name.trim()))
            .unwrap_or_else(|_| id.clone());
        devices.push(speech_api::Device { id, label });
    }
    devices.sort_by_key(|d| !d.id.starts_with("GPU"));
    Ok(devices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excludes_only_opencl_build_failures_and_keeps_devices_separate() {
        let other = anyhow::anyhow!("CL_OUT_OF_RESOURCES");
        assert!(!record_build_failure("test-other", &other));
        assert!(!failed_list().contains("test-other"));
        let build = anyhow::anyhow!("-11 CL_BUILD_PROGRAM_FAILURE").context("compile encoder");
        assert!(record_build_failure("test-rejected", &build));
        assert!(failed_list().remove("test-rejected"));
    }
}
