use anyhow::{bail, ensure, Context, Result};
use ort::session::Session;
use speech_onnx::Graph;
use std::path::Path;

pub struct Runtime(ort::environment::Environment, Option<u32>);
fn environment(root: &Path) -> Result<ort::environment::Environment> {
    let plugin = root
        .join("runtime")
        .join(speech_onnx::library_name("onnxruntime_providers_webgpu"));
    speech_onnx::environment(root, "webgpu_ep", &plugin)
}
impl Runtime {
    fn builder(&self) -> Result<(ort::session::builder::SessionBuilder, String)> {
        let device = self
            .0
            .devices()
            .find(|d| {
                d.ep()
                    .is_ok_and(|n| n.to_ascii_lowercase().contains("webgpu"))
            })
            .context("no WebGPU plugin device")?;
        let name = device.ep()?.to_owned();
        let mut options = vec![(format!("{name}.dawnBackendType"), "Vulkan".into())];
        if let Some(index) = self.1 {
            options.push((format!("{name}.adapterIndex"), index.to_string()));
        }
        let builder = Session::builder(&self.0)?
            .with_config_entry("session.record_ep_graph_assignment_info", "1")
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_devices([device], Some(&options))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok((builder, name))
    }
}

const PROBE: &[u8] = include_bytes!("probe.onnx"); // One float32 Relu.

/// Проверяет создание сессии для указанного индекса Dawn на небольшом ONNX-графе.
///
/// # Errors
///
/// Возвращает ошибку открытия провайдера, выбора устройства или подготовки сессии.
pub fn probe_adapter(root: &Path, index: u32) -> Result<()> {
    let runtime = Runtime(environment(root)?, Some(index));
    runtime.builder()?.0.commit_from_memory(PROBE)?;
    Ok(())
}

pub(crate) fn adapter_indices(
    root: &Path,
    mut inspect: impl FnMut(u32) -> Result<String>,
) -> Result<Vec<speech_api::Device>> {
    let env = environment(root)?;
    // The pinned plugin exposes Dawn adapterIndex but no discovery API. Its
    // range diagnostic supplies the count in Dawn's own ordering on both OSes.
    let (mut builder, _) = Runtime(env.clone(), Some(i32::MAX as u32)).builder()?;
    let message = match builder.commit_from_memory(PROBE) {
        Ok(_) => bail!("Vulkan provider ignored the requested adapter index"),
        Err(error) => error.to_string(),
    };
    let count: u32 = message
        .split_once("is out of range; Dawn enumerated ")
        .and_then(|(_, rest)| rest.split_whitespace().next())
        .and_then(|number| number.parse().ok())
        .with_context(|| format!("Vulkan adapter discovery: {message}"))?;
    let mut devices = Vec::new();
    let mut errors = Vec::new();
    for index in 0..count {
        match inspect(index) {
            Ok(label) => devices.push(speech_api::Device {
                id: format!("Vulkan.{index}"),
                label,
            }),
            Err(e) => errors.push(format!("GPU {index}: {e}")),
        }
    }
    ensure!(
        !devices.is_empty() || errors.is_empty(),
        "{}",
        errors.join("\n")
    );
    Ok(devices)
}
impl speech_acoustic::Runtime for Runtime {
    type Graph = Graph;
    const EXT: &'static str = "onnx";
    fn new(device: &str, model_dir: &Path) -> Result<Self> {
        let index = if device == "Vulkan" {
            None
        } else {
            Some(
                device
                    .strip_prefix("Vulkan.")
                    .context("invalid Vulkan selector")?
                    .parse()?,
            )
        };
        let root = model_dir
            .parent()
            .and_then(Path::parent)
            .context("missing Vulkan backend directory")?;
        Ok(Self(environment(root)?, index))
    }
    fn graph(&mut self, path: &Path) -> Result<Graph> {
        let (mut builder, name) = self.builder()?;
        if let Some(dir) = std::env::var_os("SPEECH_VULKAN_PROFILE_DIR") {
            let prefix = Path::new(&dir).join(path.file_stem().context("graph filename")?);
            builder = builder
                .with_profiling(prefix)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        let label = self
            .1
            .map(|i| format!("Vulkan.{i}"))
            .unwrap_or_else(|| "Vulkan".into());
        Graph::load(builder, path, &name, &label)
    }
}
