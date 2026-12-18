use anyhow::{ensure, Context, Result};
use speech_api::Backend;
use speech_desktop::backend_directory;

/// Exercise a Vulkan-first start, native MIGraphX inference, and a return to Vulkan.
#[test]
#[ignore = "requires native Vulkan and MIGraphX GPUs and installed CTC model"]
fn vulkan_rocm_vulkan() -> Result<()> {
    let vulkan = backend_directory("vulkan");
    let adapter = speech_vulkan::devices(&vulkan)?
        .into_iter()
        .next()
        .context("no Vulkan GPU")?;
    let index = adapter
        .id
        .strip_prefix("Vulkan.")
        .context("invalid Vulkan device ID")?
        .parse()?;
    speech_vulkan::probe_adapter(&vulkan, index)?;

    let rocm = backend_directory("rocm");
    let device = speech_rocm::devices(&rocm)?
        .into_iter()
        .next()
        .context("no compatible ROCm GPU")?;
    let backend = speech_rocm::Rocm {
        directory: rocm,
        device: device.id,
    };
    let model = backend
        .models()?
        .into_iter()
        .find(|m| m.id == "ctc")
        .context("missing CTC model")?;
    let result = backend
        .batch(&model, 0)?
        .segment(&vec![0.0; speech_api::RATE])?;
    ensure!(
        result.execution_devices.contains(&backend.device),
        "missing ROCm assignment"
    );
    speech_vulkan::probe_adapter(&vulkan, index)
}
