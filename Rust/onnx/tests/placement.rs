use anyhow::{ensure, Result};
use std::path::Path;

#[test]
#[ignore = "requires the prepared local ONNX host and CTC encoder"]
fn rejects_cpu_only_encoder_for_vulkan() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../backends/vulkan");
    let env = ort::init_from(
        root.join("runtime")
            .join(speech_onnx::library_name("onnxruntime")),
    )?
    .build()?;
    let builder = ort::session::Session::builder(&env)?
        .with_config_entry("session.record_ep_graph_assignment_info", "1")
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let model = root.join("models/ctc/encoder_799_0.onnx");
    match speech_onnx::Graph::load(builder, &model, "WebGpuExecutionProvider", "Vulkan") {
        Err(e) => ensure!(
            e.to_string()
                .contains("no encoder operators assigned to Vulkan"),
            "{e:#}"
        ),
        Ok(_) => anyhow::bail!("CPU-only session was accepted as Vulkan"),
    }
    Ok(())
}
