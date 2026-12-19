#![doc = include_str!("../README.md")]

mod cli;
mod mcp;

pub use cli::run_cli;
#[cfg(feature = "gui")]
pub use mcp::http::McpServer;

use speech_api::Backend;
pub use speech_workflow::{run, run_with_progress, Job, Source};
use std::path::{Path, PathBuf};

/// Создаёт адаптер установленного бэкенда для указанного устройства.
/// Принимает идентификаторы `cuda`, `rocm`, `vulkan` и `openvino`.
pub fn backend(name: &str, device: &str) -> Option<Box<dyn Backend>> {
    let directory = backend_directory(name);
    let device = device.into();
    Some(match name {
        "cuda" => Box::new(speech_cuda::Cuda { directory, device }),
        "rocm" => Box::new(speech_rocm::Rocm { directory, device }),
        "vulkan" => Box::new(speech_vulkan::Vulkan { directory, device }),
        "openvino" => Box::new(speech_openvino::OpenVino { directory, device }),
        _ => return None,
    })
}

/// Возвращает путь к бэкенду OpenVINO по правилам [`backend_directory`].
pub fn directory() -> PathBuf {
    backend_directory("openvino")
}
/// Находит корень пакета `name` по `SPEECH_BACKENDS`, рядом с приложением или в workspace.
///
/// Возвращённый путь может указывать на ещё не установленный пакет.
pub fn backend_directory(name: &str) -> PathBuf {
    if let Some(p) = std::env::var_os("SPEECH_BACKENDS") {
        return PathBuf::from(p).join(name);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let dir = parent.join("backends").join(name);
            let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
            let target = workspace.join("target");
            let is_workspace_build = target
                .canonicalize()
                .ok()
                .zip(exe.canonicalize().ok())
                .is_some_and(|(target, exe)| {
                    exe.starts_with(target.join("debug")) || exe.starts_with(target.join("release"))
                });
            if parent.join("backends").is_dir() || !is_workspace_build {
                return dir;
            }
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../backends")
        .join(name)
}

/// Makes bundled Windows runtimes available to native libraries and plugins.
/// Call this at process startup, before starting worker threads.
#[cfg(windows)]
pub fn configure_native_runtimes() {
    use std::env;

    let openvino = backend_directory("openvino");
    let runtime = openvino.join("runtime");
    let openvino_libs = if runtime.join("openvino_c.dll").is_file() {
        runtime
    } else {
        openvino.join("../../../pyenv/Lib/site-packages/openvino/libs")
    };
    let cuda_libs = backend_directory("cuda").join("runtime");
    let path = env::var_os("PATH").unwrap_or_default();
    let bundled = [
        (openvino_libs, "openvino_c.dll"),
        (cuda_libs, "speech_cuda_adapter.dll"),
    ]
    .into_iter()
    .filter(|(dir, library)| dir.join(library).is_file())
    .filter_map(|(dir, _)| std::path::absolute(dir).ok());
    if let Ok(path) = env::join_paths(bundled.chain(env::split_paths(&path))) {
        env::set_var("PATH", path);
    }
}
