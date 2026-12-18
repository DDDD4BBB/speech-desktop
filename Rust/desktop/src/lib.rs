#![doc = include_str!("../README.md")]

mod cli;
mod mcp;

pub use cli::run_cli;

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
            if parent.join("backends").is_dir() {
                return dir;
            }
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../backends")
        .join(name)
}
