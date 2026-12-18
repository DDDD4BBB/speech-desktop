use crate::graph::{adapter_indices, probe_adapter};
use anyhow::{ensure, Context, Result};
use speech_api::Device;
use std::{path::Path, process::Command};

/// Аргумент служебного процесса проверки адаптера. Следом передаются корень бэкенда и индекс.
pub const PROBE_ARG: &str = "--probe-vulkan-adapter";

/// Проверяет адаптеры Vulkan в текущем процессе и присваивает им метки с индексами.
///
/// # Errors
///
/// Возвращает ошибку загрузки хоста или провайдера, определения диапазона индексов или неудачной проверки всех найденных адаптеров.
pub fn devices(root: &Path) -> Result<Vec<Device>> {
    adapter_indices(root, |index| {
        probe_adapter(root, index)?;
        Ok(format!("GPU {index}"))
    })
}

// Isolate loader diagnostics from the UI and from concurrent inference.
// Each helper creates exactly one logical device, using the same Dawn index as inference.
/// Получает имена адаптеров через отдельный процесс `helper` с аргументом [`PROBE_ARG`].
///
/// Если драйвер не сообщает название, метка содержит индекс GPU.
///
/// # Errors
///
/// Возвращает ошибку обнаружения адаптеров или неудачи всех доступных проверок, включая запуск помощника.
pub fn named_devices(root: &Path, helper: &Path) -> Result<Vec<Device>> {
    adapter_indices(root, |index| {
        let output = Command::new(helper)
            .arg(PROBE_ARG)
            .arg(root)
            .arg(index.to_string())
            .env("VK_LOADER_DEBUG", "driver")
            .output()
            .context("launch Vulkan adapter probe")?;
        let log = String::from_utf8_lossy(&output.stderr);
        ensure!(
            output.status.success(),
            "Vulkan adapter probe failed: {}",
            log.lines().last().unwrap_or("no diagnostics")
        );
        let label = match active_device(&log) {
            Some(name) => format!("GPU {index} · {name}"),
            None => format!("GPU {index}"),
        };
        Ok(label)
    })
}

fn active_device(log: &str) -> Option<&str> {
    // Other loader messages also enumerate GPUs. Only vkCreateDevice's
    // driver selection describes the physical adapter for this session.
    log.lines()
        .filter_map(|line| {
            let (_, tail) = line.split_once("Using \"")?;
            let (device, _) = tail.split_once("\" with driver:")?;
            (!device.is_empty()).then_some(device)
        })
        .next_back()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_selected_device_instead_of_inventory() {
        let log = "[Vulkan Loader] DRIVER: GPU 0: Intel\n[Vulkan Loader] DRIVER: GPU 1: AMD\n[Vulkan Loader] DRIVER: Using \"AMD Radeon 780M Graphics\" with driver: libvulkan_radeon.so\n";
        assert_eq!(active_device(log), Some("AMD Radeon 780M Graphics"));
        assert_eq!(active_device("GPU 0: Intel\nGPU 1: AMD"), None);
    }
}
