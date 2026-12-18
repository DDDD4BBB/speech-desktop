#![doc = include_str!("../README.md")]

mod graph;
use anyhow::{Context, Result};
pub use graph::devices;
use graph::Runtime;
use speech_api::{Backend, Batch, Model, Stream};
use std::path::PathBuf;
/// Адаптер [`speech_api::Backend`] для Cuda.
pub struct Cuda {
    /// Корневой каталог бэкенда, содержащий `runtime/` и `devices/`.
    pub directory: PathBuf,
    /// Идентификатор `CUDA.<CUDA-индекс>` из [`devices`].
    pub device: String,
}
impl Backend for Cuda {
    fn models(&self) -> Result<Vec<Model>> {
        let key = graph::device_key(&self.directory, &self.device)?;
        let root = self.directory.join("devices").join(key);
        speech_acoustic::models::<Runtime>(&root).with_context(|| {
            format!(
                "Подготовьте движки TensorRT для {} в {}",
                self.device,
                root.display()
            )
        })
    }
    fn batch(&self, m: &Model, c: u32) -> Result<Box<dyn Batch>> {
        speech_acoustic::batch::<Runtime>(&self.device, m, c)
    }
    fn stream(&self, m: &Model, c: u32) -> Result<Box<dyn Stream>> {
        speech_acoustic::stream::<Runtime>(&self.device, m, c)
    }
}
