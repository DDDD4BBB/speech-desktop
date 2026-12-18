#![doc = include_str!("../README.md")]

mod graph;
use anyhow::Result;
mod discovery;
pub use discovery::{devices, named_devices, PROBE_ARG};
pub use graph::probe_adapter;
use graph::Runtime;
use speech_api::{Backend, Batch, Model, Stream};
use std::path::PathBuf;
/// Адаптер [`speech_api::Backend`] для Vulkan.
pub struct Vulkan {
    /// Корневой каталог бэкенда, содержащий `models/`.
    pub directory: PathBuf,
    /// `Vulkan.<индекс>` из [`devices`] или `Vulkan` для автоматического выбора.
    pub device: String,
}
impl Backend for Vulkan {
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
