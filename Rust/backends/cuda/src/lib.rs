#![doc = include_str!("../README.md")]

mod graph;
use anyhow::Result;
pub use graph::devices;
use graph::Runtime;
use speech_api::{Backend, Batch, Model, Stream};
use std::path::PathBuf;
/// Адаптер [`speech_api::Backend`] для Cuda.
pub struct Cuda {
    /// Корневой каталог бэкенда, содержащий `models/`.
    pub directory: PathBuf,
    /// Идентификатор `CUDA.<CUDA-индекс>` из [`devices`].
    pub device: String,
}
impl Backend for Cuda {
    fn models(&self) -> Result<Vec<Model>> {
        let mut root = self.directory.clone();
        if !root.join("models").is_dir() {
            root.set_file_name("rocm");
        }
        speech_acoustic::models::<Runtime>(&root)
    }
    fn batch(&self, m: &Model, c: u32) -> Result<Box<dyn Batch>> {
        speech_acoustic::batch::<Runtime>(&self.device, m, c)
    }
    fn stream(&self, m: &Model, c: u32) -> Result<Box<dyn Stream>> {
        speech_acoustic::stream::<Runtime>(&self.device, m, c)
    }
}
