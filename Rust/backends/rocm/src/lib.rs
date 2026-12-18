#![doc = include_str!("../README.md")]

mod graph;
use anyhow::Result;
pub use graph::devices;
use graph::Runtime;
use speech_api::{Backend, Batch, Model, Stream};
use std::path::PathBuf;
/// Адаптер [`speech_api::Backend`] для Rocm.
pub struct Rocm {
    /// Корневой каталог бэкенда, содержащий `models/`.
    pub directory: PathBuf,
    /// Идентификатор `ROCm.<HIP-индекс>` из [`devices`].
    pub device: String,
}
impl Backend for Rocm {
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

#[cfg(windows)]
mod hip;
