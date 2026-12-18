use crate::resample;
use anyhow::{bail, ensure, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SizedSample};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::Duration,
};

/// Перечисляет имена доступных устройств ввода системного аудиохоста.
///
/// # Errors
///
/// Возвращает ошибку перечисления устройств.
pub fn microphones() -> Result<Vec<String>> {
    Ok(cpal::default_host()
        .input_devices()?
        .filter_map(|d| d.name().ok())
        .collect())
}
pub(super) fn mono<T: Sample>(samples: &[T], channels: usize) -> Vec<f32>
where
    f32: FromSample<T>,
{
    samples
        .chunks_exact(channels)
        .map(|frame| frame.iter().map(|&s| s.to_sample::<f32>()).sum::<f32>() / channels as f32)
        .collect()
}
fn capture<T: SizedSample + Sample>(
    device: &cpal::Device,
    cfg: &cpal::StreamConfig,
    tx: mpsc::SyncSender<Vec<f32>>,
    failed: Arc<AtomicBool>,
) -> Result<cpal::Stream>
where
    f32: FromSample<T>,
{
    let err = failed.clone();
    let channels = usize::from(cfg.channels);
    Ok(device.build_input_stream(
        cfg,
        move |samples: &[T], _| {
            if tx.try_send(mono(samples, channels)).is_err() {
                failed.store(true, Ordering::Release);
            }
        },
        move |_| err.store(true, Ordering::Release),
        None,
    )?)
}
/// Захватывает звук до установки `stop` и затем передаёт остаток ресемплера.
///
/// При `name = None` используется микрофон по умолчанию. Имена возвращает [`microphones`].
///
/// # Errors
///
/// Возвращает ошибку конфигурации, потери данных, отключения устройства, преобразования или обработчика.
pub fn microphone(
    name: Option<&str>,
    stop: &AtomicBool,
    consume: impl FnMut(&[f32]) -> Result<()>,
) -> Result<()> {
    let host = cpal::default_host();
    let device = match name {
        Some(n) => host
            .input_devices()?
            .find(|d| d.name().ok().as_deref() == Some(n)),
        None => host.default_input_device(),
    }
    .context("Микрофон недоступен")?;
    let cfg = match device.default_input_config() {
        Ok(cfg) => cfg,
        Err(_) => {
            let range = device
                .supported_input_configs()?
                .next()
                .context("У микрофона нет доступных форматов")?;
            let rate =
                cpal::SampleRate(48000).clamp(range.min_sample_rate(), range.max_sample_rate());
            range.with_sample_rate(rate)
        }
    };
    capture_pcm(device, cfg, stop, consume)
}

/// Захватывает воспроизводимый звук устройства вывода Windows по умолчанию.
///
/// # Errors
/// Возвращает ошибку открытия устройства, захвата или обработки звука.
#[cfg(windows)]
pub fn system_audio(stop: &AtomicBool, consume: impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
    let device = cpal::default_host()
        .default_output_device()
        .context("Устройство воспроизведения недоступно")?;
    let cfg = device.default_output_config()?;
    capture_pcm(device, cfg, stop, consume)
}

fn capture_pcm(
    device: cpal::Device,
    cfg: cpal::SupportedStreamConfig,
    stop: &AtomicBool,
    mut consume: impl FnMut(&[f32]) -> Result<()>,
) -> Result<()> {
    let mut converter = resample::Converter::new(cfg.sample_rate().0)?;
    let (tx, rx) = mpsc::sync_channel(128);
    let failed = Arc::new(AtomicBool::new(false));
    use cpal::SampleFormat::*;
    let open = match cfg.sample_format() {
        I8 => capture::<i8>,
        I16 => capture::<i16>,
        I32 => capture::<i32>,
        I64 => capture::<i64>,
        U8 => capture::<u8>,
        U16 => capture::<u16>,
        U32 => capture::<u32>,
        U64 => capture::<u64>,
        F32 => capture::<f32>,
        F64 => capture::<f64>,
        format => bail!("Неизвестный формат микрофона: {format}"),
    };
    let stream = open(&device, &cfg.config(), tx, failed.clone())?;
    stream.play()?;
    while !stop.load(Ordering::Relaxed) {
        ensure!(
            !failed.load(Ordering::Acquire),
            "Потеря данных микрофона или ошибка устройства"
        );
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(samples) => converter.push(&samples, &mut consume)?,
            Err(mpsc::RecvTimeoutError::Timeout) => (),
            Err(_) => bail!("Микрофон отключён"),
        }
    }
    drop(stream);
    for samples in rx.try_iter() {
        converter.push(&samples, &mut consume)?;
    }
    ensure!(!failed.load(Ordering::Acquire), "Потеря данных микрофона");
    converter.finish(&mut consume)
}
