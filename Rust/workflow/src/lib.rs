#![doc = include_str!("../README.md")]

mod report;

use anyhow::{ensure, Result};
use report::Report;
use serde_json::Value;
use speech_api::{Backend, Model, Transcript};
use std::{
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
};

/// Источник моно PCM для задания.
#[derive(Clone)]
pub enum Source {
    /// Файл с аудиодорожкой, которую может прочитать FFmpeg.
    File(PathBuf),
    /// HTTP(S)-ссылка на видео или аудио для Telluride.
    VideoUrl(String),
    /// Микрофон по имени или системный микрофон по умолчанию (`None`).
    Microphone(Option<String>),
    /// Системный звук с устройства воспроизведения Windows.
    #[cfg(windows)]
    SystemAudio,
}

/// Параметры одного запуска [`run`].
pub struct Job {
    /// Файл, ссылка на видео или, для потока, микрофон.
    pub source: Source,
    /// Пакет, полученный из каталога выбранного бэкенда.
    pub model: Model,
    /// Правый контекст модели в миллисекундах.
    pub context: u32,
    /// Выбирает потоковую обработку при `true` и пакетную при `false`.
    pub streaming: bool,
    /// Путь выходного JSON. Для признаков рядом записывается NPY.
    pub output: PathBuf,
}

type Consumer<'a> = dyn FnMut(&[f32]) -> Result<()> + 'a;

impl Source {
    fn read(
        &self,
        stop: &AtomicBool,
        consume: &mut Consumer<'_>,
        progress: impl FnMut(speech_audio::DownloadProgress),
    ) -> Result<()> {
        match self {
            Self::File(path) => speech_audio::file(path, stop, consume),
            Self::VideoUrl(url) => speech_audio::video_with_progress(url, stop, consume, progress),
            #[cfg(windows)]
            Self::SystemAudio => speech_audio::system_audio(stop, consume),
            Self::Microphone(name) => speech_audio::microphone(name.as_deref(), stop, consume),
        }
    }
}

/// Выполняет задание синхронно, сохраняет отчёт и возвращает его как JSON.
///
/// `update` получает полную гипотезу и обработанную длительность аудио в секундах.
/// Установка `stop` завершает поток с сохранением либо отменяет пакетное задание.
///
/// # Errors
///
/// Возвращает ошибки источника звука, модели, отмены пакета и записи отчёта.
/// Пакетный режим принимает [`Source::File`] или [`Source::VideoUrl`].
pub fn run(
    backend: &dyn Backend,
    device: &str,
    job: Job,
    stop: &AtomicBool,
    update: impl FnMut(&Transcript, f64),
) -> Result<Value> {
    run_with_progress(backend, device, job, stop, update, |_| {})
}

/// Выполняет [`run`] с дополнительными уведомлениями о загрузке по ссылке.
///
/// # Errors
/// Возвращает ошибки источника, модели и сохранения отчёта.
pub fn run_with_progress(
    backend: &dyn Backend,
    device: &str,
    job: Job,
    stop: &AtomicBool,
    update: impl FnMut(&Transcript, f64),
    progress: impl FnMut(speech_audio::DownloadProgress),
) -> Result<Value> {
    run_with_reader(
        backend,
        device,
        &job,
        stop,
        |consume| job.source.read(stop, consume, progress),
        update,
    )
}

fn run_with_reader(
    backend: &dyn Backend,
    device: &str,
    job: &Job,
    stop: &AtomicBool,
    read: impl FnOnce(&mut Consumer<'_>) -> Result<()>,
    mut update: impl FnMut(&Transcript, f64),
) -> Result<Value> {
    let mut report = Report::new(job, device);
    if job.streaming {
        let mut session = backend.stream(&job.model, job.context)?;
        read(&mut |pcm| {
            report.transcript = session.push(pcm)?;
            report.samples += pcm.len();
            update(&report.transcript, report.seconds());
            Ok(())
        })?;
        report.transcript = session.finish()?;
    } else {
        ensure!(
            matches!(job.source, Source::File(_) | Source::VideoUrl(_)),
            "Для пакетной обработки нужен файл или ссылка"
        );
        let check_stop = || {
            ensure!(!stop.load(Ordering::Relaxed), "Пакетная обработка отменена");
            Ok::<(), anyhow::Error>(())
        };
        check_stop()?;
        let mut batch = backend.batch(&job.model, job.context)?;
        let mut chunks = speech_audio::Chunks::default();
        let mut segment = |pcm: &[f32]| {
            check_stop()?;
            report.append(batch.segment(pcm)?, pcm.len())?;
            update(&report.transcript, report.seconds());
            Ok(())
        };
        read(&mut |pcm| chunks.push(pcm, &mut segment))?;
        chunks.finish(segment)?;
        check_stop()?;
    }
    let result = report.save(&job.output)?;
    update(&report.transcript, report.seconds());
    Ok(result)
}

#[cfg(test)]
mod tests;
