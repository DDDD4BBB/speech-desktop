#![doc = include_str!("../README.md")]

mod report;

use anyhow::{ensure, Result};
use report::Report;
use serde_json::Value;
use speech_api::{Backend, Batch, Model, Stream, Transcript};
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
    /// Путь результата. Расширение `.txt` сохраняет текст с пунктуацией в UTF-8.
    /// Для JSON-отчёта модели признаков рядом записывается NPY.
    pub output: PathBuf,
}

type Consumer<'a> = dyn FnMut(&[f32]) -> Result<()> + 'a;

/// Загруженная сессия модели для повторных заданий.
pub struct PreparedSession {
    session: Session,
    model_path: PathBuf,
    device: String,
    context: u32,
}

enum Session {
    Batch(Box<dyn Batch>),
    Stream(Box<dyn Stream>),
}

impl Session {
    fn open(backend: &dyn Backend, model: &Model, context: u32, streaming: bool) -> Result<Self> {
        if streaming {
            Ok(Self::Stream(backend.stream(model, context)?))
        } else {
            Ok(Self::Batch(backend.batch(model, context)?))
        }
    }
}

impl PreparedSession {
    /// Загружает модель для конкретного устройства, режима и контекста.
    ///
    /// # Errors
    /// Возвращает ошибки загрузки и компиляции графов.
    pub fn load(
        backend: &dyn Backend,
        device: &str,
        model: &Model,
        context: u32,
        streaming: bool,
    ) -> Result<Self> {
        let mut session = Session::open(backend, model, context, streaming)?;
        if let Session::Batch(batch) = &mut session {
            batch.preload()?;
        }
        Ok(Self {
            session,
            model_path: model.path.clone(),
            device: device.into(),
            context,
        })
    }

    /// Выполняет задание на загруженной модели и сбрасывает состояние потока.
    ///
    /// # Errors
    /// Возвращает ошибки задания или несовместимости сессии. После ошибки вызывающий код
    /// должен освободить сессию, поскольку она могла сохранить состояние прерванной записи.
    pub fn run(
        &mut self,
        job: Job,
        stop: &AtomicBool,
        update: impl FnMut(&Transcript, f64),
        progress: impl FnMut(speech_audio::DownloadProgress),
    ) -> Result<Value> {
        ensure!(
            job.model.path == self.model_path
                && job.context == self.context
                && job.streaming == matches!(self.session, Session::Stream(_)),
            "Параметры задания отличаются от загруженной модели"
        );
        execute(
            &self.device,
            &job,
            stop,
            |consume| job.source.read(stop, consume, progress),
            update,
            || Ok(ActiveSession::Retained(&mut self.session)),
        )
    }
}

enum ActiveSession<'a> {
    Temporary(Session),
    Retained(&'a mut Session),
}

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

/// Выполняет задание синхронно, сохраняет результат и возвращает отчёт как JSON.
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
    update: impl FnMut(&Transcript, f64),
) -> Result<Value> {
    execute(device, job, stop, read, update, || {
        Session::open(backend, &job.model, job.context, job.streaming).map(ActiveSession::Temporary)
    })
}

fn execute<'a>(
    device: &str,
    job: &Job,
    stop: &AtomicBool,
    read: impl FnOnce(&mut Consumer<'_>) -> Result<()>,
    mut update: impl FnMut(&Transcript, f64),
    session: impl FnOnce() -> Result<ActiveSession<'a>>,
) -> Result<Value> {
    let mut report = Report::new(job, device);
    let check_stop = || {
        ensure!(!stop.load(Ordering::Relaxed), "Пакетная обработка отменена");
        Ok::<(), anyhow::Error>(())
    };
    if !job.streaming {
        ensure!(
            matches!(job.source, Source::File(_) | Source::VideoUrl(_)),
            "Для пакетной обработки нужен файл или ссылка"
        );
        check_stop()?;
    }
    match session()? {
        ActiveSession::Temporary(Session::Stream(mut stream)) => {
            read_stream(stream.as_mut(), read, &mut report, &mut update)?;
            report.transcript = stream.finish()?;
        }
        ActiveSession::Retained(Session::Stream(stream)) => {
            read_stream(stream.as_mut(), read, &mut report, &mut update)?;
            report.transcript = stream.finish_and_reset()?;
        }
        mut batch_session => {
            let batch = match &mut batch_session {
                ActiveSession::Temporary(Session::Batch(batch))
                | ActiveSession::Retained(Session::Batch(batch)) => batch,
                _ => unreachable!("stream sessions handled above"),
            };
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
    }
    let result = report.save(&job.output)?;
    update(&report.transcript, report.seconds());
    Ok(result)
}

fn read_stream(
    stream: &mut dyn Stream,
    read: impl FnOnce(&mut Consumer<'_>) -> Result<()>,
    report: &mut Report,
    update: &mut impl FnMut(&Transcript, f64),
) -> Result<()> {
    read(&mut |pcm| {
        report.transcript = stream.push(pcm)?;
        report.samples += pcm.len();
        update(&report.transcript, report.seconds());
        Ok(())
    })
}

#[cfg(test)]
mod tests;
