use super::{backend, error_text, label, MainWindow};
use slint::Weak;
use speech_api::{Model, Transcript};
use speech_workflow::{run_with_progress, Job, PreparedSession};
use std::{
    sync::{atomic::AtomicBool, mpsc, Arc, Mutex},
    time::{Duration, Instant},
};

pub struct Selection {
    pub name: String,
    pub device: String,
    pub model: Model,
    pub context: u32,
    pub streaming: bool,
}

impl Selection {
    fn matches(&self, other: &Self) -> bool {
        self.name == other.name
            && self.device == other.device
            && self.model.path == other.model.path
            && self.context == other.context
            && self.streaming == other.streaming
    }
}

pub enum Command {
    Load(Selection),
    Unload,
    Run(Selection, Job),
    Timeout(Option<Duration>),
    Quit,
}

pub fn work(
    weak: Weak<MainWindow>,
    commands: mpsc::Receiver<Command>,
    stop: Arc<AtomicBool>,
    mut timeout: Option<Duration>,
) {
    let mut resident: Option<(Selection, PreparedSession)> = None;
    let mut idle_since = Instant::now();
    loop {
        let next = if let Some(duration) = timeout.filter(|_| resident.is_some()) {
            commands.recv_timeout(duration.saturating_sub(idle_since.elapsed()))
        } else {
            commands
                .recv()
                .map_err(|_| mpsc::RecvTimeoutError::Disconnected)
        };
        match next {
            Ok(Command::Load(selection)) => {
                resident = None;
                let result = PreparedSession::load(
                    backend(&selection.name, &selection.device).as_ref(),
                    &selection.device,
                    &selection.model,
                    selection.context,
                    selection.streaming,
                );
                let error = match result {
                    Ok(session) => {
                        resident = Some((selection, session));
                        idle_since = Instant::now();
                        None
                    }
                    Err(error) => Some(error),
                };
                let _ = weak.upgrade_in_event_loop(move |ui| {
                    ui.set_model_loaded(error.is_none());
                    ui.set_model_busy(false);
                    let status = error.map_or_else(String::new, |error| {
                        format!(
                            "{}\n{}",
                            label(
                                &ui,
                                "Could not load the model",
                                "Не удалось загрузить модель"
                            ),
                            error_text::describe(&error, ui.get_russian())
                        )
                    });
                    ui.set_status(status.into());
                });
            }
            Ok(Command::Run(selection, job)) => {
                if resident
                    .as_ref()
                    .is_some_and(|(key, _)| !key.matches(&selection))
                {
                    resident = None;
                }
                run_job(&weak, &selection, job, &stop, &mut resident);
                idle_since = Instant::now();
            }
            Ok(Command::Unload) => {
                resident = None;
                let _ = weak.upgrade_in_event_loop(|ui| {
                    ui.set_model_loaded(false);
                    ui.set_model_busy(false);
                });
            }
            Ok(Command::Timeout(value)) => timeout = value,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                resident = None;
                let _ = weak.upgrade_in_event_loop(|ui| ui.set_model_loaded(false));
            }
            Ok(Command::Quit) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

// Keep at most one pending UI callback even if the recognizer outpaces the window.
fn run_job(
    weak: &Weak<MainWindow>,
    selection: &Selection,
    job: Job,
    stop: &AtomicBool,
    resident: &mut Option<(Selection, PreparedSession)>,
) {
    let Selection { name, device, .. } = selection;
    let pending = Arc::new(Mutex::new(None::<(Transcript, f64)>));
    let output = job.output.clone();

    let progress = |event| {
        let _ = weak.upgrade_in_event_loop(move |ui| {
            use speech_audio::DownloadProgress::*;
            ui.set_downloading(matches!(event, Downloading(_)));
            let status = match event {
                Preparing => label(&ui, "Fetching audio…", "Получение аудиодорожки…"),
                Login => label(
                    &ui,
                    "Sign in to YouTube in the separate window, then close it.",
                    "Войдите в YouTube в отдельном окне и закройте его после входа.",
                ),
                Downloading(fraction) => {
                    ui.set_download_fraction(fraction.unwrap_or(-1.0));
                    label(&ui, "Downloading audio…", "Загрузка аудио…")
                }
                Decoding => label(
                    &ui,
                    "Preparing audio for transcription…",
                    "Подготовка аудио к распознаванию…",
                ),
            };
            ui.set_status(status.into());
        });
    };
    let update = |partial: &Transcript, seconds| {
        let was_empty = pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace((partial.clone(), seconds))
            .is_none();
        if was_empty {
            let slot = pending.clone();
            let _ = weak.upgrade_in_event_loop(move |ui| {
                let latest = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some((text, seconds)) = latest {
                    ui.set_raw(text.raw.into());
                    ui.set_e2e(text.e2e.into());
                    ui.set_status(
                        format!(
                            "{}: {seconds:.1} {}",
                            label(&ui, "Audio processed", "Обработано аудио"),
                            label(&ui, "s", "с")
                        )
                        .into(),
                    );
                }
            });
        }
    };
    let result = if let Some((_, session)) = resident.as_mut() {
        session.run(job, stop, update, progress)
    } else {
        let backend = backend(name, device);
        run_with_progress(backend.as_ref(), device, job, stop, update, progress)
    };
    if result.is_err() {
        *resident = None;
    }
    let loaded = resident.is_some();
    let refresh_devices = name == "OpenVINO"
        && result
            .as_ref()
            .is_err_and(|error| speech_openvino::record_build_failure(device, error));
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_model_loaded(loaded);
        ui.set_downloading(false);
        ui.set_running(false);
        if refresh_devices {
            ui.invoke_change_backend();
        }
        let failed_source = result.is_err().then(|| ui.get_active_source());
        let status = match result {
            Ok(report) => format!(
                "{}: {:.2} {} · {}: {:.2} {} · {} {}",
                label(&ui, "Audio", "Аудио"),
                report["seconds"].as_f64().unwrap_or_default(),
                label(&ui, "s", "с"),
                label(&ui, "Processing", "Обработка"),
                report["processing_seconds"].as_f64().unwrap_or_default(),
                label(&ui, "s", "с"),
                label(&ui, "Saved to", "Сохранено в"),
                output.display()
            ),
            Err(error) => {
                let cancelled = error.to_string() == "Пакетная обработка отменена";
                let describe = |heading: &str, russian| {
                    let details = error_text::describe(&error, russian);
                    if cancelled {
                        details
                    } else {
                        format!("{heading}\n{details}")
                    }
                };
                let english = describe("Transcription failed", false);
                let russian = describe("Ошибка распознавания", true);
                if let Some(source) = failed_source.filter(|source| !source.is_empty()) {
                    ui.set_queue_error(super::LocalizedMessage::new(
                        format!("{source}\n{english}"),
                        format!("{source}\n{russian}"),
                    ));
                    ui.get_last_queue_error().to_string()
                } else if ui.get_russian() {
                    russian
                } else {
                    english
                }
            }
        };
        ui.set_status(status.into());
        ui.set_active_source("".into());
        if !refresh_devices {
            ui.invoke_job_finished();
        }
    });
}
