#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use slint::winit_030::{winit::event::WindowEvent, EventResult, WinitWindowAccessor};
use slint::{ComponentHandle, ModelRc, SharedString};
use speech_api::{Backend, Model, Transcript};
use speech_desktop::{backend_directory, run_with_progress, Job, Source};
use speech_openvino::OpenVino;
use std::{
    path::Path,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

slint::include_modules!();

fn backend(name: &str, device: &str) -> Box<dyn Backend> {
    if name == "CUDA" {
        Box::new(speech_cuda::Cuda {
            directory: backend_directory("cuda"),
            device: device.into(),
        })
    } else if name == "ROCm" {
        Box::new(speech_rocm::Rocm {
            directory: backend_directory("rocm"),
            device: device.into(),
        })
    } else if name == "Vulkan" {
        Box::new(speech_vulkan::Vulkan {
            directory: backend_directory("vulkan"),
            device: device.into(),
        })
    } else {
        Box::new(OpenVino {
            directory: backend_directory("openvino"),
            device: device.into(),
        })
    }
}

fn choices(labels: impl Iterator<Item = String>) -> ModelRc<SharedString> {
    ModelRc::from(
        labels
            .map(SharedString::from)
            .collect::<Vec<_>>()
            .as_slice(),
    )
}

fn selected_microphone(ui: &MainWindow) -> Option<String> {
    use slint::Model as _;
    let index = usize::try_from(ui.get_mic_index()).ok()?;
    if index == 0 {
        return None;
    }
    ui.get_mics().row_data(index).map(|name| name.to_string())
}

fn microphone_index(names: &[String], previous: Option<&str>) -> i32 {
    previous
        .and_then(|name| names.iter().position(|item| item == name))
        .map_or(0, |i| (i + 1) as i32)
}

fn update_microphones(ui: &MainWindow, names: Vec<String>) {
    use slint::Model as _;
    let current = ui.get_mics();
    if current.row_count() == names.len() + 1
        && current
            .iter()
            .skip(1)
            .zip(&names)
            .all(|(a, b)| a.as_str() == b)
    {
        return;
    }
    let index = microphone_index(&names, selected_microphone(ui).as_deref());
    ui.set_mics(choices(std::iter::once("По умолчанию".into()).chain(names)));
    ui.set_mic_index(index);
}

fn contexts(model: &Model, streaming: bool) -> &[u32] {
    if streaming {
        &model.stream_contexts
    } else {
        &model.batch_contexts
    }
}

fn context_index(options: &[u32], streaming: bool, batch_ms: i32, stream_ms: i32) -> i32 {
    if options.is_empty() {
        return -1;
    }
    let preferred = if streaming { stream_ms } else { batch_ms };
    options
        .iter()
        .position(|&ms| Ok(ms) == u32::try_from(preferred))
        .unwrap_or(0) as i32
}

fn refresh_options(ui: &MainWindow, models: &[Model]) {
    let Some(model) = models.get(ui.get_model_index() as usize) else {
        ui.set_contexts(ModelRc::default());
        ui.set_context_index(-1);
        return;
    };
    let supported = !model.stream_contexts.is_empty();
    ui.set_supports_stream(supported);
    if !supported {
        ui.set_streaming(false);
    }
    if !ui.get_streaming() {
        ui.set_microphone(false);
        ui.set_system_audio(false);
    }
    let options = contexts(model, ui.get_streaming());
    let labels = choices(options.iter().map(|c| {
        if *c == 0 {
            "Полный".into()
        } else {
            format!("{c} мс")
        }
    }));
    ui.set_contexts(labels);
    ui.set_context_index(context_index(
        options,
        ui.get_streaming(),
        ui.get_batch_context_ms(),
        ui.get_stream_context_ms(),
    ));
}

// Keep at most one pending UI callback even if the recognizer outpaces the window.
fn start_job(ui: &MainWindow, job: Job, device: String, stop: Arc<AtomicBool>) {
    stop.store(false, Ordering::Relaxed);
    ui.set_running(true);
    ui.set_downloading(false);
    ui.set_status("Подготовка модели…".into());
    ui.set_e2e("".into());
    ui.set_raw("".into());
    let weak = ui.as_weak();
    let name = ui.get_backend_name().to_string();
    std::thread::spawn(move || {
        let backend = backend(&name, &device);
        let pending = Arc::new(Mutex::new(None::<(Transcript, f64)>));
        let output = job.output.clone();

        let progress = |event| {
            let _ = weak.upgrade_in_event_loop(move |ui| {
                use speech_audio::DownloadProgress::*;
                ui.set_downloading(matches!(event, Downloading(_)));
                let status = match event {
                    Preparing => "Получение аудиодорожки…",
                    Login => "Войдите в YouTube в отдельном окне и закройте его после входа.",
                    Downloading(fraction) => {
                        ui.set_download_fraction(fraction.unwrap_or(-1.0));
                        "Загрузка аудио…"
                    }
                    Decoding => "Подготовка аудио к распознаванию…",
                };
                ui.set_status(status.into());
            });
        };
        let result = run_with_progress(
            backend.as_ref(),
            &device,
            job,
            &stop,
            |partial, seconds| {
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
                            ui.set_status(format!("Обработано аудио: {seconds:.1} с").into());
                        }
                    });
                }
            },
            progress,
        );
        let refresh_devices = name == "OpenVINO"
            && result
                .as_ref()
                .is_err_and(|error| speech_openvino::record_build_failure(&device, error));
        let status = match result {
            Ok(report) => format!(
                "Аудио: {:.2} с · Обработка: {:.2} с · Сохранено в {}",
                report["seconds"].as_f64().unwrap_or_default(),
                report["processing_seconds"].as_f64().unwrap_or_default(),
                output.display()
            ),
            Err(error) => format!("{error:#}"),
        };
        let _ = weak.upgrade_in_event_loop(move |ui| {
            ui.set_downloading(false);
            ui.set_running(false);
            if refresh_devices {
                ui.invoke_change_backend();
            }
            ui.set_status(status.into());
        });
    });
}

fn main() -> Result<(), slint::PlatformError> {
    let mut args = std::env::args_os().skip(1);
    if args.next().as_deref() == Some(std::ffi::OsStr::new(speech_vulkan::PROBE_ARG)) {
        let root = args.next();
        let index = args.next().and_then(|arg| arg.to_str()?.parse().ok());
        let (Some(root), Some(index)) = (root, index) else {
            std::process::exit(2)
        };
        if let Err(error) = speech_vulkan::probe_adapter(Path::new(&root), index) {
            eprintln!("{error:#}");
            std::process::exit(1);
        }
        return Ok(());
    }
    #[cfg(windows)]
    add_workspace_runtime();
    let ui = MainWindow::new()?;
    ui.set_supports_system_audio(cfg!(windows));
    let models = Rc::new(std::cell::RefCell::new(Vec::new()));
    let devices = Rc::new(std::cell::RefCell::new(Vec::<speech_api::Device>::new()));
    let reload_catalog = {
        let devices = Rc::clone(&devices);
        let last_backend = std::cell::Cell::new(String::new());
        let selections =
            std::cell::RefCell::new(std::collections::HashMap::<String, String>::new());
        let weak = ui.as_weak();
        let models = Rc::clone(&models);
        move || {
            let Some(ui) = weak.upgrade() else { return };
            let mut catalog = models.borrow_mut();
            let previous = catalog
                .get(ui.get_model_index() as usize)
                .map(|m: &Model| m.id.clone());
            let name = ui.get_backend_name();
            let old_backend = last_backend.replace(name.to_string());
            if let Some(old) = devices.borrow().get(ui.get_device_index() as usize) {
                selections.borrow_mut().insert(old_backend, old.id.clone());
            }
            let available = if name == "CUDA" {
                speech_cuda::devices(&backend_directory("cuda"))
            } else if name == "ROCm" {
                speech_rocm::devices(&backend_directory("rocm"))
            } else if name == "Vulkan" {
                std::env::current_exe().map_err(Into::into).and_then(|exe| {
                    speech_vulkan::named_devices(&backend_directory("vulkan"), &exe)
                })
            } else {
                speech_openvino::devices()
            };
            let mut device_error = None;
            let available = match available {
                Ok(list) if !list.is_empty() => list,
                Ok(_) => {
                    device_error = Some(format!("{name}: нет доступных устройств"));
                    vec![]
                }
                Err(e) => {
                    device_error = Some(format!("Устройства {name}: {e:#}"));
                    vec![]
                }
            };
            ui.set_devices(choices(available.iter().map(|d| d.label.clone())));
            let remembered = selections.borrow();
            let index = available
                .iter()
                .position(|d| Some(&d.id) == remembered.get(name.as_str()))
                .unwrap_or(0);
            ui.set_device_index(if available.is_empty() {
                -1
            } else {
                index as i32
            });
            *devices.borrow_mut() = available;
            *catalog = match backend(name.as_str(), "").models() {
                Ok(list) => {
                    ui.set_status(device_error.unwrap_or_default().into());
                    list
                }
                Err(e) => {
                    ui.set_status(format!("Каталог моделей: {e:#}").into());
                    vec![]
                }
            };
            ui.set_models(choices(catalog.iter().map(|m| m.id.clone())));
            let selected = catalog
                .iter()
                .position(|m| Some(&m.id) == previous.as_ref())
                .or_else(|| catalog.iter().position(|m| m.id == "rnnt"))
                .unwrap_or(0);
            ui.set_model_index(if catalog.is_empty() {
                -1
            } else {
                selected as i32
            });
            refresh_options(&ui, &catalog);
        }
    };
    reload_catalog();
    let weak = ui.as_weak();
    ui.on_theme_changed(move |index| {
        use slint::winit_030::winit::window::Theme;
        if let Some(ui) = weak.upgrade() {
            let theme = match index {
                1 => Some(Theme::Light),
                2 => Some(Theme::Dark),
                _ => None,
            };
            ui.window()
                .with_winit_window(|window| window.set_theme(theme));
        }
    });
    let weak = ui.as_weak();
    let catalog = Rc::clone(&models);
    ui.on_context_selected(move |index| {
        let Some(ui) = weak.upgrade() else { return };
        let streaming = ui.get_streaming();
        let models = catalog.borrow();
        let Some(&ms) = models
            .get(ui.get_model_index() as usize)
            .and_then(|model| contexts(model, streaming).get(index as usize))
        else {
            return;
        };
        if streaming {
            ui.set_stream_context_ms(ms as i32);
        } else {
            ui.set_batch_context_ms(ms as i32);
        }
    });
    ui.on_change_backend(reload_catalog);
    let weak = ui.as_weak();
    let catalog = Rc::clone(&models);
    ui.on_refresh_options(move || {
        if let Some(ui) = weak.upgrade() {
            refresh_options(&ui, &catalog.borrow());
        }
    });

    ui.set_mics(choices(std::iter::once("По умолчанию".into())));
    let microphone_timer = slint::Timer::default();
    let weak = ui.as_weak();
    let scanning = Arc::new(AtomicBool::new(false));
    microphone_timer.start(
        slint::TimerMode::Repeated,
        std::time::Duration::from_secs(1),
        move || {
            let Some(ui) = weak.upgrade() else { return };
            if !ui.get_microphone() || scanning.swap(true, Ordering::Relaxed) {
                return;
            }
            let weak = ui.as_weak();
            let scanning = Arc::clone(&scanning);
            std::thread::spawn(move || {
                let found = speech_audio::microphones();
                let _ = weak.upgrade_in_event_loop(move |ui| {
                    scanning.store(false, Ordering::Relaxed);
                    if let Ok(names) = found {
                        update_microphones(&ui, names);
                    }
                });
            });
        },
    );
    ui.on_valid_paths(|input, output, mic| {
        (mic || speech_audio::is_video_url(input.as_str()) || Path::new(input.as_str()).is_file())
            && output.to_ascii_lowercase().ends_with(".json")
    });

    let weak = ui.as_weak();
    use slint::winit_030::winit::{
        event::ElementState,
        keyboard::{KeyCode, PhysicalKey},
    };
    let ctrl = std::cell::Cell::new(false);
    ui.window().on_winit_window_event(move |_, event| {
        match event {
            WindowEvent::ModifiersChanged(mods) => ctrl.set(mods.state().control_key()),
            WindowEvent::Focused(false) => ctrl.set(false),
            WindowEvent::KeyboardInput { event, .. }
                if ctrl.get()
                    && event.state == ElementState::Pressed
                    && event.physical_key == PhysicalKey::Code(KeyCode::KeyV) =>
            {
                if let Some(ui) = weak.upgrade() {
                    if ui.get_input_focused()
                        && !ui.get_running()
                        && !ui.get_microphone()
                        && !ui.get_system_audio()
                    {
                        ui.invoke_paste_input();
                        return EventResult::PreventDefault;
                    }
                }
            }
            _ => {}
        }
        if let WindowEvent::DroppedFile(path) = event {
            let Some(ui) = weak.upgrade() else {
                return EventResult::Propagate;
            };
            if !ui.get_running() {
                ui.set_input_path(path.to_string_lossy().as_ref().into());
                ui.set_microphone(false);
                ui.set_system_audio(false);
            }
        }
        EventResult::Propagate
    });

    let stop = Arc::new(AtomicBool::new(false));
    let cancel = stop.clone();
    ui.on_stop(move || cancel.store(true, Ordering::Relaxed));
    let weak = ui.as_weak();
    let flag = stop.clone();
    ui.on_start(move || {
        let Some(ui) = weak.upgrade() else { return };
        if ui.get_running() {
            return;
        }
        let models = models.borrow();
        let Some(model) = models.get(ui.get_model_index() as usize) else {
            return;
        };
        let streaming = ui.get_streaming();
        let Some(&context) = contexts(model, streaming).get(ui.get_context_index() as usize) else {
            return;
        };
        let source = if ui.get_microphone() {
            Source::Microphone(selected_microphone(&ui))
        } else if speech_audio::is_video_url(ui.get_input_path().as_str()) {
            Source::VideoUrl(ui.get_input_path().trim().to_owned())
        } else {
            Source::File(ui.get_input_path().as_str().into())
        };
        #[cfg(windows)]
        let source = if ui.get_system_audio() {
            Source::SystemAudio
        } else {
            source
        };
        let Some(device) = devices
            .borrow()
            .get(ui.get_device_index() as usize)
            .map(|d| d.id.clone())
        else {
            return;
        };
        start_job(
            &ui,
            Job {
                source,
                model: model.clone(),
                context,
                streaming,
                output: ui.get_output_path().as_str().into(),
            },
            device,
            flag.clone(),
        );
    });
    let result = ui.run();
    stop.store(true, Ordering::Relaxed);
    result
}

// In a local Cargo build, find the same DLLs as the development launch script.
#[cfg(windows)]
fn add_workspace_runtime() {
    use std::env;
    let Ok(exe) = env::current_exe() else { return };
    let Some(workspace) = exe.ancestors().nth(3) else {
        return;
    };
    if !workspace.join("backends/openvino/Cargo.toml").is_file() {
        return;
    }
    let libs = workspace.join("../pyenv/Lib/site-packages/openvino/libs");
    if libs.join("openvino_c.dll").is_file() {
        let path = env::var_os("PATH").unwrap_or_default();
        if let Ok(path) = env::join_paths(env::split_paths(&path).chain([libs])) {
            env::set_var("PATH", path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{context_index, microphone_index};

    #[test]
    fn context_follows_mode_and_value_across_model_changes() {
        let select = |options: &[u32], streaming| context_index(options, streaming, 0, 320);
        assert_eq!(select(&[160, 0, 320], false), 1);
        assert_eq!(select(&[160, 320], true), 1);
        assert_eq!(select(&[0, 320], false), 0);
        assert_eq!(select(&[160], true), 0);
        assert_eq!(select(&[], true), -1);
        assert_eq!(select(&[320, 160], true), 0);
    }

    #[test]
    fn microphone_selection_survives_hotplug_and_falls_back_on_removal() {
        let names = ["USB".to_owned(), "Built-in".to_owned()];
        assert_eq!(microphone_index(&names, Some("Built-in")), 2);
        assert_eq!(microphone_index(&names, None), 0);
        assert_eq!(microphone_index(&names[1..], Some("USB")), 0);
        assert_eq!(microphone_index(&[], Some("USB")), 0);
    }
}
