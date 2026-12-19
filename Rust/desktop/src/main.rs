#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use slint::winit_030::{winit::event::WindowEvent, EventResult, WinitWindowAccessor};
use slint::{ComponentHandle, ModelRc, SharedString};
use speech_api::{Backend, Model};
use speech_desktop::{backend_directory, Job, Source};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    },
    time::Duration,
};

slint::include_modules!();

mod error_text;
#[cfg(windows)]
mod file_picker;
mod mcp_settings;
mod model_worker;
use model_worker::{Command, Selection};

fn backend(name: &str, device: &str) -> Box<dyn Backend> {
    let name = match name {
        "CUDA" => "cuda",
        "ROCm" => "rocm",
        "Vulkan" => "vulkan",
        _ => "openvino",
    };
    speech_desktop::backend(name, device).expect("desktop backend identifier")
}

fn backend_devices(name: &str) -> anyhow::Result<Vec<speech_api::Device>> {
    match name {
        "CUDA" => speech_cuda::devices(&backend_directory("cuda")),
        "ROCm" => speech_rocm::devices(&backend_directory("rocm")),
        "Vulkan" => {
            speech_vulkan::named_devices(&backend_directory("vulkan"), &std::env::current_exe()?)
        }
        _ => speech_openvino::devices(),
    }
}

fn label<'a>(ui: &MainWindow, english: &'a str, russian: &'a str) -> &'a str {
    if ui.get_russian() {
        russian
    } else {
        english
    }
}

impl LocalizedMessage {
    fn new(english: impl Into<SharedString>, russian: impl Into<SharedString>) -> Self {
        Self {
            english: english.into(),
            russian: russian.into(),
        }
    }

    fn with_error(english: &str, russian: &str, error: std::io::Error) -> Self {
        let error = error.into();
        Self::new(
            format!("{english}\n{}", error_text::describe(&error, false)),
            format!("{russian}\n{}", error_text::describe(&error, true)),
        )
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
            .row_data(0)
            .is_some_and(|name| name == label(ui, "Default", "По умолчанию"))
        && current
            .iter()
            .skip(1)
            .zip(&names)
            .all(|(a, b)| a.as_str() == b)
    {
        return;
    }
    let index = microphone_index(&names, selected_microphone(ui).as_deref());
    ui.set_mics(choices(
        std::iter::once(label(ui, "Default", "По умолчанию").into()).chain(names),
    ));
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
            label(ui, "Full", "Полный").into()
        } else {
            format!("{c} {}", label(ui, "ms", "мс"))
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

const UNLOAD_MINUTES: [u64; 5] = [0, 1, 5, 15, 30];
const DEFAULT_TIMEOUT_INDEX: i32 = 2;

fn unload_timeout(index: i32) -> Option<Duration> {
    let minutes = *UNLOAD_MINUTES.get(usize::try_from(index).ok()?)?;
    (minutes != 0).then(|| Duration::from_secs(minutes * 60))
}

fn setting_path(name: &str) -> Option<std::path::PathBuf> {
    Some(dirs::config_local_dir()?.join("speech-desktop").join(name))
}

fn saved_unload_index() -> i32 {
    setting_path("model-unload-minutes")
        .and_then(|path| std::fs::read_to_string(path).ok())
        .and_then(|text| text.trim().parse::<u64>().ok())
        .and_then(|minutes| UNLOAD_MINUTES.iter().position(|&n| n == minutes))
        .map_or(DEFAULT_TIMEOUT_INDEX, |index| index as i32)
}

fn save_setting(name: &str, value: &str) -> std::io::Result<()> {
    use std::io::Write;
    let path = setting_path(name)
        .ok_or_else(|| std::io::Error::other("Settings directory unavailable"))?;
    let dir = path
        .parent()
        .ok_or_else(|| std::io::Error::other("Settings directory unavailable"))?;
    std::fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    writeln!(file, "{value}")?;
    file.persist(path)?;
    Ok(())
}

fn save_unload_index(index: i32) -> std::io::Result<()> {
    if let Some(minutes) = usize::try_from(index)
        .ok()
        .and_then(|i| UNLOAD_MINUTES.get(i))
    {
        save_setting("model-unload-minutes", &minutes.to_string())?;
    }
    Ok(())
}

fn send_model_command(ui: &MainWindow, sender: &mpsc::Sender<Command>, command: Command) {
    if sender.send(command).is_err() {
        ui.set_model_busy(false);
        ui.set_model_loaded(false);
        ui.set_running(false);
        ui.set_active_source("".into());
        ui.set_status(
            label(
                ui,
                "The recognition worker stopped",
                "Поток распознавания завершился",
            )
            .into(),
        );
    }
}

fn input_source(input: &str) -> Source {
    if speech_audio::is_video_url(input) {
        Source::VideoUrl(input.trim().to_owned())
    } else {
        Source::File(input.into())
    }
}

fn source_name(source: &Source) -> String {
    match source {
        Source::File(path) => path.display().to_string(),
        Source::VideoUrl(url) => url.clone(),
        _ => String::new(),
    }
}

fn publish_queue(ui: &MainWindow, pending: &VecDeque<Source>) {
    ui.set_pending_files(choices(pending.iter().map(source_name)));
}

fn enqueue(
    ui: &MainWindow,
    pending: &Mutex<VecDeque<Source>>,
    sources: impl IntoIterator<Item = Source>,
) {
    let mut pending = pending.lock().unwrap_or_else(|error| error.into_inner());
    pending.extend(sources);
    publish_queue(ui, &pending);
    if !ui.get_running() && !pending.is_empty() {
        ui.set_microphone(false);
        ui.set_system_audio(false);
    }
}

fn report_path(folder: &Path, source: &Source) -> std::io::Result<PathBuf> {
    let stem = match source {
        Source::File(path) => path.file_stem(),
        _ => None,
    }
    .unwrap_or_else(|| std::ffi::OsStr::new("transcript"));
    for index in 0u64.. {
        let mut name = stem.to_os_string();
        if index != 0 {
            name.push(format!("-{index:03}"));
        }
        name.push(".txt");
        let output = folder.join(name);
        if !path_occupied(&output)? {
            return Ok(output);
        }
    }
    unreachable!("all report indices exhausted")
}

fn path_occupied(path: &Path) -> std::io::Result<bool> {
    match path.symlink_metadata() {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

fn update_output_folder(ui: &MainWindow, input: &str) {
    let path = Path::new(input.trim());
    if !path.is_dir() {
        ui.set_folder_message(LocalizedMessage::new(
            "Select an existing folder",
            "Укажите существующую папку",
        ));
        return;
    }
    match std::path::absolute(path).and_then(|path| {
        let folder = path
            .to_str()
            .ok_or_else(|| std::io::Error::other("Invalid UTF-8 path"))?;
        save_setting("output-folder", folder)?;
        Ok(path)
    }) {
        Ok(path) => {
            let folder: SharedString = path.to_string_lossy().as_ref().into();
            ui.set_output_folder(folder.clone());
            ui.set_output_folder_input(folder);
            ui.set_folder_message(LocalizedMessage::default());
        }
        Err(error) => ui.set_folder_message(LocalizedMessage::with_error(
            "Could not save the results folder",
            "Не удалось сохранить папку результатов",
            error,
        )),
    }
}

#[cfg(windows)]
fn attach_headless_console() {
    use windows_sys::Win32::System::Console::{
        AttachConsole, GetStdHandle, ATTACH_PARENT_PROCESS, STD_ERROR_HANDLE, STD_INPUT_HANDLE,
        STD_OUTPUT_HANDLE,
    };

    // SAFETY: These Win32 calls take only predefined constants and do not borrow memory.
    unsafe {
        if [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE]
            .into_iter()
            .all(|kind| GetStdHandle(kind).is_null())
        {
            AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

fn main() -> Result<(), slint::PlatformError> {
    let mut args = std::env::args_os().skip(1);
    let first = args.next();
    if first.as_deref() == Some(std::ffi::OsStr::new(speech_vulkan::PROBE_ARG)) {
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
    speech_desktop::configure_native_runtimes();
    if let Some(first) = first {
        #[cfg(windows)]
        attach_headless_console();
        let args: Vec<_> = std::iter::once(first).chain(args).collect();
        if let Err(error) = speech_desktop::run_cli(&args) {
            eprintln!("{error:#}");
            std::process::exit(1);
        }
        return Ok(());
    }
    let ui = MainWindow::new()?;
    ui.set_russian(
        setting_path("language")
            .and_then(|path| std::fs::read_to_string(path).ok())
            .is_some_and(|language| language.trim() == "ru"),
    );
    ui.set_supports_system_audio(cfg!(windows));
    ui.set_supports_file_picker(cfg!(windows));
    let output_folder = setting_path("output-folder")
        .and_then(|path| std::fs::read_to_string(path).ok())
        .map(|path| path.trim_end_matches(['\r', '\n']).to_owned())
        .filter(|path| !path.is_empty())
        .or_else(|| {
            std::env::current_dir()
                .ok()
                .and_then(|path| path.into_os_string().into_string().ok())
        })
        .unwrap_or_else(|| ".".into());
    ui.set_output_folder(output_folder.as_str().into());
    ui.set_output_folder_input(output_folder.into());
    let weak = ui.as_weak();
    ui.on_apply_output_folder(move || {
        let Some(ui) = weak.upgrade() else { return };
        if !ui.get_running() {
            update_output_folder(&ui, ui.get_output_folder_input().as_str());
        }
    });
    let pending = Arc::new(Mutex::new(VecDeque::new()));
    let models = Rc::new(std::cell::RefCell::new(Vec::new()));
    let devices = Rc::new(std::cell::RefCell::new(Vec::<speech_api::Device>::new()));
    let mut available_backends = Vec::new();
    let mut initial_devices = std::collections::HashMap::new();
    for (name, id) in [
        ("OpenVINO", "openvino"),
        ("Vulkan", "vulkan"),
        ("ROCm", "rocm"),
        ("CUDA", "cuda"),
    ] {
        if backend_directory(id).is_dir() {
            match backend_devices(name) {
                Ok(list) if !list.is_empty() => {
                    available_backends.push(name.to_owned());
                    initial_devices.insert(name, list);
                }
                Ok(_) => (),
                Err(error) => eprintln!("{name}: {error:#}"),
            }
        }
    }
    let initial_devices = std::cell::RefCell::new(initial_devices);
    let backend_index = if available_backends.is_empty() { -1 } else { 0 };
    ui.set_backends(choices(available_backends.into_iter()));
    ui.set_backend_index(backend_index);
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
            if name.is_empty() {
                ui.set_model_index(-1);
                ui.set_device_index(-1);
                ui.set_status(label(&ui, "No backends available", "Нет доступных бэкендов").into());
                refresh_options(&ui, &catalog);
                return;
            }
            let old_backend = last_backend.replace(name.to_string());
            if let Some(old) = devices.borrow().get(ui.get_device_index() as usize) {
                selections.borrow_mut().insert(old_backend, old.id.clone());
            }
            let available = initial_devices
                .borrow_mut()
                .remove(name.as_str())
                .map_or_else(|| backend_devices(name.as_str()), Ok);
            let mut device_error = None;
            let available = match available {
                Ok(list) if !list.is_empty() => list,
                Ok(_) => {
                    device_error = Some(format!(
                        "{name}: {}",
                        label(&ui, "no devices available", "нет доступных устройств")
                    ));
                    vec![]
                }
                Err(e) => {
                    device_error = Some(format!(
                        "{name} · {}\n{}",
                        label(
                            &ui,
                            "Could not list devices",
                            "Не удалось получить список устройств"
                        ),
                        error_text::describe(&e, ui.get_russian())
                    ));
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
            let device = available.get(index).map_or("", |device| device.id.as_str());
            let result = backend(name.as_str(), device).models();
            *devices.borrow_mut() = available;
            *catalog = match result {
                Ok(list) => {
                    ui.set_status(device_error.unwrap_or_default().into());
                    list
                }
                Err(e) => {
                    ui.set_status(
                        format!(
                            "{}\n{}",
                            label(
                                &ui,
                                "Could not read the model catalog",
                                "Не удалось прочитать каталог моделей"
                            ),
                            error_text::describe(&e, ui.get_russian())
                        )
                        .into(),
                    );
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

    ui.set_mics(choices(std::iter::once(
        label(&ui, "Default", "По умолчанию").into(),
    )));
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
    let update_cookie_path = |ui: &MainWindow| match speech_audio::youtube_cookie_path() {
        Ok(Some(path)) => {
            ui.set_cookie_path(path.to_string_lossy().as_ref().into());
            ui.set_cookie_status(
                label(ui, "Cookies file connected", "Файл cookies подключён").into(),
            );
        }
        Ok(None) => {
            ui.set_cookie_path("".into());
            ui.set_cookie_status(
                label(
                    ui,
                    "Open browser when YouTube requests sign-in",
                    "Вход через браузер при запросе YouTube",
                )
                .into(),
            );
        }
        Err(error) => ui.set_cookie_status(error_text::describe(&error, ui.get_russian()).into()),
    };
    update_cookie_path(&ui);
    let weak = ui.as_weak();
    ui.on_language_changed(move || {
        use slint::Model as _;
        let Some(ui) = weak.upgrade() else { return };
        ui.set_status("".into());
        ui.invoke_refresh_options();
        let names = ui
            .get_mics()
            .iter()
            .skip(1)
            .map(|name| name.to_string())
            .collect();
        update_microphones(&ui, names);
        update_cookie_path(&ui);
        if let Err(error) = save_setting("language", if ui.get_russian() { "ru" } else { "en" }) {
            ui.set_status(
                format!(
                    "{}: {error}",
                    label(
                        &ui,
                        "Could not save the language",
                        "Не удалось сохранить язык"
                    )
                )
                .into(),
            );
        }
    });
    let weak = ui.as_weak();
    ui.on_apply_cookies(move |path| {
        if let Some(ui) = weak.upgrade() {
            match speech_audio::select_youtube_cookies(Path::new(path.trim())) {
                Ok(()) => update_cookie_path(&ui),
                Err(error) => {
                    ui.set_cookie_status(error_text::describe(&error, ui.get_russian()).into())
                }
            }
        }
    });
    let weak = ui.as_weak();
    ui.on_clear_cookies(move || {
        if let Some(ui) = weak.upgrade() {
            match speech_audio::clear_youtube_cookies() {
                Ok(()) => update_cookie_path(&ui),
                Err(error) => {
                    ui.set_cookie_status(error_text::describe(&error, ui.get_russian()).into())
                }
            }
        }
    });
    ui.on_valid_input(|input| {
        speech_audio::is_video_url(input.as_str()) || Path::new(input.as_str()).is_file()
    });

    let weak = ui.as_weak();
    let queue = pending.clone();
    ui.on_enqueue_input(move || {
        let Some(ui) = weak.upgrade() else { return };
        let input = ui.get_input_path();
        if ui.invoke_valid_input(input.clone()) {
            enqueue(&ui, &queue, [input_source(input.as_str())]);
            ui.set_input_path("".into());
        }
    });
    let weak = ui.as_weak();
    let queue = pending.clone();
    ui.on_edit_queue(move |row, offset| {
        let Some(ui) = weak.upgrade() else { return };
        let Ok(index) = usize::try_from(row) else {
            return;
        };
        let mut pending = queue.lock().unwrap_or_else(|error| error.into_inner());
        if index >= pending.len() {
            return;
        }
        if offset == 0 {
            pending.remove(index);
        } else if let Some(target) = index.checked_add_signed(offset as isize) {
            if target < pending.len() {
                pending.swap(index, target);
            }
        }
        publish_queue(&ui, &pending);
    });
    #[cfg(windows)]
    {
        let weak = ui.as_weak();
        let queue = pending.clone();
        ui.on_pick_files(move || {
            let Some(ui) = weak.upgrade() else { return };
            if ui.get_picking_files() {
                return;
            }
            ui.set_picking_files(true);
            let weak = weak.clone();
            let queue = queue.clone();
            let russian = ui.get_russian();
            std::thread::spawn(move || {
                let result = file_picker::pick_audio(russian);
                let _ = weak.upgrade_in_event_loop(move |ui| {
                    ui.set_picking_files(false);
                    match result {
                        Ok(files) => enqueue(&ui, &queue, files.into_iter().map(Source::File)),
                        Err(code) => ui.set_status(
                            format!(
                                "{} ({code:#x})",
                                label(
                                    &ui,
                                    "Could not open the file picker",
                                    "Не удалось открыть выбор файлов"
                                )
                            )
                            .into(),
                        ),
                    }
                });
            });
        });
        let weak = ui.as_weak();
        ui.on_pick_output_folder(move || {
            let Some(ui) = weak.upgrade() else { return };
            if ui.get_running() || ui.get_picking_folder() {
                return;
            }
            ui.set_picking_folder(true);
            let weak = weak.clone();
            let russian = ui.get_russian();
            std::thread::spawn(move || {
                let result = file_picker::pick_folder(russian);
                let _ = weak.upgrade_in_event_loop(move |ui| {
                    ui.set_picking_folder(false);
                    match result {
                        Ok(Some(folder)) => update_output_folder(&ui, &folder),
                        Ok(None) => {}
                        Err(error) => ui.set_folder_message(LocalizedMessage::with_error(
                            "Could not select the folder",
                            "Не удалось выбрать папку",
                            error,
                        )),
                    }
                });
            });
        });
    }
    let weak = ui.as_weak();
    let queue = pending.clone();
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
                    if ui.get_input_focused() && !ui.get_microphone() && !ui.get_system_audio() {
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
            if ui.get_settings() {
                if !ui.get_running() {
                    if let Some(path) = path.to_str() {
                        ui.invoke_apply_cookies(path.into());
                    } else {
                        ui.set_cookie_status(
                            label(
                                &ui,
                                "The cookies file path must be valid UTF-8",
                                "Путь к cookies должен поддерживать UTF-8",
                            )
                            .into(),
                        );
                    }
                }
                return EventResult::PreventDefault;
            }
            if path.is_file() {
                enqueue(&ui, &queue, [Source::File(path.clone())]);
            }
            return EventResult::PreventDefault;
        }
        EventResult::Propagate
    });

    let stop = Arc::new(AtomicBool::new(false));
    let cancel = stop.clone();
    ui.on_stop(move || cancel.store(true, Ordering::Relaxed));
    let cancel = stop.clone();
    let weak = ui.as_weak();
    ui.on_job_finished(move || {
        let Some(ui) = weak.upgrade() else { return };
        if !cancel.load(Ordering::Relaxed) {
            ui.invoke_start_job(true);
        }
    });

    let timeout_index = saved_unload_index();
    ui.set_unload_timeout_index(timeout_index);
    let (sender, receiver) = mpsc::channel();
    let worker_stop = stop.clone();
    let weak = ui.as_weak();
    let worker = std::thread::spawn(move || {
        model_worker::work(weak, receiver, worker_stop, unload_timeout(timeout_index));
    });

    let commands = sender.clone();
    let weak = ui.as_weak();
    ui.on_unload_timeout_changed(move |index| {
        if let Some(ui) = weak.upgrade() {
            send_model_command(&ui, &commands, Command::Timeout(unload_timeout(index)));
            if let Err(error) = save_unload_index(index) {
                ui.set_status(
                    format!(
                        "{}: {error}",
                        label(
                            &ui,
                            "Could not save the unload timeout",
                            "Не удалось сохранить время выгрузки"
                        )
                    )
                    .into(),
                );
            }
        }
    });
    let commands = sender.clone();
    let weak = ui.as_weak();
    ui.on_unload_model(move || {
        if let Some(ui) = weak.upgrade() {
            if !ui.get_running() && !ui.get_model_busy() && ui.get_model_loaded() {
                ui.set_model_busy(true);
                send_model_command(&ui, &commands, Command::Unload);
            }
        }
    });
    let weak = ui.as_weak();
    ui.on_model_selection_changed(move || {
        if let Some(ui) = weak.upgrade() {
            ui.invoke_unload_model();
        }
    });

    let selection = Rc::new(move |ui: &MainWindow| {
        let models = models.borrow();
        let model = models.get(ui.get_model_index() as usize)?;
        let streaming = ui.get_streaming();
        let &context = contexts(model, streaming).get(ui.get_context_index() as usize)?;
        let device = devices
            .borrow()
            .get(ui.get_device_index() as usize)?
            .id
            .clone();
        Some(Selection {
            name: ui.get_backend_name().to_string(),
            device,
            model: model.clone(),
            context,
            streaming,
        })
    });
    let mcp_selection = Rc::clone(&selection);
    let mcp_timer = mcp_settings::connect(&ui, move |ui| mcp_selection(ui));
    let selected = selection.clone();
    let commands = sender.clone();
    let weak = ui.as_weak();
    ui.on_load_model(move || {
        let Some(ui) = weak.upgrade() else { return };
        if ui.get_running() || ui.get_model_busy() || ui.get_model_loaded() {
            return;
        }
        if let Some(selection) = selected(&ui) {
            ui.set_model_busy(true);
            ui.set_status("".into());
            send_model_command(&ui, &commands, Command::Load(selection));
        }
    });
    let weak = ui.as_weak();
    let flag = stop.clone();
    let commands = sender.clone();
    ui.on_start_job(move |continuing| {
        let Some(ui) = weak.upgrade() else { return };
        if ui.get_running() || ui.get_model_busy() || ui.get_picking_folder() {
            return;
        }
        let Some(selection) = selection(&ui) else {
            return;
        };
        let live = ui.get_microphone() || ui.get_system_audio();
        let mut pending = pending.lock().unwrap_or_else(|error| error.into_inner());
        let queued = if live { None } else { pending.front().cloned() };
        if continuing && queued.is_none() {
            return;
        }
        let from_queue = queued.is_some();
        let source = if let Some(source) = queued {
            source
        } else if ui.get_microphone() {
            Source::Microphone(selected_microphone(&ui))
        } else {
            input_source(ui.get_input_path().as_str())
        };
        #[cfg(windows)]
        let source = if ui.get_system_audio() {
            Source::SystemAudio
        } else {
            source
        };
        let folder = ui.get_output_folder();
        let folder = Path::new(folder.as_str());
        let output = folder.metadata().and_then(|metadata| {
            if !metadata.is_dir() {
                return Err(std::io::Error::from(std::io::ErrorKind::NotADirectory));
            }
            report_path(folder, &source)
        });
        let output = match output {
            Ok(output) => output,
            Err(error) => {
                ui.set_status(
                    format!(
                        "{} {}\n{error}",
                        label(
                            &ui,
                            "Could not use the results folder",
                            "Не удалось использовать папку результатов"
                        ),
                        folder.display()
                    )
                    .into(),
                );
                return;
            }
        };
        if from_queue {
            pending.pop_front();
            publish_queue(&ui, &pending);
        }
        drop(pending);
        ui.set_active_source(source_name(&source).into());
        if !continuing {
            ui.set_queue_error(LocalizedMessage::default());
        }
        let job = Job {
            source,
            model: selection.model.clone(),
            context: selection.context,
            streaming: selection.streaming,
            output,
        };
        flag.store(false, Ordering::Relaxed);
        ui.set_running(true);
        ui.set_downloading(false);
        ui.set_status(label(&ui, "Preparing model…", "Подготовка модели…").into());
        ui.set_e2e("".into());
        ui.set_raw("".into());
        send_model_command(&ui, &commands, Command::Run(selection, job));
    });
    let result = ui.run();
    drop(ui);
    drop(mcp_timer);
    stop.store(true, Ordering::Relaxed);
    let _ = sender.send(Command::Quit);
    let _ = worker.join();
    result
}

#[cfg(test)]
mod tests {
    use super::{context_index, microphone_index, report_path, Source};

    #[test]
    fn text_results_use_audio_stem_and_skip_existing_text_files() {
        let directory = tempfile::tempdir().unwrap();
        let source = Source::File("input/запись.часть.wav".into());
        let first = directory.path().join("запись.часть.txt");
        assert_eq!(report_path(directory.path(), &source).unwrap(), first);
        std::fs::write(&first, "previous report").unwrap();
        std::fs::write(directory.path().join("запись.часть-001.txt"), []).unwrap();

        assert_eq!(
            report_path(directory.path(), &source).unwrap(),
            directory.path().join("запись.часть-002.txt")
        );
        assert_eq!(std::fs::read_to_string(first).unwrap(), "previous report");
    }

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
