use super::{backend, save_setting, setting_path, LocalizedMessage, MainWindow, Selection};
use slint::{ComponentHandle, Timer, TimerMode};
use speech_desktop::{Job, McpServer, Source};
use std::{cell::RefCell, path::Path, rc::Rc, sync::atomic::AtomicBool, time::Duration};

pub(super) fn connect(
    ui: &MainWindow,
    selection: impl Fn(&MainWindow) -> Option<Selection> + 'static,
) -> Timer {
    let read = |name| setting_path(name).and_then(|path| std::fs::read_to_string(path).ok());
    ui.set_mcp_enabled(read("mcp-enabled").is_some_and(|value| value.trim() == "true"));
    if let Some(port) = read("mcp-port").and_then(|value| parse_port(&value)) {
        ui.set_mcp_port(port.to_string().into());
    }

    let server = Rc::new(RefCell::new(Option::<McpServer>::None));
    let active = Rc::clone(&server);
    let weak = ui.as_weak();
    ui.on_mcp_enabled_changed(move || {
        let Some(ui) = weak.upgrade() else { return };
        ui.set_mcp_message(LocalizedMessage::default());
        if !ui.get_mcp_enabled() {
            if let Some(server) = active.borrow().as_ref() {
                stop(&ui, server);
            }
        }
        if let Err(error) = save_setting("mcp-enabled", &ui.get_mcp_enabled().to_string()) {
            show_save_error(&ui, &error);
        }
    });

    let active = Rc::clone(&server);
    let weak = ui.as_weak();
    ui.on_toggle_mcp(move || {
        let Some(ui) = weak.upgrade() else { return };
        if !ui.get_mcp_enabled() || ui.get_mcp_stopping() {
            return;
        }
        ui.set_mcp_message(LocalizedMessage::default());
        let mut active = active.borrow_mut();
        if let Some(server) = active.as_ref() {
            stop(&ui, server);
            return;
        }
        let Some(port) = parse_port(&ui.get_mcp_port()) else {
            ui.set_mcp_message(LocalizedMessage::new(
                "Enter a port from 1 to 65535.",
                "Введите номер порта от 1 до 65535.",
            ));
            return;
        };
        let Some(selection) = selection(&ui) else {
            ui.set_mcp_message(LocalizedMessage::new(
                "Select a backend, device and model before starting MCP.",
                "Перед запуском MCP выберите бэкенд, устройство и модель.",
            ));
            return;
        };
        match McpServer::start(port, move |file, cancel| {
            transcribe(&selection, file, cancel)
        }) {
            Ok(server) => {
                ui.set_mcp_endpoint(server.endpoint().into());
                *active = Some(server);
                ui.set_mcp_running(true);
                ui.set_mcp_port(port.to_string().into());
                if let Err(error) = save_setting("mcp-port", &port.to_string()) {
                    show_save_error(&ui, &error);
                }
            }
            Err(error) => ui.set_mcp_message(LocalizedMessage::new(
                format!("Could not start the MCP server: {error}"),
                format!("Не удалось запустить MCP-сервер: {error}"),
            )),
        }
    });

    let timer = Timer::default();
    let weak = ui.as_weak();
    timer.start(TimerMode::Repeated, Duration::from_millis(100), move || {
        let Some(ui) = weak.upgrade() else { return };
        let mut active = server.borrow_mut();
        let Some(result) = active.as_mut().and_then(McpServer::poll) else {
            return;
        };
        *active = None;
        ui.set_mcp_running(false);
        ui.set_mcp_stopping(false);
        ui.set_mcp_endpoint("".into());
        if let Err(error) = result {
            ui.set_mcp_message(LocalizedMessage::new(
                format!("MCP server stopped: {error}"),
                format!("MCP-сервер остановлен: {error}"),
            ));
        }
    });
    timer
}

fn stop(ui: &MainWindow, server: &McpServer) {
    ui.set_mcp_stopping(true);
    ui.set_mcp_endpoint("".into());
    server.stop();
}

fn parse_port(value: &str) -> Option<u16> {
    value.trim().parse::<u16>().ok().filter(|&port| port != 0)
}

fn show_save_error(ui: &MainWindow, error: &std::io::Error) {
    ui.set_mcp_message(LocalizedMessage::new(
        format!("Could not save MCP settings: {error}"),
        format!("Не удалось сохранить настройки MCP: {error}"),
    ));
}

fn transcribe(selection: &Selection, file: &str, cancel: &AtomicBool) -> anyhow::Result<String> {
    let file = Path::new(file);
    anyhow::ensure!(
        file.is_absolute() && file.is_file(),
        "not an absolute path to a local file"
    );
    let scratch = tempfile::tempdir()?;
    let job = Job {
        source: Source::File(file.to_owned()),
        model: selection.model.clone(),
        context: selection.context,
        streaming: selection.streaming,
        output: scratch.path().join("transcript.txt"),
    };
    let backend = backend(&selection.name, &selection.device);
    let report = speech_desktop::run(backend.as_ref(), &selection.device, job, cancel, |_, _| {})?;
    Ok(anyhow::Context::context(report["e2e"].as_str(), "missing transcript")?.to_owned())
}
