use crate::browser::{browser, profile_name};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    fs,
    net::{Ipv4Addr, TcpStream},
    path::Path,
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};
use telluride::{
    extractor::youtube::{challenges, formats, ids},
    http::Fetcher,
    model::Format,
};
use tungstenite::{Message, WebSocket};

fn profile_command(exe: &Path, profile: &Path) -> Command {
    let mut dir = std::ffi::OsString::from("--user-data-dir=");
    dir.push(profile);
    let mut command = Command::new(exe);
    command
        .arg(dir)
        .args([
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-mode",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    command
}

fn login_command(exe: &Path, profile: &Path) -> Command {
    let mut command = profile_command(exe, profile);
    command.args(["--new-window", "https://www.youtube.com/signin?next=%2F"]);
    command
}

// The user closes the ordinary browser before the playback process can open its profile.
fn sign_in(exe: &Path, profile: &Path, stop: &AtomicBool) -> Result<()> {
    ensure!(!stop.load(Ordering::Relaxed), "Вход отменён");
    fs::create_dir_all(profile)?;
    let mut child = login_command(exe, profile)
        .spawn()
        .context("Не удалось открыть окно входа Google")?;
    let started = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            ensure!(
                status.success() && started.elapsed() >= Duration::from_secs(1),
                "Закройте другие окна профиля Speech Desktop и повторите вход"
            );
            return Ok(());
        }
        if stop.load(Ordering::Relaxed) || started.elapsed() >= Duration::from_secs(600) {
            // The login window belongs to the user. Reap it when they close it.
            thread::spawn(move || {
                let _ = child.wait();
            });
            bail!("Ожидание входа завершено. Закройте окно входа перед новой попыткой")
        }
        thread::sleep(Duration::from_millis(250));
    }
}

struct Window {
    process: Child,
    socket: Option<WebSocket<TcpStream>>,
    seq: u64,
}

impl Drop for Window {
    fn drop(&mut self) {
        if let Some(ws) = &mut self.socket {
            let _ = ws.send(Message::text(
                json!({"id":self.seq+1,"method":"Browser.close"}).to_string(),
            ));
            for _ in 0..20 {
                if matches!(self.process.try_wait(), Ok(Some(_))) {
                    return;
                }
                thread::sleep(Duration::from_millis(100));
            }
        }
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

impl Window {
    fn launch(exe: &Path, profile: &Path, stop: &AtomicBool) -> Result<Self> {
        fs::create_dir_all(profile)?;
        let port_file = profile.join("DevToolsActivePort");
        let previous = fs::read_to_string(&port_file).ok();
        let mut command = profile_command(exe, profile);
        command.args([
            "--remote-debugging-address=127.0.0.1",
            "--remote-debugging-port=0",
            "--autoplay-policy=user-gesture-required",
            "--new-window",
            "about:blank",
        ]);
        let process = command
            .spawn()
            .context("Не удалось открыть отдельное окно YouTube")?;
        let mut window = Self {
            process,
            socket: None,
            seq: 0,
        };
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            ensure!(!stop.load(Ordering::Relaxed), "Вход отменён");
            ensure!(
                window.process.try_wait()?.is_none(),
                "Окно YouTube закрыто или профиль уже используется"
            );
            if let Ok(data) = fs::read_to_string(&port_file) {
                if Some(&data) != previous.as_ref() {
                    if let Some((port, path)) = endpoint(&data) {
                        let address = (Ipv4Addr::LOCALHOST, port).into();
                        if let Ok(stream) =
                            TcpStream::connect_timeout(&address, Duration::from_secs(1))
                        {
                            stream.set_read_timeout(Some(Duration::from_secs(5)))?;
                            stream.set_write_timeout(Some(Duration::from_secs(5)))?;
                            let (ws, _) = tungstenite::client(
                                format!("ws://127.0.0.1:{port}{path}"),
                                stream,
                            )?;
                            window.socket = Some(ws);
                            return Ok(window);
                        }
                    }
                }
            }
            thread::sleep(Duration::from_millis(100));
        }
        bail!("Браузер не открыл окно авторизации за 30 секунд")
    }

    fn call(&mut self, session: Option<&str>, method: &str, params: Value) -> Result<Value> {
        self.seq += 1;
        let mut cmd = json!({"id":self.seq,"method":method,"params":params});
        if let Some(session) = session {
            cmd["sessionId"] = json!(session);
        }
        let ws = self.socket.as_mut().context("Окно входа закрыто")?;
        ws.send(Message::text(cmd.to_string()))?;
        loop {
            let msg = ws.read().context("Окно входа закрыто или не отвечает")?;
            if let Message::Text(text) = msg {
                let mut response: Value = serde_json::from_str(&text)?;
                if response["id"] == self.seq {
                    ensure!(
                        response.get("error").is_none(),
                        "Браузер не выполнил команду {method}"
                    );
                    return Ok(response["result"].take());
                }
            }
        }
    }

    fn page(&mut self) -> Result<String> {
        let deadline = Instant::now() + Duration::from_secs(12);
        let target = loop {
            let targets = self.call(None, "Target.getTargets", json!({}))?;
            if let Some(id) = targets["targetInfos"]
                .as_array()
                .and_then(|items| {
                    items
                        .iter()
                        .find(|t| t["type"] == "page" && t["url"] == "about:blank")
                })
                .and_then(|t| t["targetId"].as_str())
            {
                break id.to_owned();
            }
            ensure!(
                Instant::now() < deadline,
                "Не найдена новая вкладка авторизации"
            );
            thread::sleep(Duration::from_millis(100));
        };
        let attached = self.call(
            None,
            "Target.attachToTarget",
            json!({"targetId":target,"flatten":true}),
        )?;
        Ok(attached["sessionId"]
            .as_str()
            .context("Нет связи с вкладкой YouTube")?
            .to_owned())
    }

    fn player(&mut self, id: &str, stop: &AtomicBool) -> Result<Option<Value>> {
        let session = self.page()?;
        let watch = format!("https://www.youtube.com/watch?v={id}");
        self.call(Some(&session), "Page.navigate", json!({"url":watch}))?;
        let deadline = Instant::now() + Duration::from_secs(45);
        while Instant::now() < deadline {
            ensure!(!stop.load(Ordering::Relaxed), "Вход отменён");
            thread::sleep(Duration::from_millis(400));
            let tab = self.call(Some(&session), "Target.getTargetInfo", json!({}))?;
            let current = tab["targetInfo"]["url"].as_str().unwrap_or_default();
            if current.starts_with("https://accounts.google.com/") {
                return Ok(None);
            }
            if !current.starts_with("https://www.youtube.com/watch?") {
                continue;
            }
            let mut answer = self.call(
                Some(&session),
                "Runtime.evaluate",
                json!({"expression":PLAYER,"returnByValue":true}),
            )?;
            let value = &mut answer["result"]["value"];
            if value["ready"] == true
                && value["loggedIn"] == true
                && value["videoDetails"]["videoId"] == id
            {
                return Ok(Some(value.take()));
            }
            if value["loggedIn"] == false {
                return Ok(None);
            }
            if value["blocked"] == true {
                bail!("После входа YouTube не предоставил доступ к ролику")
            }
        }
        bail!("YouTube не загрузил данные ролика за 45 секунд")
    }
}

// Google handles credentials inside the browser. Only playback fields leave the watch page.
const PLAYER: &str = r#"(() => {
    if (location.origin !== 'https://www.youtube.com' || location.pathname !== '/watch') return null;
    const p = window.ytInitialPlayerResponse;
    if (!p || !p.playabilityStatus) return null;
    const loggedIn = window.ytcfg?.get('LOGGED_IN') === true;
    if (p.playabilityStatus.status !== 'OK')
        return {blocked: true, loggedIn};
    if (!p.streamingData || !p.videoDetails) return null;
    const js = window.ytcfg?.get('PLAYER_JS_URL') || [...document.scripts].find(s=>s.src.includes('/s/player/') && s.src.includes('/base.js'))?.src;
    return {ready:true, loggedIn, videoDetails:{videoId:p.videoDetails.videoId},
        streamingData:{adaptiveFormats:p.streamingData.adaptiveFormats, formats:p.streamingData.formats},
        player:js ? new URL(js,location.origin).href : null};
})()"#;

fn endpoint(data: &str) -> Option<(u16, &str)> {
    let mut lines = data.lines();
    let port = lines.next()?.parse().ok()?;
    let path = lines.next()?;
    let id = path.strip_prefix("/devtools/browser/")?;
    (port != 0 && !id.is_empty() && id.bytes().all(|c| c.is_ascii_hexdigit() || c == b'-'))
        .then_some((port, path))
}

pub(super) fn audio(url: &str, network: &dyn Fetcher, stop: &AtomicBool) -> Result<Format> {
    let id = ids::extract_id(url).context("Для входа нужна ссылка на отдельное видео YouTube")?;
    ensure!(
        ids::video_id_prefix(&id).as_ref() == Some(&id),
        "Некорректный идентификатор видео"
    );
    let exe = browser()?;
    let profile = dirs::data_local_dir()
        .context("Не найден каталог пользователя")?
        .join("speech-desktop")
        .join(profile_name(&exe));
    let marker = profile.join("speech-login-complete");
    if marker.is_file() {
        let existing = Window::launch(&exe, &profile, stop)?.player(&id, stop)?;
        if let Some(body) = existing {
            return select(body, network);
        }
    }
    sign_in(&exe, &profile, stop)?;
    ensure!(!stop.load(Ordering::Relaxed), "Вход отменён");
    let body = Window::launch(&exe, &profile, stop)?.player(&id, stop)?
        .context("Вход в YouTube не подтверждён. Войдите в отдельном окне и закройте его после появления значка аккаунта.")?;
    fs::write(marker, b"")?;
    select(body, network)
}

fn select(body: Value, network: &dyn Fetcher) -> Result<Format> {
    let responses = [formats::ClientResponse {
        client: "web",
        body,
    }];
    let needs = formats::collect_challenges(&responses);
    let solved = if needs.is_empty() {
        formats::Solved::default()
    } else {
        let player = responses[0].body["player"]
            .as_str()
            .context("YouTube не вернул адрес плеера")?;
        ensure!(
            player.starts_with("https://www.youtube.com/s/player/"),
            "Неизвестный адрес плеера YouTube"
        );
        challenges::solve(
            network,
            &challenges::Cache::disabled(),
            player,
            None,
            &needs,
        )
    };
    let all = formats::build_formats(&responses, &solved, None);
    let fmt = all
        .iter()
        .rev()
        .find(|f| f.has_audio() && !f.has_video())
        .or_else(|| all.iter().rev().find(|f| f.has_audio()))
        .context("В браузере YouTube не предоставил доступную дорожку")?;
    let media = url::Url::parse(&fmt.url)?;
    ensure!(
        media.scheme() == "https"
            && media
                .host_str()
                .is_some_and(|h| h.ends_with(".googlevideo.com")),
        "Неизвестный адрес аудиодорожки YouTube"
    );
    Ok(fmt.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "opens a Chromium window with an empty temporary profile"]
    fn isolated_window_connects_and_reopens() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for _ in 0..2 {
            let mut window = Window::launch(&browser()?, dir.path(), &AtomicBool::new(false))?;
            let page = window.page()?;
            let result = window.call(
                Some(&page),
                "Runtime.evaluate",
                json!({"expression":PLAYER, "returnByValue":true}),
            )?;
            assert_eq!(result["result"]["subtype"], "null");
        }
        Ok(())
    }
    #[test]
    fn login_uses_a_separate_profile_without_debugging() {
        let cmd = login_command(Path::new("chrome"), Path::new("app profile"));
        let args: Vec<_> = cmd.get_args().map(|arg| arg.to_string_lossy()).collect();
        assert!(args.iter().any(|a| a == "--user-data-dir=app profile"));
        assert!(args
            .iter()
            .any(|a| a.starts_with("https://www.youtube.com/signin")));
        assert!(!args
            .iter()
            .any(|a| a.contains("debugging") || a.contains("automation")));
    }
    #[test]
    #[ignore = "opens a signed-out temporary Chromium profile"]
    fn signed_out_player_requests_manual_login() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let stop = AtomicBool::new(false);
        let mut window = Window::launch(&browser()?, dir.path(), &stop)?;
        assert!(window.player("jNQXAC9IVRw", &stop)?.is_none());
        Ok(())
    }
    #[test]
    fn endpoint_is_local_and_scoped() {
        assert_eq!(
            endpoint("1234\r\n/devtools/browser/abcd-0123"),
            Some((1234, "/devtools/browser/abcd-0123"))
        );
        for invalid in [
            "0\n/devtools/browser/abc",
            "80\n//example.com",
            "80\n/devtools/browser/abc?x",
        ] {
            assert!(endpoint(invalid).is_none());
        }
    }
    #[test]
    fn selects_browser_audio_without_network() -> Result<()> {
        let network = telluride::http::UreqFetcher::new(false);
        let body = json!({"streamingData":{"adaptiveFormats":[{"itag":140,"url":"https://test.googlevideo.com/a","mimeType":"audio/mp4; codecs=\"mp4a.40.2\"","bitrate":128000,"audioSampleRate":"44100"}]}});
        assert_eq!(
            select(body, &network)?.url,
            "https://test.googlevideo.com/a"
        );
        Ok(())
    }
}
