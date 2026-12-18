use anyhow::{bail, ensure, Context, Result};
use std::{
    io::{self, Read},
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use telluride::{
    download::{dash, fragments, hls, progress::Reporter, select, transfer},
    http::{Fetcher, Request, Response, Stream, UreqFetcher},
};
/// Проверяет, что строка содержит HTTP(S)-адрес с именем хоста.
pub fn is_video_url(input: &str) -> bool {
    let input = input.trim();
    let Some((scheme, _)) = input.split_once("://") else {
        return false;
    };
    (scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("http"))
        && !input.chars().any(char::is_whitespace)
        && url::Url::parse(input).is_ok_and(|url| url.host_str().is_some())
}

/// Проверяет, что адрес относится к HTTPS-ссылкам YouTube.
pub fn is_youtube(input: &str) -> bool {
    url::Url::parse(input.trim())
        .ok()
        .is_some_and(|url| url.scheme() == "https" && url.host_str().is_some_and(is_youtube_host))
}

fn is_youtube_host(host: &str) -> bool {
    host == "youtube.com" || host.ends_with(".youtube.com") || host == "youtu.be"
}

pub(crate) struct YoutubeCookie<'a> {
    domain: &'a str,
    subdomains: bool,
    path: &'a str,
    expires: u64,
    name: &'a str,
    value: &'a str,
}

pub(crate) fn parse_youtube_cookie(line: &str) -> Option<YoutubeCookie<'_>> {
    let line = line.strip_prefix("#HttpOnly_").unwrap_or(line);
    let mut fields = line.splitn(7, '\t');
    let domain = fields.next()?.trim_start_matches('.');
    let subdomains = fields.next()?;
    let path = fields.next()?;
    let secure = fields.next()?;
    let expires = fields.next()?.parse().ok()?;
    let name = fields.next()?;
    let value = fields.next()?;
    (is_youtube_host(domain)
        && !domain.starts_with('#')
        && matches!(subdomains, "TRUE" | "FALSE")
        && matches!(secure, "TRUE" | "FALSE")
        && path.starts_with('/')
        && !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_graphic() && b != b';' && b != b'=')
        && !value.bytes().any(|b| b.is_ascii_control() || b == b';'))
    .then_some(YoutubeCookie {
        domain,
        subdomains: subdomains == "TRUE",
        path,
        expires,
        name,
        value,
    })
}

// Keep credentials scoped even when an extractor follows a page to another site.
fn cookie_header(file: &str, target: &str, now: u64) -> String {
    if !is_youtube(target) {
        return String::new();
    }
    let Ok(url) = url::Url::parse(target) else {
        return String::new();
    };
    let host = url.host_str().unwrap_or_default();
    file.lines()
        .filter_map(|line| {
            let YoutubeCookie {
                domain,
                subdomains,
                path,
                expires,
                name,
                value,
            } = parse_youtube_cookie(line)?;
            let scope = host == domain
                || (subdomains && host.strip_suffix(domain).is_some_and(|p| p.ends_with('.')));
            let path_matches = url.path() == path
                || url
                    .path()
                    .strip_prefix(path)
                    .is_some_and(|p| path.ends_with('/') || p.starts_with('/'));
            (scope && path_matches && (expires == 0 || expires > now))
                .then(|| format!("{name}={value}"))
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Этап получения аудио по ссылке.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DownloadProgress {
    Preparing,
    Login,
    /// Доля от 0 до 1. Для неизвестного размера передаётся None.
    Downloading(Option<f32>),
    Decoding,
}

enum Event {
    Progress(DownloadProgress),
    Finished(Result<tempfile::TempDir>),
}

// Telluride's Reporter flushes each line, including when its writes are split.
struct ProgressWriter<'a> {
    line: Vec<u8>,
    sender: &'a mpsc::Sender<Event>,
}

impl io::Write for ProgressWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.line.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Ok(text) = std::str::from_utf8(&self.line) {
            for line in text.lines() {
                let Some(token) = line
                    .strip_prefix("[download] ")
                    .and_then(|rest| rest.split_whitespace().next())
                else {
                    continue;
                };
                let Some(percent) = token
                    .strip_suffix('%')
                    .and_then(|n| n.parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                else {
                    continue;
                };
                let fraction = (percent / 100.0).clamp(0.0, 1.0);
                let _ = self
                    .sender
                    .send(Event::Progress(DownloadProgress::Downloading(Some(
                        fraction,
                    ))));
            }
        }
        self.line.clear();
        Ok(())
    }
}

struct Network {
    sender: mpsc::Sender<Event>,
    client: UreqFetcher,
    cookies: Option<String>,
    stopped: Arc<AtomicBool>,
}

impl Network {
    fn request(&self, req: &Request) -> telluride::Result<Request> {
        if self.stopped.load(Ordering::Relaxed) {
            return Err(telluride::Error::Download("Загрузка остановлена".into()));
        }
        let mut req = req.clone();
        if let Some(file) = &self.cookies {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let cookies = cookie_header(file, &req.url, now);
            if !cookies.is_empty() {
                req = req.header("Cookie", &cookies);
            }
        }
        Ok(req)
    }
}

struct StreamBody {
    inner: Box<dyn Read + Send>,
    stopped: Arc<AtomicBool>,
}
impl Read for StreamBody {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        if self.stopped.load(Ordering::Relaxed) {
            return Err(io::Error::other("Загрузка остановлена"));
        }
        self.inner.read(bytes)
    }
}

impl Fetcher for Network {
    fn fetch(&self, req: &Request) -> telluride::Result<Response> {
        self.client.fetch(&self.request(req)?)
    }
    fn open(&self, req: &Request) -> telluride::Result<Stream> {
        let mut stream = self.client.open(&self.request(req)?)?;
        stream.reader = Box::new(StreamBody {
            inner: stream.reader,
            stopped: self.stopped.clone(),
        });
        Ok(stream)
    }
}

fn needs_login(url: &str, reason: &str) -> bool {
    let reason = reason.to_lowercase();
    is_youtube(url)
        && [
            "http error 403",
            "http 403",
            "sign in",
            "login_required",
            "this video is unavailable",
            "войдите в аккаунт",
        ]
        .iter()
        .any(|pattern| reason.contains(pattern))
}

fn download(url: &str, network: &Network, dest: &Path) -> Result<()> {
    let ctx = telluride::extractor::Context {
        fetcher: network,
        max_entries: 1,
    };
    let first = (|| -> Result<()> {
        let info = telluride::app::extract_video(&ctx, url)?;
        let fmt = select::choose_audio(&info)
            .filter(|f| f.has_audio())
            .context("В публикации нет доступной аудиодорожки")?;
        download_format(network, dest, fmt, info.http_headers)
    })();
    retry_with_login(
        url,
        first,
        &network.stopped,
        network.cookies.is_some(),
        || {
            let _ = network
                .sender
                .send(Event::Progress(DownloadProgress::Login));
            let fmt = crate::youtube_login::audio(url, network, &network.stopped)?;
            // The browser can select a different codec. Never resume the previous .part file.
            let fresh = dest.with_extension("browser");
            download_format(
                network,
                &fresh,
                fmt,
                telluride::extractor::youtube::default_headers(),
            )?;
            std::fs::rename(fresh, dest)?;
            Ok(())
        },
    )
}

fn retry_with_login(
    url: &str,
    first: Result<()>,
    stopped: &AtomicBool,
    using_cookies: bool,
    retry: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let Err(error) = first else {
        return Ok(());
    };
    if !needs_login(url, &error.to_string()) {
        return Err(error);
    }
    ensure!(!stopped.load(Ordering::Relaxed), "Загрузка отменена");
    if using_cookies {
        return Err(error.context("YouTube отклонил загрузку с cookies. Обновите файл или уберите его в настройках для входа через браузер"));
    }
    match retry() {
        Err(e) if needs_login(url, &e.to_string()) => {
            Err(e.context("YouTube отклонил повторную загрузку аудио через браузер. Проверьте доступ к ролику в отдельном профиле"))
        }
        result => result,
    }
}

fn download_format(
    network: &Network,
    dest: &Path,
    fmt: telluride::model::Format,
    headers: std::collections::BTreeMap<String, String>,
) -> Result<()> {
    let headers = transfer::merge_headers(&headers, &fmt.http_headers);
    let config = transfer::TransferConfig {
        retries: 1,
        ..Default::default()
    };
    let _ = network
        .sender
        .send(Event::Progress(DownloadProgress::Downloading(None)));
    let mut sink = ProgressWriter {
        line: Vec::new(),
        sender: &network.sender,
    };
    let mut reporter = Reporter::new(&mut sink, config.progress_interval);
    let jobs = match select::protocol_of(&fmt) {
        select::Protocol::Http => {
            let job = transfer::Job {
                url: &fmt.url,
                headers: &headers,
                chunk_size: fmt.http_chunk_size,
                dest,
            };
            match transfer::download_file(network, &job, &config, &mut reporter) {
                Ok(_) => return Ok(()),
                Err(telluride::Error::Download(msg)) if msg == transfer::PLAYLIST_MESSAGE => {
                    hls::plan(network, &fmt.url, &headers)?
                }
                Err(err) => return Err(err.into()),
            }
        }
        select::Protocol::Hls => hls::plan(network, &fmt.url, &headers)?,
        select::Protocol::Dash => dash::plan(network, &fmt, &headers)?,
        protocol => bail!("Неподдерживаемый протокол аудиодорожки: {protocol:?}"),
    };
    fragments::download_fragments(
        network,
        &jobs,
        &headers,
        dest,
        &config,
        fragments::OnMissing::Fail,
        &mut reporter,
    )?;
    Ok(())
}

/// Загружает одну запись через Telluride и декодирует дорожку через FFmpeg.
/// При запросе входа YouTube открывает отдельный профиль Chromium.
///
/// # Errors
///
/// Возвращает ошибки получения дорожки, декодирования и обработчика PCM.
pub fn video(
    url: &str,
    stop: &AtomicBool,
    consume: impl FnMut(&[f32]) -> Result<()>,
) -> Result<()> {
    video_with_progress(url, stop, consume, |_| {})
}

/// Как [`video`], с уведомлениями о загрузке до начала декодирования.
///
/// # Errors
/// Возвращает ошибки загрузки, декодирования и обработчика PCM.
pub fn video_with_progress(
    url: &str,
    stop: &AtomicBool,
    consume: impl FnMut(&[f32]) -> Result<()>,
    mut progress: impl FnMut(DownloadProgress),
) -> Result<()> {
    ensure!(is_video_url(url), "Нужна HTTP(S)-ссылка на видео");
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    progress(DownloadProgress::Preparing);
    let url = url.trim().to_owned();
    let cookies = if is_youtube(&url) {
        crate::cookie_settings::youtube_cookie_path()?
            .as_deref()
            .map(crate::cookie_settings::read_youtube_cookies)
            .transpose()?
    } else {
        None
    };
    let stopped = Arc::new(AtomicBool::new(false));
    let worker_stop = stopped.clone();
    let (send, recv) = mpsc::channel();
    std::thread::Builder::new()
        .name("telluride".into())
        .spawn(move || {
            let result = (|| -> Result<_> {
                let dir = tempfile::tempdir()?;
                let network = Network {
                    sender: send.clone(),
                    client: UreqFetcher::new(false),
                    stopped: worker_stop,
                    cookies,
                };
                download(&url, &network, &dir.path().join("media"))?;
                Ok(dir)
            })();
            let _ = send.send(Event::Finished(result));
        })?;
    loop {
        if stop.load(Ordering::Relaxed) {
            stopped.store(true, Ordering::Relaxed);
            return Ok(());
        }
        match recv.recv_timeout(Duration::from_millis(100)) {
            Ok(Event::Progress(event)) => progress(event),
            Ok(Event::Finished(result)) => {
                let dir = result?;
                progress(DownloadProgress::Decoding);
                return super::file(&dir.path().join("media"), stop, consume);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                bail!("Загрузчик Telluride завершил работу без результата")
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reports_transfer_percent_and_handles_unknown_size() {
        let (sender, receiver) = mpsc::channel();
        let mut writer = ProgressWriter {
            line: Vec::new(),
            sender: &sender,
        };
        let mut reporter = Reporter::new(&mut writer, Duration::ZERO);
        reporter.line("[download] Destination: media");
        reporter.begin(0);
        reporter.update(50, None, None);
        assert!(receiver.try_recv().is_err());
        reporter.update(100, Some(400), None);
        reporter.finish(400);
        for expected in [0.25, 1.0] {
            let Ok(Event::Progress(value)) = receiver.try_recv() else {
                panic!("missing progress")
            };
            assert_eq!(value, DownloadProgress::Downloading(Some(expected)));
        }
    }
    #[test]
    fn forbidden_during_transfer_retries_once_only_for_youtube() {
        let denied = || {
            Err(anyhow::anyhow!(
                "unable to download video data: HTTP Error 403: Forbidden"
            ))
        };
        let stop = AtomicBool::new(false);
        let url = "https://youtu.be/jNQXAC9IVRw";
        assert!(retry_with_login(url, denied(), &stop, false, || Ok(())).is_ok());
        let err = retry_with_login(url, denied(), &stop, false, denied).unwrap_err();
        assert!(err.to_string().contains("повторную загрузку"));
        let err = retry_with_login(url, denied(), &stop, true, || panic!()).unwrap_err();
        assert!(err.to_string().contains("загрузку с cookies"));
        assert!(
            retry_with_login("https://example.org", denied(), &stop, false, || panic!()).is_err()
        );
        assert!(retry_with_login(url, Ok(()), &stop, true, || panic!()).is_ok());
        stop.store(true, Ordering::Relaxed);
        assert!(retry_with_login(url, denied(), &stop, false, || panic!()).is_err());
    }
    #[test]
    fn login_only_for_youtube_access_errors() {
        assert!(needs_login(
            "https://youtu.be/jNQXAC9IVRw",
            "Sign in to confirm"
        ));
        assert!(!needs_login("https://example.org", "Sign in to confirm"));
        assert!(!needs_login(
            "https://www.youtube.com/watch?v=jNQXAC9IVRw",
            "connection timeout"
        ));
    }
    #[test]
    fn distinguishes_pages_from_files_and_search_terms() {
        assert!(is_video_url(" https://youtu.be/test?t=2 "));
        assert!(is_video_url("http://localhost:8000/media.wav"));
        for input in [
            "video.mp4",
            "file:///tmp/video",
            "--help",
            "https://",
            "http://bad url",
        ] {
            assert!(!is_video_url(input));
        }
    }
    #[test]
    fn restricts_youtube_credentials_to_https_youtube_hosts() {
        assert!(is_youtube("https://www.youtube.com/watch?v=id"));
        assert!(is_youtube("https://youtu.be/id"));
        for other in [
            "http://youtube.com",
            "https://youtube.com.example.org",
            "https://youtube.com@other.org",
        ] {
            assert!(!is_youtube(other));
        }
    }
    #[test]
    fn cookies_respect_domain_path_and_expiry() {
        let file = "#HttpOnly_.youtube.com\tTRUE\t/watch\tTRUE\t0\tsession\tabc\nwww.youtube.com\tFALSE\t/\tTRUE\t123\told\tno";
        assert_eq!(
            cookie_header(file, "https://m.youtube.com/watch?id=1", 124),
            "session=abc"
        );
        for url in [
            "https://youtu.be/watch",
            "https://example.org/watch",
            "https://www.youtube.com/watching",
            "http://www.youtube.com/watch",
        ] {
            assert!(cookie_header(file, url, 124).is_empty());
        }
    }
    #[test]
    #[ignore = "requires a reachable media page in SPEECH_TEST_MEDIA_PAGE and FFmpeg"]
    fn media_page_produces_audio() -> Result<()> {
        let mut samples = 0;
        video(
            &std::env::var("SPEECH_TEST_MEDIA_PAGE")?,
            &AtomicBool::new(false),
            |pcm| {
                samples += pcm.len();
                Ok(())
            },
        )?;
        ensure!(samples > 0, "Декодер вернул пустую дорожку");
        Ok(())
    }
    #[test]
    #[ignore = "serve data/middle.wav over HTTP and set SPEECH_TEST_VIDEO_URL; needs FFmpeg"]
    fn http_audio_matches_local_pcm() -> Result<()> {
        let stop = AtomicBool::new(false);
        let recording =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/middle.wav");
        let mut expected = Vec::new();
        crate::file(&recording, &stop, |pcm| {
            expected.extend_from_slice(pcm);
            Ok(())
        })?;
        let mut actual = Vec::new();
        video(&std::env::var("SPEECH_TEST_VIDEO_URL")?, &stop, |pcm| {
            actual.extend_from_slice(pcm);
            Ok(())
        })?;
        assert!(!expected.is_empty());
        ensure!(
            actual == expected,
            "decoded HTTP audio differs from local file"
        );
        Ok(())
    }
}
