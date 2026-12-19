use super::{error, respond, HTTP_VERSIONS};
use anyhow::Result;
use serde_json::Value;
use std::{
    io::{self, Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const HEADER_LIMIT: usize = 8192;
const BODY_LIMIT: usize = 65536;
const IO_TIMEOUT: Duration = Duration::from_secs(2);

/// A loopback-only MCP server with a cancellable background worker.
pub struct McpServer {
    address: SocketAddr,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<io::Result<()>>>,
}

impl McpServer {
    /// Binds the port and starts accepting MCP requests.
    ///
    /// # Errors
    /// Returns an error if the port cannot be bound or the worker cannot be started.
    pub fn start(
        port: u16,
        transcribe: impl Fn(&str, &AtomicBool) -> Result<String> + Send + 'static,
    ) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?;
        let host = address.to_string();
        let origin = format!("http://{host}");
        let stop = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::clone(&stop);
        let worker = thread::Builder::new()
            .name("mcp-http".into())
            .spawn(move || {
                while !cancelled.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            if let Err(error) =
                                handle(&mut stream, &host, &origin, &cancelled, |file| {
                                    transcribe(file, &cancelled)
                                })
                            {
                                eprintln!("MCP HTTP connection: {error}");
                            }
                        }
                        Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                            thread::park_timeout(Duration::from_millis(30));
                        }
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                        Err(error) => return Err(error),
                    }
                }
                Ok(())
            })?;
        Ok(Self {
            address,
            stop,
            worker: Some(worker),
        })
    }

    /// Returns the URL to configure in an MCP client.
    pub fn endpoint(&self) -> String {
        format!("http://{}/mcp", self.address)
    }

    /// Signals the worker and any running transcription to stop.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = &self.worker {
            worker.thread().unpark();
        }
    }

    /// Returns the worker result once the listener has closed.
    pub fn poll(&mut self) -> Option<io::Result<()>> {
        if !self.worker.as_ref()?.is_finished() {
            return None;
        }
        // The worker is finished, so joining it cannot wait for request processing.
        Some(
            self.worker
                .take()?
                .join()
                .unwrap_or_else(|_| Err(io::Error::other("MCP worker panicked"))),
        )
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn handle(
    stream: &mut TcpStream,
    host: &str,
    origin: &str,
    stop: &AtomicBool,
    transcribe: impl Fn(&str) -> Result<String>,
) -> io::Result<()> {
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    let deadline = Instant::now() + IO_TIMEOUT;
    let mut buffer = [0; HEADER_LIMIT];
    let mut filled = 0;
    let (header_end, length) = loop {
        if filled == buffer.len() {
            return reply(stream, "431 Request Header Fields Too Large", None);
        }
        let read = read_request(stream, &mut buffer[filled..], stop, deadline)?;
        filled += read;
        let mut headers = [httparse::EMPTY_HEADER; 64];
        let mut request = httparse::Request::new(&mut headers);
        let end = match request.parse(&buffer[..filled]) {
            Ok(httparse::Status::Partial) => continue,
            Ok(httparse::Status::Complete(end)) => end,
            Err(_) => return reply(stream, "400 Bad Request", None),
        };
        let values = |name| {
            request
                .headers
                .iter()
                .filter(move |header| header.name.eq_ignore_ascii_case(name))
                .map(|header| header.value)
        };
        if values("Host").ne([host.as_bytes()])
            || values("Origin").any(|value| value != origin.as_bytes())
        {
            return reply(stream, "403 Forbidden", None);
        }
        if request.path != Some("/mcp") {
            return reply(stream, "404 Not Found", None);
        }
        if request.method != Some("POST") {
            return reply(stream, "405 Method Not Allowed", None);
        }
        if values("MCP-Protocol-Version").any(|version| {
            !HTTP_VERSIONS
                .iter()
                .any(|supported| version == supported.as_bytes())
        }) || values("Transfer-Encoding").next().is_some()
        {
            return reply(stream, "400 Bad Request", None);
        }
        if !values("Content-Type").any(|value| {
            value
                .split(|&byte| byte == b';')
                .next()
                .is_some_and(|kind| kind.eq_ignore_ascii_case(b"application/json"))
        }) {
            return reply(stream, "415 Unsupported Media Type", None);
        }
        let mut lengths = values("Content-Length");
        let length = lengths
            .next()
            .and_then(|value| std::str::from_utf8(value).ok())
            .and_then(|value| value.parse::<usize>().ok());
        let Some(length) = length.filter(|_| lengths.next().is_none()) else {
            return reply(stream, "400 Bad Request", None);
        };
        if length > BODY_LIMIT {
            return reply(stream, "413 Content Too Large", None);
        }
        break (end, length);
    };

    let buffered = &buffer[header_end..filled];
    let mut body = Vec::with_capacity(length);
    body.extend_from_slice(&buffered[..buffered.len().min(length)]);
    body.resize(length, 0);
    let mut offset = buffered.len().min(length);
    while offset < length {
        offset += read_request(stream, &mut body[offset..], stop, deadline)?;
    }
    if stop.load(Ordering::Relaxed) {
        return reply(stream, "503 Service Unavailable", None);
    }
    let Ok(message) = serde_json::from_slice::<Value>(&body) else {
        return reply(
            stream,
            "400 Bad Request",
            Some(error(&Value::Null, -32700, "Parse error")),
        );
    };
    // This transport is stateless. Each client can initialize independently.
    let mut initialized = message["method"] != "initialize";
    match respond(&message, &mut initialized, &transcribe) {
        Some(response) => reply(stream, "200 OK", Some(response)),
        None => reply(stream, "202 Accepted", None),
    }
}

fn read_request(
    stream: &mut TcpStream,
    bytes: &mut [u8],
    stop: &AtomicBool,
    deadline: Instant,
) -> io::Result<usize> {
    if stop.load(Ordering::Relaxed) {
        return Err(io::ErrorKind::ConnectionAborted.into());
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(io::ErrorKind::TimedOut.into());
    }
    stream.set_read_timeout(Some(remaining))?;
    match stream.read(bytes)? {
        0 => Err(io::ErrorKind::UnexpectedEof.into()),
        read => Ok(read),
    }
}

fn reply(stream: &mut TcpStream, status: &str, body: Option<Value>) -> io::Result<()> {
    let bytes = body
        .map(|body| serde_json::to_vec(&body))
        .transpose()?
        .unwrap_or_default();
    write!(
        stream,
        "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n",
        bytes.len()
    )?;
    if status.starts_with("405") {
        stream.write_all(b"Allow: POST\r\n")?;
    }
    if !bytes.is_empty() {
        stream.write_all(b"Content-Type: application/json\r\n")?;
    }
    stream.write_all(b"\r\n")?;
    stream.write_all(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_server_handles_requests_and_releases_port_after_stop() {
        let mut server =
            McpServer::start(0, |file, _| Ok(format!("Transcript of {file}"))).unwrap();
        let request = |method: &str, headers: &str, body: &str| {
            let mut socket = TcpStream::connect(server.address).unwrap();
            socket.set_read_timeout(Some(IO_TIMEOUT)).unwrap();
            write!(
                socket,
                "{method} /mcp HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{headers}\r\n{body}",
                server.address,
                body.len()
            ).unwrap();
            let mut response = String::new();
            socket.read_to_string(&mut response).unwrap();
            response
        };
        let response = request(
            "POST",
            "",
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#,
        );
        assert!(response.starts_with("HTTP/1.1 200"));
        assert!(response.contains("2025-11-25"));
        let response = request(
            "POST",
            "",
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        );
        assert!(response.starts_with("HTTP/1.1 202"));
        let response = request(
            "POST",
            "",
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"transcribe","arguments":{"file":"recording.wav"}}}"#,
        );
        assert!(response.contains("Transcript of recording.wav"));
        assert!(request("GET", "", "").starts_with("HTTP/1.1 405"));
        assert!(request("POST", "Origin: https://example.com\r\n", "").starts_with("HTTP/1.1 403"));

        server.stop();
        let deadline = Instant::now() + IO_TIMEOUT;
        loop {
            if let Some(result) = server.poll() {
                result.unwrap();
                break;
            }
            assert!(Instant::now() < deadline, "MCP server did not stop");
            thread::sleep(Duration::from_millis(10));
        }
        TcpListener::bind(server.address).unwrap();
    }
}
