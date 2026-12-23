//! Minimal pure-std HTTP/1.1 server-side parsing and response writers.

use serde_json::Value;
use std::io::{self, Read, Write};
use std::net::TcpStream;

pub(crate) const MAX_HEADER_BYTES: usize = 128 * 1024;
pub(crate) const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug)]
pub(crate) enum HttpError {
    BadRequest(String),
    TooLarge(String),
    Io(io::Error),
}

impl From<io::Error> for HttpError {
    fn from(e: io::Error) -> Self {
        HttpError::Io(e)
    }
}

impl HttpError {
    pub(crate) fn status(&self) -> u16 {
        match self {
            HttpError::BadRequest(_) => 400,
            HttpError::TooLarge(_) => 413,
            HttpError::Io(_) => 400,
        }
    }
    pub(crate) fn message(&self) -> String {
        match self {
            HttpError::BadRequest(m) | HttpError::TooLarge(m) => m.clone(),
            HttpError::Io(e) => format!("I/O error: {e}"),
        }
    }
}

#[derive(Debug)]
pub(crate) struct HttpRequest {
    pub method: String,
    pub path: String,
    pub content_type: Option<String>,
    pub body: Vec<u8>,
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|w| w == needle)
}

fn read_more(stream: &mut TcpStream, buf: &mut Vec<u8>, tmp: &mut [u8]) -> io::Result<usize> {
    let n = stream.read(tmp)?;
    if n > 0 {
        buf.extend_from_slice(&tmp[..n]);
    }
    Ok(n)
}

/// Read one HTTP/1.1 request. Returns Ok(None) on clean EOF before any bytes.
pub(crate) fn read_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, HttpError> {
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut tmp = [0u8; 8192];
    let head_end = loop {
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(HttpError::TooLarge("request headers too large".into()));
        }
        let n = read_more(stream, &mut buf, &mut tmp)?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(HttpError::BadRequest("incomplete request headers".into()));
        }
    };
    let head = std::str::from_utf8(&buf[..head_end - 4])
        .map_err(|_| HttpError::BadRequest("request headers are not valid UTF-8".into()))?;
    let mut lines = head.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| HttpError::BadRequest("missing request line".into()))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpError::BadRequest("missing method".into()))?
        .to_ascii_uppercase();
    let target = parts
        .next()
        .ok_or_else(|| HttpError::BadRequest("missing request target".into()))?;
    let version = parts
        .next()
        .ok_or_else(|| HttpError::BadRequest("missing HTTP version".into()))?;
    if !version.starts_with("HTTP/1.") {
        return Err(HttpError::BadRequest(format!(
            "unsupported HTTP version {version}"
        )));
    }
    let target = if let Some(rest) = target.strip_prefix("http://") {
        match rest.find('/') {
            Some(i) => &rest[i..],
            None => "/",
        }
    } else {
        target
    };
    let path = target.split('?').next().unwrap_or("/").to_string();
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(HttpError::BadRequest(format!("malformed header line: {line}")));
        };
        headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
    }
    let get_header = |name: &str| -> Option<&str> {
        headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    };
    let expect_continue = get_header("expect")
        .map(|v| v.eq_ignore_ascii_case("100-continue"))
        .unwrap_or(false);
    if expect_continue {
        stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        stream.flush()?;
    }
    let chunked = get_header("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().split(',').any(|p| p.trim() == "chunked"))
        .unwrap_or(false);
    let body = if chunked {
        let mut data: Vec<u8> = buf[head_end..].to_vec();
        let mut body = Vec::new();
        loop {
            // Ensure a complete size line.
            let line_end = loop {
                if let Some(pos) = find_subslice(&data, b"\r\n") {
                    break pos;
                }
                if data.len() > 4096 {
                    return Err(HttpError::BadRequest("chunk size line too long".into()));
                }
                let n = read_more(stream, &mut data, &mut tmp)?;
                if n == 0 {
                    return Err(HttpError::BadRequest("truncated chunked body".into()));
                }
            };
            let line = std::str::from_utf8(&data[..line_end])
                .map_err(|_| HttpError::BadRequest("invalid chunk size line".into()))?;
            let size_hex = line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size_hex, 16)
                .map_err(|_| HttpError::BadRequest("invalid chunk size".into()))?;
            data.drain(..line_end + 2);
            if size == 0 {
                // Consume optional trailer ending in CRLF.
                loop {
                    if let Some(pos) = find_subslice(&data, b"\r\n") {
                        data.drain(..pos + 2);
                        break;
                    }
                    let n = read_more(stream, &mut data, &mut tmp)?;
                    if n == 0 {
                        break;
                    }
                }
                break;
            }
            if body.len() + size > MAX_BODY_BYTES {
                return Err(HttpError::TooLarge("request body too large".into()));
            }
            while data.len() < size + 2 {
                let n = read_more(stream, &mut data, &mut tmp)?;
                if n == 0 {
                    return Err(HttpError::BadRequest("truncated chunk data".into()));
                }
            }
            body.extend_from_slice(&data[..size]);
            data.drain(..size + 2);
        }
        body
    } else {
        let content_length = match get_header("content-length") {
            Some(v) => v
                .parse::<usize>()
                .map_err(|_| HttpError::BadRequest("invalid Content-Length".into()))?,
            None => 0,
        };
        if content_length > MAX_BODY_BYTES {
            return Err(HttpError::TooLarge("request body too large".into()));
        }
        let needed = head_end + content_length;
        while buf.len() < needed {
            let n = read_more(stream, &mut buf, &mut tmp)?;
            if n == 0 {
                return Err(HttpError::BadRequest("truncated request body".into()));
            }
        }
        buf[head_end..needed].to_vec()
    };
    let content_type = get_header("content-type").map(|s| s.to_string());
    let _ = headers;
    Ok(Some(HttpRequest { method, path, content_type, body }))
}

pub(crate) fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        _ => "Error",
    }
}

pub(crate) fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        status_reason(status),
        content_type,
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

pub(crate) fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    body: &Value,
) -> io::Result<()> {
    let bytes = serde_json::to_vec(body).expect("json serialization");
    write_http_response(stream, status, "application/json", &bytes)
}

pub(crate) fn error_body(
    message: impl Into<String>,
    err_type: &str,
    code: Option<&str>,
) -> Value {
    serde_json::json!({
        "error": {
            "message": message.into(),
            "type": err_type,
            "param": null,
            "code": code,
        }
    })
}

pub(crate) fn write_error(
    stream: &mut TcpStream,
    status: u16,
    message: impl Into<String>,
    err_type: &str,
    code: Option<&str>,
) -> io::Result<()> {
    write_json_response(stream, status, &error_body(message, err_type, code))
}

pub(crate) fn anthropic_error_body(err_type: &str, message: impl Into<String>) -> Value {
    serde_json::json!({
        "type": "error",
        "error": {
            "type": err_type,
            "message": message.into(),
        }
    })
}

pub(crate) fn write_anthropic_error(
    stream: &mut TcpStream,
    status: u16,
    err_type: &str,
    message: impl Into<String>,
) -> io::Result<()> {
    write_json_response(stream, status, &anthropic_error_body(err_type, message))
}

/// Chunked SSE writer + lazy start + standalone error fallback before start.
pub(crate) struct SseWriter {
    stream: TcpStream,
    started: bool,
    frame: Vec<u8>,
}

impl SseWriter {
    pub(crate) fn new(stream: TcpStream) -> Self {
        SseWriter {
            stream,
            started: false,
            frame: Vec::with_capacity(512),
        }
    }

    pub(crate) fn start(&mut self) -> io::Result<()> {
        if !self.started {
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\nTransfer-Encoding: chunked\r\n\r\n";
            self.stream.write_all(head.as_bytes())?;
            self.stream.flush()?;
            self.started = true;
        }
        Ok(())
    }

    pub(crate) fn send_data(&mut self, value: &Value) -> io::Result<()> {
        self.start()?;
        // Reserve space for a hexadecimal size and CRLF. Backfill the size
        // after serialization so neither JSON nor the body needs copying.
        const HEX: usize = 2 * std::mem::size_of::<usize>();
        let buf = &mut self.frame;
        buf.clear();
        buf.resize(HEX, 0);
        buf.extend_from_slice(b"\r\ndata: ");
        serde_json::to_writer(&mut *buf, value)?;
        buf.extend_from_slice(b"\n\n\r\n");
        let mut size = buf.len() - HEX - 4;
        let mut start = HEX;
        while size > 0 {
            start -= 1;
            buf[start] = b"0123456789abcdef"[size & 15];
            size >>= 4;
        }
        self.stream.write_all(&buf[start..])
    }

    pub(crate) fn send_event(&mut self, event: &str, value: &Value) -> io::Result<()> {
        self.start()?;
        const HEX: usize = 2 * std::mem::size_of::<usize>();
        let buf = &mut self.frame;
        buf.clear();
        buf.resize(HEX, 0);
        buf.extend_from_slice(b"\r\nevent: ");
        buf.extend_from_slice(event.as_bytes());
        buf.extend_from_slice(b"\ndata: ");
        serde_json::to_writer(&mut *buf, value)?;
        buf.extend_from_slice(b"\n\n\r\n");
        let mut size = buf.len() - HEX - 4;
        let mut start = HEX;
        while size > 0 {
            start -= 1;
            buf[start] = b"0123456789abcdef"[size & 15];
            size >>= 4;
        }
        self.stream.write_all(&buf[start..])
    }

    pub(crate) fn write_unstarted_anthropic_error(
        &mut self,
        status: u16,
        err_type: &str,
        message: impl Into<String>,
    ) -> io::Result<()> {
        if self.started {
            let payload = anthropic_error_body(err_type, message);
            let _ = self.send_event("error", &payload);
            let _ = self.finish();
            Ok(())
        } else {
            write_anthropic_error(&mut self.stream, status, err_type, message)
        }
    }

    pub(crate) fn send_done(&mut self) -> io::Result<()> {
        self.start()?;
        self.stream.write_all(b"e\r\ndata: [DONE]\n\n\r\n")
    }

    pub(crate) fn finish(&mut self) -> io::Result<()> {
        self.stream.write_all(b"0\r\n\r\n")?;
        self.stream.flush()
    }

    /// If streaming has not started, write a normal JSON error response.
    pub(crate) fn write_unstarted_error(
        &mut self,
        status: u16,
        message: impl Into<String>,
        err_type: &str,
        code: Option<&str>,
    ) -> io::Result<()> {
        if self.started {
            let payload = error_body(message, err_type, code);
            let _ = self.send_data(&payload);
            let _ = self.send_done();
            let _ = self.finish();
            Ok(())
        } else {
            write_error(&mut self.stream, status, message, err_type, code)
        }
    }
}
