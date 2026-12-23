//! HTTP/1.1 server runtime: accept loop, graceful drain, SIGINT/SIGTERM hooks.

use crate::api;
use crate::http::{read_request, write_error};
use crate::{AppState, AudioTranscriptionBackend, InferenceBackend};
use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

static SIGNAL_SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn shutdown_signal_handler(_sig: libc::c_int) {
    SIGNAL_SHUTDOWN.store(true, Ordering::SeqCst);
}

/// Install SIGINT/SIGTERM handlers that request graceful shutdown (stop
/// accepting, finish active/queued requests, then exit).
pub fn install_signal_handlers() -> io::Result<()> {
    let handler: extern "C" fn(libc::c_int) = shutdown_signal_handler;
    let raw = handler as usize as libc::sighandler_t;
    unsafe {
        if libc::signal(libc::SIGINT, raw) == libc::SIG_ERR {
            return Err(io::Error::last_os_error());
        }
        if libc::signal(libc::SIGTERM, raw) == libc::SIG_ERR {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// True once SIGINT/SIGTERM was received through the installed handler.
pub fn shutdown_requested_by_signal() -> bool {
    SIGNAL_SHUTDOWN.load(Ordering::SeqCst)
}

struct DrainState {
    active: usize,
    finished: bool,
}

struct Shared {
    app: Arc<AppState>,
    shutdown: AtomicBool,
    drain: Mutex<DrainState>,
    cv: Condvar,
    drain_timeout: Duration,
}

/// Running server handle; dropping it shuts down and joins the accept thread
/// (after draining active connections up to the drain timeout).
pub struct ServerHandle {
    addr: SocketAddr,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl ServerHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Request shutdown: stop accepting new connections; active requests drain.
    pub fn shutdown(&self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.cv.notify_all();
    }

    /// Wait until the accept thread has drained active requests and exited.
    /// Does not itself request shutdown (use with signal handlers or call
    /// `shutdown()` first). Returns false on timeout.
    pub fn wait_finished(&mut self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut g = self
            .shared
            .drain
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            if g.finished {
                break;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return false;
            }
            let (ng, _) = self
                .shared
                .cv
                .wait_timeout(g, rem)
                .unwrap_or_else(|e| e.into_inner());
            g = ng;
        }
        drop(g);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        true
    }

    /// Request shutdown and wait for active requests to drain.
    pub fn shutdown_and_wait(&mut self, timeout: Duration) -> bool {
        self.shutdown();
        self.wait_finished(timeout)
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.shutdown();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Bind `addr` and spawn the server accept loop.
pub fn serve(
    backend: Arc<dyn InferenceBackend + Send + Sync>,
    addr: impl ToSocketAddrs,
) -> io::Result<ServerHandle> {
    let listener = TcpListener::bind(addr)?;
    serve_listener(listener, backend, Duration::from_secs(30))
}

/// Serve on an already-bound listener with a custom graceful drain timeout.
pub fn serve_listener(
    listener: TcpListener,
    backend: Arc<dyn InferenceBackend + Send + Sync>,
    drain_timeout: Duration,
) -> io::Result<ServerHandle> {
    listener.set_nonblocking(true)?;
    let addr = listener.local_addr()?;
    let shared = Arc::new(Shared {
        app: Arc::new(AppState::new(backend)),
        shutdown: AtomicBool::new(false),
        drain: Mutex::new(DrainState {
            active: 0,
            finished: false,
        }),
        cv: Condvar::new(),
        drain_timeout,
    });
    let shared2 = shared.clone();
    let thread = std::thread::Builder::new()
        .name("nemochonk-http".into())
        .spawn(move || accept_loop(listener, shared2))
        .map_err(io::Error::other)?;
    Ok(ServerHandle {
        addr,
        shared,
        thread: Some(thread),
    })
}

/// Bind `addr` and serve an OpenAI-compatible audio transcription endpoint (`POST /v1/audio/transcriptions`).
pub fn serve_audio(
    backend: Arc<dyn AudioTranscriptionBackend + Send + Sync>,
    addr: impl ToSocketAddrs,
) -> io::Result<ServerHandle> {
    let listener = TcpListener::bind(addr)?;
    serve_audio_listener(listener, backend, Duration::from_secs(30))
}

/// Serve audio transcription on an already-bound listener with a custom graceful drain timeout.
pub fn serve_audio_listener(
    listener: TcpListener,
    backend: Arc<dyn AudioTranscriptionBackend + Send + Sync>,
    drain_timeout: Duration,
) -> io::Result<ServerHandle> {
    listener.set_nonblocking(true)?;
    let addr = listener.local_addr()?;
    let shared = Arc::new(Shared {
        app: Arc::new(AppState::new_audio(backend)),
        shutdown: AtomicBool::new(false),
        drain: Mutex::new(DrainState {
            active: 0,
            finished: false,
        }),
        cv: Condvar::new(),
        drain_timeout,
    });
    let shared2 = shared.clone();
    let thread = std::thread::Builder::new()
        .name("nemochonk-http-audio".into())
        .spawn(move || accept_loop(listener, shared2))
        .map_err(io::Error::other)?;
    Ok(ServerHandle {
        addr,
        shared,
        thread: Some(thread),
    })
}

fn accept_loop(listener: TcpListener, shared: Arc<Shared>) {
    loop {
        if shared.shutdown.load(Ordering::SeqCst) || shutdown_requested_by_signal() {
            break;
        }
        match listener.accept() {
            Ok((stream, _peer)) => {
                if shared.shutdown.load(Ordering::SeqCst) || shutdown_requested_by_signal() {
                    shared.shutdown.store(true, Ordering::SeqCst);
                    drop(stream);
                    break;
                }
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));
                {
                    let mut g = shared.drain.lock().unwrap_or_else(|e| e.into_inner());
                    g.active += 1;
                }
                let s2 = shared.clone();
                let spawn_res = std::thread::Builder::new()
                    .name("nemochonk-conn".into())
                    .spawn(move || {
                        let app = s2.app.clone();
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            serve_connection(&app, stream);
                        }));
                        let mut g = s2.drain.lock().unwrap_or_else(|e| e.into_inner());
                        g.active -= 1;
                        if g.active == 0 {
                            s2.cv.notify_all();
                        }
                    });
                if spawn_res.is_err() {
                    let mut g = shared.drain.lock().unwrap_or_else(|e| e.into_inner());
                    g.active -= 1;
                    if g.active == 0 {
                        shared.cv.notify_all();
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                let mut fd = libc::pollfd {
                    fd: listener.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                };
                // Wake immediately on connections; bound shutdown-flag latency.
                let rc = unsafe { libc::poll(&mut fd, 1, 1) };
                if rc < 0 && io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                    break;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
    if shutdown_requested_by_signal() {
        shared.shutdown.store(true, Ordering::SeqCst);
    }
    // Graceful drain: let already-accepted requests finish and flush.
    let deadline = Instant::now() + shared.drain_timeout;
    let mut g = shared.drain.lock().unwrap_or_else(|e| e.into_inner());
    while g.active > 0 {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let (ng, _) = shared
            .cv
            .wait_timeout(g, remaining)
            .unwrap_or_else(|e| e.into_inner());
        g = ng;
    }
    g.finished = true;
    shared.cv.notify_all();
}

fn serve_connection(app: &AppState, mut stream: TcpStream) {
    match read_request(&mut stream) {
        Ok(Some(req)) => {
            let _ = api::handle_request(app, stream, req);
        }
        Ok(None) => {}
        Err(e) => {
            let _ = write_error(
                &mut stream,
                e.status(),
                e.message(),
                "invalid_request_error",
                None,
            );
        }
    }
}
