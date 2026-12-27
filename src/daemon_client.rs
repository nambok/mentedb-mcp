//! Finding, starting, replacing and talking to the local daemon.
//!
//! Every local client goes through here, so there is one rule for all of them:
//! one daemon per data directory, a newer client replaces an older daemon, and
//! an older client keeps using a newer one.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::daemon::DaemonInfo;
use crate::state;

/// How long hooks leave a failed start alone before trying again. Long enough
/// that a machine with no network does not start a process on every prompt.
const START_RETRY: Duration = Duration::from_secs(60);

/// How long a daemon may be slow to answer before another is started, in case
/// the port has gone to a program that never answers.
const BUSY_FOR: Duration = Duration::from_secs(10);

/// How long to wait for the daemon.
#[derive(Clone, Copy)]
pub struct Wait {
    /// Longest wait while it loads.
    loading: Duration,
    /// Longest wait while it downloads the model.
    downloading: Duration,
    /// Try again even if the last start failed a moment ago.
    insist: bool,
    /// Start it without the user's language model.
    plain: bool,
}

impl Wait {
    /// For hooks, which run in front of the user.
    pub const fn hook(loading: Duration) -> Self {
        Self {
            loading,
            downloading: Duration::ZERO,
            insist: false,
            plain: false,
        }
    }

    /// For commands and the tool server, where the user is waiting for it.
    pub const fn command() -> Self {
        Self {
            loading: Duration::from_secs(180),
            downloading: Duration::from_secs(1_200),
            insist: true,
            plain: false,
        }
    }

    /// For the check on a temporary database, which has no business with the
    /// user's language model.
    pub const fn check() -> Self {
        Self {
            plain: true,
            ..Self::command()
        }
    }
}

/// Why there is no daemon to talk to yet.
#[derive(Debug)]
pub enum NotReady {
    /// It is on its way; the state says what it is doing.
    Starting(String),
    /// It could not start.
    Failed(String),
}

impl std::fmt::Display for NotReady {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NotReady::Starting(state) => write!(f, "local memory is still starting ({state})"),
            NotReady::Failed(reason) => write!(f, "local memory could not start: {reason}"),
        }
    }
}

impl std::error::Error for NotReady {}

/// What a daemon says about itself.
#[derive(Debug, Clone)]
pub struct Health {
    pub version: String,
    pub ready: bool,
    pub state: String,
}

/// Loopback only, so a proxy from the environment must never see it.
fn http() -> reqwest::Result<reqwest::Client> {
    reqwest::Client::builder()
        .no_proxy()
        .tls_built_in_root_certs(false)
        .build()
}

/// Thin HTTP client for a daemon that is ready.
pub struct LocalDaemonClient {
    info: DaemonInfo,
    http: reqwest::Client,
}

/// What came back from the port in the daemon's file.
enum Answer {
    Daemon(Health),
    /// Someone listens there but is slow to answer.
    Busy,
    Nobody,
}

async fn ask(http: &reqwest::Client, info: &DaemonInfo) -> Answer {
    let fetch = async {
        http.get(format!("http://127.0.0.1:{}/health", info.port))
            .timeout(Duration::from_secs(2))
            .send()
            .await?
            .error_for_status()?
            .json::<serde_json::Value>()
            .await
    };
    let body = match fetch.await {
        Ok(body) => body,
        Err(e) if e.is_timeout() => return Answer::Busy,
        Err(_) => return Answer::Nobody,
    };
    // The port may have gone to another program since the file was written.
    if body["ok"] != true || !body["version"].is_string() {
        return Answer::Nobody;
    }
    if let Some(pid) = body["pid"].as_u64()
        && pid != u64::from(info.pid)
    {
        return Answer::Nobody;
    }
    Answer::Daemon(Health {
        version: body["version"].as_str().unwrap_or_default().to_string(),
        // Older daemons only answered once they were ready.
        ready: body["ready"].as_bool().unwrap_or(true),
        state: body["state"].as_str().unwrap_or("ready").to_string(),
    })
}

async fn health(http: &reqwest::Client, info: &DaemonInfo) -> Option<Health> {
    match ask(http, info).await {
        Answer::Daemon(health) => Some(health),
        Answer::Busy | Answer::Nobody => None,
    }
}

/// The running daemon and what it says, if there is one.
pub async fn running(data_dir: &Path) -> Option<(DaemonInfo, Health)> {
    let info = crate::daemon::read_info(data_dir)?;
    let health = health(&http().ok()?, &info).await?;
    Some((info, health))
}

/// Ask a daemon to write everything out and exit, and wait until it has.
pub async fn stop(data_dir: &Path, info: &DaemonInfo) -> anyhow::Result<()> {
    let http = http()?;
    let post = |path: &str| {
        http.post(format!("http://127.0.0.1:{}{path}", info.port))
            .header("x-mentedb-token", &info.token)
            .json(&serde_json::json!({}))
            .timeout(Duration::from_secs(10))
            .send()
    };
    let asked = post("/v1/shutdown").await;
    if !asked.is_ok_and(|r| r.status().is_success()) {
        // Older daemons cannot be asked. The token proves that the process on
        // this port is the one that wrote the file, and so that the process id
        // next to it is its own.
        let flushed = post("/v1/flush").await?;
        if !flushed.status().is_success() {
            anyhow::bail!(
                "the process on port {} is not this database's daemon",
                info.port
            );
        }
        let pid = info.pid.to_string();
        let status = if cfg!(windows) {
            std::process::Command::new("taskkill")
                .args(["/F", "/PID", &pid])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
        } else {
            std::process::Command::new("kill").arg(&pid).status()
        }?;
        if !status.success() {
            anyhow::bail!("could not stop the daemon (process {pid})");
        }
    }
    // It removes its file once the database is closed. One that was killed
    // leaves the file behind and only stops answering.
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(20) {
        if crate::daemon::read_info(data_dir).is_none_or(|i| i.pid != info.pid) {
            return Ok(());
        }
        if started.elapsed() > Duration::from_secs(5) && health(&http, info).await.is_none() {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    anyhow::bail!("the daemon (process {}) did not stop", info.pid)
}

impl LocalDaemonClient {
    pub async fn connect_or_spawn(data_dir: &Path, wait: Wait) -> Result<Self, NotReady> {
        let http = http().map_err(|e| NotReady::Failed(e.to_string()))?;
        let local = state::local_dir(data_dir);
        let started = Instant::now();
        // Loading begins when the download is over, however long that took.
        let mut loading_since = started;
        let mut child: Option<Arc<AtomicBool>> = None;
        let mut told = false;
        loop {
            let mut doing = "starting".to_string();
            let info = crate::daemon::read_info(data_dir);
            let answer = match &info {
                Some(info) => ask(&http, info).await,
                None => Answer::Nobody,
            };
            if let (Some(info), Answer::Daemon(health)) = (&info, &answer) {
                if crate::version::is_newer(&crate::version::current(), &health.version) {
                    tracing::info!(old = %health.version, "replacing an older daemon");
                    if let Err(e) = stop(data_dir, info).await {
                        return Err(NotReady::Failed(e.to_string()));
                    }
                    continue;
                }
                if health.ready {
                    return Ok(Self {
                        info: info.clone(),
                        http,
                    });
                }
                doing.clone_from(&health.state);
            } else if matches!(answer, Answer::Busy) && started.elapsed() < BUSY_FOR {
                // A second daemon would only wait for the first one's database.
                doing = "busy".to_string();
            } else {
                match &child {
                    // Our own start ended without a daemon taking over.
                    Some(exited) if exited.load(Ordering::Acquire) => {
                        if let Some(p) = state::problem(&local, state::START) {
                            return Err(NotReady::Failed(p.reason));
                        }
                        // Another daemon had the database but was on its way
                        // out: start again.
                        child = None;
                    }
                    Some(_) => {}
                    None => {
                        if !wait.insist
                            && let Some(p) = state::problem(&local, state::START)
                            && p.age_secs() < START_RETRY.as_secs()
                        {
                            return Err(NotReady::Failed(p.reason));
                        }
                        state::clear_problem(&local, state::START);
                        child = Some(
                            spawn_daemon(data_dir, wait.plain)
                                .map_err(|e| NotReady::Failed(e.to_string()))?,
                        );
                    }
                }
            }
            let downloading = doing.starts_with("downloading");
            if downloading && wait.insist && !told {
                told = true;
                eprintln!("mentedb: downloading the embedding model (91 MB, first run only)");
            }
            let (since, limit) = if downloading {
                loading_since = Instant::now();
                (started, wait.downloading)
            } else {
                (loading_since, wait.loading)
            };
            if since.elapsed() >= limit {
                return Err(NotReady::Starting(doing));
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    pub async fn post(
        &self,
        path: &str,
        body: serde_json::Value,
    ) -> anyhow::Result<serde_json::Value> {
        let resp = self
            .http
            .post(format!("http://127.0.0.1:{}{path}", self.info.port))
            .header("x-mentedb-token", &self.info.token)
            .timeout(Duration::from_secs(25))
            .json(&body)
            .send()
            .await?;
        if !resp.status().is_success() {
            anyhow::bail!("daemon returned HTTP {}", resp.status());
        }
        Ok(resp.json().await?)
    }

    /// Open a tool session: a two way stream carrying MCP messages.
    pub async fn open_session(
        &self,
        options: &crate::daemon::SessionOptions,
    ) -> anyhow::Result<reqwest::Upgraded> {
        let resp = self
            .http
            .get(format!("http://127.0.0.1:{}/v1/mcp", self.info.port))
            .header("x-mentedb-token", &self.info.token)
            .header("x-mentedb-session", serde_json::to_string(options)?)
            .header("connection", "upgrade")
            .header("upgrade", crate::daemon::SESSION_PROTOCOL)
            .send()
            .await?;
        if resp.status() != reqwest::StatusCode::SWITCHING_PROTOCOLS {
            anyhow::bail!("daemon returned HTTP {}", resp.status());
        }
        Ok(resp.upgrade().await?)
    }
}

/// Start the daemon as its own process, holding nothing of ours: not the
/// terminal, not the working directory, and not the pipes the client reads.
fn spawn_daemon(data_dir: &Path, plain: bool) -> anyhow::Result<Arc<AtomicBool>> {
    use std::process::Stdio;

    std::fs::create_dir_all(data_dir)?;
    let data_dir = std::path::absolute(data_dir)?;
    let mut cmd = std::process::Command::new(std::env::current_exe()?);
    cmd.arg("--local")
        .arg("--data-dir")
        .arg(&data_dir)
        .current_dir(&data_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if plain {
        cmd.args(["--llm-provider", "mock"]);
    }
    cmd.arg("daemon");
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| anyhow::anyhow!("failed to start the daemon: {e}"))?;
    let exited = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&exited);
    std::thread::spawn(move || {
        child.wait().ok();
        flag.store(true, Ordering::Release);
    });
    Ok(exited)
}

/// Windows hands every inheritable handle to a child, and that child to its own,
/// including the pipe the client reads our output from. The daemon would hold it
/// open and the client would wait for the daemon to exit. Called before anything
/// is started: a child in between passes on handles it does not know of. A child
/// that is meant to share our output still does, through a copy of its own.
#[cfg(windows)]
pub fn keep_std_handles_private() {
    use windows_sys::Win32::Foundation::{HANDLE_FLAG_INHERIT, SetHandleInformation};
    use windows_sys::Win32::System::Console::{
        GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
    };
    for which in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
        // SAFETY: both calls only read or flag a handle this process owns, and
        // a missing or invalid handle makes them fail without effect.
        unsafe {
            SetHandleInformation(GetStdHandle(which), HANDLE_FLAG_INHERIT, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_slow_daemon_is_not_taken_for_a_dead_one() {
        let dir = tempfile::tempdir().unwrap();
        // It accepts connections and never answers.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let info = serde_json::json!({
            "port": listener.local_addr().unwrap().port(),
            "pid": std::process::id(),
            "token": "t",
        });
        std::fs::write(dir.path().join("daemon.json"), info.to_string()).unwrap();
        let wait = Wait::hook(Duration::from_secs(1));
        match LocalDaemonClient::connect_or_spawn(dir.path(), wait).await {
            Err(NotReady::Starting(doing)) => assert_eq!(doing, "busy"),
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("nobody answered"),
        }
    }

    #[tokio::test]
    async fn a_long_download_leaves_the_time_to_load() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let dir = tempfile::tempdir().unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let info = serde_json::json!({
            "port": listener.local_addr().unwrap().port(),
            "pid": std::process::id(),
            "token": "t",
        });
        std::fs::write(dir.path().join("daemon.json"), info.to_string()).unwrap();
        let started = Instant::now();
        // Downloads for longer than it may load, then loads for a moment.
        tokio::spawn(async move {
            loop {
                let (mut client, _) = listener.accept().await.unwrap();
                let state = match started.elapsed().as_millis() {
                    0..3000 => "downloading the embedding model, 5%",
                    3000..3500 => "loading the embedding model",
                    _ => "ready",
                };
                let body = serde_json::json!({
                    "ok": true, "version": crate::version::current(),
                    "state": state, "ready": state == "ready", "pid": std::process::id(),
                })
                .to_string();
                let mut asked = [0; 2048];
                let _ = client.read(&mut asked).await;
                let head = "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close";
                let answer = format!("{head}\r\ncontent-length: {}\r\n\r\n{body}", body.len());
                let _ = client.write_all(answer.as_bytes()).await;
            }
        });
        let wait = Wait {
            loading: Duration::from_secs(2),
            downloading: Duration::from_secs(20),
            insist: true,
            plain: false,
        };
        if let Err(e) = LocalDaemonClient::connect_or_spawn(dir.path(), wait).await {
            panic!("{e}");
        }
        assert!(started.elapsed() >= Duration::from_millis(3500));
    }
}
