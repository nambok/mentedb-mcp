//! The local tool server: carries MCP messages between the client's stdio and
//! the daemon, which owns the database.
//!
//! The daemon can go away at any time (an upgrade, an idle shutdown, a crash).
//! The client must not notice, so the relay reconnects, repeats the handshake
//! and sends again whatever had no answer yet.

use std::path::Path;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use crate::daemon::SessionOptions;
use crate::daemon_client::{LocalDaemonClient, NotReady, Wait};

/// A request that outlives this many daemons is the likely cause.
const MAX_SENDS: u32 = 3;
/// How long answers may still arrive after the client has closed its side.
const DRAIN: Duration = Duration::from_secs(30);

type Halves = (
    tokio::io::Lines<BufReader<tokio::io::ReadHalf<reqwest::Upgraded>>>,
    tokio::io::WriteHalf<reqwest::Upgraded>,
);

struct Pending {
    id: Value,
    line: String,
    sends: u32,
}

#[derive(Default)]
struct Session {
    initialize: Option<(Value, String)>,
    initialized: Option<String>,
    pending: Vec<Pending>,
}

impl Session {
    /// Remember what a new daemon would have to be told.
    fn note(&mut self, line: &str) {
        let Ok(msg) = serde_json::from_str::<Value>(line) else {
            return;
        };
        let method = msg.get("method").and_then(Value::as_str);
        if method == Some("notifications/initialized") {
            self.initialized = Some(line.to_string());
        }
        if let (Some(method), Some(id)) = (method, msg.get("id")) {
            if method == "initialize" {
                self.initialize = Some((id.clone(), line.to_string()));
            }
            self.pending.push(Pending {
                id: id.clone(),
                line: line.to_string(),
                sends: 0,
            });
        }
    }

    fn answered(&mut self, line: &str) {
        if let Ok(msg) = serde_json::from_str::<Value>(line)
            && msg.get("method").is_none()
            && let Some(id) = msg.get("id")
        {
            self.pending.retain(|p| &p.id != id);
        }
    }

    /// Connect, bring the daemon up to where the client is, and send every
    /// request that has no answer.
    async fn connect(
        &mut self,
        data_dir: &Path,
        options: &SessionOptions,
    ) -> anyhow::Result<Halves> {
        let client = LocalDaemonClient::connect_or_spawn(data_dir, Wait::command()).await?;
        for p in &mut self.pending {
            p.sends += 1;
        }
        let (r, mut w) = tokio::io::split(client.open_session(options).await?);
        let mut r = BufReader::new(r).lines();
        if let Some((id, line)) = &self.initialize
            && !self.pending.iter().any(|p| &p.id == id)
        {
            send(&mut w, line).await?;
            // The client already has its answer.
            while let Some(reply) = r.next_line().await? {
                if serde_json::from_str::<Value>(&reply).is_ok_and(|m| m.get("id") == Some(id)) {
                    break;
                }
            }
            if let Some(line) = &self.initialized {
                send(&mut w, line).await?;
            }
        }
        for p in &self.pending {
            send(&mut w, &p.line).await?;
        }
        Ok((r, w))
    }

    /// Answer requests that no daemon is going to answer.
    async fn fail(&mut self, why: &str, only_worn_out: bool) -> std::io::Result<()> {
        let (failed, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending)
            .into_iter()
            .partition(|p| !only_worn_out || p.sends >= MAX_SENDS);
        self.pending = rest;
        for p in failed {
            let reply = json!({
                "jsonrpc": "2.0",
                "id": p.id,
                "error": { "code": -32603, "message": format!("MenteDB: {why}") },
            });
            print_line(&reply.to_string()).await?;
        }
        Ok(())
    }
}

async fn send(w: &mut (impl AsyncWriteExt + Unpin), line: &str) -> std::io::Result<()> {
    w.write_all(line.as_bytes()).await?;
    w.write_all(b"\n").await?;
    w.flush().await
}

async fn print_line(line: &str) -> std::io::Result<()> {
    send(&mut tokio::io::stdout(), line).await
}

pub async fn run(data_dir: &Path, options: SessionOptions) -> anyhow::Result<()> {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(64);
    tokio::spawn(async move {
        let mut lines = BufReader::new(tokio::io::stdin()).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if !line.trim().is_empty() && tx.send(line).await.is_err() {
                break;
            }
        }
    });

    let mut session = Session::default();
    let mut conn: Option<Halves> = None;
    let mut closing: Option<tokio::time::Instant> = None;
    loop {
        if closing.is_some() && session.pending.is_empty() {
            return Ok(());
        }
        // Requests are waiting and nothing is connected: connect and send them.
        if conn.is_none() && !session.pending.is_empty() {
            session
                .fail("the request failed each time it was sent", true)
                .await?;
            if session.pending.is_empty() {
                continue;
            }
            match session.connect(data_dir, &options).await {
                Ok(c) => conn = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "no daemon to serve this session");
                    if e.downcast_ref::<NotReady>().is_some() {
                        session.fail(&e.to_string(), false).await?;
                    } else {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                    continue;
                }
            }
        }
        let reply = async {
            match conn.as_mut() {
                Some((r, _)) => r.next_line().await,
                None => std::future::pending().await,
            }
        };
        let deadline = async {
            match closing {
                Some(at) => tokio::time::sleep_until(at).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            line = rx.recv(), if closing.is_none() => match line {
                None => closing = Some(tokio::time::Instant::now() + DRAIN),
                Some(line) => {
                    let known = session.pending.len();
                    session.note(&line);
                    // Without a connection a request goes out as soon as there
                    // is one, and a notification has nobody to tell.
                    if let Some((_, w)) = conn.as_mut() {
                        if send(w, &line).await.is_err() {
                            conn = None;
                        } else if let Some(p) = session.pending.get_mut(known) {
                            p.sends += 1;
                        }
                    }
                }
            },
            line = reply => match line {
                Ok(Some(line)) => {
                    session.answered(&line);
                    print_line(&line).await?;
                }
                _ => conn = None,
            },
            () = deadline => return Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remembers_only_what_is_unanswered() {
        let mut s = Session::default();
        s.note(r#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{}}"#);
        s.answered(r#"{"jsonrpc":"2.0","id":0,"result":{}}"#);
        s.note(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
        s.note(r#"{"jsonrpc":"2.0","id":"a","method":"tools/call"}"#);
        s.note(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call"}"#);
        s.answered(r#"{"jsonrpc":"2.0","id":"a","result":{}}"#);
        let waiting: Vec<_> = s.pending.iter().map(|p| p.id.clone()).collect();
        assert_eq!(waiting, [json!(1)]);
        assert!(s.initialize.is_some() && s.initialized.is_some());
    }
}
