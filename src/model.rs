//! The local embedding model: one pinned revision, checked against known
//! hashes, kept where every local install on this machine finds it.
//!
//! The files are laid out the way the Hugging Face cache lays them out, so the
//! engine's loader reads them as a cache hit and never goes to the network.

use std::path::{Path, PathBuf};

use anyhow::Context;
use sha2::{Digest, Sha256};

const REPO: &str = "sentence-transformers/all-MiniLM-L6-v2";
const REPO_DIR: &str = "models--sentence-transformers--all-MiniLM-L6-v2";
const REVISION: &str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41";

/// How long to wait before asking again for the rest of a stalled download.
const RETRY_PAUSES: [std::time::Duration; 4] = [
    std::time::Duration::from_secs(1),
    std::time::Duration::from_secs(3),
    std::time::Duration::from_secs(5),
    std::time::Duration::from_secs(10),
];

struct ModelFile {
    name: &'static str,
    size: u64,
    sha256: &'static str,
}

const FILES: [ModelFile; 3] = [
    ModelFile {
        name: "config.json",
        size: 612,
        sha256: "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    },
    ModelFile {
        name: "tokenizer.json",
        size: 466_247,
        sha256: "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    },
    ModelFile {
        name: "model.safetensors",
        size: 90_868_376,
        sha256: "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    },
];

/// Where the model lives: MENTEDB_MODEL_DIR, or `~/.mentedb/models`.
pub fn dir() -> PathBuf {
    if let Some(d) = std::env::var_os("MENTEDB_MODEL_DIR").filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    crate::mentedb_dir()
        .unwrap_or_else(|| PathBuf::from(".mentedb"))
        .join("models")
}

fn snapshot(root: &Path) -> PathBuf {
    root.join(REPO_DIR).join("snapshots").join(REVISION)
}

fn complete(snapshot: &Path) -> bool {
    FILES.iter().all(|f| {
        std::fs::metadata(snapshot.join(f.name)).is_ok_and(|m| m.is_file() && m.len() == f.size)
    })
}

/// Delete the model from its own folder. One that the user named, or that
/// other programs use, is not ours to delete.
pub fn remove() {
    if let Some(root) = crate::mentedb_dir().map(|d| d.join("models")) {
        std::fs::remove_dir_all(root.join(REPO_DIR)).ok();
        std::fs::remove_file(root.join(".lock")).ok();
        std::fs::remove_dir(root).ok();
    }
}

/// True when every file is in place, so loading needs no network.
pub fn installed() -> bool {
    let root = dir();
    std::fs::read_to_string(root.join(REPO_DIR).join("refs").join("main"))
        .is_ok_and(|r| r == REVISION)
        && complete(&snapshot(&root))
}

/// Check the installed files against their known hashes.
pub fn verify() -> anyhow::Result<()> {
    if !installed() {
        anyhow::bail!("the embedding model is not installed");
    }
    let snap = snapshot(&dir());
    for f in &FILES {
        if sha256_file(&snap.join(f.name))? != f.sha256 {
            anyhow::bail!("{} is damaged", snap.join(f.name).display());
        }
    }
    Ok(())
}

pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    let mut file = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf)?;
        if n == 0 {
            return Ok(hex(&hasher.finalize()));
        }
        hasher.update(&buf[..n]);
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The user's own Hugging Face cache, where an earlier version of this program
/// or another tool may already have put the same files.
fn shared_cache() -> Option<PathBuf> {
    let root = match std::env::var_os("HF_HOME").filter(|d| !d.is_empty()) {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(crate::home_dir()?)
            .join(".cache")
            .join("huggingface"),
    };
    Some(root.join("hub"))
}

/// Make sure the model is installed, downloading what is missing. Safe to call
/// from several processes at once: one fetches, the rest wait for it.
/// `progress` receives bytes done and bytes in total.
pub async fn ensure(mut progress: impl FnMut(u64, u64)) -> anyhow::Result<()> {
    if installed() {
        return Ok(());
    }
    let root = dir();
    let snap = snapshot(&root);
    std::fs::create_dir_all(&snap)
        .with_context(|| format!("could not create {}", snap.display()))?;
    let lock_path = root.join(".lock");
    let _lock = tokio::task::spawn_blocking(move || crate::state::lock_file(&lock_path))
        .await?
        .context("could not lock the model folder")?;
    if installed() {
        return Ok(());
    }

    let total: u64 = FILES.iter().map(|f| f.size).sum();
    let mut done = 0u64;
    let cached = shared_cache().map(|c| snapshot(&c));
    for f in &FILES {
        let dest = snap.join(f.name);
        let good = |p: &Path| sha256_file(p).is_ok_and(|h| h == f.sha256);
        if good(&dest) {
            done += f.size;
            continue;
        }
        let part = snap.join(format!("{}.part", f.name));
        let from_cache = cached
            .as_ref()
            .map(|c| c.join(f.name))
            .is_some_and(|src| std::fs::copy(&src, &part).is_ok() && good(&part));
        if !from_cache && let Err(e) = fetch(f, &part, |n| progress(done + n, total)).await {
            std::fs::remove_file(&part).ok();
            return Err(e);
        }
        done += f.size;
        std::fs::rename(&part, &dest)
            .with_context(|| format!("could not move {} into place", dest.display()))?;
        progress(done, total);
    }
    let refs = root.join(REPO_DIR).join("refs");
    std::fs::create_dir_all(&refs)?;
    std::fs::write(refs.join("main"), REVISION)?;
    Ok(())
}

async fn fetch(file: &ModelFile, part: &Path, progress: impl FnMut(u64)) -> anyhow::Result<()> {
    let base = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string());
    fetch_from(&base, file, part, progress).await
}

async fn fetch_from(
    base: &str,
    file: &ModelFile,
    part: &Path,
    mut progress: impl FnMut(u64),
) -> anyhow::Result<()> {
    use std::io::{Seek, Write};

    let url = format!(
        "{}/{REPO}/resolve/{REVISION}/{}",
        base.trim_end_matches('/'),
        file.name
    );
    let failed = |why: String| {
        anyhow::anyhow!(
            "could not download the embedding model from {url}: {why}. Check the connection, or \
             set HTTPS_PROXY if you are behind a proxy, or HF_ENDPOINT to use a mirror. Then run \
             the same command again."
        )
    };

    let mut out = std::fs::File::create(part)?;
    let mut hasher = Sha256::new();
    let mut done = 0u64;
    let mut pauses = RETRY_PAUSES.iter();
    // A slow or busy connection stalls now and then. What has arrived is kept,
    // and the rest is asked for again.
    loop {
        let before = done;
        // A new connection each time: the old one may be what is stuck.
        let http = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .read_timeout(std::time::Duration::from_secs(15))
            .build()?;
        let mut req = http.get(&url);
        if done > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={done}-"));
        }
        let ended = async {
            let mut resp = req.send().await?.error_for_status()?;
            if done > 0 && resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
                // The server sends the whole file again.
                out.set_len(0)?;
                out.rewind()?;
                hasher = Sha256::new();
                done = 0;
            }
            while let Some(chunk) = resp.chunk().await? {
                hasher.update(&chunk);
                out.write_all(&chunk)?;
                done += chunk.len() as u64;
                if done > file.size {
                    break;
                }
                progress(done);
            }
            anyhow::Ok(())
        }
        .await;
        let Err(e) = ended else { break };
        let net = e.downcast_ref::<reqwest::Error>();
        if let Some(status) = net.and_then(|e| e.status()) {
            return Err(failed(format!("HTTP {status}")));
        }
        // Refused or unknown at the first try is a setting to fix, not a stall.
        let stalled = net.is_some_and(|e| e.is_timeout()) || (net.is_some() && done > before);
        match pauses.next() {
            Some(pause) if stalled => {
                eprintln!("  The download stalled, trying again");
                tokio::time::sleep(*pause).await;
            }
            _ => return Err(failed(root_cause(e.as_ref()))),
        }
    }
    out.sync_all()?;
    if hex(&hasher.finalize()) != file.sha256 {
        return Err(failed(
            "the file did not match its expected hash, so it was not used".to_string(),
        ));
    }
    Ok(())
}

/// The innermost reason; reqwest's own message only repeats the address.
pub fn root_cause(e: &dyn std::error::Error) -> String {
    let mut cause = e;
    while let Some(next) = cause.source() {
        cause = next;
    }
    cause.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const BODY: &[u8] = b"0123456789abcdefghij";

    /// Cuts the first answer off after eight bytes, then serves what is asked.
    async fn serve(honours_range: bool) -> (String, tokio::task::JoinHandle<Vec<String>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let mut asked = Vec::new();
            for n in 0..2 {
                let (mut s, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let len = s.read(&mut buf).await.unwrap();
                let request = String::from_utf8_lossy(&buf[..len]).to_lowercase();
                let from = if honours_range && request.contains("range: bytes=8-") {
                    8
                } else {
                    0
                };
                let status = if from > 0 {
                    "206 Partial Content"
                } else {
                    "200 OK"
                };
                let head = format!(
                    "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    BODY.len() - from
                );
                s.write_all(head.as_bytes()).await.unwrap();
                let end = if n == 0 { 8 } else { BODY.len() };
                s.write_all(&BODY[from..end]).await.unwrap();
                s.shutdown().await.ok();
                asked.push(request);
            }
            asked
        });
        (base, server)
    }

    #[tokio::test]
    async fn a_cut_off_download_goes_on_where_it_stopped() {
        let sha = hex(&Sha256::digest(BODY));
        let file = ModelFile {
            name: "f",
            size: BODY.len() as u64,
            sha256: Box::leak(sha.into_boxed_str()),
        };
        for honours_range in [true, false] {
            let (base, server) = serve(honours_range).await;
            let dir = tempfile::tempdir().unwrap();
            let part = dir.path().join("f.part");
            fetch_from(&base, &file, &part, |_| ()).await.unwrap();
            assert_eq!(std::fs::read(&part).unwrap(), BODY);
            let asked = server.await.unwrap();
            assert!(!asked[0].contains("range:"));
            assert!(asked[1].contains("range: bytes=8-"));
        }
    }
}
