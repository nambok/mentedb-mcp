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
    let http = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .read_timeout(std::time::Duration::from_secs(30))
        .build()?;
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
        if !from_cache && let Err(e) = fetch(&http, f, &part, |n| progress(done + n, total)).await {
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

async fn fetch(
    http: &reqwest::Client,
    file: &ModelFile,
    part: &Path,
    mut progress: impl FnMut(u64),
) -> anyhow::Result<()> {
    use std::io::Write;

    let base = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string());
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

    let mut resp = http
        .get(&url)
        .send()
        .await
        .map_err(|e| failed(root_cause(&e)))?;
    if !resp.status().is_success() {
        return Err(failed(format!("HTTP {}", resp.status())));
    }
    let mut out = std::fs::File::create(part)?;
    let mut hasher = Sha256::new();
    let mut done = 0u64;
    while let Some(chunk) = resp.chunk().await.map_err(|e| failed(root_cause(&e)))? {
        hasher.update(&chunk);
        out.write_all(&chunk)?;
        done += chunk.len() as u64;
        if done > file.size {
            break;
        }
        progress(done);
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
