//! This build's version, and which of two versions is newer.

/// The running version. MENTEDB_TEST_VERSION lets the end to end test play an
/// upgrade with one binary.
pub fn current() -> String {
    std::env::var("MENTEDB_TEST_VERSION")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string())
}

#[cfg(feature = "local")]
fn parts(v: &str) -> Vec<u64> {
    v.split(['-', '+'])
        .next()
        .unwrap_or("")
        .split('.')
        .map(|p| p.parse().unwrap_or(0))
        .collect()
}

#[cfg(feature = "local")]
/// True when `a` is a later release than `b`. Anything unreadable counts as 0,
/// so an unknown version is never preferred over a known one.
pub fn is_newer(a: &str, b: &str) -> bool {
    let (mut a, mut b) = (parts(a), parts(b));
    let len = a.len().max(b.len());
    a.resize(len, 0);
    b.resize(len, 0);
    a > b
}

#[cfg(all(test, feature = "local"))]
mod tests {
    use super::is_newer;

    #[test]
    fn compares_by_number_not_text() {
        assert!(is_newer("0.5.51", "0.5.9"));
        assert!(is_newer("1.0.0", "0.99.99"));
        assert!(is_newer("0.6", "0.5.50"));
        assert!(!is_newer("0.5.50", "0.5.50"));
        assert!(!is_newer("0.5.50", "0.5.51"));
        assert!(!is_newer("", "0.5.50"));
    }
}
