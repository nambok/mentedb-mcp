//! Secret redaction applied to everything the hooks persist or transmit.
//!
//! Turns and tool-action notes are captured verbatim from real coding
//! sessions, which routinely contain API keys, tokens, and credentials.
//! Nothing may leave the machine or land in the local store unredacted.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::LazyLock;

use regex::{Captures, Regex};

const REDACTED: &str = "[redacted]";

/// Credentials recognisable by their own shape, wherever they appear.
static PATTERNS: LazyLock<Vec<(Regex, &'static str)>> = LazyLock::new(|| {
    let raw: &[(&str, &str)] = &[
        // Private key blocks swallow everything between the markers, even
        // when the closing marker was truncated away.
        (
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(-----END [A-Z0-9 ]*PRIVATE KEY-----|\z)",
            "[redacted:private-key]",
        ),
        (r"\b(AKIA|ASIA)[0-9A-Z]{16}\b", "[redacted:aws-key]"),
        (
            r"\bsk-[A-Za-z0-9_-]{16,}\b|\b[sr]k_(live|test)_[A-Za-z0-9]{8,}\b|\bAIza[A-Za-z0-9_-]{30,}",
            "[redacted:api-key]",
        ),
        (
            r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b",
            "[redacted:github-token]",
        ),
        (
            r"\bglpat-[A-Za-z0-9_-]{16,}|\bnpm_[A-Za-z0-9]{30,}\b|\bhf_[A-Za-z0-9]{30,}\b",
            "[redacted:token]",
        ),
        (
            r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b",
            "[redacted:slack-token]",
        ),
        (r"\bmdb_[A-Za-z0-9]{16,}\b", "[redacted:mentedb-key]"),
        (
            r"\beyJ[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
            "[redacted:jwt]",
        ),
        // A quoted credential header is redacted up to its closing quote.
        (
            r#"(?i)"((?:proxy-)?authorization|(?:set-)?cookie)\s*:[^"\n]+"#,
            "\"${1}: [redacted]",
        ),
        (
            r"(?i)'((?:proxy-)?authorization|(?:set-)?cookie)\s*:[^'\n]+",
            "'${1}: [redacted]",
        ),
        // Scheme plus credential only, so the rest of a captured command
        // line survives redaction.
        (
            r#"(?i)\b(authorization)\s*:\s*[^\s"']+([ \t]+[^\s"']+)?"#,
            "${1}: [redacted]",
        ),
        (
            r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}",
            "bearer [redacted]",
        ),
        (
            r#"(?i)\b(x-[a-z0-9-]*auth[a-z0-9-]*\s*:\s*)[^\s"']+"#,
            "${1}[redacted]",
        ),
        // Keys, signatures and login codes in a query string.
        (
            r#"(?i)([?&](?:key|sig|signature|code|auth)=)[^\s"'&#]+"#,
            "${1}[redacted]",
        ),
        // openssl -passin pass:secret
        (
            r#"(?i)(\s-pass(?:in|out)?\s+["']?pass:)[^\s"']+"#,
            "${1}[redacted]",
        ),
        // npm's base64 user:password.
        (r#"(^|[\s/:])_auth\s*=\s*[^\s"']+"#, "${1}_auth=[redacted]"),
        // A long opaque user name in a URL is a token.
        (
            r"(?i)\b([a-z][a-z0-9+.-]*://)[a-z0-9_-]{20,}@",
            "${1}[redacted]@",
        ),
    ];
    raw.iter()
        .map(|(p, r)| (Regex::new(p).expect("valid redaction pattern"), *r))
        .collect()
});

/// `scheme://user:password@host`.
static URL_PASSWORD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)\b([a-z][a-z0-9+.-]*://[^\s/?:@"'`]*:)([^\s/?"'`]+)@"#)
        .expect("valid redaction pattern")
});

/// Names whose value is a secret, with any prefix (`AWS_SECRET_ACCESS_KEY`,
/// `PGPASSWORD`, `authToken`). `tokens`, `tokenizer` or `PASSWORD_FILE` are not.
const SECRET_NAME: &str = r"(?:[a-z0-9_.-]*(?:(?:api|access|secret|private|encryption|signing|master|service|account|shared|auth)[_-]?key|secret|token|passwd|password|passphrase|passcode|credentials?)|\b(?:[a-z0-9_.-]*[_-])?(?:pass|pwd)|\b[a-z0-9_.-]*[_-]pat)(?:[_-]?(?:base|prod|production|staging|dev|test|live|old|new|[0-9]+))?";

/// One shell or JSON value: escaped quotes, double quotes, single quotes
/// (with the `'\''` idiom), or a bare word that may have quoted parts. An
/// unclosed quote runs to the end.
const VALUE: &str = r#"\\"[^"\\]*\\"|"(?:\\[\s\S]|[^"\\])*(?:"|\z)|\$?'[^']*(?:'(?:\\''[^']*')*|\z)|(?:\\[^\n]|[^\s"'`\\])*[^\s"'`\\,:;&|(){}\[\]](?:"[\w$][^"\n]*"\w*|'[\w$][^'\n]*'\w*)+|(?:\\[^\n]|[^\s"'`\\])+"#;

/// `name=value`, `name: value`, `"name": "value"`.
static ASSIGNMENT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r#"(?i)({SECRET_NAME})((?:\\?["'])?\s*(?:=>|:=|=|:)\s*)({VALUE})"#
    ))
    .expect("valid redaction pattern")
});

/// `--password value`, or a setting command that takes the name and then the
/// value (`aws configure set name value`). `--password=value` is an assignment.
static FLAG: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)((?:^|\s)--?{SECRET_NAME}|(?:^|\s)--(?:oauth2-bearer|secret-string)|\bconfig(?:ure)?\s+set\s+\S*{SECRET_NAME})(\s+)({VALUE})"
    ))
    .expect("valid redaction pattern")
});

/// Values handed to a secret store or sent as a cookie:
/// `gh secret set NAME --body value`, `curl -b name=value`.
static COMMAND_VALUE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)(\bsecrets?\s+(?:set|put|add|create)\b[^\n|;&]*?\s(?:--body|-b|--value)(?:\s+|=)|\bcurl\b[^\n]*?\s(?:-b|--cookie)(?:\s+|=))({VALUE})"
    ))
    .expect("valid redaction pattern")
});

/// Replace anything that looks like a credential with a typed placeholder.
pub fn redact(text: &str) -> String {
    let mut out = Cow::Borrowed(text);
    for (re, replacement) in PATTERNS.iter() {
        if let Cow::Owned(replaced) = re.replace_all(&out, *replacement) {
            out = Cow::Owned(replaced);
        }
    }
    let out = URL_PASSWORD.replace_all(&out, |c: &Captures| {
        if is_reference(&c[2]) {
            c[0].to_string()
        } else {
            format!("{}{REDACTED}@", &c[1])
        }
    });
    let out = ASSIGNMENT.replace_all(&out, |c: &Captures| {
        let (name, sep, value) = (&c[1], &c[2], &c[3]);
        match assigned_secret(name, sep, value) {
            Some(rest) => format!("{name}{sep}{REDACTED}{rest}"),
            None => c[0].to_string(),
        }
    });
    let out = FLAG.replace_all(&out, |c: &Captures| {
        if flag_takes_secret(&c[1], &c[3]) {
            format!("{}{}{REDACTED}", &c[1], &c[2])
        } else {
            c[0].to_string()
        }
    });
    let out = COMMAND_VALUE.replace_all(&out, |c: &Captures| {
        // `curl -b file` reads cookies from a file.
        let cookie_file =
            c[1].trim_start().to_ascii_lowercase().starts_with("curl") && !c[2].contains('=');
        if cookie_file || is_reference(&c[2]) {
            c[0].to_string()
        } else {
            format!("{}{REDACTED}", &c[1])
        }
    });
    redact_command_flags(&out, 0)
}

/// The value without its quotes.
fn unquote(value: &str) -> &str {
    let v = value.strip_prefix('$').unwrap_or(value);
    for q in ["\\\"", "\"", "'"] {
        if let Some(inner) = v.strip_prefix(q) {
            return inner.strip_suffix(q).unwrap_or(inner);
        }
    }
    value
}

fn is_quoted(value: &str) -> bool {
    value.starts_with(['"', '\'', '\\']) || value.starts_with("$'")
}

/// Nothing to hide: empty, already redacted, or only a pointer to where the
/// secret lives (`$TOKEN`, `${TOKEN}`, `$(command)`). Single quotes make a
/// dollar sign literal, so nothing inside them is a pointer.
fn is_reference(value: &str) -> bool {
    static REFERENCE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:\$[A-Za-z_][A-Za-z0-9_]*|\$[0-9@*]|\$\{[A-Za-z_][A-Za-z0-9_]*\}|\$\([\s\S]*|\$\{\{[^}]*\}\}|\[redacted(?::[a-z0-9-]+)?\])$")
            .expect("valid redaction pattern")
    });
    let inner = unquote(value);
    inner.is_empty()
        || inner.starts_with("[redacted") && inner.ends_with(']') && REFERENCE.is_match(inner)
        || !value.trim_start_matches('$').starts_with('\'') && REFERENCE.is_match(inner)
}

/// Whether an assignment holds a secret. Returns the trailing punctuation that
/// belongs to the surrounding text and is kept.
fn assigned_secret<'a>(name: &str, sep: &str, value: &'a str) -> Option<&'a str> {
    let sep = sep.trim_start_matches(['\\', '"', '\'']);
    // `token == x` and `secret::Type` are not assignments.
    if value.starts_with(sep.trim()) && matches!(sep.trim(), "=" | ":") {
        return None;
    }
    if is_quoted(value) {
        // In `grep 'token=' -r src` the quote closes the pattern before it.
        let closes = value.len() > 1 && value[1..].starts_with(" -")
            || value[1..].starts_with(' ') && unquote(value).len() + 1 == value.len();
        return (!closes && !is_reference(value)).then_some("");
    }
    let mut bare = value.trim_end_matches([';', ',', ')', '&', '|', '}', ':']);
    if !bare.starts_with('[') {
        bare = bare.trim_end_matches([';', ',', ')', '&', '|', '}', ':', ']']);
    }
    // A search pattern, as in `sed 's/token=.*/token=/'`.
    if bare.starts_with(".*") || bare.starts_with(".+") {
        return None;
    }
    if is_reference(value) || is_reference(bare) || bare.starts_with("$(") {
        return None;
    }
    let literal = ["true", "false", "null", "none", "nil", "undefined"];
    if literal.iter().any(|l| bare.eq_ignore_ascii_case(l)) {
        return None;
    }
    let lower = name.to_ascii_lowercase();
    if (lower.ends_with("pwd") || lower.contains("credential")) && looks_like_path(bare) {
        return None;
    }
    // `name=value` is an assignment at any length. With a colon or spaces it may
    // be prose or a type annotation, so a short word needs a digit to count.
    let secret = sep == "="
        || bare.chars().count() >= 8
        || bare.chars().count() >= 4 && bare.contains(|c: char| c.is_ascii_digit());
    secret.then(|| &value[bare.len()..])
}

fn looks_like_path(value: &str) -> bool {
    value.starts_with(['/', '~', '.']) || value.ends_with(".json") || value.ends_with(".pem")
}

/// Whether the word after `--password` and the like is a secret, rather than the
/// next flag, a shell operator, a file, or prose about the flag.
fn flag_takes_secret(flag: &str, value: &str) -> bool {
    if is_reference(value) {
        return false;
    }
    if is_quoted(value) {
        return true;
    }
    let flag = flag.trim().to_ascii_lowercase();
    if flag.ends_with("private-key") && looks_like_path(value) {
        return false;
    }
    // `docker build --secret id=name,src=file` names a secret, it is not one.
    if value.starts_with("id=") || value.starts_with("type=") {
        return false;
    }
    let prose = [
        "flag",
        "flags",
        "option",
        "options",
        "argument",
        "arg",
        "parameter",
        "value",
        "is",
        "and",
        "or",
        "to",
        "for",
        "in",
        "on",
        "with",
    ];
    !value.starts_with(['-', '|', '&', ';', '<', '>', ')', '#']) && !prose.contains(&value)
}

/// How a command takes a credential in a flag too short or too common to match
/// without knowing the command: `-p` is a password for `sshpass`, a port for
/// `docker run` and "parents" for `mkdir`.
struct CommandFlag {
    /// The flag, without its value.
    names: &'static [&'static str],
    /// Value in the next word (`-p secret`).
    separate: bool,
    /// Value glued to a short flag (`-psecret`).
    attached: bool,
    /// The value is `user:password` (or `user%password`) and the user is kept.
    user_password: bool,
}

/// Flags of a command. `login` marks tools where they only mean this in a login.
fn command_flags(command: &str) -> Option<(CommandFlag, bool)> {
    let flag = |names, separate, attached, user_password| CommandFlag {
        names,
        separate,
        attached,
        user_password,
    };
    Some(match command {
        "curl" => (
            flag(&["-u", "--user", "-U", "--proxy-user"], true, true, true),
            false,
        ),
        "http" | "https" | "xh" | "xhs" => (flag(&["-a", "--auth"], true, true, true), false),
        "smbclient" => (flag(&["-U", "--user"], true, true, true), false),
        "mysql" | "mysqldump" | "mysqladmin" | "mysqlimport" | "mysqlcheck" | "mariadb"
        | "mariadb-dump" | "mariadb-admin" => (flag(&["-p"], false, true, false), false),
        "sshpass" | "mongo" | "mongosh" | "mongodump" | "mongorestore" | "mongoexport"
        | "mongoimport" => (flag(&["-p"], true, true, false), false),
        "7z" | "7za" | "7zz" => (flag(&["-p"], false, true, false), false),
        "redis-cli" => (flag(&["-a"], true, false, false), false),
        "ldapsearch" | "ldapadd" | "ldapmodify" | "ldapdelete" | "ldapwhoami" => {
            (flag(&["-w"], true, true, false), false)
        }
        "sqlcmd" | "bcp" | "zip" | "unzip" => (flag(&["-P"], true, true, false), false),
        "docker" | "podman" | "nerdctl" | "buildah" | "skopeo" | "helm" | "oras" | "az" | "oc" => {
            (flag(&["-p"], true, true, false), true)
        }
        _ => return None,
    })
}

enum Token {
    Word(Range<usize>),
    /// Ends the current command.
    Separator,
    Open,
    Close,
}

/// Split shell text into words, keeping quoted strings whole. A quote that never
/// closes is an ordinary character, so prose with an apostrophe still splits.
fn tokenize(text: &str) -> Vec<Token> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut start: Option<usize> = None;
    // Positions after which this quote does not occur again.
    let mut no_more = [false; 2];
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        match c {
            b'\\' if i + 1 < bytes.len() => {
                if bytes[i + 1] == b'\n' {
                    tokens.extend(start.take().map(|s| Token::Word(s..i)));
                } else {
                    start.get_or_insert(i);
                }
                i += 2;
                continue;
            }
            b'"' | b'\'' => {
                start.get_or_insert(i);
                let which = usize::from(c == b'"');
                if !no_more[which] {
                    match closing_quote(bytes, i) {
                        Some(end) => {
                            i = end + 1;
                            continue;
                        }
                        None => no_more[which] = true,
                    }
                }
            }
            b' ' | b'\t' | b'\r' => {
                tokens.extend(start.take().map(|s| Token::Word(s..i)));
            }
            b'\n' | b';' | b'|' | b'&' | b'`' | b'(' | b')' => {
                tokens.extend(start.take().map(|s| Token::Word(s..i)));
                tokens.push(match c {
                    b'(' => Token::Open,
                    b')' => Token::Close,
                    _ => Token::Separator,
                });
            }
            _ => {
                start.get_or_insert(i);
            }
        }
        i += 1;
    }
    tokens.extend(start.take().map(|s| Token::Word(s..bytes.len())));
    tokens
}

fn closing_quote(bytes: &[u8], open: usize) -> Option<usize> {
    let quote = bytes[open];
    let mut i = open + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if quote == b'"' => i += 1,
            c if c == quote => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

/// The span of the secret inside a flag's value.
fn secret_span(text: &str, value: Range<usize>, user_password: bool) -> Option<Range<usize>> {
    let raw = &text[value.clone()];
    if is_reference(raw) {
        return None;
    }
    let inner = unquote(raw);
    let mut start = value.start + (inner.as_ptr() as usize - raw.as_ptr() as usize);
    let end = start + inner.len();
    if user_password {
        // No password in it: the tool will ask for one.
        start += inner.find([':', '%'])? + 1;
    }
    let single_quoted = raw.starts_with('\'');
    let secret = &text[start..end];
    (start < end && (single_quoted || !is_reference(secret))).then_some(start..end)
}

/// Credentials in the short flags of known commands, and the same again inside
/// quoted scripts (`bash -c "..."`, `ssh host '...'`).
fn redact_command_flags(text: &str, depth: usize) -> String {
    const MAX_DEPTH: usize = 3;
    let mut edits: Vec<(Range<usize>, String)> = Vec::new();
    let mut current: Option<(CommandFlag, bool)> = None;
    let mut outer = Vec::new();
    let mut takes_next = false;
    for token in tokenize(text) {
        let word = match token {
            Token::Word(range) => range,
            Token::Separator => {
                current = None;
                takes_next = false;
                continue;
            }
            Token::Open => {
                outer.push((current.take(), takes_next));
                takes_next = false;
                continue;
            }
            Token::Close => {
                (current, _) = outer.pop().unwrap_or((None, false));
                takes_next = false;
                continue;
            }
        };
        let raw = &text[word.clone()];
        if let Some((flag, needs_login)) = &mut current {
            if std::mem::take(&mut takes_next) {
                if !raw.starts_with('-')
                    && let Some(span) = secret_span(text, word.clone(), flag.user_password)
                {
                    edits.push((span, REDACTED.to_string()));
                }
                continue;
            }
            if raw == "login" {
                *needs_login = false;
            } else if *needs_login && matches!(raw, "run" | "exec" | "create" | "build" | "compose")
            {
                current = None;
                continue;
            }
            if raw.starts_with('-') && !*needs_login {
                if let Some(offset) = flag_value_offset(raw, flag) {
                    if offset < raw.len() {
                        let value = word.start + offset..word.end;
                        if let Some(span) = secret_span(text, value, flag.user_password) {
                            edits.push((span, REDACTED.to_string()));
                        }
                    } else {
                        takes_next = flag.separate;
                    }
                }
                continue;
            }
        } else if let Some(found) = command_flags(raw.rsplit('/').next().unwrap_or(raw)) {
            current = Some(found);
            continue;
        }
        let inner = unquote(raw);
        if depth < MAX_DEPTH && inner.len() < raw.len() && inner.contains(char::is_whitespace) {
            let start = word.start + (inner.as_ptr() as usize - raw.as_ptr() as usize);
            let redacted = redact_command_flags(inner, depth + 1);
            if redacted != inner {
                edits.push((start..start + inner.len(), redacted));
            }
        }
    }
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for (range, replacement) in edits {
        out.push_str(&text[at..range.start]);
        out.push_str(&replacement);
        at = range.end;
    }
    out.push_str(&text[at..]);
    out
}

/// Where the value of `flag` starts in this word, or the word's length when the
/// value is the next word. None when the word is some other flag.
fn flag_value_offset(word: &str, flag: &CommandFlag) -> Option<usize> {
    for name in flag.names {
        if word == *name {
            return Some(word.len());
        }
        if name.starts_with("--") {
            if word.starts_with(name) && word[name.len()..].starts_with('=') {
                return Some(name.len() + 1);
            }
            continue;
        }
        // Short flags without a value may come first: `curl -sSu user:password`.
        let letter = name.as_bytes()[1] as char;
        let cluster = word[1..].trim_start_matches(|c: char| {
            flag.user_password && c != letter && "sSkLfgivGIjJnNOqR#0123469".contains(c)
        });
        if let Some(value) = cluster.strip_prefix(letter) {
            if value.is_empty() {
                return Some(word.len());
            }
            return flag.attached.then(|| word.len() - value.len());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_provider_tokens() {
        let text = "aws AKIAIOSFODNN7EXAMPLE openai sk-abc123def456ghi789jkl \
                    github ghp_abcdefghijklmnopqrstuvwxyz123456 slack xox_b-not-a-token";
        let out = redact(text);
        assert!(out.contains("[redacted:aws-key]"));
        assert!(out.contains("[redacted:api-key]"));
        assert!(out.contains("[redacted:github-token]"));
        assert!(!out.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!out.contains("sk-abc123def456ghi789jkl"));
    }

    #[test]
    fn redacts_headers_and_assignments() {
        let text = r#"curl -H "Authorization: Bearer abc123def456ghi789" and password=supersecret99 plus API_KEY: sk_live_whatever123"#;
        let out = redact(text);
        assert!(!out.contains("abc123def456ghi789"));
        assert!(!out.contains("supersecret99"));
        assert!(out.contains("password=[redacted]"));
    }

    #[test]
    fn redacts_pem_blocks_and_jwts() {
        let pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\nlines\n-----END RSA PRIVATE KEY-----";
        assert_eq!(redact(pem), "[redacted:private-key]");
        let jwt = "token eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dQw4w9WgXcQabc123";
        assert!(redact(jwt).contains("[redacted:jwt]"));
    }

    #[test]
    fn leaves_normal_text_alone() {
        let text = "Edited file: src/main.rs then ran cargo test, the tokenizer crate is fine";
        assert_eq!(redact(text), text);
    }

    /// Every sample secret here is made up and carries the word FAKE.
    fn assert_hidden(command: &str) {
        let out = redact(command);
        assert!(!out.contains("FAKE"), "leaked: {command}\n    -> {out}");
        assert!(out.contains("[redacted"), "no marker: {command} -> {out}");
        assert_eq!(redact(&out), out, "a second pass must change nothing");
    }

    #[test]
    fn redacts_prefixed_names() {
        for cmd in [
            "export AWS_SECRET_ACCESS_KEY=FAKEsecretFAKEsecret",
            "aws_secret_access_key = FAKEsecretFAKEsecret",
            "DB_PASSWORD=FAKEpass123 ./run.sh",
            "OPENAI_API_KEY=FAKEvalue1234 node app.js",
            "PGPASSWORD=FAKEpw psql -h db",
            "docker run -e MYSQL_ROOT_PASSWORD=FAKEpw1 mysql",
            "STRIPE_SECRET_KEY_PROD=FAKEvalue node x",
            "SECRET_KEY_BASE=FAKEvalue rails s",
            "kubectl create secret generic s --from-literal=db-password=FAKEpw",
            "MYSQL_PWD=FAKEpw mysqldump app",
            "GITHUB_PAT=FAKEpat gh api user",
            r#"curl -d '{"authToken":"FAKE1","user":"bob"}' https://api.example.com"#,
            r#"curl -d "{\"password\":\"FAKE one two\"}" https://api.example.com"#,
            "curl 'https://api.example.com/v1?access_token=FAKEtoken&page=2'",
            "curl -H 'X-Api-Key: FAKEkey99' https://api.example.com",
            "//registry.example.com/:_auth=FAKEbase64==",
            "aws configure set aws_secret_access_key FAKEvalue",
            "npm config set //registry.example.com/:_authToken FAKEvalue",
            "gh secret set DEPLOY --body \"FAKE value\"",
            "aws secretsmanager create-secret --name a --secret-string FAKEvalue",
            "curl 'https://maps.example.com/api?key=FAKEkey&q=x'",
        ] {
            assert_hidden(cmd);
        }
        assert_eq!(
            redact("export DB_PASSWORD=FAKEpass123; make test"),
            "export DB_PASSWORD=[redacted]; make test"
        );
    }

    #[test]
    fn redacts_short_and_quoted_values() {
        for cmd in [
            "password=FAKE",
            "API_KEY=FAKE1 make",
            "export DB_PASSWORD='FAKE with spaces FAKE'",
            r#"export DB_PASSWORD="FAKE with \" quote FAKE""#,
            r"export DB_PASSWORD='FAKE'\''s FAKE'",
            "DB_PASSWORD='$FAKEliteral' ./run",
            // Cut before the closing quote.
            r#"DB_PASSWORD="FAKE cut short FAKE"#,
            "password: FAKE1",
            r"PASSWORD=FAKE\ FAKE ./run",
            r#"PASSWORD=FAKE"FAKE FAKE"FAKE ./run"#,
        ] {
            assert_hidden(cmd);
        }
    }

    #[test]
    fn redacts_passwords_in_urls() {
        for cmd in [
            "psql postgres://app:FAKEpw@db.example.com:5432/app",
            "git clone https://bob:FAKEpw@git.example.com/r.git",
            "redis-cli -u redis://:FAKEpw@cache:6379",
            "psql postgres://app:FAKE@pw@db.example.com/app",
            "git clone https://FAKEFAKEFAKEFAKEFAKEFAKE@git.example.com/r.git",
        ] {
            assert_hidden(cmd);
        }
        assert_eq!(
            redact("psql postgres://app:FAKEpw@db.example.com:5432/app"),
            "psql postgres://app:[redacted]@db.example.com:5432/app"
        );
    }

    #[test]
    fn redacts_password_flags() {
        for cmd in [
            "tool --password FAKEpw --verbose",
            "tool --password=FAKEpw",
            "tool --password 'FAKE two words'",
            "gh auth login --token FAKEtok",
            "tool --api-key FAKEkey --region eu",
            "tool --client-secret \"FAKE x\"",
            "tool --db-password FAKE",
            "curl --oauth2-bearer FAKEtok https://api.example.com",
            "cast send --private-key 0xFAKE",
            "curl -u admin:FAKEpw https://x.example",
            "curl -uadmin:FAKEpw https://x.example",
            "curl -sSu 'admin:FAKE pw' https://x.example",
            "curl --user admin:FAKEpw https://x.example",
            "curl --user=admin:FAKEpw https://x.example",
            "curl -s https://x.example \\\n  -u admin:FAKEpw",
            "curl -x p:1 -U bob:FAKEpw https://x.example",
            "/usr/bin/curl $(cat opts) -u admin:FAKEpw https://x.example",
            "cd /tmp && curl -u admin:FAKEpw https://x.example | jq .",
            "bash -c \"curl -u admin:FAKEpw https://x.example\"",
            "ssh host 'mysql -uroot -pFAKEpw app'",
            "mysql -u root -pFAKEpw app",
            "mysqldump -p'FAKE pw' app",
            "sshpass -p FAKEpw ssh host",
            "redis-cli -a FAKEpw ping",
            "docker login -u bob -p FAKEpw registry.example.com",
            "http -a bob:FAKEpw https://x.example",
            "curl -H \"Authorization: Custom a=FAKE1, b=FAKE2\" https://x.example",
            "curl -H 'Cookie: sid=FAKE1; other=FAKE2' https://x.example",
            "curl -b sid=FAKE https://x.example",
            "openssl rsa -passin pass:FAKE -in key.pem",
        ] {
            assert_hidden(cmd);
        }
        assert_eq!(
            redact("curl -u admin:FAKEpw https://x.example"),
            "curl -u admin:[redacted] https://x.example"
        );
        assert_eq!(
            redact("curl -H \"Authorization: Bearer FAKEFAKEFAKEFAKE\" https://x.example/a"),
            "curl -H \"Authorization: [redacted]\" https://x.example/a"
        );
    }

    #[test]
    fn ordinary_commands_survive() {
        for cmd in [
            "git commit -m \"fix: token refresh, don't retry twice\"",
            "git commit -m 'add password reset page'",
            "git log --author=bob --since=2.weeks",
            "mkdir -p src/auth/token && cd src/auth",
            "docker run -p 8080:80 -u 1000:1000 --user 1000:1000 nginx:1.27",
            "docker run --name login -p 8080:80 nginx",
            "grep -rnE 'api_key|secret=' -r src",
            "sed -i 's/token=.*/token=/' .env.example",
            "curl -b cookies.txt -c cookies.txt https://x.example",
            "def f(password: str = \"\", token=None): pass",
            "docker build --secret id=npm,src=.npmrc -t app:1.2 .",
            "docker login --username bob --password-stdin registry.example.com",
            "ssh -p 2222 bob@host.example.com uptime",
            "sudo -u postgres psql -c 'select 1'",
            "pip install --user requests==2.32.0",
            "curl -s http://localhost:8080/health?x=a:b",
            "curl -fsSL https://sh.example.com/install.sh | sh",
            "curl -u \"$USER:$PASS\" https://x.example",
            "curl -u bob https://x.example",
            "curl -H \"Accept: application/json\" https://x.example",
            "git clone git@github.com:owner/repo.git",
            "git clone ssh://git@github.com/owner/repo.git",
            "rsync -avzP src/ host:/srv/app/",
            "cp -p a b; tar -xpf x.tar",
            "zip -r out.zip dir",
            "export TOKEN=$(gh auth token)",
            "TOKEN=$OTHER_TOKEN ./run.sh --token \"$TOKEN\" --password ${PW}",
            "python train.py --max_tokens=4096 --tokenizer=bpe --num-tokens 12",
            "PWD=/srv/app OLDPWD=/tmp make",
            "GOOGLE_APPLICATION_CREDENTIALS=/etc/gcp/key.json terraform plan",
            "DB_PASSWORD_FILE=/run/secrets/db ./run.sh",
            "openssl req -key private.pem -out x.csr",
            "aws secretsmanager get-secret-value --secret-id app/db",
            "grep -rn \"password\" src | wc -l",
            "cargo test token_refresh -- --nocapture",
            "sort -k 2 -t: keys.txt; echo primary_key=id",
            "npm run build -- --mode=production",
            "find . -name '*.rs' -exec wc -l {} \\;",
            "if [ \"$token\" == \"\" ]; then exit 1; fi",
            "use the --token flag to sign in",
            "fn check(token: &str, secret: Vec) -> bool",
            "bypass=1 compass=north MONKEY=banana make",
            "echo caf\u{e9} \u{65e5}\u{672c} 'na\u{ef}ve'",
            "",
        ] {
            assert_eq!(redact(cmd), cmd);
        }
    }

    #[test]
    fn long_input_stays_fast() {
        let text = "curl -u a:b 'x \" --password ' \"".repeat(20_000);
        let start = std::time::Instant::now();
        let _ = redact(&text);
        assert!(start.elapsed() < std::time::Duration::from_secs(20));
    }
}
