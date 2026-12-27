//! When a reminder is for, as an assistant gives it, and the user's clock.
//! Shared by the local tools and those that pass on to the cloud.

use chrono::{DateTime, Local, SecondsFormat};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Remind {
    #[schemars(description = "The moment it is for, such as \"the release is out\"")]
    #[serde(default)]
    pub when: Option<String>,
    #[schemars(
        description = "The time it is for: 2026-01-31, or 2026-01-31T09:30:00. The user's own time, unless an offset is given. Give a when, a due, or both"
    )]
    #[serde(default)]
    pub due: Option<String>,
    #[schemars(description = "After this time it is pointless. 30 days after due when left out")]
    #[serde(default)]
    pub expires: Option<String>,
    #[schemars(
        description = "With a when: about 4 short messages the user might send once that moment has come, each in other words"
    )]
    #[serde(default)]
    pub moments: Option<Vec<String>>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct ProjectHistoryRequest {
    #[schemars(
        description = "The project's name, as shown on its memories. With an unknown name the known ones come back"
    )]
    pub project: String,
    #[schemars(
        description = "What the user wants to know. A large project is cut down to what is closest to it"
    )]
    pub question: String,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct ListRemindersRequest {
    #[schemars(
        description = "Also list those that are done, cancelled or expired (default: false)"
    )]
    pub closed: Option<bool>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct UpdateReminderRequest {
    #[schemars(description = "Id of the reminder, as shown in the context or by list_reminders")]
    pub id: String,
    #[schemars(
        description = "done (the thing itself has been done), cancelled (not wanted any more), moved (for another time or moment, given in remind) or waiting (open again)"
    )]
    pub state: String,
    #[schemars(description = "For moved: the new time or moment")]
    #[serde(default)]
    pub remind: Option<Remind>,
}

/// The time on this machine with its offset, such as
/// 2026-01-31T09:30:00+01:00.
pub fn local_time() -> String {
    Local::now().to_rfc3339_opts(SecondsFormat::Secs, false)
}

/// A time from a backend as the user's clock shows it: 2026-01-31 09:30.
pub fn on_the_users_clock(time: &str) -> Option<String> {
    let at = DateTime::parse_from_rfc3339(time).ok()?;
    Some(
        at.with_timezone(&Local)
            .format("%Y-%m-%d %H:%M")
            .to_string(),
    )
}
