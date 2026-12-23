//! Reminders: things the user wants brought up or done later. The engine calls
//! them intentions and decides when one comes up; here they are saved, listed
//! and changed.

use super::*;

use chrono::{DateTime, Local, NaiveDate, NaiveDateTime, SecondsFormat, TimeZone};
use mentedb::{Intention, IntentionChange};

use crate::remind::{ListRemindersRequest, Remind, UpdateReminderRequest};

/// A time of day for a reminder that names only the day.
const MORNING: u32 = 9;
/// Where a bare day ends for a reminder that is pointless after it.
const EVENING: u32 = 23;

/// Microseconds for a time an assistant wrote. Without an offset it is meant on
/// the clock of this machine, and a bare day is at `hour`.
fn micros(text: &str, hour: u32) -> Option<u64> {
    let text = text.trim();
    let at = if let Ok(t) = DateTime::parse_from_rfc3339(text) {
        t.timestamp_micros()
    } else {
        let local = match text.parse::<NaiveDate>() {
            Ok(day) => day.and_hms_opt(hour, 0, 0)?,
            Err(_) => ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M"]
                .iter()
                .find_map(|f| NaiveDateTime::parse_from_str(text, f).ok())?,
        };
        // Twice on the clock when it is set back: the first. Skipped when it is
        // set forward: an hour later is there.
        let local = Local.from_local_datetime(&local).earliest().or_else(|| {
            Local
                .from_local_datetime(&(local + chrono::TimeDelta::hours(1)))
                .earliest()
        })?;
        local.timestamp_micros()
    };
    u64::try_from(at).ok()
}

/// When a memory was said or learned, as a caller wrote it.
pub(crate) fn past_time(text: &str) -> Result<u64, String> {
    micros(text, 0).ok_or_else(|| {
        "date must be a time such as 2026-01-31 or 2026-01-31T09:30:00+01:00".to_string()
    })
}

/// A time as this machine's clock shows it, with its offset.
pub(crate) fn time_here(us: u64) -> String {
    i64::try_from(us)
        .ok()
        .and_then(DateTime::from_timestamp_micros)
        .map(|t| {
            t.with_timezone(&Local)
                .to_rfc3339_opts(SecondsFormat::Secs, false)
        })
        .unwrap_or_default()
}

fn due(remind: &Remind) -> Result<Option<u64>, String> {
    match remind
        .due
        .as_deref()
        .map(str::trim)
        .filter(|d| !d.is_empty())
    {
        None => Ok(None),
        Some(text) => micros(text, MORNING)
            .map(Some)
            .ok_or_else(|| format!("due '{text}' is no time such as 2026-01-31T09:30:00")),
    }
}

fn moments(remind: &Remind) -> Vec<String> {
    super::facts::situations(remind.moments.as_deref().unwrap_or_default())
}

/// The intention a new reminder starts as, and the messages that tell of its
/// moment.
pub(crate) fn intention(remind: &Remind) -> Result<(Intention, Vec<String>), String> {
    let when = remind
        .when
        .as_deref()
        .map(str::trim)
        .filter(|w| !w.is_empty())
        .map(String::from);
    let due = due(remind)?;
    if when.is_none() && due.is_none() {
        return Err("remind needs a when or a due".to_string());
    }
    let intention = Intention {
        when,
        due,
        expires: remind.expires.as_deref().and_then(|t| micros(t, EVENING)),
        ..Intention::default()
    };
    Ok((intention, moments(remind)))
}

/// What a request says became of a reminder.
pub(crate) fn change(state: &str, remind: Option<&Remind>) -> Result<IntentionChange, String> {
    let none = Remind::default();
    let remind = remind.unwrap_or(&none);
    let when = remind.when.as_deref().map(|w| w.trim().to_string());
    IntentionChange::from_words(state, when, due(remind)?, moments(remind)).map_err(String::from)
}

/// Say on a memory's JSON that it is a reminder, and for when. Other memories
/// stay as they are.
pub(crate) fn add(node: &MemoryNode, item: &mut serde_json::Value) {
    if let Some(i) = &node.intention {
        item["reminder"] = json!({
            "state": i.state_at(super::hook_support::now_us()).as_str(),
            "when": i.when,
            "due": i.due.map(time_here),
            "times_shown": i.shown_count,
        });
    }
}

/// A reminder as the tools return it.
pub(crate) fn view(node: &MemoryNode) -> serde_json::Value {
    let mut item = json!({
        "id": node.id.to_string(),
        "content": node.content,
    });
    add_when_and_who(node, &mut item);
    item
}

#[rmcp::tool_router(router = tool_router_reminders, vis = "pub")]
impl MenteDbServer {
    #[rmcp::tool(
        description = "What the user asked to be reminded of and is not done yet: what is to be done, and the time or the moment it is for. Use it when they ask what is open or what they wanted to do later."
    )]
    async fn list_reminders(
        &self,
        Parameters(req): Parameters<ListRemindersRequest>,
    ) -> Result<CallToolResult, McpError> {
        let found: Vec<serde_json::Value> = self
            .db
            .intentions(None, None, req.closed.unwrap_or(false))
            .iter()
            .map(view)
            .collect();
        Ok(CallToolResult::success(vec![ContentBlock::text(
            json!({ "reminders": found }).to_string(),
        )]))
    }

    #[rmcp::tool(
        description = "Say what became of a reminder: done once the thing itself has been done, cancelled when the user does not want it any more, moved for another time or moment, waiting to open one again that was closed by mistake. Until then it comes up again each time its moment comes. Having shown it is not done."
    )]
    async fn update_reminder(
        &self,
        Parameters(req): Parameters<UpdateReminderRequest>,
    ) -> Result<CallToolResult, McpError> {
        let changed = parse_uuid(req.id.trim())
            .map(MemoryId)
            .and_then(|id| Ok((id, change(&req.state, req.remind.as_ref())?)))
            .and_then(|(id, change)| self.change_reminder(id, &change));
        match changed {
            Ok(node) => Ok(CallToolResult::success(vec![ContentBlock::text(
                json!({ "reminder": view(&node) }).to_string(),
            )])),
            Err(e) => error_result(&e),
        }
    }
}

impl MenteDbServer {
    pub(crate) fn change_reminder(
        &self,
        id: MemoryId,
        change: &IntentionChange,
    ) -> Result<MemoryNode, String> {
        match self.db.get_memory(id) {
            Ok(node) if node.intention.is_some() => self
                .db
                .change_intention(id, change)
                .map_err(|e| format!("Failed to change the reminder: {e}")),
            _ => Err(format!("{id} is not a reminder. See list_reminders")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_without_an_offset_are_on_this_clock() {
        assert_eq!(
            micros("2026-02-02T02:40:00Z", MORNING),
            Some(1_770_000_000_000_000)
        );
        let here = micros("2026-02-02", MORNING).unwrap();
        assert!(time_here(here).starts_with("2026-02-02T09:00:00"));
        assert_eq!(
            micros(&time_here(here), MORNING),
            Some(here),
            "what is printed reads back"
        );
        assert_eq!(micros("2026-02-02 09:00", EVENING), Some(here));
        assert_eq!(micros("next week", MORNING), None);
    }

    #[test]
    fn a_reminder_needs_a_moment_or_a_time() {
        let r = |v: serde_json::Value| serde_json::from_value::<Remind>(v).unwrap();
        assert!(intention(&r(json!({ "when": " " }))).is_err());
        assert!(intention(&r(json!({ "when": "x", "due": "soon" }))).is_err());
        let (i, moments) = intention(&r(json!({
            "when": "the release is out", "moments": ["we shipped it", "no"]
        })))
        .unwrap();
        assert_eq!(i.when.as_deref(), Some("the release is out"));
        assert_eq!(moments, ["we shipped it"]);
        assert!(change("moved", None).is_err());
        assert!(change("shown", None).is_err());
        assert!(change("done", None).is_ok());
    }
}
