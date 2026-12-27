use super::*;

use std::sync::atomic::{AtomicU64, Ordering};

/// Turns between two enrichment runs.
const INTERVAL: u64 = 50;

/// Contradictions settled in one run.
const SETTLE_PER_RUN: usize = 50;

/// Changes looked at in one run, latest first. Each takes two calls and one
/// more for every memory that looks doubtful.
const TRACE_PER_RUN: usize = 10;

/// How far enrichment is. Counted here and not by the engine, which goes by
/// turn numbers: those start again in every session.
#[derive(Default)]
pub(crate) struct Progress {
    /// Turns since the last run; loaded from the database the first time.
    turns: tokio::sync::OnceCell<AtomicU64>,
    running: Mutex<()>,
}

impl MenteDbServer {
    /// Count a stored turn, and every so often run the engine's enrichment
    /// (extraction, entity linking, community detection, user model) in the
    /// background. Does nothing until a language model is configured.
    pub(super) async fn count_turn_for_enrichment(&self) {
        if self.llm().is_none() {
            return;
        }
        let turns = self
            .enrichment
            .turns
            .get_or_init(|| async {
                AtomicU64::new(self.db.all_enrichment_candidates().len() as u64)
            })
            .await;
        if turns.fetch_add(1, Ordering::Relaxed) + 1 < INTERVAL {
            return;
        }
        turns.store(0, Ordering::Relaxed);
        let server = self.clone();
        tokio::spawn(async move { crate::daemon::apart(server.enrich()).await });
    }

    async fn enrich(&self) {
        let Ok(_one) = self.enrichment.running.try_lock() else {
            return;
        };
        let Some(llm) = self.llm() else { return };
        let _busy = self.activity.begin();
        // The engine takes everything stored after this mark next time.
        let started = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        let result = mentedb::enrichment::run_enrichment(
            &self.db,
            llm.extraction.clone(),
            self.embedding_provider.as_ref(),
            Some(&llm.service),
            started,
            false,
        )
        .await;
        self.settle_contradictions(SETTLE_PER_RUN).await;
        self.trace_changes(TRACE_PER_RUN).await;
        if let Err(e) = self.db.flush() {
            tracing::warn!(error = %e, "post-enrichment flush failed");
        }
        tracing::info!(
            stored = result.memories_stored,
            edges = result.edges_created,
            entities = result.entities_extracted,
            communities = result.communities_created,
            user_model = result.user_model_updated,
            "enrichment complete"
        );
    }
}
