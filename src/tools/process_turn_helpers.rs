use super::*;
use mentedb::process_turn::ProcessTurnResult;

/// Contradictions settled after one turn; the rest wait for the next one.
const SETTLE_PER_TURN: usize = 4;

// ── LLM enrichment methods layered on top of engine process_turn ──

impl MenteDbServer {
    /// Entity resolution via LLM (normalizes names across memories).
    pub(super) async fn resolve_entities_llm(&self, conversation: &str) -> u32 {
        let Some(llm) = self.llm() else {
            return 0;
        };
        let words: Vec<String> = conversation
            .split_whitespace()
            .filter(|w| w.len() >= 3 && w.chars().next().is_some_and(|c| c.is_uppercase()))
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
            .filter(|w| !w.is_empty())
            .collect();

        if words.is_empty() {
            return 0;
        }

        let candidates: Vec<mentedb_cognitive::EntityCandidate> = words
            .iter()
            .map(|w| mentedb_cognitive::EntityCandidate {
                name: w.clone(),
                context: Some(conversation.to_string()),
                memory_id: None,
            })
            .collect();
        match llm.service.resolve_entities(&candidates).await {
            Ok(groups) => {
                let count = groups.len() as u32;
                tracing::debug!(groups = groups.len(), "entity resolution complete");
                count
            }
            Err(e) => {
                tracing::debug!(error = %e, "entity resolution failed");
                0
            }
        }
    }

    /// Settle the contradictions this turn brought up, together with any that
    /// were left open before it: the model reads both memories and says which
    /// one to believe, and the engine closes the other. Returns how many were
    /// settled.
    pub(super) async fn verify_contradictions_llm(&self, result: &ProcessTurnResult) -> u32 {
        if result.contradiction_count == 0 {
            return 0;
        }
        self.settle_contradictions(SETTLE_PER_TURN).await
    }

    /// Settle up to `limit` open contradictions, oldest first. Does nothing
    /// until a language model is configured.
    pub(super) async fn settle_contradictions(&self, limit: usize) -> u32 {
        let Some(llm) = self.llm() else {
            return 0;
        };
        let judge = match HttpExtractionProvider::new(llm.extraction.clone()) {
            Ok(provider) => ExtractionLlmJudge::new(provider),
            Err(e) => {
                tracing::warn!(error = %e, "contradictions were not settled");
                return 0;
            }
        };
        match self.db.settle_conflicts_with_llm(judge, limit).await {
            Ok((0, _)) => 0,
            Ok((settled, failed)) => {
                if let Err(e) = self.db.save_rechecked() {
                    tracing::warn!(error = %e, "could not save settled contradictions");
                }
                tracing::info!(settled, failed, "contradictions settled");
                settled as u32
            }
            Err(e) => {
                tracing::warn!(error = %e, "contradictions were not settled");
                0
            }
        }
    }
}
