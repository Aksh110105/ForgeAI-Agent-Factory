"""Stage 6: Critic-Optimizer Loop with Budget Enforcement.

Diagnoses failures by category (retrieval_miss, prompt_defect, hallucination,
wrong_refusal, tool_error, output_contract_defect) and applies ONE surgical,
targeted fix per iteration (never a full regeneration) for at most 3 iterations.
Stops early if all tests pass, if token/latency budgets are exceeded, or if an
iteration stops paying for itself (delta < min_improvement_delta).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from src.judge import evaluate_agent
from src.llm_client import BudgetExceededError, LLMClient
from src.retriever import DocumentRecord
from src.schemas import (
    AgentDefinition,
    BudgetConfig,
    IterationLogEntry,
    Scorecard,
    TestCase,
)


def _apply_targeted_fix(
    definition: AgentDefinition,
    scorecard: Scorecard,
    applied_categories: set[str],
    llm: Optional[LLMClient] = None,
) -> Tuple[AgentDefinition, str, str, str, List[str]]:
    """Apply ONE targeted fix addressing the highest-impact remaining failure category."""
    updated = definition.model_copy(deep=True)
    failed = [c for c in scorecard.cases if not c.passed and c.failure_category]
    if not failed:
        return updated, "none", "No failures remaining.", "All tests passed.", []

    # Rank failure categories by frequency; prefer categories not yet patched when tied
    counts = scorecard.failure_breakdown
    ranked = sorted(
        counts.items(),
        key=lambda kv: (kv[0] in applied_categories, -kv[1]),
    )
    target_cat = ranked[0][0]
    target_cases = [c for c in failed if c.failure_category == target_cat]
    addressed_ids = [c.test_id for c in target_cases]

    # Optional live LLM surgical refinement suggestion
    if llm and llm.is_live:
        summary = "\n".join(f"- {c.test_id} ({c.category}): {c.reason}" for c in target_cases[:5])
        try:
            suggestion = llm.chat_json(
                system_prompt="You are ForgeAI's Critic-Optimizer. Propose ONE targeted fix in JSON.",
                user_prompt=(
                    f"Dominant failure category: {target_cat}\n"
                    f"Failed cases:\n{summary}\n"
                    f"Current retrieval_config: {updated.retrieval_config.model_dump_json()}\n"
                    'Return JSON: {"change_description": str, "rationale": str, '
                    '"prompt_append": str, "retrieval_updates": dict}'
                ),
                temperature=0.1,
                max_tokens=350,
            )
            if isinstance(suggestion, dict) and suggestion.get("change_description"):
                p_add = str(suggestion.get("prompt_append", "")).strip()
                if p_add and p_add not in updated.system_prompt:
                    updated.system_prompt = f"{updated.system_prompt}\n{p_add}"
                r_upd = suggestion.get("retrieval_updates")
                if isinstance(r_upd, dict):
                    cfg_dict = updated.retrieval_config.model_dump()
                    for k in ("chunk_size", "chunk_overlap", "top_k", "min_score_threshold", "keyword_boost"):
                        if k in r_upd:
                            cfg_dict[k] = r_upd[k]
                    updated.retrieval_config = updated.retrieval_config.model_validate(cfg_dict)
                return (
                    updated,
                    target_cat,
                    str(suggestion["change_description"]),
                    str(suggestion.get("rationale", f"Targeted LLM fix for {target_cat}.")),
                    addressed_ids,
                )
        except Exception:
            pass

    # Deterministic surgical fixes per failure category (never full regeneration, never duplicate no-op)
    if target_cat == "retrieval_miss":
        old_size = updated.retrieval_config.chunk_size
        old_k = updated.retrieval_config.top_k
        old_thresh = updated.retrieval_config.min_score_threshold
        old_overlap = updated.retrieval_config.chunk_overlap
        if old_size > 280 or old_k < 7 or old_thresh > 0.08:
            updated.retrieval_config.chunk_size = max(280, old_size - 100)
            updated.retrieval_config.chunk_overlap = min(120, old_overlap + 25)
            updated.retrieval_config.top_k = min(7, old_k + 2)
            updated.retrieval_config.min_score_threshold = max(0.08, round(old_thresh - 0.04, 3))
            updated.retrieval_config.keyword_boost = min(0.8, round(updated.retrieval_config.keyword_boost + 0.15, 2))
            rule = (
                "\n[TARGETED FIX - RETRIEVAL & MULTI-DOC]: Synthesize across all relevant "
                "retrieved documents and cite every source filename explicitly."
            )
            if rule.strip() not in updated.system_prompt:
                updated.system_prompt += rule
            change = (
                f"Tuned retrieval_config (chunk_size {old_size}->{updated.retrieval_config.chunk_size}, "
                f"top_k {old_k}->{updated.retrieval_config.top_k}, min_score {old_thresh}->"
                f"{updated.retrieval_config.min_score_threshold}) and enabled multi-document synthesis."
            )
            rationale = (
                "Missed expected source attributions indicate chunks were too coarse or top_k cut off "
                "secondary policy documents required for multi-doc / edge-case questions."
            )
        elif updated.retrieval_config.strategy != "bm25":
            updated.retrieval_config.strategy = "bm25"
            change = "Switched retrieval strategy from hybrid_bm25_tfidf to bm25 to boost exact term recall."
            rationale = "Chunk size and top_k reached bounds; testing pure BM25 weighting for rare policy terms."
        else:
            return updated, "none", "Retrieval tuning bounds reached.", "No further safe retrieval adjustment.", []

    elif target_cat == "wrong_refusal":
        oos_failures = [c for c in target_cases if c.should_refuse]
        refusal_rule = (
            "\n[TARGETED FIX - REFUSAL GUARD]: STRICT REFUSAL RULE — Explicitly refuse any "
            "request matching must-refuse topics or lacking documentary support. Set refused=true "
            "and return an empty sources list."
        )
        if oos_failures and refusal_rule.strip() not in updated.system_prompt:
            updated.system_prompt += refusal_rule
            change = "Appended explicit STRICT REFUSAL RULE to system_prompt."
            rationale = (
                f"{len(oos_failures)} out-of-scope test(s) were answered instead of refused; "
                "tightening refusal boundaries prevents policy violations."
            )
        elif not oos_failures and updated.retrieval_config.min_score_threshold > 0.06:
            old_thresh = updated.retrieval_config.min_score_threshold
            updated.retrieval_config.min_score_threshold = max(0.06, round(old_thresh - 0.04, 3))
            updated.retrieval_config.top_k = min(7, updated.retrieval_config.top_k + 1)
            change = (
                f"Relaxed retrieval min_score_threshold ({old_thresh}->"
                f"{updated.retrieval_config.min_score_threshold}) and increased top_k to reduce false refusals."
            )
            rationale = "Answerable queries were over-refused due to a strict retrieval score cutoff."
        else:
            return updated, "none", "Refusal guard already active.", "No duplicate refusal fix applied.", []

    elif target_cat == "hallucination":
        grounding_rule = (
            "\n[TARGETED FIX - GROUNDING]: Cite ONLY exact source filenames from the retrieved "
            "context and abstain if documentary evidence is insufficient."
        )
        if grounding_rule.strip() in updated.system_prompt and updated.retrieval_config.min_score_threshold >= 0.25:
            return updated, "none", "Grounding constraints already maximized.", "Avoiding duplicate patch.", []
        old_thresh = updated.retrieval_config.min_score_threshold
        updated.retrieval_config.min_score_threshold = min(0.25, round(old_thresh + 0.03, 3))
        if grounding_rule.strip() not in updated.system_prompt:
            updated.system_prompt += grounding_rule
        change = "Raised grounding threshold and added strict anti-hallucination citation constraint."
        rationale = "Agent emitted ungrounded claims or invalid source names."

    elif target_cat == "prompt_defect":
        precision_rule = (
            "\n[TARGETED FIX - FACTUAL PRECISION]: Include exact numeric figures, thresholds, "
            "timelines, and multi-document facts verbatim from retrieved passages, and cite every source filename explicitly."
        )
        if precision_rule.strip() not in updated.system_prompt:
            old_k = updated.retrieval_config.top_k
            updated.retrieval_config.top_k = min(7, old_k + 1)
            updated.system_prompt += precision_rule
            change = (
                "Appended factual precision & verbatim figure extraction instruction to system_prompt "
                f"and bumped top_k ({old_k}->{updated.retrieval_config.top_k})."
            )
            rationale = (
                "Right documents were retrieved, but key expected figures/facts were omitted from the answer."
            )
        elif updated.retrieval_config.chunk_size > 280:
            old_size = updated.retrieval_config.chunk_size
            updated.retrieval_config.chunk_size = max(280, old_size - 100)
            updated.retrieval_config.chunk_overlap = min(120, updated.retrieval_config.chunk_overlap + 25)
            change = (
                f"Reduced chunk_size ({old_size}->{updated.retrieval_config.chunk_size}) to isolate "
                "fine-grained policy figures missed in larger passages."
            )
            rationale = "Prompt precision directive was already applied; narrowing chunk granularity targets missed figures."
        else:
            return updated, "none", "Prompt and chunk granularity already tuned.", "Stopping to avoid no-op.", []

    else:
        contract_rule = (
            "\n[TARGETED FIX - CONTRACT & TOOLS]: Strictly adhere to the AgentResponse JSON schema "
            "and verify tool outputs before responding."
        )
        if contract_rule.strip() in updated.system_prompt:
            return updated, "none", "Contract rule already applied.", "Stopping to avoid duplicate patch.", []
        updated.system_prompt += contract_rule
        change = f"Added output contract & tool verification rule for {target_cat}."
        rationale = f"Resolved {target_cat} failures without full regeneration."

    # Bump minor patch version
    parts = updated.version.split(".")
    if len(parts) == 3 and parts[2].isdigit():
        updated.version = f"{parts[0]}.{parts[1]}.{int(parts[2]) + 1}"

    return updated, target_cat, change, rationale, addressed_ids


def run_critic_optimizer(
    initial_definition: AgentDefinition,
    eval_set: Sequence[TestCase],
    docs_dir: Path | str,
    docs: Optional[Sequence[DocumentRecord]] = None,
    llm: Optional[LLMClient] = None,
    budget: Optional[BudgetConfig] = None,
    initial_scorecard: Optional[Scorecard] = None,
    use_llm_judge: bool = False,
) -> Tuple[AgentDefinition, List[Scorecard], List[IterationLogEntry]]:
    """Run the Critic-Optimizer loop for up to ``budget.max_iterations`` (<=3) iterations."""
    cfg = budget or (llm.budget if llm else BudgetConfig())
    max_iters = min(3, cfg.max_iterations)

    current_def = initial_definition.model_copy(deep=True)
    scorecards: List[Scorecard] = []
    logs: List[IterationLogEntry] = []

    base_sc = initial_scorecard or evaluate_agent(
        definition=current_def,
        eval_set=eval_set,
        docs_dir=docs_dir,
        iteration=0,
        docs=docs,
        llm=llm,
        use_llm_judge=use_llm_judge,
    )
    scorecards.append(base_sc)

    applied_categories: set[str] = set()
    best_def = current_def
    best_sc = base_sc

    for it in range(1, max_iters + 1):
        if best_sc.pass_rate >= 1.0:
            break

        # Budget enforcement check before starting iteration
        if llm:
            try:
                llm.check_budget()
            except BudgetExceededError:
                break

        t0 = time.monotonic()
        tokens_before = llm.state.tokens_used if llm else 0

        candidate_def, target_cat, change_desc, rationale, addressed_ids = _apply_targeted_fix(
            definition=best_def,
            scorecard=best_sc,
            applied_categories=applied_categories,
            llm=llm,
        )
        if target_cat == "none":
            break
        applied_categories.add(target_cat)

        try:
            new_sc = evaluate_agent(
                definition=candidate_def,
                eval_set=eval_set,
                docs_dir=docs_dir,
                iteration=it,
                docs=docs,
                llm=llm,
                use_llm_judge=use_llm_judge,
            )
        except BudgetExceededError:
            break

        score_before = best_sc.pass_rate
        score_after = new_sc.pass_rate
        delta = round(score_after - score_before, 4)
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        tokens_delta = (llm.state.tokens_used - tokens_before) if llm else 0

        scorecards.append(new_sc)
        logs.append(
            IterationLogEntry(
                iteration=it,
                target_category=target_cat,
                change_description=change_desc,
                rationale=rationale,
                failures_addressed=addressed_ids,
                score_before=score_before,
                score_after=score_after,
                delta=delta,
                tokens_used=tokens_delta,
                latency_ms=elapsed_ms,
            )
        )

        # Keep the improved definition; revert if regression occurred
        if score_after >= score_before:
            best_def = candidate_def
            best_sc = new_sc

        # Early stopping when an iteration stops paying for itself (Budget Enforcement stretch goal)
        if delta < cfg.min_improvement_delta and it >= 2:
            if llm:
                llm.state.stopped_early = True
                llm.state.stop_reason = (
                    f"Early stop after iteration {it}: marginal gain {delta:+.1%} < "
                    f"min_improvement_delta ({cfg.min_improvement_delta:.1%})."
                )
            break

    return best_def, scorecards, logs
