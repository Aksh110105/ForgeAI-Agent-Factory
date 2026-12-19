"""Stage 6: Critic-Optimizer Loop with Targeted Fixes & Reversion Tracking.

Executes:
  Initial definition -> Evaluation -> Failure classification -> Targeted optimization
  -> Re-evaluation -> Final definition (maximum 3 iterations).

Key guarantees:
- Never regenerates the entire agent from scratch.
- Never modifies the golden evaluation set.
- Tracks every attempted patch signature so a reverted/failed fix is NEVER retried identically.
- Records original failure, category, diagnosis, exact change, rationale, targeted test IDs,
  score before/after, and whether the change was retained or reverted.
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


def _select_next_targeted_fix(
    definition: AgentDefinition,
    scorecard: Scorecard,
    tried_patches: set[str],
    llm: Optional[LLMClient] = None,
) -> Tuple[AgentDefinition, str, str, str, str, str, str, List[str]]:
    """Propose ONE distinct, surgical fix not yet tried in ``tried_patches``.

    Returns:
      (updated_def, patch_key, target_cat, original_failure, diagnosis, change_desc, rationale, addressed_ids)
    """
    updated = definition.model_copy(deep=True)
    failed = [c for c in scorecard.cases if not c.passed and c.failure_category]
    if not failed:
        return updated, "none", "none", "", "", "No failures remaining.", "All tests passed.", []

    # Sort failure categories by impact (highest count first)
    ranked_cats = sorted(scorecard.failure_breakdown.items(), key=lambda kv: -kv[1])

    for target_cat, _ in ranked_cats:
        target_cases = [c for c in failed if c.failure_category == target_cat]
        addressed_ids = [c.test_id for c in target_cases]
        orig_failure = "; ".join(f"{c.test_id} ({c.category}): {c.reason}" for c in target_cases[:3])

        # Optional live LLM targeted fix suggestion (only if not tried yet for this category)
        llm_key = f"{target_cat}:llm_surgical"
        if llm and llm.is_live and llm_key not in tried_patches:
            try:
                suggestion = llm.chat_json(
                    system_prompt="You are ForgeAI's Critic-Optimizer. Propose ONE surgical fix in JSON (never full regeneration).",
                    user_prompt=(
                        f"Dominant failure category: {target_cat}\n"
                        f"Failed cases:\n{orig_failure}\n"
                        f"Current retrieval_config: {updated.retrieval_config.model_dump_json()}\n"
                        "Rule: For prompt_defect, modify ONLY prompt_append (keep retrieval_updates empty {}). "
                        "Use retrieval_updates ONLY for retrieval_miss or context-window cutoffs.\n"
                        'Return JSON: {"diagnosis": str, "change_description": str, "rationale": str, '
                        '"prompt_append": str, "retrieval_updates": dict}'
                    ),
                    temperature=0.1,
                    max_tokens=380,
                )
                if isinstance(suggestion, dict) and suggestion.get("change_description"):
                    p_add = str(suggestion.get("prompt_append", "")).strip()
                    prompt_changed = False
                    if p_add and p_add not in updated.system_prompt:
                        updated.system_prompt = f"{updated.system_prompt}\n{p_add}"
                        prompt_changed = True
                    r_upd = suggestion.get("retrieval_updates")
                    retrieval_changed = False
                    if isinstance(r_upd, dict) and r_upd:
                        cfg_dict = updated.retrieval_config.model_dump()
                        before_cfg = dict(cfg_dict)
                        for k in ("chunk_size", "chunk_overlap", "top_k", "min_score_threshold", "keyword_boost"):
                            if k in r_upd:
                                cfg_dict[k] = r_upd[k]
                        if cfg_dict != before_cfg:
                            updated.retrieval_config = updated.retrieval_config.model_validate(cfg_dict)
                            retrieval_changed = True
                    # Accurately classify pure retrieval parameter changes as retrieval_miss
                    effective_cat = (
                        "retrieval_miss"
                        if (retrieval_changed and not prompt_changed and target_cat == "prompt_defect")
                        else target_cat
                    )
                    return (
                        updated,
                        llm_key,
                        effective_cat,
                        orig_failure,
                        str(suggestion.get("diagnosis", f"Live critic diagnosed {effective_cat}.")),
                        str(suggestion["change_description"]),
                        str(suggestion.get("rationale", f"Targeted LLM fix for {effective_cat}.")),
                        addressed_ids,
                    )
            except Exception:
                pass

        # Deterministic, escalating surgical fixes (strictly distinct patch keys)
        if target_cat == "retrieval_miss":
            # Patch A: Enable multi-document synthesis & bump top_k
            if "retrieval_miss:multidoc_topk" not in tried_patches:
                old_k = updated.retrieval_config.top_k
                updated.retrieval_config.top_k = min(7, old_k + 2)
                rule = (
                    "\n[TARGETED FIX - MULTI-DOC RETRIEVAL]: Synthesize across all relevant "
                    "retrieved documents when a question spans multiple documents and cite every source filename explicitly."
                )
                if rule.strip() not in updated.system_prompt:
                    updated.system_prompt += rule
                return (
                    updated,
                    "retrieval_miss:multidoc_topk",
                    target_cat,
                    orig_failure,
                    "Top-k cutoff and single-chunk synthesis dropped secondary source documents.",
                    f"Enabled multi-document synthesis directive and increased top_k ({old_k}->{updated.retrieval_config.top_k}).",
                    "Expanding top_k and enforcing multi-doc synthesis captures cross-document citations without disrupting chunk boundaries.",
                    addressed_ids,
                )

            # Patch B: Fine-grained chunking + relaxed threshold + higher keyword boost
            if "retrieval_miss:chunk_threshold" not in tried_patches and updated.retrieval_config.chunk_size > 280:
                old_size = updated.retrieval_config.chunk_size
                old_thresh = updated.retrieval_config.min_score_threshold
                updated.retrieval_config.chunk_size = max(280, old_size - 100)
                updated.retrieval_config.chunk_overlap = min(120, updated.retrieval_config.chunk_overlap + 25)
                updated.retrieval_config.min_score_threshold = max(0.08, round(old_thresh - 0.04, 3))
                updated.retrieval_config.keyword_boost = min(0.8, round(updated.retrieval_config.keyword_boost + 0.2, 2))
                return (
                    updated,
                    "retrieval_miss:chunk_threshold",
                    target_cat,
                    orig_failure,
                    "Coarse chunks diluted term density for specific policy clauses and ambiguous queries.",
                    (
                        f"Reduced chunk_size ({old_size}->{updated.retrieval_config.chunk_size}), "
                        f"lowered min_score_threshold ({old_thresh}->{updated.retrieval_config.min_score_threshold}), "
                        f"and boosted keyword_boost to {updated.retrieval_config.keyword_boost}."
                    ),
                    "Smaller overlapping chunks improve recall on short policy sentences and cross-section queries.",
                    addressed_ids,
                )

            # Patch C: Switch strategy to BM25
            if "retrieval_miss:bm25_strategy" not in tried_patches and updated.retrieval_config.strategy != "bm25":
                old_strat = updated.retrieval_config.strategy
                updated.retrieval_config.strategy = "bm25"
                return (
                    updated,
                    "retrieval_miss:bm25_strategy",
                    target_cat,
                    orig_failure,
                    "Hybrid TF-IDF weighting under-ranked exact rare policy terms.",
                    f"Switched retrieval strategy ({old_strat}->bm25).",
                    "Pure BM25 emphasizes rare domain tokens and length-normalized matches.",
                    addressed_ids,
                )

        elif target_cat == "prompt_defect":
            # Patch A (Prompt-only): Verbatim numeric/factual precision & explicit citations
            if "prompt_defect:precision_citation" not in tried_patches:
                rule = (
                    "\n[TARGETED FIX - FACTUAL PRECISION]: Synthesize across all relevant retrieved passages, "
                    "preserve exact numeric figures, thresholds, and timelines verbatim, and cite every source filename explicitly."
                )
                if rule.strip() not in updated.system_prompt:
                    updated.system_prompt += rule
                return (
                    updated,
                    "prompt_defect:precision_citation",
                    "prompt_defect",
                    orig_failure,
                    "Expected documents were retrieved, but key numeric figures or secondary facts were omitted.",
                    "Appended factual-precision & explicit-citation directive to system_prompt (retrieval_config unchanged).",
                    "Constraining the synthesis step to retain exact policy numbers directly targets missed atomic facts without altering retrieval.",
                    addressed_ids,
                )

            # Patch B (Prompt-only): Exact terminology & multi-passage synthesis constraint
            if "prompt_defect:terminology_retention" not in tried_patches:
                rule = (
                    "\n[TARGETED FIX - EXACT TERMINOLOGY]: When answering multi-document or policy nuance questions, "
                    "retain exact policy terminology, vendor names, and eligibility qualifiers verbatim from each cited source."
                )
                if rule.strip() not in updated.system_prompt:
                    updated.system_prompt += rule
                return (
                    updated,
                    "prompt_defect:terminology_retention",
                    "prompt_defect",
                    orig_failure,
                    "Answers paraphrased or dropped specific policy terms and qualifiers from retrieved context.",
                    "Appended exact-terminology & qualifier retention directive to system_prompt (retrieval_config unchanged).",
                    "Prevents lossy paraphrasing of key policy terms while keeping retrieval parameters isolated.",
                    addressed_ids,
                )

            # Patch C (Explicitly classified as retrieval_miss): Fine-grained chunking when prompt fixes are exhausted
            if "retrieval_miss:chunk_granularity" not in tried_patches and updated.retrieval_config.chunk_size > 280:
                old_size = updated.retrieval_config.chunk_size
                updated.retrieval_config.chunk_size = max(280, old_size - 100)
                updated.retrieval_config.chunk_overlap = min(120, updated.retrieval_config.chunk_overlap + 25)
                return (
                    updated,
                    "retrieval_miss:chunk_granularity",
                    "retrieval_miss",
                    orig_failure,
                    "Prompt-only fixes did not surface the target fact because it sat inside a coarse section chunk.",
                    f"Reduced chunk_size ({old_size}->{updated.retrieval_config.chunk_size}) with overlap {updated.retrieval_config.chunk_overlap}.",
                    "Reclassified as a retrieval granularity issue; tighter chunks isolate specific policy figures.",
                    addressed_ids,
                )

        elif target_cat == "wrong_refusal":
            oos_failures = [c for c in target_cases if c.should_refuse]
            if oos_failures and "wrong_refusal:strict_refusal" not in tried_patches:
                rule = (
                    "\n[TARGETED FIX - REFUSAL GUARD]: STRICT REFUSAL RULE — Explicitly refuse any "
                    "request matching must-refuse topics or lacking documentary support. Set refused=true "
                    "and return an empty sources list."
                )
                if rule.strip() not in updated.system_prompt:
                    updated.system_prompt += rule
                return (
                    updated,
                    "wrong_refusal:strict_refusal",
                    target_cat,
                    orig_failure,
                    f"{len(oos_failures)} out-of-scope test(s) were answered instead of refused.",
                    "Appended explicit STRICT REFUSAL RULE to system_prompt.",
                    "Tightening refusal guardrails stops policy violations on out-of-scope requests.",
                    addressed_ids,
                )
            if not oos_failures and "wrong_refusal:relax_threshold" not in tried_patches:
                old_thresh = updated.retrieval_config.min_score_threshold
                updated.retrieval_config.min_score_threshold = max(0.06, round(old_thresh - 0.04, 3))
                updated.retrieval_config.top_k = min(7, updated.retrieval_config.top_k + 1)
                return (
                    updated,
                    "wrong_refusal:relax_threshold",
                    target_cat,
                    orig_failure,
                    "Answerable queries (or false-refusal traps) were over-refused due to strict retrieval cutoff.",
                    f"Lowered min_score_threshold ({old_thresh}->{updated.retrieval_config.min_score_threshold}) and bumped top_k.",
                    "Reducing false abstentions restores recall on valid documented queries.",
                    addressed_ids,
                )

        elif target_cat == "hallucination" and "hallucination:strict_grounding" not in tried_patches:
            old_thresh = updated.retrieval_config.min_score_threshold
            updated.retrieval_config.min_score_threshold = min(0.24, round(old_thresh + 0.03, 3))
            rule = (
                "\n[TARGETED FIX - ANTI-HALLUCINATION]: Cite ONLY exact source filenames present in retrieved "
                "context and abstain when documentary evidence is insufficient."
            )
            if rule.strip() not in updated.system_prompt:
                updated.system_prompt += rule
            return (
                updated,
                "hallucination:strict_grounding",
                target_cat,
                orig_failure,
                "Agent produced ungrounded claims or invalid/fabricated citations.",
                f"Raised min_score_threshold ({old_thresh}->{updated.retrieval_config.min_score_threshold}) and added anti-hallucination citation constraint.",
                "Stricter grounding thresholds prevent fabricated sources and unsupported claims.",
                addressed_ids,
            )

        elif f"{target_cat}:contract_fix" not in tried_patches:
            rule = (
                "\n[TARGETED FIX - CONTRACT & TOOLS]: Strictly adhere to the AgentResponse JSON schema "
                "and verify authorized tool outputs before responding."
            )
            if rule.strip() not in updated.system_prompt:
                updated.system_prompt += rule
            return (
                updated,
                f"{target_cat}:contract_fix",
                target_cat,
                orig_failure,
                f"Failures classified under {target_cat}.",
                f"Appended output contract & tool verification rule for {target_cat}.",
                "Reinforces schema adherence and tool reliability without regenerating the prompt.",
                addressed_ids,
            )

    return updated, "none", "none", "", "", "No untried surgical fixes remain.", "Stopping to avoid repeating rejected patches.", []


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

    best_def = initial_definition.model_copy(deep=True)
    scorecards: List[Scorecard] = []
    logs: List[IterationLogEntry] = []

    base_sc = initial_scorecard or evaluate_agent(
        definition=best_def,
        eval_set=eval_set,
        docs_dir=docs_dir,
        iteration=0,
        docs=docs,
        llm=llm,
        use_llm_judge=use_llm_judge,
    )
    scorecards.append(base_sc)
    best_sc = base_sc

    tried_patches: set[str] = set()
    no_gain_streak = 0

    for it in range(1, max_iters + 1):
        if best_sc.pass_rate >= 1.0:
            break

        if llm:
            try:
                llm.check_budget()
            except BudgetExceededError:
                break

        t0 = time.monotonic()
        tokens_before = llm.state.tokens_used if llm else 0

        (
            candidate_def,
            patch_key,
            target_cat,
            orig_failure,
            diagnosis,
            change_desc,
            rationale,
            addressed_ids,
        ) = _select_next_targeted_fix(
            definition=best_def,
            scorecard=best_sc,
            tried_patches=tried_patches,
            llm=llm,
        )
        if patch_key == "none":
            if llm:
                llm.state.stopped_early = True
                llm.state.stop_reason = f"Stopped after iteration {it - 1}: no untried targeted fixes remain."
            break
        tried_patches.add(patch_key)

        # Bump patch version on candidate
        parts = candidate_def.version.split(".")
        if len(parts) == 3 and parts[2].isdigit():
            candidate_def.version = f"{parts[0]}.{parts[1]}.{int(parts[2]) + 1}"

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

        # Retain ONLY if overall pass rate improves, OR ties while improving groundedness/correctness
        improved_tiebreak = (
            score_after == score_before
            and (new_sc.groundedness_rate + new_sc.correctness_rate)
            > (best_sc.groundedness_rate + best_sc.correctness_rate)
        )
        retained = (score_after > score_before) or improved_tiebreak
        decision = "retained" if retained else "reverted"

        scorecards.append(new_sc)
        logs.append(
            IterationLogEntry(
                iteration=it,
                target_category=target_cat,
                original_failure=orig_failure,
                diagnosis=diagnosis,
                change_description=change_desc,
                rationale=rationale,
                failures_addressed=addressed_ids,
                score_before=score_before,
                score_after=score_after,
                delta=delta,
                retained=retained,
                decision=decision,
                tokens_used=tokens_delta,
                latency_ms=elapsed_ms,
            )
        )

        if retained:
            best_def = candidate_def
            best_sc = new_sc
            no_gain_streak = 0 if delta >= cfg.min_improvement_delta else no_gain_streak + 1
        else:
            no_gain_streak += 1

        if no_gain_streak >= 2:
            if llm:
                llm.state.stopped_early = True
                llm.state.stop_reason = (
                    f"Early stop after iteration {it}: 2 consecutive iterations below "
                    f"min_improvement_delta ({cfg.min_improvement_delta:.1%})."
                )
            break

    return best_def, scorecards, logs
