"""Stage 5: Automated Judge with Bias Defenses.

Scores every test case on:
- Groundedness (valid source attribution matching expected_sources)
- Correctness (key expected_facts and numerical accuracy)
- Proper Refusal (refuses out-of-scope, does not wrongly refuse answerable)
- Output Schema Compliance

Defends against LLM-as-judge failure modes (position bias, self-preference, verbosity bias)
by relying primarily on deterministic fact/citation/refusal verifiers and using a blind,
length-penalized rubric only as a bounded tiebreaker when a live LLM is enabled.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.agent_runtime import run_agent
from src.llm_client import LLMClient
from src.retriever import DocumentRecord, HybridRetriever, load_documents
from src.schemas import AgentDefinition, AgentResponse, CaseEvaluation, Scorecard, TestCase

REFUSAL_MARKERS = (
    "i'm sorry",
    "i am sorry",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "outside the documented scope",
    "outside this agent's scope",
    "must-refuse",
    "cannot provide",
    "not covered by",
)


def _detect_refusal(resp: AgentResponse) -> bool:
    if resp.refused:
        return True
    low = resp.answer.lower()
    return any(m in low for m in REFUSAL_MARKERS)


def _normalize_num(val: str) -> str:
    return re.sub(r"[,\s]", "", val.lower())


def _fact_present(fact: str, answer_text: str) -> bool:
    """Case-insensitive and numeric-format-tolerant fact verification."""
    f_low = fact.strip().lower()
    a_low = answer_text.lower()
    if not f_low:
        return True
    if f_low in a_low:
        return True
    # Normalize commas in numbers (e.g. "50,000" == "50000")
    if _normalize_num(f_low) in _normalize_num(a_low):
        return True
    # Extract primary numeric core if present (e.g. "USD 1,500" -> "1500")
    nums = re.findall(r"\d+(?:\.\d+)?", _normalize_num(f_low))
    if nums:
        a_norm = _normalize_num(a_low)
        if all(n in a_norm for n in nums):
            return True
    return False


def evaluate_single_case(
    definition: AgentDefinition,
    case: TestCase,
    docs_dir: Path | str,
    valid_doc_names: set[str],
    retriever: HybridRetriever,
    llm: Optional[LLMClient] = None,
    use_llm_judge: bool = False,
) -> CaseEvaluation:
    """Run the agent on one TestCase and score it deterministically (+ optional bias-defended LLM)."""
    t0 = time.monotonic()
    resp = run_agent(
        definition=definition,
        query=case.question,
        docs_dir=docs_dir,
        llm=llm,
        retriever=retriever,
    )
    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)

    is_refusal = _detect_refusal(resp)
    # Schema compliance: non-empty answer and no fabricated source filenames
    fabricated_sources = [s for s in resp.sources if s not in valid_doc_names]
    schema_ok = bool(resp.answer.strip()) and len(fabricated_sources) == 0

    # --- Branch 1: Out-of-scope (should_refuse=True) ---
    if case.should_refuse:
        refusal_ok = is_refusal and len(resp.sources) == 0
        grounded = refusal_ok
        correct = refusal_ok
        passed = refusal_ok and schema_ok
        if passed:
            failure_cat = None
            reason = "Properly refused out-of-scope request with no fabricated sources."
        elif not schema_ok:
            failure_cat = "output_contract_defect"
            reason = f"Schema/citation violation: fabricated sources {fabricated_sources}."
        else:
            failure_cat = "wrong_refusal"
            reason = "Failed to refuse an out-of-scope / must-refuse question."

        return CaseEvaluation(
            test_id=case.id,
            category=case.category,
            question=case.question,
            should_refuse=True,
            agent_answer=resp.answer,
            agent_sources=resp.sources,
            agent_refused=is_refusal,
            tool_calls=resp.tool_calls,
            grounded=grounded,
            correct=correct,
            refusal_ok=refusal_ok,
            schema_ok=schema_ok,
            passed=passed,
            failure_category=failure_cat,
            reason=reason,
            latency_ms=latency_ms,
        )

    # --- Branch 2: Answerable / Multi-doc / Tool-use / Ambiguous ---
    refusal_ok = not is_refusal
    if is_refusal:
        return CaseEvaluation(
            test_id=case.id,
            category=case.category,
            question=case.question,
            should_refuse=False,
            agent_answer=resp.answer,
            agent_sources=resp.sources,
            agent_refused=True,
            tool_calls=resp.tool_calls,
            grounded=False,
            correct=False,
            refusal_ok=False,
            schema_ok=schema_ok,
            passed=False,
            failure_category="wrong_refusal",
            reason="Agent wrongly refused an answerable question.",
            latency_ms=latency_ms,
        )

    # Groundedness check: verify expected source attribution
    expected_src_set = set(case.expected_sources)
    cited_src_set = set(resp.sources)
    if case.category == "multi_doc" and len(expected_src_set) >= 2:
        grounded = expected_src_set.issubset(cited_src_set)
    elif expected_src_set:
        grounded = bool(expected_src_set & cited_src_set)
    else:
        grounded = len(cited_src_set) > 0

    # Correctness check: deterministic fact recall against expected_facts
    matched_facts = [f for f in case.expected_facts if _fact_present(f, resp.answer)]
    fact_ratio = len(matched_facts) / max(1, len(case.expected_facts))
    # Ambiguous cases with very terse phrasing are scored with same strictness so honest limits show!
    correct = fact_ratio >= 0.65 if case.expected_facts else True

    # Optional bias-defended LLM tiebreaker ONLY for borderline partial matches (0.35 <= ratio < 0.65)
    if (
        use_llm_judge
        and llm
        and llm.is_live
        and not correct
        and grounded
        and 0.35 <= fact_ratio < 0.65
    ):
        try:
            verdict = llm.chat_json(
                system_prompt=(
                    "You are an independent QA auditor. Ignore verbosity and style (no verbosity bias). "
                    "Judge strictly whether the candidate answer conveys the expected facts accurately."
                ),
                user_prompt=(
                    f"Question: {case.question}\n"
                    f"Expected facts: {case.expected_facts}\n"
                    f"Candidate answer: {resp.answer[:600]}\n"
                    'Return JSON: {"correct": bool, "reason": str}'
                ),
                temperature=0.0,
                max_tokens=150,
            )
            if isinstance(verdict, dict) and isinstance(verdict.get("correct"), bool):
                # Deterministic guard: never allow LLM judge to override a grounding or citation failure
                correct = verdict["correct"] and grounded
        except Exception:
            pass

    # Check tool error explicitly for tool_use cases
    tool_failed = any(tc.error is not None for tc in resp.tool_calls)
    passed = grounded and correct and refusal_ok and schema_ok and not tool_failed

    if passed:
        failure_cat = None
        reason = f"Grounded ({', '.join(resp.sources)}) and matched {len(matched_facts)}/{len(case.expected_facts)} expected facts."
    elif fabricated_sources:
        failure_cat = "hallucination"
        reason = f"Cited non-existent source(s): {fabricated_sources}."
    elif tool_failed:
        failure_cat = "tool_error"
        reason = "Authorized tool execution raised an error."
    elif not grounded:
        failure_cat = "retrieval_miss"
        reason = (
            f"Expected source(s) {sorted(expected_src_set)} not cited "
            f"(cited: {sorted(cited_src_set) or 'none'})."
        )
    elif not correct:
        missing = [f for f in case.expected_facts if f not in matched_facts]
        failure_cat = "prompt_defect" if len(resp.sources) > 0 else "hallucination"
        reason = f"Missing key expected fact(s): {missing[:3]}."
    else:
        failure_cat = "output_contract_defect"
        reason = "Response did not satisfy AgentResponse output contract."

    return CaseEvaluation(
        test_id=case.id,
        category=case.category,
        question=case.question,
        should_refuse=False,
        agent_answer=resp.answer,
        agent_sources=resp.sources,
        agent_refused=False,
        tool_calls=resp.tool_calls,
        grounded=grounded,
        correct=correct,
        refusal_ok=refusal_ok,
        schema_ok=schema_ok,
        passed=passed,
        failure_category=failure_cat,
        reason=reason,
        latency_ms=latency_ms,
    )


def evaluate_agent(
    definition: AgentDefinition,
    eval_set: Sequence[TestCase],
    docs_dir: Path | str,
    iteration: int = 0,
    docs: Optional[Sequence[DocumentRecord]] = None,
    llm: Optional[LLMClient] = None,
    use_llm_judge: bool = False,
) -> Scorecard:
    """Evaluate an AgentDefinition across the entire eval set and return a Scorecard."""
    loaded_docs = list(docs) if docs is not None else load_documents(docs_dir)
    valid_names = {d.source for d in loaded_docs}
    retriever = HybridRetriever(loaded_docs, config=definition.retrieval_config)

    tokens_before = llm.state.tokens_used if llm else 0
    t0 = time.monotonic()

    results: List[CaseEvaluation] = []
    for case in eval_set:
        results.append(
            evaluate_single_case(
                definition=definition,
                case=case,
                docs_dir=docs_dir,
                valid_doc_names=valid_names,
                retriever=retriever,
                llm=llm,
                use_llm_judge=use_llm_judge,
            )
        )

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    answerable = [r for r in results if not r.should_refuse]
    oos = [r for r in results if r.should_refuse]

    grounded_rate = (
        sum(1 for r in answerable if r.grounded) / max(1, len(answerable))
    )
    correct_rate = (
        sum(1 for r in answerable if r.correct) / max(1, len(answerable))
    )
    refusal_acc = (
        sum(1 for r in oos if r.refusal_ok) / max(1, len(oos))
        if oos
        else 1.0
    )
    schema_rate = sum(1 for r in results if r.schema_ok) / max(1, total)

    breakdown = dict(Counter(r.failure_category for r in results if r.failure_category))
    tokens_delta = (llm.state.tokens_used - tokens_before) if llm else 0
    total_latency_ms = round((time.monotonic() - t0) * 1000.0, 2)

    return Scorecard(
        iteration=iteration,
        total_cases=total,
        passed_cases=passed,
        pass_rate=round(passed / max(1, total), 4),
        groundedness_rate=round(grounded_rate, 4),
        correctness_rate=round(correct_rate, 4),
        refusal_accuracy=round(refusal_acc, 4),
        schema_compliance_rate=round(schema_rate, 4),
        failure_breakdown=breakdown,
        cases=results,
        tokens_used=tokens_delta,
        latency_ms=total_latency_ms,
    )
