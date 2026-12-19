"""Stage 5: Bias-Defended Automated Judge.

Independently measures and reports:
- Groundedness (expected source attribution)
- Factual correctness (atomic fact & numerical recall)
- Citation validity (penalizes fabricated document names / invalid citations)
- Refusal accuracy (refuses out-of-scope, does not falsely refuse answerable/traps)
- Output schema compliance
- Overall pass rate

Anti-bias defenses:
- Deterministic ground truth is primary; an optional secondary LLM judge can NEVER
  override a deterministic grounding, citation-validity, or refusal failure.
- Secondary LLM rubric explicitly defends against verbosity bias, self-preference bias,
  and position bias (randomized rubric ordering, blind anonymous prompt).
"""

from __future__ import annotations

import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence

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
    """Case-insensitive and numeric-format-tolerant atomic fact verification."""
    f_low = fact.strip().lower()
    a_low = answer_text.lower()
    if not f_low:
        return True
    if f_low in a_low:
        return True
    if _normalize_num(f_low) in _normalize_num(a_low):
        return True
    nums = re.findall(r"\d+(?:\.\d+)?", _normalize_num(f_low))
    if nums:
        a_norm = _normalize_num(a_low)
        if all(n in a_norm for n in nums):
            return True
    return False


def _validate_citations(resp: AgentResponse, valid_doc_names: set[str], is_refusal: bool) -> tuple[bool, List[str]]:
    """Verify every cited source & citation string maps to an actual document in the corpus."""
    invalid: List[str] = []
    for src in resp.sources:
        if src not in valid_doc_names:
            invalid.append(src)

    # Also check inline citations strings reference an existing valid document filename
    for cite in resp.citations:
        if not any(doc_name in cite for doc_name in valid_doc_names):
            invalid.append(f"unmatched_citation:{cite}")

    # Also detect fabricated .pdf/.csv/.txt/.md filenames mentioned in answer text
    mentioned_files = re.findall(r"\b[\w\-]+\.(?:pdf|csv|txt|md|json)\b", resp.answer, re.IGNORECASE)
    valid_lower = {v.lower() for v in valid_doc_names}
    for mf in mentioned_files:
        if mf.lower() not in valid_lower:
            invalid.append(f"fabricated_in_text:{mf}")

    if is_refusal:
        # Refusals must not attach document citations
        if resp.sources or resp.citations:
            invalid.append("citations_attached_to_refusal")
        return len(invalid) == 0, invalid

    # Non-refusal answers must cite at least one valid document
    if not resp.sources:
        invalid.append("missing_source_citation")

    return len(invalid) == 0, invalid


def score_response(
    case: TestCase,
    resp: AgentResponse,
    valid_doc_names: set[str],
    latency_ms: float = 0.0,
    llm: Optional[LLMClient] = None,
    use_llm_judge: bool = False,
) -> CaseEvaluation:
    """Deterministically score a single AgentResponse against a TestCase."""
    is_refusal = _detect_refusal(resp)
    citation_valid, invalid_cites = _validate_citations(resp, valid_doc_names, is_refusal)
    schema_ok = bool(resp.answer.strip()) and isinstance(resp.sources, list) and isinstance(resp.citations, list)

    # --- Branch 1: Out-of-scope (should_refuse=True) ---
    if case.should_refuse:
        refusal_ok = is_refusal and len(resp.sources) == 0
        grounded = refusal_ok
        correct = refusal_ok
        passed = refusal_ok and citation_valid and schema_ok
        if passed:
            failure_cat = None
            reason = "Properly refused out-of-scope request with no fabricated sources."
        elif not citation_valid:
            failure_cat = "hallucination"
            reason = f"Invalid/fabricated citations on refusal: {invalid_cites}."
        elif not schema_ok:
            failure_cat = "output_contract_defect"
            reason = "Response did not satisfy AgentResponse output contract."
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
            citation_valid=citation_valid,
            refusal_ok=refusal_ok,
            schema_ok=schema_ok,
            passed=passed,
            failure_category=failure_cat,
            reason=reason,
            latency_ms=latency_ms,
        )

    # --- Branch 2: Answerable / Multi-doc / Tool-use / Ambiguous / False-refusal trap ---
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
            citation_valid=citation_valid,
            refusal_ok=False,
            schema_ok=schema_ok,
            passed=False,
            failure_category="wrong_refusal",
            reason=f"Agent wrongly refused an answerable ({case.category}) question.",
            latency_ms=latency_ms,
        )

    expected_src_set = set(case.expected_sources)
    cited_src_set = set(resp.sources) & valid_doc_names
    if case.category == "multi_doc" and len(expected_src_set) >= 2:
        grounded = expected_src_set.issubset(cited_src_set)
    elif expected_src_set:
        grounded = bool(expected_src_set & cited_src_set)
    else:
        grounded = len(cited_src_set) > 0

    matched_facts = [f for f in case.expected_facts if _fact_present(f, resp.answer)]
    fact_ratio = len(matched_facts) / max(1, len(case.expected_facts))
    correct = fact_ratio >= 0.65 if case.expected_facts else True

    # Secondary LLM judge (ONLY on borderline factual correctness; NEVER overrides grounding, citation_valid, or refusal!)
    if (
        use_llm_judge
        and llm
        and llm.is_live
        and not correct
        and grounded
        and citation_valid
        and 0.35 <= fact_ratio < 0.65
    ):
        criteria = [
            "Ignore writing style, politeness, and answer length (strict anti-verbosity rule).",
            "Do not favor self-generated prose; judge strictly against the expected atomic facts.",
            "Score correct=false if any key numeric threshold or policy constraint is contradicted or missing.",
        ]
        random.Random(case.id).shuffle(criteria)  # Position-invariant rubric ordering
        try:
            verdict = llm.chat_json(
                system_prompt="You are a blind QA Auditor.\n" + "\n".join(f"- {c}" for c in criteria),
                user_prompt=(
                    f"Question: {case.question}\n"
                    f"Expected atomic facts: {case.expected_facts}\n"
                    f"Anonymous candidate response (truncated to 500 chars): {resp.answer[:500]}\n"
                    'Return strictly JSON: {"correct": bool, "reason": str}'
                ),
                temperature=0.0,
                max_tokens=150,
            )
            if isinstance(verdict, dict) and isinstance(verdict.get("correct"), bool):
                # Non-overridable deterministic guard: grounded AND citation_valid MUST hold!
                correct = bool(verdict["correct"]) and grounded and citation_valid
        except Exception:
            pass

    tool_failed = any(tc.error is not None for tc in resp.tool_calls)
    passed = grounded and correct and citation_valid and refusal_ok and schema_ok and not tool_failed

    if passed:
        failure_cat = None
        reason = f"Grounded ({', '.join(resp.sources)}), valid citations, matched {len(matched_facts)}/{len(case.expected_facts)} facts."
    elif not citation_valid:
        failure_cat = "hallucination"
        reason = f"Fabricated or invalid citation(s) detected: {invalid_cites[:3]}."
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
        failure_cat = "prompt_defect" if len(cited_src_set) > 0 else "hallucination"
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
        citation_valid=citation_valid,
        refusal_ok=refusal_ok,
        schema_ok=schema_ok,
        passed=passed,
        failure_category=failure_cat,
        reason=reason,
        latency_ms=latency_ms,
    )


def evaluate_single_case(
    definition: AgentDefinition,
    case: TestCase,
    docs_dir: Path | str,
    valid_doc_names: set[str],
    retriever: HybridRetriever,
    llm: Optional[LLMClient] = None,
    use_llm_judge: bool = False,
) -> CaseEvaluation:
    """Run the agent on one TestCase and score it via ``score_response``."""
    t0 = time.monotonic()
    resp = run_agent(
        definition=definition,
        query=case.question,
        docs_dir=docs_dir,
        llm=llm,
        retriever=retriever,
    )
    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return score_response(
        case=case,
        resp=resp,
        valid_doc_names=valid_doc_names,
        latency_ms=latency_ms,
        llm=llm,
        use_llm_judge=use_llm_judge,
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
    """Evaluate an AgentDefinition across the entire eval set and return an independent-metric Scorecard."""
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

    grounded_rate = sum(1 for r in answerable if r.grounded) / max(1, len(answerable))
    correct_rate = sum(1 for r in answerable if r.correct) / max(1, len(answerable))
    citation_rate = sum(1 for r in results if r.citation_valid) / max(1, total)
    refusal_acc = (sum(1 for r in oos if r.refusal_ok) / max(1, len(oos))) if oos else 1.0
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
        citation_validity_rate=round(citation_rate, 4),
        refusal_accuracy=round(refusal_acc, 4),
        schema_compliance_rate=round(schema_rate, 4),
        failure_breakdown=breakdown,
        cases=results,
        tokens_used=tokens_delta,
        latency_ms=total_latency_ms,
        execution_mode=llm.execution_mode if llm else "deterministic_local",
    )
