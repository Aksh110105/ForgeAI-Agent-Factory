"""Stage 2: Groundability Guard.

Audits every must-answer topic against the actual document folder BEFORE agent generation.
Reports 3-state support (supported / partially_supported / unsupported), exact document
and page/chunk references, supporting evidence, and per-topic recommended actions.

Never silently overwrites the requester's original must_answer requirements.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

from src.llm_client import LLMClient
from src.retriever import DocumentRecord, HybridRetriever, load_documents, tokenize
from src.schemas import GroundabilityReport, Requirements, RetrievalConfig, TopicGrounding


def check_groundability(
    requirements: Requirements,
    docs_dir: Optional[Path | str] = None,
    docs: Optional[Sequence[DocumentRecord]] = None,
    llm: Optional[LLMClient] = None,
    min_topic_score: float = 0.22,
) -> GroundabilityReport:
    """Verify every item in ``requirements.must_answer`` has real evidence in the docs."""
    loaded_docs = list(docs) if docs is not None else load_documents(docs_dir or ".")
    topics_to_check = list(requirements.original_must_answer or requirements.must_answer)

    if not loaded_docs:
        return GroundabilityReport(
            is_groundable=False,
            supported_topics=[],
            partially_supported_topics=[],
            unsupported_topics=topics_to_check,
            issues=["Document folder contains no readable documents. Cannot build a grounded agent."],
            topic_details=[
                TopicGrounding(
                    topic=t,
                    status="unsupported",
                    supported=False,
                    confidence=0.0,
                    document=None,
                    page_or_chunk_refs=[],
                    evidence_sources=[],
                    evidence_snippets=[],
                    recommended_action="Add source documents covering this topic or remove it from scope.",
                    reason="No readable documents in folder.",
                )
                for t in topics_to_check
            ],
            recommended_action="block",
        )

    retriever = HybridRetriever(
        loaded_docs,
        config=RetrievalConfig(chunk_size=500, chunk_overlap=80, top_k=3, min_score_threshold=0.05),
    )

    supported_topics: List[str] = []
    partially_supported_topics: List[str] = []
    unsupported_topics: List[str] = []
    issues: List[str] = []
    details: List[TopicGrounding] = []

    full_corpus_lower = "\n".join(d.text.lower() for d in loaded_docs)
    meta_words = {
        "question", "questions", "query", "queries", "calculation", "calculations",
        "lookup", "info", "information", "data",
    }
    syn_map = {"cost": "price", "price": "cost", "spares": "parts", "parts": "spares"}

    for topic in topics_to_check:
        hits = retriever.retrieve(topic, top_k=3, min_score=0.05)
        raw_tokens = [t for t in tokenize(topic) if len(t) > 2]
        topic_tokens = [t for t in raw_tokens if t not in meta_words] or raw_tokens
        exact_phrase_present = topic.lower() in full_corpus_lower

        best_score = hits[0].score if hits else 0.0
        top_matched: set[str] = set()
        for h in hits[:3]:
            top_matched.update(h.matched_terms)
            top_matched.update(tokenize(h.chunk.text))

        matched_count = sum(
            1
            for t in set(topic_tokens)
            if t in top_matched or (t in syn_map and syn_map[t] in top_matched)
        )
        token_coverage = matched_count / max(1, len(set(topic_tokens)))

        confidence = min(
            1.0,
            round(0.55 * best_score + 0.45 * token_coverage + (0.2 if exact_phrase_present else 0.0), 3),
        )

        # 3-state classification: supported / partially_supported / unsupported
        if (
            exact_phrase_present
            or (best_score >= min_topic_score and token_coverage >= 0.65)
            or (len(set(topic_tokens)) == 1 and token_coverage >= 1.0 and best_score >= 0.18)
        ):
            status = "supported"
            supported = True
            rec_action = "proceed"
        elif best_score >= 0.16 and token_coverage >= 0.40:
            status = "partially_supported"
            supported = True
            rec_action = "clarify_or_narrow_scope"
        else:
            status = "unsupported"
            supported = False
            rec_action = "remove_or_add_docs"

        primary_doc = hits[0].chunk.source if (hits and status != "unsupported") else None
        page_chunk_refs = [h.chunk.citation_label() for h in hits[:2]] if status != "unsupported" else []
        ev_sources = sorted({h.chunk.source for h in hits[:2]}) if status != "unsupported" else []
        ev_snippets = [h.chunk.text[:200] for h in hits[:2]] if status != "unsupported" else []

        if status == "supported":
            reason = (
                f"Supported by {', '.join(ev_sources)} "
                f"(score={best_score:.2f}, token_coverage={token_coverage:.0%})."
            )
        elif status == "partially_supported":
            reason = (
                f"Partially supported in {', '.join(ev_sources)} "
                f"(score={best_score:.2f}, token_coverage={token_coverage:.0%}); narrow scope or add detail."
            )
        else:
            reason = (
                f"No adequate documentary evidence found for '{topic}' "
                f"(best_score={best_score:.2f}, token_coverage={token_coverage:.0%})."
            )

        # Optional live LLM double-check for borderline cases
        if llm and llm.is_live and hits and 0.15 <= confidence <= 0.65:
            snippets = "\n".join(f"[{h.chunk.citation_label()}] {h.chunk.text[:320]}" for h in hits[:2])
            try:
                verdict = llm.chat_json(
                    system_prompt="You are ForgeAI's Groundability Guard. Return strictly valid JSON.",
                    user_prompt=(
                        f'Topic: "{topic}"\nSnippets:\n{snippets}\n\n'
                        'Classify documentary support as "supported", "partially_supported", or "unsupported". '
                        'Return JSON: {"status": "supported|partially_supported|unsupported", '
                        '"confidence": float, "reason": str}'
                    ),
                    temperature=0.0,
                    max_tokens=200,
                )
                if isinstance(verdict, dict) and verdict.get("status") in {
                    "supported", "partially_supported", "unsupported"
                }:
                    status = verdict["status"]
                    supported = status in {"supported", "partially_supported"}
                    confidence = float(verdict.get("confidence", confidence))
                    reason = str(verdict.get("reason", reason))
                    rec_action = (
                        "proceed"
                        if status == "supported"
                        else ("clarify_or_narrow_scope" if status == "partially_supported" else "remove_or_add_docs")
                    )
            except Exception:
                pass
        elif llm:
            llm.record_local_usage(topic, reason)

        details.append(
            TopicGrounding(
                topic=topic,
                status=status,
                supported=supported,
                confidence=max(0.0, min(1.0, confidence)),
                document=primary_doc,
                page_or_chunk_refs=page_chunk_refs,
                evidence_sources=ev_sources,
                evidence_snippets=ev_snippets,
                recommended_action=rec_action,
                reason=reason,
            )
        )

        if status == "supported":
            supported_topics.append(topic)
        elif status == "partially_supported":
            partially_supported_topics.append(topic)
            issues.append(
                f"Partially supported requirement: '{topic}' has incomplete coverage in {ev_sources}. "
                "Recommend narrowing scope or confirming caveats."
            )
        else:
            unsupported_topics.append(topic)
            issues.append(
                f"Unsupported requirement: No adequate mention of '{topic}' was found in the docs. "
                "Do not generate answers for this topic; add source docs or refuse."
            )

    usable_count = len(supported_topics) + len(partially_supported_topics)
    if usable_count == 0:
        recommended_action = "block"
    elif unsupported_topics or partially_supported_topics:
        recommended_action = "revise_requirements"
    else:
        recommended_action = "proceed"

    return GroundabilityReport(
        is_groundable=len(unsupported_topics) == 0 and usable_count > 0,
        supported_topics=supported_topics,
        partially_supported_topics=partially_supported_topics,
        unsupported_topics=unsupported_topics,
        issues=issues,
        topic_details=details,
        recommended_action=recommended_action,
    )


def apply_groundability_guard(
    requirements: Requirements,
    report: GroundabilityReport,
    strict_block: bool = False,
) -> Requirements:
    """Record unsupported topics safely WITHOUT overwriting the requester's original_must_answer.

    - Blocks with ValueError if no meaningful portion of scope is supported (or strict_block=True).
    - Preserves ``original_must_answer`` verbatim, records ``unsupported_must_answer`` separately,
      and appends explicit refusal boundaries to ``must_refuse`` so the generated agent never
      hallucinates documentary gaps.
    """
    if report.recommended_action == "block":
        raise ValueError(
            "Groundability Guard BLOCKED generation: none of the requested topics are supported "
            f"by the provided documents. Issues: {'; '.join(report.issues)}"
        )
    if strict_block and report.unsupported_topics:
        raise ValueError(
            "Groundability Guard flagged unsupported topics: "
            + ", ".join(report.unsupported_topics)
        )

    guarded = requirements.model_copy(deep=True)
    if not guarded.original_must_answer:
        guarded.original_must_answer = list(requirements.must_answer)

    guarded.unsupported_must_answer = list(report.unsupported_topics)
    # Keep safe answerable subset in must_answer for agent generation, while original_must_answer stays intact!
    guarded.must_answer = list(report.supported_topics) + list(report.partially_supported_topics)
    for topic in report.unsupported_topics:
        refusal_rule = f"Unsupported topic not in provided docs: {topic}"
        if refusal_rule not in guarded.must_refuse:
            guarded.must_refuse.append(refusal_rule)
    return guarded
