"""Stage 2: Groundability Guard.

Checks every must-answer topic against the actual document folder BEFORE agent
generation. Flags unsupported topics so ForgeAI refuses to build an agent that
hallucinates documentary gaps away.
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
    if not loaded_docs:
        return GroundabilityReport(
            is_groundable=False,
            supported_topics=[],
            unsupported_topics=list(requirements.must_answer),
            issues=["Document folder contains no readable documents. Cannot build a grounded agent."],
            topic_details=[],
            recommended_action="block",
        )

    retriever = HybridRetriever(
        loaded_docs,
        config=RetrievalConfig(chunk_size=500, chunk_overlap=80, top_k=3, min_score_threshold=0.05),
    )

    supported_topics: List[str] = []
    unsupported_topics: List[str] = []
    issues: List[str] = []
    details: List[TopicGrounding] = []

    full_corpus_lower = "\n".join(d.text.lower() for d in loaded_docs)
    meta_words = {"question", "questions", "query", "queries", "calculation", "calculations", "lookup", "info", "information", "data"}

    for topic in requirements.must_answer:
        hits = retriever.retrieve(topic, top_k=3, min_score=0.05)
        raw_tokens = [t for t in tokenize(topic) if len(t) > 2]
        topic_tokens = [t for t in raw_tokens if t not in meta_words] or raw_tokens
        # Expand common domain synonyms (cost <-> price) for grounding recall
        syn_map = {"cost": "price", "price": "cost", "spares": "parts", "parts": "spares"}
        exact_phrase_present = topic.lower() in full_corpus_lower

        best_score = hits[0].score if hits else 0.0
        # Compute how many meaningful topic tokens appear in the top chunk(s) or full corpus
        top_matched: set[str] = set()
        for h in hits[:3]:
            top_matched.update(h.matched_terms)
            top_matched.update(tokenize(h.chunk.text))
        matched_count = 0
        for t in set(topic_tokens):
            if t in top_matched or (t in syn_map and syn_map[t] in top_matched):
                matched_count += 1
        token_coverage = matched_count / max(1, len(set(topic_tokens)))

        # Calibrated deterministic grounding score
        confidence = min(1.0, round(0.55 * best_score + 0.45 * token_coverage + (0.2 if exact_phrase_present else 0.0), 3))
        supported = (
            exact_phrase_present
            or (best_score >= min_topic_score and token_coverage >= 0.5)
            or (len(topic_tokens) == 1 and token_coverage >= 1.0 and best_score >= 0.18)
        )
        reason = (
            f"Found supporting evidence in {', '.join(sorted({h.chunk.source for h in hits[:2]}))} "
            f"(score={best_score:.2f}, coverage={token_coverage:.0%})."
            if supported
            else f"No sufficient documentary evidence found for '{topic}' "
                 f"(best_score={best_score:.2f}, token_coverage={token_coverage:.0%})."
        )

        # Optional live LLM double-check for borderline cases
        if llm and llm.is_live and hits and 0.15 <= confidence <= 0.65:
            snippets = "\n".join(f"[{h.chunk.source}] {h.chunk.text[:350]}" for h in hits[:2])
            try:
                verdict = llm.chat_json(
                    system_prompt="You are ForgeAI's Groundability Guard. Return strictly valid JSON.",
                    user_prompt=(
                        f'Topic: "{topic}"\nSnippets:\n{snippets}\n\n'
                        'Does the text explicitly support answering questions about this topic? '
                        'Return JSON: {"supported": bool, "confidence": float, "reason": str}'
                    ),
                    temperature=0.0,
                    max_tokens=200,
                )
                if isinstance(verdict, dict) and isinstance(verdict.get("supported"), bool):
                    supported = verdict["supported"]
                    confidence = float(verdict.get("confidence", confidence))
                    reason = str(verdict.get("reason", reason))
            except Exception:
                pass
        elif llm:
            llm.record_local_usage(topic, reason)

        ev_sources = sorted({h.chunk.source for h in hits[:2]}) if supported else []
        ev_snippets = [h.chunk.text[:180] for h in hits[:2]] if supported else []
        details.append(
            TopicGrounding(
                topic=topic,
                supported=supported,
                confidence=max(0.0, min(1.0, confidence)),
                evidence_sources=ev_sources,
                evidence_snippets=ev_snippets,
                reason=reason,
            )
        )
        if supported:
            supported_topics.append(topic)
        else:
            unsupported_topics.append(topic)
            issues.append(
                f"Unsupported requirement: No adequate mention of '{topic}' was found in the docs. "
                "Revise requirements or add source documents before building."
            )

    if not supported_topics:
        recommended_action = "block"
    elif unsupported_topics:
        recommended_action = "revise_requirements"
    else:
        recommended_action = "proceed"

    return GroundabilityReport(
        is_groundable=len(unsupported_topics) == 0 and len(supported_topics) > 0,
        supported_topics=supported_topics,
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
    """Ensure unsupported topics are never silently passed to Agent Generation.

    - If ``report.recommended_action == 'block'`` (zero supported topics) or ``strict_block=True``
      with unsupported topics, raises ValueError so no hallucinating agent is created.
    - Otherwise, moves unsupported topics from ``must_answer`` into ``must_refuse`` so the
      generated agent explicitly refuses them instead of hallucinating.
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

    if not report.unsupported_topics:
        return requirements

    revised = requirements.model_copy(deep=True)
    revised.must_answer = list(report.supported_topics)
    for topic in report.unsupported_topics:
        refusal_rule = f"Unsupported topic not in provided docs: {topic}"
        if refusal_rule not in revised.must_refuse:
            revised.must_refuse.append(refusal_rule)
    return revised
