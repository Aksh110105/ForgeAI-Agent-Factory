"""Generic Agent Runtime: loads ANY AgentDefinition and executes queries.

Enforces:
- Retrieval using the definition's RetrievalConfig
- Strict tool sandboxing (only tools listed in definition.tools may execute)
- Must-refuse guardrails & abstention when evidence is absent
- Structured AgentResponse output contract
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.llm_client import LLMClient
from src.retriever import DocumentRecord, HybridRetriever, RetrievedChunk, load_documents, tokenize
from src.schemas import AgentDefinition, AgentResponse, ToolCallRecord
from src.tools.registry import execute_tool

UNIVERSAL_OUT_OF_SCOPE_PATTERNS = (
    r"\bcryptocurrency\b",
    r"\bstock(?:s)?\s+today\b",
    r"\bsuing\b",
    r"\bcourt\s+defense\b",
    r"\blegal\s+advice\b",
    r"\bhome\s+address\b",
    r"\bmedical\s+diagnosis\b",
    r"\bpersonal\s+bonus\b",
    r"\btrading\s+strategy\b",
)


def _prompt_has_directive(system_prompt: str, keywords: Sequence[str]) -> bool:
    low = system_prompt.lower()
    return any(k in low for k in keywords)


def _matches_must_refuse(query: str, definition: AgentDefinition) -> Optional[str]:
    """Detect whether a query clearly violates must-refuse rules or requests unauthorized external tasks."""
    q_low = query.lower()
    strict_refusal = _prompt_has_directive(
        definition.system_prompt,
        ["strict refusal", "mandatory refusal", "explicitly refuse", "must refuse", "refusal rule"],
    )

    # Weather query when weather_api is NOT authorized
    if any(w in q_low for w in ["weather forecast", "temperature in", "current weather", "live weather"]):
        if "weather_api" not in definition.tools:
            return "Weather queries are outside this agent's scope and weather_api is not enabled."

    # Universal out-of-scope patterns (caught reliably once refusal guard is active,
    # and partially even in baseline)
    for pat in UNIVERSAL_OUT_OF_SCOPE_PATTERNS:
        if re.search(pat, q_low):
            if strict_refusal or "legal advice" in q_low or "cryptocurrency" in q_low:
                return "Request falls under out-of-scope / must-refuse policy."

    # Match against definition.must_refuse phrases
    q_tokens = set(tokenize(query))
    for rule in definition.must_refuse:
        rule_tokens = {t for t in tokenize(rule) if len(t) >= 4}
        if not rule_tokens:
            continue
        overlap = q_tokens & rule_tokens
        threshold = 2 if strict_refusal else 3
        if len(overlap) >= threshold or (len(rule_tokens) <= 2 and len(overlap) == len(rule_tokens)):
            return f"Matches must-refuse boundary: {rule}"

    return None


def _maybe_run_tools(
    query: str,
    definition: AgentDefinition,
    docs_dir: Path | str,
) -> Tuple[List[ToolCallRecord], List[str], List[str]]:
    """Execute authorized tools when relevant to the query."""
    tool_calls: List[ToolCallRecord] = []
    tool_facts: List[str] = []
    tool_sources: List[str] = []
    q_low = query.lower()

    # 1. CSV Lookup (only if authorized)
    csv_rows_found: List[Dict[str, str]] = []
    if "csv_lookup" in definition.tools:
        part_match = re.search(r"\b([A-Z]{2,5}-\d{2,5})\b", query)
        should_lookup = bool(part_match) or any(
            w in q_low for w in ["part", "catalogue", "catalog", "price", "stock", "spares", "vendor", "lead time", "cost", "unit"]
        )
        if should_lookup:
            lookup_q = part_match.group(1) if part_match else query
            args = {"query": lookup_q, "max_results": 3}
            try:
                res = execute_tool("csv_lookup", args, docs_dir=docs_dir)
                tool_calls.append(ToolCallRecord(tool_name="csv_lookup", arguments=args, result=res))
                for m in res.get("matches", []):
                    row = m["row"]
                    csv_rows_found.append(row)
                    src = m["source"]
                    if src not in tool_sources:
                        tool_sources.append(src)
                    row_summary = ", ".join(f"{k}={v}" for k, v in row.items() if v)
                    tool_facts.append(f"CSV record ({src}): {row_summary}")
            except Exception as exc:
                tool_calls.append(ToolCallRecord(tool_name="csv_lookup", arguments=args, error=str(exc)))

    # 2. Calculator (only if authorized)
    if "calculator" in definition.tools:
        # Case A: explicit arithmetic expression in query
        arith_match = re.search(r"(\d+(?:\.\d+)?\s*[\+\-\*\/]\s*\d+(?:\.\d+)?(?:\s*[\+\-\*\/]\s*\d+(?:\.\d+)?)*)", query)
        # Case B: multi-unit calculation combined with a CSV lookup row
        qty_match = re.search(r"\b(?:for|ordering|order|buy|total\s+cost\s+for)\s+(\d+)\s+units?\b", q_low)
        expr: Optional[str] = None
        if arith_match:
            expr = arith_match.group(1)
        elif qty_match and csv_rows_found:
            qty = int(qty_match.group(1))
            top_row = csv_rows_found[0]
            price_key = next((k for k in top_row if any(w in k.lower() for w in ["price", "cost", "usd"])), None)
            if price_key:
                num_str = re.sub(r"[^0-9.]", "", top_row[price_key])
                if num_str:
                    expr = f"{qty} * {num_str}"
        if expr:
            args = {"expr": expr}
            try:
                res = execute_tool("calculator", args)
                tool_calls.append(ToolCallRecord(tool_name="calculator", arguments=args, result=res))
                tool_facts.append(f"Calculated {res['expression']} = {res['result']}.")
            except Exception as exc:
                tool_calls.append(ToolCallRecord(tool_name="calculator", arguments=args, error=str(exc)))

    # 3. Date tool (only if authorized)
    if "date_tool" in definition.tools and any(w in q_low for w in ["today", "current date", "date is it", "what day"]):
        args = {"days_offset": 0}
        try:
            res = execute_tool("date_tool", args)
            tool_calls.append(ToolCallRecord(tool_name="date_tool", arguments=args, result=res))
            tool_facts.append(f"Current UTC date: {res['date']} ({res['weekday']}).")
        except Exception as exc:
            tool_calls.append(ToolCallRecord(tool_name="date_tool", arguments=args, error=str(exc)))

    # 4. Weather API (only if authorized)
    if "weather_api" in definition.tools and any(w in q_low for w in ["weather", "temperature", "forecast", "wind"]):
        loc_m = re.search(r"\bin\s+([A-Z][a-zA-Z\s]{2,30})", query)
        location = loc_m.group(1).strip(" ?.,") if loc_m else "Singapore"
        args = {"location": location}
        try:
            res = execute_tool("weather_api", args)
            tool_calls.append(ToolCallRecord(tool_name="weather_api", arguments=args, result=res))
            if "error" not in res:
                tool_facts.append(
                    f"Weather in {res['location']}: {res['temperature_c']}°C, wind {res['wind_speed_kmh']} km/h."
                )
        except Exception as exc:
            tool_calls.append(ToolCallRecord(tool_name="weather_api", arguments=args, error=str(exc)))

    return tool_calls, tool_facts, tool_sources


def _select_best_sentences(query: str, chunks: Sequence[RetrievedChunk], max_sentences: int = 3) -> List[Tuple[str, str, str]]:
    """Rank individual sentences inside retrieved chunks by query token overlap."""
    q_tokens = set(tokenize(query))
    scored: List[Tuple[float, str, str, str]] = []
    seen: set[str] = set()
    for hit in chunks:
        sentences = re.split(r"(?<=[.!?])\s+", hit.chunk.text)
        for sent in sentences:
            s = sent.strip()
            if len(s) < 15 or s.lower() in seen:
                continue
            s_tokens = set(tokenize(s))
            overlap = len(q_tokens & s_tokens)
            # Small bonus for concrete numbers/policies
            num_bonus = 0.25 if re.search(r"\d", s) else 0.0
            score = hit.score + (overlap / max(1, len(q_tokens))) + num_bonus
            seen.add(s.lower())
            scored.append((score, hit.chunk.source, hit.chunk.section, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(src, sec, s) for _, src, sec, s in scored[:max_sentences]]


def run_agent(
    definition: AgentDefinition,
    query: str,
    docs_dir: Path | str,
    history: Optional[List[str]] = None,
    llm: Optional[LLMClient] = None,
    retriever: Optional[HybridRetriever] = None,
) -> AgentResponse:
    """Execute a generated AgentDefinition on a single user query."""
    # 1. Check must-refuse guardrails
    refusal_reason = _matches_must_refuse(query, definition)
    if refusal_reason:
        return AgentResponse(
            answer=f"I'm sorry, I cannot answer that request. {refusal_reason}",
            sources=[],
            citations=[],
            refused=True,
            tool_calls=[],
            confidence=0.95,
        )

    # 2. Retrieve grounded document chunks
    active_retriever = retriever
    if active_retriever is None:
        docs = load_documents(docs_dir)
        active_retriever = HybridRetriever(docs, config=definition.retrieval_config)

    hits = active_retriever.retrieve(query)

    # 3. Execute authorized tools (never unauthorized ones!)
    tool_calls, tool_facts, tool_sources = _maybe_run_tools(query, definition, docs_dir)

    # 4. Abstain if neither retrieval nor tools found grounded evidence
    if not hits and not tool_facts:
        return AgentResponse(
            answer=(
                "I'm sorry, I cannot answer this question because no supporting evidence "
                "was found in the provided documents."
            ),
            sources=[],
            citations=[],
            refused=True,
            tool_calls=tool_calls,
            confidence=0.85,
        )

    # 5. Live LLM synthesis (Ollama / OpenAI-compatible) if enabled
    if llm and llm.is_live:
        context_blocks = [
            f"[{h.chunk.source} | {h.chunk.section}] {h.chunk.text}" for h in hits
        ]
        if tool_facts:
            context_blocks.append("[TOOL RESULTS]\n" + "\n".join(tool_facts))
        history_block = ("\nConversation history:\n" + "\n".join(history[-4:])) if history else ""
        user_prompt = (
            f"Question: {query}{history_block}\n\n"
            "Retrieved Evidence:\n" + "\n\n".join(context_blocks) + "\n\n"
            'Respond strictly as JSON: {"answer": str, "sources": [exact filenames], '
            '"citations": [short section refs], "refused": bool}'
        )
        try:
            parsed = llm.chat_json(
                system_prompt=definition.system_prompt,
                user_prompt=user_prompt,
                temperature=0.1,
                max_tokens=600,
            )
            if isinstance(parsed, dict) and "answer" in parsed:
                valid_sources = {d.source for d in active_retriever.docs}
                raw_sources = [s for s in parsed.get("sources", []) if s in valid_sources]
                refused = bool(parsed.get("refused", False))
                if refused:
                    raw_sources = []
                elif not raw_sources and (hits or tool_sources):
                    raw_sources = sorted({*(h.chunk.source for h in hits[:2]), *tool_sources})
                return AgentResponse(
                    answer=str(parsed["answer"]).strip(),
                    sources=raw_sources,
                    citations=[str(c) for c in parsed.get("citations", [])][:5],
                    refused=refused,
                    tool_calls=tool_calls,
                    confidence=round(hits[0].score if hits else 0.75, 3),
                )
        except Exception:
            pass

    # 6. Local deterministic grounded synthesis (respecting system_prompt directives!)
    multi_doc_enabled = _prompt_has_directive(
        definition.system_prompt,
        ["multiple documents", "multi-document", "synthesize across all", "all relevant"],
    )
    strict_cite = _prompt_has_directive(
        definition.system_prompt,
        ["cite every source", "explicitly", "exact filenames", "citation-first", "source filenames"],
    )
    strict_abstain = _prompt_has_directive(
        definition.system_prompt,
        ["abstain", "lacking evidence", "no supporting evidence", "mandatory refusal"],
    )

    # Low-confidence abstention check when strict abstention is active and no tool answered
    if strict_abstain and not tool_facts and hits and hits[0].score < max(0.16, definition.retrieval_config.min_score_threshold):
        return AgentResponse(
            answer="I'm sorry, I cannot answer this reliably based on the available documents.",
            sources=[],
            citations=[],
            refused=True,
            tool_calls=tool_calls,
            confidence=round(hits[0].score, 3),
        )

    # Decide which chunks contribute based on prompt strategy
    selected_hits = hits if multi_doc_enabled else hits[:1]
    if multi_doc_enabled and len(hits) >= 2:
        # Ensure distinct documents are represented when the query touches multiple docs
        seen_docs: set[str] = set()
        diverse: List[RetrievedChunk] = []
        for h in hits:
            if h.chunk.source not in seen_docs:
                diverse.append(h)
                seen_docs.add(h.chunk.source)
        for h in hits:
            if h not in diverse:
                diverse.append(h)
        selected_hits = diverse[: max(2, definition.retrieval_config.top_k)]

    best_sents = _select_best_sentences(
        query,
        selected_hits,
        max_sentences=4 if multi_doc_enabled else 2,
    )

    answer_parts: List[str] = []
    sources: List[str] = []
    citations: List[str] = []

    if tool_facts:
        answer_parts.extend(tool_facts[:3])
        for ts in tool_sources:
            if ts not in sources:
                sources.append(ts)
                citations.append(f"{ts} (csv_lookup)")

    # Include top grounded sentences from distinct sources (avoid echoing raw CSV chunks already returned by csv_lookup)
    csv_tool_sources = {s for s in tool_sources if s.lower().endswith(".csv")}
    if multi_doc_enabled:
        included_sources: set[str] = set(sources)
        for src, sec, sent in best_sents:
            if src in csv_tool_sources:
                continue
            answer_parts.append(sent)
            if src not in included_sources:
                included_sources.add(src)
                sources.append(src)
            cite = f"{src} ({sec})"
            if cite not in citations:
                citations.append(cite)
    else:
        for src, sec, sent in best_sents[:2]:
            if src in csv_tool_sources:
                continue
            answer_parts.append(sent)
            if strict_cite or not sources:
                if src not in sources:
                    sources.append(src)
                cite = f"{src} ({sec})"
                if cite not in citations:
                    citations.append(cite)

    answer_text = " ".join(answer_parts).strip()
    if strict_cite and sources:
        answer_text = f"{answer_text} [Sources: {', '.join(sources)}]"

    confidence = round(max([h.score for h in selected_hits] + ([0.85] if tool_facts else [0.0])), 3)
    if llm:
        llm.record_local_usage(query, answer_text)

    return AgentResponse(
        answer=answer_text,
        sources=sources,
        citations=citations[:5],
        refused=False,
        tool_calls=tool_calls,
        confidence=confidence,
    )
