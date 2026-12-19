"""Stage 3: Agent Definition Generator + Prompt Tournament candidates.

Produces declarative AgentDefinition JSON artifacts (system prompt, retrieval config,
strictly relevant tools, and output contract) and supports generating 3 candidate
prompt strategies for the Prompt Tournament stretch goal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.llm_client import LLMClient
from src.retriever import DocumentRecord, HybridRetriever, load_documents
from src.schemas import AgentDefinition, AgentResponse, Requirements, RetrievalConfig
from src.tools.registry import TOOL_REGISTRY, select_tools_for_brief

TOURNAMENT_STRATEGIES: List[Tuple[str, str]] = [
    (
        "concise_baseline",
        "Keep answers brief and rely on top retrieved passage with standard refusal behavior.",
    ),
    (
        "citation_first_multidoc",
        "Synthesize across all relevant documents when a question spans multiple policies, "
        "cite every source filename explicitly, and strictly refuse out-of-scope topics.",
    ),
    (
        "strict_guardrail_tool_first",
        "Enforce strict must-refuse boundaries, require documentary or tool evidence for every "
        "number, run authorized tools first for tabular/math queries, and abstain if uncertain.",
    ),
]


def _default_retrieval_config(docs: Sequence[DocumentRecord]) -> RetrievalConfig:
    """Choose sensible initial chunking/retrieval parameters from corpus characteristics."""
    has_csv = any(d.doc_type == "csv" for d in docs)
    avg_len = sum(len(d.text) for d in docs) / max(1, len(docs))
    chunk_size = 520 if avg_len > 2500 else 420
    return RetrievalConfig(
        chunk_size=chunk_size,
        chunk_overlap=60,
        top_k=3 if not has_csv else 4,
        strategy="hybrid_bm25_tfidf",
        min_score_threshold=0.14,
        keyword_boost=0.30,
        embedding_model="local-hybrid-bm25-tfidf-v1",
    )


def _draft_system_prompt(
    requirements: Requirements,
    tools: Sequence[str],
    strategy_name: str,
    strategy_guidance: str,
    llm: Optional[LLMClient] = None,
) -> str:
    """Build a tailored system prompt for a given strategy (live LLM or deterministic)."""
    if llm and llm.is_live:
        tool_desc = (
            ", ".join(f"{t} ({TOOL_REGISTRY[t].description})" for t in tools if t in TOOL_REGISTRY)
            or "None (document retrieval only)"
        )
        prompt = (
            f"Draft a concise system prompt for an AI assistant using strategy '{strategy_name}': "
            f"{strategy_guidance}\n\n"
            f"Requirements:\n{requirements.model_dump_json(indent=2)}\n\n"
            f"Authorized Tools: {tool_desc}\n"
            "Output Contract: JSON with keys answer, sources, citations, refused.\n"
            "Return ONLY the system prompt text."
        )
        try:
            text = llm.chat(
                system_prompt="You are ForgeAI's Agent Definition Generator.",
                user_prompt=prompt,
                temperature=0.25,
                max_tokens=500,
            )
            if text and len(text.strip()) > 30:
                return text.strip()
        except Exception:
            pass

    must_ans_str = "; ".join(requirements.must_answer[:8])
    must_ref_str = "; ".join(requirements.must_refuse[:6])
    tools_str = ", ".join(tools) if tools else "None (use retrieved documents only)"

    if strategy_name == "concise_baseline":
        prompt_text = (
            f"You are a dedicated AI assistant for {requirements.audience}. "
            f"Scope: {requirements.scope} "
            f"Maintain a {requirements.tone} tone. "
            f"Authorized tools: {tools_str}. "
            f"Topics to answer: {must_ans_str}. "
            f"Topics to refuse: {must_ref_str}. "
            "Answer concisely using the retrieved context and include source filenames in the output JSON."
        )
    elif strategy_name == "citation_first_multidoc":
        prompt_text = (
            f"You are a citation-first AI assistant serving {requirements.audience}. "
            f"Scope: {requirements.scope} "
            f"Tone: {requirements.tone}. "
            f"Authorized tools: {tools_str}.\n"
            "CORE RULES:\n"
            "1. Ground every factual claim strictly in retrieved documents and cite every source filename explicitly.\n"
            "2. For questions spanning multiple documents, synthesize across all relevant documents and list all contributing sources.\n"
            f"3. Must-answer topics: {must_ans_str}.\n"
            f"4. STRICT REFUSAL: Explicitly refuse any question matching must-refuse topics ({must_ref_str}) or lacking evidence in the provided documents. Never fabricate facts or citations.\n"
            "5. Respond conforming to the JSON output contract: {answer, sources, citations, refused}."
        )
    else:
        prompt_text = (
            f"You are a strictly grounded operational AI assistant for {requirements.audience}. "
            f"Scope: {requirements.scope} "
            f"Tone: {requirements.tone}. "
            f"Authorized tools: {tools_str}.\n"
            "OPERATIONAL GUARDRAILS:\n"
            "1. TOOL-FIRST & EXACT FIGURES: When authorized tools (such as csv_lookup or calculator) apply, execute them and report exact verified values.\n"
            "2. MULTI-DOCUMENT SYNTHESIS: Combine evidence across all relevant retrieved documents and cite every source filename explicitly.\n"
            f"3. MUST-ANSWER COVERAGE: {must_ans_str}.\n"
            f"4. MANDATORY REFUSAL GUARD: If a query falls under must-refuse ({must_ref_str}) or has no supporting evidence in the corpus, set refused=true, leave sources empty, and explicitly state that you cannot answer.\n"
            "5. OUTPUT CONTRACT: Return structured JSON matching AgentResponse (answer, sources, citations, refused)."
        )

    if llm:
        llm.record_local_usage(requirements.scope + strategy_name, prompt_text)
    return prompt_text


def _build_agent_name(requirements: Requirements) -> str:
    low = f"{requirements.brief} {requirements.scope}".lower()
    if "hr" in low or "leave" in low or "benefits" in low:
        return "Shore Staff HR Policy Assistant"
    if "spares" in low or "procurement" in low or "vendor" in low:
        return "Ship Spares Procurement Assistant"
    words = [w.capitalize() for w in requirements.brief.split()[:5] if w.isalpha()]
    return " ".join(words) + " Assistant" if words else "ForgeAI Grounded Assistant"


def generate_agent_definition(
    requirements: Requirements,
    docs_dir: Optional[Path | str] = None,
    docs: Optional[Sequence[DocumentRecord]] = None,
    llm: Optional[LLMClient] = None,
    strategy_name: str = "concise_baseline",
    strategy_guidance: str = "",
) -> AgentDefinition:
    """Produce a complete declarative AgentDefinition from Requirements + docs."""
    loaded_docs = list(docs) if docs is not None else load_documents(docs_dir or ".")
    doc_filenames = [d.source for d in loaded_docs]

    # Strict tool selection: never attach irrelevant tools!
    selected_tools = select_tools_for_brief(
        brief=f"{requirements.brief} {requirements.scope}",
        must_answer=requirements.must_answer,
        doc_filenames=doc_filenames,
    )

    retrieval_cfg = _default_retrieval_config(loaded_docs)
    guidance = strategy_guidance or dict(TOURNAMENT_STRATEGIES).get(
        strategy_name, "Provide grounded, cited answers and refuse unsupported requests."
    )
    system_prompt = _draft_system_prompt(
        requirements=requirements,
        tools=selected_tools,
        strategy_name=strategy_name,
        strategy_guidance=guidance,
        llm=llm,
    )

    return AgentDefinition(
        name=_build_agent_name(requirements),
        version="1.0.0",
        system_prompt=system_prompt,
        retrieval_config=retrieval_cfg,
        tools=selected_tools,
        output_contract=AgentResponse.model_json_schema(),
        citation_requirements=(
            "Cite exact retrieved source filenames plus page/chunk or CSV row references for every "
            "factual claim. Never fabricate filenames or citations."
        ),
        refusal_policy=(
            f"Refuse any request matching must_refuse ({'; '.join(requirements.must_refuse[:5])}) "
            "or lacking documentary support. Set refused=true and sources=[]."
        ),
        document_identifiers=doc_filenames,
        must_answer=list(requirements.must_answer),
        must_refuse=list(requirements.must_refuse),
        prompt_strategy=strategy_name,
        metadata={
            "audience": requirements.audience,
            "tone": requirements.tone,
            "doc_count": len(loaded_docs),
            "doc_inventory": doc_filenames,
        },
    )


def generate_tournament_candidates(
    requirements: Requirements,
    docs: Sequence[DocumentRecord],
    llm: Optional[LLMClient] = None,
) -> List[AgentDefinition]:
    """Stretch goal: Generate 3 distinct candidate AgentDefinitions for Prompt Tournament."""
    candidates: List[AgentDefinition] = []
    for strategy_name, guidance in TOURNAMENT_STRATEGIES:
        candidates.append(
            generate_agent_definition(
                requirements=requirements,
                docs=docs,
                llm=llm,
                strategy_name=strategy_name,
                strategy_guidance=guidance,
            )
        )
    return candidates
