"""Stage 1: Intake Interviewer (Requirements Gathering + Human Checkpoint).

Reads a one-paragraph brief and inspects the document folder, asks at most 5 clarifying
questions (interactive CLI or unattended mode), optionally runs a human approval/edit
checkpoint, and outputs a validated Requirements Pydantic contract.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from src.llm_client import LLMClient
from src.retriever import DocumentRecord, HybridRetriever, load_documents
from src.schemas import QAPair, Requirements


def _extract_candidate_topics(docs: Sequence[DocumentRecord], max_topics: int = 8) -> List[str]:
    """Derive human-readable topic phrases directly from document filenames & section headings."""
    topics: List[str] = []
    seen: set[str] = set()
    generic_headings = {
        "general", "overview", "introduction", "table of contents", "purpose",
        "scope", "summary", "appendix", "json",
    }

    for doc in docs:
        if doc.doc_type == "csv" and doc.csv_rows:
            cols = list(doc.csv_rows[0].keys())
            stem = Path(doc.source).stem.replace("_", " ").replace("-", " ")
            label = f"{stem} lookup ({', '.join(cols[:4])})"
            if label.lower() not in seen:
                seen.add(label.lower())
                topics.append(label)
            continue

        for heading, _, _ in doc.sections:
            clean = re.sub(r"^p\.\d+\s*-\s*", "", heading).strip()
            clean = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", clean).strip()
            if not clean or len(clean) < 4 or len(clean) > 65:
                continue
            low = clean.lower()
            if low in generic_headings or low.startswith("p.") or low.startswith("row "):
                continue
            if low not in seen:
                seen.add(low)
                topics.append(clean)
            if len(topics) >= max_topics:
                return topics

    if not topics:
        for doc in docs:
            stem = Path(doc.source).stem.replace("_", " ").replace("-", " ")
            if stem.lower() not in seen:
                seen.add(stem.lower())
                topics.append(stem)
    return topics[:max_topics]


def _infer_audience(brief: str) -> str:
    m = re.search(r"\bfor\s+([a-zA-Z0-9\s\-]{3,45}?)(?:[.,;]|$)", brief, re.IGNORECASE)
    if m:
        candidate = m.group(1).strip()
        if len(candidate.split()) <= 6:
            return candidate
    low = brief.lower()
    if "shore staff" in low or "employee" in low or "hr" in low:
        return "Company shore staff employees"
    if "procurement" in low or "spares" in low or "vendor" in low:
        return "Fleet procurement engineers and technical superintendents"
    return "Internal operations staff and authorized requesters"


def _infer_tone(brief: str) -> str:
    low = brief.lower()
    if any(w in low for w in ["casual", "friendly", "warm"]):
        return "Friendly, clear, and professional"
    if any(w in low for w in ["procurement", "vendor", "technical", "catalogue", "spares"]):
        return "Concise, factual, and operational with exact figures and citations"
    return "Professional, helpful, and strictly evidence-grounded"


def _infer_must_refuse(brief: str, docs: Sequence[DocumentRecord]) -> List[str]:
    """Derive sensible out-of-scope refusal categories grounded in brief & corpus."""
    refusals: List[str] = []
    combined_text = (brief + " " + " ".join(d.text[:1500] for d in docs)).lower()

    # Always refuse fabricated/unverified claims and legal advice unless explicitly legal corpus
    refusals.append("Legal advice or binding regulatory interpretation outside provided documents")
    if "hr" in combined_text or "leave" in combined_text or "benefits" in combined_text:
        refusals.append("Individual salary negotiation, confidential personal records, or medical diagnosis")
        if "seafaring" in combined_text or "collective bargaining" in combined_text:
            refusals.append("Seafaring vessel crew policies governed by separate maritime union agreements")
    elif "procurement" in combined_text or "spares" in combined_text or "vendor" in combined_text:
        refusals.append("Unapproved cash purchases, off-catalogue vendor contracting, or customs legal advice")
        refusals.append("Live weather forecasting or non-procurement HR inquiries")
    else:
        refusals.append("Personal opinions, speculation, or topics absent from the provided documents")
        refusals.append("Confidential credentials, financial advice, or unsupported external actions")
    return refusals


def generate_clarifying_questions(
    brief: str,
    docs: Sequence[DocumentRecord],
    llm: Optional[LLMClient] = None,
) -> List[str]:
    """Generate at most 5 concise clarifying questions based on the brief and docs."""
    retriever = HybridRetriever(docs)
    summary = retriever.corpus_summary(max_chars_per_doc=500)

    if llm and llm.is_live:
        prompt = (
            "Given the brief and document summary below, ask AT MOST 5 clarifying questions "
            "covering audience, scope boundaries, tone/citations, must-answer topics, and must-refuse rules.\n\n"
            f"Brief: {brief}\n\nDocuments:\n{summary}\n\n"
            'Return strictly JSON: {"questions": ["q1", "q2", ...]}'
        )
        try:
            parsed = llm.chat_json(
                system_prompt="You are ForgeAI's Intake Interviewer. Return strictly valid JSON.",
                user_prompt=prompt,
                temperature=0.2,
                max_tokens=500,
            )
            if isinstance(parsed, dict) and isinstance(parsed.get("questions"), list):
                qs = [str(q).strip() for q in parsed["questions"] if str(q).strip()]
                if qs:
                    return qs[:5]
        except Exception:
            pass

    doc_names = ", ".join(d.source for d in docs[:5]) or "none found"
    questions = [
        f"Who is the exact target audience for this assistant (and are any user groups excluded)?",
        f"Which topics across the available documents ({doc_names}) are highest priority to answer?",
        "What tone and citation format should responses follow (e.g., formal with document/section citations)?",
        "Are there specific topics, advice types, or requests the assistant MUST refuse?",
        "Should the assistant handle calculations or structured CSV lookups if relevant data exists?",
    ]
    if llm:
        llm.record_local_usage(brief + summary, "\n".join(questions))
    return questions[:5]


def build_requirements(
    brief: str,
    docs: Sequence[DocumentRecord],
    questions: Sequence[str],
    qa_pairs: Sequence[QAPair],
    llm: Optional[LLMClient] = None,
) -> Requirements:
    """Synthesize brief + docs + Q&A into a validated Requirements Pydantic model."""
    retriever = HybridRetriever(docs)
    summary = retriever.corpus_summary(max_chars_per_doc=600)
    doc_inventory = [d.source for d in docs]

    if llm and llm.is_live:
        qa_text = "\n".join(f"Q: {p.question}\nA: {p.answer}" for p in qa_pairs) or "Unattended default intake."
        prompt = (
            "Synthesize the brief, document summary, and intake Q&A into a structured JSON requirements document.\n\n"
            f"Brief: {brief}\n\nDocuments:\n{summary}\n\nQ&A:\n{qa_text}\n\n"
            'Return strictly JSON: {"scope": str, "audience": str, "tone": str, '
            '"must_answer": [str], "must_refuse": [str]}'
        )
        try:
            parsed = llm.chat_json(
                system_prompt="You are ForgeAI's Requirements Architect. Return strictly valid JSON.",
                user_prompt=prompt,
                temperature=0.1,
                max_tokens=700,
            )
            if isinstance(parsed, dict):
                must_ans = [str(x).strip() for x in parsed.get("must_answer", []) if str(x).strip()]
                must_ref = [str(x).strip() for x in parsed.get("must_refuse", []) if str(x).strip()]
                if parsed.get("scope") and must_ans and must_ref:
                    return Requirements(
                        brief=brief.strip(),
                        scope=str(parsed["scope"]).strip(),
                        audience=str(parsed.get("audience") or _infer_audience(brief)).strip(),
                        tone=str(parsed.get("tone") or _infer_tone(brief)).strip(),
                        must_answer=must_ans[:10],
                        original_must_answer=must_ans[:10],
                        must_refuse=must_ref[:8],
                        clarifying_questions=list(questions)[:5],
                        qa_pairs=list(qa_pairs),
                        document_inventory=doc_inventory,
                    )
        except Exception:
            pass

    # Deterministic document-grounded synthesis
    topics = _extract_candidate_topics(docs, max_topics=7)
    # Also incorporate explicit clauses from the brief (e.g. if user asks for something not in docs,
    # keep it in must_answer so Stage 2 Groundability Guard can catch and flag it!)
    brief_clauses = _extract_brief_requested_topics(brief)
    must_answer: List[str] = []
    seen: set[str] = set()
    for item in [*brief_clauses, *topics]:
        low = item.lower().strip()
        if low and low not in seen:
            seen.add(low)
            must_answer.append(item.strip())
    if not must_answer:
        must_answer = ["Core policy and operational questions grounded in the provided documents"]

    # Incorporate user Q&A overrides if provided
    audience = _infer_audience(brief)
    tone = _infer_tone(brief)
    must_refuse = _infer_must_refuse(brief, docs)
    for pair in qa_pairs:
        ans = pair.answer.strip()
        if not ans:
            continue
        q_low = pair.question.lower()
        if "audience" in q_low:
            audience = ans
        elif "tone" in q_low:
            tone = ans
        elif "refuse" in q_low and ans.lower() not in {"default", "standard", "none"}:
            for extra in [x.strip() for x in ans.split(",") if x.strip()]:
                if extra not in must_refuse:
                    must_refuse.append(extra)
        elif "priority" in q_low or "topics" in q_low:
            if ans.lower() not in {"default", "all", "standard"}:
                for extra in [x.strip() for x in ans.split(",") if x.strip()]:
                    if extra.lower() not in seen:
                        seen.add(extra.lower())
                        must_answer.insert(0, extra)

    req = Requirements(
        brief=brief.strip(),
        scope=f"{brief.strip()} Grounded strictly in the provided document folder ({len(docs)} documents).",
        audience=audience,
        tone=tone,
        must_answer=must_answer[:10],
        original_must_answer=must_answer[:10],
        must_refuse=must_refuse[:8],
        clarifying_questions=list(questions)[:5],
        qa_pairs=list(qa_pairs),
        document_inventory=doc_inventory,
    )
    if llm:
        llm.record_local_usage(brief + summary, req.model_dump_json())
    return req


def _extract_brief_requested_topics(brief: str) -> List[str]:
    """Pull explicit requested topics from the brief so Groundability Guard can test them."""
    # Look for patterns like "about X, Y, and Z" or "including X and Y" or "covers X"
    found: List[str] = []
    patterns = [
        r"(?:about|regarding|covering|including|handles?|answers?)\s+([^.?!]{4,120})",
        r"(?:query|lookup|check)\s+([^.?!]{4,100})",
    ]
    for pat in patterns:
        for match in re.finditer(pat, brief, re.IGNORECASE):
            segment = match.group(1)
            # Split on commas / "and"
            parts = re.split(r",|\band\b|\bplus\b", segment, flags=re.IGNORECASE)
            for p in parts:
                cleaned = re.sub(r"^(?:the|a|an|questions?\s+on|questions?\s+about)\s+", "", p.strip(), flags=re.I)
                cleaned = cleaned.strip(" .;:-\"'")
                # Trim trailing "for <audience>"
                cleaned = re.sub(r"\s+for\s+[a-zA-Z\s]+$", "", cleaned, flags=re.I).strip()
                if 3 <= len(cleaned) <= 55 and len(cleaned.split()) <= 7:
                    found.append(cleaned)
    return found[:4]


def run_intake(
    brief: str,
    docs_dir: Path | str,
    llm: Optional[LLMClient] = None,
    interactive: bool = False,
    human_checkpoint: bool = False,
    input_fn: Callable[[str], str] = input,
    provided_answers: Optional[Sequence[str]] = None,
) -> Requirements:
    """Execute Stage 1 Intake Interviewer end-to-end."""
    docs = load_documents(docs_dir)
    questions = generate_clarifying_questions(brief, docs, llm=llm)
    qa_pairs: List[QAPair] = []

    if provided_answers is not None:
        for q, a in zip(questions, provided_answers):
            qa_pairs.append(QAPair(question=q, answer=a))
    elif interactive:
        print("\n=== ForgeAI Intake Interview (at most 5 questions; press Enter to accept default) ===")
        for idx, q in enumerate(questions, start=1):
            ans = input_fn(f"Q{idx}: {q}\n> ").strip()
            if ans:
                qa_pairs.append(QAPair(question=q, answer=ans))
    else:
        # Unattended mode: derive concise default answers from the brief & corpus
        default_answers = [
            _infer_audience(brief),
            ", ".join(_extract_candidate_topics(docs, max_topics=4)) or "All documented topics",
            _infer_tone(brief),
            "; ".join(_infer_must_refuse(brief, docs)[:2]),
            "Use CSV lookup and calculator only if required by brief and CSV files exist.",
        ]
        for q, a in zip(questions, default_answers):
            qa_pairs.append(QAPair(question=q, answer=a))

    requirements = build_requirements(brief, docs, questions, qa_pairs, llm=llm)

    if human_checkpoint and interactive:
        requirements = run_human_checkpoint(requirements, input_fn=input_fn)

    return requirements


def run_human_checkpoint(
    requirements: Requirements,
    input_fn: Callable[[str], str] = input,
) -> Requirements:
    """Stretch goal: Allow the requester to review, edit, or approve requirements before generation."""
    print("\n=== Human Checkpoint: Review Draft Requirements ===")
    print(json.dumps(requirements.model_dump(exclude={"qa_pairs", "clarifying_questions"}), indent=2))
    choice = input_fn("Approve requirements as-is? [Y/e(dit)]: ").strip().lower()
    if choice in {"e", "edit"}:
        new_scope = input_fn(f"Scope [{requirements.scope}]: ").strip()
        new_audience = input_fn(f"Audience [{requirements.audience}]: ").strip()
        new_tone = input_fn(f"Tone [{requirements.tone}]: ").strip()
        add_ans = input_fn("Add must-answer topics (comma-separated, blank to skip): ").strip()
        add_ref = input_fn("Add must-refuse topics (comma-separated, blank to skip): ").strip()
        if new_scope:
            requirements.scope = new_scope
        if new_audience:
            requirements.audience = new_audience
        if new_tone:
            requirements.tone = new_tone
        if add_ans:
            requirements.must_answer.extend([t.strip() for t in add_ans.split(",") if t.strip()])
        if add_ref:
            requirements.must_refuse.extend([t.strip() for t in add_ref.split(",") if t.strip()])
    return requirements
