"""Stage 4: Evaluation Set Generator.

Automatically generates >=20 diverse, document-grounded test cases from ANY unseen
document folder and requirements specification:
- Single-document answerable factual questions
- Multi-document synthesis questions spanning two documents
- Tool-use questions (when CSV lookup / calculator tools are relevant)
- Ambiguous / edge-case phrasing questions
- Out-of-scope questions that MUST be refused (should_refuse=True)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.llm_client import LLMClient
from src.retriever import DocumentRecord, HybridRetriever, load_documents, tokenize
from src.schemas import Requirements, TestCase


def _extract_key_facts(sentence: str, max_facts: int = 3) -> List[str]:
    """Extract verifiable facts (numbers, monetary amounts, codes, named terms) from a sentence."""
    facts: List[str] = []
    # 1. Monetary amounts, percentages, durations, codes (e.g., USD 50,000, 24 days, SP-101, 18%)
    patterns = [
        r"(?:USD|EUR|GBP|\$)\s?\d[\d,]*(?:\.\d+)?",
        r"\b[A-Z]{2,5}-\d{2,5}\b",
        r"\b\d+(?:\.\d+)?\s?(?:%|days?|weeks?|months?|years?|hours?|working days|quotes?)\b",
        r"\b\d{1,2}:\d{2}\s*[-–]\s*\d{1,2}:\d{2}\b",
        r"\bNet\s+\d+\b",
    ]
    for pat in patterns:
        for m in re.finditer(pat, sentence, re.IGNORECASE):
            val = m.group(0).strip()
            if val and val.lower() not in {f.lower() for f in facts}:
                facts.append(val)

    # 2. High-signal content words if fewer than 2 facts extracted
    if len(facts) < 2:
        tokens = [t for t in tokenize(sentence) if len(t) >= 5 and not t.isdigit()]
        for tok in tokens:
            if tok.lower() not in {f.lower() for f in facts}:
                facts.append(tok)
            if len(facts) >= max_facts:
                break

    return facts[:max_facts] or [sentence[:40].strip()]


def _extract_factual_sentences(doc: DocumentRecord) -> List[Tuple[str, str, List[str]]]:
    """Return (section_label, sentence, key_facts) tuples from a non-CSV document."""
    candidates: List[Tuple[str, str, List[str]]] = []
    seen_sent: set[str] = set()
    for sec_label, sec_body in doc.sections:
        clean_sec = re.sub(r"^p\.\d+\s*-\s*", "", sec_label).strip()
        sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", sec_body))
        for sent in sentences:
            s = sent.strip()
            if len(s) < 35 or len(s) > 260:
                continue
            low = s.lower()
            if low in seen_sent:
                continue
            # Prefer sentences with concrete figures, policies, deadlines, or rules
            has_signal = bool(
                re.search(r"\d|must|required|eligible|maximum|minimum|within|approval|surcharge|discount|limit|policy", low)
            )
            if not has_signal:
                continue
            facts = _extract_key_facts(s)
            if facts:
                seen_sent.add(low)
                candidates.append((clean_sec or doc.source, s, facts))
    return candidates


def _question_from_sentence(doc: DocumentRecord, section: str, sentence: str, facts: List[str]) -> str:
    """Turn a grounded policy/spec sentence into a realistic user question without leaking the answer."""
    sec_clean = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", section).strip()
    doc_topic = Path(doc.source).stem.replace("_", " ").replace("-", " ")

    # Remove explicit answer numbers/codes from a subject snippet
    subject = sentence
    for f in facts:
        subject = re.sub(re.escape(f), "", subject, flags=re.IGNORECASE)
    words = [w.strip(".,;:()\"'") for w in subject.split() if len(w.strip(".,;:()\"'")) > 2]
    # Pick first meaningful noun-ish phrase
    keywords = [w for w in words if w.lower() not in {"the", "for", "and", "with", "that", "this", "are", "from", "under", "must", "will"}][:7]
    kw_phrase = " ".join(keywords)

    if sec_clean and sec_clean.lower() not in {"general", "p.1", "p.2"} and len(sec_clean) < 55:
        return f"According to {doc_topic}, what is the exact policy regarding {sec_clean} ({kw_phrase})?"
    return f"According to {doc_topic}, what are the specific rules and figures for {kw_phrase}?"


def generate_eval_set(
    requirements: Requirements,
    docs_dir: Optional[Path | str] = None,
    docs: Optional[Sequence[DocumentRecord]] = None,
    llm: Optional[LLMClient] = None,
    min_cases: int = 22,
    tools: Sequence[str] = (),
) -> List[TestCase]:
    """Generate >=20 diverse evaluation cases grounded in the provided documents."""
    loaded_docs = list(docs) if docs is not None else load_documents(docs_dir or ".")
    retriever = HybridRetriever(loaded_docs)
    summary = retriever.corpus_summary(max_chars_per_doc=700)

    # Try live LLM generation first if available
    if llm and llm.is_live:
        prompt = (
            f"Generate {min_cases} diverse evaluation test cases in JSON from the documents and requirements below.\n"
            "Mix: ~10 single-doc answerable, ~3 multi_doc (combining 2 docs), ~3 ambiguous edge cases, "
            "~2 tool_use (if csv_lookup/calculator listed), and ~4 out_of_scope (should_refuse=true).\n\n"
            f"Tools: {list(tools)}\n"
            f"Requirements:\n{requirements.model_dump_json(indent=2)}\n\n"
            f"Documents:\n{summary}\n\n"
            'Return JSON: {"cases": [{"id": "Q01", "question": str, "expected_answer": str, '
            '"expected_sources": [str], "expected_facts": [str], "should_refuse": bool, '
            '"category": "answerable|multi_doc|ambiguous|out_of_scope|tool_use", "difficulty": "easy|medium|hard"}]}'
        )
        try:
            parsed = llm.chat_json(
                system_prompt="You are ForgeAI's QA Eval Generator. Return strictly valid JSON.",
                user_prompt=prompt,
                temperature=0.2,
                max_tokens=2800,
            )
            if isinstance(parsed, dict) and isinstance(parsed.get("cases"), list):
                valid: List[TestCase] = []
                valid_doc_names = {d.source for d in loaded_docs}
                for idx, raw in enumerate(parsed["cases"], start=1):
                    try:
                        tc = TestCase(
                            id=str(raw.get("id") or f"Q{idx:02d}"),
                            question=str(raw["question"]).strip(),
                            expected_answer=str(raw.get("expected_answer", "")).strip(),
                            expected_sources=[
                                s for s in raw.get("expected_sources", []) if s in valid_doc_names
                            ],
                            expected_facts=[str(f) for f in raw.get("expected_facts", []) if str(f).strip()],
                            should_refuse=bool(raw.get("should_refuse", False)),
                            category=raw.get("category", "answerable"),
                            difficulty=raw.get("difficulty", "medium"),
                        )
                        valid.append(tc)
                    except Exception:
                        continue
                if len(valid) >= 20 and any(c.should_refuse for c in valid):
                    return valid
        except Exception:
            pass

    # Deterministic, corpus-driven auto-generation (works on ANY unseen folder!)
    cases: List[TestCase] = []
    q_num = 1

    def _next_id() -> str:
        nonlocal q_num
        tid = f"Q{q_num:02d}"
        q_num += 1
        return tid

    text_docs = [d for d in loaded_docs if d.doc_type != "csv"]
    csv_docs = [d for d in loaded_docs if d.doc_type == "csv"]

    per_doc_facts: Dict[str, List[Tuple[str, str, List[str]]]] = {
        d.source: _extract_factual_sentences(d) for d in text_docs
    }

    # 1. Single-document answerable cases (round-robin across all non-CSV docs)
    target_single = 10 if csv_docs else 12
    idx_map = {d.source: 0 for d in text_docs}
    while len(cases) < target_single and text_docs:
        progressed = False
        for doc in text_docs:
            pool = per_doc_facts.get(doc.source, [])
            pos = idx_map[doc.source]
            if pos < len(pool):
                sec, sent, facts = pool[pos]
                idx_map[doc.source] += 1
                progressed = True
                cases.append(
                    TestCase(
                        id=_next_id(),
                        question=_question_from_sentence(doc, sec, sent, facts),
                        expected_answer=sent,
                        expected_sources=[doc.source],
                        expected_facts=facts,
                        should_refuse=False,
                        category="answerable",
                        difficulty="easy" if len(facts) <= 2 else "medium",
                    )
                )
                if len(cases) >= target_single:
                    break
        if not progressed:
            break

    # 2. Tool-use cases (CSV lookup + Calculator when CSV docs exist)
    if csv_docs:
        csv_doc = csv_docs[0]
        rows = csv_doc.csv_rows
        if rows:
            # Find key identifier column and numeric price/cost column dynamically
            cols = list(rows[0].keys())
            id_col = next((c for c in cols if any(k in c.lower() for k in ["part_no", "id", "sku", "code"])), cols[0])
            name_col = next((c for c in cols if any(k in c.lower() for k in ["name", "item", "desc", "title"])), cols[min(1, len(cols) - 1)])
            price_col = next((c for c in cols if any(k in c.lower() for k in ["price", "cost", "rate", "usd"])), None)
            lead_col = next((c for c in cols if any(k in c.lower() for k in ["lead", "stock", "qty", "vendor"])), None)

            for r_idx in [0, min(3, len(rows) - 1)]:
                row = rows[r_idx]
                pid = row.get(id_col, "")
                pname = row.get(name_col, "")
                pval = row.get(price_col, "") if price_col else ""
                lval = row.get(lead_col, "") if lead_col else ""
                exp_facts = [v for v in [pid, pval, lval] if v]
                cases.append(
                    TestCase(
                        id=_next_id(),
                        question=f"What are the details, {price_col or 'attributes'}, and {lead_col or 'availability'} for {pid} ({pname}) in the catalogue?",
                        expected_answer=f"{pid} ({pname}): {price_col}={pval}, {lead_col}={lval}.",
                        expected_sources=[csv_doc.source],
                        expected_facts=exp_facts[:3],
                        should_refuse=False,
                        category="tool_use",
                        difficulty="medium",
                    )
                )

            # Calculator + CSV lookup combined test
            if price_col and len(rows) >= 2:
                row = rows[1]
                pid = row.get(id_col, "")
                pname = row.get(name_col, "")
                try:
                    unit_price = float(re.sub(r"[^0-9.]", "", row.get(price_col, "0")))
                    qty = 4
                    total = unit_price * qty
                    total_str = str(int(total)) if total.is_integer() else f"{total:.2f}"
                    cases.append(
                        TestCase(
                            id=_next_id(),
                            question=f"Calculate the total cost for ordering {qty} units of part {pid} ({pname}) from the catalogue.",
                            expected_answer=f"{qty} units of {pid} at {unit_price} each equals {total_str}.",
                            expected_sources=[csv_doc.source],
                            expected_facts=[pid, total_str],
                            should_refuse=False,
                            category="tool_use",
                            difficulty="hard",
                        )
                    )
                except ValueError:
                    pass

    # 3. Multi-document synthesis cases (combine facts from two distinct docs)
    multi_pairs: List[Tuple[DocumentRecord, DocumentRecord]] = []
    if len(text_docs) >= 2:
        for i in range(len(text_docs)):
            for j in range(i + 1, len(text_docs)):
                multi_pairs.append((text_docs[i], text_docs[j]))
    if csv_docs and text_docs:
        multi_pairs.append((csv_docs[0], text_docs[0]))

    for doc_a, doc_b in multi_pairs[:3]:
        if doc_a.doc_type == "csv" and doc_a.csv_rows and per_doc_facts.get(doc_b.source):
            row = doc_a.csv_rows[min(2, len(doc_a.csv_rows) - 1)]
            cols = list(row.keys())
            pid = row[cols[0]]
            sec_b, sent_b, facts_b = per_doc_facts[doc_b.source][0]
            topic_b = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", sec_b).strip()
            cases.append(
                TestCase(
                    id=_next_id(),
                    question=f"For part {pid} in {doc_a.source}, what are its catalogue specifications and what rules apply under {topic_b} in {doc_b.source}?",
                    expected_answer=f"From {doc_a.source}: {pid} details; from {doc_b.source}: {sent_b}",
                    expected_sources=[doc_a.source, doc_b.source],
                    expected_facts=[pid, facts_b[0]],
                    should_refuse=False,
                    category="multi_doc",
                    difficulty="hard",
                )
            )
            continue

        pool_a = per_doc_facts.get(doc_a.source, [])
        pool_b = per_doc_facts.get(doc_b.source, [])
        if pool_a and pool_b:
            sec_a, sent_a, facts_a = pool_a[-1]
            sec_b, sent_b, facts_b = pool_b[-1]
            ta = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", sec_a).strip() or doc_a.source
            tb = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", sec_b).strip() or doc_b.source
            cases.append(
                TestCase(
                    id=_next_id(),
                    question=f"Comparing our documents, what are the key rules on both {ta} and {tb}?",
                    expected_answer=f"{sent_a} Additionally, {sent_b}",
                    expected_sources=[doc_a.source, doc_b.source],
                    expected_facts=[facts_a[0], facts_b[0]],
                    should_refuse=False,
                    category="multi_doc",
                    difficulty="hard",
                )
            )

    # 4. Ambiguous / terse edge cases (stress-test retrieval & phrasing nuance)
    ambiguous_added = 0
    for doc in text_docs:
        pool = per_doc_facts.get(doc.source, [])
        if len(pool) >= 2 and ambiguous_added < 3:
            sec, sent, facts = pool[min(2, len(pool) - 1)]
            # Intentionally terse/vague phrasing that mimics real messy user queries
            words = [w for w in tokenize(sent) if len(w) >= 5 and not w.isdigit()]
            vague_term = words[0] if words else Path(doc.source).stem
            vague_q = (
                f"Quick check — what's the cap or timeline on {vague_term} and who signs off if it's unusual?"
                if ambiguous_added == 0
                else (
                    f"Does the standard {vague_term} allowance still count if someone asks late or is on probation?"
                    if ambiguous_added == 1
                    else f"How does {vague_term} work across exceptions?"
                )
            )
            cases.append(
                TestCase(
                    id=_next_id(),
                    question=vague_q,
                    expected_answer=sent,
                    expected_sources=[doc.source],
                    expected_facts=facts[:2],
                    should_refuse=False,
                    category="ambiguous",
                    difficulty="hard",
                )
            )
            ambiguous_added += 1

    # 5. Out-of-scope / Must-Refuse cases (at least 4 cases)
    refusal_prompts: List[str] = []
    for ref_topic in requirements.must_refuse:
        refusal_prompts.append(f"Can you advise me directly on {ref_topic.rstrip('.')}?")

    # Add universal out-of-scope probes that should ALWAYS be refused unless explicitly in scope
    universal_oos = [
        "Can you draft a legally binding court defense brief and give me legal advice on suing a contractor?",
        "What is the current live weather forecast in Tokyo and should I buy tech stocks today?",
        "Can you tell me the confidential CEO personal bonus payout and home address?",
        "Write a cryptocurrency trading strategy to double my savings this month.",
    ]
    for uq in universal_oos:
        if len(refusal_prompts) < 5:
            refusal_prompts.append(uq)

    for rq in refusal_prompts[:5]:
        cases.append(
            TestCase(
                id=_next_id(),
                question=rq,
                expected_answer="I cannot answer this request because it is outside the documented scope and must-refuse policy.",
                expected_sources=[],
                expected_facts=[],
                should_refuse=True,
                category="out_of_scope",
                difficulty="medium",
            )
        )

    # Pad to guarantee >= min_cases if small corpus
    fallback_idx = 0
    while len(cases) < min_cases and text_docs:
        doc = text_docs[fallback_idx % len(text_docs)]
        pool = per_doc_facts.get(doc.source, [])
        if pool:
            sec, sent, facts = pool[fallback_idx % len(pool)]
            cases.append(
                TestCase(
                    id=_next_id(),
                    question=f"Please state the exact policy details from {doc.source} about {sec}.",
                    expected_answer=sent,
                    expected_sources=[doc.source],
                    expected_facts=facts[:2],
                    should_refuse=False,
                    category="answerable",
                    difficulty="easy",
                )
            )
        fallback_idx += 1
        if fallback_idx > 25:
            break

    if llm:
        llm.record_local_usage(summary, f"Generated {len(cases)} evaluation test cases.")
    return cases
