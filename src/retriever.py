"""Document ingestion, chunking, and hybrid BM25 + TF-IDF retrieval engine.

Works fully offline on any folder of PDF, TXT, Markdown, CSV, or JSON files with zero
paid services or fragile vector-store dependencies.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from pypdf import PdfReader

from src.schemas import RetrievalConfig

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "get", "has", "have", "how", "i", "if", "in", "is", "it", "its", "may",
    "me", "my", "of", "on", "or", "our", "should", "that", "the", "their", "them",
    "there", "these", "they", "this", "to", "us", "was", "we", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
}

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".json"}


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize text while preserving alphanumeric codes (e.g. SP-401, 25, USD)."""
    raw_tokens = re.findall(r"[a-zA-Z0-9]+(?:[-_/\.][a-zA-Z0-9]+)*", text.lower())
    tokens: List[str] = []
    for tok in raw_tokens:
        if len(tok) <= 1 and not tok.isdigit():
            continue
        if remove_stopwords and tok in STOPWORDS:
            continue
        tokens.append(tok)
        # Also split hyphenated / snake_case codes so "sp-401" -> "401" and "unit_price_usd" -> "unit","price","usd"
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]", tok):
                if len(part) > 1 and (not remove_stopwords or part not in STOPWORDS):
                    tokens.append(part)
    return tokens


@dataclass
class DocumentRecord:
    """Raw loaded document from a folder."""
    source: str
    path: Path
    doc_type: str
    text: str
    sections: List[Tuple[str, str]] = field(default_factory=list)  # (section_label, text)
    csv_rows: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class TextChunk:
    """Indexed chunk with source provenance."""
    chunk_id: str
    source: str
    section: str
    text: str
    tokens: List[str] = field(default_factory=list)


@dataclass
class RetrievedChunk:
    """Scored retrieval hit."""
    chunk: TextChunk
    score: float
    bm25_score: float
    tfidf_score: float
    matched_terms: List[str] = field(default_factory=list)


def _split_into_sections(text: str) -> List[Tuple[str, str]]:
    """Split text into logical heading/paragraph sections when headings exist."""
    lines = text.splitlines()
    sections: List[Tuple[str, str]] = []
    current_heading = "General"
    buffer: List[str] = []

    heading_pattern = re.compile(
        r"^(?:#{1,4}\s+.+|\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}|[A-Z][A-Z0-9\s&/\-]{3,60}:?)$"
    )
    for line in lines:
        stripped = line.strip()
        if stripped and heading_pattern.match(stripped) and len(stripped) < 90:
            if buffer:
                sections.append((current_heading, "\n".join(buffer).strip()))
                buffer = []
            current_heading = stripped.lstrip("# ").rstrip(":")
        else:
            buffer.append(line)
    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_heading, body))
    return sections or [("General", text.strip())]


def load_documents(docs_dir: Path | str) -> List[DocumentRecord]:
    """Load all supported documents from a directory recursively."""
    root = Path(docs_dir)
    if not root.exists():
        raise FileNotFoundError(f"Documents directory not found: {root}")

    records: List[DocumentRecord] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        ext = path.suffix.lower()
        rel_name = path.name

        if ext == ".pdf":
            reader = PdfReader(str(path))
            page_texts: List[str] = []
            sections: List[Tuple[str, str]] = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    page_texts.append(txt)
                    for sec_title, sec_body in _split_into_sections(txt):
                        label = f"p.{idx}" if sec_title == "General" else f"p.{idx} - {sec_title}"
                        sections.append((label, sec_body))
            full_text = "\n\n".join(page_texts)
            records.append(DocumentRecord(rel_name, path, "pdf", full_text, sections))

        elif ext in {".txt", ".md"}:
            txt = path.read_text(encoding="utf-8", errors="ignore").strip()
            records.append(DocumentRecord(rel_name, path, ext.lstrip("."), txt, _split_into_sections(txt)))

        elif ext == ".csv":
            rows: List[Dict[str, str]] = []
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    clean_row = {k.strip(): (v.strip() if v else "") for k, v in row.items() if k}
                    rows.append(clean_row)
            lines = [
                "; ".join(f"{k}: {v}" for k, v in row.items() if v)
                for row in rows
            ]
            full_text = "\n".join(lines)
            sections = [(f"row {i + 1}", line) for i, line in enumerate(lines)]
            records.append(DocumentRecord(rel_name, path, "csv", full_text, sections, csv_rows=rows))

        elif ext == ".json":
            raw = path.read_text(encoding="utf-8", errors="ignore")
            try:
                parsed = json.loads(raw)
                pretty = json.dumps(parsed, indent=2)
            except json.JSONDecodeError:
                pretty = raw
            records.append(DocumentRecord(rel_name, path, "json", pretty, [("json", pretty)]))

    return records


def chunk_documents(docs: Sequence[DocumentRecord], config: RetrievalConfig) -> List[TextChunk]:
    """Chunk loaded documents respecting chunk_size, chunk_overlap, and sentence boundaries."""
    chunks: List[TextChunk] = []
    max_chars = config.chunk_size
    overlap = min(config.chunk_overlap, max_chars // 2)

    for doc in docs:
        if doc.doc_type == "csv":
            # Group small batches of CSV rows so each row stays intact
            batch: List[str] = []
            batch_len = 0
            start_row = 1
            for idx, (_, row_text) in enumerate(doc.sections, start=1):
                if batch and batch_len + len(row_text) + 1 > max_chars:
                    text = "\n".join(batch)
                    cid = f"{doc.source}#rows_{start_row}_{idx - 1}"
                    chunks.append(TextChunk(cid, doc.source, f"rows {start_row}-{idx - 1}", text, tokenize(text)))
                    batch = [row_text]
                    batch_len = len(row_text)
                    start_row = idx
                else:
                    batch.append(row_text)
                    batch_len += len(row_text) + 1
            if batch:
                text = "\n".join(batch)
                cid = f"{doc.source}#rows_{start_row}_{len(doc.sections)}"
                chunks.append(
                    TextChunk(cid, doc.source, f"rows {start_row}-{len(doc.sections)}", text, tokenize(text))
                )
            continue

        chunk_counter = 0
        for sec_label, sec_body in doc.sections:
            body = re.sub(r"\s+", " ", sec_body).strip()
            if not body:
                continue
            if len(body) <= max_chars:
                chunk_counter += 1
                cid = f"{doc.source}#c{chunk_counter}"
                chunks.append(TextChunk(cid, doc.source, sec_label, body, tokenize(body)))
                continue

            # Split along sentence boundaries
            sentences = re.split(r"(?<=[.!?])\s+", body)
            current = ""
            for sent in sentences:
                if len(current) + len(sent) + 1 <= max_chars:
                    current = f"{current} {sent}".strip()
                else:
                    if current:
                        chunk_counter += 1
                        cid = f"{doc.source}#c{chunk_counter}"
                        chunks.append(TextChunk(cid, doc.source, sec_label, current, tokenize(current)))
                        tail = current[-overlap:] if overlap > 0 else ""
                        current = f"{tail} {sent}".strip()
                    else:
                        # Single very long sentence
                        step = max(50, max_chars - overlap)
                        for start in range(0, len(sent), step):
                            piece = sent[start : start + max_chars].strip()
                            if piece:
                                chunk_counter += 1
                                cid = f"{doc.source}#c{chunk_counter}"
                                chunks.append(TextChunk(cid, doc.source, sec_label, piece, tokenize(piece)))
                        current = ""
            if current:
                chunk_counter += 1
                cid = f"{doc.source}#c{chunk_counter}"
                chunks.append(TextChunk(cid, doc.source, sec_label, current, tokenize(current)))

    return chunks


class HybridRetriever:
    """Pure-Python BM25 + TF-IDF Cosine hybrid retriever."""

    def __init__(self, docs: Sequence[DocumentRecord], config: Optional[RetrievalConfig] = None) -> None:
        self.docs = list(docs)
        self.config = config or RetrievalConfig()
        self.chunks: List[TextChunk] = chunk_documents(self.docs, self.config)
        self._build_index()

    def _build_index(self) -> None:
        self.n_docs = len(self.chunks)
        self.doc_freqs: Counter[str] = Counter()
        self.chunk_tfs: List[Counter[str]] = []
        self.chunk_lengths: List[int] = []

        for chunk in self.chunks:
            tf = Counter(chunk.tokens)
            self.chunk_tfs.append(tf)
            self.chunk_lengths.append(len(chunk.tokens))
            for term in tf:
                self.doc_freqs[term] += 1

        self.avg_len = (sum(self.chunk_lengths) / self.n_docs) if self.n_docs else 1.0
        self.idf: Dict[str, float] = {}
        for term, df in self.doc_freqs.items():
            # BM25-smooth IDF
            self.idf[term] = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

        # Precompute TF-IDF L2 norms
        self.tfidf_vecs: List[Dict[str, float]] = []
        self.tfidf_norms: List[float] = []
        for tf in self.chunk_tfs:
            vec = {t: (1.0 + math.log(c)) * self.idf.get(t, 0.0) for t, c in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.tfidf_vecs.append(vec)
            self.tfidf_norms.append(norm)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        """Return top-k relevant chunks ranked by BM25 + TF-IDF cosine + exact phrase bonus."""
        if not self.chunks:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        k = top_k if top_k is not None else self.config.top_k
        threshold = min_score if min_score is not None else self.config.min_score_threshold
        q_tf = Counter(q_tokens)
        q_vec = {t: (1.0 + math.log(c)) * self.idf.get(t, 0.5) for t, c in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        k1, b = 1.5, 0.75
        raw_hits: List[Tuple[int, float, float, List[str]]] = []
        max_bm25 = 1e-9

        q_lower = query.lower()
        for idx, chunk in enumerate(self.chunks):
            tf = self.chunk_tfs[idx]
            dl = self.chunk_lengths[idx] or 1
            bm25 = 0.0
            matched: List[str] = []
            for term in q_tf:
                if term in tf:
                    matched.append(term)
                    f = tf[term]
                    idf = self.idf.get(term, 0.0)
                    bm25 += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self.avg_len))
            if bm25 > max_bm25:
                max_bm25 = bm25

            dot = sum(q_vec[t] * self.tfidf_vecs[idx].get(t, 0.0) for t in q_vec)
            tfidf_cos = dot / (q_norm * self.tfidf_norms[idx])

            # Exact multi-word phrase or code boost
            phrase_boost = 0.0
            chunk_lower = chunk.text.lower()
            for term in matched:
                if any(ch.isdigit() for ch in term) and term in chunk_lower:
                    phrase_boost += 0.15
            if len(q_tokens) >= 2:
                bigrams = [f"{q_tokens[i]} {q_tokens[i+1]}" for i in range(len(q_tokens) - 1)]
                if any(bg in chunk_lower for bg in bigrams):
                    phrase_boost += 0.12

            raw_hits.append((idx, bm25, tfidf_cos + phrase_boost * self.config.keyword_boost, matched))

        scored: List[RetrievedChunk] = []
        unique_q_terms = max(1, len(set(q_tokens)))
        for idx, bm25, tfidf_cos, matched in raw_hits:
            if not matched:
                continue
            norm_bm25 = bm25 / max_bm25 if max_bm25 > 0 else 0.0
            coverage = len(set(matched)) / unique_q_terms
            if self.config.strategy == "bm25":
                final = 0.75 * norm_bm25 + 0.25 * coverage
            elif self.config.strategy == "tfidf":
                final = 0.75 * min(1.0, tfidf_cos) + 0.25 * coverage
            else:
                final = 0.45 * min(1.0, tfidf_cos) + 0.35 * norm_bm25 + 0.20 * coverage
            final = round(min(1.0, final), 4)
            if final >= threshold:
                scored.append(
                    RetrievedChunk(
                        chunk=self.chunks[idx],
                        score=final,
                        bm25_score=round(bm25, 4),
                        tfidf_score=round(tfidf_cos, 4),
                        matched_terms=sorted(set(matched)),
                    )
                )

        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]

    def corpus_summary(self, max_chars_per_doc: int = 800) -> str:
        """Compact summary of all documents for token-efficient LLM prompts."""
        parts: List[str] = []
        for doc in self.docs:
            headings = [lbl for lbl, _ in doc.sections[:8]]
            snippet = re.sub(r"\s+", " ", doc.text)[:max_chars_per_doc]
            parts.append(
                f"- File: {doc.source} ({doc.doc_type}) | Sections: {', '.join(headings[:6])}\n"
                f"  Preview: {snippet}"
            )
        return "\n".join(parts)
