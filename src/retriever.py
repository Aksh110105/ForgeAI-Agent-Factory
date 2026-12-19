"""Document ingestion, chunking, manifest hashing, and hybrid BM25 + TF-IDF retrieval.

Handles PDF, TXT, Markdown, CSV, and JSON files with:
- Structured citation provenance (PDF page numbers, CSV row numbers, chunk IDs)
- Graceful malformed/corrupt PDF recovery
- SHA-256 duplicate-document deduplication
- Empty-file and empty-directory safety
- Zero paid vector-DB dependencies
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from pypdf import PdfReader

from src.schemas import DocumentManifest, DocumentManifestEntry, RetrievalConfig

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "get", "has", "have", "how", "i", "if", "in", "is", "it", "its", "may",
    "me", "my", "of", "on", "or", "our", "should", "that", "the", "their", "them",
    "there", "these", "they", "this", "to", "us", "was", "we", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
}

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".json"}


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize text while preserving codes (SP-101) and splitting hyphenated/snake_case tokens."""
    raw_tokens = re.findall(r"[a-zA-Z0-9]+(?:[-_/\.][a-zA-Z0-9]+)*", text.lower())
    tokens: List[str] = []
    for tok in raw_tokens:
        if len(tok) <= 1 and not tok.isdigit():
            continue
        if remove_stopwords and tok in STOPWORDS:
            continue
        tokens.append(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]", tok):
                if len(part) > 1 and (not remove_stopwords or part not in STOPWORDS):
                    tokens.append(part)
    return tokens


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class DocumentRecord:
    """Raw loaded document with provenance and hash metadata."""
    source: str
    path: Path
    doc_type: str
    text: str
    sections: List[Tuple[str, str, Optional[int]]] = field(default_factory=list)  # (section_label, text, page_num)
    csv_rows: List[Dict[str, str]] = field(default_factory=list)
    sha256: str = ""
    warnings: List[str] = field(default_factory=list)


@dataclass
class TextChunk:
    """Indexed chunk with full citation-level provenance."""
    chunk_id: str
    source: str
    section: str
    text: str
    tokens: List[str] = field(default_factory=list)
    page_number: Optional[int] = None
    csv_row_range: Optional[str] = None

    def citation_label(self) -> str:
        """Human-readable, auditable citation label tied to an actual retrieved chunk."""
        if self.page_number is not None:
            return f"{self.source} (p.{self.page_number}, {self.chunk_id})"
        if self.csv_row_range:
            return f"{self.source} ({self.csv_row_range}, {self.chunk_id})"
        return f"{self.source} ({self.section}, {self.chunk_id})"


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
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_heading, body))
                buffer = []
            current_heading = stripped.lstrip("# ").rstrip(":")
        else:
            buffer.append(line)
    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_heading, body))
    return sections or ([("General", text.strip())] if text.strip() else [])


def load_documents_with_manifest(
    docs_dir: Path | str,
    deduplicate: bool = True,
) -> Tuple[List[DocumentRecord], DocumentManifest]:
    """Load all supported documents from a directory and return an auditable DocumentManifest."""
    root = Path(docs_dir)
    if not root.exists():
        raise FileNotFoundError(f"Documents directory not found: {root}")

    records: List[DocumentRecord] = []
    manifest_entries: List[DocumentManifestEntry] = []
    seen_hashes: Dict[str, str] = {}
    scanned = 0

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        scanned += 1
        ext = path.suffix.lower()
        rel_path = str(path.relative_to(root)).replace("\\", "/")
        rel_name = path.name
        size_bytes = path.stat().st_size
        sha = _file_sha256(path)

        if size_bytes == 0:
            manifest_entries.append(
                DocumentManifestEntry(
                    filename=rel_name,
                    relative_path=rel_path,
                    doc_type=ext.lstrip("."),
                    size_bytes=0,
                    sha256=sha,
                    status="empty_skipped",
                    note="Zero-byte empty file skipped.",
                )
            )
            continue

        if deduplicate and sha in seen_hashes:
            manifest_entries.append(
                DocumentManifestEntry(
                    filename=rel_name,
                    relative_path=rel_path,
                    doc_type=ext.lstrip("."),
                    size_bytes=size_bytes,
                    sha256=sha,
                    status="duplicate_skipped",
                    note=f"Exact SHA-256 duplicate of '{seen_hashes[sha]}'; skipped to avoid index bias.",
                )
            )
            continue

        if ext == ".pdf":
            page_texts: List[str] = []
            sections: List[Tuple[str, str, Optional[int]]] = []
            warnings: List[str] = []
            try:
                reader = PdfReader(str(path), strict=False)
                for idx, page in enumerate(reader.pages, start=1):
                    try:
                        txt = (page.extract_text() or "").strip()
                    except Exception as page_exc:
                        warnings.append(f"Page {idx} unreadable: {page_exc}")
                        continue
                    if txt:
                        page_texts.append(txt)
                        for sec_title, sec_body in _split_into_sections(txt):
                            label = f"p.{idx}" if sec_title == "General" else f"p.{idx} - {sec_title}"
                            sections.append((label, sec_body, idx))
            except Exception as exc:
                manifest_entries.append(
                    DocumentManifestEntry(
                        filename=rel_name,
                        relative_path=rel_path,
                        doc_type="pdf",
                        size_bytes=size_bytes,
                        sha256=sha,
                        status="parse_error",
                        note=f"Malformed or unreadable PDF skipped: {exc}",
                    )
                )
                continue

            full_text = "\n\n".join(page_texts).strip()
            if not full_text:
                manifest_entries.append(
                    DocumentManifestEntry(
                        filename=rel_name,
                        relative_path=rel_path,
                        doc_type="pdf",
                        size_bytes=size_bytes,
                        sha256=sha,
                        status="empty_skipped",
                        note="PDF contained no extractable text.",
                    )
                )
                continue

            seen_hashes[sha] = rel_name
            records.append(DocumentRecord(rel_name, path, "pdf", full_text, sections, sha256=sha, warnings=warnings))
            manifest_entries.append(
                DocumentManifestEntry(
                    filename=rel_name,
                    relative_path=rel_path,
                    doc_type="pdf",
                    size_bytes=size_bytes,
                    sha256=sha,
                    status="loaded",
                    pages_or_rows=len(page_texts),
                    note="; ".join(warnings),
                )
            )

        elif ext in {".txt", ".md"}:
            txt = path.read_text(encoding="utf-8", errors="ignore").strip()
            if not txt:
                manifest_entries.append(
                    DocumentManifestEntry(
                        filename=rel_name,
                        relative_path=rel_path,
                        doc_type=ext.lstrip("."),
                        size_bytes=size_bytes,
                        sha256=sha,
                        status="empty_skipped",
                        note="Whitespace-only text file skipped.",
                    )
                )
                continue
            seen_hashes[sha] = rel_name
            secs = [(lbl, body, None) for lbl, body in _split_into_sections(txt)]
            records.append(DocumentRecord(rel_name, path, ext.lstrip("."), txt, secs, sha256=sha))
            manifest_entries.append(
                DocumentManifestEntry(
                    filename=rel_name,
                    relative_path=rel_path,
                    doc_type=ext.lstrip("."),
                    size_bytes=size_bytes,
                    sha256=sha,
                    status="loaded",
                    pages_or_rows=len(secs),
                )
            )

        elif ext == ".csv":
            rows: List[Dict[str, str]] = []
            try:
                with path.open("r", encoding="utf-8-sig", newline="") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        clean_row = {
                            k.strip(): (v.strip() if v is not None else "")
                            for k, v in row.items()
                            if k and k.strip()
                        }
                        if any(clean_row.values()):
                            rows.append(clean_row)
            except Exception as exc:
                manifest_entries.append(
                    DocumentManifestEntry(
                        filename=rel_name,
                        relative_path=rel_path,
                        doc_type="csv",
                        size_bytes=size_bytes,
                        sha256=sha,
                        status="parse_error",
                        note=f"CSV parse error: {exc}",
                    )
                )
                continue

            if not rows:
                manifest_entries.append(
                    DocumentManifestEntry(
                        filename=rel_name,
                        relative_path=rel_path,
                        doc_type="csv",
                        size_bytes=size_bytes,
                        sha256=sha,
                        status="empty_skipped",
                        note="CSV file contained no data rows.",
                    )
                )
                continue

            seen_hashes[sha] = rel_name
            lines = [
                "; ".join(f"{k}: {v if v else '[MISSING]'}" for k, v in row.items())
                for row in rows
            ]
            full_text = "\n".join(lines)
            sections = [(f"row {i + 1}", line, i + 1) for i, line in enumerate(lines)]
            records.append(DocumentRecord(rel_name, path, "csv", full_text, sections, csv_rows=rows, sha256=sha))
            manifest_entries.append(
                DocumentManifestEntry(
                    filename=rel_name,
                    relative_path=rel_path,
                    doc_type="csv",
                    size_bytes=size_bytes,
                    sha256=sha,
                    status="loaded",
                    pages_or_rows=len(rows),
                )
            )

        elif ext == ".json":
            raw = path.read_text(encoding="utf-8", errors="ignore").strip()
            if not raw:
                manifest_entries.append(
                    DocumentManifestEntry(
                        filename=rel_name,
                        relative_path=rel_path,
                        doc_type="json",
                        size_bytes=size_bytes,
                        sha256=sha,
                        status="empty_skipped",
                        note="Empty JSON file skipped.",
                    )
                )
                continue
            try:
                parsed = json.loads(raw)
                pretty = json.dumps(parsed, indent=2)
            except json.JSONDecodeError:
                pretty = raw
            seen_hashes[sha] = rel_name
            records.append(DocumentRecord(rel_name, path, "json", pretty, [("json", pretty, None)], sha256=sha))
            manifest_entries.append(
                DocumentManifestEntry(
                    filename=rel_name,
                    relative_path=rel_path,
                    doc_type="json",
                    size_bytes=size_bytes,
                    sha256=sha,
                    status="loaded",
                    pages_or_rows=1,
                )
            )

    manifest = DocumentManifest(
        docs_dir=str(root),
        total_files_scanned=scanned,
        loaded_count=len(records),
        skipped_count=scanned - len(records),
        entries=manifest_entries,
    )
    return records, manifest


def load_documents(docs_dir: Path | str, deduplicate: bool = True) -> List[DocumentRecord]:
    """Load all readable, deduplicated documents from ``docs_dir``."""
    docs, _ = load_documents_with_manifest(docs_dir, deduplicate=deduplicate)
    return docs


def chunk_documents(docs: Sequence[DocumentRecord], config: RetrievalConfig) -> List[TextChunk]:
    """Chunk loaded documents preserving page numbers, CSV row ranges, and chunk IDs."""
    chunks: List[TextChunk] = []
    max_chars = config.chunk_size
    overlap = min(config.chunk_overlap, max_chars // 2)

    for doc in docs:
        if doc.doc_type == "csv":
            batch: List[str] = []
            batch_len = 0
            start_row = 1
            for idx, (_, row_text, _) in enumerate(doc.sections, start=1):
                if batch and batch_len + len(row_text) + 1 > max_chars:
                    text = "\n".join(batch)
                    row_range = f"rows {start_row}-{idx - 1}"
                    cid = f"{doc.source}#rows_{start_row}_{idx - 1}"
                    chunks.append(
                        TextChunk(
                            chunk_id=cid,
                            source=doc.source,
                            section=row_range,
                            text=text,
                            tokens=tokenize(text),
                            csv_row_range=row_range,
                        )
                    )
                    batch = [row_text]
                    batch_len = len(row_text)
                    start_row = idx
                else:
                    batch.append(row_text)
                    batch_len += len(row_text) + 1
            if batch:
                text = "\n".join(batch)
                row_range = f"rows {start_row}-{len(doc.sections)}"
                cid = f"{doc.source}#rows_{start_row}_{len(doc.sections)}"
                chunks.append(
                    TextChunk(
                        chunk_id=cid,
                        source=doc.source,
                        section=row_range,
                        text=text,
                        tokens=tokenize(text),
                        csv_row_range=row_range,
                    )
                )
            continue

        chunk_counter = 0
        for sec_label, sec_body, page_num in doc.sections:
            body = re.sub(r"\s+", " ", sec_body).strip()
            if not body:
                continue
            if len(body) <= max_chars:
                chunk_counter += 1
                cid = f"{doc.source}#c{chunk_counter}"
                chunks.append(
                    TextChunk(
                        chunk_id=cid,
                        source=doc.source,
                        section=sec_label,
                        text=body,
                        tokens=tokenize(f"{sec_label} {body}"),
                        page_number=page_num,
                    )
                )
                continue

            sentences = re.split(r"(?<=[.!?])\s+", body)
            current = ""
            for sent in sentences:
                if len(current) + len(sent) + 1 <= max_chars:
                    current = f"{current} {sent}".strip()
                else:
                    if current:
                        chunk_counter += 1
                        cid = f"{doc.source}#c{chunk_counter}"
                        chunks.append(
                            TextChunk(
                                chunk_id=cid,
                                source=doc.source,
                                section=sec_label,
                                text=current,
                                tokens=tokenize(f"{sec_label} {current}"),
                                page_number=page_num,
                            )
                        )
                        tail = current[-overlap:] if overlap > 0 else ""
                        current = f"{tail} {sent}".strip()
                    else:
                        step = max(50, max_chars - overlap)
                        for start in range(0, len(sent), step):
                            piece = sent[start : start + max_chars].strip()
                            if piece:
                                chunk_counter += 1
                                cid = f"{doc.source}#c{chunk_counter}"
                                chunks.append(
                                    TextChunk(
                                        chunk_id=cid,
                                        source=doc.source,
                                        section=sec_label,
                                        text=piece,
                                        tokens=tokenize(f"{sec_label} {piece}"),
                                        page_number=page_num,
                                    )
                                )
                        current = ""
            if current:
                chunk_counter += 1
                cid = f"{doc.source}#c{chunk_counter}"
                chunks.append(
                    TextChunk(
                        chunk_id=cid,
                        source=doc.source,
                        section=sec_label,
                        text=current,
                        tokens=tokenize(f"{sec_label} {current}"),
                        page_number=page_num,
                    )
                )

    return chunks


class HybridRetriever:
    """Pure-Python BM25 + TF-IDF Cosine hybrid retriever with cross-document recall."""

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
            self.idf[term] = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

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
        ensure_doc_diversity: bool = False,
    ) -> List[RetrievedChunk]:
        """Return top-k relevant chunks ranked by BM25 + TF-IDF cosine + phrase/section boost."""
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

            phrase_boost = 0.0
            chunk_lower = chunk.text.lower()
            sec_lower = f"{chunk.source} {chunk.section}".lower()
            for term in matched:
                if any(ch.isdigit() for ch in term) and term in chunk_lower:
                    phrase_boost += 0.15
                if term in sec_lower and len(term) >= 4:
                    phrase_boost += 0.06
            if len(q_tokens) >= 2:
                bigrams = [f"{q_tokens[i]} {q_tokens[i+1]}" for i in range(len(q_tokens) - 1)]
                if any(bg in chunk_lower or bg in sec_lower for bg in bigrams):
                    phrase_boost += 0.14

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
        if ensure_doc_diversity and len(scored) > k:
            # Ensure cross-document queries surface top hit from each relevant document
            seen_docs: set[str] = set()
            diverse: List[RetrievedChunk] = []
            for h in scored:
                if h.chunk.source not in seen_docs:
                    diverse.append(h)
                    seen_docs.add(h.chunk.source)
                if len(diverse) >= k:
                    break
            for h in scored:
                if len(diverse) >= k:
                    break
                if h not in diverse:
                    diverse.append(h)
            return diverse[:k]

        return scored[:k]

    def corpus_summary(self, max_chars_per_doc: int = 800) -> str:
        """Compact summary of all documents for token-efficient LLM prompts."""
        parts: List[str] = []
        for doc in self.docs:
            headings = [lbl for lbl, _, _ in doc.sections[:8]]
            snippet = re.sub(r"\s+", " ", doc.text)[:max_chars_per_doc]
            parts.append(
                f"- File: {doc.source} ({doc.doc_type}) | Sections: {', '.join(headings[:6])}\n"
                f"  Preview: {snippet}"
            )
        return "\n".join(parts)
