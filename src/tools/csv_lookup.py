"""CSV Lookup tool for querying tabular catalogue/inventory/directory files."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def csv_lookup(
    query: str,
    docs_dir: str | Path,
    column: Optional[str] = None,
    max_results: int = 5,
) -> Dict[str, Any]:
    """Search all CSV files inside ``docs_dir`` for rows matching ``query``."""
    root = Path(docs_dir)
    if not root.exists():
        return {"query": query, "matches": [], "sources": [], "error": f"Directory not found: {root}"}

    csv_files = sorted(root.rglob("*.csv"))
    if not csv_files:
        return {"query": query, "matches": [], "sources": [], "error": "No CSV files available."}

    q_lower = query.strip().lower()
    q_tokens = [t for t in re.findall(r"[a-z0-9\-_]+", q_lower) if len(t) > 1]
    scored_rows: List[tuple[float, str, Dict[str, str]]] = []

    for csv_path in csv_files:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                clean = {k.strip(): (v.strip() if v else "") for k, v in row.items() if k}
                if column and column in clean:
                    haystack = clean[column].lower()
                else:
                    haystack = " ".join(clean.values()).lower()

                score = 0.0
                # Exact match on any single field value gets highest priority (e.g. part code SP-101)
                for val in clean.values():
                    v_low = val.lower()
                    if v_low and (v_low == q_lower or (len(v_low) >= 4 and v_low in q_lower)):
                        score += 5.0
                if q_lower and q_lower in haystack:
                    score += 3.0
                for tok in q_tokens:
                    if tok in haystack:
                        score += 1.5 if any(ch.isdigit() for ch in tok) else 1.0

                if score > 0:
                    scored_rows.append((score, csv_path.name, clean))

    scored_rows.sort(key=lambda item: item[0], reverse=True)
    top = scored_rows[:max_results]
    matches = [{"source": src, "score": round(sc, 2), "row": row} for sc, src, row in top]
    sources = sorted({src for _, src, _ in top})
    return {
        "query": query,
        "total_matches": len(scored_rows),
        "matches": matches,
        "sources": sources,
    }
