"""CSV Lookup tool for querying tabular catalogue/inventory/directory files.

Handles missing CSV values and duplicate product identifiers explicitly without crashing.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional


def csv_lookup(
    query: str,
    docs_dir: str | Path,
    column: Optional[str] = None,
    max_results: int = 5,
) -> Dict[str, Any]:
    """Search all CSV files inside ``docs_dir`` for rows matching ``query`` with row provenance."""
    root = Path(docs_dir)
    if not root.exists():
        return {"query": query, "matches": [], "sources": [], "error": f"Directory not found: {root}"}

    csv_files = sorted(root.rglob("*.csv"))
    if not csv_files:
        return {"query": query, "matches": [], "sources": [], "error": "No CSV files available."}

    q_lower = query.strip().lower()
    q_tokens = [t for t in re.findall(r"[a-z0-9\-_]+", q_lower) if len(t) > 1]
    scored_rows: List[tuple[float, str, int, Dict[str, str], List[str]]] = []

    for csv_path in csv_files:
        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row_num, row in enumerate(reader, start=1):
                    clean = {
                        k.strip(): (v.strip() if v is not None else "")
                        for k, v in row.items()
                        if k and k.strip()
                    }
                    if not any(clean.values()):
                        continue
                    missing_fields = [k for k, v in clean.items() if not v]

                    if column and column in clean:
                        haystack = clean[column].lower()
                    else:
                        haystack = " ".join(clean.values()).lower()

                    score = 0.0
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
                        scored_rows.append((score, csv_path.name, row_num, clean, missing_fields))
        except Exception:
            continue

    scored_rows.sort(key=lambda item: item[0], reverse=True)
    top = scored_rows[:max_results]
    matches = [
        {
            "source": src,
            "row_number": rnum,
            "score": round(sc, 2),
            "row": row,
            "missing_fields": missing,
        }
        for sc, src, rnum, row, missing in top
    ]

    # Detect duplicate identifiers in matched rows (e.g. duplicate part_no / id / sku)
    duplicate_ids: List[str] = []
    if top:
        first_keys = list(top[0][3].keys())
        id_col = next((k for k in first_keys if any(tag in k.lower() for tag in ("part_no", "id", "sku", "code"))), None)
        if id_col:
            id_counts = Counter(m["row"].get(id_col, "") for m in matches if m["row"].get(id_col))
            duplicate_ids = [k for k, cnt in id_counts.items() if cnt > 1]

    sources = sorted({src for _, src, _, _, _ in top})
    return {
        "query": query,
        "total_matches": len(scored_rows),
        "matches": matches,
        "sources": sources,
        "duplicate_ids_detected": duplicate_ids,
    }
