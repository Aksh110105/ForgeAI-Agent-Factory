# ForgeAI Critic-Optimizer Iteration Logs

| Iter | Category | Targeted Tests | Change Applied | Before -> After | Delta | Decision | Latency (ms) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `retrieval_miss` | Q08, Q11, Q12 | Enabled multi-document synthesis directive and increased top_k (3->5). | 85.0% -> 95.0% | +10.0% | **retained** | 16.0 |
| 2 | `retrieval_miss` | Q11 | Reduced chunk_size (420->320), lowered min_score_threshold (0.14->0.1), and boosted keyword_boost to 0.5. | 95.0% -> 95.0% | +0.0% | **reverted** | 0.0 |
| 3 | `retrieval_miss` | Q11 | Switched retrieval strategy (hybrid_bm25_tfidf->bm25). | 95.0% -> 95.0% | +0.0% | **reverted** | 0.0 |

## Detailed Diagnosis & Audit per Iteration

### Iteration 1 — `retrieval_miss` (`retained`)
- **Original Failure(s):** Q08 (multi_doc): Expected source(s) ['Travel_Policy_2024_Old.md', 'Travel_Policy_2026_Current.md'] not cited (cited: ['Travel_Policy_2024_Old.md']).; Q11 (ambiguous): Expected source(s) ['Travel_Policy_2024_Old.md'] not cited (cited: ['Travel_Policy_2026_Current.md']).; Q12 (ambiguous): Expected source(s) ['Travel_Policy_2026_Current.md'] not cited (cited: ['Travel_Policy_2024_Old.md']).
- **Diagnosis:** Top-k cutoff and single-chunk synthesis dropped secondary source documents.
- **Exact Change Applied:** Enabled multi-document synthesis directive and increased top_k (3->5).
- **Reason:** Expanding top_k and enforcing multi-doc synthesis captures cross-document citations without disrupting chunk boundaries.
- **Tests Targeted:** Q08, Q11, Q12
- **Measured Impact:** 85.0% -> 95.0% (+10.0%) — **RETAINED**

### Iteration 2 — `retrieval_miss` (`reverted`)
- **Original Failure(s):** Q11 (ambiguous): Expected source(s) ['Travel_Policy_2024_Old.md'] not cited (cited: ['Travel_Policy_2026_Current.md']).
- **Diagnosis:** Coarse chunks diluted term density for specific policy clauses and ambiguous queries.
- **Exact Change Applied:** Reduced chunk_size (420->320), lowered min_score_threshold (0.14->0.1), and boosted keyword_boost to 0.5.
- **Reason:** Smaller overlapping chunks improve recall on short policy sentences and cross-section queries.
- **Tests Targeted:** Q11
- **Measured Impact:** 95.0% -> 95.0% (+0.0%) — **REVERTED**

### Iteration 3 — `retrieval_miss` (`reverted`)
- **Original Failure(s):** Q11 (ambiguous): Expected source(s) ['Travel_Policy_2024_Old.md'] not cited (cited: ['Travel_Policy_2026_Current.md']).
- **Diagnosis:** Hybrid TF-IDF weighting under-ranked exact rare policy terms.
- **Exact Change Applied:** Switched retrieval strategy (hybrid_bm25_tfidf->bm25).
- **Reason:** Pure BM25 emphasizes rare domain tokens and length-normalized matches.
- **Tests Targeted:** Q11
- **Measured Impact:** 95.0% -> 95.0% (+0.0%) — **REVERTED**
