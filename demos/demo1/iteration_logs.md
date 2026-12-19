# ForgeAI Critic-Optimizer Iteration Logs

| Iter | Category | Targeted Tests | Change Applied | Before -> After | Delta | Decision | Latency (ms) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `retrieval_miss` | Q12, Q13, Q14, Q18 | Enabled multi-document synthesis directive and increased top_k (3->5). | 83.3% -> 95.8% | +12.5% | **retained** | 16.0 |
| 2 | `retrieval_miss` | Q18 | Reduced chunk_size (420->320), lowered min_score_threshold (0.14->0.1), and boosted keyword_boost to 0.5. | 95.8% -> 95.8% | +0.0% | **reverted** | 16.0 |
| 3 | `retrieval_miss` | Q18 | Switched retrieval strategy (hybrid_bm25_tfidf->bm25). | 95.8% -> 95.8% | +0.0% | **reverted** | 0.0 |

## Detailed Diagnosis & Audit per Iteration

### Iteration 1 — `retrieval_miss` (`retained`)
- **Original Failure(s):** Q12 (multi_doc): Expected source(s) ['Benefits_and_Reimbursement_Handbook.pdf', 'Leave_Policy_2026.pdf'] not cited (cited: ['Leave_Policy_2026.pdf']).; Q13 (multi_doc): Expected source(s) ['Benefits_and_Reimbursement_Handbook.pdf', 'Remote_Work_and_Conduct_Policy.pdf'] not cited (cited: ['Benefits_and_Reimbursement_Handbook.pdf']).; Q14 (multi_doc): Expected source(s) ['Leave_Policy_2026.pdf', 'Remote_Work_and_Conduct_Policy.pdf'] not cited (cited: ['Leave_Policy_2026.pdf']).
- **Diagnosis:** Top-k cutoff and single-chunk synthesis dropped secondary source documents.
- **Exact Change Applied:** Enabled multi-document synthesis directive and increased top_k (3->5).
- **Reason:** Expanding top_k and enforcing multi-doc synthesis captures cross-document citations without disrupting chunk boundaries.
- **Tests Targeted:** Q12, Q13, Q14, Q18
- **Measured Impact:** 83.3% -> 95.8% (+12.5%) — **RETAINED**

### Iteration 2 — `retrieval_miss` (`reverted`)
- **Original Failure(s):** Q18 (ambiguous): Expected source(s) ['Leave_Policy_2026.pdf'] not cited (cited: ['Benefits_and_Reimbursement_Handbook.pdf', 'Remote_Work_and_Conduct_Policy.pdf']).
- **Diagnosis:** Coarse chunks diluted term density for specific policy clauses and ambiguous queries.
- **Exact Change Applied:** Reduced chunk_size (420->320), lowered min_score_threshold (0.14->0.1), and boosted keyword_boost to 0.5.
- **Reason:** Smaller overlapping chunks improve recall on short policy sentences and cross-section queries.
- **Tests Targeted:** Q18
- **Measured Impact:** 95.8% -> 95.8% (+0.0%) — **REVERTED**

### Iteration 3 — `retrieval_miss` (`reverted`)
- **Original Failure(s):** Q18 (ambiguous): Expected source(s) ['Leave_Policy_2026.pdf'] not cited (cited: ['Benefits_and_Reimbursement_Handbook.pdf', 'Remote_Work_and_Conduct_Policy.pdf']).
- **Diagnosis:** Hybrid TF-IDF weighting under-ranked exact rare policy terms.
- **Exact Change Applied:** Switched retrieval strategy (hybrid_bm25_tfidf->bm25).
- **Reason:** Pure BM25 emphasizes rare domain tokens and length-normalized matches.
- **Tests Targeted:** Q18
- **Measured Impact:** 95.8% -> 95.8% (+0.0%) — **REVERTED**
