# ForgeAI Critic-Optimizer Iteration Logs

| Iter | Category | Targeted Tests | Change Applied | Before -> After | Delta | Decision | Latency (ms) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `prompt_defect` | Q07, Q13 | Added factual-precision & explicit-citation directive and bumped top_k (4->5). | 87.0% -> 91.3% | +4.3% | **retained** | 56719.0 |
| 2 | `prompt_defect` | Q13 | Reduced chunk_size (420->320) with overlap 85. | 91.3% -> 95.7% | +4.3% | **retained** | 45938.0 |
| 3 | `wrong_refusal` | Q14 | Lower the min_score_threshold from 0.14 to 0.08 and increase top_k from 5 to 8. | 95.7% -> 87.0% | -8.7% | **reverted** | 51547.0 |

## Detailed Diagnosis & Audit per Iteration

### Iteration 1 — `prompt_defect` (`retained`)
- **Original Failure(s):** Q07 (answerable): Missing key expected fact(s): ['Net 30', 'payment', 'terms'].; Q13 (multi_doc): Missing key expected fact(s): ['procurement'].
- **Diagnosis:** Expected documents were retrieved, but key numeric figures or secondary facts were omitted.
- **Exact Change Applied:** Added factual-precision & explicit-citation directive and bumped top_k (4->5).
- **Reason:** Constraining the synthesis step to retain exact policy numbers directly targets missed atomic facts.
- **Tests Targeted:** Q07, Q13
- **Measured Impact:** 87.0% -> 91.3% (+4.3%) — **RETAINED**

### Iteration 2 — `prompt_defect` (`retained`)
- **Original Failure(s):** Q13 (multi_doc): Missing key expected fact(s): ['procurement'].
- **Diagnosis:** Target fact sat inside a long section chunk that ranked below another paragraph.
- **Exact Change Applied:** Reduced chunk_size (420->320) with overlap 85.
- **Reason:** Tighter chunks increase sentence-level precision for specific policy figures.
- **Tests Targeted:** Q13
- **Measured Impact:** 91.3% -> 95.7% (+4.3%) — **RETAINED**

### Iteration 3 — `wrong_refusal` (`reverted`)
- **Original Failure(s):** Q14 (multi_doc): Agent wrongly refused an answerable (multi_doc) question.
- **Diagnosis:** The min_score_threshold is too restrictive for multi-document queries, causing the system to discard relevant chunks that contain partial information needed to synthesize the final answer.
- **Exact Change Applied:** Lower the min_score_threshold from 0.14 to 0.08 and increase top_k from 5 to 8.
- **Reason:** Multi-document questions often require retrieving information from multiple sources where individual chunk relevance scores might be lower than a single-document query. Increasing top_k ensures broader context coverage, while lowering the threshold prevents premature refusal due to strict scoring.
- **Tests Targeted:** Q14
- **Measured Impact:** 95.7% -> 87.0% (-8.7%) — **REVERTED**
