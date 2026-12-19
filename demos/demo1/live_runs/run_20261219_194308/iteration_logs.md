# ForgeAI Critic-Optimizer Iteration Logs

| Iter | Category | Targeted Tests | Change Applied | Before -> After | Delta | Decision | Latency (ms) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `prompt_defect` | Q02, Q03, Q04, Q10, Q12 (+1 more) | Added factual-precision & explicit-citation directive and bumped top_k (3->4). | 69.6% -> 82.6% | +13.0% | **retained** | 47875.0 |
| 2 | `prompt_defect` | Q10, Q12, Q14 | Increase top_k from 4 to 8 and enable a sliding window context expansion. | 82.6% -> 82.6% | +0.0% | **retained** | 57219.0 |
| 3 | `prompt_defect` | Q02, Q12, Q14, Q18 | Reduced chunk_size (420->320) with overlap 85. | 82.6% -> 87.0% | +4.3% | **retained** | 59609.0 |

## Detailed Diagnosis & Audit per Iteration

### Iteration 1 — `prompt_defect` (`retained`)
- **Original Failure(s):** Q02 (answerable): Missing key expected fact(s): ['oceanai', 'maritime', 'group'].; Q03 (answerable): Missing key expected fact(s): ['oceanai', 'maritime', 'group'].; Q04 (answerable): Missing key expected fact(s): ['USD 1,200'].
- **Diagnosis:** Expected documents were retrieved, but key numeric figures or secondary facts were omitted.
- **Exact Change Applied:** Added factual-precision & explicit-citation directive and bumped top_k (3->4).
- **Reason:** Constraining the synthesis step to retain exact policy numbers directly targets missed atomic facts.
- **Tests Targeted:** Q02, Q03, Q04, Q10, Q12, Q14
- **Measured Impact:** 69.6% -> 82.6% (+13.0%) — **RETAINED**

### Iteration 2 — `prompt_defect` (`retained`)
- **Original Failure(s):** Q10 (answerable): Missing key expected fact(s): ['after', 'passing'].; Q12 (multi_doc): Missing key expected fact(s): ['carried-over'].; Q14 (multi_doc): Missing key expected fact(s): ['carried-over'].
- **Diagnosis:** The retrieval strategy is failing to capture context across document boundaries and temporal sequences, leading to missing 'carried-over' and 'after/passing' state information.
- **Exact Change Applied:** Increase top_k from 4 to 8 and enable a sliding window context expansion.
- **Reason:** The current top_k is too restrictive for multi-document reasoning tasks where state transitions (carried-over) or sequential events (after/passing) are spread across different chunks.
- **Tests Targeted:** Q10, Q12, Q14
- **Measured Impact:** 82.6% -> 82.6% (+0.0%) — **RETAINED**

### Iteration 3 — `prompt_defect` (`retained`)
- **Original Failure(s):** Q02 (answerable): Missing key expected fact(s): ['oceanai', 'maritime', 'group'].; Q12 (multi_doc): Missing key expected fact(s): ['carried-over'].; Q14 (multi_doc): Missing key expected fact(s): ['carried-over'].
- **Diagnosis:** Target fact sat inside a long section chunk that ranked below another paragraph.
- **Exact Change Applied:** Reduced chunk_size (420->320) with overlap 85.
- **Reason:** Tighter chunks increase sentence-level precision for specific policy figures.
- **Tests Targeted:** Q02, Q12, Q14, Q18
- **Measured Impact:** 82.6% -> 87.0% (+4.3%) — **RETAINED**
