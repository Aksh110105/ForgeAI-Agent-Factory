# ForgeAI Critic-Optimizer Iteration Logs

| Iter | Category | Targeted Tests | Change Applied | Before -> After | Delta | Decision | Latency (ms) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `retrieval_miss` | Q13, Q15 | Enabled multi-document synthesis directive and increased top_k (4->6). | 91.7% -> 95.8% | +4.2% | **retained** | 32.0 |
| 2 | `prompt_defect` | Q15 | Added factual-precision & explicit-citation directive and bumped top_k (6->7). | 95.8% -> 95.8% | +0.0% | **reverted** | 15.0 |
| 3 | `prompt_defect` | Q15 | Reduced chunk_size (420->320) with overlap 85. | 95.8% -> 87.5% | -8.3% | **reverted** | 16.0 |

## Detailed Diagnosis & Audit per Iteration

### Iteration 1 — `retrieval_miss` (`retained`)
- **Original Failure(s):** Q13 (multi_doc): Expected source(s) ['Approved_Vendors_Directory.pdf', 'Procurement_SOP.pdf'] not cited (cited: ['Procurement_SOP.pdf']).; Q15 (false_refusal_trap): Expected source(s) ['Approved_Vendors_Directory.pdf'] not cited (cited: ['Procurement_SOP.pdf', 'spares_catalogue.csv']).
- **Diagnosis:** Top-k cutoff and single-chunk synthesis dropped secondary source documents.
- **Exact Change Applied:** Enabled multi-document synthesis directive and increased top_k (4->6).
- **Reason:** Expanding top_k and enforcing multi-doc synthesis captures cross-document citations without disrupting chunk boundaries.
- **Tests Targeted:** Q13, Q15
- **Measured Impact:** 91.7% -> 95.8% (+4.2%) — **RETAINED**

### Iteration 2 — `prompt_defect` (`reverted`)
- **Original Failure(s):** Q15 (false_refusal_trap): Missing key expected fact(s): ['nordic'].
- **Diagnosis:** Expected documents were retrieved, but key numeric figures or secondary facts were omitted.
- **Exact Change Applied:** Added factual-precision & explicit-citation directive and bumped top_k (6->7).
- **Reason:** Constraining the synthesis step to retain exact policy numbers directly targets missed atomic facts.
- **Tests Targeted:** Q15
- **Measured Impact:** 95.8% -> 95.8% (+0.0%) — **REVERTED**

### Iteration 3 — `prompt_defect` (`reverted`)
- **Original Failure(s):** Q15 (false_refusal_trap): Missing key expected fact(s): ['nordic'].
- **Diagnosis:** Target fact sat inside a long section chunk that ranked below another paragraph.
- **Exact Change Applied:** Reduced chunk_size (420->320) with overlap 85.
- **Reason:** Tighter chunks increase sentence-level precision for specific policy figures.
- **Tests Targeted:** Q15
- **Measured Impact:** 95.8% -> 87.5% (-8.3%) — **REVERTED**
