# ForgeAI Quality Report — Build A Travel Overtime Assistant

## 1. Executive Summary
- **Brief:** Build a travel & overtime policy assistant for shore staff and superintendents that accurately handles superseded 2024 rules versus current 2026 effective policies.
- **Audience:** Company shore staff employees
- **Execution Mode:** `deterministic_local`
- **Selected Tools:** `none (retrieval-only)`
- **Prompt Strategy:** `concise_baseline` (v1.0.1)
- **Initial Pass Rate (Iter 0):** **85.0% (17/20)**
- **Final Retained Pass Rate (Iter 1):** **95.0% (19/20)** *(retained from Iter 1; later iteration(s) did not improve and were reverted)*
- **Independent Metrics:** Groundedness **93.3% (14/15)** | Factual Correctness **93.3% (14/15)** | Citation Validity **100.0% (20/20)** | Refusal Accuracy **100.0% (5/5)** | Schema Compliance **100.0% (20/20)**
- **Run ID / UTC Timestamp:** `run_20261219_194530` (2026-12-19T19:45:30Z)

## 2. Groundability Guard Audit (Stage 2)
- **Overall Groundable:** `True` (`recommended_action=proceed`)
- **Supported (4):** Daily Meal Per Diem, Overtime Approval Rule, Expense Claim Window, Excluded Expenses
- **Partially Supported (0):** None
- **Unsupported (0):** None

| Topic | Status | Primary Document | Page/Chunk Refs | Recommended Action |
| :--- | :---: | :--- | :--- | :--- |
| Daily Meal Per Diem | `supported` | Travel_Policy_2024_Old.md | Travel_Policy_2024_Old.md (1. Daily Meal Per Diem, Travel_Policy_2024_Old.md#c1), Travel_Policy_2026_Current.md (1. Daily Meal Per Diem, Travel_Policy_2026_Current.md#c1) | `proceed` |
| Overtime Approval Rule | `supported` | Travel_Policy_2024_Old.md | Travel_Policy_2024_Old.md (2. Overtime Approval Rule, Travel_Policy_2024_Old.md#c2), Travel_Policy_2026_Current.md (2. Overtime Approval Rule, Travel_Policy_2026_Current.md#c2) | `proceed` |
| Expense Claim Window | `supported` | Travel_Policy_2024_Old.md | Travel_Policy_2024_Old.md (3. Expense Claim Window, Travel_Policy_2024_Old.md#c3), Travel_Policy_2026_Current.md (3. Expense Claim Window, Travel_Policy_2026_Current.md#c3) | `proceed` |
| Excluded Expenses | `supported` | Travel_Policy_2026_Current.md | Travel_Policy_2026_Current.md (4. Excluded Expenses, Travel_Policy_2026_Current.md#c4) | `proceed` |

## 4. Critic–Optimizer Progression

| Iter | Pass Rate | Groundedness | Correctness | Citation Validity | Refusal Acc | Failures Breakdown |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 85.0% (17/20) | 80.0% (12/15) | 80.0% (12/15) | 100.0% (20/20) | 100.0% (5/5) | retrieval_miss:3 |
| 1 | 95.0% (19/20) | 93.3% (14/15) | 93.3% (14/15) | 100.0% (20/20) | 100.0% (5/5) | retrieval_miss:1 |
| 2 | 95.0% (19/20) | 93.3% (14/15) | 93.3% (14/15) | 100.0% (20/20) | 100.0% (5/5) | retrieval_miss:1 |
| 3 | 95.0% (19/20) | 93.3% (14/15) | 93.3% (14/15) | 100.0% (20/20) | 100.0% (5/5) | retrieval_miss:1 |

### Targeted Fixes Logged
- **Iter 1 (`retrieval_miss`, `retained`):** Enabled multi-document synthesis directive and increased top_k (3->5). (*85.0% -> 95.0%*, targeted: Q08, Q11, Q12)
- **Iter 2 (`retrieval_miss`, `reverted`):** Reduced chunk_size (420->320), lowered min_score_threshold (0.14->0.1), and boosted keyword_boost to 0.5. (*95.0% -> 95.0%*, targeted: Q11)
- **Iter 3 (`retrieval_miss`, `reverted`):** Switched retrieval strategy (hybrid_bm25_tfidf->bm25). (*95.0% -> 95.0%*, targeted: Q11)

## 5. Resource & Budget Accounting
- **LLM Tokens Used:** `0` *(deterministic local mode — no external LLM calls)*
- **Deterministic Local Operations:** 68
- **Elapsed Wall Time:** 0.03s
- **Early Stopping Triggered:** Early stop after iteration 3: 2 consecutive iterations below min_improvement_delta (1.0%).

## 7. Honest Remaining Failure Analysis
**1 of 20 test cases still fail** (Final Retained Pass Rate: **95.0%**). Every unresolved failure is documented below:

| Test ID | Category | Failure Type | Honest Root Cause |
| :---: | :--- | :--- | :--- |
| `Q11` | `ambiguous` | `retrieval_miss` | Expected source(s) ['Travel_Policy_2024_Old.md'] not cited (cited: ['Travel_Policy_2026_Current.md']). |

### Known Limitations
- **Lexical retrieval ceiling:** Under-specified/ambiguous user queries without policy keywords can miss adjacent sections under pure BM25/TF-IDF retrieval.
- **Deterministic vs. live generative model gap:** Deterministic local mode validates orchestration, retrieval, tool sandboxing, and judging reproducibly, whereas live small models can introduce JSON formatting or paraphrasing variance (guarded by `extract_json` and deterministic citation checks).
