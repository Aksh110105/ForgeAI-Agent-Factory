# ForgeAI Quality Report — Build A Travel Overtime Assistant

## 1. Executive Summary
- **Brief:** Build a travel & overtime policy assistant for shore staff and superintendents that accurately handles superseded 2024 rules versus current 2026 effective policies.
- **Audience:** Company shore staff and superintendents.
- **Execution Mode:** `openai (gemini-3.1-flash-lite)`
- **Selected Tools:** `none (retrieval-only)`
- **Prompt Strategy:** `concise_baseline` (v1.0.1)
- **Initial Pass Rate (Iter 0):** **45.0% (9/20)**
- **Final Retained Pass Rate (Iter 1):** **95.0% (19/20)** *(retained from Iter 1; later iteration(s) did not improve and were reverted)*
- **Independent Metrics:** Groundedness **93.3% (14/15)** | Factual Correctness **93.3% (14/15)** | Citation Validity **100.0% (20/20)** | Refusal Accuracy **100.0% (5/5)** | Schema Compliance **100.0% (20/20)**
- **Run ID / UTC Timestamp:** `run_20261219_194849` (2026-12-19T19:48:49Z)

## 2. Groundability Guard Audit (Stage 2)
- **Overall Groundable:** `False` (`recommended_action=revise_requirements`)
- **Supported (5):** Daily Meal Per Diem, Overtime Approval Rule, Expense Claim Window, Excluded Expenses, Clarification of policy changes between 2024 and 2026
- **Partially Supported (0):** None
- **Unsupported (1):** Citations or document links for every policy clarification

| Topic | Status | Primary Document | Page/Chunk Refs | Recommended Action |
| :--- | :---: | :--- | :--- | :--- |
| Daily Meal Per Diem | `supported` | Travel_Policy_2024_Old.md | Travel_Policy_2024_Old.md (1. Daily Meal Per Diem, Travel_Policy_2024_Old.md#c1), Travel_Policy_2026_Current.md (1. Daily Meal Per Diem, Travel_Policy_2026_Current.md#c1) | `proceed` |
| Overtime Approval Rule | `supported` | Travel_Policy_2024_Old.md | Travel_Policy_2024_Old.md (2. Overtime Approval Rule, Travel_Policy_2024_Old.md#c2), Travel_Policy_2026_Current.md (2. Overtime Approval Rule, Travel_Policy_2026_Current.md#c2) | `proceed` |
| Expense Claim Window | `supported` | Travel_Policy_2024_Old.md | Travel_Policy_2024_Old.md (3. Expense Claim Window, Travel_Policy_2024_Old.md#c3), Travel_Policy_2026_Current.md (3. Expense Claim Window, Travel_Policy_2026_Current.md#c3) | `proceed` |
| Excluded Expenses | `supported` | Travel_Policy_2026_Current.md | Travel_Policy_2026_Current.md (4. Excluded Expenses, Travel_Policy_2026_Current.md#c4) | `proceed` |
| Clarification of policy changes between 2024 and 2026 | `supported` | - | - | `proceed` |
| Citations or document links for every policy clarification | `unsupported` | - | - | `remove_or_add_docs` |

## 4. Critic–Optimizer Progression

| Iter | Pass Rate | Groundedness | Correctness | Citation Validity | Refusal Acc | Failures Breakdown |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 45.0% (9/20) | 93.3% (14/15) | 26.7% (4/15) | 100.0% (20/20) | 100.0% (5/5) | prompt_defect:10, retrieval_miss:1 |
| 1 | 95.0% (19/20) | 93.3% (14/15) | 93.3% (14/15) | 100.0% (20/20) | 100.0% (5/5) | retrieval_miss:1 |
| 2 | 95.0% (19/20) | 93.3% (14/15) | 93.3% (14/15) | 100.0% (20/20) | 100.0% (5/5) | retrieval_miss:1 |

### Targeted Fixes Logged
- **Iter 1 (`prompt_defect`, `retained`):** Increase top_k from 3 to 5 and adjust keyword_boost from 0.3 to 0.6. (*45.0% -> 95.0%*, targeted: Q01, Q03, Q04, Q05, Q06, Q09, Q12, Q18, Q19, Q20)
- **Iter 2 (`retrieval_miss`, `reverted`):** Enabled multi-document synthesis directive and increased top_k (5->7). (*95.0% -> 95.0%*, targeted: Q11)

## 5. Resource & Budget Accounting
- **LLM Tokens Used:** 41,798 (prompt: 31,154, completion: 10,644)
- **Live LLM Calls:** 46
- **Elapsed Wall Time:** 110.78s

## 7. Honest Remaining Failure Analysis
**1 of 20 test cases still fail** (Final Retained Pass Rate: **95.0%**). Every unresolved failure is documented below:

| Test ID | Category | Failure Type | Honest Root Cause |
| :---: | :--- | :--- | :--- |
| `Q11` | `ambiguous` | `retrieval_miss` | Expected source(s) ['Travel_Policy_2024_Old.md'] not cited (cited: ['Travel_Policy_2026_Current.md']). |

### Known Limitations
- **Lexical retrieval ceiling:** Under-specified/ambiguous user queries without policy keywords can miss adjacent sections under pure BM25/TF-IDF retrieval.
- **Deterministic vs. live generative model gap:** Deterministic local mode validates orchestration, retrieval, tool sandboxing, and judging reproducibly, whereas live small models can introduce JSON formatting or paraphrasing variance (guarded by `extract_json` and deterministic citation checks).
