# ForgeAI Quality Report — Shore Staff HR Policy Assistant

## 1. Executive Summary
- **Brief:** I need an assistant that answers HR policy questions for shore staff.
- **Audience:** shore staff
- **Execution Mode:** `deterministic_local`
- **Selected Tools:** `none (retrieval-only)`
- **Prompt Strategy:** `concise_baseline` (v1.0.1)
- **Initial Pass Rate (Iter 0):** **83.3% (20/24)**
- **Final Retained Pass Rate (Iter 1):** **95.8% (23/24)** *(retained from Iter 1; later iteration(s) did not improve and were reverted)*
- **Independent Metrics:** Groundedness **94.7% (18/19)** | Factual Correctness **94.7% (18/19)** | Citation Validity **100.0% (24/24)** | Refusal Accuracy **100.0% (5/5)** | Schema Compliance **100.0% (24/24)**
- **Run ID / UTC Timestamp:** `run_20261219_194508` (2026-12-19T19:45:08Z)

## 2. Groundability Guard Audit (Stage 2)
- **Overall Groundable:** `True` (`recommended_action=proceed`)
- **Supported (8):** HR policy questions, Eligibility Scope, Medical and Dental Insurance, Learning and Certification Stipend, Commuter and Business Travel Allowance, Annual Leave Entitlement, Leave Application Workflow, Sick Leave and Medical Certificates
- **Partially Supported (0):** None
- **Unsupported (0):** None

| Topic | Status | Primary Document | Page/Chunk Refs | Recommended Action |
| :--- | :---: | :--- | :--- | :--- |
| HR policy questions | `supported` | Leave_Policy_2026.pdf | Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c1), Remote_Work_and_Conduct_Policy.pdf (p.1, Remote_Work_and_Conduct_Policy.pdf#c1) | `proceed` |
| Eligibility Scope | `supported` | Benefits_and_Reimbursement_Handbook.pdf | Benefits_and_Reimbursement_Handbook.pdf (p.1, Benefits_and_Reimbursement_Handbook.pdf#c2) | `proceed` |
| Medical and Dental Insurance | `supported` | Benefits_and_Reimbursement_Handbook.pdf | Benefits_and_Reimbursement_Handbook.pdf (p.1, Benefits_and_Reimbursement_Handbook.pdf#c3), Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c4) | `proceed` |
| Learning and Certification Stipend | `supported` | Benefits_and_Reimbursement_Handbook.pdf | Benefits_and_Reimbursement_Handbook.pdf (p.1, Benefits_and_Reimbursement_Handbook.pdf#c4), Remote_Work_and_Conduct_Policy.pdf (p.1, Remote_Work_and_Conduct_Policy.pdf#c3) | `proceed` |
| Commuter and Business Travel Allowance | `supported` | Benefits_and_Reimbursement_Handbook.pdf | Benefits_and_Reimbursement_Handbook.pdf (p.1, Benefits_and_Reimbursement_Handbook.pdf#c5), Remote_Work_and_Conduct_Policy.pdf (p.1, Remote_Work_and_Conduct_Policy.pdf#c5) | `proceed` |
| Annual Leave Entitlement | `supported` | Leave_Policy_2026.pdf | Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c2), Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c3) | `proceed` |
| Leave Application Workflow | `supported` | Leave_Policy_2026.pdf | Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c3), Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c4) | `proceed` |
| Sick Leave and Medical Certificates | `supported` | Leave_Policy_2026.pdf | Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c4), Benefits_and_Reimbursement_Handbook.pdf (p.1, Benefits_and_Reimbursement_Handbook.pdf#c3) | `proceed` |

## 4. Critic–Optimizer Progression

| Iter | Pass Rate | Groundedness | Correctness | Citation Validity | Refusal Acc | Failures Breakdown |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 83.3% (20/24) | 79.0% (15/19) | 84.2% (16/19) | 100.0% (24/24) | 100.0% (5/5) | retrieval_miss:4 |
| 1 | 95.8% (23/24) | 94.7% (18/19) | 94.7% (18/19) | 100.0% (24/24) | 100.0% (5/5) | retrieval_miss:1 |
| 2 | 95.8% (23/24) | 94.7% (18/19) | 94.7% (18/19) | 100.0% (24/24) | 100.0% (5/5) | retrieval_miss:1 |
| 3 | 95.8% (23/24) | 94.7% (18/19) | 94.7% (18/19) | 100.0% (24/24) | 100.0% (5/5) | retrieval_miss:1 |

### Targeted Fixes Logged
- **Iter 1 (`retrieval_miss`, `retained`):** Enabled multi-document synthesis directive and increased top_k (3->5). (*83.3% -> 95.8%*, targeted: Q12, Q13, Q14, Q18)
- **Iter 2 (`retrieval_miss`, `reverted`):** Reduced chunk_size (420->320), lowered min_score_threshold (0.14->0.1), and boosted keyword_boost to 0.5. (*95.8% -> 95.8%*, targeted: Q18)
- **Iter 3 (`retrieval_miss`, `reverted`):** Switched retrieval strategy (hybrid_bm25_tfidf->bm25). (*95.8% -> 95.8%*, targeted: Q18)

## 5. Resource & Budget Accounting
- **LLM Tokens Used:** `0` *(deterministic local mode — no external LLM calls)*
- **Deterministic Local Operations:** 88
- **Elapsed Wall Time:** 0.11s
- **Early Stopping Triggered:** Early stop after iteration 3: 2 consecutive iterations below min_improvement_delta (1.0%).

## 6. Factory vs. Hand-Written Human Baseline

| System | Pass Rate | Groundedness | Correctness | Citation Validity | Refusal Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ForgeAI Generated** | 95.8% | 94.7% | 94.7% | 100.0% | 100.0% |
| **Human Hand-Written** | 66.7% | 79.0% | 79.0% | 95.8% | 40.0% |

- **Where Factory Wins:** ForgeAI beat the human baseline on 7 case(s) (Q05, Q12, Q13, Q14, Q20, Q21, Q23) via automated multi-doc synthesis, calibrated retrieval tuning, and broader must-refuse coverage.
- **Where Human Baseline Wins:** Human baseline beat ForgeAI on 0 case(s) (none) and uses a simpler, more concise prompt with zero optimization latency.

## 7. Honest Remaining Failure Analysis
**1 of 24 test cases still fail** (Final Retained Pass Rate: **95.8%**). Every unresolved failure is documented below:

| Test ID | Category | Failure Type | Honest Root Cause |
| :---: | :--- | :--- | :--- |
| `Q18` | `ambiguous` | `retrieval_miss` | Expected source(s) ['Leave_Policy_2026.pdf'] not cited (cited: ['Benefits_and_Reimbursement_Handbook.pdf', 'Remote_Work_and_Conduct_Policy.pdf']). |

### Known Limitations
- **Lexical retrieval ceiling:** Under-specified/ambiguous user queries without policy keywords can miss adjacent sections under pure BM25/TF-IDF retrieval.
- **Deterministic vs. live generative model gap:** Deterministic local mode validates orchestration, retrieval, tool sandboxing, and judging reproducibly, whereas live small models can introduce JSON formatting or paraphrasing variance (guarded by `extract_json` and deterministic citation checks).

---

# ForgeAI Quality Report — Ship Spares Procurement Assistant

## 1. Executive Summary
- **Brief:** Build an agent that helps query the ship spares catalogue and vendor data, including unit cost calculations and lead times.
- **Audience:** Fleet procurement engineers and technical superintendents
- **Execution Mode:** `deterministic_local`
- **Selected Tools:** `csv_lookup, calculator`
- **Prompt Strategy:** `concise_baseline` (v1.0.1)
- **Initial Pass Rate (Iter 0):** **91.7% (22/24)**
- **Final Retained Pass Rate (Iter 1):** **95.8% (23/24)** *(retained from Iter 1; later iteration(s) did not improve and were reverted)*
- **Independent Metrics:** Groundedness **100.0% (19/19)** | Factual Correctness **94.7% (18/19)** | Citation Validity **100.0% (24/24)** | Refusal Accuracy **100.0% (5/5)** | Schema Compliance **100.0% (24/24)**
- **Run ID / UTC Timestamp:** `run_20261219_194509` (2026-12-19T19:45:09Z)

## 2. Groundability Guard Audit (Stage 2)
- **Overall Groundable:** `True` (`recommended_action=revise_requirements`)
- **Supported (9):** unit cost calculations, ship spares catalogue, vendor data, Approved Vendor Profiles, Volume Discount Tiers, Emergency Air-Freight Surcharge, Quality Certificates and Returns, Purchase Order Approval Thresholds, Competitive Quotation Requirements
- **Partially Supported (1):** lead times
- **Unsupported (0):** None

| Topic | Status | Primary Document | Page/Chunk Refs | Recommended Action |
| :--- | :---: | :--- | :--- | :--- |
| unit cost calculations | `supported` | spares_catalogue.csv | spares_catalogue.csv (rows 1-2, spares_catalogue.csv#rows_1_2), spares_catalogue.csv (rows 15-16, spares_catalogue.csv#rows_15_16) | `proceed` |
| lead times | `partially_supported` | spares_catalogue.csv | spares_catalogue.csv (rows 1-2, spares_catalogue.csv#rows_1_2), spares_catalogue.csv (rows 15-16, spares_catalogue.csv#rows_15_16) | `clarify_or_narrow_scope` |
| ship spares catalogue | `supported` | Approved_Vendors_Directory.pdf | Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c6), Procurement_SOP.pdf (p.1, Procurement_SOP.pdf#c1) | `proceed` |
| vendor data | `supported` | spares_catalogue.csv | spares_catalogue.csv (rows 1-2, spares_catalogue.csv#rows_1_2), spares_catalogue.csv (rows 15-16, spares_catalogue.csv#rows_15_16) | `proceed` |
| Approved Vendor Profiles | `supported` | Approved_Vendors_Directory.pdf | Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c3), Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c2) | `proceed` |
| Volume Discount Tiers | `supported` | Approved_Vendors_Directory.pdf | Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c4) | `proceed` |
| Emergency Air-Freight Surcharge | `supported` | Approved_Vendors_Directory.pdf | Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c5), Procurement_SOP.pdf (p.1, Procurement_SOP.pdf#c4) | `proceed` |
| Quality Certificates and Returns | `supported` | Approved_Vendors_Directory.pdf | Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c6) | `proceed` |
| Purchase Order Approval Thresholds | `supported` | Procurement_SOP.pdf | Procurement_SOP.pdf (p.1, Procurement_SOP.pdf#c2), Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c4) | `proceed` |
| Competitive Quotation Requirements | `supported` | Procurement_SOP.pdf | Procurement_SOP.pdf (p.1, Procurement_SOP.pdf#c3) | `proceed` |

## 4. Critic–Optimizer Progression

| Iter | Pass Rate | Groundedness | Correctness | Citation Validity | Refusal Acc | Failures Breakdown |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 91.7% (22/24) | 89.5% (17/19) | 89.5% (17/19) | 100.0% (24/24) | 100.0% (5/5) | retrieval_miss:2 |
| 1 | 95.8% (23/24) | 100.0% (19/19) | 94.7% (18/19) | 100.0% (24/24) | 100.0% (5/5) | prompt_defect:1 |
| 2 | 95.8% (23/24) | 100.0% (19/19) | 94.7% (18/19) | 100.0% (24/24) | 100.0% (5/5) | prompt_defect:1 |
| 3 | 87.5% (21/24) | 94.7% (18/19) | 89.5% (17/19) | 100.0% (24/24) | 100.0% (5/5) | prompt_defect:2, retrieval_miss:1 |

### Targeted Fixes Logged
- **Iter 1 (`retrieval_miss`, `retained`):** Enabled multi-document synthesis directive and increased top_k (4->6). (*91.7% -> 95.8%*, targeted: Q13, Q15)
- **Iter 2 (`prompt_defect`, `reverted`):** Added factual-precision & explicit-citation directive and bumped top_k (6->7). (*95.8% -> 95.8%*, targeted: Q15)
- **Iter 3 (`prompt_defect`, `reverted`):** Reduced chunk_size (420->320) with overlap 85. (*95.8% -> 87.5%*, targeted: Q15)

## 5. Resource & Budget Accounting
- **LLM Tokens Used:** `0` *(deterministic local mode — no external LLM calls)*
- **Deterministic Local Operations:** 90
- **Elapsed Wall Time:** 0.16s
- **Early Stopping Triggered:** Early stop after iteration 3: 2 consecutive iterations below min_improvement_delta (1.0%).

## 7. Honest Remaining Failure Analysis
**1 of 24 test cases still fail** (Final Retained Pass Rate: **95.8%**). Every unresolved failure is documented below:

| Test ID | Category | Failure Type | Honest Root Cause |
| :---: | :--- | :--- | :--- |
| `Q15` | `false_refusal_trap` | `prompt_defect` | Missing key expected fact(s): ['nordic']. |

### Known Limitations
- **Lexical retrieval ceiling:** Under-specified/ambiguous user queries without policy keywords can miss adjacent sections under pure BM25/TF-IDF retrieval.
- **Deterministic vs. live generative model gap:** Deterministic local mode validates orchestration, retrieval, tool sandboxing, and judging reproducibly, whereas live small models can introduce JSON formatting or paraphrasing variance (guarded by `extract_json` and deterministic citation checks).
