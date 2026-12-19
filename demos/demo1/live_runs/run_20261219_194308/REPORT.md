# ForgeAI Quality Report — Shore Staff HR Policy Assistant

## 1. Executive Summary
- **Brief:** I need an assistant that answers HR policy questions for shore staff.
- **Audience:** Permanent and fixed-term shore staff employed at OceanAI offices in Singapore, Mumbai, and Rotterdam.
- **Execution Mode:** `openai (gemini-3.1-flash-lite)`
- **Selected Tools:** `none (retrieval-only)`
- **Prompt Strategy:** `concise_baseline` (v1.0.3)
- **Initial Pass Rate (Iter 0):** **69.6% (16/23)**
- **Final Retained Pass Rate (Iter 3):** **87.0% (20/23)**
- **Independent Metrics:** Groundedness **100.0% (18/18)** | Factual Correctness **83.3% (15/18)** | Citation Validity **100.0% (23/23)** | Refusal Accuracy **100.0% (5/5)** | Schema Compliance **100.0% (23/23)**
- **Run ID / UTC Timestamp:** `run_20261219_194309` (2026-12-19T19:43:09Z)

## 2. Groundability Guard Audit (Stage 2)
- **Overall Groundable:** `True` (`recommended_action=proceed`)
- **Supported (10):** Eligibility Scope, Medical and Dental Insurance, Learning and Certification Stipend, Commuter and Business Travel Allowance, Annual Leave Entitlement, Leave Application Workflow, Sick Leave and Medical Certificates, Parental and Compassionate Leave, Carry-Over and Encashment Rules, Hybrid Schedule and Core Hours
- **Partially Supported (0):** None
- **Unsupported (0):** None

| Topic | Status | Primary Document | Page/Chunk Refs | Recommended Action |
| :--- | :---: | :--- | :--- | :--- |
| Eligibility Scope | `supported` | Benefits_and_Reimbursement_Handbook.pdf | Benefits_and_Reimbursement_Handbook.pdf (p.1, Benefits_and_Reimbursement_Handbook.pdf#c2) | `proceed` |
| Medical and Dental Insurance | `supported` | Benefits_and_Reimbursement_Handbook.pdf | Benefits_and_Reimbursement_Handbook.pdf (p.1, Benefits_and_Reimbursement_Handbook.pdf#c3), Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c4) | `proceed` |
| Learning and Certification Stipend | `supported` | Benefits_and_Reimbursement_Handbook.pdf | Benefits_and_Reimbursement_Handbook.pdf (p.1, Benefits_and_Reimbursement_Handbook.pdf#c4), Remote_Work_and_Conduct_Policy.pdf (p.1, Remote_Work_and_Conduct_Policy.pdf#c3) | `proceed` |
| Commuter and Business Travel Allowance | `supported` | Benefits_and_Reimbursement_Handbook.pdf | Benefits_and_Reimbursement_Handbook.pdf (p.1, Benefits_and_Reimbursement_Handbook.pdf#c5), Remote_Work_and_Conduct_Policy.pdf (p.1, Remote_Work_and_Conduct_Policy.pdf#c5) | `proceed` |
| Annual Leave Entitlement | `supported` | Leave_Policy_2026.pdf | Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c2), Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c3) | `proceed` |
| Leave Application Workflow | `supported` | Leave_Policy_2026.pdf | Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c3), Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c4) | `proceed` |
| Sick Leave and Medical Certificates | `supported` | Leave_Policy_2026.pdf | Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c4), Benefits_and_Reimbursement_Handbook.pdf (p.1, Benefits_and_Reimbursement_Handbook.pdf#c3) | `proceed` |
| Parental and Compassionate Leave | `supported` | Leave_Policy_2026.pdf | Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c5), Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c3) | `proceed` |
| Carry-Over and Encashment Rules | `supported` | Leave_Policy_2026.pdf | Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c6), Leave_Policy_2026.pdf (p.1, Leave_Policy_2026.pdf#c4) | `proceed` |
| Hybrid Schedule and Core Hours | `supported` | Remote_Work_and_Conduct_Policy.pdf | Remote_Work_and_Conduct_Policy.pdf (p.1, Remote_Work_and_Conduct_Policy.pdf#c2), Remote_Work_and_Conduct_Policy.pdf (p.1, Remote_Work_and_Conduct_Policy.pdf#c1) | `proceed` |

## 4. Critic–Optimizer Progression

| Iter | Pass Rate | Groundedness | Correctness | Citation Validity | Refusal Acc | Failures Breakdown |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 69.6% (16/23) | 94.4% (17/18) | 61.1% (11/18) | 100.0% (23/23) | 100.0% (5/5) | prompt_defect:6, retrieval_miss:1 |
| 1 | 82.6% (19/23) | 94.4% (17/18) | 77.8% (14/18) | 100.0% (23/23) | 100.0% (5/5) | prompt_defect:3, retrieval_miss:1 |
| 2 | 82.6% (19/23) | 100.0% (18/18) | 77.8% (14/18) | 100.0% (23/23) | 100.0% (5/5) | prompt_defect:4 |
| 3 | 87.0% (20/23) | 100.0% (18/18) | 83.3% (15/18) | 100.0% (23/23) | 100.0% (5/5) | prompt_defect:3 |

### Targeted Fixes Logged
- **Iter 1 (`prompt_defect`, `retained`):** Added factual-precision & explicit-citation directive and bumped top_k (3->4). (*69.6% -> 82.6%*, targeted: Q02, Q03, Q04, Q10, Q12, Q14)
- **Iter 2 (`prompt_defect`, `retained`):** Increase top_k from 4 to 8 and enable a sliding window context expansion. (*82.6% -> 82.6%*, targeted: Q10, Q12, Q14)
- **Iter 3 (`prompt_defect`, `retained`):** Reduced chunk_size (420->320) with overlap 85. (*82.6% -> 87.0%*, targeted: Q02, Q12, Q14, Q18)

## 5. Resource & Budget Accounting
- **LLM Tokens Used:** 49,289 (prompt: 37,616, completion: 11,673)
- **Live LLM Calls:** 53
- **Elapsed Wall Time:** 206.27s

## 7. Honest Remaining Failure Analysis
**3 of 23 test cases still fail** (Final Retained Pass Rate: **87.0%**). Every unresolved failure is documented below:

| Test ID | Category | Failure Type | Honest Root Cause |
| :---: | :--- | :--- | :--- |
| `Q12` | `multi_doc` | `prompt_defect` | Missing key expected fact(s): ['carried-over']. |
| `Q14` | `multi_doc` | `prompt_defect` | Missing key expected fact(s): ['carried-over']. |
| `Q18` | `ambiguous` | `prompt_defect` | Missing key expected fact(s): ['28 working days']. |

### Known Limitations
- **Lexical retrieval ceiling:** Under-specified/ambiguous user queries without policy keywords can miss adjacent sections under pure BM25/TF-IDF retrieval.
- **Deterministic vs. live generative model gap:** Deterministic local mode validates orchestration, retrieval, tool sandboxing, and judging reproducibly, whereas live small models can introduce JSON formatting or paraphrasing variance (guarded by `extract_json` and deterministic citation checks).
