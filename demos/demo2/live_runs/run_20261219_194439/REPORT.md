# ForgeAI Quality Report — Ship Spares Procurement Assistant

## 1. Executive Summary
- **Brief:** Build an agent that helps query the ship spares catalogue and vendor data, including unit cost calculations and lead times.
- **Audience:** Fleet procurement engineers and technical superintendents.
- **Execution Mode:** `openai (gemini-3.1-flash-lite)`
- **Selected Tools:** `csv_lookup, calculator`
- **Prompt Strategy:** `concise_baseline` (v1.0.2)
- **Initial Pass Rate (Iter 0):** **87.0% (20/23)**
- **Final Retained Pass Rate (Iter 2):** **95.7% (22/23)** *(retained from Iter 2; later iteration(s) did not improve and were reverted)*
- **Independent Metrics:** Groundedness **94.4% (17/18)** | Factual Correctness **94.4% (17/18)** | Citation Validity **100.0% (23/23)** | Refusal Accuracy **100.0% (5/5)** | Schema Compliance **100.0% (23/23)**
- **Run ID / UTC Timestamp:** `run_20261219_194440` (2026-12-19T19:44:40Z)

## 2. Groundability Guard Audit (Stage 2)
- **Overall Groundable:** `False` (`recommended_action=revise_requirements`)
- **Supported (7):** Approved Vendor Profiles, Volume Discount Tiers, Emergency Air-Freight Surcharges, Quality Certificates and Returns, Purchase Order Approval Thresholds, Competitive Quotation Requirements, Vessel-Off-Hire (VOH) Emergency Procedures
- **Partially Supported (0):** None
- **Unsupported (1):** Part availability and lead times from the spares catalogue

| Topic | Status | Primary Document | Page/Chunk Refs | Recommended Action |
| :--- | :---: | :--- | :--- | :--- |
| Approved Vendor Profiles | `supported` | Approved_Vendors_Directory.pdf | Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c3), Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c2) | `proceed` |
| Volume Discount Tiers | `supported` | Approved_Vendors_Directory.pdf | Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c4) | `proceed` |
| Emergency Air-Freight Surcharges | `supported` | Approved_Vendors_Directory.pdf | Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c5), Procurement_SOP.pdf (p.1, Procurement_SOP.pdf#c4) | `proceed` |
| Quality Certificates and Returns | `supported` | Approved_Vendors_Directory.pdf | Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c6) | `proceed` |
| Purchase Order Approval Thresholds | `supported` | Procurement_SOP.pdf | Procurement_SOP.pdf (p.1, Procurement_SOP.pdf#c2), Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c4) | `proceed` |
| Competitive Quotation Requirements | `supported` | Procurement_SOP.pdf | Procurement_SOP.pdf (p.1, Procurement_SOP.pdf#c3) | `proceed` |
| Vessel-Off-Hire (VOH) Emergency Procedures | `supported` | Procurement_SOP.pdf | Procurement_SOP.pdf (p.1, Procurement_SOP.pdf#c4), Approved_Vendors_Directory.pdf (p.1, Approved_Vendors_Directory.pdf#c5) | `proceed` |
| Part availability and lead times from the spares catalogue | `unsupported` | - | - | `remove_or_add_docs` |

## 4. Critic–Optimizer Progression

| Iter | Pass Rate | Groundedness | Correctness | Citation Validity | Refusal Acc | Failures Breakdown |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 87.0% (20/23) | 94.4% (17/18) | 83.3% (15/18) | 100.0% (23/23) | 100.0% (5/5) | prompt_defect:2, wrong_refusal:1 |
| 1 | 91.3% (21/23) | 94.4% (17/18) | 88.9% (16/18) | 100.0% (23/23) | 100.0% (5/5) | prompt_defect:1, wrong_refusal:1 |
| 2 | 95.7% (22/23) | 94.4% (17/18) | 94.4% (17/18) | 100.0% (23/23) | 100.0% (5/5) | wrong_refusal:1 |
| 3 | 87.0% (20/23) | 88.9% (16/18) | 88.9% (16/18) | 100.0% (23/23) | 100.0% (5/5) | prompt_defect:1, retrieval_miss:1, wrong_refusal:1 |

### Targeted Fixes Logged
- **Iter 1 (`prompt_defect`, `retained`):** Added factual-precision & explicit-citation directive and bumped top_k (4->5). (*87.0% -> 91.3%*, targeted: Q07, Q13)
- **Iter 2 (`prompt_defect`, `retained`):** Reduced chunk_size (420->320) with overlap 85. (*91.3% -> 95.7%*, targeted: Q13)
- **Iter 3 (`wrong_refusal`, `reverted`):** Lower the min_score_threshold from 0.14 to 0.08 and increase top_k from 5 to 8. (*95.7% -> 87.0%*, targeted: Q14)

## 5. Resource & Budget Accounting
- **LLM Tokens Used:** 44,662 (prompt: 38,504, completion: 6,158)
- **Live LLM Calls:** 42
- **Elapsed Wall Time:** 225.16s

## 7. Honest Remaining Failure Analysis
**1 of 23 test cases still fail** (Final Retained Pass Rate: **95.7%**). Every unresolved failure is documented below:

| Test ID | Category | Failure Type | Honest Root Cause |
| :---: | :--- | :--- | :--- |
| `Q14` | `multi_doc` | `wrong_refusal` | Agent wrongly refused an answerable (multi_doc) question. |

### Known Limitations
- **Lexical retrieval ceiling:** Under-specified/ambiguous user queries without policy keywords can miss adjacent sections under pure BM25/TF-IDF retrieval.
- **Deterministic vs. live generative model gap:** Deterministic local mode validates orchestration, retrieval, tool sandboxing, and judging reproducibly, whereas live small models can introduce JSON formatting or paraphrasing variance (guarded by `extract_json` and deterministic citation checks).
