# ForgeAI Quality Report — Ship Spares Procurement Assistant

## 1. Executive Summary
- **Brief:** Build an agent that helps query the ship spares catalogue and vendor data, including unit cost calculations and lead times.
- **Audience:** Fleet procurement engineers and technical superintendents
- **Execution Mode:** `local-deterministic`
- **Selected Tools:** `csv_lookup, calculator`
- **Prompt Strategy:** `citation_first_multidoc` (v1.0.0)
- **Initial Pass Rate (Iter 0):** **95.5%** (21/22)
- **Final Retained Pass Rate (Iter 0):** **95.5%** (21/22) *(retained from Iter 0; Iter 2 regressed and was reverted)*
- **Groundedness:** 94.1% | **Correctness:** 94.1% | **Refusal Accuracy:** 100.0% | **Schema Compliance:** 100.0%

## 2. Groundability Guard Audit (Stage 2)
- **Groundable:** `True` (`recommended_action=proceed`)
- **Supported Topics (10):** unit cost calculations, lead times, ship spares catalogue, vendor data, Approved Vendor Profiles, Volume Discount Tiers, Emergency Air-Freight Surcharge, Quality Certificates and Returns, Purchase Order Approval Thresholds, Competitive Quotation Requirements
- **Unsupported / Flagged Topics (0):** None

## 3. Prompt Tournament Comparison (Stretch Goal)

| Candidate Strategy | Pass Rate | Groundedness | Correctness | Refusal Accuracy | Passed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `concise_baseline` | 90.9% | 88.2% | 88.2% | 100.0% | 20/22 |
| `citation_first_multidoc` **(Winner)** | 95.5% | 94.1% | 94.1% | 100.0% | 21/22 |
| `strict_guardrail_tool_first` | 95.5% | 94.1% | 94.1% | 100.0% | 21/22 |

## 4. Per-Iteration Scorecard Progression

| Iteration | Pass Rate | Groundedness | Correctness | Refusal Acc | Failures Breakdown |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 95.5% (21/22) | 94.1% | 94.1% | 100.0% | retrieval_miss:1 |
| 1 | 90.9% (20/22) | 88.2% | 94.1% | 100.0% | retrieval_miss:2 |
| 2 | 90.9% (20/22) | 88.2% | 94.1% | 100.0% | retrieval_miss:2 |

### Targeted Fixes Applied
- **Iter 1 (`retrieval_miss`):** Tuned retrieval_config (chunk_size 420->320, top_k 4->6, min_score 0.14->0.1) and enabled multi-document synthesis. (*95.5% -> 90.9%*, addressed: Q14)
- **Iter 2 (`retrieval_miss`):** Tuned retrieval_config (chunk_size 420->320, top_k 4->6, min_score 0.14->0.1) and enabled multi-document synthesis. (*95.5% -> 90.9%*, addressed: Q14)

## 5. Budget & Resource Accounting (Stretch Goal)
- **Estimated Tokens Used:** 20,573
- **Elapsed Wall Time:** 0.09s
- **Model / Engine Calls:** 102
- **Early Stopping Triggered:** Early stop after iteration 2: marginal gain -4.5% < min_improvement_delta (1.0%).

## 7. Honest Remaining Failure Analysis
**1 of 22 test cases still fail** (Final Pass Rate: **95.5%**). Rather than masking these gaps, each unresolved failure is documented below:

| Test ID | Category | Failure Type | Honest Root Cause |
| :---: | :--- | :--- | :--- |
| `Q14` | `multi_doc` | `retrieval_miss` | Expected source(s) ['Approved_Vendors_Directory.pdf', 'Procurement_SOP.pdf'] not cited (cited: ['Procurement_SOP.pdf']). |

### Known Limitations & Next Engineering Steps
- **Ambiguous / under-specified phrasing:** Terse user queries without explicit policy keywords can retrieve adjacent sections or miss secondary caveats under lexical/BM25 retrieval.
- **Small-model synthesis variance:** When running on a small open model (e.g. 3B–8B via Ollama/Groq), strict JSON adherence and multi-document arithmetic can still drop occasional facts; deterministic tool dispatch and citation verification catch these rather than letting them pass silently.
