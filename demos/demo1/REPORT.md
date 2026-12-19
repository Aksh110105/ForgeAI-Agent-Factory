# ForgeAI Quality Report — Shore Staff HR Policy Assistant

## 1. Executive Summary
- **Brief:** I need an assistant that answers HR policy questions for shore staff.
- **Audience:** shore staff
- **Execution Mode:** `local-deterministic`
- **Selected Tools:** `none (retrieval-only)`
- **Prompt Strategy:** `citation_first_multidoc` (v1.0.2)
- **Initial Pass Rate (Iter 0):** **95.7%** (22/23)
- **Final Retained Pass Rate (Iter 2):** **95.7%** (22/23)
- **Groundedness:** 100.0% | **Correctness:** 94.4% | **Refusal Accuracy:** 100.0% | **Schema Compliance:** 100.0%

## 2. Groundability Guard Audit (Stage 2)
- **Groundable:** `True` (`recommended_action=proceed`)
- **Supported Topics (8):** HR policy questions, Eligibility Scope, Medical and Dental Insurance, Learning and Certification Stipend, Commuter and Business Travel Allowance, Annual Leave Entitlement, Leave Application Workflow, Sick Leave and Medical Certificates
- **Unsupported / Flagged Topics (0):** None

## 3. Prompt Tournament Comparison (Stretch Goal)

| Candidate Strategy | Pass Rate | Groundedness | Correctness | Refusal Accuracy | Passed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `concise_baseline` | 73.9% | 77.8% | 72.2% | 100.0% | 17/23 |
| `citation_first_multidoc` **(Winner)** | 95.7% | 100.0% | 94.4% | 100.0% | 22/23 |
| `strict_guardrail_tool_first` | 95.7% | 100.0% | 94.4% | 100.0% | 22/23 |

## 4. Per-Iteration Scorecard Progression

| Iteration | Pass Rate | Groundedness | Correctness | Refusal Acc | Failures Breakdown |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 95.7% (22/23) | 100.0% | 94.4% | 100.0% | prompt_defect:1 |
| 1 | 95.7% (22/23) | 100.0% | 94.4% | 100.0% | prompt_defect:1 |
| 2 | 95.7% (22/23) | 100.0% | 94.4% | 100.0% | prompt_defect:1 |

### Targeted Fixes Applied
- **Iter 1 (`prompt_defect`):** Appended factual precision & verbatim figure extraction instruction to system_prompt and bumped top_k (3->4). (*95.7% -> 95.7%*, addressed: Q17)
- **Iter 2 (`prompt_defect`):** Reduced chunk_size (420->320) to isolate fine-grained policy figures missed in larger passages. (*95.7% -> 95.7%*, addressed: Q17)

## 5. Budget & Resource Accounting (Stretch Goal)
- **Estimated Tokens Used:** 17,012
- **Elapsed Wall Time:** 0.05s
- **Model / Engine Calls:** 105
- **Early Stopping Triggered:** Early stop after iteration 2: marginal gain +0.0% < min_improvement_delta (1.0%).

## 6. Factory vs. Hand-Written Human Baseline (Stretch Goal)

| System | Pass Rate | Groundedness | Correctness | Refusal Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **ForgeAI Generated** | 95.7% | 100.0% | 94.4% | 100.0% |
| **Human Hand-Written** | 56.5% | 77.8% | 66.7% | 40.0% |

- **Where Factory Wins:** ForgeAI beat the human baseline on 9 case(s) (Q05, Q06, Q08, Q13, Q14, Q15, Q20, Q21, Q23) via automated multi-doc synthesis, calibrated retrieval tuning, and broader must-refuse coverage.
- **Where Human Baseline Wins:** Human baseline beat ForgeAI on 0 case(s) (none) and uses a simpler, more concise prompt with zero optimization latency.

## 7. Honest Remaining Failure Analysis
**1 of 23 test cases still fail** (Final Pass Rate: **95.7%**). Rather than masking these gaps, each unresolved failure is documented below:

| Test ID | Category | Failure Type | Honest Root Cause |
| :---: | :--- | :--- | :--- |
| `Q17` | `ambiguous` | `prompt_defect` | Missing key expected fact(s): ['28 working days']. |

### Known Limitations & Next Engineering Steps
- **Ambiguous / under-specified phrasing:** Terse user queries without explicit policy keywords can retrieve adjacent sections or miss secondary caveats under lexical/BM25 retrieval.
- **Small-model synthesis variance:** When running on a small open model (e.g. 3B–8B via Ollama/Groq), strict JSON adherence and multi-document arithmetic can still drop occasional facts; deterministic tool dispatch and citation verification catch these rather than letting them pass silently.
