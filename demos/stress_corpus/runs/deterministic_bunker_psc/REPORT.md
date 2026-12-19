# ForgeAI Quality Report — Build An Assistant That Answers Assistant

## 1. Executive Summary
- **Brief:** Build an assistant that answers maritime bunker fuel compliance and Port State Control readiness questions for vessel officers.
- **Audience:** vessel officers
- **Execution Mode:** `deterministic_local`
- **Selected Tools:** `none (retrieval-only)`
- **Prompt Strategy:** `concise_baseline` (v1.0.1)
- **Initial Pass Rate (Iter 0):** **90.0% (18/20)**
- **Final Retained Pass Rate (Iter 1):** **100.0% (20/20)**
- **Independent Metrics:** Groundedness **100.0% (15/15)** | Factual Correctness **100.0% (15/15)** | Citation Validity **100.0% (20/20)** | Refusal Accuracy **100.0% (5/5)** | Schema Compliance **100.0% (20/20)**
- **Run ID / UTC Timestamp:** `run_20261219_194529` (2026-12-19T19:45:29Z)

## 2. Groundability Guard Audit (Stage 2)
- **Overall Groundable:** `True` (`recommended_action=proceed`)
- **Supported (9):** maritime bunker fuel compliance, Port State Control readiness questions, Low-Sulfur Fuel Limit, Bunker Sampling and Retention, Fuel Quality Dispute Window, Prohibited Actions, Pre-Arrival PSC Checklist, Safety Drills and Muster, Hours of Rest Compliance
- **Partially Supported (0):** None
- **Unsupported (0):** None

| Topic | Status | Primary Document | Page/Chunk Refs | Recommended Action |
| :--- | :---: | :--- | :--- | :--- |
| maritime bunker fuel compliance | `supported` | Bunker_Fuel_Compliance_2026.md | Bunker_Fuel_Compliance_2026.md (3. Fuel Quality Dispute Window, Bunker_Fuel_Compliance_2026.md#c3), Bunker_Fuel_Compliance_2026.md (1. Low-Sulfur Fuel Limit, Bunker_Fuel_Compliance_2026.md#c1) | `proceed` |
| Port State Control readiness questions | `supported` | PSC_Readiness_Manual_2026.md | PSC_Readiness_Manual_2026.md (4. Incident Escalation, PSC_Readiness_Manual_2026.md#c4), PSC_Readiness_Manual_2026.md (1. Pre-Arrival PSC Checklist, PSC_Readiness_Manual_2026.md#c1) | `proceed` |
| Low-Sulfur Fuel Limit | `supported` | Bunker_Fuel_Compliance_2026.md | Bunker_Fuel_Compliance_2026.md (1. Low-Sulfur Fuel Limit, Bunker_Fuel_Compliance_2026.md#c1), Bunker_Fuel_Compliance_2026.md (3. Fuel Quality Dispute Window, Bunker_Fuel_Compliance_2026.md#c3) | `proceed` |
| Bunker Sampling and Retention | `supported` | Bunker_Fuel_Compliance_2026.md | Bunker_Fuel_Compliance_2026.md (2. Bunker Sampling and Retention, Bunker_Fuel_Compliance_2026.md#c2), Bunker_Fuel_Compliance_2026.md (3. Fuel Quality Dispute Window, Bunker_Fuel_Compliance_2026.md#c3) | `proceed` |
| Fuel Quality Dispute Window | `supported` | Bunker_Fuel_Compliance_2026.md | Bunker_Fuel_Compliance_2026.md (3. Fuel Quality Dispute Window, Bunker_Fuel_Compliance_2026.md#c3), Bunker_Fuel_Compliance_2026.md (1. Low-Sulfur Fuel Limit, Bunker_Fuel_Compliance_2026.md#c1) | `proceed` |
| Prohibited Actions | `supported` | Bunker_Fuel_Compliance_2026.md | Bunker_Fuel_Compliance_2026.md (4. Prohibited Actions, Bunker_Fuel_Compliance_2026.md#c4) | `proceed` |
| Pre-Arrival PSC Checklist | `supported` | PSC_Readiness_Manual_2026.md | PSC_Readiness_Manual_2026.md (1. Pre-Arrival PSC Checklist, PSC_Readiness_Manual_2026.md#c1) | `proceed` |
| Safety Drills and Muster | `supported` | PSC_Readiness_Manual_2026.md | PSC_Readiness_Manual_2026.md (2. Safety Drills and Muster, PSC_Readiness_Manual_2026.md#c2) | `proceed` |
| Hours of Rest Compliance | `supported` | PSC_Readiness_Manual_2026.md | PSC_Readiness_Manual_2026.md (3. Hours of Rest Compliance, PSC_Readiness_Manual_2026.md#c3), PSC_Readiness_Manual_2026.md (4. Incident Escalation, PSC_Readiness_Manual_2026.md#c4) | `proceed` |

## 4. Critic–Optimizer Progression

| Iter | Pass Rate | Groundedness | Correctness | Citation Validity | Refusal Acc | Failures Breakdown |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 90.0% (18/20) | 93.3% (14/15) | 93.3% (14/15) | 100.0% (20/20) | 100.0% (5/5) | prompt_defect:1, retrieval_miss:1 |
| 1 | 100.0% (20/20) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (20/20) | 100.0% (5/5) | none |

### Targeted Fixes Logged
- **Iter 1 (`retrieval_miss`, `retained`):** Enabled multi-document synthesis directive and increased top_k (3->5). (*90.0% -> 100.0%*, targeted: Q10)

## 5. Resource & Budget Accounting
- **LLM Tokens Used:** `0` *(deterministic local mode — no external LLM calls)*
- **Deterministic Local Operations:** 43
- **Elapsed Wall Time:** 0.01s

## 7. Honest Remaining Failure Analysis
> **Audit Caveat:** All auto-generated test cases passed on this run, which warrants caution — edge cases outside the generated eval set (paraphrases, conflicting multi-doc amendments, or small-model JSON variance) may still fail on live review.
