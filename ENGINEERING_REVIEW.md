# ForgeAI — Company-Facing Engineering Review Report

**Project:** ForgeAI — The Agent That Builds Agents (OceanAI Jr. GenAI Engineer Assignment)  
**Repository:** `Aksh110105/ForgeAI-Agent-Factory`  
**Stack:** Python 3.12 · Pydantic v2 · FastAPI · Streamlit · Pytest · Pure-Python Hybrid BM25/TF-IDF  

---

## 1. What ForgeAI Does
ForgeAI is an automated agent factory that accepts a one-paragraph brief and an arbitrary folder of documents (`PDF`, `CSV`, `TXT`, `MD`, `JSON`) and autonomously produces:
1. Structured `Requirements` (via ≤5 clarifying questions + optional Human Checkpoint)
2. A 3-state `GroundabilityReport` catching documentary gaps before agent creation
3. A declarative `AgentDefinition` (`system_prompt`, `retrieval_config`, strictly minimized `tools`, `output_contract`, `citation_requirements`, `refusal_policy`, `document_identifiers`)
4. An auto-generated evaluation suite (`eval_set.yaml`, ≥20 diverse cases with provenance)
5. Independent per-case and aggregate scorecards (`scorecard_iter*.yaml`) from a bias-defended Judge
6. A logged Critic–Optimizer loop (≤3 targeted surgical iterations with reversion protection)
7. A reproducible artifact bundle (`run_config.json`, `document_manifest.json` with SHA-256 hashes, `iteration_logs.md`, honest `REPORT.md`) and a generic runnable product (CLI, FastAPI, Streamlit UI).

---

## 2. Why This Architecture Was Selected
- **Lightweight & zero-bloat for unattended live review:** Uses pure-Python Hybrid BM25 + TF-IDF cosine retrieval rather than heavy LangChain/LlamaIndex stacks or paid cloud vector DBs, guaranteeing sub-second deterministic indexing on any unseen folder with zero external setup risk.
- **Provider-agnostic LLM layer (`src/llm_client.py`):** Cleanly separates `local` (deterministic offline, `0` LLM tokens), `ollama` (local small open models like `qwen2.5:3b`), and `openai` (Groq / Gemini / OpenRouter / OpenAI) with pre-run config validation, non-crashing `health_check()`, SHA-256 disk caching, and configurable token/latency budgets (`25,000` default).
- **Strict Pydantic contracts (`src/schemas.py`):** Every stage boundary enforces static typed validation so imperfect small-model outputs fail loudly or recover safely via `extract_json()` rather than corrupting downstream stages.

---

## 3. Mandatory Requirement Implementation Map

| # | Requirement | Module(s) | Key Design Guarantee |
| :---: | :--- | :--- | :--- |
| 1 | **Intake Interviewer** | `src/intake_agent.py` | ≤5 clarifying questions; CLI interactive + unattended modes; preserves `original_must_answer` |
| 2 | **Groundability Guard** | `src/groundability.py` | 3-state audit (`supported`, `partially_supported`, `unsupported`) with page/chunk refs; blocks totally ungrounded briefs; records unsupported topics separately without mutating original requirements |
| 3 | **Agent Generator** | `src/agent_generator.py`, `src/tools/registry.py` | Complete declarative `AgentDefinition` with explicit `citation_requirements`, `refusal_policy`, `document_identifiers`, and strict tool minimization |
| 4 | **Eval Generator** | `src/eval_generator.py`, `prompts/eval_generation.md` | ≥20 auto-generated cases spanning `answerable`, `multi_doc`, `out_of_scope`, `ambiguous`, `false_refusal_trap`, and `tool_use` with doc/page/row provenance |
| 5 | **Bias-Defended Judge** | `src/judge.py` | 6 independent metrics (`pass_rate`, `groundedness_rate`, `correctness_rate`, `citation_validity_rate`, `refusal_accuracy`, `schema_compliance_rate`); penalizes fabricated filenames/citations; non-overridable deterministic truth |
| 6 | **Critic–Optimizer Loop** | `src/critic.py` | ≤3 targeted surgical fixes; tracks tried/rejected patch signatures so reverted changes never repeat; logs original failure, diagnosis, exact change, score before/after, and `retained`/`reverted` decision; Prompt Tournament OFF by default |
| 7 | **Honest Reporting** | `src/reporter.py` | Lists every unresolved test failure with root cause; reports `0` LLM tokens in deterministic mode |
| 8 | **Runnable Generic Product** | `src/runner.py`, `src/cli.py`, `streamlit_app.py` | Loads any `agent_definition.json` across CLI, FastAPI (`POST /chat`, `POST /reload`), and Streamlit UI |
| 9 | **Two Full Demos + 3rd Unseen Corpus** | `demos/demo1/`, `demos/demo2/`, `demos/stress_corpus/` | Complete committed bundles with SHA-256 document manifests & `run_config.json` |

---

## 4. How Groundability Guard Prevents Unsupported Answers
Before Stage 3 runs, `check_groundability()` retrieves top candidate chunks for every `must_answer` topic, scores lexical coverage + retrieval relevance, and assigns `supported`, `partially_supported`, or `unsupported` with exact document and page/chunk references. If zero usable topics are supported, `apply_groundability_guard()` raises a hard `ValueError` blocking agent creation. If partial gaps exist, `original_must_answer` is preserved untouched while unsupported topics are recorded in `unsupported_must_answer` and injected into `must_refuse` so the agent refuses rather than fabricates.

---

## 5. How Strict Tool Selection Works
`src/tools/registry.py` restricts the factory to 4 tools (`csv_lookup`, `calculator`, `weather_api`, `date_tool`). `select_tools_for_brief()` requires explicit brief/topic triggers and corpus justification (`csv_lookup` requires actual `.csv` files in the folder). Automated tests in `tests/test_tools.py` prove:
- HR Policy Assistant -> `tools = []` (no `weather_api`, `csv_lookup`, `calculator`, or `date_tool`)
- Ship Spares Procurement -> `tools = ["csv_lookup", "calculator"]` (no `weather_api` or `date_tool`)
- Weather Assistant -> `weather_api` attached only when weather/forecast terms appear
- Date/Scheduling Assistant -> `date_tool` attached only when current date/expiry scheduling is requested

---

## 6. How the Judge Defends Against Bias
1. **Self-Preference & Hallucination Defense:** Primary scoring is deterministic (`score_response()`), checking retrieved valid filenames, inline `.pdf`/`.csv` mentions, atomic fact recall, and refusal signals. An optional secondary LLM judge can **never** override a deterministic grounding, citation-validity, or refusal failure.
2. **Verbosity Bias Defense:** Deterministic atomic-fact recall is invariant to answer length; the optional secondary LLM prompt truncates responses to 500 characters and explicitly instructs ignoring length/style.
3. **Position Bias Defense:** Rubric criteria are deterministically shuffled per test ID in the optional secondary LLM prompt.

---

## 7. How Targeted Optimization Works
Prompt Tournament is **OFF by default** so the standard pipeline starts from `concise_baseline` and runs the mandatory Critic–Optimizer loop:
1. Evaluate Iter 0 and classify every failure (`retrieval_miss`, `prompt_defect`, `hallucination`, `wrong_refusal`, `tool_error`, `output_contract_defect`).
2. Select one untried surgical fix for the highest-frequency failure category (e.g., enabling multi-doc synthesis + bumping `top_k`, narrowing `chunk_size`, switching strategy to `bm25`, or adding strict refusal/citation guardrails).
3. Re-evaluate on the **unchanged** golden eval set. Retain only if score improves (or ties with better groundedness+correctness); otherwise **revert** and mark the patch signature tried so it never repeats. Stop after ≤3 iterations or early if budget/marginal-gain thresholds trip.

---

## 8. What the Two Demos & 3rd Unseen Corpus Prove

| Corpus | Tools Attached | Iter 0 -> Retained Final | Measured Critic–Optimizer Behavior | Honest Remaining Failures |
| :--- | :---: | :---: | :--- | :--- |
| **Demo 1 — Shore Staff HR Policy** (`demos/demo1/`) | `[]` | **83.3% -> 95.8%** (+12.5%, 23/24) | Iter 1 (`retrieval_miss`) retained (+12.5% fixing 3 multi-doc cases); Iter 2 & 3 tried distinct retrieval patches (`+0.0%`) and reverted cleanly. Outperformed hand-written Human Baseline (**66.7%**). | 1 ambiguous case (`Q18`) |
| **Demo 2 — Ship Spares Procurement** (`demos/demo2/`) | `['csv_lookup', 'calculator']` | **91.7% -> 95.8%** (+4.2%, 23/24) | Iter 1 (`retrieval_miss`) retained (+4.2%); Iter 2 (`prompt_defect`) `+0.0%` reverted; Iter 3 (`chunk_size` reduction) regressed to `87.5%` and was cleanly reverted. | 1 false-refusal trap fact (`Q15`) |
| **3rd Unseen Corpus — Bunker Fuel & PSC** (`demos/stress_corpus/`) | `[]` | Verified in `test_17` (E2E) | Proves zero hardcoding to HR or Procurement: ingests fresh Markdown compliance docs, generates ≥20 evals, attaches `[]` tools, and emits complete manifest/config/report bundle unattended. | — |

---

## 9. Verification Status Matrix (Honest Audit — No Production Readiness Overclaims)

| Verification Layer | Status | Exact Evidence |
| :--- | :---: | :--- |
| **Unit-Tested** | **Verified** | `22` unit tests in `test_tools.py`, `test_requirements.py`, `test_eval_generation.py`, `test_judge.py` (`pytest -v` PASS) |
| **Integration & Stress-Tested** | **Verified** | `17` tests in `test_runner_and_e2e.py` & `test_stress_scenarios.py` covering FastAPI, Regression Mode, 3rd unseen corpus, malformed PDF, empty folder, duplicate docs, conflicting policies, effective dates, absent answers, ambiguous queries, false-refusal traps, missing CSV fields, duplicate CSV IDs, calculator injection, mocked weather timeout, markdown/incomplete LLM JSON, fabricated citations, and prompt injection in uploaded docs (**39/39 total pytest PASS in 1.36s**) |
| **Independent Server Boot** | **Verified** | FastAPI (`:8012` -> `GET /health`, `GET /definition`) and Streamlit (`:8512` -> `GET /_stcore/health`) verified `200 OK` independently |
| **Deterministic-Mode Verified** | **Verified** | Demo 1, Demo 2, and 3rd Stress Corpus end-to-end with `0` fabricated LLM tokens and full SHA-256 manifests |
| **Live-Model Verified** | **Partially Verified (Not End-to-End Yet)** | `LLMClient.health_check()` authenticated (`200 OK`) against `https://generativelanguage.googleapis.com/v1beta/openai/models`, **but** live `POST /chat/completions` timed out (`gemini-flash-latest`) / returned `503 Service Unavailable` (`gemma-4-26b-a4b-it`) during testing. End-to-end live-model demo execution is **Not Yet Verified** and ready to run once a responsive cloud key (e.g., Groq `llama-3.1-8b-instant`) or local Ollama model is active. |
| **Production Readiness** | **Not Claimed** | Local single-process prototype suitable for recruitment evaluation and live unattended review; not hardened for multi-tenant production traffic, persistent auth, or distributed vector indexing. |

---

## 10. Actual Limitations & Known Failure Modes
1. **No end-to-end live-model demo run committed yet** due to transient Gemini completion timeouts/503s and CPU-only / 2.2 GB free RAM host constraints for local Ollama.
2. **Lexical retrieval ceiling:** Hybrid BM25 + TF-IDF can miss heavily paraphrased or terse ambiguous queries (`Demo 1 Q18`) lacking overlapping keywords.
3. **Conflicting documents:** The runtime surfaces both conflicting sources and flags differing effective dates, but resolving legal precedence across contradictory amendments still requires human or live-LLM judgment.
4. **Prompt-injection defense scope:** Regex neutralization plus `<untrusted_document_data>` delimiters block common override patterns, though adversarial novel phrasing on a weak live 3B model should still be treated as residual risk.
