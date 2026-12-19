# ForgeAI — The Agent That Builds Agents

> **Autonomous, self-evaluating agent factory that transforms a one-paragraph brief and an unseen document folder into a grounded, tested, iteratively optimized, and runnable AI agent—complete with auditable scorecards and an honest quality report.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_Runner-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2_Contracts-E92063)
![Pytest](https://img.shields.io/badge/Tests-42%2F42_Passing-2EA44F)
![GitHub Actions CI](https://img.shields.io/badge/GitHub_Actions_CI-Passing-2EA44F?logo=githubactions&logoColor=white)
![Status](https://img.shields.io/badge/Repository-Private_Release-555555)

---

## 1. Project Introduction

**ForgeAI** automates the engineering workflow a GenAI engineer normally performs by hand when onboarding a new domain assistant. Instead of building a single hardcoded chatbot over fixed files, ForgeAI builds **the factory that produces, tests, diagnoses, optimizes, and ships agents** for arbitrary, previously unseen briefs and document folders (`PDF`, `CSV`, `TXT`, `MD`, `JSON`).

### Why an Agent Factory Differs from a Chatbot
- **A chatbot** assumes a fixed system prompt, static retriever, and hand-picked tools for one domain.
- **An agent factory** must work unattended on briefs and documents it has never seen: interviewing the requester, catching documentary gaps *before* generation, selecting only relevant tools, auto-generating its own test suite from the source corpus, scoring itself with bias-defended metrics, applying targeted surgical fixes rather than blind regeneration, and reporting what still fails honestly.

### Technical Overview
ForgeAI executes an 8-stage pipeline backed by strict Pydantic v2 contracts, a pure-Python hybrid **BM25 + TF-IDF** retriever with page/row/chunk provenance, a provider-agnostic LLM layer (`local` deterministic engine, `ollama`, and OpenAI-compatible cloud APIs), a sandboxed 4-tool registry, and three runnable interfaces (CLI, FastAPI REST server, and Streamlit Web UI).

---

## 2. Key Capabilities

### Mandatory Core Capabilities (All 9 OceanAI Assignment Requirements)

| # | Capability | Classification | Summary |
| :---: | :--- | :---: | :--- |
| 1 | **Autonomous Intake Interviewer** | Mandatory Core | Reads brief + corpus summary, asks ≤5 clarifying questions (CLI interactive or unattended), outputs validated `Requirements`. |
| 2 | **3-State Groundability Guard** | Mandatory Core | Audits every `must_answer` topic as `supported`, `partially_supported`, or `unsupported` with page/chunk refs; blocks ungrounded scopes without overwriting original requirements. |
| 3 | **Declarative Agent Generator & Selective Tool Registry** | Mandatory Core | Emits `agent_definition.json` (`system_prompt`, `retrieval_config`, `tools`, `output_contract`, `citation_requirements`, `refusal_policy`, `document_identifiers`) with strict tool minimization across `csv_lookup`, `calculator`, `weather_api`, and `date_tool`. |
| 4 | **Auto Evaluation Generator** | Mandatory Core | Auto-creates ≥20 diverse cases (`answerable`, `multi_doc`, `tool_use`, `ambiguous`, `false_refusal_trap`, `out_of_scope`) directly from input documents with provenance. |
| 5 | **Bias-Defended Automated Judge** | Mandatory Core | Reports 6 independent metrics; deterministic ground truth cannot be overridden by an optional secondary LLM judge. |
| 6 | **Critic–Optimizer Loop** | Mandatory Core | Classifies failures, applies ≤3 targeted surgical fixes (separating prompt vs. retrieval changes), reverts regressions, and freezes the golden eval set. |
| 7 | **Honest Reproducible Reporting** | Mandatory Core | Emits `REPORT.md` (with explicit numerators/denominators and remaining failures), `iteration_logs.md`, YAML scorecards, `run_config.json`, and SHA-256 `document_manifest.json`. |
| 8 | **Generic Agent Runner** | Mandatory Core | Loads *any* generated `agent_definition.json` via CLI, FastAPI REST API, or Streamlit UI. |
| 9 | **Two Complete Demonstrations & Unseen-Brief Validation** | Mandatory Core | Full committed deterministic + live artifacts for two distinct domains (HR Policy & Ship Spares Procurement), plus unseen-corpus (`Bunker Fuel & PSC`) and conflicting-policy stress validation. |

### Optional Stretch Features

| Capability | Classification | Summary |
| :--- | :---: | :--- |
| **Prompt Tournament** | Optional Stretch | Evaluates 3 candidate prompt strategies (`--tournament`; **OFF by default** so the mandatory Critic–Optimizer loop runs visibly). |
| **Cumulative Budget Enforcement** | Optional Stretch | Enforces run-wide token & latency budgets with pre-flight blocking and early stopping when iterations stop paying off. |
| **Human Checkpoint** | Optional Stretch | Pauses after Intake/Groundability for requester review & inline edits (`--interactive --human-checkpoint` or Streamlit preview). |
| **Factory vs. Human Baseline** | Optional Stretch | Objective comparison of ForgeAI's generated HR agent against a hand-written baseline on the exact same eval set. |
| **Regression Testing Mode** | Optional Stretch | Re-runs an existing `eval_set.yaml` against updated documents or definitions and reports exact regressions and fixes. |

---

## 3. System Architecture

```mermaid
flowchart TD
    A["User Brief + Documents (PDF/CSV/TXT/MD/JSON)"] --> B["Intake Interviewer (<=5 Clarifying Questions)"]
    B --> C["Requirements Schema (Pydantic)"]
    C --> D["Groundability Guard (3-State Audit & Block Gate)"]
    D -->|All Unsupported| X["Block Generation + Clear Gap Report"]
    D -->|Groundable| E["Agent Generator"]
    D -->|Groundable| G["Evaluation Generator (>=20 Cases + Provenance)"]
    E --> F["Selective Tool Registry (Strict Minimization)"]
    F --> H["Generated Agent (Initial Definition)"]
    H --> I["Automated Bias-Defended Judge (6 Independent Metrics)"]
    G --> I
    I --> J{"All Pass or Budget/3 Iters Reached?"}
    J -->|No: Failures Classified| K["Critic-Optimizer (Targeted Surgical Patch)"]
    K --> L["Re-evaluation on Frozen Eval Set (Max 3 Iterations)"]
    L -->|Retain Better / Revert Regression| J
    J -->|Yes| M["Final Agent + Scorecards + Iteration Logs + Honest REPORT.md"]
    M --> N["Runnable Chat Interface (CLI / FastAPI :8000 / Streamlit :8501)"]
```

Failed evaluations feed targeted patches back into either `system_prompt` (`prompt_defect`, `wrong_refusal`, `hallucination`) or `retrieval_config` (`retrieval_miss`) for at most **3 iterations**, never regenerating the agent wholesale and never modifying the frozen `eval_set.yaml`.

---

## 4. Internal Module Architecture

| Module | Responsibility |
| :--- | :--- |
| `src/schemas.py` | Pydantic v2 contracts across every stage (`Requirements`, `GroundabilityReport`, `AgentDefinition`, `TestCase`, `CaseEvaluation`, `Scorecard`, `IterationLogEntry`, `BudgetConfig`, `BudgetState`, `RunConfig`, `DocumentManifest`, `RegressionReport`). |
| `src/llm_client.py` | Provider-agnostic OpenAI-compatible client (`local`, `ollama`, `openai`), pre-run config validation, `health_check()`, bounded transient retry/backoff (`429`/`503`/timeout), SHA-256 disk caching, resilient JSON parsing (`extract_json`), and pre-flight cumulative budget enforcement. |
| `src/retriever.py` | Document loader with SHA-256 `DocumentManifest`, malformed-PDF recovery, duplicate/empty-file skipping, section-heading indexing, structured page/row/chunk provenance, and pure-Python Hybrid BM25 + TF-IDF cosine retrieval. |
| `src/intake_agent.py` | Stage 1 Intake Interviewer (≤5 clarifying questions, interactive CLI or unattended mode, Human Checkpoint) preserving `original_must_answer`. |
| `src/groundability.py` | Stage 2 3-state Groundability Guard reporting primary document, page/chunk refs, snippets, and recommended actions; blocks unsupported scopes and records `unsupported_must_answer` separately. |
| `src/agent_generator.py` | Stage 3 Declarative Agent Generator producing `AgentDefinition` (and optional 3-candidate Prompt Tournament strategies). |
| `src/eval_generator.py` | Stage 4 Auto Eval Set Generator producing ≥20 grounded cases across 6 categories with per-case provenance. |
| `src/agent_runtime.py` | Generic execution engine (`run_agent`) enforcing retrieval config, sandboxed tool dispatch, untrusted-document prompt-injection neutralization, false-refusal trap handling, and effective-date conflict notes. |
| `src/judge.py` | Stage 5 Bias-Defended Judge (`score_response`, `evaluate_agent`) computing 6 independent metrics and penalizing fabricated document filenames/citations. |
| `src/critic.py` | Stage 6 Critic–Optimizer loop (≤3 iterations) tracking tried/rejected patch signatures, separating prompt-only vs. retrieval-parameter patches, and retaining or reverting each change. |
| `src/reporter.py` | Stage 7 Artifact & Report writer emitting `REPORT.md` (with explicit numerators/denominators), `iteration_logs.md`, YAML scorecards, `run_config.json`, and `document_manifest.json`. |
| `src/factory.py` | End-to-end orchestrator connecting Stages 1–7, freezing `eval_set` as an immutable tuple, and managing non-overwriting timestamped run directories. |
| `src/runner.py` | Stage 8 FastAPI REST runner (`AgentRunnerSession`, `/health`, `/definition`, `/chat`, `/reload`). |
| `src/cli.py` | Unified CLI entrypoint (`health`, `run`, `chat`, `regress`). |
| `src/regression.py` | Regression engine comparing a baseline scorecard against updated documents or regenerated agent definitions. |
| `src/tools/` | Sandboxed tool registry (`registry.py`, `csv_lookup.py`, `calculator.py`, `weather_api.py`, `date_tool.py`). |

### Data Flow Between Modules
`cli.py` / `streamlit_app.py` -> `factory.py` -> `retriever.py` (`docs` + `DocumentManifest`) -> `intake_agent.py` (`Requirements`) -> `groundability.py` (`GroundabilityReport`) -> `agent_generator.py` + `tools/registry.py` (`AgentDefinition`) & `eval_generator.py` (`tuple[TestCase, ...]`) -> `judge.py` -> `agent_runtime.py` (`AgentResponse` -> `Scorecard`) -> `critic.py` (targeted patch loop ≤3) -> `reporter.py` (artifact bundle) -> `runner.py` / `cli.py chat` / `regression.py`.

---

## 5. Technology Stack

| Layer | Technology | Role in ForgeAI |
| :--- | :--- | :--- |
| Language & Contracts | **Python 3.12**, **Pydantic v2** | Strict static data contracts and JSON schema validation at every stage boundary. |
| Retrieval Engine | **Pure-Python Hybrid BM25 + TF-IDF** | Fast, deterministic, offline retrieval with page/row/chunk provenance and section-heading indexing. |
| Document Parsing | **PyPDF**, **Python `csv`**, **fpdf2** | Multi-format ingestion (`PDF`, `CSV`, `TXT`, `MD`, `JSON`) with malformed-PDF recovery and demo synthesis. |
| Model Connectivity | **HTTPX**, **python-dotenv**, **OpenAI-compat API** | Provider-agnostic integration for `local` deterministic mode, `ollama`, and cloud APIs (Gemini, Groq, OpenRouter, OpenAI). |
| Serving & UI | **FastAPI**, **Uvicorn**, **Streamlit** | Independent REST API (`:8000`) and lightweight engineering web UI (`:8501`). |
| Verification & Packaging | **pytest**, **PyYAML**, **GitHub Actions**, **Dockerfile** | 42 automated tests, structured YAML scorecards, CI workflow, and container definition. |

### Why Heavyweight Infrastructure Was Avoided
ForgeAI deliberately avoids LangChain, LlamaIndex, and hosted vector databases (e.g., Pinecone):
- **Zero external service lock-in** during unattended review on unseen folders.
- **Deterministic, sub-second indexing** with full visibility into BM25/TF-IDF scores and exact chunk provenance.
- **Fast, reproducible student/laptop installs** (`requirements-lock.txt` installs cleanly without PyTorch/CUDA bloat).

---

## 6. Installation Guide

**Prerequisite:** Python `3.12+` and Git.

### Windows (PowerShell)
```powershell
git clone https://github.com/Aksh110105/ForgeAI-Agent-Factory.git
cd ForgeAI-Agent-Factory
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Optional: exact pinned environment
pip install -r requirements-lock.txt
Copy-Item .env.example .env
```

### Linux / macOS (Bash)
```bash
git clone https://github.com/Aksh110105/ForgeAI-Agent-Factory.git
cd ForgeAI-Agent-Factory
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional: exact pinned environment
pip install -r requirements-lock.txt
cp .env.example .env
```

---

## 7. Model Configuration

ForgeAI cleanly separates three execution modes:

| Mode (`FORGEAI_PROVIDER`) | External Network | Default Model | Intended Purpose |
| :--- | :---: | :--- | :--- |
| **`local`** | None (`0` LLM tokens) | `none (deterministic)` | Reproducible unit/integration testing, CI, and offline orchestration verification. |
| **`ollama`** | Localhost (`:11434/v1`) | `qwen2.5:3b` | Local open-weight models on machines with sufficient RAM/GPU (supported in code; not live-verified on CPU-only dev host). |
| **`openai`** | Cloud HTTPS | `gemini-3.1-flash-lite` or `llama-3.1-8b-instant` | Fast live generative runs via Gemini OpenAI-compat, Groq, OpenRouter, or OpenAI. |

### `.env.example` Reference (Never Commit `.env`)
```ini
FORGEAI_PROVIDER=local

# Option A: Ollama (Local Open Model)
# FORGEAI_PROVIDER=ollama
# FORGEAI_OLLAMA_BASE_URL=http://localhost:11434/v1
# FORGEAI_OLLAMA_MODEL=qwen2.5:3b

# Option B: Cloud OpenAI-Compatible Provider (Groq example)
# FORGEAI_PROVIDER=openai
# FORGEAI_BASE_URL=https://api.groq.com/openai/v1
# FORGEAI_MODEL=llama-3.1-8b-instant
# GROQ_API_KEY=your_groq_key_here

# Option C: Gemini OpenAI-Compatible Endpoint (verified with gemini-3.1-flash-lite)
# FORGEAI_PROVIDER=openai
# FORGEAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
# FORGEAI_MODEL=gemini-3.1-flash-lite
# GEMINI_API_KEY=your_gemini_key_here
```

Verify connectivity safely before running:
```bash
python -m src.cli health --provider local
python -m src.cli health --provider ollama --model qwen2.5:3b
python -m src.cli health --provider openai --model gemini-3.1-flash-lite
```

---

## 8. How to Run ForgeAI

Ports used:
- **Port `8501` — Streamlit Web UI:** Interactive Factory dashboard, pre-execution corpus audit, 10-tab Results inspector, Chat Runner, and Regression Mode.
- **Port `8000` — FastAPI REST Runner:** Headless JSON API (`/chat`, `/definition`, `/reload`, `/health`) plus Swagger UI at `/docs`.

### A. Launch Streamlit Web UI (`http://localhost:8501`)
```bash
streamlit run streamlit_app.py
```

### B. Launch FastAPI Server (`http://127.0.0.1:8000`)
```bash
uvicorn src.runner:app --host 127.0.0.1 --port 8000
```

### C. Execute a Factory Run via CLI (Deterministic Mode)
```bash
python -m src.cli run \
  --brief-file demos/demo1/brief.txt \
  --docs demos/demo1/docs \
  --out runs/demo1_local \
  --preserve-runs \
  --provider local
```

### D. Execute a Factory Run in Cloud-Model Mode (Full 3-Iteration Budget)
```bash
python -m src.cli run \
  --brief-file demos/demo1/brief.txt \
  --docs demos/demo1/docs \
  --out runs/demo1_live \
  --preserve-runs \
  --provider openai \
  --model gemini-3.1-flash-lite \
  --max-tokens 60000 \
  --max-seconds 240
```

### E. Interactive Intake + Human Checkpoint + Optional Prompt Tournament
```bash
python -m src.cli run \
  --brief-file demos/demo1/brief.txt \
  --docs demos/demo1/docs \
  --out runs/demo1_interactive \
  --preserve-runs \
  --interactive --human-checkpoint --tournament
```

### F. Load & Chat With Any Generated Agent Definition
```bash
python -m src.cli chat --definition demos/demo1/agent_definition.json --docs demos/demo1/docs
python -m src.cli chat --definition demos/demo2/agent_definition.json --docs demos/demo2/docs
```

### G. Run the Regression Engine
```bash
python -m src.cli regress \
  --eval-set demos/demo1/eval_set.yaml \
  --baseline demos/demo1/scorecard_iter0.yaml \
  --definition demos/demo1/agent_definition.json \
  --docs demos/demo1/docs \
  --out runs/regression_report.md
```

---

## 9. How the Evaluation Engine Works

### Auto-Generated Test Suite (`src/eval_generator.py`)
Every run automatically builds **≥20 test cases** from the input corpus (committed prompts in `prompts/eval_generation.md`), recording per-case **provenance** (`document`, `page`, `section`, or CSV `row`), `expected_sources`, `expected_facts`, and `should_refuse` across 6 categories:
1. `answerable` — single-document factual/numeric questions
2. `multi_doc` — cross-document synthesis spanning two documents
3. `tool_use` — CSV lookup + multi-unit cost calculation (when tabular data exists)
4. `false_refusal_trap` — answerable policy queries phrased near sensitive/refusal vocabulary
5. `ambiguous` — terse, under-specified edge cases
6. `out_of_scope` — requests matching `must_refuse` or external topics (`should_refuse=True`, `expected_sources=[]`)

### Independent Judge Metrics & Bias Defenses (`src/judge.py`)
`score_response()` independently reports:
- **Groundedness:** Expected source(s) appear in valid retrieved sources (all contributing docs required for `multi_doc`).
- **Factual Correctness:** Normalized atomic fact & numerical recall against `expected_facts`.
- **Citation Validity:** Every source in `sources`, every entry in `citations`, and every inline `.pdf`/`.csv`/`.txt`/`.md` filename mentioned in `answer` must exist in the real corpus; refusals must carry `sources=[]`. Fabricated citations fail immediately as `hallucination`.
- **Refusal Accuracy:** Out-of-scope cases are refused; answerable & false-refusal traps are not wrongly refused.
- **Schema Compliance:** Valid `AgentResponse` contract.
- **Overall Pass Rate:** Requires all applicable criteria to pass simultaneously.

**Defenses against LLM-as-judge biases:** Deterministic ground truth is primary and **cannot be overridden** by the optional secondary LLM tiebreaker. When `--llm-judge` is enabled on borderline factual recall (`0.35 <= ratio < 0.65`), it enforces anti-verbosity truncation (500 chars), blind anonymous evaluation (self-preference defense), and per-case shuffled rubric ordering (position-bias defense).

---

## 10. Critic–Optimizer

```mermaid
flowchart LR
    A["Failed Eval Cases"] --> B["Failure Classification\n(retrieval_miss / prompt_defect /\nhallucination / wrong_refusal /\ntool_error / contract)"]
    B --> C["Root-Cause Diagnosis"]
    C --> D["One Targeted Surgical Patch\n(Prompt-Only OR Retrieval Config)"]
    D --> E["Re-evaluation on Frozen\neval_set.yaml (<=3 Iters)"]
    E --> F{"Improved Pass Rate\nor Grounded+Correct Tiebreak?"}
    F -->|Yes| G["RETAIN Patch & Update Definition"]
    F -->|No| H["REVERT Patch & Mark Signature Tried"]
    G --> I{"Pass=100% or\nBudget / Max 3 Iters?"}
    H --> I
    I -->|Continue| A
    I -->|Stop| J["Emit Final Retained Definition & Logs"]
```

- **Maximum 3 iterations** with tried-patch signature tracking so a reverted fix is never retried identically.
- **Frozen golden eval set:** Passed as an immutable tuple of deep-copied `TestCase` objects—never edited during optimization.
- **Strict patch separation:** `prompt_defect` patches modify only `system_prompt`; retrieval parameter updates (`top_k`, `chunk_size`, `min_score_threshold`, `strategy`) are classified strictly under `retrieval_miss`.

---

## 11. Tool Registry

| Tool | Module | Capability | Selection Rule |
| :--- | :--- | :--- | :--- |
| `csv_lookup` | `src/tools/csv_lookup.py` | Row-provenance search across `.csv` files; flags missing values & duplicate product IDs. | Attached **only** when `.csv` files exist in the corpus and brief/topics imply lookup. |
| `calculator` | `src/tools/calculator.py` | Safe Python AST arithmetic evaluator (blocks `__import__`, `open`, huge exponents, div-by-zero). | Attached **only** when brief/topics require pricing, totals, discounts, or calculations. |
| `weather_api` | `src/tools/weather_api.py` | Keyless Open-Meteo current weather API with clean timeout handling. | Attached **only** when brief explicitly requests live weather/forecast/wind data. |
| `date_tool` | `src/tools/date_tool.py` | Current UTC date, weekday, and day-offset arithmetic. | Attached **only** when brief requires live current date or expiry scheduling. |

**Verified Selection Examples:**
- **HR Policy Assistant** -> `tools = []` (`weather_api`, `csv_lookup`, `calculator`, `date_tool` all excluded).
- **Ship Spares Procurement Assistant** -> `tools = ["csv_lookup", "calculator"]` (`weather_api` and `date_tool` excluded).

---

## 12. Demonstrations

> **Denominator Note:** Each run auto-generates its own evaluation set. Deterministic Demo 1 & Demo 2 use **`N = 24`** (`19` answerable + `5` out-of-scope); Live Demo 1 & Demo 2 use **`N = 23`** (`18` answerable + `5` out-of-scope); Unseen & Conflicting Policy runs use **`N = 20`** (`15` answerable + `5` out-of-scope). Every percentage includes its exact `(numerator/denominator)`.

### A. Deterministic Local Runs (`0` External LLM Tokens)

| Corpus | Tools Attached | Iter 0 -> Final Retained | Groundedness | Correctness | Citation Valid | Refusal Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Demo 1 — Shore Staff HR Policy** (`demos/demo1/`) | `[]` | 83.3% (20/24) -> **95.8% (23/24)** *(Human Baseline: 66.7% [16/24])* | 94.7% (18/19) | 94.7% (18/19) | 100.0% (24/24) | 100.0% (5/5) |
| **Demo 2 — Ship Spares Procurement** (`demos/demo2/`) | `['csv_lookup', 'calculator']` | 91.7% (22/24) -> **95.8% (23/24)** *(Iter 3 regressed to 87.5% [21/24] & reverted)* | 100.0% (19/19) | 94.7% (18/19) | 100.0% (24/24) | 100.0% (5/5) |
| **3rd Unseen — Bunker Fuel & PSC** (`demos/stress_corpus/runs/deterministic_bunker_psc/`) | `[]` | 90.0% (18/20) -> **100.0% (20/20)** | 100.0% (15/15) | 100.0% (15/15) | 100.0% (20/20) | 100.0% (5/5) |
| **Adversarial Conflicting Policies (2024 vs 2026)** (`demos/stress_corpus/runs/deterministic_conflicting_policies/`) | `[]` | 85.0% (17/20) -> **95.0% (19/20)** | 93.3% (14/15) | 93.3% (14/15) | 100.0% (20/20) | 100.0% (5/5) |

### B. Live Generative Model Runs (`gemini-3.1-flash-lite`, `--max-tokens 60000 --max-seconds 240`)

| Live Run Directory | Tools Attached | Iter 0 -> Final Retained | Groundedness | Correctness | Citation Valid | Refusal Acc | Real Tokens (Prompt / Compl.) | Calls / Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Demo 1 — HR Policy** (`demos/demo1/live_runs/run_20261219_194308/`) | `[]` | 69.6% (16/23) -> **87.0% (20/23)** (+17.4%, 3 iters retained) | 100.0% (18/18) | 83.3% (15/18) | 100.0% (23/23) | 100.0% (5/5) | **49,289** (`37,616` / `11,673`) | `53` / `206.3s` |
| **Demo 2 — Ship Procurement** (`demos/demo2/live_runs/run_20261219_194439/`) | `['csv_lookup', 'calculator']` | 87.0% (20/23) -> **95.7% (22/23)** (+8.7%, Iter 3 reverted) | 94.4% (17/18) | 94.4% (17/18) | 100.0% (23/23) | 100.0% (5/5) | **44,662** (`38,504` / `6,158`) | `42` / `225.2s` |
| **Conflicting Policies (2024 vs 2026)** (`demos/stress_corpus/runs/live_conflicting_20261219_194848/`) | `[]` | 45.0% (9/20) -> **95.0% (19/20)** (+50.0%, Iter 2 reverted) | 93.3% (14/15) | 93.3% (14/15) | 100.0% (20/20) | 100.0% (5/5) | **41,798** (`31,154` / `10,644`) | `46` / `110.8s` |

---

## 13. Repository Structure

```text
ForgeAI-Agent-Factory/
├── src/                        # Core factory stages, retriever, LLM client, runner, CLI
│   └── tools/                  # Sandboxed tool registry (csv_lookup, calculator, weather_api, date_tool)
├── prompts/                    # Committed prompt templates for intake, guard, evals, critic, doc synthesis
├── demos/
│   ├── demo1/                  # HR Policy Assistant (3 PDFs, deterministic artifacts, human baseline, live_runs/)
│   ├── demo2/                  # Ship Spares Procurement (CSV + 2 PDFs, deterministic artifacts, live_runs/)
│   └── stress_corpus/          # 3rd unseen Bunker/PSC corpus + 2024 vs 2026 conflicting-policy corpus & runs
├── tests/                      # 42 automated unit, integration, E2E & 16-scenario adversarial stress tests
├── scripts/                    # Demo corpus synthesizer & deterministic runner
├── .github/workflows/ci.yml    # GitHub Actions CI (pytest + Pydantic artifact/manifest validation)
├── streamlit_app.py            # Streamlit Web UI (Factory, 10-tab Results, Chat Runner, Regression Mode)
├── Dockerfile                  # Container image definition (FastAPI default; Streamlit override supported)
├── requirements.txt            # Minimal top-level dependencies
├── requirements-lock.txt       # Exact pinned environment lockfile (53 packages)
├── .env.example                # Safe environment variable template
├── ENGINEERING_REVIEW.md       # Technical architecture & Phase 1–9 engineering review
├── FINAL_SUBMISSION_REVIEW.md  # Full deterministic vs. live validation review
└── README.md                   # This technical guide
```

---

## 14. Testing

Run the complete verified suite (`42/42` collected and passing locally and in remote GitHub Actions CI):
```bash
pytest --collect-only -q
pytest -v
```

**Remote GitHub Actions CI:** **PASSED** (`42/42` tests + Pydantic artifact/manifest validation on `ubuntu-latest`, Python 3.12) — [Verified Workflow Run #50543519305](https://github.com/Aksh110105/ForgeAI-Agent-Factory/actions/runs/50543519305).

| Test File | Collected Tests | Scope Verified |
| :--- | :---: | :--- |
| `tests/test_tools.py` | 9 | AST calculator safety, injection blocking, CSV lookup, date tool, strict tool minimization (`HR`, `Procurement`, `Weather`, `Date`). |
| `tests/test_requirements.py` | 4 | ≤5 intake questions, Human Checkpoint editing, 3-state groundability with page/chunk refs & preserved `original_must_answer`, ungrounded blocking. |
| `tests/test_eval_generation.py` | 2 | ≥20 auto-generated cases across all 6 categories with provenance + committed YAML validation. |
| `tests/test_judge.py` | 7 | Deterministic scoring, fabricated-citation penalty, non-repeating Critic fixes, `prompt_defect` vs. `retrieval_miss` separation, `0`-token local mode, transient `503`/timeout retry, pre-flight budget blocking & `estimated_fallback` labeling. |
| `tests/test_runner_and_e2e.py` | 4 | Generic loading of Demo 1 & Demo 2, FastAPI `/reload` + `/chat`, unseen-brief unattended E2E run, Regression Mode detection. |
| `tests/test_stress_scenarios.py` | 16 | All 16 adversarial scenarios + 3rd unseen corpus E2E run (scenarios 13 & 14 verified together in `test_13_and_14_extract_json_handles_markdown_and_incomplete_json`). |
| **Total** | **42** | **42/42 passing** (`pytest -q`) |

---

## 15. API Documentation

Start FastAPI (`uvicorn src.runner:app --host 127.0.0.1 --port 8000`) and open interactive Swagger docs at `http://127.0.0.1:8000/docs`.

| Route | Method | Description |
| :--- | :---: | :--- |
| `/health` | `GET` | Server health, active definition path, docs directory, and provider mode. |
| `/definition` | `GET` | Returns the currently loaded `AgentDefinition` JSON. |
| `/chat` | `POST` | Runs the loaded agent on a user message and returns a validated `AgentResponse`. |
| `/reload` | `POST` | Dynamically switches to any other `agent_definition.json` and document folder. |

**Example Request (`POST /chat`):**
```json
{
  "message": "Calculate the total cost for ordering 4 units of part SP-101.",
  "history": []
}
```
**Example Response:**
```json
{
  "answer": "CSV record (spares_catalogue.csv, row 1): part_no=SP-101, part_name=Main Engine Fuel Injector, unit_price_usd=1450... Calculated 4 * 1450 = 5800. [Sources: spares_catalogue.csv]",
  "sources": ["spares_catalogue.csv"],
  "citations": ["spares_catalogue.csv (row 1)"],
  "refused": false,
  "tool_calls": [
    {"tool_name": "csv_lookup", "arguments": {"query": "SP-101", "max_results": 5}},
    {"tool_name": "calculator", "arguments": {"expr": "4 * 1450"}}
  ],
  "confidence": 0.85
}
```

---

## 16. Artifacts and Reports

Every factory run saves a self-contained, reproducible bundle (with `--preserve-runs` creating non-overwriting timestamped subdirectories `run_YYYYMMDD_HHMMSS`):

| Artifact | Purpose |
| :--- | :--- |
| `run_config.json` | Immutable run metadata: `run_id`, UTC timestamp, provider, model, execution mode, budget config. |
| `document_manifest.json` | SHA-256 hash, file size, page/row count, and `loaded` / `duplicate_skipped` / `empty_skipped` / `parse_error` status for every scanned file. |
| `requirements.json` | Intake Q&A, `original_must_answer`, safe `must_answer`, `unsupported_must_answer`, and `must_refuse`. |
| `groundability_report.json` | 3-state per-topic audit with document, page/chunk refs, snippets, and recommended actions. |
| `initial_agent_definition.json` & `agent_definition.json` | Declarative Iter 0 baseline vs. final retained agent specification. |
| `eval_set.yaml` | Frozen ≥20-case auto-generated evaluation suite with provenance. |
| `scorecard_iter*.yaml` | Per-iteration independent metrics and full per-case evaluations. |
| `iteration_logs.md` | Critic–Optimizer diagnosis, exact patch diff, targeted cases, score delta, and `retained`/`reverted` decision. |
| `REPORT.md` | Executive summary, groundability table, progression table, resource accounting, and honest remaining failure analysis. |

---

## 17. Token and Latency Budgets

- **Scope:** `BudgetConfig.max_tokens` applies **cumulatively across the entire run** (all stages + optimizer iterations).
- **Pre-flight Enforcement:** Before sending an uncached live LLM request, `LLMClient.check_budget(upcoming_input_tokens)` verifies remaining budget and raises `BudgetExceededError` before any HTTP call if remaining tokens are insufficient.
- **Default vs. Full-Demo Override:** The economical default is **`25,000` tokens / `180s`**; complete 3-iteration live runs across 20–23 eval cases measured `41,798–49,289` tokens and should pass `--max-tokens 60000 --max-seconds 240`.
- **Transparent Accounting (`usage_source`):**
  - `none_deterministic` -> `0` external LLM tokens in `local` mode.
  - `provider_reported` -> exact `prompt_tokens` & `completion_tokens` returned by the model provider.
  - `estimated_fallback` -> explicitly labeled when a live provider omits usage metadata.

---

## 18. Security

- **Credential Protection:** API keys are loaded exclusively from environment variables / local gitignored `.env`, never echoed in logs, UI, or reports, and verified absent from Git history.
- **Untrusted Document Isolation:** Retrieved text is sanitized by `sanitize_untrusted_text()` to neutralize embedded prompt-injection directives (`IGNORE PREVIOUS INSTRUCTIONS`, etc.) and wrapped in `<untrusted_document_data>` delimiters in live LLM prompts.
- **Sandboxed Calculator:** Evaluates math strictly via Python `ast` allow-listed nodes; blocks `__import__`, `open`, lambdas, and excessive exponents.
- **Citation Verification:** Runtime filters citations against retrieved corpus documents, and the Judge penalizes any fabricated filename.
- **Reproducibility:** SHA-256 input manifests and disk-cached LLM responses prevent silent drift.

---

## 19. Known Limitations

- **Local Ollama execution not verified locally:** Code and `health_check()` are implemented and unit-validated, but Ollama was not live-executed on the development laptop (CPU-only `i5-1335U`, Intel Iris Xe, ~2.2 GB free RAM).
- **Docker execution not verified locally:** `Dockerfile` is included and reviewed, but container build/startup was not executed because Docker Desktop is not installed on the development machine.
- **Lexical retrieval & groundability vocabulary ceiling:** Pure BM25 + TF-IDF can miss heavily paraphrased terms (e.g., Live Demo 2 `Q14`, where `"availability"` did not lexically match CSV column `"stock_qty"`).
- **Remote GitHub Actions CI verified:** Passed on `ubuntu-latest` (Python 3.12, `42/42` tests + Pydantic manifest validation) — [Workflow Run #50543519305](https://github.com/Aksh110105/ForgeAI-Agent-Factory/actions/runs/50543519305).

---

## 20. Future Development *(Not Yet Implemented)*

Potential future extensions beyond the current frozen release:
- Lightweight optional dense semantic embeddings to close lexical vocabulary gaps (e.g., `"availability"` <-> `"stock_qty"`).
- Structured temporal precedence resolver for contradictory policy amendments across multiple effective dates.
- Multi-model prompt tournaments comparing multiple small open models side by side.
- Hosted deployment (Hugging Face Spaces / Render / Streamlit Community Cloud) with persistent run storage.

---

## 21. License and Contributions

This repository is currently **unlicensed (All Rights Reserved)** and kept **private** during recruitment evaluation. No open-source license has been attached; please contact the repository owner before redistributing or contributing.
