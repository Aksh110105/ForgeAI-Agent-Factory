# ForgeAI — The Agent That Builds Agents

**ForgeAI** is an autonomous agent factory that takes a one-paragraph brief plus a folder of documents (`PDF`, `CSV`, `TXT`, `MD`, `JSON`) and unattendedly produces a working, evaluated, self-optimized agent definition (`agent_definition.json`), per-iteration scorecards, iteration logs, and an honest quality report (`REPORT.md`).

Built for the **OceanAI Jr. GenAI Engineer Assignment** with all **9 mandatory core requirements** and **all stretch goals** (Prompt Tournament, Token/Latency Budget Enforcement, Human Checkpoint, Factory vs. Human Baseline, Regression Mode, and Streamlit Web UI).

---

## Architecture Pipeline

```mermaid
flowchart LR
    A[Brief + Docs Folder] --> B[Stage 1: Intake Interviewer\n<=5 Questions + Human Checkpoint]
    B --> C[Stage 2: Groundability Guard\nFlags Unsupported Topics]
    C --> D[Stage 3: Agent Generator\n+ 3-Candidate Prompt Tournament]
    C --> E[Stage 4: Auto Eval Generator\n>=20 Diverse Cases]
    D --> F[Stage 5: Bias-Defended Judge\nGroundedness / Correctness / Refusal]
    E --> F
    F --> G[Stage 6: Critic-Optimizer\n<=3 Targeted Fixes + Budget Guard]
    G -->|Loop <=3x| F
    G --> H[Stage 7: Honest REPORT.md\n& Committed Artifacts]
    G --> I[Stage 8: Generic Runner\nCLI / FastAPI / Streamlit UI]
```

---

## Quickstart

### 1. Setup Environment
```powershell
cd D:\Downloads\ForgeAI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Unattended on ANY Unseen Brief + Document Folder (Live Review Command)
```powershell
# Offline local engine (zero external cost, deterministic):
python -m src.cli run `
  --brief "I need an assistant that answers HR policy questions for shore staff." `
  --docs demos/demo1/docs `
  --out runs/review_run `
  --provider local

# Live local small open model via Ollama (e.g. ollama pull qwen2.5:3b):
python -m src.cli run `
  --brief "Your unseen brief here..." `
  --docs path/to/unseen_docs `
  --out runs/review_ollama `
  --provider ollama `
  --model qwen2.5:3b

# Live OpenAI-compatible API (Groq / OpenRouter / Gemini OpenAI-compat):
# Copy .env.example to .env and set FORGEAI_API_KEY & FORGEAI_BASE_URL
python -m src.cli run `
  --brief "Your unseen brief here..." `
  --docs path/to/unseen_docs `
  --out runs/review_api `
  --provider openai `
  --model llama-3.1-8b-instant
```

Add `--interactive --human-checkpoint` to enable the CLI intake interview (at most 5 questions) and interactive requirements approval/edit checkpoint.

### 3. Chat With Any Generated Agent Definition
```powershell
# Interactive CLI Chat Runner
python -m src.cli chat --definition demos/demo1/agent_definition.json --docs demos/demo1/docs
python -m src.cli chat --definition demos/demo2/agent_definition.json --docs demos/demo2/docs

# FastAPI REST Server (POST /chat, GET /definition, POST /reload)
uvicorn src.runner:app --reload

# Streamlit Web UI (Factory + Chat Runner + Regression Mode)
streamlit run streamlit_app.py
```

### 4. Regression Mode (After Documents Change)
```powershell
python -m src.cli regress `
  --eval-set demos/demo1/eval_set.yaml `
  --baseline demos/demo1/scorecard_iter0.yaml `
  --definition demos/demo1/agent_definition.json `
  --docs demos/demo1/docs `
  --out runs/regression_report.md
```

### 5. Run Tests
```powershell
pytest -v
```

---

## Committed End-to-End Demonstrations

| Demo | Domain & Corpus | Selected Tools | Prompt Tournament Gain | Final Retained Pass Rate | Artifacts |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Demo 1** | Shore Staff HR Policy (`3 PDFs`: Leave, Benefits, Remote Work) | `none` *(no `weather_api` / `csv_lookup`)* | `73.9%` -> `95.7%` | **95.7%** (22/23) vs. **56.5%** Human Baseline | `demos/demo1/` |
| **Demo 2** | Ship Spares Procurement (`spares_catalogue.csv` + `2 PDFs`) | `csv_lookup`, `calculator` *(no `weather_api`)* | `77.3%` -> `95.5%` | **95.5%** (21/22) | `demos/demo2/` |

Both demos commit full evidence: `brief.txt`, `requirements.json`, `groundability_report.json`, `agent_definition.json`, `eval_set.yaml`, `prompt_tournament.json`, `scorecard_iter*.yaml`, `iteration_logs.md`, and an honest `REPORT.md` detailing unresolved edge-case failures.

---

## Repository Layout

```text
ForgeAI/
├── src/
│   ├── schemas.py          # Pydantic data contracts across all stages
│   ├── llm_client.py       # Provider-agnostic client (local / Ollama / OpenAI-compat) + cache + budget guard
│   ├── retriever.py        # PDF/CSV/TXT/MD/JSON loader + Hybrid BM25/TF-IDF retriever
│   ├── intake_agent.py     # Stage 1: Intake Interviewer (<=5 Qs) + Human Checkpoint
│   ├── groundability.py    # Stage 2: Groundability Guard
│   ├── agent_generator.py  # Stage 3: Agent Definition Generator + Prompt Tournament
│   ├── eval_generator.py   # Stage 4: Auto Eval Set Generator (>=20 cases)
│   ├── agent_runtime.py    # Generic agent execution engine (retrieval + sandboxed tools)
│   ├── judge.py            # Stage 5: Bias-defended Automated Judge
│   ├── critic.py           # Stage 6: Critic-Optimizer Loop (<=3 iterations + early stopping)
│   ├── reporter.py         # Stage 7: Honest REPORT.md & YAML/JSON/MD artifact writer
│   ├── factory.py          # End-to-end pipeline orchestrator
│   ├── regression.py       # Stretch Goal: Regression Mode
│   ├── runner.py           # Stage 8: FastAPI generic chat runner
│   ├── cli.py              # Unified CLI (run / chat / regress)
│   └── tools/              # Tool registry (csv_lookup, calculator, weather_api, date_tool)
├── prompts/                # Committed prompt templates & synthetic doc prompts
├── demos/
│   ├── demo1/              # HR Policy Assistant (docs + full committed run + human baseline)
│   └── demo2/              # Ship Spares Procurement Assistant (docs + full committed run)
├── scripts/
│   └── generate_demo_assets.py
├── tests/                  # Unit & E2E pytest suite
├── streamlit_app.py        # Stretch Goal: Streamlit Web UI
├── Dockerfile
├── .github/workflows/ci.yml
├── agent_definition.json
├── REPORT.md
└── requirements.txt
```
