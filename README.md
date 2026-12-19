# ForgeAI — The Agent That Builds Agents

**ForgeAI** is an autonomous agent factory engineered for the **OceanAI Jr. GenAI Engineer Assignment**. Given a one-paragraph brief and an unseen folder of documents (`PDF`, `CSV`, `TXT`, `MD`, `JSON`), ForgeAI autonomously interviews the requester, audits documentary groundability, builds a declarative agent definition with strict tool minimization, auto-generates a >=20-case evaluation suite, scores it with a bias-defended judge, applies targeted surgical optimization (≤3 iterations), and ships a runnable chat agent with an honest quality report.

---

## Architecture Pipeline

```mermaid
flowchart LR
    A[Brief + Unseen Docs Folder] --> B[Stage 1: Intake Interviewer\n<=5 Qs + Optional Human Checkpoint]
    B --> C[Stage 2: Groundability Guard\n3-State Audit + Page/Chunk Refs]
    C --> D[Stage 3: Initial Agent Definition\nStrict Tool Minimization + Contract]
    C --> E[Stage 4: Auto Eval Generator\n>=20 Cases + Provenance + Traps]
    D --> F[Stage 5: Bias-Defended Judge\n6 Independent Metrics]
    E --> F
    F --> G[Stage 6: Critic-Optimizer Loop\n<=3 Targeted Fixes + Reversion Guard]
    G -->|Loop <=3x| F
    G --> H[Stage 7: Reproducible Run Bundle\nManifest + Scorecards + Honest REPORT.md]
    G --> I[Stage 8: Generic Chat Product\nCLI / FastAPI / Streamlit UI]
```

---

## Installation (Windows & Linux)

### Windows (PowerShell)
```powershell
cd D:\Downloads\ForgeAI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Or for exact pinned reproducibility:
pip install -r requirements-lock.txt
```

### Linux / macOS (Bash)
```bash
cd /path/to/ForgeAI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Or for exact pinned reproducibility:
pip install -r requirements-lock.txt
```

---

## Environment Variables & Model Providers

Copy `.env.example` to `.env` (`.env` is gitignored — **never commit API keys**):

| Variable | Description | Example |
| :--- | :--- | :--- |
| `FORGEAI_PROVIDER` | Execution provider: `local`, `ollama`, or `openai` | `local` |
| `FORGEAI_BASE_URL` | OpenAI-compatible base URL (`openai` mode) | `https://api.groq.com/openai/v1` |
| `FORGEAI_MODEL` | Cloud model identifier (`openai` mode) | `llama-3.1-8b-instant` or `gemini-flash-latest` |
| `FORGEAI_API_KEY` | Primary API key (also falls back to `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`) | *(set locally in `.env`)* |
| `FORGEAI_OLLAMA_BASE_URL` | Local Ollama OpenAI-compatible URL (`ollama` mode) | `http://localhost:11434/v1` |
| `FORGEAI_OLLAMA_MODEL` | Installed Ollama model tag (`ollama` mode) | `qwen2.5:3b` |

### Provider Health Check
```powershell
python -m src.cli health --provider local
python -m src.cli health --provider ollama --model qwen2.5:3b
python -m src.cli health --provider openai --model gemini-flash-latest
```

---

## Running ForgeAI

### 1. Unattended Pipeline Run (Live Review Command)
```powershell
# Standard mandatory Critic-Optimizer flow (Prompt Tournament OFF by default):
python -m src.cli run `
  --brief "Your unseen one-paragraph brief here..." `
  --docs path/to/unseen_docs `
  --out runs/review_run `
  --preserve-runs `
  --provider local

# With a live OpenAI-compatible model (Groq / Gemini / OpenRouter):
python -m src.cli run `
  --brief "Your unseen one-paragraph brief here..." `
  --docs path/to/unseen_docs `
  --out runs/review_live `
  --preserve-runs `
  --provider openai `
  --max-tokens 25000

# With interactive Intake Interview (<=5 Qs) + Human Checkpoint + optional Prompt Tournament:
python -m src.cli run `
  --brief-file demos/demo1/brief.txt `
  --docs demos/demo1/docs `
  --out runs/interactive_demo1 `
  --preserve-runs `
  --interactive --human-checkpoint --tournament
```

### 2. Runnable Chat Interfaces & Regression Mode
```powershell
# Interactive CLI Chat Runner (loads ANY agent_definition.json)
python -m src.cli chat --definition demos/demo1/agent_definition.json --docs demos/demo1/docs
python -m src.cli chat --definition demos/demo2/agent_definition.json --docs demos/demo2/docs

# FastAPI REST Server (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn src.runner:app --host 127.0.0.1 --port 8000

# Streamlit Web UI (http://localhost:8501)
streamlit run streamlit_app.py

# Regression Mode (rerun old evals after documents change)
python -m src.cli regress `
  --eval-set demos/demo1/eval_set.yaml `
  --baseline demos/demo1/scorecard_iter0.yaml `
  --definition demos/demo1/agent_definition.json `
  --docs demos/demo1/docs `
  --out runs/regression_report.md
```

### 3. Automated Tests (39 Unit, Integration & Adversarial Stress Tests)
```powershell
pytest -v
```

---

## Committed End-to-End Demonstrations (Deterministic Mode)

Both committed primary demos execute the **standard mandatory Critic–Optimizer loop** (`enable_tournament=False`) with `0` fabricated LLM tokens and full SHA-256 document manifests:

| Demo | Corpus | Selected Tools | Iter 0 -> Retained Final | Human Baseline | Honest Remaining Failures |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Demo 1 — HR Policy Assistant** (`demos/demo1/`) | 3 HR Policy PDFs | `[]` *(no `weather_api` / `csv_lookup` / `date_tool`)* | **83.3% -> 95.8%** (+12.5% in Iter 1) | 66.7% | 1 ambiguous case (`Q18`) |
| **Demo 2 — Ship Spares Procurement** (`demos/demo2/`) | `spares_catalogue.csv` + 2 PDFs | `['csv_lookup', 'calculator']` *(no `weather_api`)* | **91.7% -> 95.8%** (+4.2% in Iter 1; Iter 3 regression reverted) | — | 1 false-refusal trap fact detail (`Q15`) |
| **3rd Unseen Corpus — Bunker Fuel & PSC** (`demos/stress_corpus/`) | 2 Maritime Compliance Docs | `[]` | Verified in pytest (`test_17`) + live-model check | — | See `demos/stress_corpus/` |

Every run directory records: `run_config.json`, `document_manifest.json` (SHA-256 hashes), `brief.txt`, `requirements.json`, `groundability_report.json`, `agent_definition.json`, `eval_set.yaml`, `scorecard_iter*.yaml`, `iteration_logs.md`, and `REPORT.md`.

---

## Honest Technical Limitations
- **Lexical retrieval ceiling:** Pure-Python Hybrid BM25 + TF-IDF avoids heavy vector databases and works offline with zero dependencies, but under-specified queries without overlapping policy vocabulary can miss semantically paraphrased sections.
- **Deterministic vs. live small-model variance:** Deterministic local mode guarantees reproducible CI and orchestration verification (`0` LLM tokens), while live small open models can still drop occasional JSON fields or nuance (mitigated via `extract_json`, untrusted-doc delimiters, and non-overridable deterministic grounding/citation/refusal scoring).
- **Local Ollama hardware trade-off:** Running a 3B+ model locally on CPU-only laptops with limited free RAM is substantially slower than cloud OpenAI-compatible inference (Groq / Gemini).
