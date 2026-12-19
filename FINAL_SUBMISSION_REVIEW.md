# ForgeAI — Final Submission Review (OceanAI Jr. GenAI Engineer Assignment)

**Repository:** `Aksh110105/ForgeAI-Agent-Factory`  
**Validation Date (UTC):** 2026-12-19  
**Live Generative Model Verified:** `gemini-3.1-flash-lite` via OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai`)  
**Automated Test Suite:** `42/42` pytest tests passing (including pre-flight cumulative run budget, fallback usage labeling, and strict `prompt_defect` vs `retrieval_miss` separation)  
**Security Audit:** `0` secrets in tracked files or Git history; `.env` and `.cache/` strictly gitignored; no large binaries (>500 KB).

---

## 1. Assignment Requirement Mapping

| # | Mandatory OceanAI Requirement | Implementation Module(s) | Deterministic Verified | Live-Model Verified (`gemini-3.1-flash-lite`) | Evidence Path |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 1 | **Intake Interviewer** (≤5 Qs, Pydantic schema, CLI + unattended) | `src/intake_agent.py`, `src/schemas.py` | Yes | Yes | `demos/demo1/live_runs/run_20261219_194308/requirements.json` |
| 2 | **Groundability Guard** (flag/block unsupported requests before generation) | `src/groundability.py` | Yes | Yes | `demos/demo2/live_runs/run_20261219_194439/groundability_report.json` |
| 3 | **Agent Generator & Strict Tool Minimization** | `src/agent_generator.py`, `src/tools/registry.py` | Yes | Yes | `initial_agent_definition.json` & `agent_definition.json` in all runs |
| 4 | **Eval Generator** (≥20 auto-generated cases + committed prompts) | `src/eval_generator.py`, `prompts/eval_generation.md` | Yes | Yes | `eval_set.yaml` (`23–24` cases in demos; `20` in unseen/adversarial) |
| 5 | **Bias-Defended Judge** (6 independent metrics, anti-bias defenses) | `src/judge.py` | Yes | Yes | `scorecard_iter*.yaml`, `tests/test_judge.py` |
| 6 | **Critic–Optimizer Loop** (≤3 targeted fixes, logged, reversion-safe) | `src/critic.py`, `src/factory.py` | Yes | Yes | `iteration_logs.md` in all deterministic & live runs |
| 7 | **Honest Reporting** (explicit numerators/denominators, remaining failures) | `src/reporter.py` | Yes | Yes | `REPORT.md` in every run directory |
| 8 | **Runnable Generic Product** (CLI, FastAPI, Streamlit UI) | `src/runner.py`, `src/cli.py`, `streamlit_app.py` | Yes | Ready (configurable) | FastAPI `:8000/health` (`200 OK`), Streamlit `:8501/_stcore/health` (`200 OK`) |
| 9 | **Two Full Demonstrations + Unseen Corpus Evidence** | `demos/demo1/`, `demos/demo2/`, `demos/stress_corpus/` | Yes | Yes | Separate deterministic & timestamped live run folders |

**Optional Stretch Goals Implemented & Verified:** Prompt Tournament (OFF by default, `--tournament`), Token & Latency Budget Enforcement (`BudgetConfig` + early stop), Human Checkpoint (`--interactive --human-checkpoint`), Factory vs. Human Baseline (`95.8%` vs `66.7%` on Demo 1), Regression Mode (`src/regression.py` + `cli.py regress`), and Streamlit Web UI (`streamlit_app.py`).

---

## 2. Verified Implementation Evidence

- **Phase 1 Live Connectivity Diagnosis:** Listing 75 models on `https://generativelanguage.googleapis.com/v1beta/openai/models` (`HTTP 200`) explained earlier timeouts on `gemini-flash-latest` (heavier thinking latency) and `503` on `gemma-4-26b-a4b-it`, and identified `gemini-3.1-flash-lite` as fast and reliable:
  - Minimal live JSON completion passed in **1.05s** (`parsed={'ok': True}`) with exact server usage metadata (`prompt_tokens=15`, `completion_tokens=9`, `total_tokens=24`).
  - Bounded exponential retry/backoff (`max_retries=2`) on transient `429`/`503`/timeout verified via mocked unit test (`test_llm_client_retries_transient_503_and_records_real_usage`).
- **Evaluation Integrity Audit (Phase 3):**
  - Every percentage in `REPORT.md` includes an explicit `(numerator/denominator)` ratio.
  - Every test case is logged individually inside `scorecard_iter*.yaml`.
  - Groundedness, Factual Correctness, Citation Validity, Refusal Accuracy, Schema Compliance, and Pass Rate are computed and reported independently.
  - Golden `eval_set` is passed as an immutable `tuple` of deep-copied `TestCase` objects into `run_critic_optimizer()` so the optimizer cannot alter evaluation cases.
  - Fabricated document names (in `sources`, `citations`, or inline `.pdf`/`.csv` mentions) fail `citation_valid` and are classified as `hallucination`.
  - Reverted patches are explicitly logged (`decision=reverted`) and final retained metrics always correspond to the retained `agent_definition.json`.

---

## 3. Deterministic Test Results

### Pytest Suite (`42/42` Passed)
- `tests/test_tools.py` (`9` tests): safe AST calculator, injection blocking, CSV lookup, date tool, strict tool exclusion (`HR -> []`, `Procurement -> ['csv_lookup', 'calculator']`, `weather_api` & `date_tool` gated).
- `tests/test_requirements.py` (`4` tests): ≤5 intake questions, human checkpoint edit flow, 3-state groundability with page/chunk refs & preserved `original_must_answer`, ungrounded brief blocking.
- `tests/test_eval_generation.py` (`2` tests): ≥20 cases spanning all 6 categories (`answerable`, `multi_doc`, `ambiguous`, `false_refusal_trap`, `out_of_scope`, `tool_use`) with `provenance`.
- `tests/test_judge.py` (`7` tests): deterministic scoring, fabricated-citation penalty, Critic–Optimizer non-repeating surgical fixes, honest `0`-token deterministic telemetry + budget early stop, transient `503`/timeout retry + real usage capture, pre-flight remaining-budget blocking + `estimated_fallback` usage labeling, and strict separation of `prompt_defect` (prompt-only) vs `retrieval_miss` (retrieval parameter changes).
- `tests/test_runner_and_e2e.py` (`4` tests): generic loading of Demo 1 & Demo 2, FastAPI `/reload` + `/chat`, unattended unseen-brief E2E run, Regression Mode detecting broken facts on edited docs.
- `tests/test_stress_scenarios.py` (`17` tests): all 16 adversarial scenarios (malformed PDF, empty folder, duplicate SHA-256 docs, conflicting policies, differing effective dates, absent answers, ambiguous terse queries, false-refusal traps, missing CSV values, duplicate CSV IDs, calculator injection, mocked weather timeout, markdown/incomplete LLM JSON, fabricated citations, prompt injection inside uploaded docs) + reproducible 3rd corpus E2E test.

### Deterministic Demo Runs (`0` LLM Tokens — No Fabricated Token Counts)
| Corpus | Tools | Iter 0 | Final Retained | Groundedness | Correctness | Citation Valid | Refusal Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Demo 1 — HR Policy** (`demos/demo1/`) | `[]` | 83.3% (20/24) | **95.8% (23/24)** (Iter 1) | 94.7% (18/19) | 94.7% (18/19) | 100.0% (24/24) | 100.0% (5/5) |
| **Demo 1 — Human Baseline** | `[]` | — | **66.7% (16/24)** | 79.0% (15/19) | 73.7% (14/19) | 100.0% (24/24) | 40.0% (2/5) |
| **Demo 2 — Ship Procurement** (`demos/demo2/`) | `['csv_lookup', 'calculator']` | 91.7% (22/24) | **95.8% (23/24)** (Iter 1) | 100.0% (19/19) | 94.7% (18/19) | 100.0% (24/24) | 100.0% (5/5) |
| **3rd Unseen — Bunker Fuel & PSC** (`demos/stress_corpus/runs/deterministic_bunker_psc/`) | `[]` | 90.0% (18/20) | **100.0% (20/20)** (Iter 1) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (20/20) | 100.0% (5/5) |
| **Adversarial Conflicting Policies (2024 vs 2026)** (`demos/stress_corpus/runs/deterministic_conflicting_policies/`) | `[]` | 85.0% (17/20) | **95.0% (19/20)** (Iter 1) | 93.3% (14/15) | 93.3% (14/15) | 100.0% (20/20) | 100.0% (5/5) |

---

## 4. Live-Model Test Results (`gemini-3.1-flash-lite`)

All three live runs executed end-to-end against `https://generativelanguage.googleapis.com/v1beta/openai` (`provider=openai`, `model=gemini-3.1-flash-lite`) and saved full immutable bundles (`run_config.json`, `document_manifest.json`, `initial_agent_definition.json`, `agent_definition.json`, `eval_set.yaml`, `scorecard_iter*.yaml`, `iteration_logs.md`, `REPORT.md`) in timestamped directories:

| Live Run Directory | Tools | Iter 0 -> Final Retained | Groundedness | Correctness | Citation Valid | Refusal Acc | Real Tokens (Prompt / Compl.) | Calls / Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Demo 1 HR** (`demos/demo1/live_runs/run_20261219_194308/`) | `[]` | **69.6% (16/23) -> 87.0% (20/23)** (+17.4%, Iter 3) | 100.0% (18/18) | 83.3% (15/18) | 100.0% (23/23) | 100.0% (5/5) | **49,289** (`37,616` / `11,673`) | `53` calls / `206.3s` |
| **Demo 2 Procurement** (`demos/demo2/live_runs/run_20261219_194439/`) | `['csv_lookup', 'calculator']` | **87.0% (20/23) -> 95.7% (22/23)** (+8.7%, Iter 2; Iter 3 reverted) | 94.4% (17/18) | 94.4% (17/18) | 100.0% (23/23) | 100.0% (5/5) | **44,662** (`38,504` / `6,158`) | `42` calls / `225.2s` |
| **Conflicting Policies (2024 vs 2026)** (`demos/stress_corpus/runs/live_conflicting_20261219_194848/`) | `[]` | **45.0% (9/20) -> 95.0% (19/20)** (+50.0%, Iter 1; Iter 2 reverted) | 93.3% (14/15) | 93.3% (14/15) | 100.0% (20/20) | 100.0% (5/5) | **41,798** (`31,154` / `10,644`) | `46` calls / `110.8s` |

---

## 5. Side-by-Side Demo Comparisons (Deterministic vs. Live Model)

> **Denominator Clarification:** Deterministic runs and live runs each auto-generate their own evaluation sets from the corpus. Deterministic Demo 1 & Demo 2 have **`N = 24`** (`19` answerable + `5` out-of-scope), whereas Live Demo 1 & Demo 2 have **`N = 23`** (`18` answerable + `5` out-of-scope). All percentages are paired with their explicit `(numerator/denominator)`.

- **Demo 1 — HR Policy Assistant:**
  - *Deterministic (`N=24`):* `83.3% (20/24) -> 95.8% (23/24)`; remaining failure: `Q18` (ambiguous query missing `Leave_Policy_2026.pdf`). Outperformed hand-written Human Baseline (`66.7%`, `16/24`).
  - *Live (`gemini-3.1-flash-lite`, `N=23`, `--max-tokens 60000`):* `69.6% (16/23) -> 87.0% (20/23)` across 3 retained iterations; remaining failures: `Q12` & `Q14` (multi-doc answers paraphrased `"carried-over"` without the exact token) and `Q18` (ambiguous query omitted `"28 working days"`).
  - *Takeaway:* Live synthesis surfaced realistic paraphrasing & multi-doc recall gaps that deterministic mode masked, and the Critic–Optimizer recovered `+17.4%` (`+4/23`: `16/23 -> 20/23`) without modifying the golden eval set.
- **Demo 2 — Ship Spares Procurement Assistant:**
  - *Deterministic (`N=24`):* `91.7% (22/24) -> 95.8% (23/24)`; Iter 3 regression (`87.5%`, `21/24`) cleanly reverted; remaining failure: `Q15` (missed `'nordic'`).
  - *Live (`gemini-3.1-flash-lite`, `N=23`, `--max-tokens 60000`):* `87.0% (20/23) -> 95.7% (22/23)` across Iter 1 & 2; Iter 3 (`min_score_threshold 0.14->0.08`, `top_k 5->8`) regressed to `87.0% (20/23)` and was cleanly reverted. Remaining failure: `Q14` (`multi_doc`, `wrong_refusal`) caused by an insightful real pipeline interaction: the live intake LLM named a topic `"Part availability and lead times from the spares catalogue"`, which Stage 2 flagged `unsupported` because the CSV column is `stock_qty` (not `"availability"`), moving it to `must_refuse`.

---

## 6. Unseen-Corpus & Adversarial Results
- **3rd Independent Unseen Corpus (`demos/stress_corpus/docs/` — Bunker Fuel Compliance & PSC Readiness):** Deterministic run improved `90.0% (18/20) -> 100.0% (20/20)` with `tools=[]` and full audit caveat. Verified independently in `test_17`.
- **Adversarial Conflicting/Outdated Policy Corpus (`demos/stress_corpus/conflicting_docs/` — 2024 Superseded vs. 2026 Current):**
  - *Deterministic:* `85.0% (17/20) -> 95.0% (19/20)` (flags effective-date differences across docs).
  - *Live (`gemini-3.1-flash-lite`):* **`45.0% (9/20) -> 95.0% (19/20)`** (`+50.0%` jump in Iter 1 after the live Critic diagnosed insufficient retrieval breadth `top_k 3->5` & `keyword_boost 0.3->0.6` when resolving 2024 vs 2026 rules; 1 remaining ambiguous failure `Q11` cited `Travel_Policy_2026_Current.md` when the question expected `Travel_Policy_2024_Old.md`).

---

## 7. Tool-Selection Evidence
- **HR Policy Assistant (Deterministic & Live):** `tools = []` (no `weather_api`, `csv_lookup`, `calculator`, or `date_tool`).
- **Ship Spares Procurement Assistant (Deterministic & Live):** `tools = ['csv_lookup', 'calculator']` (no `weather_api` or `date_tool`).
- **Bunker Fuel & Conflicting Travel Corpora:** `tools = []`.
- **Automated Proofs:** `tests/test_tools.py` explicitly verifies `weather_api` and `date_tool` are excluded unless requested and attached when genuinely needed.

---

## 8. Critic–Optimizer History Highlights
- **Live Demo 1 HR (`N=23`):** Iter 1 (`prompt_defect`, `+13.0%` [`+3/23`], **retained**) -> Iter 2 (`prompt_defect`, live LLM critic bumped `top_k 4->8`, Groundedness `94.4% [17/18] -> 100.0% [18/18]`, **retained**) -> Iter 3 (`prompt_defect`, `chunk_size 420->320`, `+4.3%` [`+1/23`], **retained**).
- **Live Demo 2 Procurement (`N=23`):** Iter 1 (`prompt_defect`, `+4.3%` [`+1/23`], **retained**) -> Iter 2 (`prompt_defect`, `+4.3%` [`+1/23`], **retained**) -> Iter 3 (`wrong_refusal`, live LLM critic relaxed threshold, regressed `-8.7%` [`-2/23`], **reverted**).
- **Live Conflicting Policies (`N=20`):** Iter 1 (`prompt_defect`, live LLM critic tuned `top_k 3->5` & `keyword_boost 0.3->0.6`, **`+50.0%`** [`+10/20`], **retained**) -> Iter 2 (`retrieval_miss`, `+0.0%` [`0/20`], **reverted**).
- **Classification Audit Fix (Post-Live Runs, Historical Artifacts Preserved):** Auditing the live logs revealed that retrieval parameter updates (`top_k`, `chunk_size`) were previously bundled inside `prompt_defect` patches. `src/critic.py` has been updated (and unit-tested in `test_critic_distinguishes_prompt_defect_from_retrieval_parameter_changes`) so `prompt_defect` patches strictly modify `system_prompt` while any `retrieval_config` adjustment is explicitly classified as `retrieval_miss`. All earlier `run_20261219_*` logs are preserved verbatim for auditability.
- **Cumulative Budget Policy (`25,000` Default vs. `60,000` Full-Demo Override):** `BudgetConfig.max_tokens = 25,000` is retained as the economical cumulative run-wide default with pre-flight enforcement blocking new requests when remaining tokens are insufficient; complete 3-iteration live runs (`41,798–49,289` measured tokens) use `--max-tokens 60000 --max-seconds 240`.

---

## 9. Known Limitations & Unverified Items
| Item | Status | Honest Explanation |
| :--- | :---: | :--- |
| **Live Ollama local execution** | **Not Verified Locally** | Host is CPU-only (`i5-1335U`, Intel Iris Xe, ~2.2 GB free RAM) and Ollama is not installed. Code + `health_check()` are implemented and unit-validated, not live-executed against an Ollama daemon. |
| **Docker container build & startup** | **Not Verified Locally** | `Dockerfile` is present and reviewed, but Docker Desktop is not installed on this Windows machine. |
| **GitHub Actions CI remote execution** | **Not Yet Triggered Remotely** | `.github/workflows/ci.yml` mirrors the exact local `pytest -v` + Pydantic manifest validation commands (which pass locally), but has not run on GitHub runners yet because the repo has not been pushed. |
| **Lexical groundability vocabulary gap** | **Observed Defect (Documented)** | In Live Demo 2, lexical Groundability Guard flagged `"Part availability..."` as unsupported because the CSV column is `stock_qty` (causing 1 false refusal on `Q14`). Adding synonym expansion or lightweight semantic embeddings would eliminate this class of false negative. |
| **Token budget default vs. full 3-iter live runs** | **Observed Calibration** | Full 23-case, 3-iteration live runs used `41k–49k` tokens (`--max-tokens 60000`), whereas default `BudgetConfig.max_tokens` is `25,000` (which will intentionally trigger budget early-stopping around Iter 1–2 on 20+ cases unless overridden). |
| **API key hygiene** | **Action Needed** | Your Gemini API key is stored ONLY in gitignored `.env` (verified `0` hits in Git history), but because it was pasted into chat earlier, rotate it before final submission. |

---

## 10. Final Submission Readiness Assessment

**Verdict:** **READY FOR SUBMISSION** to the OceanAI Jr. GenAI Engineer recruitment assignment once you:
1. Approve committing the Phase 1–6 validation fixes, live run artifacts, and `FINAL_SUBMISSION_REVIEW.md` locally.
2. Rotate the Gemini key that was pasted into chat (and keep `.env` strictly local).
3. Provide your private GitHub repository URL when ready to push (which will also trigger GitHub Actions CI remotely).

*No production readiness is claimed beyond recruitment assignment & live unattended review scope.*
