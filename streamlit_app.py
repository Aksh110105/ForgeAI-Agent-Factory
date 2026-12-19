"""ForgeAI Streamlit Web UI — Model/Budget Panel, Document Audit, Execution Summary,
10-Section Results, Generic Chat Runner, and Regression Mode.

Launch with: streamlit run streamlit_app.py
"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from src.factory import FactoryRunResult, run_factory
from src.groundability import check_groundability
from src.intake_agent import run_intake
from src.llm_client import CLOUD_PRESETS, PROVIDER_DEFAULTS, LLMClient
from src.regression import run_regression
from src.reporter import _scorecard_counts, render_regression_report_md
from src.retriever import SUPPORTED_EXTENSIONS, load_documents_with_manifest
from src.runner import AgentRunnerSession
from src.schemas import BudgetConfig
from src.tools.registry import TOOL_REGISTRY

st.set_page_config(page_title="ForgeAI — The Agent That Builds Agents", page_icon="🛠️", layout="wide")

# Subtle CSS to prevent sidebar label truncation while preserving the existing dark theme
st.markdown(
    """
    <style>
    section[data-testid="stSidebar"] { min-width: 310px; }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown {
        white-space: normal !important;
        overflow-wrap: anywhere !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛠️ ForgeAI — Autonomous Agent Factory")
st.caption(
    "Brief + Documents -> Intake -> Groundability Guard -> Agent Definition -> "
    "Auto-Evals (>=20) -> Bias-Defended Judge -> Critic-Optimizer (<=3) -> Runnable Agent"
)


def _zip_directory(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(folder.rglob("*")):
            if file_path.is_file() and ".cache" not in file_path.parts:
                zf.write(file_path, arcname=str(file_path.relative_to(folder)))
    return buf.getvalue()


def _inspect_uploads(uploaded_files: List[Any]) -> Dict[str, Any]:
    """Audit uploaded files before execution (invalid, empty, duplicate SHA-256, ready)."""
    invalid: List[str] = []
    empty: List[str] = []
    duplicates: List[str] = []
    valid: List[str] = []
    seen_hashes: Dict[str, str] = {}

    for uf in uploaded_files:
        name = uf.name
        ext = Path(name).suffix.lower()
        data = uf.getvalue()
        if ext not in SUPPORTED_EXTENSIONS:
            invalid.append(name)
            continue
        if len(data) == 0 or (ext in {".txt", ".md", ".csv", ".json"} and not data.strip()):
            empty.append(name)
            continue
        sha = hashlib.sha256(data).hexdigest()
        if sha in seen_hashes:
            duplicates.append(f"{name} (dup of {seen_hashes[sha]})")
            continue
        seen_hashes[sha] = name
        valid.append(name)

    return {
        "total": len(uploaded_files),
        "valid": valid,
        "invalid": invalid,
        "empty": empty,
        "duplicates": duplicates,
        "ready": len(valid) > 0 and len(invalid) == 0,
    }


def _inspect_folder(folder_path: str) -> Dict[str, Any]:
    """Audit a local document folder before execution."""
    p = Path(folder_path)
    if not p.exists() or not p.is_dir():
        return {
            "exists": False,
            "total": 0,
            "valid": [],
            "invalid": [],
            "empty": [],
            "duplicates": [],
            "parse_errors": [],
            "ready": False,
        }
    all_files = [f for f in sorted(p.rglob("*")) if f.is_file()]
    invalid = [f.name for f in all_files if f.suffix.lower() not in SUPPORTED_EXTENSIONS]
    _, manifest = load_documents_with_manifest(p)
    valid = [e.filename for e in manifest.entries if e.status == "loaded"]
    empty = [e.filename for e in manifest.entries if e.status == "empty_skipped"]
    duplicates = [e.filename for e in manifest.entries if e.status == "duplicate_skipped"]
    parse_errors = [e.filename for e in manifest.entries if e.status == "parse_error"]
    return {
        "exists": True,
        "total": len(all_files),
        "valid": valid,
        "invalid": invalid,
        "empty": empty,
        "duplicates": duplicates,
        "parse_errors": parse_errors,
        "ready": len(valid) > 0,
    }


# ==============================================================================
# A & B. MODEL & BUDGET CONFIGURATION PANEL (SIDEBAR)
# ==============================================================================
with st.sidebar:
    st.header("Model Configuration")

    provider = st.selectbox(
        "Execution Provider",
        options=["local", "ollama", "openai"],
        format_func=lambda p: {
            "local": "Deterministic Local (Offline)",
            "ollama": "Ollama (Local Open Model)",
            "openai": "Cloud OpenAI-Compatible API",
        }[p],
        index=0,
    )

    model: str | None = None
    base_url: str | None = None
    provider_display = PROVIDER_DEFAULTS[provider]["label"]

    if provider == "local":
        selected_model_display = "none (deterministic)"
        endpoint_display = "local-in-process"
    elif provider == "ollama":
        base_url = st.text_input(
            "Ollama Base URL",
            value=PROVIDER_DEFAULTS["ollama"]["base_url"],
            key="ollama_base_url",
        )
        model = st.text_input(
            "Ollama Model Tag",
            value=PROVIDER_DEFAULTS["ollama"]["model"],
            help="Installed Ollama model tag (e.g., qwen2.5:3b or llama3.2:3b).",
            key="ollama_model",
        )
        selected_model_display = model or "(unset)"
        endpoint_display = base_url or "(unset)"
    else:
        preset_name = st.selectbox(
            "Cloud Provider Preset",
            options=list(CLOUD_PRESETS.keys()),
            index=1,  # Gemini (OpenAI-compat) preset -> gemini-3.1-flash-lite
            key="cloud_preset",
        )
        preset_cfg = CLOUD_PRESETS[preset_name]
        base_url = st.text_input(
            "API Base URL",
            value=preset_cfg["base_url"],
            key=f"cloud_url_{preset_name}",
        )
        model = st.text_input(
            "Cloud Model ID",
            value=preset_cfg["model"],
            key=f"cloud_model_{preset_name}",
        )
        selected_model_display = model or "(unset)"
        endpoint_display = base_url or "(unset)"
        probe_client = LLMClient(provider="openai", model=model, base_url=base_url)
        if probe_client.has_api_key:
            st.caption("Credentials: API key detected in local `.env` / environment (hidden).")
        else:
            st.warning(
                f"API key missing. Set `{preset_cfg['env_var']}` or `FORGEAI_API_KEY` in local `.env`."
            )

    # Clear stale health result when provider/model/endpoint changes
    active_sig = (provider, selected_model_display, endpoint_display)
    if st.session_state.get("health_sig") != active_sig:
        st.session_state.pop("last_health", None)
        st.session_state["health_sig"] = active_sig

    # Dynamic live status summary
    hc_state = st.session_state.get("last_health")
    if provider == "local" and hc_state is None:
        conn_status = "Ready (Offline)"
        ep_status = "In-process (no network)"
        model_avail = "N/A — Deterministic engine"
    elif hc_state is not None:
        conn_status = "Connected" if hc_state.get("ok") else f"Failed ({hc_state.get('status', 'error')})"
        ep_status = "Reachable" if hc_state.get("status") not in {"unreachable", "invalid_config"} else "Unreachable"
        model_avail = (
            "Available"
            if hc_state.get("ok")
            else ("Not listed/installed" if hc_state.get("status") in {"model_not_found", "no_models_installed"} else "Unverified")
        )
    else:
        conn_status = "Not checked yet"
        ep_status = "Not probed"
        model_avail = "Click Health Check"

    st.markdown(
        f"**Provider:** {provider_display}  \n"
        f"**Model:** `{selected_model_display}`  \n"
        f"**Connection:** `{conn_status}`  \n"
        f"**Endpoint:** `{ep_status}`  \n"
        f"**Model Availability:** `{model_avail}`"
    )

    if st.button("Check Provider & Model Health", use_container_width=True):
        try:
            hc_client = LLMClient(provider=provider, model=model, base_url=base_url)
            st.session_state["last_health"] = hc_client.health_check()
            st.rerun()
        except Exception as exc:
            st.session_state["last_health"] = {
                "ok": False,
                "status": "error",
                "message": str(exc),
                "endpoint": endpoint_display,
            }
            st.rerun()

    if hc_state is not None:
        if hc_state.get("ok"):
            st.success(hc_state.get("message", "Health check succeeded."))
        else:
            st.error(hc_state.get("message", "Health check failed."))

    st.divider()
    st.header("Budget Configuration")
    max_tokens = st.number_input(
        "Run Token Budget (cumulative)",
        min_value=1000,
        max_value=200000,
        value=25000,
        step=5000,
        help=(
            "Applies cumulatively across ALL pipeline stages and optimizer iterations for the entire run. "
            "25,000 is the economical default (triggers early stop on long runs); increase to 50,000–60,000 "
            "for complete 3-iteration live demonstrations (measured live runs used ~42k–49k tokens). "
            "Deterministic local mode always reports 0 LLM tokens."
        ),
    )
    max_seconds = st.number_input(
        "Max Latency Budget (seconds)",
        min_value=15,
        max_value=900,
        value=180,
        step=15,
        help="Cumulative wall-clock budget for the full run; increase to 240s for full 3-iteration live demos.",
    )
    max_iters = st.slider("Max Optimizer Iterations", 1, 3, 3)
    enable_tournament = st.checkbox(
        "Enable Optional Prompt Tournament",
        value=False,
        help="OFF by default so the mandatory Critic-Optimizer loop demonstrates targeted progression.",
    )
    use_llm_judge = st.checkbox(
        "Enable Secondary Bias-Defended LLM Judge",
        value=False,
        disabled=(provider == "local"),
    )


tab_factory, tab_chat, tab_regress = st.tabs(["🏭 Factory & Results", "💬 Chat Runner", "🧪 Regression Mode"])

# ==============================================================================
# C, D, E. DOCUMENT INPUT + EXECUTION SUMMARY + 10-SECTION RESULTS PANEL
# ==============================================================================
with tab_factory:
    st.subheader("1. Brief & Document Corpus")
    preset = st.selectbox(
        "Demo / Corpus Preset",
        [
            "Demo 1 — HR Policy Assistant",
            "Demo 2 — Ship Spares Procurement Assistant",
            "3rd Unseen Corpus — Bunker Fuel & PSC Compliance",
            "Adversarial Corpus — Conflicting Policies (2024 vs 2026)",
            "Custom Brief & Folder",
        ],
    )
    preset_map = {
        "Demo 1 — HR Policy Assistant": (
            "I need an assistant that answers HR policy questions for shore staff.",
            "demos/demo1/docs",
            "runs/ui_demo1",
        ),
        "Demo 2 — Ship Spares Procurement Assistant": (
            "Build an agent that helps query the ship spares catalogue and vendor data, including unit cost calculations and lead times.",
            "demos/demo2/docs",
            "runs/ui_demo2",
        ),
        "3rd Unseen Corpus — Bunker Fuel & PSC Compliance": (
            "Build an assistant that answers maritime bunker fuel compliance and Port State Control readiness questions for vessel officers.",
            "demos/stress_corpus/docs",
            "runs/ui_stress",
        ),
        "Adversarial Corpus — Conflicting Policies (2024 vs 2026)": (
            "Build a travel & overtime policy assistant for shore staff and superintendents that accurately handles superseded 2024 rules versus current 2026 effective policies.",
            "demos/stress_corpus/conflicting_docs",
            "runs/ui_conflicting",
        ),
        "Custom Brief & Folder": ("", "demos/demo1/docs", "runs/ui_custom"),
    }
    def_brief, def_docs, def_out = preset_map[preset]

    brief = st.text_area("One-paragraph Brief", value=def_brief, height=85)
    col_d1, col_d2 = st.columns([2, 1])
    with col_d1:
        docs_dir_input = st.text_input("Document Folder Path", value=def_docs)
    with col_d2:
        output_dir_input = st.text_input("Run Output Directory (non-overwriting)", value=def_out)

    uploaded_files = st.file_uploader(
        "Or upload documents (supported: .pdf, .txt, .md, .csv, .json)",
        accept_multiple_files=True,
    )

    # Pre-execution Document Input Status Panel
    if uploaded_files:
        doc_audit = _inspect_uploads(uploaded_files)
        source_mode = "Uploaded files"
    else:
        doc_audit = _inspect_folder(docs_dir_input)
        source_mode = f"Folder `{docs_dir_input}`"

    with st.container(border=True):
        st.markdown(f"**Document Corpus Pre-Check** ({source_mode})")
        dc1, dc2, dc3, dc4, dc5 = st.columns(5)
        dc1.metric("Documents Scanned", doc_audit["total"])
        dc2.metric("Valid & Ready", len(doc_audit["valid"]))
        dc3.metric("Invalid Types", len(doc_audit["invalid"]))
        dc4.metric("Empty Files", len(doc_audit["empty"]))
        dc5.metric("Duplicates Skipped", len(doc_audit["duplicates"]))
        st.caption(
            f"Supported file types: `{', '.join(sorted(SUPPORTED_EXTENSIONS))}`"
            + (f" | Invalid: `{', '.join(doc_audit['invalid'])}`" if doc_audit["invalid"] else "")
            + (f" | Empty: `{', '.join(doc_audit['empty'])}`" if doc_audit["empty"] else "")
            + (f" | Duplicates: `{', '.join(doc_audit['duplicates'])}`" if doc_audit["duplicates"] else "")
        )
        if doc_audit["ready"]:
            st.success(f"Corpus Ready to Process ({len(doc_audit['valid'])} readable document(s)).")
        elif not uploaded_files and not doc_audit.get("exists", True):
            st.error(f"Corpus Not Ready: folder `{docs_dir_input}` does not exist.")
        elif doc_audit["invalid"]:
            st.error(f"Corpus Not Ready: unsupported file type(s) detected ({', '.join(doc_audit['invalid'])}).")
        else:
            st.warning("Corpus Not Ready: no readable non-empty documents found.")

    def _resolve_docs_dir() -> str:
        if uploaded_files:
            tmp_dir = Path(tempfile.mkdtemp(prefix="forgeai_ui_docs_"))
            for uf in uploaded_files:
                if Path(uf.name).suffix.lower() in SUPPORTED_EXTENSIONS:
                    (tmp_dir / uf.name).write_bytes(uf.getvalue())
            return str(tmp_dir)
        return docs_dir_input

    can_run = doc_audit["ready"] and bool(brief.strip())
    b1, b2 = st.columns(2)
    with b1:
        preview_btn = st.button("Step 1: Preview Intake & Groundability", use_container_width=True, disabled=not can_run)
    with b2:
        run_btn = st.button("Step 2: Run Full ForgeAI Pipeline", type="primary", use_container_width=True, disabled=not can_run)

    if preview_btn:
        d_dir = _resolve_docs_dir()
        try:
            hc_client = LLMClient(provider=provider, model=model, base_url=base_url)
            valid_cfg, cfg_msg = hc_client.validate_config()
            if not valid_cfg:
                st.error(cfg_msg)
            else:
                req = run_intake(brief=brief, docs_dir=d_dir, llm=hc_client)
                guard = check_groundability(req, docs_dir=d_dir, llm=hc_client)
                st.session_state["draft_req"] = req.model_dump()
                st.session_state["draft_guard"] = guard.model_dump()
        except Exception as exc:
            st.error(f"Intake/Groundability preview failed: {exc}")

    if "draft_guard" in st.session_state:
        g = st.session_state["draft_guard"]
        st.markdown("#### Intake & Groundability Guard Preview")
        if g["recommended_action"] == "block":
            st.error("Groundability Guard BLOCKED: none of the requested topics are supported by the docs.")
        elif g["unsupported_topics"] or g.get("partially_supported_topics"):
            st.warning(
                f"Flagged topics — Unsupported: {g['unsupported_topics']} | "
                f"Partially supported: {g.get('partially_supported_topics', [])}"
            )
        else:
            st.success("All must-answer topics are supported by the document folder.")
        st.dataframe(
            [
                {
                    "Topic": td["topic"],
                    "Status": td["status"],
                    "Document": td.get("document") or "-",
                    "Page/Chunk Refs": ", ".join(td.get("page_or_chunk_refs", [])[:2]) or "-",
                    "Recommended Action": td.get("recommended_action", "-"),
                }
                for td in g.get("topic_details", [])
            ],
            use_container_width=True,
        )

    if run_btn:
        d_dir = _resolve_docs_dir()
        prog_bar = st.progress(0.0, text="Validating provider configuration...")
        completed_stages: List[str] = []

        def _on_progress(stage_label: str, pct: float) -> None:
            prog_bar.progress(min(1.0, max(0.0, pct)), text=stage_label)
            if stage_label != "Completed." and stage_label not in completed_stages:
                completed_stages.append(stage_label)

        try:
            res = run_factory(
                brief=brief,
                docs_dir=d_dir,
                output_dir=output_dir_input,
                provider=provider,
                model=model,
                base_url=base_url,
                enable_tournament=enable_tournament,
                use_llm_judge=use_llm_judge,
                preserve_previous_runs=True,
                budget=BudgetConfig(
                    max_tokens=int(max_tokens),
                    max_latency_seconds=float(max_seconds),
                    max_iterations=int(max_iters),
                ),
                progress_callback=_on_progress,
            )
            st.session_state["last_run_result"] = res
            st.session_state["last_run_docs"] = d_dir
            st.session_state["last_run_stages"] = completed_stages
        except Exception as exc:
            prog_bar.empty()
            st.error(f"Factory run stopped safely: {exc}")

    # ==========================================================================
    # D. COMPACT EXECUTION SUMMARY + E. RESULTS PANEL
    # ==========================================================================
    if "last_run_result" in st.session_state:
        res: FactoryRunResult = st.session_state["last_run_result"]
        init_sc = res.scorecards[0]
        final_sc = res.retained_scorecard
        fc = _scorecard_counts(final_sc)

        st.divider()
        st.subheader("2. Execution Summary")
        with st.container(border=True):
            es1, es2, es3, es4, es5 = st.columns(5)
            es1.metric("Pipeline Stage", "Completed", f"{len(st.session_state.get('last_run_stages', [])) or 7} stages")
            es2.metric("Elapsed Time", f"{res.budget_state.elapsed_seconds:.2f}s")
            es3.metric("LLM Calls", str(res.budget_state.llm_calls))
            tok_label = (
                "0 (deterministic)"
                if res.budget_state.execution_mode == "deterministic_local"
                else f"{res.budget_state.tokens_used:,}"
            )
            tok_delta = (
                "No external LLM"
                if res.budget_state.execution_mode == "deterministic_local"
                else f"source: {res.budget_state.usage_source}"
            )
            es4.metric("Actual Tokens", tok_label, tok_delta)
            es5.metric(
                "Final Retained Result",
                f"{final_sc.pass_rate:.1%} ({final_sc.passed_cases}/{final_sc.total_cases})",
                f"Retained Iter {final_sc.iteration} of {len(res.iteration_logs)} iters",
            )
            stages_done = st.session_state.get("last_run_stages") or [
                "Document Ingestion", "Intake", "Groundability Guard",
                "Agent Generation", "Eval Generation", "Judge & Critic-Optimizer", "Artifact Persistence",
            ]
            st.caption("Completed stages: " + " -> ".join(s.rstrip(".") for s in stages_done))
            if res.budget_state.stopped_early and res.budget_state.stop_reason:
                st.info(f"Early stopping: {res.budget_state.stop_reason}")

        st.subheader("3. Engineering Results & Audit Panel")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Pass Rate", f"{final_sc.pass_rate:.1%}", f"{final_sc.passed_cases}/{final_sc.total_cases} (Iter 0: {init_sc.pass_rate:.1%})")
        k2.metric("Groundedness", f"{final_sc.groundedness_rate:.1%}", f"{fc['grounded'][0]}/{fc['grounded'][1]}")
        k3.metric("Factual Correctness", f"{final_sc.correctness_rate:.1%}", f"{fc['correct'][0]}/{fc['correct'][1]}")
        k4.metric("Citation Validity", f"{final_sc.citation_validity_rate:.1%}", f"{fc['citation'][0]}/{fc['citation'][1]}")
        k5.metric("Refusal Accuracy", f"{final_sc.refusal_accuracy:.1%}", f"{fc['refusal'][0]}/{fc['refusal'][1]}")

        r_tabs = st.tabs([
            "1. Requirements",
            "2. Groundability",
            "3. Agent Def",
            "4. Tools",
            "5. Eval Coverage",
            "6. Individual Tests",
            "7. Iterations",
            "8. Scorecards",
            "9. Remaining Failures",
            "10. Usage & Export",
        ])

        with r_tabs[0]:
            st.json(res.requirements.model_dump())

        with r_tabs[1]:
            st.write(f"**Recommended Action:** `{res.groundability.recommended_action}`")
            st.dataframe(
                [
                    {
                        "Topic": td.topic,
                        "Status": td.status,
                        "Confidence": td.confidence,
                        "Document": td.document or "-",
                        "Page/Chunk Refs": ", ".join(td.page_or_chunk_refs[:2]) or "-",
                        "Recommended Action": td.recommended_action,
                    }
                    for td in res.groundability.topic_details
                ],
                use_container_width=True,
            )

        with r_tabs[2]:
            st.json(res.final_definition.model_dump())

        with r_tabs[3]:
            attached = set(res.final_definition.tools)
            st.dataframe(
                [
                    {
                        "Tool": name,
                        "Attached": "YES" if name in attached else "NO (Excluded)",
                        "Description": spec.description,
                    }
                    for name, spec in TOOL_REGISTRY.items()
                ],
                use_container_width=True,
            )

        with r_tabs[4]:
            cat_counts = Counter(tc.category for tc in res.eval_set)
            st.write(f"**Total Auto-Generated Cases:** {len(res.eval_set)}")
            st.dataframe(
                [{"Category": k, "Count": v} for k, v in sorted(cat_counts.items())],
                use_container_width=True,
            )

        with r_tabs[5]:
            st.caption(f"Showing all {len(final_sc.cases)} individual test results from Retained Iter {final_sc.iteration}:")
            st.dataframe(
                [
                    {
                        "ID": c.test_id,
                        "Category": c.category,
                        "Passed": "PASS" if c.passed else "FAIL",
                        "Grounded": c.grounded,
                        "Correct": c.correct,
                        "Citation Valid": c.citation_valid,
                        "Refusal OK": c.refusal_ok,
                        "Failure Type": c.failure_category or "-",
                        "Question": c.question,
                        "Reason": c.reason,
                    }
                    for c in final_sc.cases
                ],
                use_container_width=True,
            )

        with r_tabs[6]:
            if res.iteration_logs:
                st.dataframe(
                    [
                        {
                            "Iter": e.iteration,
                            "Category": e.target_category,
                            "Diagnosis": e.diagnosis,
                            "Change": e.change_description,
                            "Before": f"{e.score_before:.1%}",
                            "After": f"{e.score_after:.1%}",
                            "Delta": f"{e.delta:+.1%}",
                            "Decision": e.decision.upper(),
                        }
                        for e in res.iteration_logs
                    ],
                    use_container_width=True,
                )
            else:
                st.info("No Critic-Optimizer iterations were needed.")
            if res.tournament:
                st.markdown("#### Optional Prompt Tournament Results")
                st.dataframe(
                    [t.model_dump(exclude={"system_prompt"}) for t in res.tournament],
                    use_container_width=True,
                )

        with r_tabs[7]:
            st.dataframe(
                [
                    {
                        "Iter": sc.iteration,
                        "Pass Rate": f"{sc.pass_rate:.1%} ({sc.passed_cases}/{sc.total_cases})",
                        "Groundedness": f"{sc.groundedness_rate:.1%} ({_scorecard_counts(sc)['grounded'][0]}/{_scorecard_counts(sc)['grounded'][1]})",
                        "Correctness": f"{sc.correctness_rate:.1%} ({_scorecard_counts(sc)['correct'][0]}/{_scorecard_counts(sc)['correct'][1]})",
                        "Citation Valid": f"{sc.citation_validity_rate:.1%} ({_scorecard_counts(sc)['citation'][0]}/{_scorecard_counts(sc)['citation'][1]})",
                        "Refusal Acc": f"{sc.refusal_accuracy:.1%} ({_scorecard_counts(sc)['refusal'][0]}/{_scorecard_counts(sc)['refusal'][1]})",
                        "Failures": ", ".join(f"{k}:{v}" for k, v in sc.failure_breakdown.items()) or "none",
                    }
                    for sc in res.scorecards
                ],
                use_container_width=True,
            )

        with r_tabs[8]:
            rem = [c for c in final_sc.cases if not c.passed]
            if not rem:
                st.info("0 failing cases in this eval set (audit caveat: unseen adversarial cases may still fail).")
            else:
                st.warning(f"{len(rem)} of {final_sc.total_cases} cases still fail in Retained Iter {final_sc.iteration}:")
                st.dataframe(
                    [
                        {
                            "Test ID": c.test_id,
                            "Category": c.category,
                            "Failure Type": c.failure_category,
                            "Question": c.question,
                            "Root Cause": c.reason,
                        }
                        for c in rem
                    ],
                    use_container_width=True,
                )

        with r_tabs[9]:
            st.markdown("#### Token Usage, Latency & Run Config")
            st.json({
                "run_config": res.run_config.model_dump(),
                "budget_state": res.budget_state.model_dump(),
            })
            st.markdown("#### Document Manifest (SHA-256 Hashes)")
            st.dataframe([e.model_dump() for e in res.document_manifest.entries], use_container_width=True)
            if res.output_dir and res.output_dir.exists():
                st.markdown(f"#### Downloadable Artifacts (`{res.output_dir}`)")
                c_ex1, c_ex2, c_ex3 = st.columns(3)
                with c_ex1:
                    st.download_button(
                        "Download Complete Run Bundle (.zip)",
                        data=_zip_directory(res.output_dir),
                        file_name=f"{res.run_config.run_id}_forgeai_artifacts.zip",
                        mime="application/zip",
                        use_container_width=True,
                    )
                with c_ex2:
                    st.download_button(
                        "Download agent_definition.json",
                        data=json.dumps(res.final_definition.model_dump(), indent=2),
                        file_name="agent_definition.json",
                        mime="application/json",
                        use_container_width=True,
                    )
                with c_ex3:
                    report_text = (res.output_dir / "REPORT.md").read_text(encoding="utf-8")
                    st.download_button(
                        "Download REPORT.md",
                        data=report_text,
                        file_name="REPORT.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )
                with st.expander("Preview REPORT.md"):
                    st.markdown(report_text)

# ==============================================================================
# CHAT RUNNER PANEL
# ==============================================================================
with tab_chat:
    st.subheader("Generic Chat Runner (Loads Any Generated Agent Definition)")
    chat_presets = {
        "Demo 1 — Shore Staff HR Policy Assistant": ("demos/demo1/agent_definition.json", "demos/demo1/docs"),
        "Demo 2 — Ship Spares Procurement Assistant": ("demos/demo2/agent_definition.json", "demos/demo2/docs"),
        "Custom Definition Path": ("agent_definition.json", "demos/demo1/docs"),
    }
    if "last_run_result" in st.session_state and st.session_state["last_run_result"].output_dir:
        chat_presets["Latest UI Factory Run"] = (
            str(st.session_state["last_run_result"].output_dir / "agent_definition.json"),
            st.session_state.get("last_run_docs", "demos/demo1/docs"),
        )

    selected_agent = st.selectbox("Select Generated Agent", list(chat_presets.keys()))
    default_def_p, default_doc_p = chat_presets[selected_agent]

    c1, c2 = st.columns(2)
    with c1:
        def_path = st.text_input("Agent Definition JSON", value=default_def_p, key=f"def_{selected_agent}")
    with c2:
        chat_docs = st.text_input("Docs Folder for Agent", value=default_doc_p, key=f"doc_{selected_agent}")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    if st.button("Clear Conversation"):
        st.session_state["chat_history"] = []

    user_q = st.chat_input("Ask the loaded agent a question...")
    if user_q:
        try:
            session = AgentRunnerSession(def_path, chat_docs, provider=provider)
            resp = session.chat(user_q)
            st.session_state["chat_history"].append({"q": user_q, "resp": resp.model_dump()})
        except Exception as exc:
            st.error(f"Could not run agent: {exc}")

    for turn in st.session_state["chat_history"]:
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            r = turn["resp"]
            if r["refused"]:
                st.warning(f"**REFUSED:** {r['answer']}")
            else:
                st.write(r["answer"])
            if r["sources"]:
                st.caption(f"**Sources:** {', '.join(r['sources'])}")
            if r.get("citations"):
                st.caption(f"**Citations:** {' | '.join(r['citations'])}")
            if r["tool_calls"]:
                with st.expander("Tool Execution Trace"):
                    st.json(r["tool_calls"])

# ==============================================================================
# REGRESSION MODE PANEL
# ==============================================================================
with tab_regress:
    st.subheader("Regression Mode (Rerun Old Evals Against Updated Docs or Definitions)")
    rc1, rc2 = st.columns(2)
    with rc1:
        r_eval = st.text_input("Existing eval_set.yaml", value="demos/demo1/eval_set.yaml")
        r_base = st.text_input("Baseline Scorecard YAML", value="demos/demo1/scorecard_iter0.yaml")
    with rc2:
        r_def = st.text_input("Target agent_definition.json", value="demos/demo1/agent_definition.json")
        r_docs = st.text_input("Target / Updated Docs Folder", value="demos/demo1/docs")

    if st.button("Run Regression Comparison", type="primary"):
        try:
            reg = run_regression(r_eval, r_base, r_def, r_docs, provider=provider)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Baseline Pass Rate", f"{reg.baseline_pass_rate:.1%}")
            m2.metric("New Pass Rate", f"{reg.new_pass_rate:.1%}", f"{reg.delta:+.1%}")
            m3.metric("Regressed Cases", len(reg.regressed_cases))
            m4.metric("Newly Fixed Cases", len(reg.fixed_cases))

            if reg.regressed_cases:
                st.error("Regressions Detected:")
                st.dataframe([c.model_dump() for c in reg.regressed_cases], use_container_width=True)
            else:
                st.success("Zero regressions detected.")

            if reg.fixed_cases:
                st.info("Newly Fixed Cases:")
                st.dataframe([c.model_dump() for c in reg.fixed_cases], use_container_width=True)

            st.download_button(
                "Download regression_report.md",
                data=render_regression_report_md(reg),
                file_name="regression_report.md",
                mime="text/markdown",
            )
        except Exception as exc:
            st.error(f"Regression check failed: {exc}")
