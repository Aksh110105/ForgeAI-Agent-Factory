"""ForgeAI Streamlit Web UI — Model/Budget Panel, Factory, 10-Section Results, Chat Runner & Regression Mode.

Launch with: streamlit run streamlit_app.py
"""

from __future__ import annotations

import io
import json
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import streamlit as st

from src.factory import FactoryRunResult, run_factory
from src.groundability import check_groundability
from src.intake_agent import run_intake
from src.llm_client import CLOUD_PRESETS, PROVIDER_DEFAULTS, LLMClient
from src.regression import run_regression
from src.reporter import render_regression_report_md
from src.retriever import SUPPORTED_EXTENSIONS, load_documents_with_manifest
from src.runner import AgentRunnerSession
from src.schemas import BudgetConfig
from src.tools.registry import TOOL_REGISTRY

st.set_page_config(page_title="ForgeAI — The Agent That Builds Agents", page_icon="🛠️", layout="wide")
st.title("🛠️ ForgeAI — Autonomous Agent Factory")
st.caption(
    "One-paragraph brief + document folder -> Intake -> Groundability Guard -> "
    "Agent Definition -> Auto-Evals (>=20) -> Bias-Defended Judge -> Critic-Optimizer (<=3) -> Runnable Agent"
)


def _zip_directory(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(folder.rglob("*")):
            if file_path.is_file() and ".cache" not in file_path.parts:
                zf.write(file_path, arcname=str(file_path.relative_to(folder)))
    return buf.getvalue()


# ==============================================================================
# A. MODEL & BUDGET PANEL (SIDEBAR)
# ==============================================================================
with st.sidebar:
    st.header("Model & Budget Configuration")

    provider = st.selectbox(
        "Execution Provider",
        options=["local", "ollama", "openai"],
        format_func=lambda p: {
            "local": "Deterministic Local (No External LLM)",
            "ollama": "Ollama (Local Open Model)",
            "openai": "Cloud OpenAI-Compatible API",
        }[p],
        index=0,
    )

    model: str | None = None
    base_url: str | None = None

    if provider == "local":
        st.info("Mode: **Deterministic Offline Engine**\n\nModel: `none (deterministic)`\nExternal LLM calls: `0`")
    elif provider == "ollama":
        base_url = st.text_input(
            "Ollama Base URL",
            value=PROVIDER_DEFAULTS["ollama"]["base_url"],
            key="ollama_base_url",
        )
        model = st.text_input(
            "Ollama Model Tag",
            value=PROVIDER_DEFAULTS["ollama"]["model"],
            help="Use an installed Ollama tag such as qwen2.5:3b or llama3.2:3b",
            key="ollama_model",
        )
    else:
        preset_name = st.selectbox(
            "Cloud Provider Preset",
            options=list(CLOUD_PRESETS.keys()),
            index=1,  # Default to Gemini preset if configured, user can switch to Groq/OpenRouter/Custom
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
        probe_client = LLMClient(provider="openai", model=model, base_url=base_url)
        if probe_client.has_api_key:
            st.success("API Key: Configured in local environment / `.env` (hidden)")
        else:
            st.warning(
                f"API Key: Missing. Set `{preset_cfg['env_var']}` or `FORGEAI_API_KEY` in local `.env`."
            )

    # Model Health-Check Button
    if st.button("Check Provider & Model Health", use_container_width=True):
        try:
            hc_client = LLMClient(provider=provider, model=model, base_url=base_url)
            hc = hc_client.health_check()
            st.session_state["last_health"] = hc
        except Exception as exc:
            st.session_state["last_health"] = {
                "ok": False,
                "status": "error",
                "message": str(exc),
                "endpoint": base_url or "local",
            }

    if "last_health" in st.session_state:
        hc = st.session_state["last_health"]
        if hc.get("ok"):
            st.success(f"**{hc.get('status', 'ok').upper()}**: {hc.get('message')}")
        else:
            st.error(f"**{hc.get('status', 'error').upper()}**: {hc.get('message')}")

    st.divider()
    st.subheader("Optimizer & Budget Controls")
    max_iters = st.slider("Max Critic-Optimizer Iterations", 1, 3, 3)
    max_tokens = st.number_input(
        "Token Budget (live LLM runs)",
        min_value=1000,
        max_value=200000,
        value=25000,
        step=2500,
        help="Conservative default (25,000 tokens) calibrated for small open models.",
    )
    max_seconds = st.number_input("Max Latency Budget (seconds)", min_value=10, max_value=900, value=180, step=15)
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

    if "last_run_result" in st.session_state:
        lr: FactoryRunResult = st.session_state["last_run_result"]
        st.divider()
        st.subheader("Last Run Telemetry")
        st.caption(f"Execution mode: `{lr.run_config.execution_mode}`")
        if lr.budget_state.execution_mode == "deterministic_local":
            st.write(f"- LLM Tokens Used: `0` (deterministic)")
            st.write(f"- Deterministic Ops: `{lr.budget_state.deterministic_ops}`")
        else:
            st.write(f"- LLM Tokens Used: `{lr.budget_state.tokens_used:,}` / `{lr.run_config.budget.max_tokens:,}`")
            st.write(f"- Live Model Calls: `{lr.budget_state.llm_calls}`")
        st.write(f"- Elapsed Time: `{lr.budget_state.elapsed_seconds:.2f}s`")


tab_factory, tab_chat, tab_regress = st.tabs(["🏭 Factory & Results", "💬 Chat Runner", "🧪 Regression Mode"])

# ==============================================================================
# B & C. FACTORY PANEL + 10-SECTION RESULTS PANEL
# ==============================================================================
with tab_factory:
    st.subheader("1. Configure Brief & Document Corpus")
    preset = st.selectbox(
        "Demo / Corpus Preset",
        [
            "Demo 1 — HR Policy Assistant",
            "Demo 2 — Ship Spares Procurement Assistant",
            "3rd Unseen Corpus — Bunker Fuel & PSC Compliance",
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
        "Custom Brief & Folder": ("", "demos/demo1/docs", "runs/ui_custom"),
    }
    def_brief, def_docs, def_out = preset_map[preset]

    brief = st.text_area("One-paragraph Brief", value=def_brief, height=90)
    col_d1, col_d2 = st.columns([2, 1])
    with col_d1:
        docs_dir_input = st.text_input("Document Folder Path", value=def_docs)
    with col_d2:
        output_dir_input = st.text_input("Run Output Directory (non-overwriting)", value=def_out)

    uploaded_files = st.file_uploader(
        "Or upload documents (allowed: PDF, TXT, MD, CSV, JSON)",
        accept_multiple_files=True,
    )

    # Validate uploaded file extensions or folder existence
    invalid_uploads = [
        uf.name for uf in (uploaded_files or [])
        if Path(uf.name).suffix.lower() not in SUPPORTED_EXTENSIONS
    ]
    folder_valid = bool(uploaded_files) or (Path(docs_dir_input).exists() and Path(docs_dir_input).is_dir())

    if invalid_uploads:
        st.error(
            f"Unsupported file type(s): {', '.join(invalid_uploads)}. "
            f"Allowed types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    elif not folder_valid:
        st.error(f"Document folder does not exist: `{docs_dir_input}`")
    elif not uploaded_files:
        try:
            _, preview_manifest = load_documents_with_manifest(docs_dir_input)
            st.caption(
                f"Folder validated: `{preview_manifest.loaded_count}` readable document(s) "
                f"({preview_manifest.skipped_count} skipped)."
            )
        except Exception as exc:
            st.warning(f"Folder inspection warning: {exc}")

    def _resolve_docs_dir() -> str:
        if uploaded_files:
            tmp_dir = Path(tempfile.mkdtemp(prefix="forgeai_ui_docs_"))
            for uf in uploaded_files:
                if Path(uf.name).suffix.lower() in SUPPORTED_EXTENSIONS:
                    (tmp_dir / uf.name).write_bytes(uf.getvalue())
            return str(tmp_dir)
        return docs_dir_input

    b1, b2 = st.columns(2)
    with b1:
        preview_btn = st.button(
            "Step 1: Preview Intake & Groundability Guard",
            use_container_width=True,
            disabled=(not folder_valid or bool(invalid_uploads) or not brief.strip()),
        )
    with b2:
        run_btn = st.button(
            "Step 2: Run Full ForgeAI Pipeline",
            type="primary",
            use_container_width=True,
            disabled=(not folder_valid or bool(invalid_uploads) or not brief.strip()),
        )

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
            st.error(f"Intake/Groundability failed: {exc}")

    if "draft_guard" in st.session_state:
        st.markdown("#### Intake & Groundability Preview")
        g = st.session_state["draft_guard"]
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
                    "Action": td.get("recommended_action", "-"),
                }
                for td in g.get("topic_details", [])
            ],
            use_container_width=True,
        )

    if run_btn:
        d_dir = _resolve_docs_dir()
        prog_bar = st.progress(0.0, text="Validating provider configuration...")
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
                progress_callback=lambda msg, pct: prog_bar.progress(min(1.0, max(0.0, pct)), text=msg),
            )
            st.session_state["last_run_result"] = res
            st.session_state["last_run_docs"] = d_dir
            st.success(f"Run `{res.run_config.run_id}` completed! Artifacts saved to `{res.output_dir}`.")
        except Exception as exc:
            prog_bar.empty()
            st.error(f"Factory run stopped safely: {exc}")

    # --- 10-SECTION RESULTS PANEL ---
    if "last_run_result" in st.session_state:
        res: FactoryRunResult = st.session_state["last_run_result"]
        init_sc = res.scorecards[0]
        final_sc = res.retained_scorecard

        st.divider()
        st.subheader("2. Engineering Results & Audit Panel")

        # Top KPI strip
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            "Retained Pass Rate",
            f"{final_sc.pass_rate:.1%}",
            f"{final_sc.pass_rate - init_sc.pass_rate:+.1%} vs Iter 0",
        )
        k2.metric("Groundedness", f"{final_sc.groundedness_rate:.1%}")
        k3.metric("Factual Correctness", f"{final_sc.correctness_rate:.1%}")
        k4.metric("Citation Validity", f"{final_sc.citation_validity_rate:.1%}")
        k5.metric("Refusal Accuracy", f"{final_sc.refusal_accuracy:.1%}")

        r_tabs = st.tabs([
            "1. Requirements",
            "2. Groundability",
            "3. Agent Def",
            "4. Tools",
            "5. Eval Coverage",
            "6. Iterations",
            "7. Scorecards",
            "8. Remaining Failures",
            "9. Usage & Manifest",
            "10. Export",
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
            with st.expander("Inspect eval_set.yaml cases"):
                st.dataframe(
                    [
                        {
                            "ID": tc.id,
                            "Category": tc.category,
                            "Should Refuse": tc.should_refuse,
                            "Expected Sources": ", ".join(tc.expected_sources) or "-",
                            "Question": tc.question,
                        }
                        for tc in res.eval_set
                    ],
                    use_container_width=True,
                )

        with r_tabs[5]:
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

        with r_tabs[6]:
            st.dataframe(
                [
                    {
                        "Iteration": sc.iteration,
                        "Pass Rate": f"{sc.pass_rate:.1%} ({sc.passed_cases}/{sc.total_cases})",
                        "Groundedness": f"{sc.groundedness_rate:.1%}",
                        "Correctness": f"{sc.correctness_rate:.1%}",
                        "Citation Validity": f"{sc.citation_validity_rate:.1%}",
                        "Refusal Acc": f"{sc.refusal_accuracy:.1%}",
                        "Schema OK": f"{sc.schema_compliance_rate:.1%}",
                        "Failures": ", ".join(f"{k}:{v}" for k, v in sc.failure_breakdown.items()) or "none",
                    }
                    for sc in res.scorecards
                ],
                use_container_width=True,
            )

        with r_tabs[7]:
            rem = [c for c in final_sc.cases if not c.passed]
            if not rem:
                st.info("0 failing cases in this eval set (audit caveat: unseen adversarial edge cases may still fail).")
            else:
                st.warning(f"{len(rem)} of {final_sc.total_cases} cases still fail in retained Iter {final_sc.iteration}:")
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

        with r_tabs[8]:
            st.json(res.run_config.model_dump())
            st.markdown("#### Resource Usage")
            st.json(res.budget_state.model_dump())
            st.markdown("#### Document Manifest (SHA-256 Hashes)")
            st.dataframe(
                [e.model_dump() for e in res.document_manifest.entries],
                use_container_width=True,
            )

        with r_tabs[9]:
            if res.output_dir and res.output_dir.exists():
                st.write(f"**Run Directory:** `{res.output_dir}`")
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
# D. CHAT RUNNER PANEL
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
# E. REGRESSION MODE PANEL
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
