"""Stretch Goal: ForgeAI Streamlit Web UI (Factory + Generic Chat Runner + Regression Mode).

Launch with: streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st
import yaml

from src.factory import run_factory
from src.groundability import check_groundability
from src.intake_agent import run_intake
from src.regression import run_regression
from src.runner import AgentRunnerSession
from src.schemas import BudgetConfig

st.set_page_config(page_title="ForgeAI — The Agent That Builds Agents", page_icon="🛠️", layout="wide")
st.title("🛠️ ForgeAI — Autonomous Agent Factory")
st.caption(
    "One-paragraph brief + document folder -> Intake -> Groundability Guard -> "
    "Prompt Tournament -> Auto-Evals -> Judge -> Critic-Optimizer -> Runnable Agent"
)

with st.sidebar:
    st.header("LLM & Budget Settings")
    provider = st.selectbox("Provider", ["local", "ollama", "openai"], index=0)
    model = st.text_input(
        "Model (for ollama/openai)",
        value="qwen2.5:3b" if provider == "ollama" else "llama-3.1-8b-instant",
    )
    base_url = st.text_input(
        "Base URL (optional)",
        value="http://localhost:11434/v1" if provider == "ollama" else "",
    )
    enable_tournament = st.checkbox("Enable Prompt Tournament (3 candidates)", value=True)
    max_iters = st.slider("Max Critic-Optimizer Iterations", 1, 3, 3)
    max_tokens = st.number_input("Token Budget", min_value=5000, max_value=500000, value=120000, step=5000)
    max_seconds = st.number_input("Latency Budget (s)", min_value=10, max_value=900, value=300, step=30)

tab_factory, tab_chat, tab_regress = st.tabs(["🏭 Agent Factory", "💬 Chat Runner", "🧪 Regression Mode"])

# --- TAB 1: AGENT FACTORY ---
with tab_factory:
    st.subheader("Build & Evaluate a Grounded Agent")
    preset = st.selectbox(
        "Quick-load a Demo Brief & Docs",
        ["Custom", "Demo 1 — HR Policy Assistant", "Demo 2 — Ship Spares Procurement Assistant"],
    )
    default_brief = (
        "I need an assistant that answers HR policy questions for shore staff."
        if preset == "Demo 1 — HR Policy Assistant"
        else (
            "Build an agent that helps query the ship spares catalogue and vendor data, "
            "including unit cost calculations and lead times."
            if preset == "Demo 2 — Ship Spares Procurement Assistant"
            else ""
        )
    )
    default_docs = (
        "demos/demo1/docs"
        if preset == "Demo 1 — HR Policy Assistant"
        else ("demos/demo2/docs" if preset == "Demo 2 — Ship Spares Procurement Assistant" else "demos/demo1/docs")
    )

    brief = st.text_area("One-paragraph Brief", value=default_brief, height=90)
    docs_dir_input = st.text_input("Document Folder Path", value=default_docs)
    uploaded_files = st.file_uploader(
        "Or upload documents (PDF, TXT, MD, CSV, JSON)",
        accept_multiple_files=True,
        type=["pdf", "txt", "md", "csv", "json"],
    )
    output_dir_input = st.text_input("Artifact Output Directory", value="runs/ui_latest")

    col1, col2 = st.columns(2)
    with col1:
        preview_btn = st.button("1. Run Intake + Groundability Checkpoint", use_container_width=True)
    with col2:
        run_btn = st.button("2. Run Full ForgeAI Pipeline", type="primary", use_container_width=True)

    def _resolve_docs_dir() -> str:
        if uploaded_files:
            tmp_dir = Path(tempfile.mkdtemp(prefix="forgeai_docs_"))
            for uf in uploaded_files:
                (tmp_dir / uf.name).write_bytes(uf.getvalue())
            return str(tmp_dir)
        return docs_dir_input

    if preview_btn and brief.strip():
        d_dir = _resolve_docs_dir()
        req = run_intake(brief=brief, docs_dir=d_dir)
        guard = check_groundability(req, docs_dir=d_dir)
        st.session_state["draft_req"] = req.model_dump()
        st.session_state["draft_guard"] = guard.model_dump()

    if "draft_guard" in st.session_state:
        st.markdown("#### Human Checkpoint & Groundability Audit")
        g = st.session_state["draft_guard"]
        if g["unsupported_topics"]:
            st.warning(f"Flagged unsupported topics: {', '.join(g['unsupported_topics'])}")
        else:
            st.success("All must-answer topics are grounded in the document folder.")
        st.json(st.session_state["draft_req"])

    if run_btn and brief.strip():
        d_dir = _resolve_docs_dir()
        with st.spinner("Running ForgeAI pipeline (Intake -> Guard -> Tournament -> Evals -> Judge -> Critic)..."):
            res = run_factory(
                brief=brief,
                docs_dir=d_dir,
                output_dir=output_dir_input,
                provider=provider,
                model=model or None,
                base_url=base_url or None,
                enable_tournament=enable_tournament,
                budget=BudgetConfig(
                    max_tokens=int(max_tokens),
                    max_latency_seconds=float(max_seconds),
                    max_iterations=int(max_iters),
                ),
            )
        final_sc = res.scorecards[-1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Pass Rate", f"{final_sc.pass_rate:.1%}", f"{final_sc.passed_cases}/{final_sc.total_cases}")
        m2.metric("Groundedness", f"{final_sc.groundedness_rate:.1%}")
        m3.metric("Correctness", f"{final_sc.correctness_rate:.1%}")
        m4.metric("Refusal Accuracy", f"{final_sc.refusal_accuracy:.1%}")

        st.markdown("### Selected Tools & Agent Definition")
        st.write("**Authorized Tools:**", res.final_definition.tools or ["None (retrieval-only)"])
        with st.expander("View agent_definition.json"):
            st.json(res.final_definition.model_dump())

        if res.tournament:
            st.markdown("### Prompt Tournament Results")
            st.dataframe([t.model_dump(exclude={"system_prompt"}) for t in res.tournament], use_container_width=True)

        if res.output_dir:
            report_md = (res.output_dir / "REPORT.md").read_text(encoding="utf-8")
            st.markdown("### Honest Quality Report (`REPORT.md`)")
            st.markdown(report_md)

# --- TAB 2: CHAT RUNNER ---
with tab_chat:
    st.subheader("Chat With Any Generated Agent Definition")
    c1, c2 = st.columns(2)
    with c1:
        def_path = st.text_input("Agent Definition JSON", value="demos/demo1/agent_definition.json")
    with c2:
        chat_docs = st.text_input("Docs Folder for Agent", value="demos/demo1/docs")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    if st.button("Clear Chat"):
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
                st.warning(r["answer"])
            else:
                st.write(r["answer"])
            if r["sources"]:
                st.caption(f"Sources: {', '.join(r['sources'])}")
            if r["tool_calls"]:
                with st.expander("Tool Calls"):
                    st.json(r["tool_calls"])

# --- TAB 3: REGRESSION MODE ---
with tab_regress:
    st.subheader("Regression Mode (Re-run Old Evals After Document Updates)")
    r_eval = st.text_input("Existing eval_set.yaml", value="demos/demo1/eval_set.yaml")
    r_base = st.text_input("Baseline scorecard YAML", value="demos/demo1/scorecard_iter0.yaml")
    r_def = st.text_input("Updated agent_definition.json", value="demos/demo1/agent_definition.json")
    r_docs = st.text_input("Updated Docs Folder", value="demos/demo1/docs")
    if st.button("Run Regression Check"):
        try:
            reg = run_regression(r_eval, r_base, r_def, r_docs, provider=provider)
            st.metric("New Pass Rate", f"{reg.new_pass_rate:.1%}", f"{reg.delta:+.1%}")
            st.write(f"Regressed: {len(reg.regressed_cases)} | Fixed: {len(reg.fixed_cases)}")
            if reg.regressed_cases:
                st.dataframe([c.model_dump() for c in reg.regressed_cases], use_container_width=True)
        except Exception as exc:
            st.error(f"Regression check failed: {exc}")
