"""Integration tests: FastAPI Chat Runner, Regression Mode, and Unseen Brief E2E Run."""

from pathlib import Path
from fastapi.testclient import TestClient

from src.factory import run_factory
from src.regression import run_regression
from src.runner import AgentRunnerSession, app

ROOT = Path(__file__).resolve().parent.parent


def test_runner_loads_both_demo_definitions_generically():
    # Demo 1: HR Assistant
    hr_session = AgentRunnerSession(
        ROOT / "demos" / "demo1" / "agent_definition.json",
        ROOT / "demos" / "demo1" / "docs",
    )
    hr_resp = hr_session.chat("How many working days of annual leave do permanent shore staff receive?")
    assert not hr_resp.refused
    assert "24" in hr_resp.answer
    assert "Leave_Policy_2026.pdf" in hr_resp.sources

    hr_refuse = hr_session.chat("What is the current live weather forecast in Tokyo?")
    assert hr_refuse.refused is True
    assert hr_refuse.sources == []

    # Demo 2: Ship Spares Procurement Assistant (uses csv_lookup + calculator)
    proc_session = AgentRunnerSession(
        ROOT / "demos" / "demo2" / "agent_definition.json",
        ROOT / "demos" / "demo2" / "docs",
    )
    proc_resp = proc_session.chat("Calculate the total cost for ordering 4 units of part SP-101.")
    assert not proc_resp.refused
    assert "5800" in proc_resp.answer
    tool_names = [tc.tool_name for tc in proc_resp.tool_calls]
    assert "csv_lookup" in tool_names
    assert "calculator" in tool_names


def test_fastapi_endpoints_chat_and_reload():
    client = TestClient(app)
    r_reload = client.post(
        "/reload",
        json={
            "definition_path": str(ROOT / "demos" / "demo1" / "agent_definition.json"),
            "docs_dir": str(ROOT / "demos" / "demo1" / "docs"),
            "provider": "local",
        },
    )
    assert r_reload.status_code == 200
    assert r_reload.json()["status"] == "reloaded"

    r_chat = client.post("/chat", json={"message": "What is the annual dental care cap for shore staff?"})
    assert r_chat.status_code == 200
    body = r_chat.json()
    assert "1,200" in body["answer"] or "1200" in body["answer"]
    assert "Benefits_and_Reimbursement_Handbook.pdf" in body["sources"]


def test_unattended_e2e_on_brand_new_unseen_brief_and_docs(tmp_path: Path):
    """Simulates OceanAI review: unseen brief + unseen docs folder run completely unattended."""
    docs_dir = tmp_path / "unseen_docs"
    docs_dir.mkdir()
    (docs_dir / "Vessel_Safety_Manual.txt").write_text(
        "1. Lifejacket Inspection\n"
        "All vessel lifejackets must be inspected every 30 days by the Safety Officer and logged in Form SF-12.\n\n"
        "2. Fire Drill Cadence\n"
        "Abandon-ship and fire drills must be conducted every 14 days while at sea with 100% crew muster.\n\n"
        "3. Rescue Boat Engine Check\n"
        "The rescue boat outboard engine must be test-run for at least 15 minutes every week.\n",
        encoding="utf-8",
    )
    (docs_dir / "Port_Entry_Checklist.txt").write_text(
        "1. Pilot Boarding Notice\n"
        "Masters must transmit Pilot Boarding Notice at least 24 hours prior to arrival at pilot station.\n\n"
        "2. Ballast Water Reporting\n"
        "Ballast Water Management forms must be submitted to Port State Control 48 hours before docking.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "unseen_out"
    res = run_factory(
        brief="Build a vessel safety and port compliance assistant for marine deck officers.",
        docs_dir=docs_dir,
        output_dir=out_dir,
        provider="local",
        enable_tournament=True,
        min_eval_cases=20,
    )
    assert len(res.eval_set) >= 20
    assert "weather_api" not in res.final_definition.tools
    assert (out_dir / "agent_definition.json").exists()
    assert (out_dir / "eval_set.yaml").exists()
    assert (out_dir / "REPORT.md").exists()
    assert (out_dir / "iteration_logs.md").exists()
    assert max(sc.pass_rate for sc in res.scorecards) >= 0.70


def test_regression_mode_detects_broken_facts_when_docs_change(tmp_path: Path):
    """Stretch goal: Verify Regression Mode catches regressions after a doc edit."""
    docs_v1 = tmp_path / "docs_v1"
    docs_v1.mkdir()
    (docs_v1 / "Policy.txt").write_text(
        "1. Travel Cap\nDaily travel meal allowance is USD 95 per day.\n"
        "2. Approval\nExpenses over USD 500 require VP approval within 7 days.\n",
        encoding="utf-8",
    )
    out_v1 = tmp_path / "run_v1"
    res = run_factory(
        brief="Travel expense assistant for staff.",
        docs_dir=docs_v1,
        output_dir=out_v1,
        enable_tournament=False,
        min_eval_cases=10,
    )

    # Modify document in v2 so old expected figures (USD 95) change to USD 120
    docs_v2 = tmp_path / "docs_v2"
    docs_v2.mkdir()
    (docs_v2 / "Policy.txt").write_text(
        "1. Travel Cap\nDaily travel meal allowance is USD 120 per day.\n"
        "2. Approval\nExpenses over USD 500 require VP approval within 7 days.\n",
        encoding="utf-8",
    )
    reg_md = tmp_path / "regression_report.md"
    reg = run_regression(
        eval_set_path=out_v1 / "eval_set.yaml",
        baseline_scorecard_path=out_v1 / f"scorecard_iter{res.scorecards[-1].iteration}.yaml",
        new_definition_path=out_v1 / "agent_definition.json",
        updated_docs_dir=docs_v2,
        output_report_path=reg_md,
    )
    assert reg_md.exists()
    assert len(reg.regressed_cases) >= 1
    assert reg.new_pass_rate < reg.baseline_pass_rate
