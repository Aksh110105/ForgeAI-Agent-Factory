"""Unit tests for ForgeAI Tool Registry and strict tool selection."""

from pathlib import Path
import pytest

from src.tools.calculator import calculate
from src.tools.csv_lookup import csv_lookup
from src.tools.date_tool import get_current_date
from src.tools.registry import TOOL_REGISTRY, execute_tool, select_tools_for_brief

ROOT = Path(__file__).resolve().parent.parent


def test_calculator_basic_arithmetic():
    assert calculate("2+3*4")["result"] == 14
    assert calculate("(1450 * 4) * 0.95")["result"] == 5510
    assert calculate("round(10 / 3, 2)")["result"] == 3.33


def test_calculator_blocks_unsafe_expressions():
    with pytest.raises(ValueError):
        calculate("__import__('os').system('echo hacked')")
    with pytest.raises(ValueError):
        calculate("2 ** 999")
    with pytest.raises(ZeroDivisionError):
        calculate("10 / 0")


def test_csv_lookup_on_procurement_catalogue():
    res = csv_lookup("SP-101", docs_dir=ROOT / "demos" / "demo2" / "docs")
    assert res["total_matches"] >= 1
    top = res["matches"][0]["row"]
    assert top["part_no"] == "SP-101"
    assert top["unit_price_usd"] == "1450"
    assert "spares_catalogue.csv" in res["sources"]


def test_date_tool_returns_valid_iso_date():
    today = get_current_date(0)
    assert len(today["date"]) == 10
    assert today["iso_utc"].endswith("Z")
    tomorrow = get_current_date(1)
    assert tomorrow["date"] != today["date"]


def test_tool_selection_irrelevant_excluded_for_hr():
    """HR agent MUST NOT receive weather_api or irrelevant tools."""
    tools = select_tools_for_brief(
        brief="I need an assistant that answers HR policy questions for shore staff.",
        must_answer=["annual leave", "sick leave", "benefits"],
        doc_filenames=["Leave_Policy_2026.pdf", "Benefits_and_Reimbursement_Handbook.pdf"],
    )
    assert "weather_api" not in tools
    assert "csv_lookup" not in tools
    assert "calculator" not in tools


def test_tool_selection_procurement_attaches_only_needed_tools():
    tools = select_tools_for_brief(
        brief="Build an agent that queries ship spares catalogue and computes unit cost quotes.",
        must_answer=["spares catalogue", "pricing", "lead times"],
        doc_filenames=["spares_catalogue.csv", "Procurement_SOP.pdf"],
    )
    assert "csv_lookup" in tools
    assert "calculator" in tools
    assert "weather_api" not in tools


def test_tool_selection_weather_only_when_requested():
    tools = select_tools_for_brief(
        brief="Provide live port weather forecasts and wind speed alerts.",
        must_answer=["port weather", "wind speed"],
        doc_filenames=["Port_Safety.pdf"],
    )
    assert "weather_api" in tools
    assert "csv_lookup" not in tools
    assert "date_tool" not in tools


def test_tool_selection_date_tool_only_when_needed():
    hr_tools = select_tools_for_brief(
        brief="Answer HR policy questions for shore staff.",
        must_answer=["annual leave", "sick leave"],
        doc_filenames=["Leave_Policy_2026.pdf"],
    )
    assert "date_tool" not in hr_tools

    sched_tools = select_tools_for_brief(
        brief="Check today's date and compute days until inspection expiry check.",
        must_answer=["current date", "expiry check"],
        doc_filenames=["Inspection_Schedule.txt"],
    )
    assert "date_tool" in sched_tools
    assert "weather_api" not in sched_tools


def test_execute_unknown_tool_raises():
    assert set(TOOL_REGISTRY.keys()) == {"csv_lookup", "calculator", "weather_api", "date_tool"}
    with pytest.raises(ValueError):
        execute_tool("nonexistent_tool", {})
