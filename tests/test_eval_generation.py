"""Unit tests for Stage 4 (Auto Evaluation Set Generator)."""

from pathlib import Path
import yaml

from src.eval_generator import generate_eval_set
from src.intake_agent import run_intake
from src.schemas import TestCase

ROOT = Path(__file__).resolve().parent.parent


def test_eval_generator_produces_at_least_20_diverse_cases():
    docs_dir = ROOT / "demos" / "demo1" / "docs"
    req = run_intake("HR policy assistant for shore staff.", docs_dir=docs_dir)
    cases = generate_eval_set(req, docs_dir=docs_dir, min_cases=22)

    assert len(cases) >= 20
    assert all(isinstance(c, TestCase) for c in cases)

    categories = {c.category for c in cases}
    assert "answerable" in categories
    assert "out_of_scope" in categories
    assert "multi_doc" in categories
    assert "ambiguous" in categories
    assert "false_refusal_trap" in categories
    assert all(isinstance(c.provenance, dict) and len(c.provenance) >= 1 for c in cases)

    oos = [c for c in cases if c.should_refuse]
    assert len(oos) >= 3
    assert all(len(c.expected_sources) == 0 for c in oos)


def test_committed_demo_eval_sets_parse_cleanly():
    for demo in ("demo1", "demo2"):
        path = ROOT / "demos" / demo / "eval_set.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        parsed = [TestCase.model_validate(item) for item in raw]
        assert len(parsed) >= 20
        assert any(tc.should_refuse for tc in parsed)
        assert any(tc.category == "multi_doc" for tc in parsed)
