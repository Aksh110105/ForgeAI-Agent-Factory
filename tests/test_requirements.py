"""Unit tests for Stage 1 (Intake Interviewer + Human Checkpoint) and Stage 2 (Groundability Guard)."""

from pathlib import Path
import pytest

from src.groundability import apply_groundability_guard, check_groundability
from src.intake_agent import run_human_checkpoint, run_intake
from src.schemas import Requirements

ROOT = Path(__file__).resolve().parent.parent
DEMO1_DOCS = ROOT / "demos" / "demo1" / "docs"


def test_intake_generates_at_most_five_questions_and_valid_requirements():
    req = run_intake(
        brief="I need an assistant that answers HR policy questions for shore staff.",
        docs_dir=DEMO1_DOCS,
        interactive=False,
    )
    assert isinstance(req, Requirements)
    assert 1 <= len(req.clarifying_questions) <= 5
    assert req.scope and req.audience and req.tone
    assert len(req.must_answer) >= 2
    assert len(req.must_refuse) >= 1


def test_human_checkpoint_allows_editing():
    req = run_intake(
        brief="HR policy assistant for shore staff.",
        docs_dir=DEMO1_DOCS,
        interactive=False,
    )
    answers = iter(["e", "Updated HR Scope", "Singapore Shore Staff", "Formal", "carry-over rules", "tax advice"])
    edited = run_human_checkpoint(req, input_fn=lambda _: next(answers))
    assert edited.scope == "Updated HR Scope"
    assert edited.audience == "Singapore Shore Staff"
    assert "carry-over rules" in edited.must_answer
    assert "tax advice" in edited.must_refuse


def test_groundability_guard_flags_unsupported_topics():
    req = Requirements(
        brief="Answer HR questions including annual leave and quantum nuclear propulsion safety.",
        scope="HR policies plus unsupported topic.",
        audience="Shore staff",
        tone="Professional",
        must_answer=["Annual Leave Entitlement", "quantum nuclear propulsion reactor maintenance"],
        must_refuse=["legal advice"],
    )
    report = check_groundability(req, docs_dir=DEMO1_DOCS)
    assert not report.is_groundable
    assert "Annual Leave Entitlement" in report.supported_topics
    assert "quantum nuclear propulsion reactor maintenance" in report.unsupported_topics
    assert report.recommended_action == "revise_requirements"
    assert len(report.issues) >= 1
    # Verify 3-state status + page/chunk provenance on supported topic
    supported_detail = next(d for d in report.topic_details if d.topic == "Annual Leave Entitlement")
    assert supported_detail.status == "supported"
    assert supported_detail.document == "Leave_Policy_2026.pdf"
    assert len(supported_detail.page_or_chunk_refs) >= 1

    # Guard must preserve original_must_answer while recording unsupported_must_answer separately
    revised = apply_groundability_guard(req, report, strict_block=False)
    assert "quantum nuclear propulsion reactor maintenance" in revised.original_must_answer
    assert "quantum nuclear propulsion reactor maintenance" in revised.unsupported_must_answer
    assert "quantum nuclear propulsion reactor maintenance" not in revised.must_answer
    assert any("quantum nuclear propulsion" in r for r in revised.must_refuse)


def test_groundability_guard_blocks_completely_ungrounded_brief():
    req = Requirements(
        brief="Spacecraft orbital docking manual.",
        scope="Orbital mechanics.",
        audience="Astronauts",
        tone="Technical",
        must_answer=["martian orbital docking thrust vectors", "lunar soil telemetry"],
        must_refuse=["legal advice"],
    )
    report = check_groundability(req, docs_dir=DEMO1_DOCS)
    assert report.recommended_action == "block"
    with pytest.raises(ValueError, match="BLOCKED"):
        apply_groundability_guard(req, report)
