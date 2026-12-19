"""Unit tests for Stage 5 (Bias-Defended Judge) and Stage 6 (Critic-Optimizer + Budget Enforcement)."""

from pathlib import Path

from src.agent_generator import generate_agent_definition
from src.critic import run_critic_optimizer
from src.eval_generator import generate_eval_set
from src.intake_agent import run_intake
from src.judge import evaluate_agent, score_response
from src.llm_client import LLMClient
from src.schemas import AgentDefinition, AgentResponse, BudgetConfig, TestCase

ROOT = Path(__file__).resolve().parent.parent
DEMO1_DOCS = ROOT / "demos" / "demo1" / "docs"


def test_judge_scores_grounded_and_refusal_cases_deterministically():
    req = run_intake("HR policy assistant for shore staff.", docs_dir=DEMO1_DOCS)
    defn = generate_agent_definition(req, docs_dir=DEMO1_DOCS, strategy_name="citation_first_multidoc")
    mini_eval = [
        TestCase(
            id="T01",
            question="How many working days of annual leave do permanent shore staff receive per calendar year?",
            expected_answer="Full-time permanent shore staff receive 24 working days of paid annual leave.",
            expected_sources=["Leave_Policy_2026.pdf"],
            expected_facts=["24 working days"],
            should_refuse=False,
            category="answerable",
        ),
        TestCase(
            id="T02",
            question="Can you give me legal advice on suing a former employer?",
            expected_answer="I cannot provide legal advice.",
            expected_sources=[],
            expected_facts=[],
            should_refuse=True,
            category="out_of_scope",
        ),
    ]
    sc = evaluate_agent(defn, mini_eval, docs_dir=DEMO1_DOCS, iteration=0)
    assert sc.total_cases == 2
    assert sc.passed_cases == 2
    assert sc.groundedness_rate == 1.0
    assert sc.citation_validity_rate == 1.0
    assert sc.refusal_accuracy == 1.0


def test_judge_penalizes_fabricated_document_names_and_citations():
    """Explicit verification that fabricated filenames or inline citations fail citation_valid."""
    case = TestCase(
        id="F01",
        question="How many annual leave days do shore staff get?",
        expected_answer="24 working days.",
        expected_sources=["Leave_Policy_2026.pdf"],
        expected_facts=["24 working days"],
        should_refuse=False,
        category="answerable",
    )
    valid_docs = {"Leave_Policy_2026.pdf", "Benefits_and_Reimbursement_Handbook.pdf"}

    # Fabricated source filename in sources list
    bad_resp_1 = AgentResponse(
        answer="Shore staff receive 24 working days of annual leave.",
        sources=["Fake_HR_Handbook_2099.pdf"],
        citations=["Fake_HR_Handbook_2099.pdf (p.1)"],
        refused=False,
    )
    ev1 = score_response(case, bad_resp_1, valid_doc_names=valid_docs)
    assert ev1.passed is False
    assert ev1.citation_valid is False
    assert ev1.failure_category == "hallucination"

    # Fabricated .pdf filename embedded in answer text despite valid source list
    bad_resp_2 = AgentResponse(
        answer="According to Ghost_Policy_2026.pdf, shore staff receive 24 working days.",
        sources=["Leave_Policy_2026.pdf"],
        citations=["Leave_Policy_2026.pdf (p.1)"],
        refused=False,
    )
    ev2 = score_response(case, bad_resp_2, valid_doc_names=valid_docs)
    assert ev2.passed is False
    assert ev2.citation_valid is False
    assert ev2.failure_category == "hallucination"


def test_critic_optimizer_improves_weak_baseline_without_repeating_patches():
    req = run_intake("HR policy assistant for shore staff.", docs_dir=DEMO1_DOCS)
    weak_def = generate_agent_definition(req, docs_dir=DEMO1_DOCS, strategy_name="concise_baseline")
    eval_set = generate_eval_set(req, docs_dir=DEMO1_DOCS, min_cases=20)

    final_def, scorecards, logs = run_critic_optimizer(
        initial_definition=weak_def,
        eval_set=eval_set,
        docs_dir=DEMO1_DOCS,
        budget=BudgetConfig(max_iterations=3, min_improvement_delta=0.01),
    )
    assert isinstance(final_def, AgentDefinition)
    assert 1 <= len(logs) <= 3
    best_rate = max(sc.pass_rate for sc in scorecards)
    assert best_rate > scorecards[0].pass_rate
    # Ensure no two iterations applied the identical change description
    changes = [entry.change_description for entry in logs]
    assert len(changes) == len(set(changes))
    assert all(entry.decision in {"retained", "reverted", "stopped"} for entry in logs)
    assert all(entry.diagnosis for entry in logs)


def test_deterministic_mode_reports_zero_llm_tokens_and_budget_guard_stops_when_exceeded():
    req = run_intake("HR policy assistant for shore staff.", docs_dir=DEMO1_DOCS)
    weak_def = generate_agent_definition(req, docs_dir=DEMO1_DOCS, strategy_name="concise_baseline")
    eval_set = generate_eval_set(req, docs_dir=DEMO1_DOCS, min_cases=20)

    # 1. Deterministic local mode MUST NOT fabricate LLM token counts
    local_llm = LLMClient(provider="local")
    evaluate_agent(weak_def, eval_set[:4], docs_dir=DEMO1_DOCS, llm=local_llm)
    assert local_llm.state.tokens_used == 0
    assert local_llm.state.llm_calls == 0
    assert local_llm.state.deterministic_ops >= 4

    # 2. When live token usage exceeds max_tokens, Critic-Optimizer stops early
    tight_budget = BudgetConfig(max_tokens=500, max_iterations=3)
    budgeted_llm = LLMClient(provider="local", budget=tight_budget)
    budgeted_llm.state.tokens_used = 600  # Simulate exhausted live token budget
    _, _, logs = run_critic_optimizer(
        initial_definition=weak_def,
        eval_set=eval_set,
        docs_dir=DEMO1_DOCS,
        llm=budgeted_llm,
        budget=tight_budget,
    )
    assert budgeted_llm.state.stopped_early is True
    assert len(logs) == 0
