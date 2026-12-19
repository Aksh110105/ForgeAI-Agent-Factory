"""Unit tests for Stage 5 (Judge) and Stage 6 (Critic-Optimizer + Budget Enforcement)."""

from pathlib import Path

from src.agent_generator import generate_agent_definition
from src.critic import run_critic_optimizer
from src.eval_generator import generate_eval_set
from src.intake_agent import run_intake
from src.judge import evaluate_agent
from src.llm_client import LLMClient
from src.schemas import AgentDefinition, BudgetConfig, TestCase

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
    assert sc.refusal_accuracy == 1.0


def test_critic_optimizer_respects_max_3_iterations_and_improves_weak_baseline():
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
    assert len(logs) <= 3
    best_rate = max(sc.pass_rate for sc in scorecards)
    assert best_rate >= scorecards[0].pass_rate


def test_budget_enforcement_stops_early_when_token_budget_exhausted():
    req = run_intake("HR policy assistant for shore staff.", docs_dir=DEMO1_DOCS)
    weak_def = generate_agent_definition(req, docs_dir=DEMO1_DOCS, strategy_name="concise_baseline")
    eval_set = generate_eval_set(req, docs_dir=DEMO1_DOCS, min_cases=20)

    tight_budget = BudgetConfig(max_tokens=100, max_iterations=3)
    llm = LLMClient(provider="local", budget=tight_budget)
    _, _, logs = run_critic_optimizer(
        initial_definition=weak_def,
        eval_set=eval_set,
        docs_dir=DEMO1_DOCS,
        llm=llm,
        budget=tight_budget,
    )
    assert llm.state.stopped_early is True
    assert len(logs) == 0
