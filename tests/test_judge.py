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


def test_llm_client_retries_transient_503_and_records_real_usage():
    from unittest.mock import MagicMock, patch
    import httpx

    fail_resp = MagicMock(status_code=503)
    ok_resp = MagicMock(status_code=200)
    ok_resp.raise_for_status.return_value = None
    ok_resp.json.return_value = {
        "choices": [{"message": {"content": '{"status": "ok"}'}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    }

    with patch("src.llm_client.time.sleep", return_value=None), patch(
        "src.llm_client.httpx.Client.post", side_effect=[httpx.ReadTimeout("timeout"), fail_resp, ok_resp]
    ) as mock_post:
        client = LLMClient(
            provider="openai",
            model="gemini-3.1-flash-lite",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key="test-key",
        )
        parsed = client.chat_json("sys", "usr")
        assert parsed == {"status": "ok"}
        assert mock_post.call_count == 3
        assert client.state.prompt_tokens == 12
        assert client.state.completion_tokens == 8
        assert client.state.tokens_used == 20
        assert client.state.usage_source == "provider_reported"
        assert client.state.llm_calls == 1


def test_preflight_budget_blocks_request_when_remaining_budget_insufficient():
    from unittest.mock import MagicMock, patch
    from src.llm_client import BudgetExceededError

    tight_budget = BudgetConfig(max_tokens=500, max_iterations=3)
    client = LLMClient(
        provider="openai",
        model="gemini-3.1-flash-lite",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="test-key",
        budget=tight_budget,
    )
    client.state.tokens_used = 490  # Only 10 tokens remaining

    with patch("src.llm_client.httpx.Client.post") as mock_post:
        import pytest
        with pytest.raises(BudgetExceededError):
            client.chat("System instructions here.", "A" * 200)  # ~55 est tokens > 10 remaining
        # Must block BEFORE making any HTTP request
        assert mock_post.call_count == 0
        assert client.state.stopped_early is True

    # Also verify explicit estimated_fallback label when live provider omits usage metadata
    ok_no_usage = MagicMock(status_code=200)
    ok_no_usage.raise_for_status.return_value = None
    ok_no_usage.json.return_value = {"choices": [{"message": {"content": "hello"}}]}
    client2 = LLMClient(
        provider="openai",
        model="gemini-3.1-flash-lite",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="test-key",
        budget=BudgetConfig(max_tokens=2000),
    )
    with patch("src.llm_client.httpx.Client.post", return_value=ok_no_usage):
        client2.chat("sys", "usr")
        assert client2.state.usage_source == "estimated_fallback"
        assert client2.state.tokens_used > 0


def test_critic_distinguishes_prompt_defect_from_retrieval_parameter_changes():
    from src.critic import _select_next_targeted_fix
    from src.schemas import CaseEvaluation, Scorecard

    req = run_intake("HR policy assistant for shore staff.", docs_dir=DEMO1_DOCS)
    defn = generate_agent_definition(req, docs_dir=DEMO1_DOCS, strategy_name="concise_baseline")
    fake_sc = Scorecard(
        iteration=0,
        total_cases=1,
        passed_cases=0,
        pass_rate=0.0,
        groundedness_rate=1.0,
        correctness_rate=0.0,
        citation_validity_rate=1.0,
        refusal_accuracy=1.0,
        schema_compliance_rate=1.0,
        failure_breakdown={"prompt_defect": 1},
        cases=[
            CaseEvaluation(
                test_id="Q01",
                category="answerable",
                question="How many days?",
                should_refuse=False,
                agent_answer="Some days.",
                agent_sources=["Leave_Policy_2026.pdf"],
                grounded=True,
                correct=False,
                citation_valid=True,
                refusal_ok=True,
                passed=False,
                failure_category="prompt_defect",
                reason="Missing key expected fact(s): ['24 working days'].",
            )
        ],
    )
    tried: set[str] = set()
    # Patch 1 & Patch 2 under prompt_defect MUST NOT alter retrieval_config
    upd1, key1, cat1, *_ = _select_next_targeted_fix(defn, fake_sc, tried)
    tried.add(key1)
    assert cat1 == "prompt_defect"
    assert upd1.retrieval_config == defn.retrieval_config
    assert upd1.system_prompt != defn.system_prompt

    upd2, key2, cat2, *_ = _select_next_targeted_fix(upd1, fake_sc, tried)
    tried.add(key2)
    assert cat2 == "prompt_defect"
    assert upd2.retrieval_config == defn.retrieval_config

    # Patch 3 modifies chunk_size and MUST be classified as retrieval_miss, not prompt_defect
    upd3, key3, cat3, *_ = _select_next_targeted_fix(upd2, fake_sc, tried)
    assert cat3 == "retrieval_miss"
    assert upd3.retrieval_config.chunk_size < defn.retrieval_config.chunk_size
