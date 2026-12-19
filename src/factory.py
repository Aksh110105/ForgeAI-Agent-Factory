"""End-to-end ForgeAI Factory Orchestrator.

Runs all stages unattended (for live review on unseen briefs/docs) or interactively
with optional Human Checkpoint, Prompt Tournament, and Token/Latency Budget Enforcement.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from src.agent_generator import generate_agent_definition, generate_tournament_candidates
from src.critic import run_critic_optimizer
from src.eval_generator import generate_eval_set
from src.groundability import apply_groundability_guard, check_groundability
from src.intake_agent import run_intake
from src.judge import evaluate_agent
from src.llm_client import LLMClient
from src.reporter import persist_run_artifacts
from src.retriever import load_documents
from src.schemas import (
    AgentDefinition,
    BudgetConfig,
    BudgetState,
    GroundabilityReport,
    IterationLogEntry,
    Requirements,
    Scorecard,
    TestCase,
    TournamentCandidate,
)


@dataclass
class FactoryRunResult:
    """Complete in-memory result of a ForgeAI pipeline run."""
    requirements: Requirements
    groundability: GroundabilityReport
    final_definition: AgentDefinition
    eval_set: List[TestCase]
    scorecards: List[Scorecard]
    iteration_logs: List[IterationLogEntry]
    tournament: List[TournamentCandidate]
    budget_state: BudgetState
    output_dir: Optional[Path] = None


def run_factory(
    brief: str,
    docs_dir: Path | str,
    output_dir: Optional[Path | str] = None,
    provider: str = "local",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    interactive: bool = False,
    human_checkpoint: bool = False,
    enable_tournament: bool = True,
    strict_groundability_block: bool = False,
    min_eval_cases: int = 22,
    budget: Optional[BudgetConfig] = None,
    use_llm_judge: bool = False,
    baseline_comparison: Optional[dict] = None,
    input_fn: Callable[[str], str] = input,
    provided_answers: Optional[Sequence[str]] = None,
) -> FactoryRunResult:
    """Execute ForgeAI end-to-end on ANY brief and document folder."""
    docs_path = Path(docs_dir)
    docs = load_documents(docs_path)
    cache_dir = (Path(output_dir) / ".cache") if output_dir else None
    llm = LLMClient(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        cache_dir=cache_dir,
        budget=budget or BudgetConfig(),
    )

    # Stage 1: Intake Interviewer (+ optional Human Checkpoint)
    requirements = run_intake(
        brief=brief,
        docs_dir=docs_path,
        llm=llm,
        interactive=interactive,
        human_checkpoint=human_checkpoint,
        input_fn=input_fn,
        provided_answers=provided_answers,
    )

    # Stage 2: Groundability Guard
    groundability = check_groundability(requirements=requirements, docs=docs, llm=llm)
    safe_requirements = apply_groundability_guard(
        requirements=requirements,
        report=groundability,
        strict_block=strict_groundability_block,
    )

    # Stage 3a: Generate initial agent definition (or 3 candidates for Prompt Tournament)
    base_def = generate_agent_definition(
        requirements=safe_requirements,
        docs=docs,
        llm=llm,
        strategy_name="concise_baseline",
    )

    # Stage 4: Auto-generate >=20 document-grounded eval test cases
    eval_set = generate_eval_set(
        requirements=safe_requirements,
        docs=docs,
        llm=llm,
        min_cases=min_eval_cases,
        tools=base_def.tools,
    )

    # Stretch Goal: Prompt Tournament (propose 3 candidate system prompts, eval picks winner)
    tournament_results: List[TournamentCandidate] = []
    if enable_tournament:
        candidates = generate_tournament_candidates(requirements=safe_requirements, docs=docs, llm=llm)
        best_candidate = candidates[0]
        best_sc = None
        for cand in candidates:
            cand_sc = evaluate_agent(
                definition=cand,
                eval_set=eval_set,
                docs_dir=docs_path,
                iteration=0,
                docs=docs,
                llm=llm,
                use_llm_judge=use_llm_judge,
            )
            tournament_results.append(
                TournamentCandidate(
                    name=cand.name,
                    strategy=cand.prompt_strategy,
                    system_prompt=cand.system_prompt,
                    pass_rate=cand_sc.pass_rate,
                    groundedness_rate=cand_sc.groundedness_rate,
                    correctness_rate=cand_sc.correctness_rate,
                    refusal_accuracy=cand_sc.refusal_accuracy,
                    passed_cases=cand_sc.passed_cases,
                    total_cases=cand_sc.total_cases,
                )
            )
            if best_sc is None or (cand_sc.pass_rate, cand_sc.groundedness_rate) > (
                best_sc.pass_rate,
                best_sc.groundedness_rate,
            ):
                best_sc = cand_sc
                best_candidate = cand

        # Start Critic-Optimizer from baseline if we want visible optimization OR from tournament winner
        # Per assignment, pick tournament winner and still run targeted critic fixes on remaining failures!
        starting_def = best_candidate
        starting_sc = best_sc
    else:
        starting_def = base_def
        starting_sc = evaluate_agent(
            definition=base_def,
            eval_set=eval_set,
            docs_dir=docs_path,
            iteration=0,
            docs=docs,
            llm=llm,
            use_llm_judge=use_llm_judge,
        )

    # Stage 5 & 6: Judge + Critic-Optimizer Loop (<=3 targeted iterations + budget guard)
    final_def, scorecards, logs = run_critic_optimizer(
        initial_definition=starting_def,
        eval_set=eval_set,
        docs_dir=docs_path,
        docs=docs,
        llm=llm,
        budget=llm.budget,
        initial_scorecard=starting_sc,
        use_llm_judge=use_llm_judge,
    )

    provider_label = f"{llm.provider} ({llm.model})" if llm.is_live else "local-deterministic"
    out_path: Optional[Path] = None
    if output_dir is not None:
        out_path = persist_run_artifacts(
            output_dir=output_dir,
            brief=brief,
            requirements=safe_requirements,
            groundability=groundability,
            final_definition=final_def,
            eval_set=eval_set,
            scorecards=scorecards,
            logs=logs,
            tournament=tournament_results or None,
            budget_state=llm.state,
            baseline_comparison=baseline_comparison,
            provider_label=provider_label,
        )

    return FactoryRunResult(
        requirements=safe_requirements,
        groundability=groundability,
        final_definition=final_def,
        eval_set=eval_set,
        scorecards=scorecards,
        iteration_logs=logs,
        tournament=tournament_results,
        budget_state=llm.state,
        output_dir=out_path,
    )
