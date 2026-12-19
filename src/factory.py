"""End-to-end ForgeAI Factory Orchestrator.

Standard pipeline (Prompt Tournament OFF by default so mandatory Critic-Optimizer runs visibly):
  Intake -> Groundability Guard -> Initial Agent Definition -> Auto Eval Generator (>=20)
  -> Judge -> Critic-Optimizer (<=3 targeted iterations) -> Honest Report & Reproducible Bundle
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from src.agent_generator import generate_agent_definition, generate_tournament_candidates
from src.critic import run_critic_optimizer
from src.eval_generator import generate_eval_set
from src.groundability import apply_groundability_guard, check_groundability
from src.intake_agent import run_intake
from src.judge import evaluate_agent
from src.llm_client import InvalidProviderConfigError, LLMClient
from src.reporter import persist_run_artifacts, select_best_scorecard
from src.retriever import load_documents_with_manifest
from src.schemas import (
    AgentDefinition,
    BudgetConfig,
    BudgetState,
    DocumentManifest,
    GroundabilityReport,
    IterationLogEntry,
    Requirements,
    RunConfig,
    Scorecard,
    TestCase,
    TournamentCandidate,
)


@dataclass
class FactoryRunResult:
    """Complete in-memory result of a ForgeAI pipeline run."""
    run_config: RunConfig
    document_manifest: DocumentManifest
    requirements: Requirements
    groundability: GroundabilityReport
    final_definition: AgentDefinition
    eval_set: List[TestCase]
    scorecards: List[Scorecard]
    retained_scorecard: Scorecard
    iteration_logs: List[IterationLogEntry]
    tournament: List[TournamentCandidate]
    budget_state: BudgetState
    output_dir: Optional[Path] = None


def _resolve_non_overwriting_dir(base_dir: Path, run_id: str, preserve_previous: bool) -> Path:
    if not preserve_previous:
        return base_dir
    if base_dir.exists() and any(base_dir.iterdir()):
        return base_dir / run_id
    return base_dir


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
    enable_tournament: bool = False,  # OFF by default so mandatory Critic-Optimizer runs visibly!
    strict_groundability_block: bool = False,
    min_eval_cases: int = 24,
    budget: Optional[BudgetConfig] = None,
    use_llm_judge: bool = False,
    baseline_comparison: Optional[dict] = None,
    preserve_previous_runs: bool = False,
    input_fn: Callable[[str], str] = input,
    provided_answers: Optional[Sequence[str]] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> FactoryRunResult:
    """Execute ForgeAI end-to-end on ANY brief and document folder."""
    def _progress(label: str, pct: float) -> None:
        if progress_callback:
            progress_callback(label, pct)

    now_utc = datetime.now(timezone.utc)
    run_id = f"run_{now_utc.strftime('%Y%m%d_%H%M%S')}"
    active_budget = budget or BudgetConfig()

    resolved_out: Optional[Path] = None
    if output_dir is not None:
        resolved_out = _resolve_non_overwriting_dir(Path(output_dir), run_id, preserve_previous_runs)

    cache_dir = (resolved_out / ".cache") if resolved_out else None
    llm = LLMClient(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        cache_dir=cache_dir,
        budget=active_budget,
    )
    valid_cfg, cfg_msg = llm.validate_config()
    if not valid_cfg:
        raise InvalidProviderConfigError(cfg_msg)

    run_config = RunConfig(
        run_id=run_id,
        timestamp_utc=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        provider=llm.provider,
        model=llm.model,
        base_url=llm.base_url or None,
        execution_mode=llm.execution_mode,
        enable_tournament=enable_tournament,
        use_llm_judge=use_llm_judge,
        strict_groundability_block=strict_groundability_block,
        min_eval_cases=min_eval_cases,
        budget=active_budget,
    )

    _progress("Loading & hashing input documents...", 0.10)
    docs_path = Path(docs_dir)
    docs, manifest = load_documents_with_manifest(docs_path)

    # Stage 1: Intake Interviewer (+ optional Human Checkpoint)
    _progress("Stage 1: Running Intake Interviewer...", 0.22)
    requirements = run_intake(
        brief=brief,
        docs_dir=docs_path,
        llm=llm,
        interactive=interactive,
        human_checkpoint=human_checkpoint,
        input_fn=input_fn,
        provided_answers=provided_answers,
    )

    # Stage 2: Groundability Guard (preserves original_must_answer!)
    _progress("Stage 2: Auditing Groundability Guard...", 0.35)
    groundability = check_groundability(requirements=requirements, docs=docs, llm=llm)
    safe_requirements = apply_groundability_guard(
        requirements=requirements,
        report=groundability,
        strict_block=strict_groundability_block,
    )

    # Stage 3: Initial Agent Definition
    _progress("Stage 3: Generating Initial Agent Definition...", 0.48)
    base_def = generate_agent_definition(
        requirements=safe_requirements,
        docs=docs,
        llm=llm,
        strategy_name="concise_baseline",
    )

    # Stage 4: Auto-generate >=20 document-grounded eval test cases
    _progress("Stage 4: Auto-generating Evaluation Set (>=20 cases)...", 0.60)
    eval_set = generate_eval_set(
        requirements=safe_requirements,
        docs=docs,
        llm=llm,
        min_cases=min_eval_cases,
        tools=base_def.tools,
    )

    # Optional Stretch Goal: Prompt Tournament (OFF by default)
    tournament_results: List[TournamentCandidate] = []
    if enable_tournament:
        _progress("Stretch Goal: Running 3-Candidate Prompt Tournament...", 0.70)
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
                    citation_validity_rate=cand_sc.citation_validity_rate,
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
        starting_def = best_candidate
        starting_sc = best_sc
    else:
        _progress("Stage 5: Evaluating Initial Definition (Iter 0)...", 0.72)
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

    # Stage 6: Mandatory Critic-Optimizer Loop (<=3 targeted iterations; golden eval_set passed as immutable tuple)
    _progress("Stage 6: Running Critic-Optimizer Loop (<=3 iterations)...", 0.85)
    frozen_eval_set = tuple(tc.model_copy(deep=True) for tc in eval_set)
    final_def, scorecards, logs = run_critic_optimizer(
        initial_definition=starting_def,
        eval_set=frozen_eval_set,
        docs_dir=docs_path,
        docs=docs,
        llm=llm,
        budget=llm.budget,
        initial_scorecard=starting_sc,
        use_llm_judge=use_llm_judge,
    )
    retained_sc = select_best_scorecard(scorecards)

    provider_label = f"{llm.provider} ({llm.model})" if llm.is_live else "deterministic_local"
    out_path: Optional[Path] = None
    if resolved_out is not None:
        _progress("Stage 7: Persisting Reproducible Artifacts & Honest Report...", 0.95)
        out_path = persist_run_artifacts(
            output_dir=resolved_out,
            brief=brief,
            requirements=safe_requirements,
            groundability=groundability,
            final_definition=final_def,
            eval_set=frozen_eval_set,
            scorecards=scorecards,
            logs=logs,
            tournament=tournament_results or None,
            budget_state=llm.state,
            baseline_comparison=baseline_comparison,
            provider_label=provider_label,
            run_config=run_config,
            document_manifest=manifest,
            initial_definition=starting_def,
        )

    _progress("Completed.", 1.0)
    return FactoryRunResult(
        run_config=run_config,
        document_manifest=manifest,
        requirements=safe_requirements,
        groundability=groundability,
        final_definition=final_def,
        eval_set=eval_set,
        scorecards=scorecards,
        retained_scorecard=retained_sc,
        iteration_logs=logs,
        tournament=tournament_results,
        budget_state=llm.state,
        output_dir=out_path,
    )
