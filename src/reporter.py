"""Stage 7: Honest Reporting & Reproducible Artifact Persistence.

Persists complete reproducible run bundles:
- run_config.json (provider, model, execution mode, budget, timestamp)
- document_manifest.json (SHA-256 hashes, page/row counts, skipped/error notes)
- brief.txt
- requirements.json (preserving original_must_answer + unsupported_must_answer)
- groundability_report.json (3-state per-topic audit with page/chunk refs)
- agent_definition.json
- eval_set.yaml (with provenance)
- scorecard_iter*.yaml (with independent citation_validity_rate)
- iteration_logs.md (with diagnosis & retained/reverted decisions)
- REPORT.md (honest failure analysis — never fabricates deterministic token counts)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import yaml

from src.schemas import (
    AgentDefinition,
    BudgetState,
    DocumentManifest,
    GroundabilityReport,
    IterationLogEntry,
    RegressionReport,
    Requirements,
    RunConfig,
    Scorecard,
    TestCase,
    TournamentCandidate,
)


def save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def save_yaml(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def select_best_scorecard(scorecards: Sequence[Scorecard]) -> Scorecard:
    """Return the retained highest-performing scorecard."""
    return max(
        scorecards,
        key=lambda sc: (sc.pass_rate, sc.groundedness_rate + sc.correctness_rate, -sc.iteration),
    )


def render_iteration_logs_md(logs: Sequence[IterationLogEntry]) -> str:
    """Render Critic-Optimizer iteration history with diagnosis and retained/reverted status."""
    lines = [
        "# ForgeAI Critic-Optimizer Iteration Logs",
        "",
        "| Iter | Category | Targeted Tests | Change Applied | Before -> After | Delta | Decision | Latency (ms) |",
        "| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    if not logs:
        lines.append("| 0 | none | - | No optimization iterations needed. | - | 0.0% | retained | 0 |")
    else:
        for entry in logs:
            ids = ", ".join(entry.failures_addressed[:5])
            if len(entry.failures_addressed) > 5:
                ids += f" (+{len(entry.failures_addressed) - 5} more)"
            lines.append(
                f"| {entry.iteration} | `{entry.target_category}` | {ids or '-'} | "
                f"{entry.change_description} | {entry.score_before:.1%} -> {entry.score_after:.1%} | "
                f"{entry.delta:+.1%} | **{entry.decision}** | {entry.latency_ms:.1f} |"
            )

    lines.append("")
    lines.append("## Detailed Diagnosis & Audit per Iteration")
    lines.append("")
    for entry in logs:
        lines.append(f"### Iteration {entry.iteration} — `{entry.target_category}` (`{entry.decision}`)")
        if entry.original_failure:
            lines.append(f"- **Original Failure(s):** {entry.original_failure}")
        if entry.diagnosis:
            lines.append(f"- **Diagnosis:** {entry.diagnosis}")
        lines.append(f"- **Exact Change Applied:** {entry.change_description}")
        lines.append(f"- **Reason:** {entry.rationale}")
        lines.append(f"- **Tests Targeted:** {', '.join(entry.failures_addressed) or 'None'}")
        lines.append(
            f"- **Measured Impact:** {entry.score_before:.1%} -> {entry.score_after:.1%} ({entry.delta:+.1%}) "
            f"— **{entry.decision.upper()}**"
        )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def _scorecard_counts(sc: Scorecard) -> dict:
    """Compute exact numerators and denominators for every percentage metric."""
    ans = [c for c in sc.cases if not c.should_refuse]
    oos = [c for c in sc.cases if c.should_refuse]
    return {
        "pass": (sc.passed_cases, sc.total_cases),
        "grounded": (sum(1 for c in ans if c.grounded), len(ans)),
        "correct": (sum(1 for c in ans if c.correct), len(ans)),
        "citation": (sum(1 for c in sc.cases if c.citation_valid), sc.total_cases),
        "refusal": (sum(1 for c in oos if c.refusal_ok), len(oos)),
        "schema": (sum(1 for c in sc.cases if c.schema_ok), sc.total_cases),
    }


def _fmt_ratio(rate: float, num: int, den: int) -> str:
    return f"{rate:.1%} ({num}/{den})"


def render_honest_report_md(
    requirements: Requirements,
    groundability: GroundabilityReport,
    final_definition: AgentDefinition,
    scorecards: Sequence[Scorecard],
    logs: Sequence[IterationLogEntry],
    tournament: Optional[Sequence[TournamentCandidate]] = None,
    budget_state: Optional[BudgetState] = None,
    baseline_comparison: Optional[dict] = None,
    provider_label: str = "deterministic_local",
    run_config: Optional[RunConfig] = None,
) -> str:
    """Render an honest, evidence-backed REPORT.md with explicit numerator/denominator on every rate."""
    initial_sc = scorecards[0]
    final_sc = select_best_scorecard(scorecards)
    fc = _scorecard_counts(final_sc)
    remaining_failures = [c for c in final_sc.cases if not c.passed]
    reverted_note = (
        f" *(retained from Iter {final_sc.iteration}; later iteration(s) did not improve and were reverted)*"
        if final_sc.iteration != scorecards[-1].iteration
        else ""
    )

    lines = [
        f"# ForgeAI Quality Report — {final_definition.name}",
        "",
        "## 1. Executive Summary",
        f"- **Brief:** {requirements.brief}",
        f"- **Audience:** {requirements.audience}",
        f"- **Execution Mode:** `{provider_label}`",
        f"- **Selected Tools:** `{', '.join(final_definition.tools) if final_definition.tools else 'none (retrieval-only)'}`",
        f"- **Prompt Strategy:** `{final_definition.prompt_strategy}` (v{final_definition.version})",
        f"- **Initial Pass Rate (Iter 0):** **{_fmt_ratio(initial_sc.pass_rate, initial_sc.passed_cases, initial_sc.total_cases)}**",
        f"- **Final Retained Pass Rate (Iter {final_sc.iteration}):** **{_fmt_ratio(final_sc.pass_rate, final_sc.passed_cases, final_sc.total_cases)}**{reverted_note}",
        f"- **Independent Metrics:** Groundedness **{_fmt_ratio(final_sc.groundedness_rate, *fc['grounded'])}** | "
        f"Factual Correctness **{_fmt_ratio(final_sc.correctness_rate, *fc['correct'])}** | "
        f"Citation Validity **{_fmt_ratio(final_sc.citation_validity_rate, *fc['citation'])}** | "
        f"Refusal Accuracy **{_fmt_ratio(final_sc.refusal_accuracy, *fc['refusal'])}** | "
        f"Schema Compliance **{_fmt_ratio(final_sc.schema_compliance_rate, *fc['schema'])}**",
    ]
    if run_config:
        lines.append(f"- **Run ID / UTC Timestamp:** `{run_config.run_id}` ({run_config.timestamp_utc})")
    lines.append("")

    lines.extend([
        "## 2. Groundability Guard Audit (Stage 2)",
        f"- **Overall Groundable:** `{groundability.is_groundable}` (`recommended_action={groundability.recommended_action}`)",
        f"- **Supported ({len(groundability.supported_topics)}):** {', '.join(groundability.supported_topics) or 'None'}",
        f"- **Partially Supported ({len(groundability.partially_supported_topics)}):** {', '.join(groundability.partially_supported_topics) or 'None'}",
        f"- **Unsupported ({len(groundability.unsupported_topics)}):** {', '.join(groundability.unsupported_topics) or 'None'}",
        "",
        "| Topic | Status | Primary Document | Page/Chunk Refs | Recommended Action |",
        "| :--- | :---: | :--- | :--- | :--- |",
    ])
    for td in groundability.topic_details:
        refs = ", ".join(td.page_or_chunk_refs[:2]) or "-"
        lines.append(
            f"| {td.topic} | `{td.status}` | {td.document or '-'} | {refs} | `{td.recommended_action}` |"
        )
    lines.append("")

    if tournament:
        lines.append("## 3. Optional Prompt Tournament Comparison")
        lines.append("")
        lines.append("| Candidate Strategy | Pass Rate | Groundedness | Correctness | Citation Validity | Refusal Acc |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for cand in tournament:
            marker = " **(Winner)**" if cand.strategy == final_definition.prompt_strategy else ""
            lines.append(
                f"| `{cand.strategy}`{marker} | {cand.pass_rate:.1%} ({cand.passed_cases}/{cand.total_cases}) | "
                f"{cand.groundedness_rate:.1%} | {cand.correctness_rate:.1%} | "
                f"{cand.citation_validity_rate:.1%} | {cand.refusal_accuracy:.1%} |"
            )
        lines.append("")

    lines.append("## 4. Critic–Optimizer Progression")
    lines.append("")
    lines.append("| Iter | Pass Rate | Groundedness | Correctness | Citation Validity | Refusal Acc | Failures Breakdown |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for sc in scorecards:
        fb = ", ".join(f"{k}:{v}" for k, v in sorted(sc.failure_breakdown.items())) or "none"
        c = _scorecard_counts(sc)
        lines.append(
            f"| {sc.iteration} | {_fmt_ratio(sc.pass_rate, *c['pass'])} | "
            f"{_fmt_ratio(sc.groundedness_rate, *c['grounded'])} | "
            f"{_fmt_ratio(sc.correctness_rate, *c['correct'])} | "
            f"{_fmt_ratio(sc.citation_validity_rate, *c['citation'])} | "
            f"{_fmt_ratio(sc.refusal_accuracy, *c['refusal'])} | {fb} |"
        )
    lines.append("")

    if logs:
        lines.append("### Targeted Fixes Logged")
        for entry in logs:
            lines.append(
                f"- **Iter {entry.iteration} (`{entry.target_category}`, `{entry.decision}`):** "
                f"{entry.change_description} (*{entry.score_before:.1%} -> {entry.score_after:.1%}*, "
                f"targeted: {', '.join(entry.failures_addressed)})"
            )
        lines.append("")

    if budget_state:
        lines.append("## 5. Resource & Budget Accounting")
        if budget_state.execution_mode == "deterministic_local":
            lines.append("- **LLM Tokens Used:** `0` *(deterministic local mode — no external LLM calls)*")
            lines.append(f"- **Deterministic Local Operations:** {budget_state.deterministic_ops}")
        else:
            source_tag = (
                "provider-reported"
                if budget_state.usage_source == "provider_reported"
                else "estimated (provider omitted usage metadata)"
            )
            lines.append(
                f"- **LLM Tokens Used:** {budget_state.tokens_used:,} "
                f"(prompt: {budget_state.prompt_tokens:,}, completion: {budget_state.completion_tokens:,}; "
                f"source: `{source_tag}`)"
            )
            lines.append(f"- **Live LLM Calls:** {budget_state.llm_calls}")
        lines.append(f"- **Elapsed Wall Time:** {budget_state.elapsed_seconds:.2f}s")
        if budget_state.stopped_early:
            lines.append(f"- **Early Stopping Triggered:** {budget_state.stop_reason}")
        lines.append("")

    if baseline_comparison:
        lines.append("## 6. Factory vs. Hand-Written Human Baseline")
        lines.append("")
        lines.append("| System | Pass Rate | Groundedness | Correctness | Citation Validity | Refusal Acc |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        f_sc = baseline_comparison["factory"]
        h_sc = baseline_comparison["human"]
        lines.append(
            f"| **ForgeAI Generated** | {f_sc['pass_rate']:.1%} | {f_sc['groundedness_rate']:.1%} | "
            f"{f_sc['correctness_rate']:.1%} | {f_sc.get('citation_validity_rate', 1.0):.1%} | {f_sc['refusal_accuracy']:.1%} |"
        )
        lines.append(
            f"| **Human Hand-Written** | {h_sc['pass_rate']:.1%} | {h_sc['groundedness_rate']:.1%} | "
            f"{h_sc['correctness_rate']:.1%} | {h_sc.get('citation_validity_rate', 1.0):.1%} | {h_sc['refusal_accuracy']:.1%} |"
        )
        lines.append("")
        lines.append(f"- **Where Factory Wins:** {baseline_comparison.get('factory_wins_note', 'N/A')}")
        lines.append(f"- **Where Human Baseline Wins:** {baseline_comparison.get('human_wins_note', 'N/A')}")
        lines.append("")

    lines.append("## 7. Honest Remaining Failure Analysis")
    if not remaining_failures:
        lines.append(
            "> **Audit Caveat:** All auto-generated test cases passed on this run, which warrants "
            "caution — edge cases outside the generated eval set (paraphrases, conflicting multi-doc "
            "amendments, or small-model JSON variance) may still fail on live review."
        )
    else:
        lines.append(
            f"**{len(remaining_failures)} of {final_sc.total_cases} test cases still fail** "
            f"(Final Retained Pass Rate: **{final_sc.pass_rate:.1%}**). Every unresolved failure is documented below:"
        )
        lines.append("")
        lines.append("| Test ID | Category | Failure Type | Honest Root Cause |")
        lines.append("| :---: | :--- | :--- | :--- |")
        for c in remaining_failures:
            lines.append(
                f"| `{c.test_id}` | `{c.category}` | `{c.failure_category}` | {c.reason} |"
            )
        lines.append("")
        lines.append("### Known Limitations")
        lines.append(
            "- **Lexical retrieval ceiling:** Under-specified/ambiguous user queries without policy keywords can "
            "miss adjacent sections under pure BM25/TF-IDF retrieval."
        )
        lines.append(
            "- **Deterministic vs. live generative model gap:** Deterministic local mode validates orchestration, "
            "retrieval, tool sandboxing, and judging reproducibly, whereas live small models can introduce JSON "
            "formatting or paraphrasing variance (guarded by `extract_json` and deterministic citation checks)."
        )
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def persist_run_artifacts(
    output_dir: Path | str,
    brief: str,
    requirements: Requirements,
    groundability: GroundabilityReport,
    final_definition: AgentDefinition,
    eval_set: Sequence[TestCase],
    scorecards: Sequence[Scorecard],
    logs: Sequence[IterationLogEntry],
    tournament: Optional[Sequence[TournamentCandidate]] = None,
    budget_state: Optional[BudgetState] = None,
    baseline_comparison: Optional[dict] = None,
    provider_label: str = "deterministic_local",
    run_config: Optional[RunConfig] = None,
    document_manifest: Optional[DocumentManifest] = None,
    initial_definition: Optional[AgentDefinition] = None,
) -> Path:
    """Write the complete reproducible artifact bundle for a ForgeAI factory run."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    (out / "brief.txt").write_text(brief.strip() + "\n", encoding="utf-8")
    if run_config is not None:
        save_json(out / "run_config.json", run_config.model_dump())
    if document_manifest is not None:
        save_json(out / "document_manifest.json", document_manifest.model_dump())
    if initial_definition is not None:
        save_json(out / "initial_agent_definition.json", initial_definition.model_dump())

    save_json(out / "requirements.json", requirements.model_dump())
    save_json(out / "groundability_report.json", groundability.model_dump())
    save_json(out / "agent_definition.json", final_definition.model_dump())
    save_yaml(out / "eval_set.yaml", [tc.model_dump() for tc in eval_set])

    # Remove stale scorecard files from any older iteration count in explicit overwrite mode
    for old_sc in out.glob("scorecard_iter*.yaml"):
        old_sc.unlink(missing_ok=True)
    for sc in scorecards:
        save_yaml(out / f"scorecard_iter{sc.iteration}.yaml", sc.model_dump())

    if tournament:
        save_json(out / "prompt_tournament.json", [t.model_dump() for t in tournament])

    (out / "iteration_logs.md").write_text(render_iteration_logs_md(logs), encoding="utf-8")
    (out / "REPORT.md").write_text(
        render_honest_report_md(
            requirements=requirements,
            groundability=groundability,
            final_definition=final_definition,
            scorecards=scorecards,
            logs=logs,
            tournament=tournament,
            budget_state=budget_state,
            baseline_comparison=baseline_comparison,
            provider_label=provider_label,
            run_config=run_config,
        ),
        encoding="utf-8",
    )
    return out


def render_regression_report_md(report: RegressionReport) -> str:
    """Render Regression Mode diff report when documents change."""
    lines = [
        "# ForgeAI Regression Report",
        "",
        f"- **Baseline Pass Rate:** {report.baseline_pass_rate:.1%}",
        f"- **New Pass Rate:** {report.new_pass_rate:.1%}",
        f"- **Net Delta:** {report.delta:+.1%}",
        f"- **Regressed Cases:** {len(report.regressed_cases)} | **Newly Fixed:** {len(report.fixed_cases)} | "
        f"**Still Failing:** {len(report.unchanged_fail_cases)}",
        "",
    ]
    if report.regressed_cases:
        lines.append("## Regressions Detected (Previously Passed, Now Failing)")
        lines.append("| Test ID | Category | Question | New Failure Reason |")
        lines.append("| :---: | :--- | :--- | :--- |")
        for c in report.regressed_cases:
            lines.append(f"| `{c.test_id}` | `{c.category}` | {c.question} | {c.new_reason} |")
        lines.append("")
    else:
        lines.append("## Regressions Detected\nNone — no previously passing tests broke after the document update.\n")

    if report.fixed_cases:
        lines.append("## Newly Fixed Cases")
        for c in report.fixed_cases:
            lines.append(f"- `{c.test_id}` ({c.category}): {c.question}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"
