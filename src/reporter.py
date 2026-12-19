"""Stage 7: Honest Reporting & Artifact Persistence.

Saves agent_definition.json, requirements.json, groundability_report.json, eval_set.yaml,
per-iteration YAML scorecards, iteration_logs.md, and an honest REPORT.md that clearly
states what still fails and why (never claiming 100% when failures remain).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence

import yaml

from src.schemas import (
    AgentDefinition,
    BudgetState,
    GroundabilityReport,
    IterationLogEntry,
    RegressionReport,
    Requirements,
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


def render_iteration_logs_md(logs: Sequence[IterationLogEntry]) -> str:
    """Render Critic-Optimizer iteration history as a structured Markdown log."""
    lines = [
        "# ForgeAI Critic-Optimizer Iteration Logs",
        "",
        "| Iteration | Target Failure Category | Change Applied | Failures Addressed | Score Before -> After | Delta | Latency (ms) |",
        "| :---: | :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    if not logs:
        lines.append("| 0 | none | No optimization iterations needed. | - | - | 0.0% | 0 |")
    else:
        for entry in logs:
            ids = ", ".join(entry.failures_addressed[:6])
            if len(entry.failures_addressed) > 6:
                ids += f" (+{len(entry.failures_addressed) - 6} more)"
            lines.append(
                f"| {entry.iteration} | `{entry.target_category}` | {entry.change_description} | "
                f"{ids or '-'} | {entry.score_before:.1%} -> {entry.score_after:.1%} | "
                f"{entry.delta:+.1%} | {entry.latency_ms:.1f} |"
            )

    lines.append("")
    lines.append("## Detailed Rationale per Iteration")
    lines.append("")
    for entry in logs:
        lines.append(f"### Iteration {entry.iteration} — `{entry.target_category}`")
        lines.append(f"- **Change:** {entry.change_description}")
        lines.append(f"- **Why:** {entry.rationale}")
        lines.append(f"- **Targeted Cases:** {', '.join(entry.failures_addressed) or 'None'}")
        lines.append(
            f"- **Impact:** {entry.score_before:.1%} -> {entry.score_after:.1%} ({entry.delta:+.1%})"
        )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def render_honest_report_md(
    requirements: Requirements,
    groundability: GroundabilityReport,
    final_definition: AgentDefinition,
    scorecards: Sequence[Scorecard],
    logs: Sequence[IterationLogEntry],
    tournament: Optional[Sequence[TournamentCandidate]] = None,
    budget_state: Optional[BudgetState] = None,
    baseline_comparison: Optional[dict] = None,
    provider_label: str = "local",
) -> str:
    """Render an honest, evidence-backed REPORT.md highlighting remaining failures."""
    initial_sc = scorecards[0]
    # Use the best retained scorecard (matches final_definition when a later iteration regressed and was reverted)
    final_sc = max(scorecards, key=lambda sc: (sc.pass_rate, sc.groundedness_rate, sc.iteration))
    remaining_failures = [c for c in final_sc.cases if not c.passed]
    reverted_note = (
        f" *(retained from Iter {final_sc.iteration}; Iter {scorecards[-1].iteration} regressed and was reverted)*"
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
        f"- **Initial Pass Rate (Iter 0):** **{initial_sc.pass_rate:.1%}** ({initial_sc.passed_cases}/{initial_sc.total_cases})",
        f"- **Final Retained Pass Rate (Iter {final_sc.iteration}):** **{final_sc.pass_rate:.1%}** ({final_sc.passed_cases}/{final_sc.total_cases}){reverted_note}",
        f"- **Groundedness:** {final_sc.groundedness_rate:.1%} | **Correctness:** {final_sc.correctness_rate:.1%} | "
        f"**Refusal Accuracy:** {final_sc.refusal_accuracy:.1%} | **Schema Compliance:** {final_sc.schema_compliance_rate:.1%}",
        "",
        "## 2. Groundability Guard Audit (Stage 2)",
        f"- **Groundable:** `{groundability.is_groundable}` (`recommended_action={groundability.recommended_action}`)",
        f"- **Supported Topics ({len(groundability.supported_topics)}):** {', '.join(groundability.supported_topics) or 'None'}",
        f"- **Unsupported / Flagged Topics ({len(groundability.unsupported_topics)}):** {', '.join(groundability.unsupported_topics) or 'None'}",
    ]
    if groundability.issues:
        lines.append("- **Guard Actions Taken:** Unsupported topics were moved to `must_refuse` so the agent cannot hallucinate gaps:")
        for issue in groundability.issues:
            lines.append(f"  - {issue}")
    lines.append("")

    if tournament:
        lines.append("## 3. Prompt Tournament Comparison (Stretch Goal)")
        lines.append("")
        lines.append("| Candidate Strategy | Pass Rate | Groundedness | Correctness | Refusal Accuracy | Passed |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for cand in tournament:
            marker = " **(Winner)**" if cand.strategy == final_definition.prompt_strategy else ""
            lines.append(
                f"| `{cand.strategy}`{marker} | {cand.pass_rate:.1%} | {cand.groundedness_rate:.1%} | "
                f"{cand.correctness_rate:.1%} | {cand.refusal_accuracy:.1%} | {cand.passed_cases}/{cand.total_cases} |"
            )
        lines.append("")

    lines.append("## 4. Per-Iteration Scorecard Progression")
    lines.append("")
    lines.append("| Iteration | Pass Rate | Groundedness | Correctness | Refusal Acc | Failures Breakdown |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :--- |")
    for sc in scorecards:
        fb = ", ".join(f"{k}:{v}" for k, v in sorted(sc.failure_breakdown.items())) or "none"
        lines.append(
            f"| {sc.iteration} | {sc.pass_rate:.1%} ({sc.passed_cases}/{sc.total_cases}) | "
            f"{sc.groundedness_rate:.1%} | {sc.correctness_rate:.1%} | {sc.refusal_accuracy:.1%} | {fb} |"
        )
    lines.append("")

    if logs:
        lines.append("### Targeted Fixes Applied")
        for entry in logs:
            lines.append(
                f"- **Iter {entry.iteration} (`{entry.target_category}`):** {entry.change_description} "
                f"(*{entry.score_before:.1%} -> {entry.score_after:.1%}*, addressed: {', '.join(entry.failures_addressed)})"
            )
        lines.append("")

    if budget_state:
        lines.append("## 5. Budget & Resource Accounting (Stretch Goal)")
        lines.append(f"- **Estimated Tokens Used:** {budget_state.tokens_used:,}")
        lines.append(f"- **Elapsed Wall Time:** {budget_state.elapsed_seconds:.2f}s")
        lines.append(f"- **Model / Engine Calls:** {budget_state.llm_calls}")
        if budget_state.stopped_early:
            lines.append(f"- **Early Stopping Triggered:** {budget_state.stop_reason}")
        lines.append("")

    if baseline_comparison:
        lines.append("## 6. Factory vs. Hand-Written Human Baseline (Stretch Goal)")
        lines.append("")
        lines.append("| System | Pass Rate | Groundedness | Correctness | Refusal Accuracy |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        f_sc = baseline_comparison["factory"]
        h_sc = baseline_comparison["human"]
        lines.append(
            f"| **ForgeAI Generated** | {f_sc['pass_rate']:.1%} | {f_sc['groundedness_rate']:.1%} | "
            f"{f_sc['correctness_rate']:.1%} | {f_sc['refusal_accuracy']:.1%} |"
        )
        lines.append(
            f"| **Human Hand-Written** | {h_sc['pass_rate']:.1%} | {h_sc['groundedness_rate']:.1%} | "
            f"{h_sc['correctness_rate']:.1%} | {h_sc['refusal_accuracy']:.1%} |"
        )
        lines.append("")
        lines.append(f"- **Where Factory Wins:** {baseline_comparison.get('factory_wins_note', 'N/A')}")
        lines.append(f"- **Where Human Baseline Wins:** {baseline_comparison.get('human_wins_note', 'N/A')}")
        lines.append("")

    lines.append("## 7. Honest Remaining Failure Analysis")
    if not remaining_failures:
        lines.append(
            "> **Audit Caveat:** All auto-generated test cases passed on this run, which warrants "
            "caution — edge cases outside the generated test set (e.g., adversarial paraphrases, "
            "implicit negation, or subtle numerical reasoning across 3+ documents) may still fail "
            "on an unseen small open model."
        )
    else:
        lines.append(
            f"**{len(remaining_failures)} of {final_sc.total_cases} test cases still fail** "
            f"(Final Pass Rate: **{final_sc.pass_rate:.1%}**). Rather than masking these gaps, "
            "each unresolved failure is documented below:"
        )
        lines.append("")
        lines.append("| Test ID | Category | Failure Type | Honest Root Cause |")
        lines.append("| :---: | :--- | :--- | :--- |")
        for c in remaining_failures:
            lines.append(
                f"| `{c.test_id}` | `{c.category}` | `{c.failure_category}` | {c.reason} |"
            )
        lines.append("")
        lines.append("### Known Limitations & Next Engineering Steps")
        lines.append(
            "- **Ambiguous / under-specified phrasing:** Terse user queries without explicit policy "
            "keywords can retrieve adjacent sections or miss secondary caveats under lexical/BM25 retrieval."
        )
        lines.append(
            "- **Small-model synthesis variance:** When running on a small open model (e.g. 3B–8B via Ollama/Groq), "
            "strict JSON adherence and multi-document arithmetic can still drop occasional facts; deterministic "
            "tool dispatch and citation verification catch these rather than letting them pass silently."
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
    provider_label: str = "local",
) -> Path:
    """Write the complete auditable artifact bundle for a ForgeAI factory run."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    (out / "brief.txt").write_text(brief.strip() + "\n", encoding="utf-8")
    save_json(out / "requirements.json", requirements.model_dump())
    save_json(out / "groundability_report.json", groundability.model_dump())
    save_json(out / "agent_definition.json", final_definition.model_dump())
    save_yaml(out / "eval_set.yaml", [tc.model_dump() for tc in eval_set])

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
        ),
        encoding="utf-8",
    )
    return out


def render_regression_report_md(report: RegressionReport) -> str:
    """Render Regression Mode diff report when documents change (Stretch Goal)."""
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
