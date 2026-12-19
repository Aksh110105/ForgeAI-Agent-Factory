"""Stretch Goal: Regression Mode.

When underlying documents change, re-runs an existing eval_set.yaml against a newly
regenerated (or updated) AgentDefinition and reports exact per-case regressions,
newly fixed cases, and net pass-rate delta.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import yaml

from src.judge import evaluate_agent
from src.llm_client import LLMClient
from src.reporter import render_regression_report_md
from src.schemas import (
    AgentDefinition,
    RegressionCaseDiff,
    RegressionReport,
    Scorecard,
    TestCase,
)


def run_regression(
    eval_set_path: Path | str,
    baseline_scorecard_path: Path | str,
    new_definition_path: Path | str,
    updated_docs_dir: Path | str,
    output_report_path: Optional[Path | str] = None,
    provider: str = "local",
) -> RegressionReport:
    """Re-run old eval set against updated docs & definition and diff against baseline."""
    eval_raw = yaml.safe_load(Path(eval_set_path).read_text(encoding="utf-8"))
    eval_set = [TestCase.model_validate(item) for item in eval_raw]

    baseline_raw = yaml.safe_load(Path(baseline_scorecard_path).read_text(encoding="utf-8"))
    baseline_sc = Scorecard.model_validate(baseline_raw)

    new_def = AgentDefinition.model_validate(
        json.loads(Path(new_definition_path).read_text(encoding="utf-8"))
    )

    llm = LLMClient(provider=provider)
    new_sc = evaluate_agent(
        definition=new_def,
        eval_set=eval_set,
        docs_dir=updated_docs_dir,
        iteration=0,
        llm=llm,
    )

    baseline_map = {c.test_id: c for c in baseline_sc.cases}
    regressed: List[RegressionCaseDiff] = []
    fixed: List[RegressionCaseDiff] = []
    unchanged_fail: List[RegressionCaseDiff] = []

    for new_case in new_sc.cases:
        old_case = baseline_map.get(new_case.test_id)
        old_passed = old_case.passed if old_case else False
        old_reason = old_case.reason if old_case else "Not in baseline"

        if old_passed and not new_case.passed:
            regressed.append(
                RegressionCaseDiff(
                    test_id=new_case.test_id,
                    question=new_case.question,
                    category=new_case.category,
                    baseline_passed=True,
                    new_passed=False,
                    status="regressed",
                    baseline_reason=old_reason,
                    new_reason=new_case.reason,
                )
            )
        elif not old_passed and new_case.passed:
            fixed.append(
                RegressionCaseDiff(
                    test_id=new_case.test_id,
                    question=new_case.question,
                    category=new_case.category,
                    baseline_passed=False,
                    new_passed=True,
                    status="fixed",
                    baseline_reason=old_reason,
                    new_reason=new_case.reason,
                )
            )
        elif not old_passed and not new_case.passed:
            unchanged_fail.append(
                RegressionCaseDiff(
                    test_id=new_case.test_id,
                    question=new_case.question,
                    category=new_case.category,
                    baseline_passed=False,
                    new_passed=False,
                    status="unchanged_fail",
                    baseline_reason=old_reason,
                    new_reason=new_case.reason,
                )
            )

    report = RegressionReport(
        baseline_pass_rate=baseline_sc.pass_rate,
        new_pass_rate=new_sc.pass_rate,
        delta=round(new_sc.pass_rate - baseline_sc.pass_rate, 4),
        regressed_cases=regressed,
        fixed_cases=fixed,
        unchanged_fail_cases=unchanged_fail,
        total_cases=len(new_sc.cases),
    )

    if output_report_path is not None:
        out_p = Path(output_report_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(render_regression_report_md(report), encoding="utf-8")

    return report
