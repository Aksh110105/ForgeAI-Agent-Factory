"""ForgeAI Unified CLI (Factory Runner, Health Check, Generic Chat CLI, and Regression Mode)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.factory import run_factory
from src.llm_client import LLMClient
from src.regression import run_regression
from src.runner import AgentRunnerSession
from src.schemas import BudgetConfig


def cmd_health(args: argparse.Namespace) -> int:
    llm = LLMClient(provider=args.provider, model=args.model, base_url=args.base_url)
    res = llm.health_check()
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


def cmd_run(args: argparse.Namespace) -> int:
    brief = args.brief
    if args.brief_file:
        brief = Path(args.brief_file).read_text(encoding="utf-8").strip()
    if not brief:
        print("Error: Provide --brief or --brief-file.", file=sys.stderr)
        return 1

    budget = BudgetConfig(
        max_tokens=args.max_tokens,
        max_latency_seconds=args.max_seconds,
        max_iterations=min(3, args.max_iterations),
    )
    result = run_factory(
        brief=brief,
        docs_dir=args.docs,
        output_dir=args.out,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        interactive=args.interactive,
        human_checkpoint=args.human_checkpoint,
        enable_tournament=args.tournament and not args.no_tournament,
        strict_groundability_block=args.strict_groundability,
        min_eval_cases=args.min_cases,
        budget=budget,
        use_llm_judge=args.llm_judge,
        preserve_previous_runs=args.preserve_runs,
    )
    init_sc = result.scorecards[0]
    final_sc = result.retained_scorecard
    print(f"\n[ForgeAI] Completed: {result.final_definition.name}")
    print(f"  Execution mode : {result.run_config.execution_mode}")
    print(f"  Tools attached : {result.final_definition.tools or ['none']}")
    print(f"  Prompt strategy: {result.final_definition.prompt_strategy} (v{result.final_definition.version})")
    print(f"  Eval cases     : {final_sc.total_cases}")
    print(
        f"  Optimization   : Iter 0 {init_sc.pass_rate:.1%} -> "
        f"Retained Iter {final_sc.iteration} {final_sc.pass_rate:.1%} "
        f"({final_sc.passed_cases}/{final_sc.total_cases})"
    )
    print(
        f"  Metrics        : Grounded={final_sc.groundedness_rate:.1%} | "
        f"Correct={final_sc.correctness_rate:.1%} | "
        f"CitationValid={final_sc.citation_validity_rate:.1%} | "
        f"RefusalAcc={final_sc.refusal_accuracy:.1%}"
    )
    print(f"  LLM Tokens     : {result.budget_state.tokens_used} (calls={result.budget_state.llm_calls})")
    if result.output_dir:
        print(f"  Artifacts saved: {result.output_dir}")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    session = AgentRunnerSession(args.definition, args.docs, provider=args.provider)
    print(f"\n=== ForgeAI Chat Runner: {session.definition.name} ===")
    print(f"Tools enabled: {session.definition.tools or ['none (retrieval-only)']}")
    print("Type 'exit' or 'quit' to stop.\n")

    history = []
    if args.query:
        resp = session.chat(args.query)
        print(f"Agent: {resp.answer}")
        print(f"Sources: {resp.sources} | Citations: {resp.citations} | Refused: {resp.refused} | Tools: {[t.tool_name for t in resp.tool_calls]}")
        return 0

    while True:
        try:
            user_msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break
        if not user_msg:
            continue
        if user_msg.lower() in {"exit", "quit", "q"}:
            break
        resp = session.chat(user_msg, history=history)
        history.append(f"User: {user_msg}")
        history.append(f"Agent: {resp.answer}")
        print(f"\nAgent: {resp.answer}")
        if resp.sources:
            print(f"  Sources  : {', '.join(resp.sources)}")
        if resp.citations:
            print(f"  Citations: {', '.join(resp.citations)}")
        if resp.tool_calls:
            print(f"  Tools    : {', '.join(t.tool_name for t in resp.tool_calls)}")
        if resp.refused:
            print("  [REFUSED : Out-of-scope or unsupported by documents]")
        print()
    return 0


def cmd_regress(args: argparse.Namespace) -> int:
    report = run_regression(
        eval_set_path=args.eval_set,
        baseline_scorecard_path=args.baseline,
        new_definition_path=args.definition,
        updated_docs_dir=args.docs,
        output_report_path=args.out,
        provider=args.provider,
    )
    print(
        f"[ForgeAI Regression] Baseline: {report.baseline_pass_rate:.1%} -> "
        f"New: {report.new_pass_rate:.1%} ({report.delta:+.1%}) | "
        f"Regressed: {len(report.regressed_cases)} | Fixed: {len(report.fixed_cases)}"
    )
    if args.out:
        print(f"  Report written to: {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forgeai", description="ForgeAI — The Agent That Builds Agents")
    sub = parser.add_subparsers(dest="command", required=True)

    p_health = sub.add_parser("health", help="Check configured LLM provider connectivity and model availability")
    p_health.add_argument("--provider", choices=["local", "ollama", "openai"], default="local")
    p_health.add_argument("--model", type=str, default=None)
    p_health.add_argument("--base-url", type=str, default=None)
    p_health.set_defaults(func=cmd_health)

    p_run = sub.add_parser("run", help="Run the full ForgeAI pipeline on a brief + docs folder")
    p_run.add_argument("--brief", type=str, default="", help="One-paragraph agent brief")
    p_run.add_argument("--brief-file", type=str, default="", help="Path to a brief.txt file")
    p_run.add_argument("--docs", type=str, required=True, help="Path to document folder")
    p_run.add_argument("--out", type=str, required=True, help="Output directory for artifacts")
    p_run.add_argument("--provider", choices=["local", "ollama", "openai"], default="local")
    p_run.add_argument("--model", type=str, default=None)
    p_run.add_argument("--base-url", type=str, default=None)
    p_run.add_argument("--interactive", action="store_true", help="Run interactive CLI intake interview")
    p_run.add_argument("--human-checkpoint", action="store_true", help="Pause for human approval/editing of requirements")
    p_run.add_argument("--tournament", action="store_true", help="Enable optional 3-candidate Prompt Tournament (OFF by default)")
    p_run.add_argument("--no-tournament", action="store_true", help="Explicitly disable Prompt Tournament")
    p_run.add_argument("--strict-groundability", action="store_true", help="Abort if any topic is ungrounded")
    p_run.add_argument("--preserve-runs", action="store_true", help="Create a timestamped subdirectory if --out is non-empty")
    p_run.add_argument("--min-cases", type=int, default=24)
    p_run.add_argument("--max-iterations", type=int, default=3)
    p_run.add_argument("--max-tokens", type=int, default=25000)
    p_run.add_argument("--max-seconds", type=float, default=180.0)
    p_run.add_argument("--llm-judge", action="store_true", help="Enable secondary bias-defended LLM judge")
    p_run.set_defaults(func=cmd_run)

    p_chat = sub.add_parser("chat", help="Launch interactive CLI chat for any agent_definition.json")
    p_chat.add_argument("--definition", type=str, required=True)
    p_chat.add_argument("--docs", type=str, required=True)
    p_chat.add_argument("--provider", choices=["local", "ollama", "openai"], default="local")
    p_chat.add_argument("--query", type=str, default="", help="Run a single query and exit")
    p_chat.set_defaults(func=cmd_chat)

    p_reg = sub.add_parser("regress", help="Run Regression Mode against updated documents")
    p_reg.add_argument("--eval-set", type=str, required=True)
    p_reg.add_argument("--baseline", type=str, required=True)
    p_reg.add_argument("--definition", type=str, required=True)
    p_reg.add_argument("--docs", type=str, required=True)
    p_reg.add_argument("--out", type=str, default="regression_report.md")
    p_reg.add_argument("--provider", choices=["local", "ollama", "openai"], default="local")
    p_reg.set_defaults(func=cmd_regress)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
