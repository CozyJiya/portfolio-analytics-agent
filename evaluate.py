#!/usr/bin/env python3
"""Run the ground-truth questions through the agent and score the answers.

Examples:
    python evaluate.py                       # full run, writes results/eval_report.{json,md}
    python evaluate.py --ids 5 7 8 -v        # a subset, verbose
    python evaluate.py --repeat 3            # repeat each question to measure stability
    python evaluate.py --offline             # no LLM: only exposure questions can pass
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from portfolio_agent import PortfolioAgent
from portfolio_agent.config import get_settings
from portfolio_agent.database import Database
from portfolio_agent.evaluation import (
    FAIL,
    PARTIAL,
    PASS,
    Evaluator,
    summarise,
    write_json_report,
    write_markdown_report,
)
from portfolio_agent.sql_safety import SafeSQLExecutor

COLORS = {PASS: "\033[32m", PARTIAL: "\033[33m", FAIL: "\033[31m"}
RESET = "\033[0m"


def colour(verdict: str, enabled: bool) -> str:
    return f"{COLORS[verdict]}{verdict:<7}{RESET}" if enabled else f"{verdict:<7}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the portfolio agent against the ground truth.")
    parser.add_argument("--ground-truth", type=Path, default=None, help="Path to ground_truth_dataset.json")
    parser.add_argument("--ids", type=int, nargs="*", help="Only evaluate these question ids")
    parser.add_argument("--repeat", type=int, default=1, help="Run each question N times (stability)")
    parser.add_argument("--offline", action="store_true", help="Evaluate without calling Gemini")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Where to write reports")
    parser.add_argument("--show-answers", action="store_true", help="Print the agent's answers")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print SQL and comparison details")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    gt_path = args.ground_truth or settings.ground_truth_path
    questions = json.loads(Path(gt_path).read_text(encoding="utf-8"))["questions"]
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    if not questions:
        print("No questions selected.", file=sys.stderr)
        return 2

    agent = PortfolioAgent(settings=settings, use_llm=not args.offline)
    mode = "llm" if agent.llm else "offline"
    if mode == "offline":
        print("Running OFFLINE (no GEMINI_API_KEY or --offline): Text-to-SQL questions cannot pass.\n")
    executor = SafeSQLExecutor(Database.connect(read_only=True), max_rows=10_000)
    evaluator = Evaluator(agent, executor, settings.data_dir)
    tty = sys.stdout.isatty()

    results = []
    for item in questions:
        for run in range(args.repeat):
            r = evaluator.evaluate_question(item)
            results.append(r)
            tag = f"Q{r.id}" + (f".{run + 1}" if args.repeat > 1 else "")
            ratio = f" cost {r.efficiency_ratio:.2f}x" if r.efficiency_ratio else ""
            print(f"{colour(r.verdict, tty)} {tag:<6} [{r.type}/{r.difficulty}] {r.question}")
            print(f"        tool={','.join(r.tools_used) or '-'}  {r.latency_ms / 1000:.1f}s{ratio}  -> {r.reason}")
            if args.verbose and r.agent_sql:
                print("        agent SQL: " + " ".join(r.agent_sql.split()))
            if args.show_answers:
                print("        answer: " + r.answer.replace("\n", "\n                "))

    summary = summarise(results)
    meta = {
        "model": agent.llm.model if agent.llm else None,
        "mode": mode,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ground_truth": str(gt_path),
        "repeat": args.repeat,
    }
    write_json_report(args.output_dir / "eval_report.json", results, summary, meta)
    write_markdown_report(args.output_dir / "eval_report.md", results, summary, meta)

    print("\n" + "=" * 72)
    print(f"Accuracy:          {summary['pass']}/{summary['total']} PASS  "
          f"({summary['partial']} partial, {summary['fail']} fail)  = {summary['accuracy']:.0%}")
    print(f"Routing accuracy:  {summary['routing_accuracy']:.0%}")
    for qtype, s in summary["by_type"].items():
        print(f"  {qtype:<22} {s['pass']}/{s['total']} pass")
    for diff, s in summary["by_difficulty"].items():
        print(f"  {diff:<22} {s['pass']}/{s['total']} pass")
    if summary["median_sql_cost_ratio_vs_reference"]:
        print(f"Median SQL cost vs reference (SQLite VM steps): {summary['median_sql_cost_ratio_vs_reference']}x")
    print(f"Avg latency:       {summary['avg_latency_ms'] / 1000:.1f}s")
    print(f"Reports:           {args.output_dir / 'eval_report.md'}, {args.output_dir / 'eval_report.json'}")
    return 0 if summary["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
