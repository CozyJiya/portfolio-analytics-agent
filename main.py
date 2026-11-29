#!/usr/bin/env python3
"""Command-line interface for the Portfolio Analytics Agent.

Examples:
    python main.py                                   # interactive REPL
    python main.py "How many portfolios do we have?" # one-shot question
    python main.py --json "Sector exposure of the Tech Innovation Fund"
    python main.py --offline "Sector exposures for international equity"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from portfolio_agent import PortfolioAgent
from portfolio_agent.config import get_settings

BANNER = """\
Portfolio Analytics Agent  -  ask about portfolios, holdings, sectors, AUM, performance...
Commands: :tools (toggle tool trace)  :quit
"""


def print_response(resp, show_tools: bool) -> None:
    # Offline answers are just the tool output; don't print it twice.
    if show_tools and resp.answer != "\n\n".join(i.display for i in resp.tool_invocations):
        for inv in resp.tool_invocations:
            print(f"\n── tool: {inv.name}({json.dumps(inv.args)})  [{inv.elapsed_ms:.0f} ms]")
            print(inv.display)
        if resp.tool_invocations:
            print("──")
    print(f"\n{resp.answer}\n")
    meta = [f"mode={resp.mode}", f"{resp.elapsed_ms / 1000:.1f}s"]
    if resp.cached:
        meta.append("cached")
    if resp.error:
        meta.append(f"note: {resp.error}")
    print(f"[{' · '.join(meta)}]")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the portfolio analytics agent a question.")
    parser.add_argument("question", nargs="*", help="Question to ask (omit for interactive mode)")
    parser.add_argument("--offline", action="store_true", help="Do not call Gemini (keyword routing only)")
    parser.add_argument("--json", action="store_true", help="Print the full response as JSON")
    parser.add_argument("--no-tools", action="store_true", help="Hide the tool trace (SQL, tables)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = get_settings()
    agent = PortfolioAgent(settings=settings, use_llm=not args.offline)
    if agent.llm is None and not args.offline:
        print("Note: GEMINI_API_KEY not set - running offline (exposure questions only).", file=sys.stderr)

    show_tools = not args.no_tools
    if args.question:
        resp = agent.ask(" ".join(args.question))
        if args.json:
            print(json.dumps(resp.to_dict(), indent=2, default=str))
        else:
            print_response(resp, show_tools)
        return 0 if resp.error is None else 1

    print(BANNER)
    if agent.llm is not None:
        print(f"Model: {agent.llm.model}\n")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question in (":q", ":quit", "exit", "quit"):
            return 0
        if question == ":tools":
            show_tools = not show_tools
            print(f"tool trace {'on' if show_tools else 'off'}")
            continue
        print_response(agent.ask(question), show_tools)


if __name__ == "__main__":
    sys.exit(main())
