"""The Portfolio Agent: the LLM (Google Gemini) *is* the agent.

For every question the LLM receives the user's question as asked, together with
the database schema, a profile of the actual data values and any entities
recognised in the question. It then works in a tool-use loop:

  1. writes a SQL query itself and runs it with ``query_database(sql)``
     (validated and executed read-only by ``SQLQueryTool``);
  2. checks the returned rows - plus automatic sanity notes - against what the
     user asked (filters, shape, plausibility) and fixes + re-runs the query if
     anything is off;
  3. for sector exposure, calls ``calculate_sector_exposure(portfolio)``;
  4. answers in natural language.

Every tool call is recorded in ``AgentResponse.tool_invocations`` so the CLI /
UI can show the SQL and the evaluator can grade the final query's result.

Without an API key (or if Gemini is unavailable) the agent degrades to a
deterministic keyword router: exposure questions still work end-to-end, while
database questions return a clear "needs an API key" message.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any

from .catalog import Catalog, PortfolioResolutionError
from .config import Settings, get_settings
from .database import Database
from .llm import LLMClient, LLMError, Message, ToolResult, ToolSpec, build_llm_client
from .sql_safety import SafeSQLExecutor
from .tools import ExposureCalculator, SQLQueryTool, format_exposure, format_table

logger = logging.getLogger(__name__)

SQL_TOOL = "query_database"
EXPOSURE_TOOL = "calculate_sector_exposure"

AGENT_SYSTEM_PROMPT = """\
You are PL Capital's portfolio analytics agent. You answer questions about the firm's portfolios
by querying its SQLite database yourself, and with a calculator tool for sector exposure. Never
invent numbers: every figure in your answer must come from a tool result.

## Tools
- {sql_tool}(sql, purpose): runs ONE read-only SQLite query that you write against the schema
  below. Returns the rows plus automatic "checks" (e.g. 0 rows, NULL columns, duplicates).
- {exposure_tool}(portfolio): the sector exposure / sector allocation / sector breakdown of ONE
  portfolio, from its equity holdings (bonds excluded), normalised to 100%. Always use this tool
  for a portfolio's sector exposures instead of computing them in SQL. Call it once per portfolio.

## How to work
1. Work out exactly what the user asked: which entities and filters, which measures, and what
   shape the answer should have (one number, a list, a table, a ranking).
2. Write a query that returns exactly that - no extra breakdowns, rows or columns the user did not
   ask for. If you are unsure about stored values, you may run a small exploratory query first.
3. Verify the result before answering. Does it apply every filter in the question? Is the shape
   right (a single total is one row)? Are the numbers plausible - row count, units, NULLs,
   duplicates? Read the "checks" field. If anything is off, fix the SQL and run it again.
4. The last query you run must be the one whose result answers the question.
5. Questions needing both tools (e.g. "sector exposures of our largest fund by AUM"): run the
   query first, then call {exposure_tool} with what you learned.
6. Not about portfolio data: say briefly what you can help with and call no tool.

## SQL rules
- SQLite dialect. One SELECT statement per call (CTEs with WITH are fine). Never modify data.
- Use only tables and columns in the schema. Filter with the exact values listed in the data
  profile (case-sensitive, e.g. status = 'Active').
- Return human-readable identifiers (names, symbols, company names) rather than bare ids.
- Give computed columns clear snake_case aliases (e.g. avg_price, total_value).
- Use LIMIT only when the question asks for a number of rows ("top 5"). Order rankings and
  "top N" by the ranked measure, descending.
- Percentages on a 0-100 scale rounded to 2 decimals with ROUND(x, 2); use REAL arithmetic for
  ratios (CAST(... AS REAL)) to avoid integer division.
- Holdings by sector: join holdings -> securities -> sectors. Bonds have no sector.

## Answer
Lead with the direct answer in plain English, concisely. Include the key numbers (money like
$25,000,000; percentages with 2 decimals). For up to ~15 rows include them all as a compact
markdown table or list. If you could not answer, say why plainly.

{schema}
"""

TOOL_SPECS = [
    ToolSpec(
        name=SQL_TOOL,
        description="Run one read-only SQLite SELECT query against the portfolio database and get "
        "the rows back, plus automatic sanity checks on the result.",
        parameters={
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "A single SQLite SELECT (or WITH ... SELECT) query."},
                "purpose": {"type": "string", "description": "One short sentence: what this query is for."},
            },
            "required": ["sql", "purpose"],
        },
    ),
    ToolSpec(
        name=EXPOSURE_TOOL,
        description="Calculate the percentage exposure to each sector for one portfolio, using "
        "holding weights of its equity holdings (bonds excluded).",
        parameters={
            "type": "object",
            "properties": {
                "portfolio": {
                    "type": "string",
                    "description": "Portfolio name (preferably exact) or numeric portfolio_id.",
                }
            },
            "required": ["portfolio"],
        },
    ),
]

_EXPOSURE_PATTERN = re.compile(
    r"\b(sector\s+(exposures?|breakdown|allocation|weights?|mix|split|concentration)|"
    r"exposures?|allocation\s+by\s+sector)\b",
    re.IGNORECASE,
)


NEEDS_LLM = "Database questions need Gemini: set GEMINI_API_KEY."


@dataclass
class ToolInvocation:
    name: str
    args: dict[str, Any]
    output: dict[str, Any] | None = None
    error: str | None = None
    elapsed_ms: float = 0.0
    display: str = ""  # human-readable rendering for the CLI / UI
    result: Any = None  # full typed result (SQLToolResult / ExposureResult), never sent to the LLM


@dataclass
class AgentResponse:
    question: str
    answer: str
    tool_invocations: list[ToolInvocation] = field(default_factory=list)
    mode: str = "llm"  # "llm" | "offline" | "fallback"
    llm_calls: int = 0
    elapsed_ms: float = 0.0
    error: str | None = None
    cached: bool = False

    @property
    def tools_used(self) -> list[str]:
        return [t.name for t in self.tool_invocations]

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "mode": self.mode,
            "tools_used": self.tools_used,
            "tool_invocations": [
                {"name": t.name, "args": t.args, "output": t.output, "error": t.error, "elapsed_ms": round(t.elapsed_ms, 1)}
                for t in self.tool_invocations
            ],
            "llm_calls": self.llm_calls,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "error": self.error,
            "cached": self.cached,
        }


class PortfolioAgent:
    def __init__(
        self,
        llm: LLMClient | None = None,
        conn: sqlite3.Connection | None = None,
        settings: Settings | None = None,
        use_llm: bool = True,
        cache_size: int = 128,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_connection = conn or Database.connect(read_only=True)
        if llm is None and use_llm:
            llm = build_llm_client(self.settings)
        self.llm = llm if use_llm else None

        self.catalog = Catalog(self.db_connection)
        self.executor = SafeSQLExecutor(
            self.db_connection,
            max_rows=self.settings.sql_max_rows,
            timeout_s=self.settings.sql_timeout_s,
            max_vm_steps=self.settings.sql_max_vm_steps,
        )
        self.sql_tool = SQLQueryTool(self.executor)
        self.exposure_tool = ExposureCalculator(self.db_connection, self.catalog)
        # Static per agent (schema + data profile), so providers can cache it across questions.
        self._system_prompt = AGENT_SYSTEM_PROMPT.format(
            sql_tool=SQL_TOOL,
            exposure_tool=EXPOSURE_TOOL,
            schema=self.catalog.schema_prompt(),
        )
        self._cache: OrderedDict[str, AgentResponse] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()  # one question at a time per agent / connection

    # ------------------------------------------------------------------ tools
    def run_tool(self, name: str, args: dict[str, Any]) -> ToolInvocation:
        inv = ToolInvocation(name=name, args=dict(args))
        started = time.monotonic()
        try:
            if name == SQL_TOOL:
                res = self.sql_tool.run(str(args.get("sql", "")), str(args.get("purpose", "")))
                inv.output = res.for_llm(self.settings.rows_shown_to_llm)
                inv.result = res
                if res.ok:
                    checks = "".join(f"\n  check: {c}" for c in res.checks)
                    inv.display = f"SQL:\n{res.sql}\n\n{format_table(res.columns, res.rows)}{checks}"
                else:
                    inv.error = res.error
                    inv.display = f"SQL:\n{res.sql}\n\nError: {res.error}"
            elif name == EXPOSURE_TOOL:
                exp = self.exposure_tool.calculate(args.get("portfolio", ""))
                inv.output = exp.to_dict()
                inv.result = exp
                inv.display = format_exposure(exp)
            else:
                raise ValueError(f"Unknown tool '{name}'")
        except PortfolioResolutionError as exc:
            inv.error = str(exc)
            inv.output = {"error": str(exc), "known_portfolios": exc.candidates or self.catalog.names()}
            inv.display = f"Error: {exc}"
        except Exception as exc:  # tool errors are reported to the model, never crash the agent
            logger.exception("Tool %s failed", name)
            inv.error = f"{type(exc).__name__}: {exc}"
            inv.output = {"error": inv.error}
            inv.display = f"Error: {inv.error}"
        inv.elapsed_ms = (time.monotonic() - started) * 1000
        logger.info("tool=%s args=%s error=%s (%.0f ms)", name, args, inv.error, inv.elapsed_ms)
        return inv

    # ------------------------------------------------------------------ public
    def answer_question(self, question: str) -> str:
        """Convenience wrapper returning only the answer text."""
        return self.ask(question).answer

    def ask(self, question: str, use_cache: bool = True) -> AgentResponse:
        question = (question or "").strip()
        if not question:
            return AgentResponse(question=question, answer="Please ask a question.", error="empty_question")
        if len(question) > self.settings.max_question_chars:
            return AgentResponse(
                question=question[:80] + "...",
                answer=f"Questions are limited to {self.settings.max_question_chars} characters.",
                error="question_too_long",
            )

        key = re.sub(r"\s+", " ", question.casefold())
        if use_cache:
            with self._lock:
                if key in self._cache:
                    self._cache.move_to_end(key)
                    return replace(self._cache[key], cached=True)

        started = time.monotonic()
        with self._lock:
            if self.llm is None:
                response = self._answer_offline(question, mode="offline")
            else:
                try:
                    response = self._answer_with_llm(question)
                except LLMError as exc:
                    logger.error("LLM failure, falling back to keyword routing: %s", exc)
                    response = self._answer_offline(question, mode="fallback")
                    response.error = str(exc)
        response.elapsed_ms = (time.monotonic() - started) * 1000

        if use_cache and response.error is None:
            with self._lock:
                self._cache[key] = response
                if len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return response

    # --------------------------------------------------------------- LLM agent
    def _user_turn(self, question: str) -> str:
        """The question exactly as asked, plus entity hints found by the catalog."""
        links = self.catalog.link_entities(question)
        if not links:
            return question
        hints = "\n".join(f"- {l.render()}" for l in links)
        return f"{question}\n\n(Entities recognised in this question - use these exact values:\n{hints})"

    def _answer_with_llm(self, question: str) -> AgentResponse:
        response = AgentResponse(question=question, answer="", mode="llm")
        messages: list[Message] = [Message(role="user", text=self._user_turn(question))]

        for _step in range(self.settings.max_agent_steps):
            reply = self.llm.chat(self._system_prompt, messages, TOOL_SPECS)
            response.llm_calls += 1
            if not reply.tool_calls:
                response.answer = (reply.text or "").strip() or self._summarise(response)
                return response

            messages.append(reply.as_message())
            results: list[ToolResult] = []
            for call in reply.tool_calls:
                inv = self.run_tool(call.name, call.args)
                response.tool_invocations.append(inv)
                results.append(ToolResult(name=call.name, call_id=call.id, content=inv.output or {}))
            messages.append(Message(role="tool", tool_results=results))

        response.answer = self._summarise(response)
        response.error = "max_steps_reached"
        return response

    # --------------------------------------------------------- offline routing
    def route_offline(self, question: str) -> tuple[str, dict[str, Any]] | None:
        """Deterministic keyword routing used without an LLM."""
        if _EXPOSURE_PATTERN.search(question):
            links = [l for l in self.catalog.link_entities(question) if l.table == "portfolios"]
            if len(links) == 1:
                return EXPOSURE_TOOL, {"portfolio": links[0].value}
            try:
                p = self.catalog.resolve_portfolio(question)
                return EXPOSURE_TOOL, {"portfolio": p.portfolio_name}
            except PortfolioResolutionError:
                return None
        return SQL_TOOL, {"question": question}

    def _answer_offline(self, question: str, mode: str) -> AgentResponse:
        response = AgentResponse(question=question, answer="", mode=mode)
        route = self.route_offline(question)
        if route is None:
            response.answer = (
                "I couldn't tell which portfolio you mean. Known portfolios: " + ", ".join(self.catalog.names())
            )
            return response
        tool, args = route
        if tool == SQL_TOOL:  # writing SQL needs the LLM
            inv = ToolInvocation(name=SQL_TOOL, args=args, error=NEEDS_LLM, display=NEEDS_LLM)
        else:
            inv = self.run_tool(tool, args)
        response.tool_invocations.append(inv)
        response.answer = self._summarise(response)
        response.error = inv.error
        return response

    @staticmethod
    def _summarise(response: AgentResponse) -> str:
        if not response.tool_invocations:
            return "I wasn't able to answer that."
        return "\n\n".join(inv.display for inv in response.tool_invocations)
