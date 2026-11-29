"""SQL query tool: safely executes the SQL that the LLM agent writes.

The LLM is the agent: it sees the user's question and the schema, writes the
SQL itself and calls this tool. The tool only validates and executes:

  1. Validate  - one read-only SELECT / WITH statement, no DDL/DML/PRAGMA,
                 compiled with EXPLAIN QUERY PLAN (``SafeSQLExecutor``).
  2. Execute   - read-only connection, timeout, instruction budget, row cap.
  3. Check     - automatic sanity notes go back with the rows (0 rows,
                 truncated results, all-NULL columns, duplicate rows) so the
                 agent can verify the result really answers the question and
                 fix + re-run its query if it doesn't.

Errors are returned to the agent as tool errors, so it can correct the query.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..sql_safety import SafeSQLExecutor, SQLExecutionError, SQLValidationError


@dataclass
class SQLToolResult:
    sql: str
    purpose: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    truncated: bool = False
    vm_steps: int = 0
    elapsed_ms: float = 0.0
    checks: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def for_llm(self, max_rows: int) -> dict[str, Any]:
        """Compact, JSON-serialisable view sent back to the agent model."""
        if not self.ok:
            return {
                "error": self.error,
                "sql": self.sql,
                "hint": "Fix the query and call query_database again.",
            }
        return {
            "sql": self.sql,
            "columns": self.columns,
            "row_count": len(self.rows),
            "rows": [dict(zip(self.columns, r)) for r in self.rows[:max_rows]],
            "rows_omitted": max(0, len(self.rows) - max_rows),
            "checks": self.checks
            or ["No automatic warnings. Still verify the result answers exactly what was asked."],
        }


def sanity_checks(columns: list[str], rows: list[tuple[Any, ...]], truncated: bool) -> list[str]:
    """Cheap automatic checks that help the agent judge whether a result is plausible."""
    notes: list[str] = []
    if not rows:
        notes.append(
            "0 rows returned. Check filter values against the data profile (values are "
            "case-sensitive) and join conditions. If 0 rows is genuinely correct, say so."
        )
        return notes
    if truncated:
        notes.append(f"Result truncated at {len(rows)} rows; aggregate or filter if you need all of it.")
    for i, col in enumerate(columns):
        if all(r[i] is None for r in rows):
            notes.append(f"Column '{col}' is NULL in every row - check the join or column choice.")
    if len(set(rows)) < len(rows):
        notes.append("Result contains duplicate rows - a join may be fanning out; consider GROUP BY / DISTINCT.")
    return notes


class SQLQueryTool:
    name = "query_database"

    def __init__(self, executor: SafeSQLExecutor) -> None:
        self.executor = executor

    def run(self, sql: str, purpose: str = "") -> SQLToolResult:
        result = SQLToolResult(sql=(sql or "").strip(), purpose=purpose)
        if not result.sql:
            result.error = "No SQL provided."
            return result
        try:
            qr = self.executor.execute(result.sql)
        except (SQLValidationError, SQLExecutionError) as exc:
            result.error = str(exc)
            return result
        result.sql, result.columns, result.rows = qr.sql, qr.columns, qr.rows
        result.truncated, result.vm_steps, result.elapsed_ms = qr.truncated, qr.vm_steps, qr.elapsed_ms
        result.checks = sanity_checks(qr.columns, qr.rows, qr.truncated)
        return result


def format_table(columns: list[str], rows: list[tuple[Any, ...]], max_rows: int = 25) -> str:
    """Render rows as a plain-text table for the CLI."""
    if not columns:
        return "(no columns)"

    def fmt(v: Any) -> str:
        if v is None:
            return "NULL"
        if isinstance(v, float):
            return f"{v:,.4f}".rstrip("0").rstrip(".") if abs(v) < 1e6 else f"{v:,.2f}"
        return str(v)

    shown = [[fmt(v) for v in r] for r in rows[:max_rows]]
    widths = [max(len(c), *(len(r[i]) for r in shown)) if shown else len(c) for i, c in enumerate(columns)]
    line = "  ".join(c.ljust(w) for c, w in zip(columns, widths))
    sep = "  ".join("-" * w for w in widths)
    body = ["  ".join(v.ljust(w) for v, w in zip(r, widths)) for r in shown]
    out = [line, sep, *body]
    if len(rows) > max_rows:
        out.append(f"... {len(rows) - max_rows} more rows")
    out.append(f"({len(rows)} row{'s' if len(rows) != 1 else ''})")
    return "\n".join(out)
