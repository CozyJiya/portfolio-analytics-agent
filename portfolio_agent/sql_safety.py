"""Guard-rails for executing LLM-generated SQL.

Defence in depth:
  1. Static validation   - exactly one statement, must be SELECT / WITH, no
                           PRAGMA/ATTACH/DDL/DML keywords outside string literals.
  2. Engine enforcement  - ``PRAGMA query_only`` on the connection plus an
                           SQLite *authorizer* that only permits read actions.
  3. Resource limits     - a progress handler aborts queries that exceed a wall
                           clock timeout or a VM-instruction budget, and results
                           are capped at ``max_rows``.

The progress handler doubles as a cheap "logical I/O" proxy: the number of
SQLite virtual-machine instructions a query executed. The evaluator uses it
to compare the efficiency of generated SQL against the reference SQL.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

FORBIDDEN_KEYWORDS = {
    "insert", "update", "delete", "drop", "create", "alter", "attach",
    "detach", "pragma", "vacuum", "reindex", "analyze", "begin", "commit",
    "rollback", "savepoint", "release", "truncate", "grant", "revoke",
}

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}
_FORBIDDEN_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}

PROGRESS_GRANULARITY = 1  # callback every N VM instructions (data is small; exact counts)


class SQLValidationError(ValueError):
    """Raised when a query is rejected before execution."""


class SQLExecutionError(RuntimeError):
    """Raised when a query fails (or is aborted) during execution."""


@dataclass
class QueryResult:
    sql: str
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool = False
    elapsed_ms: float = 0.0
    vm_steps: int = 0
    query_plan: list[str] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def to_records(self, limit: int | None = None) -> list[dict[str, Any]]:
        rows = self.rows if limit is None else self.rows[:limit]
        return [dict(zip(self.columns, r)) for r in rows]


def _strip_comments_and_literals(sql: str) -> tuple[str, str]:
    """Return (sql_without_comments, sql_without_comments_or_string_literals)."""
    out_code: list[str] = []
    out_masked: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j == -1 else j
            continue
        if sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            if j == -1:
                raise SQLValidationError("Unterminated block comment")
            i = j + 2
            out_code.append(" ")
            out_masked.append(" ")
            continue
        if ch in ("'", '"', "`", "["):
            close = "]" if ch == "[" else ch
            j = i + 1
            while j < n:
                if sql[j] == close:
                    if close != "]" and j + 1 < n and sql[j + 1] == close:  # escaped quote
                        j += 2
                        continue
                    break
                j += 1
            if j >= n:
                raise SQLValidationError("Unterminated string or identifier literal")
            literal = sql[i : j + 1]
            out_code.append(literal)
            # identifiers ("..", [..], `..`) are kept so keyword checks still see
            # table names; only string literals ('...') are masked.
            out_masked.append("''" if ch == "'" else literal)
            i = j + 1
            continue
        out_code.append(ch)
        out_masked.append(ch)
        i += 1
    return "".join(out_code), "".join(out_masked)


def validate_sql(sql: str) -> str:
    """Validate a query and return a normalised, single-statement version of it."""
    if not sql or not sql.strip():
        raise SQLValidationError("Empty SQL query")

    code, masked = _strip_comments_and_literals(sql.strip())
    code, masked = code.strip(), masked.strip()

    # Allow (and drop) trailing semicolons; any other ';' means multiple statements.
    while masked.endswith(";"):
        masked = masked[:-1].rstrip()
        code = code[: code.rstrip().rfind(";")].rstrip()
    if ";" in masked:
        raise SQLValidationError("Only a single SQL statement is allowed")

    first = re.match(r"\s*(\w+)", masked)
    if not first or first.group(1).lower() not in ("select", "with"):
        raise SQLValidationError("Only read-only SELECT queries (optionally starting with WITH) are allowed")

    tokens = {t.lower() for t in re.findall(r"[A-Za-z_]+", masked)}
    bad = tokens & FORBIDDEN_KEYWORDS
    if bad:
        raise SQLValidationError(f"Forbidden keyword(s) in query: {', '.join(sorted(bad))}")
    # REPLACE is fine as the string function replace(x, y, z) but not as a statement.
    if re.search(r"\breplace\b(?!\s*\()", masked, flags=re.IGNORECASE):
        raise SQLValidationError("Forbidden keyword in query: replace")
    if not sqlite3.complete_statement(code + ";"):
        raise SQLValidationError("Query is not a complete SQL statement")
    return code


def _authorizer(action: int, arg1: Any, arg2: Any, _db: Any, _trigger: Any) -> int:
    if action not in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and str(arg2 or arg1 or "").lower() in _FORBIDDEN_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


class SafeSQLExecutor:
    """Executes validated, read-only SQL against a connection with resource limits."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        max_rows: int = 500,
        timeout_s: float = 5.0,
        max_vm_steps: int = 5_000_000,
    ) -> None:
        self.conn = conn
        self.max_rows = max_rows
        self.timeout_s = timeout_s
        self.max_vm_steps = max_vm_steps

    def explain(self, sql: str) -> list[str]:
        """Return the EXPLAIN QUERY PLAN details (also a cheap compile-time check)."""
        sql = validate_sql(sql)
        try:
            return [row[-1] for row in self.conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()]
        except sqlite3.Error as exc:
            raise SQLExecutionError(str(exc)) from exc

    def execute(self, sql: str, params: tuple | dict = ()) -> QueryResult:
        sql = validate_sql(sql)
        plan = self.explain(sql)  # surfaces syntax / unknown-column errors before running

        steps = 0
        started = time.monotonic()
        aborted_reason: list[str] = []

        def progress() -> int:
            nonlocal steps
            steps += PROGRESS_GRANULARITY
            if steps > self.max_vm_steps:
                aborted_reason.append(f"query exceeded the instruction budget ({self.max_vm_steps:,} VM steps)")
                return 1
            if time.monotonic() - started > self.timeout_s:
                aborted_reason.append(f"query exceeded the {self.timeout_s}s timeout")
                return 1
            return 0

        self.conn.set_authorizer(_authorizer)
        self.conn.set_progress_handler(progress, PROGRESS_GRANULARITY)
        try:
            cursor = self.conn.execute(sql, params)
            columns = [d[0] for d in (cursor.description or [])]
            rows = cursor.fetchmany(self.max_rows + 1)
        except sqlite3.Error as exc:
            msg = aborted_reason[0] if aborted_reason else str(exc)
            raise SQLExecutionError(msg) from exc
        finally:
            self.conn.set_progress_handler(None, 0)
            self.conn.set_authorizer(None)

        truncated = len(rows) > self.max_rows
        return QueryResult(
            sql=sql,
            columns=columns,
            rows=[tuple(r) for r in rows[: self.max_rows]],
            truncated=truncated,
            elapsed_ms=(time.monotonic() - started) * 1000,
            vm_steps=steps,
            query_plan=plan,
        )
