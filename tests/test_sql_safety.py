import pytest

from portfolio_agent.sql_safety import (
    SafeSQLExecutor,
    SQLExecutionError,
    SQLValidationError,
    validate_sql,
)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM portfolios",
        "SELECT COUNT(*) FROM portfolios;",
        "  -- comment\nSELECT portfolio_name FROM portfolios WHERE status = 'Active';  ",
        "WITH x AS (SELECT 1 AS a) SELECT a FROM x",
        "SELECT replace(portfolio_name, 'Fund', '') FROM portfolios",
        "SELECT 'a; DROP TABLE x' AS s",  # keywords / semicolons inside literals are fine
    ],
)
def test_valid_queries_pass(sql):
    assert validate_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "DROP TABLE portfolios",
        "DELETE FROM portfolios",
        "UPDATE portfolios SET total_aum = 0",
        "INSERT INTO sectors VALUES (99, 'x', 'y', 'z')",
        "SELECT 1; DROP TABLE portfolios",
        "SELECT 1; SELECT 2",
        "PRAGMA table_info(portfolios)",
        "ATTACH DATABASE 'x.db' AS x",
        "WITH x AS (SELECT 1) DELETE FROM portfolios",
        "WITH x AS (SELECT 1) REPLACE INTO sectors VALUES (1,'a','b','c')",
        "SELECT * FROM portfolios /* unterminated",
        "SELECT 'unterminated",
    ],
)
def test_dangerous_or_invalid_queries_rejected(sql):
    with pytest.raises(SQLValidationError):
        validate_sql(sql)


def test_execute_returns_rows_and_metrics(executor):
    res = executor.execute("SELECT COUNT(*) AS n FROM portfolios;")
    assert res.columns == ["n"]
    assert res.rows == [(13,)]
    assert res.vm_steps > 0
    assert res.query_plan


def test_execution_error_is_wrapped(executor):
    with pytest.raises(SQLExecutionError, match="no such column"):
        executor.execute("SELECT nonexistent_column FROM portfolios")


def test_row_cap_truncates(conn):
    ex = SafeSQLExecutor(conn, max_rows=5)
    res = ex.execute("SELECT * FROM historical_prices")
    assert res.row_count == 5 and res.truncated


def test_runaway_query_is_aborted(conn):
    ex = SafeSQLExecutor(conn, max_vm_steps=100_000, timeout_s=10)
    with pytest.raises(SQLExecutionError, match="instruction budget"):
        ex.execute("WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT MAX(n) FROM r")


def test_engine_refuses_writes_even_if_validation_bypassed(conn):
    # Defence in depth: the connection itself is read-only.
    import sqlite3

    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM portfolios")
