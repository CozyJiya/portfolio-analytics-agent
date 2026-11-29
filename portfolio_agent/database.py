"""Builds the SQLite portfolio database from the provided schema and CSV files.

The database is built once, in memory, and then *cloned* (via the SQLite backup
API) for every consumer. Each clone is an independent connection, which keeps
things thread-safe for the REST API / Streamlit UI without sharing a cursor
across threads. The dataset is tiny (<1k rows), so a clone costs well under a
millisecond.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sqlite3
import threading
from pathlib import Path

from .config import get_settings

logger = logging.getLogger(__name__)

# Load order respects foreign-key dependencies.
TABLE_LOAD_ORDER = [
    "sectors",
    "securities",
    "benchmarks",
    "portfolios",
    "holdings",
    "transactions",
    "historical_prices",
    "portfolio_performance",
    "risk_metrics",
]


def _load_csv(conn: sqlite3.Connection, table: str, csv_path: Path) -> int:
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        # Empty strings become NULL; numeric strings are converted by SQLite's
        # column type affinity (REAL/INTEGER columns in the schema).
        rows = [[(v.strip() if v.strip() != "" else None) for v in row] for row in reader if row]

    placeholders = ", ".join("?" for _ in header)
    columns = ", ".join(f'"{c}"' for c in header)
    conn.executemany(f'INSERT INTO "{table}" ({columns}) VALUES ({placeholders})', rows)
    return len(rows)


def build_database(
    target: str = ":memory:",
    schema_path: Path | None = None,
    data_dir: Path | None = None,
) -> sqlite3.Connection:
    """Create a database at *target* (default in-memory) with schema + data loaded."""
    settings = get_settings()
    schema_path = Path(schema_path or settings.schema_path)
    data_dir = Path(data_dir or settings.data_dir)

    conn = sqlite3.connect(target, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(schema_path.read_text(encoding="utf-8"))

    for table in TABLE_LOAD_ORDER:
        csv_path = data_dir / f"{table}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing data file for table '{table}': {csv_path}")
        count = _load_csv(conn, table, csv_path)
        logger.debug("Loaded %d rows into %s", count, table)

    conn.commit()
    violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    if violations:
        logger.warning("Foreign key violations found in source data: %s", violations[:5])
    conn.execute("ANALYZE")  # give the query planner statistics
    conn.commit()
    return conn


class Database:
    """Owns a pristine master copy of the DB and hands out independent clones."""

    _lock = threading.Lock()
    _master: sqlite3.Connection | None = None

    @classmethod
    def _get_master(cls) -> sqlite3.Connection:
        with cls._lock:
            if cls._master is None:
                cls._master = build_database()
            return cls._master

    @classmethod
    def connect(cls, read_only: bool = True) -> sqlite3.Connection:
        """Return a fresh in-memory clone of the database.

        With ``read_only=True`` the connection refuses any write at the SQLite
        engine level (``PRAGMA query_only``) in addition to the authorizer that
        the SQL executor installs.
        """
        master = cls._get_master()
        clone = sqlite3.connect(":memory:", check_same_thread=False)
        with cls._lock:
            master.backup(clone)
        if read_only:
            clone.execute("PRAGMA query_only = ON")
        return clone

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._master = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the portfolio SQLite database file.")
    parser.add_argument("--out", default="portfolio_database.db", help="Output .db path")
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists():
        out.unlink()
    conn = build_database(str(out))
    for table in TABLE_LOAD_ORDER:
        (n,) = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()
        print(f"{table:<24} {n:>5} rows")
    conn.close()
    print(f"Database written to {out.resolve()}")


if __name__ == "__main__":
    main()
