"""Metadata catalog: schema context for the LLM + entity linking / name resolution.

This is a lightweight retrieval step ("RAG-lite") that runs before Text-to-SQL:

* ``schema_prompt()`` renders the DDL together with facts discovered from the
  data itself - row counts, the distinct values of categorical text columns
  (e.g. ``status IN ('Active','Passive')``) and date ranges - so the model
  writes filters with the exact spelling/casing stored in the database.
* ``link_entities(question)`` scans a question for mentions of known entities
  (portfolio names, sector names, tickers, company names, categorical values)
  and returns explicit mappings such as
  ``"international equity" -> portfolios.portfolio_name = 'International Equity Fund'``.
* ``resolve_portfolio(text)`` turns a loose reference (id, partial or
  misspelled name) into exactly one portfolio, or a helpful error.
"""

from __future__ import annotations

import difflib
import re
import sqlite3
from dataclasses import dataclass

_STOPWORDS = {"fund", "portfolio", "the", "of", "a", "an", "for", "and", "&", "plus"}
_CATEGORICAL_MAX_DISTINCT = 15
_GENERIC_COMPANY_WORDS = {"home", "bank", "eli", "johnson", "procter", "us", "aaa", "a-rated", "united"}
# Columns whose values are free text / identifiers rather than categories.
_SKIP_CATEGORICAL = {"notes", "description", "sector_description", "company_name", "symbol",
                     "portfolio_name", "benchmark_name", "sector_name"}

BUSINESS_NOTES = """\
Business rules and conventions:
- AUM (assets under management) is portfolios.total_aum.
- The market value of a holding is holdings.quantity * securities.current_price.
- holdings.current_weight is the holding's weight in its portfolio as a FRACTION (0.15 = 15%).
- holdings.cost_basis is the amount originally paid for the position.
- securities.asset_type is 'Stock' (equities) or 'Bond'. Bonds have NULL sector_id, so an
  INNER JOIN to sectors silently drops bonds.
- Text values are case-sensitive in filters; use the exact values listed below.
- portfolio_performance and risk_metrics are daily time series per portfolio; "latest"
  means the row with the MAX date for that portfolio.
- Returns, volatility and drawdown in portfolio_performance are stored in percent (2.1 = 2.1%)."""


@dataclass(frozen=True)
class Portfolio:
    portfolio_id: int
    portfolio_name: str


@dataclass(frozen=True)
class EntityLink:
    mention: str
    table: str
    column: str
    value: str

    def render(self) -> str:
        return f'"{self.mention}" -> {self.table}.{self.column} = {self.value!r}'


class PortfolioResolutionError(LookupError):
    def __init__(self, message: str, candidates: list[str] | None = None) -> None:
        super().__init__(message)
        self.candidates = candidates or []


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", text.lower())


def _core_tokens(name: str) -> list[str]:
    return [w for w in _words(name) if w not in _STOPWORDS]


def _contains_phrase(haystack_words: list[str], phrase_words: list[str]) -> bool:
    """True if every word of *phrase_words* appears in *haystack_words* (singular/plural tolerant)."""
    hay = set(haystack_words) | {w.rstrip("s") for w in haystack_words}
    return bool(phrase_words) and all(w in hay or w.rstrip("s") in hay for w in phrase_words)


class Catalog:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.portfolios = [
            Portfolio(pid, name)
            for pid, name in conn.execute("SELECT portfolio_id, portfolio_name FROM portfolios ORDER BY portfolio_id")
        ]
        self.sectors = [r[0] for r in conn.execute("SELECT sector_name FROM sectors ORDER BY sector_id")]
        self.securities = conn.execute("SELECT symbol, company_name FROM securities").fetchall()
        self._schema_prompt: str | None = None

    # ------------------------------------------------------------------ schema
    def _tables(self) -> list[tuple[str, str]]:
        return self.conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()

    def schema_prompt(self) -> str:
        if self._schema_prompt is not None:
            return self._schema_prompt

        parts = ["SQLite database schema:\n"]
        hints: list[str] = []
        for table, ddl in self._tables():
            parts.append(ddl.strip() + ";\n")
            (count,) = self.conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()
            table_hints = [f"{count} rows"]
            for _cid, col, ctype, *_ in self.conn.execute(f'PRAGMA table_info("{table}")'):
                ctype = (ctype or "").upper()
                if ctype == "TEXT" and col not in _SKIP_CATEGORICAL:
                    values = [
                        r[0]
                        for r in self.conn.execute(
                            f'SELECT DISTINCT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL '
                            f'ORDER BY 1 LIMIT {_CATEGORICAL_MAX_DISTINCT + 1}'
                        )
                    ]
                    if 0 < len(values) <= _CATEGORICAL_MAX_DISTINCT:
                        table_hints.append(f"{col} in ({', '.join(repr(v) for v in values)})")
                elif ctype == "DATE":
                    lo, hi = self.conn.execute(f'SELECT MIN("{col}"), MAX("{col}") FROM "{table}"').fetchone()
                    if lo:
                        table_hints.append(f"{col} from {lo} to {hi}")
            hints.append(f"- {table}: " + "; ".join(table_hints))

        parts.append("\nData profile (actual values present in the data):")
        parts.extend(hints)
        parts.append(f"- sectors.sector_name in ({', '.join(repr(s) for s in self.sectors)})")
        parts.append(
            "- portfolios.portfolio_name in ("
            + ", ".join(repr(p.portfolio_name) for p in self.portfolios)
            + ")"
        )
        parts.append("\n" + BUSINESS_NOTES)
        self._schema_prompt = "\n".join(parts)
        return self._schema_prompt

    # --------------------------------------------------------- entity linking
    def link_entities(self, question: str) -> list[EntityLink]:
        words = _words(question)
        links: list[EntityLink] = []

        for p in self.portfolios:
            core = _core_tokens(p.portfolio_name)
            if _contains_phrase(words, core):
                links.append(EntityLink(" ".join(core), "portfolios", "portfolio_name", p.portfolio_name))
        # Prefer the most specific portfolio match ("total international index" over "international").
        links = [
            l for l in links
            if not any(o is not l and set(_words(l.mention)) < set(_words(o.mention)) for o in links)
        ]

        for sector in self.sectors:
            if _contains_phrase(words, _words(sector)):
                links.append(EntityLink(sector.lower(), "sectors", "sector_name", sector))

        raw_tokens = set(re.findall(r"[A-Za-z][A-Za-z0-9.\-]*", question))
        for symbol, company in self.securities:
            # Tickers must appear in upper case to avoid matching ordinary words ("V", "MA", "KO").
            if symbol in raw_tokens and (len(symbol) > 2 or symbol.isupper()):
                links.append(EntityLink(symbol, "securities", "symbol", symbol))
            company_core = [w for w in _words(company) if w not in {"inc", "corp", "corporation", "co", "company", "group", "and", "of"}]
            if not company_core:
                continue
            # Generic leading words need the next word too ("bank america", "home depot", "us treasury").
            needed = company_core[:2] if company_core[0] in _GENERIC_COMPANY_WORDS else company_core[:1]
            if len("".join(needed)) > 3 and _contains_phrase(words, needed):
                links.append(EntityLink(" ".join(needed), "securities", "company_name", company))

        # Words already explained by a portfolio-name match, plus generic schema words such as
        # "sector" or "portfolio", should not also be linked to categorical values.
        name_words = {w for l in links if l.column == "portfolio_name" for w in _words(l.mention)}
        for table, column, values in self._categorical_values():
            for value in values:
                value_words = _words(value)
                if len(value) <= 2 or not _contains_phrase(words, value_words):
                    continue
                if set(value_words) <= (name_words | self._schema_words()):
                    continue
                links.append(EntityLink(value.lower(), table, column, value))

        unique: dict[tuple[str, str, str], EntityLink] = {}
        for link in links:
            unique.setdefault((link.table, link.column, link.value), link)
        return list(unique.values())

    def _schema_words(self) -> set[str]:
        if not hasattr(self, "_schema_words_cache"):
            words: set[str] = set()
            for (table,) in self.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'"):
                words |= {table, table.rstrip("s")}
            self._schema_words_cache = words
        return self._schema_words_cache

    def _categorical_values(self) -> list[tuple[str, str, list[str]]]:
        targets = [
            ("portfolios", "status"),
            ("portfolios", "target_risk_level"),
            ("portfolios", "strategy_type"),
            ("securities", "asset_type"),
            ("transactions", "transaction_type"),
        ]
        out = []
        for table, column in targets:
            values = [r[0] for r in self.conn.execute(f'SELECT DISTINCT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL')]
            out.append((table, column, values))
        return out

    # ---------------------------------------------------- portfolio resolution
    def resolve_portfolio(self, reference: str | int) -> Portfolio:
        """Resolve an id or a (possibly partial / misspelled) name to one portfolio."""
        ref = str(reference).strip()
        if not ref:
            raise PortfolioResolutionError("No portfolio specified")

        id_match = re.fullmatch(r"(?:portfolio\s*(?:id)?\s*#?\s*)?(\d+)", ref, flags=re.IGNORECASE)
        if id_match:
            pid = int(id_match.group(1))
            for p in self.portfolios:
                if p.portfolio_id == pid:
                    return p
            raise PortfolioResolutionError(f"No portfolio with id {pid}", self.names())

        for p in self.portfolios:
            if p.portfolio_name.casefold() == ref.casefold():
                return p

        ref_core = _core_tokens(ref)
        # All of the reference's words appear in the portfolio name.
        containing = [p for p in self.portfolios if _contains_phrase(_core_tokens(p.portfolio_name), ref_core)]
        if len(containing) == 1:
            return containing[0]
        # The portfolio's core words all appear in the reference (reference is a sentence).
        contained = [p for p in self.portfolios if _contains_phrase(ref_core, _core_tokens(p.portfolio_name))]
        if len(contained) == 1:
            return contained[0]

        pool = containing or self.portfolios
        scored = sorted(
            ((difflib.SequenceMatcher(None, " ".join(ref_core), " ".join(_core_tokens(p.portfolio_name))).ratio(), p)
             for p in pool),
            key=lambda t: t[0],
            reverse=True,
        )
        best_score, best = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else 0.0
        if best_score >= 0.75 and best_score - runner_up >= 0.1:
            return best

        candidates = [p.portfolio_name for _, p in scored[:4]]
        if containing and len(containing) > 1:
            raise PortfolioResolutionError(
                f"'{ref}' is ambiguous; it matches: {', '.join(p.portfolio_name for p in containing)}",
                [p.portfolio_name for p in containing],
            )
        raise PortfolioResolutionError(f"Could not find a portfolio matching '{ref}'", candidates)

    def names(self) -> list[str]:
        return [p.portfolio_name for p in self.portfolios]
