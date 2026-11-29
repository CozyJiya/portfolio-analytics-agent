"""Sector exposure calculator.

For a portfolio, combines each holding's weight with its security's sector and
reports the percentage exposure to each sector. Bonds are excluded (they have
no sector); exposures are re-normalised over the equity sleeve so they sum to
100%. Each sector also reports its share of the *whole* portfolio, and the
bond weight that was excluded, so nothing is hidden by the normalisation.

Weighting:
* ``"weight"`` (default) - uses ``holdings.current_weight``, as the brief asks.
* ``"market_value"``     - uses ``quantity * current_price`` instead, useful as
                           a cross-check because the stored weights are static.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass, field
from typing import Any

from ..catalog import Catalog, Portfolio

_WEIGHT_EXPR = {
    "weight": "h.current_weight",
    "market_value": "h.quantity * s.current_price",
}

_EXPOSURE_SQL = """
SELECT sec.sector_name,
       SUM({weight_expr})                                   AS sector_weight,
       GROUP_CONCAT(s.symbol, ', ')                          AS symbols,
       COUNT(*)                                              AS n_holdings
FROM holdings h
JOIN securities s  ON s.security_id = h.security_id
JOIN sectors sec   ON sec.sector_id = s.sector_id
WHERE h.portfolio_id = ?
  AND s.asset_type = 'Stock'
GROUP BY sec.sector_name
ORDER BY sector_weight DESC, sec.sector_name
"""

_TOTALS_SQL = """
SELECT s.asset_type, SUM({weight_expr}) AS total_weight, COUNT(*) AS n
FROM holdings h
JOIN securities s ON s.security_id = h.security_id
WHERE h.portfolio_id = ?
GROUP BY s.asset_type
"""


@dataclass
class SectorExposure:
    sector: str
    exposure_pct: float            # % of the equity sleeve (sums to 100)
    portfolio_weight_pct: float    # % of the total portfolio
    holdings: list[str]


@dataclass
class ExposureResult:
    portfolio_id: int
    portfolio_name: str
    weighting: str
    equity_weight_pct: float       # equity share of the whole portfolio
    excluded_bond_weight_pct: float
    n_equity_holdings: int
    n_bond_holdings: int
    exposures: list[SectorExposure] = field(default_factory=list)
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def as_mapping(self) -> dict[str, float]:
        return {e.sector: e.exposure_pct for e in self.exposures}


class ExposureCalculator:
    def __init__(self, conn: sqlite3.Connection, catalog: Catalog | None = None) -> None:
        self.conn = conn
        self.catalog = catalog or Catalog(conn)

    def calculate(self, portfolio: str | int, weighting: str = "weight") -> ExposureResult:
        if weighting not in _WEIGHT_EXPR:
            raise ValueError(f"weighting must be one of {sorted(_WEIGHT_EXPR)}")
        p: Portfolio = self.catalog.resolve_portfolio(portfolio)
        expr = _WEIGHT_EXPR[weighting]

        totals = {
            asset_type: (total or 0.0, n)
            for asset_type, total, n in self.conn.execute(_TOTALS_SQL.format(weight_expr=expr), (p.portfolio_id,))
        }
        equity_total, n_eq = totals.get("Stock", (0.0, 0))
        bond_total, n_bond = totals.get("Bond", (0.0, 0))
        grand_total = equity_total + bond_total

        result = ExposureResult(
            portfolio_id=p.portfolio_id,
            portfolio_name=p.portfolio_name,
            weighting=weighting,
            equity_weight_pct=round(100 * equity_total / grand_total, 4) if grand_total else 0.0,
            excluded_bond_weight_pct=round(100 * bond_total / grand_total, 4) if grand_total else 0.0,
            n_equity_holdings=n_eq,
            n_bond_holdings=n_bond,
        )
        if equity_total <= 0:
            result.note = "This portfolio has no equity holdings, so it has no sector exposure."
            return result

        for sector, sector_weight, symbols, _n in self.conn.execute(
            _EXPOSURE_SQL.format(weight_expr=expr), (p.portfolio_id,)
        ):
            result.exposures.append(
                SectorExposure(
                    sector=sector,
                    exposure_pct=round(100 * sector_weight / equity_total, 4),
                    portfolio_weight_pct=round(100 * sector_weight / grand_total, 4),
                    holdings=sorted(symbols.split(", ")),
                )
            )
        if n_bond:
            result.note = (
                f"{n_bond} bond holding(s) ({result.excluded_bond_weight_pct:.2f}% of the portfolio) were "
                "excluded; exposures are normalised over the equity holdings."
            )
        return result


def format_exposure(result: ExposureResult) -> str:
    lines = [f"Sector exposure - {result.portfolio_name} (weighting: {result.weighting})"]
    if not result.exposures:
        lines.append(result.note or "No equity holdings.")
        return "\n".join(lines)
    width = max(len(e.sector) for e in result.exposures)
    for e in result.exposures:
        bar = "█" * max(1, round(e.exposure_pct / 2.5))
        lines.append(f"  {e.sector:<{width}}  {e.exposure_pct:6.2f}%  {bar}  ({', '.join(e.holdings)})")
    if result.note:
        lines.append(f"  Note: {result.note}")
    return "\n".join(lines)
