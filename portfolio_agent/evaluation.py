"""Evaluation logic: compare agent output against the ground-truth dataset.

Text-to-SQL questions are judged on *results*, not SQL text - two different
queries are equally correct if they return the same data. Both the reference
SQL and the agent's SQL are executed and compared:

* Columns are matched by their **values**, not their names (``avg_price`` vs
  ``average_price`` doesn't matter). Every reference column must be present in
  the agent's result; extra columns are allowed (e.g. an extra ``symbol``).
* Rows are compared as a multiset (order-insensitive), after aligning columns.
  Whether the order also matches is reported separately for information.
* Surrogate-key columns (``holding_id``...) in the reference are optional when
  the other columns still identify every row; the verdict reason says so.
* Numbers match with a tolerance that absorbs float error and rounding
  differences (ROUND(x, 2) vs unrounded), and a column may differ by a
  factor of 100 (fraction vs percent).

Verdicts: ``PASS`` (all reference columns and rows reproduced), ``PARTIAL``
(same rows / entities but some metric columns missing or different, or every
expected row present plus extra rows) and ``FAIL``.

Exposure-calculator questions check that the agent routed to the exposure tool,
resolved the expected portfolio, and that its numbers match an *independent*
pandas reference implementation computed straight from the CSV files.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PASS, PARTIAL, FAIL = "PASS", "PARTIAL", "FAIL"

ABS_TOL = 0.005       # absorbs ROUND(x, 2) / ROUND(x, 3) differences
REL_TOL = 1e-6        # absorbs float summation-order error
SCALES = (1.0, 100.0, 0.01)
EXPOSURE_TOL_PP = 0.01  # percentage points
# ground-truth tool / question type names -> the agent's tool names
TOOL_NAME_MAP = {"text2sql": "query_database", "exposure_calculator": "calculate_sector_exposure"}


# ---------------------------------------------------------------- value compare
def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def values_equal(a: Any, b: Any, scale: float = 1.0) -> bool:
    """Compare a reference value *a* with a predicted value *b* (b is divided by scale)."""
    if a is None or b is None:
        return a is None and b is None
    if _is_num(a) and _is_num(b):
        b = b / scale
        return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    if _is_num(a) != _is_num(b):
        # e.g. '12' vs 12 - compare textually as a last resort
        try:
            return math.isclose(float(a), float(b) / scale, rel_tol=REL_TOL, abs_tol=ABS_TOL)
        except (TypeError, ValueError):
            return False
    return str(a).strip().casefold() == str(b).strip().casefold()


def _sort_key(v: Any) -> tuple:
    if v is None:
        return (0, 0, "")
    if _is_num(v):
        return (1, float(v), "")
    return (2, 0, str(v).strip().casefold())


def column_matches(ref: list[Any], pred: list[Any]) -> float | None:
    """Return the scale at which two columns hold the same multiset of values, else None."""
    if len(ref) != len(pred):
        return None
    ref_sorted = sorted(ref, key=_sort_key)
    for scale in SCALES:
        if scale != 1.0 and not all(_is_num(v) or v is None for v in pred):
            continue
        pred_sorted = sorted(pred, key=lambda v: _sort_key(v / scale if _is_num(v) else v))
        if all(values_equal(a, b, scale) for a, b in zip(ref_sorted, pred_sorted)):
            return scale
    return None


@dataclass
class Comparison:
    verdict: str
    reason: str
    column_mapping: dict[str, str] = field(default_factory=dict)
    missing_columns: list[str] = field(default_factory=list)
    order_matches: bool | None = None


def _rows_match(ref_rows, pred_rows, mapping: list[tuple[int, int, float]]) -> tuple[bool, bool]:
    """Greedy multiset row matching on mapped columns. Returns (all_matched, same_order)."""
    unused = list(range(len(pred_rows)))
    order = []
    for r in ref_rows:
        hit = next(
            (i for i in unused if all(values_equal(r[j], pred_rows[i][k], s) for j, k, s in mapping)),
            None,
        )
        if hit is None:
            return False, False
        unused.remove(hit)
        order.append(hit)
    return True, order == sorted(order)


def column_contained(ref: list[Any], pred: list[Any]) -> float | None:
    """Like ``column_matches`` but *pred* may hold extra values (agent returned extra rows)."""
    for scale in SCALES:
        if scale != 1.0 and not all(_is_num(v) or v is None for v in pred):
            continue
        unused = list(range(len(pred)))
        ok = True
        for a in ref:
            hit = next((i for i in unused if values_equal(a, pred[i], scale)), None)
            if hit is None:
                ok = False
                break
            unused.remove(hit)
        if ok:
            return scale
    return None


def _is_id_column(name: str) -> bool:
    n = name.lower()
    return n == "id" or n.endswith("_id")


def compare_results(
    ref_cols: list[str], ref_rows: list[tuple], pred_cols: list[str], pred_rows: list[tuple]
) -> Comparison:
    if not ref_rows:
        if not pred_rows:
            return Comparison(PASS, "both results are empty", order_matches=True)
        return Comparison(FAIL, f"expected no rows, got {len(pred_rows)}")
    if len(pred_rows) < len(ref_rows):
        return Comparison(FAIL, f"row count differs: expected {len(ref_rows)}, got {len(pred_rows)}")
    extra_rows = len(pred_rows) - len(ref_rows)
    fits = column_matches if extra_rows == 0 else column_contained

    ref_columns = [[r[j] for r in ref_rows] for j in range(len(ref_cols))]
    pred_columns = [[r[k] for r in pred_rows] for k in range(len(pred_cols))]
    candidates: dict[int, list[tuple[int, float]]] = {
        j: [(k, s) for k, pc in enumerate(pred_columns) if (s := fits(rc, pc)) is not None]
        for j, rc in enumerate(ref_columns)
    }

    def search(js: list[int]) -> tuple[list[tuple[int, int, float]], bool] | None:
        """Find a column assignment for reference columns *js* that also aligns row-wise."""
        if not js or not all(candidates[j] for j in js):
            return None
        for combo in itertools.islice(itertools.product(*(candidates[j] for j in js)), 2000):
            mapping = [(j, k, s) for j, (k, s) in zip(js, combo)]
            ok, same_order = _rows_match(ref_rows, pred_rows, mapping)
            if ok:
                return mapping, same_order
        return None

    def mapping_of(found) -> dict[str, str]:
        return {ref_cols[j]: pred_cols[k] for j, k, _ in (found[0] if found else [])}

    all_cols = list(range(len(ref_cols)))
    # Surrogate keys (holding_id, ...) are implementation details the user rarely asks for:
    # they are optional as long as the remaining columns still pin down every row.
    required = [j for j in all_cols if not _is_id_column(ref_cols[j])] or all_cols
    skipped_ids = [ref_cols[j] for j in all_cols if j not in required]
    extra_note = f"; agent also returned {extra_rows} extra row(s)" if extra_rows else ""

    full = search(all_cols)
    if full:
        if extra_rows:
            return Comparison(PARTIAL, "all expected rows present" + extra_note, mapping_of(full), [], None)
        return Comparison(PASS, "all expected columns and rows reproduced", mapping_of(full), [], full[1])

    core = search(required) if skipped_ids else None
    if core:
        missing_ids = [c for c in skipped_ids if not candidates[ref_cols.index(c)]]
        note = f" (id column(s) not returned: {', '.join(missing_ids)})" if missing_ids else ""
        if extra_rows:
            return Comparison(PARTIAL, "all expected rows present" + note + extra_note, mapping_of(core), missing_ids)
        return Comparison(PASS, "all expected values and rows reproduced" + note, mapping_of(core), missing_ids, core[1])

    missing = [ref_cols[j] for j in all_cols if not candidates[j]]
    # Identity columns = text columns of the reference (names, symbols).
    identity = [j for j, col in enumerate(ref_columns) if any(isinstance(v, str) for v in col)]
    if identity and search(identity) is not None:
        return Comparison(
            PARTIAL,
            "same rows/entities returned, but some expected columns are missing or differ: "
            + (", ".join(missing) or "values do not line up") + extra_note,
            {},
            missing,
        )
    if extra_rows:
        return Comparison(FAIL, f"row count differs: expected {len(ref_rows)}, got {len(pred_rows)}")
    if not missing:
        return Comparison(FAIL, "column values match individually but rows do not line up")
    return Comparison(FAIL, "expected columns not found in result: " + ", ".join(missing), {}, missing)


# ---------------------------------------------------------- exposure reference
def reference_sector_exposure(data_dir: Path, portfolio_name: str) -> dict[str, float]:
    """Independent pandas implementation of the exposure calculation (from the CSVs)."""
    import pandas as pd

    portfolios = pd.read_csv(data_dir / "portfolios.csv")
    holdings = pd.read_csv(data_dir / "holdings.csv")
    securities = pd.read_csv(data_dir / "securities.csv")
    sectors = pd.read_csv(data_dir / "sectors.csv")

    match = portfolios.loc[portfolios["portfolio_name"] == portfolio_name, "portfolio_id"]
    if match.empty:
        raise KeyError(portfolio_name)
    df = holdings[holdings["portfolio_id"] == int(match.iloc[0])].merge(securities, on="security_id")
    df = df[df["asset_type"] == "Stock"].dropna(subset=["sector_id"])
    df = df.assign(sector_id=df["sector_id"].astype(int)).merge(sectors, on="sector_id")
    weights = df.groupby("sector_name")["current_weight"].sum()
    if weights.sum() == 0:
        return {}
    return (100 * weights / weights.sum()).round(4).to_dict()


# --------------------------------------------------------------- per question
@dataclass
class QuestionResult:
    id: int
    type: str
    difficulty: str
    question: str
    verdict: str
    reason: str
    expected_tool: str
    tools_used: list[str]
    routing_correct: bool
    answer: str = ""
    agent_sql: str | None = None
    reference_sql: str | None = None
    agent_vm_steps: int | None = None
    reference_vm_steps: int | None = None
    order_matches: bool | None = None
    latency_ms: float = 0.0
    llm_calls: int = 0
    mode: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def efficiency_ratio(self) -> float | None:
        if self.agent_vm_steps and self.reference_vm_steps:
            return self.agent_vm_steps / self.reference_vm_steps
        return None


class Evaluator:
    def __init__(self, agent, executor, data_dir: Path) -> None:
        self.agent = agent
        self.executor = executor  # a SafeSQLExecutor on a clean read-only connection
        self.data_dir = Path(data_dir)

    def evaluate_question(self, item: dict[str, Any]) -> QuestionResult:
        gt = item["ground_truth"]
        qtype = item["type"]
        expected_tool = TOOL_NAME_MAP.get(gt.get("tool_name") or qtype, "query_database")

        started = time.monotonic()
        resp = self.agent.ask(item["question"], use_cache=False)
        latency = (time.monotonic() - started) * 1000

        result = QuestionResult(
            id=item["id"],
            type=qtype,
            difficulty=item.get("difficulty", ""),
            question=item["question"],
            verdict=FAIL,
            reason="",
            expected_tool=expected_tool,
            tools_used=resp.tools_used,
            routing_correct=expected_tool in resp.tools_used,
            answer=resp.answer,
            latency_ms=latency,
            llm_calls=resp.llm_calls,
            mode=resp.mode,
        )
        if resp.error and not resp.tool_invocations:
            result.reason = f"agent error: {resp.error}"
            return result

        if qtype == "text2sql":
            self._judge_sql(item, resp, result)
        elif qtype == "exposure_calculator":
            self._judge_exposure(item, resp, result)
        else:
            result.reason = f"unknown question type '{qtype}'"
        return result

    def _judge_sql(self, item, resp, result: QuestionResult) -> None:
        ref = self.executor.execute(item["ground_truth"]["sql_query"])
        result.reference_sql, result.reference_vm_steps = ref.sql, ref.vm_steps

        sql_runs = [inv for inv in resp.tool_invocations if inv.name == "query_database"]
        if not sql_runs:
            result.reason = f"routed to {resp.tools_used or 'no tool'} instead of query_database"
            return
        successful = [inv for inv in sql_runs if inv.result is not None and inv.result.ok]
        result.details["queries_run"] = len(sql_runs)
        result.details["failed_queries"] = len(sql_runs) - len(successful)
        if not successful:
            last = sql_runs[-1]
            result.agent_sql = last.result.sql if last.result else None
            result.reason = f"no query ran successfully: {last.error}"
            return

        # The agent is told to finish with the query whose result answers the question.
        inv = successful[-1]
        result.agent_sql = inv.result.sql
        pred = self.executor.execute(inv.result.sql)  # re-run on a clean connection for a fair cost measure
        result.agent_vm_steps = pred.vm_steps

        cmp = compare_results(ref.columns, ref.rows, pred.columns, pred.rows)
        result.verdict, result.reason, result.order_matches = cmp.verdict, cmp.reason, cmp.order_matches
        result.details.update(
            column_mapping=cmp.column_mapping,
            expected_columns=ref.columns,
            agent_columns=pred.columns,
            expected_rows=len(ref.rows),
            agent_rows=len(pred.rows),
        )

    def _judge_exposure(self, item, resp, result: QuestionResult) -> None:
        expected_name = item["ground_truth"]["parameters"]["portfolio_name"]
        runs = [inv for inv in resp.tool_invocations if inv.name == "calculate_sector_exposure" and inv.result]
        if not runs:
            result.reason = f"routed to {resp.tools_used or 'no tool'} instead of calculate_sector_exposure"
            return
        exp = runs[-1].result
        result.details["resolved_portfolio"] = exp.portfolio_name
        if exp.portfolio_name != expected_name:
            result.reason = f"wrong portfolio: expected '{expected_name}', got '{exp.portfolio_name}'"
            return

        reference = reference_sector_exposure(self.data_dir, expected_name)
        got = exp.as_mapping()
        result.details.update(expected_exposures=reference, agent_exposures=got)
        if set(reference) != set(got):
            result.reason = f"sector sets differ: expected {sorted(reference)}, got {sorted(got)}"
            return
        diffs = {s: abs(reference[s] - got[s]) for s in reference}
        worst = max(diffs.values(), default=0.0)
        if worst > EXPOSURE_TOL_PP:
            result.reason = f"exposure values differ by up to {worst:.4f} pp"
            return
        if abs(sum(got.values()) - 100) > 0.05 and got:
            result.reason = f"exposures sum to {sum(got.values()):.2f}%, expected 100%"
            return
        result.verdict = PASS
        result.reason = f"correct tool and portfolio; {len(got)} sector(s) match reference within {EXPOSURE_TOL_PP} pp"


# --------------------------------------------------------------------- report
def summarise(results: list[QuestionResult]) -> dict[str, Any]:
    n = len(results)

    def by(key) -> dict[str, dict[str, int]]:
        groups: dict[str, list[QuestionResult]] = {}
        for r in results:
            groups.setdefault(key(r), []).append(r)
        return {
            k: {"total": len(g), "pass": sum(r.verdict == PASS for r in g), "partial": sum(r.verdict == PARTIAL for r in g)}
            for k, g in groups.items()
        }

    ratios = [r.efficiency_ratio for r in results if r.efficiency_ratio]
    return {
        "total": n,
        "pass": sum(r.verdict == PASS for r in results),
        "partial": sum(r.verdict == PARTIAL for r in results),
        "fail": sum(r.verdict == FAIL for r in results),
        "accuracy": round(sum(r.verdict == PASS for r in results) / n, 4) if n else 0.0,
        "routing_accuracy": round(sum(r.routing_correct for r in results) / n, 4) if n else 0.0,
        "avg_latency_ms": round(sum(r.latency_ms for r in results) / n, 1) if n else 0.0,
        "median_sql_cost_ratio_vs_reference": round(sorted(ratios)[len(ratios) // 2], 3) if ratios else None,
        "by_type": by(lambda r: r.type),
        "by_difficulty": by(lambda r: r.difficulty),
    }


def write_json_report(path: Path, results: list[QuestionResult], summary: dict[str, Any], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "summary": summary, "results": [asdict(r) | {"efficiency_ratio": r.efficiency_ratio} for r in results]}
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def write_markdown_report(path: Path, results: list[QuestionResult], summary: dict[str, Any], meta: dict) -> None:
    lines = [
        "# Portfolio Agent - Evaluation Report",
        "",
        f"- Model: `{meta.get('model')}` · mode: `{meta.get('mode')}` · run at {meta.get('timestamp')}",
        f"- **Accuracy: {summary['pass']}/{summary['total']} PASS** "
        f"({summary['partial']} partial, {summary['fail']} fail) · routing accuracy "
        f"{summary['routing_accuracy']:.0%} · avg latency {summary['avg_latency_ms'] / 1000:.1f}s",
        "",
        "| # | Type | Difficulty | Verdict | Tool used | Cost vs ref | Reason |",
        "|---|------|------------|---------|-----------|-------------|--------|",
    ]
    for r in results:
        ratio = f"{r.efficiency_ratio:.2f}x" if r.efficiency_ratio else "-"
        lines.append(
            f"| {r.id} | {r.type} | {r.difficulty} | **{r.verdict}** | {', '.join(r.tools_used) or '-'} "
            f"| {ratio} | {r.reason.replace('|', '/')} |"
        )
    lines += ["", "## Details", ""]
    for r in results:
        lines += [f"### Q{r.id}. {r.question}", "", f"**{r.verdict}** - {r.reason}", ""]
        if r.agent_sql:
            lines += ["Agent SQL:", "```sql", r.agent_sql, "```"]
        if r.details.get("agent_exposures"):
            lines.append("Agent exposures: " + ", ".join(f"{k} {v:.2f}%" for k, v in r.details["agent_exposures"].items()))
        lines += ["", "Answer:", "", "> " + (r.answer or "").replace("\n", "\n> "), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
