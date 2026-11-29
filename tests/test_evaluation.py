"""The evaluator must accept equivalent answers and reject wrong ones."""

import pytest

from portfolio_agent.evaluation import FAIL, PARTIAL, PASS, compare_results


def run_compare(executor, ref_sql, pred_sql):
    ref = executor.execute(ref_sql)
    pred = executor.execute(pred_sql)
    return compare_results(ref.columns, ref.rows, pred.columns, pred.rows)


def test_ground_truth_matches_itself(executor, ground_truth):
    for q in ground_truth:
        if q["type"] == "text2sql":
            cmp = run_compare(executor, q["ground_truth"]["sql_query"], q["ground_truth"]["sql_query"])
            assert cmp.verdict == PASS, (q["id"], cmp.reason)


def gt_sql(ground_truth, qid):
    return next(q for q in ground_truth if q["id"] == qid)["ground_truth"]["sql_query"]


EQUIVALENT = {
    # different aliases / column order / extra columns / no rounding / different ordering
    1: "SELECT COUNT(portfolio_id) AS portfolio_count FROM portfolios",
    2: "SELECT portfolio_id, portfolio_name AS name FROM portfolios WHERE status = 'Active' ORDER BY portfolio_name",
    3: "SELECT company_name, symbol, current_price FROM securities WHERE sector_id = 1",
    4: "SELECT ROUND(SUM(total_aum), 2) AS high_risk_aum FROM portfolios WHERE target_risk_level = 'High'",
    5: """SELECT s.symbol, s.company_name, h.cost_basis, h.quantity, h.holding_id
          FROM holdings h JOIN securities s USING (security_id)
          WHERE h.portfolio_id = (SELECT portfolio_id FROM portfolios WHERE portfolio_name = 'Growth Equity Fund')
          ORDER BY h.cost_basis DESC LIMIT 5""",
    6: """SELECT sec.sector_name AS sector, ROUND(AVG(s.current_price), 2) AS average_price
          FROM sectors sec JOIN securities s ON s.sector_id = sec.sector_id GROUP BY sec.sector_name""",
    7: """SELECT p.portfolio_name,
              SUM(CASE WHEN sec.sector_name = 'Technology' THEN h.quantity * s.current_price END) AS tech_value,
              SUM(h.quantity * s.current_price) AS total_value,
              SUM(CASE WHEN sec.sector_name = 'Technology' THEN h.quantity * s.current_price END)
                  / SUM(h.quantity * s.current_price) AS tech_fraction
          FROM portfolios p JOIN holdings h ON h.portfolio_id = p.portfolio_id
          JOIN securities s ON s.security_id = h.security_id
          LEFT JOIN sectors sec ON sec.sector_id = s.sector_id
          GROUP BY p.portfolio_id
          HAVING tech_value IS NOT NULL""",  # fraction instead of percent -> scale tolerance
}


@pytest.mark.parametrize("qid", sorted(EQUIVALENT))
def test_equivalent_formulations_pass(executor, ground_truth, qid):
    cmp = run_compare(executor, gt_sql(ground_truth, qid), EQUIVALENT[qid])
    assert cmp.verdict == PASS, cmp.reason


WRONG = {
    1: "SELECT COUNT(*) FROM portfolios WHERE status = 'Active'",
    2: "SELECT portfolio_name FROM portfolios",
    4: "SELECT SUM(total_aum) FROM portfolios WHERE target_risk_level = 'Medium'",
    5: """SELECT s.symbol, h.cost_basis FROM holdings h JOIN securities s USING (security_id)
          WHERE h.portfolio_id = 1 ORDER BY h.cost_basis ASC LIMIT 5""",
    6: "SELECT sector_id, AVG(current_price) FROM securities GROUP BY sector_id",  # includes NULL-sector bonds
}


@pytest.mark.parametrize("qid", sorted(WRONG))
def test_wrong_answers_never_pass(executor, ground_truth, qid):
    cmp = run_compare(executor, gt_sql(ground_truth, qid), WRONG[qid])
    # Q2's wrong answer (missing the status filter) contains every expected row plus extras,
    # so it is PARTIAL; the rest are FAIL. Only PASS counts toward accuracy.
    assert cmp.verdict == (PARTIAL if qid == 2 else FAIL), cmp.reason


def test_same_entities_different_metric_is_partial(executor, ground_truth):
    # Right portfolios for Q8 but a different "diversification metric".
    pred = """SELECT p.portfolio_name, COUNT(DISTINCT s.sector_id) AS sectors, COUNT(*) * 1.0 AS some_other_metric
              FROM portfolios p JOIN holdings h ON h.portfolio_id = p.portfolio_id
              JOIN securities s ON s.security_id = h.security_id
              WHERE s.asset_type = 'Stock'
              GROUP BY p.portfolio_id HAVING COUNT(DISTINCT s.sector_id) > 5"""
    cmp = run_compare(executor, gt_sql(ground_truth, 8), pred)
    assert cmp.verdict == PARTIAL, cmp.reason


def test_value_tolerances():
    assert compare_results(["v"], [(12.35,)], ["x"], [(12.3456,)]).verdict == PASS
    assert compare_results(["v"], [(12.35,)], ["x"], [(12.40,)]).verdict == FAIL
    assert compare_results(["v"], [(45.5,)], ["x"], [(0.455,)]).verdict == PASS  # percent vs fraction
    assert compare_results(["n"], [("Active",)], ["x"], [("active ",)]).verdict == PASS


def test_id_column_is_optional_when_rows_still_identified(executor, ground_truth):
    pred = """SELECT s.symbol, s.company_name, h.quantity, h.cost_basis FROM holdings h
              JOIN securities s USING (security_id) WHERE h.portfolio_id = 1
              ORDER BY h.cost_basis DESC LIMIT 5"""
    cmp = run_compare(executor, gt_sql(ground_truth, 5), pred)
    assert cmp.verdict == PASS and "holding_id" in cmp.reason


def test_extra_rows_are_partial_not_pass(executor, ground_truth):
    # Q4 answered as a per-portfolio breakdown with the total repeated on every row.
    pred = """SELECT portfolio_name, total_aum, SUM(total_aum) OVER () AS total
              FROM portfolios WHERE target_risk_level = 'High'"""
    cmp = run_compare(executor, gt_sql(ground_truth, 4), pred)
    assert cmp.verdict == PARTIAL and "extra row" in cmp.reason


def test_superset_with_wrong_values_still_fails(executor, ground_truth):
    pred = "SELECT portfolio_name FROM portfolios"  # 13 rows, none is the expected count
    assert run_compare(executor, gt_sql(ground_truth, 1), pred).verdict == FAIL
