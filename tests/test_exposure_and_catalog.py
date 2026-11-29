import pytest

from portfolio_agent.catalog import PortfolioResolutionError
from portfolio_agent.config import get_settings
from portfolio_agent.evaluation import reference_sector_exposure
from portfolio_agent.tools import ExposureCalculator


@pytest.mark.parametrize(
    "ref, expected",
    [
        ("Tech Innovation Fund", "Tech Innovation Fund"),
        ("tech innovation fund", "Tech Innovation Fund"),
        ("international equity", "International Equity Fund"),
        ("7", "International Equity Fund"),
        ("portfolio 3", "Tech Innovation Fund"),
        ("Growth Equty Fund", "Growth Equity Fund"),  # typo
        ("total international index", "Total International Index Fund"),
    ],
)
def test_resolve_portfolio(catalog, ref, expected):
    assert catalog.resolve_portfolio(ref).portfolio_name == expected


@pytest.mark.parametrize("ref", ["", "99", "zzz unknown", "total"])
def test_resolve_portfolio_errors(catalog, ref):
    with pytest.raises(PortfolioResolutionError):
        catalog.resolve_portfolio(ref)


def test_entity_linking(catalog):
    links = {(l.column, l.value) for l in catalog.link_entities("Calculate the sector exposure breakdown for international equity")}
    assert ("portfolio_name", "International Equity Fund") in links
    assert ("strategy_type", "Sector") not in links  # generic schema word, not a filter

    links = {(l.column, l.value) for l in catalog.link_entities("total AUM for portfolios with high target risk level")}
    assert ("target_risk_level", "High") in links


def test_schema_prompt_contains_value_profile(catalog):
    prompt = catalog.schema_prompt()
    assert "CREATE TABLE portfolios" in prompt or "CREATE TABLE IF NOT EXISTS portfolios" in prompt
    assert "status in ('Active', 'Passive')" in prompt
    assert "'International Equity Fund'" in prompt


def test_tech_fund_is_all_technology(conn):
    res = ExposureCalculator(conn).calculate("Tech Innovation Fund")
    assert res.as_mapping() == {"Technology": 100.0}


def test_international_equity_exposures(conn):
    res = ExposureCalculator(conn).calculate("International Equity Fund")
    assert res.as_mapping() == {"Energy": 38.0, "Technology": 36.0, "Automotive": 15.0, "Consumer Staples": 11.0}


def test_bonds_excluded_and_renormalised(conn):
    res = ExposureCalculator(conn).calculate("Conservative Income Fund")
    assert res.n_bond_holdings == 4
    assert res.excluded_bond_weight_pct == pytest.approx(68.0)
    assert sum(res.as_mapping().values()) == pytest.approx(100.0)
    assert res.as_mapping()["Financials"] == pytest.approx(46.875)
    # share of the whole portfolio is reported too
    fin = next(e for e in res.exposures if e.sector == "Financials")
    assert fin.portfolio_weight_pct == pytest.approx(15.0)


def test_all_bond_portfolio_has_no_exposure(conn):
    res = ExposureCalculator(conn).calculate("Fixed Income Plus")
    assert res.exposures == [] and "no equity" in res.note


def test_matches_independent_reference_for_every_portfolio(conn, catalog):
    calc = ExposureCalculator(conn, catalog)
    data_dir = get_settings().data_dir
    for name in catalog.names():
        got = calc.calculate(name).as_mapping()
        ref = reference_sector_exposure(data_dir, name)
        assert set(got) == set(ref), name
        for sector in ref:
            assert got[sector] == pytest.approx(ref[sector], abs=1e-3), (name, sector)


def test_market_value_weighting_sums_to_100(conn):
    res = ExposureCalculator(conn).calculate("Total Stock Market Index Fund", weighting="market_value")
    assert sum(res.as_mapping().values()) == pytest.approx(100.0, abs=0.01)
