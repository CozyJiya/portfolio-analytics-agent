from conftest import sql_call

from portfolio_agent.agent import EXPOSURE_TOOL, SQL_TOOL, PortfolioAgent
from portfolio_agent.config import Settings
from portfolio_agent.database import Database
from portfolio_agent.evaluation import PASS, Evaluator
from portfolio_agent.llm import LLMError
from portfolio_agent.sql_safety import SafeSQLExecutor


def make_agent(llm, **kw):
    return PortfolioAgent(llm=llm, conn=Database.connect(), settings=Settings(), **kw)


def test_llm_writes_sql_runs_it_and_answers(fake_llm_factory):
    llm = fake_llm_factory([sql_call("SELECT COUNT(*) AS n FROM portfolios"), ("text", "There are 13 portfolios.")])
    resp = make_agent(llm).ask("How many portfolios do we have in total?")
    assert resp.answer == "There are 13 portfolios."
    assert resp.tools_used == [SQL_TOOL]
    assert resp.tool_invocations[0].result.rows == [(13,)]
    # the original question reaches the LLM, and the schema is in its system prompt
    assert llm.chat_calls[0][0].text.startswith("How many portfolios do we have in total?")
    assert "CREATE TABLE" in llm.systems[0] and "status in ('Active', 'Passive')" in llm.systems[0]
    # the rows go back to the LLM for verification
    tool_msg = llm.chat_calls[1][-1]
    assert tool_msg.role == "tool" and tool_msg.tool_results[0].content["rows"] == [{"n": 13}]


def test_entity_hints_are_attached_to_the_question(fake_llm_factory):
    llm = fake_llm_factory([("text", "ok")])
    make_agent(llm).ask("Top 5 holdings by cost basis in the Growth Equity Fund")
    assert "portfolios.portfolio_name = 'Growth Equity Fund'" in llm.chat_calls[0][0].text


def test_agent_fixes_a_failing_query(fake_llm_factory):
    llm = fake_llm_factory([
        sql_call("SELECT SUM(aum) FROM portfolios"),
        sql_call("SELECT SUM(total_aum) AS aum FROM portfolios"),
        ("text", "Total AUM is $323,500,000."),
    ])
    resp = make_agent(llm).ask("What is our total AUM?")
    first, second = resp.tool_invocations
    assert "no such column" in first.error
    assert llm.chat_calls[1][-1].tool_results[0].content["error"]  # error was shown to the LLM
    assert second.result.ok and second.result.rows == [(323500000.0,)]


def test_zero_rows_triggers_a_check_and_the_agent_retries(fake_llm_factory):
    llm = fake_llm_factory([
        sql_call("SELECT portfolio_name FROM portfolios WHERE status = 'active'"),
        sql_call("SELECT portfolio_name FROM portfolios WHERE status = 'Active'"),
        ("text", "10 active portfolios."),
    ])
    resp = make_agent(llm).ask("Names of active portfolios?")
    checks = llm.chat_calls[1][-1].tool_results[0].content["checks"]
    assert any("0 rows" in c for c in checks)
    assert len(resp.tool_invocations[-1].result.rows) == 10


def test_unsafe_sql_from_the_llm_is_refused(fake_llm_factory):
    llm = fake_llm_factory([sql_call("DROP TABLE portfolios"), ("text", "I can't do that.")])
    resp = make_agent(llm).ask("delete everything")
    assert "Only read-only" in resp.tool_invocations[0].error


def test_routes_to_exposure_tool(fake_llm_factory):
    llm = fake_llm_factory([("tool", EXPOSURE_TOOL, {"portfolio": "international equity"}), ("text", "Energy 38%...")])
    resp = make_agent(llm).ask("Calculate the sector exposure breakdown for international equity")
    assert resp.tools_used == [EXPOSURE_TOOL]
    assert resp.tool_invocations[0].result.portfolio_name == "International Equity Fund"


def test_unknown_portfolio_error_is_returned_to_model(fake_llm_factory):
    llm = fake_llm_factory([("tool", EXPOSURE_TOOL, {"portfolio": "Moon Fund"}), ("text", "Unknown portfolio")])
    resp = make_agent(llm).ask("sector exposure of Moon Fund")
    content = llm.chat_calls[1][-1].tool_results[0].content
    assert "error" in content and "known_portfolios" in content
    assert resp.answer == "Unknown portfolio"


def test_hybrid_question_uses_both_tools(fake_llm_factory):
    llm = fake_llm_factory([
        sql_call("SELECT portfolio_name FROM portfolios ORDER BY total_aum DESC LIMIT 1"),
        ("tool", EXPOSURE_TOOL, {"portfolio": "Total Stock Market Index Fund"}),
        ("text", "The largest fund is ..."),
    ])
    resp = make_agent(llm).ask("What are the sector exposures of our largest portfolio by AUM?")
    assert resp.tools_used == [SQL_TOOL, EXPOSURE_TOOL]
    assert resp.llm_calls == 3


def test_parallel_tool_calls_in_one_turn(fake_llm_factory):
    llm = fake_llm_factory([
        ("tools", [(EXPOSURE_TOOL, {"portfolio": "Tech Innovation Fund"}), (EXPOSURE_TOOL, {"portfolio": "Growth Equity Fund"})]),
        ("text", "compared"),
    ])
    resp = make_agent(llm).ask("Compare sector exposures of Tech Innovation and Growth Equity")
    assert [i.result.portfolio_name for i in resp.tool_invocations] == ["Tech Innovation Fund", "Growth Equity Fund"]


def test_step_limit(fake_llm_factory):
    llm = fake_llm_factory([sql_call("SELECT 1")] * 20)
    resp = make_agent(llm).ask("loop forever")
    assert resp.error == "max_steps_reached" and len(resp.tool_invocations) == Settings().max_agent_steps


def test_llm_failure_falls_back_to_keyword_routing(fake_llm_factory):
    llm = fake_llm_factory([LLMError("quota exceeded")])
    resp = make_agent(llm).ask("What are the sector exposures for the Tech Innovation Fund?")
    assert resp.mode == "fallback" and resp.tools_used == [EXPOSURE_TOOL]
    assert "Technology" in resp.answer


def test_offline_mode_without_llm():
    agent = make_agent(None, use_llm=False)
    resp = agent.ask("Calculate the sector exposure breakdown for international equity")
    assert resp.mode == "offline" and resp.tool_invocations[0].result.portfolio_name == "International Equity Fund"
    resp = agent.ask("How many portfolios do we have?")
    assert "API_KEY" in resp.answer and resp.error


def test_input_validation_and_cache(fake_llm_factory):
    llm = fake_llm_factory([("text", "Hello! Ask me about portfolios.")])
    agent = make_agent(llm)
    assert agent.ask("   ").error == "empty_question"
    assert agent.ask("x" * 5000).error == "question_too_long"
    first = agent.ask("hi")
    second = agent.ask("  HI ")
    assert not first.cached and second.cached and second.answer == first.answer
    assert len(llm.chat_calls) == 1


def test_evaluator_end_to_end_with_scripted_llm(fake_llm_factory, ground_truth):
    """Wire the real evaluator to a scripted agent that answers every question correctly,
    including an exploratory query and a failed query before the final one."""
    script = []
    for q in ground_truth:
        if q["type"] == "text2sql":
            script += [
                sql_call("SELECT DISTINCT status FROM portfolios", "check stored values"),
                sql_call("SELECT nonsense FROM portfolios"),
                sql_call(q["ground_truth"]["sql_query"]),
                ("text", "answer"),
            ]
        else:
            script += [("tool", EXPOSURE_TOOL, {"portfolio": q["ground_truth"]["parameters"]["portfolio_name"]}), ("text", "answer")]
    agent = make_agent(fake_llm_factory(script))
    evaluator = Evaluator(agent, SafeSQLExecutor(Database.connect(), max_rows=10_000), Settings().data_dir)
    results = [evaluator.evaluate_question(q) for q in ground_truth]
    assert all(r.verdict == PASS for r in results), [(r.id, r.reason) for r in results if r.verdict != PASS]
    assert all(r.routing_correct for r in results)


def test_evaluator_flags_wrong_routing(fake_llm_factory, ground_truth):
    q9 = next(q for q in ground_truth if q["id"] == 9)
    llm = fake_llm_factory([sql_call("SELECT 1"), ("text", "x")])
    evaluator = Evaluator(make_agent(llm), SafeSQLExecutor(Database.connect()), Settings().data_dir)
    r = evaluator.evaluate_question(q9)
    assert r.verdict != PASS and not r.routing_correct
