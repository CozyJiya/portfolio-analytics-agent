"""Streamlit UI for the Portfolio Analytics Agent (single page).

Run:  streamlit run app_streamlit.py
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from portfolio_agent import AgentResponse, PortfolioAgent
from portfolio_agent.agent import EXPOSURE_TOOL, SQL_TOOL
from portfolio_agent.config import get_settings
from portfolio_agent.llm import GeminiClient, LLMError

BAR_COLOR = "#257de0"  # one series of magnitudes -> one hue, no legend needed

EXAMPLES = {
    "🗄️ Ask the database": [
        "How many portfolios do we have in total?",
        "What is the total AUM for portfolios with high target risk level?",
        "Show me the top 5 holdings by cost basis in the Growth Equity Fund",
    ],
    "🥧 Sector exposure": [
        "What are the sector exposures for the Tech Innovation Fund?",
        "Calculate the sector exposure breakdown for international equity",
        "Which portfolio has the highest AUM, and what are its sector exposures?",
    ],
}
TOOL_LABELS = {SQL_TOOL: "🗄️ Database query", EXPOSURE_TOOL: "🥧 Sector exposure calculator"}

st.set_page_config(page_title="Portfolio Analytics Agent", page_icon="📊", layout="centered")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 860px;}
      .pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.8rem;
             font-weight:600; border:1px solid rgba(128,128,128,.35);}
      .pill.on  {color:#0a7d1f; border-color:#0aac23; background:rgba(10,172,35,.08);}
      .pill.off {color:#9a6400; border-color:#d28e05; background:rgba(242,166,0,.10);}
      .tool-line {font-size:0.82rem; opacity:.75; margin-top:-.4rem;}
      div[data-testid="stExpander"] details summary p {font-size:0.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------- agent
@st.cache_resource(show_spinner=False)
def build_agent(api_key: str | None, model: str) -> PortfolioAgent:
    settings = get_settings()
    if not api_key:
        return PortfolioAgent(settings=settings, use_llm=False)
    return PortfolioAgent(llm=GeminiClient(api_key=api_key, model=model), settings=settings)


settings = get_settings()
st.session_state.setdefault("history", [])

with st.sidebar:
    st.header("⚙️ Settings")
    typed_key = st.text_input(
        "Gemini API key",
        type="password",
        placeholder="Uses GEMINI_API_KEY from .env if empty",
        help="Kept in memory for this session only. Get one at aistudio.google.com/apikey",
    )
    model = st.text_input("Gemini model", value=settings.gemini_model)
    api_key = typed_key.strip() or settings.gemini_api_key

    try:
        agent = build_agent(api_key, model)
    except LLMError as exc:
        st.error(f"Could not start Gemini: {exc}")
        agent = build_agent(None, model)

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()

    st.divider()
    st.subheader("How it works")
    st.markdown(
        "Gemini is the agent. For your question it:\n\n"
        "1. **writes a SQL query** for the portfolio database and runs it (read-only, sandboxed);\n"
        "2. **checks the result** really answers what you asked - and fixes the query if not;\n"
        "3. uses the **🥧 sector exposure calculator** for sector breakdowns (bonds excluded);\n"
        "4. **answers in plain English**.\n\n"
        "Open the steps under any reply to see every query it ran."
    )
    with st.expander(f"Portfolios ({len(agent.catalog.portfolios)})"):
        st.markdown("\n".join(f"- {n}" for n in agent.catalog.names()))


# ------------------------------------------------------------------ header
online = agent.llm is not None
st.title("📊 Portfolio Analytics Agent")
st.markdown(
    "Ask questions about our portfolios in plain English: holdings, AUM, sectors, performance, risk.&nbsp; "
    + (
        f'<span class="pill on">● Gemini connected · {agent.llm.model}</span>'
        if online
        else '<span class="pill off">● Offline mode</span>'
    ),
    unsafe_allow_html=True,
)
if not online:
    st.info(
        "No API key, so only **sector exposure** questions work right now. "
        "Add a Gemini API key in the sidebar to unlock database questions.",
        icon="🔑",
    )


# ----------------------------------------------------------------- render
def exposure_chart(exposures: list[dict]) -> alt.Chart:
    df = pd.DataFrame(exposures)
    df["holdings_str"] = df["holdings"].apply(", ".join)
    base = alt.Chart(df).encode(
        y=alt.Y("sector:N", sort="-x", title=None, scale=alt.Scale(paddingInner=0.35),
                axis=alt.Axis(labelLimit=200, ticks=False, domain=False)),
        x=alt.X("exposure_pct:Q", title="% of equity holdings", scale=alt.Scale(domain=[0, 100]),
                axis=alt.Axis(grid=True, gridOpacity=0.3, domain=False, ticks=False, tickCount=5)),
    )
    bars = base.mark_bar(color=BAR_COLOR, cornerRadiusEnd=4).encode(
        tooltip=[
            alt.Tooltip("sector:N", title="Sector"),
            alt.Tooltip("exposure_pct:Q", title="% of equities", format=".2f"),
            alt.Tooltip("portfolio_weight_pct:Q", title="% of whole portfolio", format=".2f"),
            alt.Tooltip("holdings_str:N", title="Holdings"),
        ]
    )
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("exposure_pct:Q", format=".1f"))
    return (bars + labels).properties(height=alt.Step(34))


def offline_summary(resp: AgentResponse) -> str:
    """Plain-English answer for offline mode (the LLM normally writes this)."""
    inv = resp.tool_invocations[0] if resp.tool_invocations else None
    if inv is None:
        return resp.answer
    if inv.name == EXPOSURE_TOOL and inv.result is not None:
        r = inv.result
        if not r.exposures:
            return f"**{r.portfolio_name}** has no equity holdings, so it has no sector exposure."
        top = r.exposures[0]
        text = (f"**{r.portfolio_name}** holds equities in **{len(r.exposures)} sector(s)**. "
                f"The largest is **{top.sector}** at **{top.exposure_pct:.2f}%** of its equity holdings.")
        if r.n_bond_holdings:
            text += f" Bonds ({r.excluded_bond_weight_pct:.2f}% of the portfolio) are excluded."
        return text
    if inv.name == SQL_TOOL and agent.llm is None:
        return "🔑 Database questions need Gemini. Add a Gemini API key in the sidebar and ask again."
    if inv.name == EXPOSURE_TOOL and inv.error:
        return f"I couldn't work out which portfolio you mean. {inv.error}"
    return resp.answer


def render_sql(inv, fixed_later: bool) -> None:
    res = inv.result
    if res is None:
        st.warning(inv.error or "The database query failed.")
        return
    if res.purpose:
        st.caption(f"Agent's purpose: “{res.purpose}”")
    if not res.ok:
        st.code(res.sql, language="sql", wrap_lines=True)
        msg = f"This query failed: {res.error}"
        (st.info if fixed_later else st.warning)(msg + (" - the agent fixed it in a later step." if fixed_later else ""))
        return
    df = pd.DataFrame(res.rows, columns=res.columns)
    if df.shape == (1, 1) and pd.api.types.is_number(df.iat[0, 0]):
        st.metric(res.columns[0].replace("_", " ").title(), f"{df.iat[0, 0]:,.2f}".rstrip("0").rstrip("."))
    else:
        number_format = {
            c: st.column_config.NumberColumn(format="localized")
            for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not c.endswith("_id")
        }
        st.dataframe(df, use_container_width=True, hide_index=True, column_config=number_format)
        st.download_button("⬇️ Download CSV", df.to_csv(index=False), file_name="result.csv",
                           mime="text/csv", key=f"dl-{id(inv)}")
    st.markdown("**SQL query written by the agent**")
    st.code(res.sql, language="sql", wrap_lines=True)
    if res.checks:
        st.caption("Automatic checks: " + " · ".join(res.checks))
    else:
        st.caption("Automatic checks: no warnings ✓")


def render_exposure(inv) -> None:
    r = inv.result
    if r is None:
        st.warning(inv.error or "Exposure calculation failed.")
        return
    if not r.exposures:
        st.info(r.note or "No equity holdings.")
        return
    st.altair_chart(exposure_chart([e.__dict__ for e in r.exposures]), use_container_width=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Sectors", len(r.exposures))
    c2.metric("Equity share of portfolio", f"{r.equity_weight_pct:.1f}%")
    c3.metric("Bonds excluded", f"{r.excluded_bond_weight_pct:.1f}%")
    table = pd.DataFrame(
        [{"Sector": e.sector, "% of equities": round(e.exposure_pct, 2),
          "% of portfolio": round(e.portfolio_weight_pct, 2), "Holdings": ", ".join(e.holdings)}
         for e in r.exposures]
    )
    st.dataframe(table, use_container_width=True, hide_index=True)


def render_reply(resp: AgentResponse) -> None:
    if resp.mode == "llm":
        st.markdown(resp.answer or "_(no answer)_")
    else:
        st.markdown(offline_summary(resp))
        if resp.mode == "fallback":
            st.caption("⚠️ Gemini was unavailable, so this was answered without it.")

    meta = [TOOL_LABELS.get(t, t) for t in dict.fromkeys(resp.tools_used)] or ["💬 answered directly"]
    meta.append(f"{resp.elapsed_ms / 1000:.1f}s")
    if resp.cached:
        meta.append("cached")
    st.markdown(f'<div class="tool-line">{" · ".join(meta)}</div>', unsafe_allow_html=True)

    steps = [inv for inv in resp.tool_invocations if not (inv.name == SQL_TOOL and inv.result is None)]
    for n, inv in enumerate(steps, 1):
        label = TOOL_LABELS.get(inv.name, inv.name)
        failed = inv.error is not None
        title = f"Step {n}: {label}" + (" - failed" if failed else "") if len(steps) > 1 else f"How this was answered: {label}"
        with st.expander(title, expanded=resp.mode != "llm"):
            if inv.name == SQL_TOOL:
                later_ok = any(i.name == SQL_TOOL and i.error is None for i in steps[n:])
                render_sql(inv, fixed_later=later_ok)
            elif inv.name == EXPOSURE_TOOL:
                render_exposure(inv)


# -------------------------------------------------------------------- chat
pending = None
if not st.session_state.history:
    st.markdown("#### Try one of these")
    cols = st.columns(2)
    for col, (group, questions) in zip(cols, EXAMPLES.items()):
        with col:
            st.markdown(f"**{group}**")
            for q in questions:
                if st.button(q, use_container_width=True, key=f"ex-{q}"):
                    pending = q

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn.question)
    with st.chat_message("assistant"):
        render_reply(turn)

question = st.chat_input("Ask about portfolios, holdings, sectors, AUM…") or pending
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            resp = agent.ask(question)
        render_reply(resp)
    st.session_state.history.append(resp)
    if len(st.session_state.history) == 1:
        st.rerun()  # hide the example cards once the conversation starts
