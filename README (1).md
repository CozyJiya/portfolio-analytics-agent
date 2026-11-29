# Portfolio Analytics Agent

**Author:** Jiya Rathod · PL Capital AI Engineer internship, Round 2 technical assessment

A command-line AI agent that answers natural-language questions about investment portfolios.
**Google Gemini itself is the agent.** For each question it:

1. **writes a SQL query** for the portfolio database and runs it through a safe, read-only tool;
2. **checks the result** - does it apply every filter, have the right shape, look plausible? - and
   fixes and re-runs the query if not;
3. uses the **sector exposure calculator** for sector breakdowns;
4. **answers in plain English**.

| Tool the agent can call | What it does |
|---|---|
| **`query_database(sql, purpose)`** | Validates and runs the SQL the agent wrote (read-only, sandboxed) and returns the rows plus automatic checks (0 rows, NULL columns, duplicates, truncation). |
| **`calculate_sector_exposure(portfolio)`** | Deterministic Python + SQL. Adds up holding weights by sector, leaves out bonds, and scales the equity weights to sum to 100%. |

There's also an **evaluator** that runs the ground-truth questions through the agent and grades
the *results*, plus a Streamlit chat UI and a FastAPI REST API.

---

## Open the dashboard (easiest)

You need Python 3.10+ installed. Unzip the project, then:

- **Windows:** double-click `run_dashboard.bat`
- **Mac / Linux:** run `./run_dashboard.sh` in a terminal from the project folder

The first run installs everything (1-2 minutes). Your browser then opens
**http://localhost:8501**. Paste your Gemini key in the sidebar (or put it in `.env`) to enable
database questions; sector-exposure questions work even without a key.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env          # then put your Gemini key in .env  (https://aistudio.google.com/apikey)
```

The model defaults to `gemini-3.8-flash`; override it with `GEMINI_MODEL`.

```bash
# Ask one question (shows the tool call, the SQL and the result table)
python main.py "Show me the top 5 holdings by cost basis in the Growth Equity Fund"

# Interactive mode
python main.py

# Run the evaluation against ground_truth_dataset.json
python evaluate.py            # writes results/eval_report.md and results/eval_report.json
python evaluate.py -v --show-answers --ids 7 8
python evaluate.py --repeat 3 # run each question 3 times to check consistency

# Tests (no API key needed; the LLM is mocked)
python -m pytest -q

# Web UI (chat in the browser - opens http://localhost:8501)
streamlit run app_streamlit.py

# REST API
uvicorn api:app --reload      # API docs at http://localhost:8000/docs
python -m portfolio_agent.database --out portfolio_database.db   # save the DB as a file
```

### Web UI

`streamlit run app_streamlit.py` opens a one-page chat app:

- click an example question or type your own;
- each reply shows every step the agent took - the agent's stated purpose, the SQL it wrote, the
  result table (CSV download), the automatic checks - or the sector-exposure chart; a query that
  failed and was then fixed is shown as such;
- paste a Gemini key in the sidebar if it isn't in `.env` (kept in memory only);
- a badge shows whether Gemini is connected, or that the app is in offline mode.

![UI](docs/ui.png)

**Without an API key**, everything still runs in *offline mode*. A keyword router sends exposure
questions to the calculator, which works end to end. Database questions return a clear message
that an API key is needed. The same fallback takes over if the LLM fails mid-session (quota,
outage).

---

## Architecture

```mermaid
flowchart TD
    U[User question<br/>CLI · Streamlit · REST] --> V[Input validation<br/>+ response cache]
    V --> C[Catalog: entity hints<br/>'international equity' → International Equity Fund]
    C --> A{Gemini agent<br/>function calling<br/>system prompt: schema + data profile + rules}
    A -- "query_database(sql)" --> S[Safety checks<br/>one SELECT · no DDL/DML · EXPLAIN]
    S --> X[Read-only execution<br/>authorizer · timeout · row cap]
    X --> K[Automatic checks<br/>0 rows · NULL columns · duplicates]
    K -- rows + checks, or error --> A
    A -- "calculate_sector_exposure(portfolio)" --> EXP[Exposure calculator<br/>equities only, normalised to 100%]
    EXP -- exposures --> A
    A -- "verified: answer in plain English" --> ANS[Answer + every step's SQL and results]
    DB[(In-memory SQLite<br/>schema + CSVs)] --- X
    DB --- EXP
```

Gemini sees the user's question exactly as asked. It writes and runs as many queries as it needs
(an exploratory query to check stored values, a corrected query after an error), verifies the last
result against the question, and only then answers. Hybrid questions such as *"sector exposures of
our largest fund by AUM"* use both tools: SQL first, then the calculator. Every tool call is
recorded so the CLI and UI can show it and the evaluator can grade the final query.

### Project layout

```
main.py                    CLI agent (one-shot or interactive)
evaluate.py                evaluation CLI
api.py                     FastAPI REST API
app_streamlit.py           Streamlit chat UI
portfolio_agent/
  agent.py                 PortfolioAgent: LLM agent loop + prompt, offline fallback, cache
  llm.py                   LLM interface + Gemini client (function calling, retries)
  tools/sql_tool.py        runs the agent's SQL safely + automatic result checks
  tools/exposure_tool.py   sector exposure calculator
  catalog.py               schema + data profile, entity linking, name resolution
  sql_safety.py            SQL validation + sandboxed execution
  database.py              builds the SQLite DB from schema + CSVs
  evaluation.py            result comparison, independent exposure reference, reports
  config.py                settings from env / .env
tests/                     86 tests (safety, tools, agent loop, Gemini adapter, evaluator, API)
```

---

## Design decisions

**Gemini is the agent.** One model reads the user's question, writes the SQL, inspects the
result and answers. An earlier version had a router model that rephrased the question for a
separate SQL-writing call. Live testing showed the rephrasing added requests the user never made
("…also list each portfolio"), which changed the answers, so the LLM now always works from the
question as asked.

**Verify before answering.** The system prompt gives the agent an explicit procedure: work out the
filters and answer shape the question needs, write the query, then check the result - every
filter applied, right shape (a single total is one row), plausible numbers - and fix and re-run if
anything is off. The tool helps with automatic checks returned with every result (0 rows, a column
NULL in every row, duplicate rows from a fanned-out join, truncation). SQL errors come back as tool
errors, so the agent corrects its own query.

**Giving the model the right context ("RAG-lite").** The agent's system prompt contains:
- the DDL;
- a *data profile* read from the data itself: the actual values in categorical columns
  (`status in ('Active','Passive')`, `target_risk_level in ('High','Low','Medium')`), date
  ranges and row counts. Most Text-to-SQL errors are wrong filter values (`'active'` vs
  `'Active'`), and this prevents them;
- *entity hints* attached to the question, e.g. `"international equity" →
  portfolios.portfolio_name = 'International Equity Fund'` or `"high" → target_risk_level = 'High'`;
- business rules: market value = `quantity × current_price`, weights are fractions, bonds have no
  sector.

With 9 tables the full schema fits easily in the prompt, so retrieval *adds* context rather than
filtering tables out. The system prompt is identical for every question, so providers can cache
it.

**Gemini integration.** `llm.py` defines a small provider-neutral interface, so the agent loop can
be tested with a scripted fake model. The Gemini client converts it to Gemini function calling,
replays the model's own turns unchanged (Gemini 3+ requires its thought signatures back) and
retries on rate limits and server errors.

**SQL safety (layered).**
1. Static checks: exactly one statement, must start with `SELECT`/`WITH`, no
   DDL/DML/`PRAGMA`/`ATTACH` keywords outside string literals.
2. `EXPLAIN QUERY PLAN` before running, to catch errors early.
3. The engine enforces read-only: `PRAGMA query_only` plus an SQLite **authorizer** that only
   allows read operations.
4. Resource limits: a wall-clock timeout, an instruction budget (stops runaway recursive CTEs)
   and a row cap.

Internal queries in the exposure tool use parameter binding.

**Exposure calculation.** The brief says to combine each holding's weight with its sector and
ignore bonds. The tool sums `holdings.current_weight` per sector over **equity holdings only**,
then scales so the equity sectors add to **100%**. Each sector also reports its share of the
*whole* portfolio, and the bond weight that was left out, so the scaling hides nothing. Example:
Conservative Income Fund is 68% bonds, so its JPM position is 46.88% of equity exposure but 15% of
the portfolio. A `market_value` weighting (`quantity × current_price`) is also available as a
cross-check. Portfolios can be referred to by id, exact name or a loose/misspelled name
("international equity", "Growth Equty"). An ambiguous name returns the candidates instead of a
guess.

**Concurrency.** The database is built once in memory and *cloned* for each consumer with the
SQLite backup API. Each API worker thread has its own agent and connection, so nothing is shared
across threads. `tests/test_api.py` sends 32 concurrent requests.

---

## Evaluation methodology

`evaluate.py` runs each ground-truth question through the full agent and grades it.

**Text-to-SQL questions are graded on results, not SQL text.** Different SQL can be equally
correct, so the evaluator runs both the reference SQL and the agent's SQL and compares the outputs:

- **Columns are matched by value, not by name**: `avg_price` vs `average_price` doesn't matter.
  Every reference column must appear in the agent's result. **Extra columns are allowed** (e.g.
  an extra `symbol`).
- **Rows are compared as a multiset.** Order is ignored, but whether it matches is reported.
- **Numeric tolerance** covers float error and `ROUND(x, 2)` differences. A column may also differ
  by ×100 (fraction vs percent).
- **ID columns are optional.** Reference columns like `holding_id` are internal keys the user didn't
  ask for. They may be left out as long as the other columns still identify every row; the verdict
  says when this applied.
- Verdicts: **PASS** (all reference columns and rows reproduced), **PARTIAL** (the right
  rows/entities but some metric columns missing or different, e.g. Q8's "diversification
  metrics"; or every expected row present *plus* extra rows), **FAIL**. Only PASS counts toward
  accuracy.
- The agent may run several queries; the evaluator grades the **last successful one**, which the
  agent is instructed to make the query that answers the question.

**Exposure questions** must (1) route to `calculate_sector_exposure`, (2) resolve the expected
portfolio, and (3) match an **independent pandas implementation** computed directly from the CSVs,
within 0.01 percentage points.

**Also reported:** routing accuracy, latency, queries run / failed, and **query cost**. The
evaluator counts how many SQLite virtual-machine instructions the agent's SQL executes compared
with the reference SQL. This is a proxy for logical I/O and rewards more efficient queries.

**The evaluator is tested too** (`tests/test_evaluation.py`). Seven hand-written *equivalent*
queries (different aliases, column order, extra columns, no rounding, fractions instead of
percents) must PASS. Five *wrong* queries (wrong filter, wrong sort, bonds counted in sector
averages, …) must not PASS.

### Results

Run `python evaluate.py --repeat 2` with your Gemini key (each question twice); it prints the
scores and writes the full per-question report, with the agent's SQL and answers, to
`results/eval_report.md`.

| Mode | Text-to-SQL (8) | Exposure (2) | Total PASS | PARTIAL | FAIL | Routing | Avg latency |
|---|---|---|---|---|---|---|---|
| Gemini (`gemini-3.8-flash`) | not run yet: needs a Gemini API key (`python evaluate.py --repeat 2`) | | | | | | |
| Offline (no LLM) | 0/8 (needs Gemini) | 2/2 | 2/10 | 0 | 8 | - | - |

Things to expect in the report:

- **Q6 / Q7 ("…in *each* sector / for *each* portfolio")**: if the agent lists every sector or
  portfolio, including empty ones (no securities, 0% technology), the result is PARTIAL. The
  reference SQL uses inner joins and leaves those out. Every expected row is still present with
  the right values; the difference is a reading of "each".
- **Q8 ("…show their diversification metrics")**: open-ended. The right portfolios with different
  metrics than the reference's single ratio are graded PARTIAL.

---

## Limitations & next steps

- LLM output can vary between runs. Use `--repeat N` to measure pass rates; caching only applies
  to identical questions.
- Q8's "diversification metrics" is open-ended. A reasonable alternative metric is graded PARTIAL,
  not PASS. An LLM-as-judge pass could grade such answers more flexibly.
- The written answer isn't graded; the underlying tool result is. A faithfulness check (numbers in
  the answer must appear in the tool output) would be a good addition.
- `holdings.current_weight` is static and doesn't always match `quantity × current_price` in the
  sample data. The calculator uses weights, as specified, and offers market-value weighting as an
  alternative.
- For a larger schema, the catalog would select relevant tables (embeddings over table/column
  descriptions) instead of sending the full DDL.
