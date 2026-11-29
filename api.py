"""REST API for the portfolio agent (FastAPI).

Run:  uvicorn api:app --reload
Docs: http://localhost:8000/docs

Concurrency: FastAPI runs sync endpoints in a thread pool. Each worker thread
gets its own ``PortfolioAgent`` (and therefore its own SQLite connection, cloned
from the in-memory master DB), so requests from many users run in parallel
without sharing connections. The Gemini client is stateless per call.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from portfolio_agent import PortfolioAgent
from portfolio_agent.catalog import PortfolioResolutionError
from portfolio_agent.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
settings = get_settings()
app = FastAPI(
    title="Portfolio Analytics Agent",
    version="1.0.0",
    description="Ask natural-language questions about portfolios; get answers backed by SQL or the sector exposure calculator.",
)

_local = threading.local()


def get_agent() -> PortfolioAgent:
    agent = getattr(_local, "agent", None)
    if agent is None:
        agent = _local.agent = PortfolioAgent(settings=settings)
    return agent


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=settings.max_question_chars,
                          examples=["What is the total AUM of high-risk portfolios?"])
    use_cache: bool = True


class ToolCallOut(BaseModel):
    name: str
    args: dict[str, Any]
    output: dict[str, Any] | None
    error: str | None
    elapsed_ms: float


class AskResponse(BaseModel):
    question: str
    answer: str
    mode: str
    tools_used: list[str]
    tool_invocations: list[ToolCallOut]
    llm_calls: int
    elapsed_ms: float
    error: str | None
    cached: bool


@app.get("/health")
def health() -> dict[str, Any]:
    agent = get_agent()
    return {"status": "ok", "llm_enabled": agent.llm is not None, "model": agent.llm.model if agent.llm else None}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> dict[str, Any]:
    return get_agent().ask(req.question, use_cache=req.use_cache).to_dict()


@app.get("/portfolios")
def portfolios() -> list[dict[str, Any]]:
    return [{"portfolio_id": p.portfolio_id, "portfolio_name": p.portfolio_name} for p in get_agent().catalog.portfolios]


@app.get("/portfolios/{portfolio}/sector-exposure")
def sector_exposure(
    portfolio: str,
    weighting: str = Query("weight", pattern="^(weight|market_value)$"),
) -> dict[str, Any]:
    """Direct access to the exposure calculator (no LLM). `portfolio` may be a name or an id."""
    try:
        return get_agent().exposure_tool.calculate(portfolio, weighting=weighting).to_dict()
    except PortfolioResolutionError as exc:
        raise HTTPException(status_code=404, detail={"error": str(exc), "candidates": exc.candidates}) from exc
