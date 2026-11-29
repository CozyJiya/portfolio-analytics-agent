from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from portfolio_agent.catalog import Catalog  # noqa: E402
from portfolio_agent.database import Database  # noqa: E402
from portfolio_agent.llm import LLMResponse, Message, ToolCall, ToolSpec  # noqa: E402
from portfolio_agent.sql_safety import SafeSQLExecutor  # noqa: E402


@pytest.fixture()
def conn():
    c = Database.connect(read_only=True)
    yield c
    c.close()


@pytest.fixture()
def catalog(conn):
    return Catalog(conn)


@pytest.fixture()
def executor(conn):
    return SafeSQLExecutor(conn, max_rows=10_000)


@pytest.fixture(scope="session")
def ground_truth() -> list[dict[str, Any]]:
    return json.loads((ROOT / "ground_truth_dataset.json").read_text())["questions"]


class FakeLLM:
    """Scripted LLM agent. ``chat_script`` items are consumed in order:
    ``("tool", name, args)``, ``("tools", [(name, args), ...])``, ``("text", "...")`` or an Exception.
    """

    model = "fake-model"

    def __init__(self, chat_script=None) -> None:
        self.chat_script = list(chat_script or [])
        self.chat_calls: list[list[Message]] = []
        self.systems: list[str] = []

    def chat(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        self.chat_calls.append(list(messages))
        self.systems.append(system)
        if not self.chat_script:
            return LLMResponse(text="done", tool_calls=[])
        item = self.chat_script.pop(0)
        if isinstance(item, Exception):
            raise item
        if item[0] == "tool":
            return LLMResponse(text=None, tool_calls=[ToolCall(name=item[1], args=item[2], id=f"c{len(self.chat_calls)}")])
        if item[0] == "tools":
            return LLMResponse(text=None, tool_calls=[ToolCall(name=n, args=a, id=f"c{len(self.chat_calls)}-{i}") for i, (n, a) in enumerate(item[1])])
        return LLMResponse(text=item[1], tool_calls=[])


def sql_call(sql, purpose="answer the question"):
    return ("tool", "query_database", {"sql": sql, "purpose": purpose})


@pytest.fixture()
def fake_llm_factory():
    return FakeLLM
