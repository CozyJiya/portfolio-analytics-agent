"""Tests the Gemini adapter against real google-genai SDK types (network mocked)."""

import pytest

pytest.importorskip("google.genai")

from google.genai import errors, types  # noqa: E402

from portfolio_agent.llm import GeminiClient, LLMError, Message, ToolResult, ToolSpec  # noqa: E402


def response(parts):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=10, candidates_token_count=5, total_token_count=15),
    )


class FakeModels:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture()
def client(monkeypatch):
    c = GeminiClient(api_key="test-key", model="gemini-test", max_retries=2)
    monkeypatch.setattr("portfolio_agent.llm.time.sleep", lambda s: None)
    return c


TOOLS = [ToolSpec("query_database", "desc", {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]})]


def test_parses_function_call_and_replays_raw_content(client):
    call_part = types.Part(
        function_call=types.FunctionCall(name="query_database", args={"question": "count"}, id="abc"),
        thought_signature=b"sig",
    )
    client._models = FakeModels([response([call_part]), response([types.Part(text="13 portfolios")])])

    r1 = client.chat("sys", [Message(role="user", text="how many?")], TOOLS)
    assert r1.tool_calls[0].name == "query_database" and r1.tool_calls[0].args == {"question": "count"}
    assert r1.usage["total_tokens"] == 15

    history = [
        Message(role="user", text="how many?"),
        r1.as_message(),
        Message(role="tool", tool_results=[ToolResult(name="query_database", call_id="abc", content={"rows": [[13]]})]),
    ]
    r2 = client.chat("sys", history, TOOLS)
    assert r2.text == "13 portfolios" and not r2.tool_calls

    sent = client._models.calls[1]["contents"]
    assert sent[1].parts[0].thought_signature == b"sig"  # raw model content replayed verbatim
    fr = sent[2].parts[0].function_response
    assert fr.name == "query_database" and fr.id == "abc" and fr.response == {"rows": [[13]]}
    cfg = client._models.calls[0]["config"]
    assert cfg.system_instruction == "sys"
    assert cfg.tools[0].function_declarations[0].name == "query_database"


def test_thought_parts_are_not_returned_as_text(client):
    client._models = FakeModels([response([types.Part(text="thinking...", thought=True), types.Part(text="answer")])])
    assert client.chat("sys", [Message(role="user", text="q")], TOOLS).text == "answer"


def test_retries_on_429_then_succeeds(client):
    err = errors.ClientError(429, {"error": {"message": "rate limited", "status": "RESOURCE_EXHAUSTED"}})
    client._models = FakeModels([err, response([types.Part(text="ok")])])
    assert client.chat("sys", [Message(role="user", text="q")], TOOLS).text == "ok"


def test_non_retryable_error_raises_llm_error(client):
    err = errors.ClientError(400, {"error": {"message": "bad request", "status": "INVALID_ARGUMENT"}})
    client._models = FakeModels([err])
    with pytest.raises(LLMError, match="400"):
        client.chat("sys", [Message(role="user", text="q")], TOOLS)


def test_missing_key_rejected():
    with pytest.raises(LLMError):
        GeminiClient(api_key="")


def test_build_llm_client_needs_a_gemini_key():
    from portfolio_agent.config import Settings
    from portfolio_agent.llm import build_llm_client

    assert build_llm_client(Settings(gemini_api_key=None)) is None
    assert isinstance(build_llm_client(Settings(gemini_api_key="k")), GeminiClient)
