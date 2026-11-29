"""LLM abstraction + Google Gemini implementation.

The agent talks to a tiny provider-neutral interface (``LLMClient``) so that
(a) the agent loop can be unit-tested with a scripted fake model and
(b) swapping providers only touches this module.

Gemini specifics handled here:
* function calling with JSON-schema tool declarations;
* the model's own ``Content`` objects are replayed verbatim on later turns,
  which preserves *thought signatures* (required by Gemini 3+ for multi-turn
  function calling);
* retries with exponential backoff on 429 / 5xx / network errors.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------- neutral types
@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    id: str | None = None


@dataclass
class ToolResult:
    name: str
    content: dict[str, Any]
    call_id: str | None = None


@dataclass
class Message:
    role: Literal["user", "assistant", "tool"]
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    raw: Any = None  # provider-native representation, replayed as-is when present


@dataclass
class LLMResponse:
    text: str | None
    tool_calls: list[ToolCall]
    raw: Any = None
    usage: dict[str, int] = field(default_factory=dict)

    def as_message(self) -> Message:
        return Message(role="assistant", text=self.text, tool_calls=self.tool_calls, raw=self.raw)


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    model: str

    def chat(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse: ...



# ----------------------------------------------------------------------- Gemini
class GeminiClient:
    RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.8-flash",
        max_retries: int = 4,
        temperature: float | None = None,
    ) -> None:
        from google import genai  # imported lazily so offline mode needs no SDK

        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        self._client = genai.Client(api_key=api_key)
        self._models = self._client.models  # kept as an attribute so tests can stub it
        self.model = model
        self.max_retries = max_retries
        # Gemini 3+ recommends leaving temperature at its default (1.0); keep it
        # configurable for older models where temperature=0 helps determinism.
        self.temperature = temperature

    # -- conversion helpers -------------------------------------------------
    @staticmethod
    def _to_contents(messages: list[Message]) -> list[Any]:
        from google.genai import types

        contents: list[Any] = []
        for m in messages:
            if m.role == "user":
                contents.append(types.Content(role="user", parts=[types.Part(text=m.text or "")]))
            elif m.role == "assistant":
                if m.raw is not None:
                    contents.append(m.raw)
                    continue
                parts = [types.Part(text=m.text)] if m.text else []
                parts += [
                    types.Part(function_call=types.FunctionCall(name=c.name, args=c.args, id=c.id))
                    for c in m.tool_calls
                ]
                contents.append(types.Content(role="model", parts=parts))
            elif m.role == "tool":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id=r.call_id, name=r.name, response=r.content
                                )
                            )
                            for r in m.tool_results
                        ],
                    )
                )
        return contents

    @staticmethod
    def _usage(resp: Any) -> dict[str, int]:
        meta = getattr(resp, "usage_metadata", None)
        if not meta:
            return {}
        return {
            "prompt_tokens": getattr(meta, "prompt_token_count", 0) or 0,
            "output_tokens": getattr(meta, "candidates_token_count", 0) or 0,
            "total_tokens": getattr(meta, "total_token_count", 0) or 0,
        }

    def _call(self, contents: list[Any], config: Any) -> Any:
        from google.genai import errors

        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                return self._models.generate_content(model=self.model, contents=contents, config=config)
            except errors.APIError as exc:
                retryable = getattr(exc, "code", None) in self.RETRYABLE_STATUS
                if not retryable or attempt == self.max_retries:
                    raise LLMError(f"Gemini API error ({getattr(exc, 'code', '?')}): {exc}") from exc
            except (ConnectionError, TimeoutError, OSError) as exc:
                if attempt == self.max_retries:
                    raise LLMError(f"Network error talking to Gemini: {exc}") from exc
            sleep_for = delay + random.uniform(0, delay / 2)
            logger.warning("Gemini call failed (attempt %d), retrying in %.1fs", attempt + 1, sleep_for)
            time.sleep(sleep_for)
            delay = min(delay * 2, 20)
        raise LLMError("unreachable")  # pragma: no cover

    # -- public API -------------------------------------------------------------
    def chat(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name, description=t.description, parameters_json_schema=t.parameters
                        )
                        for t in tools
                    ]
                )
            ]
            if tools
            else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        resp = self._call(self._to_contents(messages), config)
        if not resp.candidates or resp.candidates[0].content is None:
            feedback = getattr(resp, "prompt_feedback", None)
            raise LLMError(f"Gemini returned no candidates (prompt_feedback={feedback})")

        content = resp.candidates[0].content
        parts = content.parts or []
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
        calls = [
            ToolCall(name=p.function_call.name, args=dict(p.function_call.args or {}), id=p.function_call.id)
            for p in parts
            if getattr(p, "function_call", None)
        ]
        return LLMResponse(text=text or None, tool_calls=calls, raw=content, usage=self._usage(resp))


def build_llm_client(settings: Any) -> LLMClient | None:
    """Return a Gemini client, or None when no API key is configured (offline mode)."""
    if not settings.gemini_api_key:
        return None
    return GeminiClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        max_retries=settings.llm_max_retries,
    )
