"""Streaming reply text out of an agent while it is generated."""

from __future__ import annotations

from typing import Any

import pytest

from openjarvis.agents._stubs import (
    SentenceSegmenter,
    _merge_tool_call_fragment,
    find_output_filter,
)
from openjarvis.agents.orchestrator import OrchestratorAgent
from openjarvis.core.types import ToolResult
from openjarvis.engine._stubs import InferenceEngine, StreamChunk
from openjarvis.security.guardrails import GuardrailsEngine, SecurityBlockError
from openjarvis.security.scanner import PIIScanner
from openjarvis.security.types import RedactionMode
from openjarvis.tools._stubs import BaseTool, ToolSpec


class _StreamingEngine(InferenceEngine):
    """Engine whose ``stream_full`` replays scripted turns chunk by chunk."""

    engine_id = "scripted"

    def __init__(self, turns: list[list[StreamChunk]]) -> None:
        self._turns = list(turns)
        self.stream_calls = 0
        self.generate_calls = 0

    def generate(self, messages, *, model, **kwargs) -> dict[str, Any]:
        self.generate_calls += 1
        raise AssertionError("streaming path must not call generate()")

    async def stream(self, messages, *, model, **kwargs):
        yield ""  # pragma: no cover

    async def stream_full(self, messages, *, model, **kwargs):
        self.stream_calls += 1
        for chunk in self._turns.pop(0):
            yield chunk

    def list_models(self) -> list[str]:
        return ["test-model"]

    def health(self) -> bool:
        return True


def _text_turn(*pieces: str) -> list[StreamChunk]:
    return [StreamChunk(content=p) for p in pieces] + [
        StreamChunk(
            finish_reason="stop",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )
    ]


class _EchoTool(BaseTool):
    tool_id = "echo"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="echo",
            description="Echo text.",
            parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        )

    def execute(self, **params) -> ToolResult:
        self.calls.append(params)
        return ToolResult(tool_name="echo", content=params.get("text", ""))


# -- SentenceSegmenter ------------------------------------------------------


def test_segmenter_emits_only_finished_sentences():
    segmenter = SentenceSegmenter()

    assert segmenter.feed("¡Hola, Ji") == []
    assert segmenter.feed("o! ¿Qué tal su ") == ["¡Hola, Jio!"]
    assert segmenter.feed("día?\n- Primer punto\n- Segun") == [
        "¿Qué tal su día?",
        "- Primer punto",
    ]
    assert segmenter.flush() == "- Segun"
    assert segmenter.flush() == ""


def test_segmenter_keeps_decimals_and_times_together():
    segmenter = SentenceSegmenter()

    assert segmenter.feed("Son las 10:30 y vale 3.5 euros. Listo") == [
        "Son las 10:30 y vale 3.5 euros."
    ]
    assert segmenter.flush() == "Listo"


# -- tool-call fragments ----------------------------------------------------


def test_merge_tool_call_fragments_joins_split_arguments():
    calls: dict[int, dict[str, str]] = {}
    _merge_tool_call_fragment(
        calls,
        {"index": 0, "id": "call_a", "function": {"name": "echo", "arguments": '{"te'}},
    )
    _merge_tool_call_fragment(
        calls, {"index": 0, "function": {"arguments": 'xt": "hi"}'}}
    )
    _merge_tool_call_fragment(
        calls,
        {"index": 1, "id": "call_b", "function": {"name": "echo", "arguments": {}}},
    )

    assert calls == {
        0: {"id": "call_a", "name": "echo", "arguments": '{"text": "hi"}'},
        1: {"id": "call_b", "name": "echo", "arguments": "{}"},
    }


# -- output filter lookup ---------------------------------------------------


def test_find_output_filter_walks_wrapped_engines():
    inner = _StreamingEngine([])
    guarded = GuardrailsEngine(inner, scanners=[PIIScanner()])

    class _Telemetry:
        def __init__(self, engine):
            self._engine = engine

    assert find_output_filter(inner) is None
    assert find_output_filter(_Telemetry(guarded)) == guarded.filter_output_text


def test_filter_output_text_matches_generate_policy():
    inner = _StreamingEngine([])
    email = "test@example.com"

    redact = GuardrailsEngine(inner, scanners=[PIIScanner()], mode=RedactionMode.REDACT)
    warn = GuardrailsEngine(inner, scanners=[PIIScanner()], mode=RedactionMode.WARN)
    block = GuardrailsEngine(inner, scanners=[PIIScanner()], mode=RedactionMode.BLOCK)
    no_output_scan = GuardrailsEngine(
        inner, scanners=[PIIScanner()], mode=RedactionMode.BLOCK, scan_output=False
    )

    assert email not in redact.filter_output_text(f"Escriba a {email}.")
    assert warn.filter_output_text(f"Escriba a {email}.") == f"Escriba a {email}."
    with pytest.raises(SecurityBlockError):
        block.filter_output_text(f"Escriba a {email}.")
    assert no_output_scan.filter_output_text(email) == email
    assert redact.filter_output_text("Hola, Jhio.") == "Hola, Jhio."


# -- orchestrator streaming -------------------------------------------------


def test_orchestrator_streams_sentences_while_generating():
    engine = _StreamingEngine(
        [_text_turn("¡Vaya, por fin ", "aparece! Empezaba a ", "aburrirme. ¿Qué tal?")]
    )
    agent = OrchestratorAgent(engine, "test-model")
    heard: list[str] = []

    result = agent.run("Hola", on_text=heard.append)

    assert heard == ["¡Vaya, por fin aparece!", "Empezaba a aburrirme.", "¿Qué tal?"]
    assert result.content == "¡Vaya, por fin aparece! Empezaba a aburrirme. ¿Qué tal?"
    assert result.metadata["completion_tokens"] == 5
    assert engine.generate_calls == 0
    assert agent.supports_text_streaming


def test_orchestrator_streaming_runs_tools_then_streams_the_answer():
    tool = _EchoTool()
    engine = _StreamingEngine(
        [
            [
                StreamChunk(
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "echo", "arguments": '{"text": "ok"}'},
                        }
                    ]
                ),
                StreamChunk(finish_reason="tool_calls"),
            ],
            _text_turn("Guardado, Jhio. Nada se me olvida."),
        ]
    )
    agent = OrchestratorAgent(engine, "test-model", tools=[tool])
    heard: list[str] = []

    result = agent.run("Recuerda esto", on_text=heard.append)

    assert tool.calls == [{"text": "ok"}]
    assert heard == ["Guardado, Jhio.", "Nada se me olvida."]
    assert result.content == "Guardado, Jhio. Nada se me olvida."
    assert result.turns == 2


def test_orchestrator_streaming_never_leaks_redacted_text():
    email = "test@example.com"
    engine = GuardrailsEngine(
        _StreamingEngine([_text_turn(f"Escríbale a {email}. ", "Le ayudo.")]),
        scanners=[PIIScanner()],
        mode=RedactionMode.REDACT,
    )
    agent = OrchestratorAgent(engine, "test-model")
    heard: list[str] = []

    result = agent.run("¿A quién escribo?", on_text=heard.append)

    assert heard and all(email not in segment for segment in heard)
    assert email not in result.content
    assert heard[-1] == "Le ayudo."


def test_orchestrator_without_on_text_keeps_using_generate():
    class _GenerateEngine(_StreamingEngine):
        def generate(self, messages, *, model, **kwargs):
            self.generate_calls += 1
            return {"content": "Hola.", "usage": {}, "finish_reason": "stop"}

    engine = _GenerateEngine([])
    result = OrchestratorAgent(engine, "test-model").run("Hola")

    assert result.content == "Hola."
    assert engine.generate_calls == 1
    assert engine.stream_calls == 0


def test_structured_orchestrator_does_not_claim_streaming():
    agent = OrchestratorAgent(_StreamingEngine([]), "test-model", mode="structured")

    assert not agent.supports_text_streaming
