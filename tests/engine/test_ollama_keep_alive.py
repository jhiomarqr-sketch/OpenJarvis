"""JARVIS_OLLAMA_KEEP_ALIVE controls how long Ollama keeps the model loaded."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from openjarvis.core.types import Message, Role
from openjarvis.engine.ollama import OllamaEngine, _keep_alive

respx = pytest.importorskip("respx")

_DONE = {
    "message": {"role": "assistant", "content": "Hola."},
    "done": True,
    "prompt_eval_count": 3,
    "eval_count": 1,
}


@pytest.mark.parametrize(
    ("value", "expected"),
    [("", None), ("  ", None), ("60m", "60m"), ("-1", -1), ("3600", 3600)],
)
def test_keep_alive_parses_durations_and_seconds(monkeypatch, value, expected):
    monkeypatch.setenv("JARVIS_OLLAMA_KEEP_ALIVE", value)
    assert _keep_alive() == expected


def _sent_payloads(monkeypatch, keep_alive: str | None) -> list[dict]:
    if keep_alive is None:
        monkeypatch.delenv("JARVIS_OLLAMA_KEEP_ALIVE", raising=False)
    else:
        monkeypatch.setenv("JARVIS_OLLAMA_KEEP_ALIVE", keep_alive)
    engine = OllamaEngine(host="http://testhost:11434")
    messages = [Message(role=Role.USER, content="Hola")]
    payloads: list[dict] = []

    def reply(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        payloads.append(payload)
        if payload["stream"]:
            return httpx.Response(200, text=json.dumps(_DONE) + "\n")
        return httpx.Response(200, json=_DONE)

    async def consume() -> None:
        async for _ in engine.stream(messages, model="m"):
            pass
        async for _ in engine.stream_full(messages, model="m"):
            pass

    with respx.mock:
        respx.post("http://testhost:11434/api/chat").mock(side_effect=reply)
        engine.generate(messages, model="m")
        asyncio.run(consume())
    return payloads


def test_every_request_carries_keep_alive_when_set(monkeypatch):
    payloads = _sent_payloads(monkeypatch, "60m")

    assert len(payloads) == 3
    assert all(p["keep_alive"] == "60m" for p in payloads)


def test_requests_leave_ollama_default_when_unset(monkeypatch):
    payloads = _sent_payloads(monkeypatch, None)

    assert len(payloads) == 3
    assert all("keep_alive" not in p for p in payloads)
