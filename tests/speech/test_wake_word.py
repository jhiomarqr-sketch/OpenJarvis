"""Hands-free voice chat: waking the assistant by name."""

from __future__ import annotations

import io
import struct
import sys
import wave
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from openjarvis.cli import _voice_chat
from openjarvis.cli._voice_chat import (
    VOICE_EXIT,
    VoiceSession,
    listen_hands_free,
    read_voice_input,
    wake_request,
)
from openjarvis.core.config import load_config
from openjarvis.speech import voice_io

WAKE = ["Vivian"]


@pytest.mark.parametrize(
    "heard",
    [
        "Vivian",
        "Vivian, ¿estás ahí?",
        "¿Vivian, estás despierta?",
        "Hola, Vivian. ¿Me escuchas?",
        "Oye vivián, ¿sigues ahí?",
        "VIVIAN... despierta.",
    ],
)
def test_wake_only_phrases_just_wake(heard):
    assert wake_request(heard, WAKE) == ""


@pytest.mark.parametrize(
    "heard",
    [
        "Vivian, ¿qué hora es?",
        "Vivian, recuérdame estudiar mañana.",
        "Oye Vivian, ¿estás ahí? Necesito ayuda con un examen.",
    ],
)
def test_wake_word_with_a_request_returns_the_whole_utterance(heard):
    assert wake_request(heard, WAKE) == heard


@pytest.mark.parametrize(
    "heard",
    ["", "¿Qué hora es?", "Viviana llamó ayer", "Vivianita", "Vi vi an"],
)
def test_utterances_without_the_wake_word_are_ignored(heard):
    assert wake_request(heard, WAKE) is None


def test_any_configured_wake_word_matches():
    assert wake_request("Bibian, ¿estás ahí?", ["Vivian", "Bibian"]) == ""


# -- listen_hands_free ------------------------------------------------------


@dataclass
class _Speech:
    language: str = "es"
    hotwords: str = "Vivian"
    wake_words: list = field(default_factory=lambda: ["Vivian"])
    wake_replies: list = field(default_factory=lambda: ["Aquí estoy, Jhio."])
    wake_followup_seconds: float = 6.0


@dataclass
class _Config:
    speech: _Speech


class _Console:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def print(self, message) -> None:
        self.messages.append(str(message))


class _Stt:
    supports_hotwords = True

    def __init__(self, heard: list[str]) -> None:
        self.heard = list(heard)

    def transcribe(self, audio, **kwargs):
        return SimpleNamespace(text=self.heard.pop(0))


@pytest.fixture
def mic(monkeypatch):
    calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        voice_io,
        "wait_for_utterance",
        lambda **kw: calls.append(("wait", kw)) or b"audio",
    )
    monkeypatch.setattr(
        voice_io,
        "record_until_silence",
        lambda **kw: calls.append(("record", kw)) or b"audio",
    )
    return calls


@pytest.fixture
def spoken(monkeypatch):
    said: list[str] = []
    monkeypatch.setattr(
        _voice_chat, "speak", lambda text, console, s: said.append(text)
    )
    return said


def _session(monkeypatch, heard, **speech) -> VoiceSession:
    session = VoiceSession(config=_Config(speech=_Speech(**speech)))
    stt = _Stt(heard)
    monkeypatch.setattr(session, "get_stt_backend", lambda: stt)
    return session


def test_asleep_ignores_talk_that_is_not_for_her(monkeypatch, mic, spoken):
    session = _session(monkeypatch, ["Pásame la sal, por favor."])
    console = _Console()

    assert listen_hands_free(console, session) is None
    assert not session.awake
    assert spoken == []
    assert not any("sal" in m for m in console.messages)
    assert mic == [("wait", {})]


def test_wake_only_answers_and_then_listens_for_the_request(monkeypatch, mic, spoken):
    session = _session(monkeypatch, ["Vivian, ¿estás ahí?", "¿Qué hora es?"])

    assert listen_hands_free(_Console(), session) is None
    assert session.awake
    assert spoken == ["Aquí estoy, Jhio."]

    assert listen_hands_free(_Console(), session) == "¿Qué hora es?"
    assert mic[1] == ("record", {"startup_silence_seconds": 6.0})


def test_wake_with_request_returns_it_immediately(monkeypatch, mic, spoken):
    session = _session(monkeypatch, ["Vivian, ¿qué hora es?"])

    assert listen_hands_free(_Console(), session) == "Vivian, ¿qué hora es?"
    assert session.awake
    assert spoken == []


def test_silence_while_awake_goes_back_to_sleep(monkeypatch, mic, spoken):
    session = _session(monkeypatch, [""])
    session.awake = True
    session.sleep_announced = True

    assert listen_hands_free(_Console(), session) is None
    assert not session.awake
    assert not session.sleep_announced


def test_ctrl_c_while_waiting_exits(monkeypatch, spoken):
    session = _session(monkeypatch, [])

    def interrupted(**kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(voice_io, "wait_for_utterance", interrupted)

    assert listen_hands_free(_Console(), session) is VOICE_EXIT


def test_read_voice_input_uses_hands_free_only_with_wake_words(
    monkeypatch, mic, spoken
):
    session = _session(monkeypatch, ["Vivian, ¿qué hora es?"])
    assert read_voice_input(_Console(), session) == "Vivian, ¿qué hora es?"

    push_to_talk = _session(monkeypatch, [], wake_words=[])
    monkeypatch.setattr("builtins.input", lambda prompt: "texto escrito")
    assert read_voice_input(_Console(), push_to_talk) == "texto escrito"


# -- wait_for_utterance -----------------------------------------------------


def _block(level: int) -> bytes:
    return struct.pack("<1024h", *([level] * 1024))


class _FakeStream:
    def __init__(self, blocks: list[bytes]) -> None:
        self.blocks = list(blocks)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n):
        return self.blocks.pop(0), False


def test_wait_for_utterance_skips_quiet_and_keeps_a_pre_roll(monkeypatch):
    quiet, loud = _block(0), _block(3000)
    # 20 quiet blocks (~1.3 s), 5 loud, then silence until the end is detected.
    blocks = [quiet] * 20 + [loud] * 5 + [quiet] * 40
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(RawInputStream=lambda **kw: _FakeStream(blocks)),
    )

    audio = voice_io.wait_for_utterance(
        silence_seconds=0.5, pre_roll_seconds=0.25, max_seconds=8.0
    )

    with wave.open(io.BytesIO(audio)) as wav:
        recorded = wav.getnframes() // 1024
    pre_roll, silence_tail = 3, 7  # int(0.25*15.6), int(0.5*15.6)
    assert recorded == pre_roll + 5 + silence_tail


# -- config -----------------------------------------------------------------


def test_config_toml_loads_wake_settings(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        "[speech]\n"
        'wake_words = ["Vivian", "Bibian"]\n'
        'wake_replies = ["Aquí estoy."]\n'
        "wake_followup_seconds = 5\n",
        encoding="utf-8",
    )

    speech = load_config(path).speech

    assert speech.wake_words == ["Vivian", "Bibian"]
    assert speech.wake_replies == ["Aquí estoy."]
    assert speech.wake_followup_seconds == 5
