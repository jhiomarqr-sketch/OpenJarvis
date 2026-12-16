"""Spoken-only pronunciation fixes and STT vocabulary hints for voice chat."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

from openjarvis.cli._voice_chat import (
    VoiceSession,
    _apply_pronunciations,
    record_voice,
    speak,
)
from openjarvis.core.config import load_config
from openjarvis.speech.tts import TTSResult


@dataclass
class _Speech:
    tts_backend: str = "kokoro"
    voice_id: str = "ef_dora"
    voice_speed: float = 1.0
    language: str = "es"
    hotwords: str = ""
    pronunciations: dict = field(default_factory=dict)


@dataclass
class _Config:
    speech: _Speech


class _Console:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def print(self, message) -> None:
        self.messages.append(str(message))


class _TtsBackend:
    backend_id = "kokoro"

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def synthesize(self, text, **kwargs):
        self.spoken.append(text)
        return TTSResult(audio=text.encode(), sample_rate=24000, format="wav")


class _SttBackend:
    def __init__(self, supports_hotwords: bool) -> None:
        self.supports_hotwords = supports_hotwords
        self.calls: list[dict] = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text="Hola, Vivian")


NAMES = {"Jhio": "Yio", "Jhiomar": "Yiomar"}


def test_pronunciations_replace_whole_words_case_insensitively():
    text = "Hola, Jhio. Felicidades, mi estimado JHIOMAR. Jhiolandia no cambia."

    assert _apply_pronunciations(text, NAMES) == (
        "Hola, Yio. Felicidades, mi estimado Yiomar. Jhiolandia no cambia."
    )


def test_pronunciations_prefer_the_longest_entry():
    assert _apply_pronunciations("Jhiomar y Jhio", NAMES) == "Yiomar y Yio"


def test_pronunciations_without_entries_leave_text_unchanged():
    assert _apply_pronunciations("Hola, Jhio.", {}) == "Hola, Jhio."


def test_speak_uses_configured_pronunciations(monkeypatch):
    session = VoiceSession(config=_Config(speech=_Speech(pronunciations=NAMES)))
    backend = _TtsBackend()
    monkeypatch.setattr(session, "get_tts_backend", lambda: backend)
    monkeypatch.setattr(
        "openjarvis.speech.voice_io.play_wav", lambda audio, **kwargs: None
    )

    speak("¡Por fin aparece, **Jhio**!", _Console(), session)

    assert backend.spoken == ["¡Por fin aparece, Yio!"]


def _record(monkeypatch, speech: _Speech, stt: _SttBackend):
    session = VoiceSession(config=_Config(speech=speech))
    monkeypatch.setattr(session, "get_stt_backend", lambda: stt)
    monkeypatch.setattr(
        "openjarvis.speech.voice_io.record_until_silence", lambda: b"audio"
    )
    return record_voice(_Console(), session)


def test_record_voice_passes_hotwords_to_backends_that_support_them(monkeypatch):
    stt = _SttBackend(supports_hotwords=True)

    text = _record(monkeypatch, _Speech(hotwords=" Jhio, Jhiomar "), stt)

    assert text == "Hola, Vivian"
    assert stt.calls == [
        {"format": "wav", "language": "es", "hotwords": "Jhio, Jhiomar"}
    ]


def test_record_voice_skips_hotwords_for_other_backends(monkeypatch):
    stt = _SttBackend(supports_hotwords=False)

    _record(monkeypatch, _Speech(hotwords="Jhio"), stt)

    assert stt.calls == [{"format": "wav", "language": "es"}]


def test_record_voice_without_hotwords_sends_none(monkeypatch):
    stt = _SttBackend(supports_hotwords=True)

    _record(monkeypatch, _Speech(), stt)

    assert stt.calls == [{"format": "wav", "language": "es"}]


def test_config_toml_loads_hotwords_and_pronunciations(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        '[speech]\nhotwords = ["Jhio", "Jhiomar"]\n\n'
        '[speech.pronunciations]\n"Jhiomar" = "Yiomar"\n',
        encoding="utf-8",
    )

    speech = load_config(path).speech

    assert speech.hotwords == "Jhio,Jhiomar"
    assert speech.pronunciations == {"Jhiomar": "Yiomar"}
