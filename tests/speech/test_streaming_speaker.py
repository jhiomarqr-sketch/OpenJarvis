"""Speaking a reply while it is still being generated."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import pytest

from openjarvis.cli._voice_chat import StreamingSpeaker, VoiceSession
from openjarvis.speech.tts import TTSResult


@dataclass
class _Speech:
    tts_backend: str = "kokoro"
    voice_id: str = "ef_dora"
    voice_speed: float = 1.0
    pronunciations: dict = field(default_factory=lambda: {"Jhio": "Yio"})


@dataclass
class _Config:
    speech: _Speech


class _Console:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def print(self, message) -> None:
        self.messages.append(str(message))


class _Backend:
    backend_id = "kokoro"

    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.spoken: list[str] = []

    def synthesize(self, text, **kwargs):
        self.spoken.append(text)
        if text == self.fail_on:
            raise RuntimeError("synthesis failed")
        return TTSResult(audio=text.encode(), sample_rate=24000, format="wav")


def _speaker(monkeypatch, backend, played=None):
    session = VoiceSession(config=_Config(speech=_Speech()))
    monkeypatch.setattr(session, "get_tts_backend", lambda: backend)
    sink = played if played is not None else []
    monkeypatch.setattr(
        "openjarvis.speech.voice_io.play_wav",
        lambda audio, **kwargs: sink.append(audio.decode()),
    )
    console = _Console()
    return StreamingSpeaker(console, session), console, sink


def test_first_sentence_is_spoken_before_the_reply_ends(monkeypatch):
    first_played = threading.Event()
    backend = _Backend()
    session = VoiceSession(config=_Config(speech=_Speech()))
    monkeypatch.setattr(session, "get_tts_backend", lambda: backend)

    def play(audio, **kwargs):
        first_played.set()

    monkeypatch.setattr("openjarvis.speech.voice_io.play_wav", play)
    speaker = StreamingSpeaker(_Console(), session)

    speaker.feed("¡Vaya, por fin aparece, Jhio!")
    # Still "generating": nothing more has been fed, yet playback started.
    assert first_played.wait(2)
    speaker.feed("Empezaba a aburrirme.")
    speaker.finish()

    assert backend.spoken[0] == "¡Vaya, por fin aparece, Yio!"


def test_later_sentences_are_grouped_and_played_in_order(monkeypatch):
    backend = _Backend()
    speaker, _, played = _speaker(monkeypatch, backend)

    for sentence in [
        "¡Hola, Jhio!",
        "Hoy tiene clase a las ocho.",
        "Le recomiendo dormir temprano.",
        "Yo le aviso con tiempo, como siempre.",
        "¿Algo más?",
    ]:
        speaker.feed(sentence)
    speaker.finish()

    # The first chunk is short so speech starts quickly; later sentences are
    # merged until they pass the follow-up minimum (fewer audible seams).
    assert played == [
        "¡Hola, Yio! Hoy tiene clase a las ocho.",
        "Le recomiendo dormir temprano. Yo le aviso con tiempo, como siempre. "
        "¿Algo más?",
    ]
    assert played == backend.spoken


def test_markdown_and_emoji_are_not_spoken(monkeypatch):
    backend = _Backend()
    speaker, _, played = _speaker(monkeypatch, backend)

    speaker.feed("**Listo**, Jhio 😊")
    speaker.feed("- Primer punto")
    speaker.finish()

    assert played == ["Listo, Yio. Primer punto."]


def test_finish_without_text_does_nothing(monkeypatch):
    backend = _Backend()
    speaker, _, played = _speaker(monkeypatch, backend)

    speaker.feed("😊")
    speaker.finish()

    assert played == [] and backend.spoken == []


def test_synthesis_failure_stops_speaking_and_reports(monkeypatch):
    second = (
        "Segunda parte que falla al sintetizarse por completo, "
        "una frase bastante larga para formar su propio trozo."
    )
    backend = _Backend(fail_on=second)
    speaker, console, played = _speaker(monkeypatch, backend)

    speaker.feed("Primera parte, bien dicha.")
    speaker.feed(second)
    speaker.feed(
        "Tercera parte que ya nunca debería pedirse a la voz, "
        "aunque también sea lo bastante larga."
    )
    speaker.finish()

    assert played == ["Primera parte, bien dicha."]
    assert backend.spoken == ["Primera parte, bien dicha.", second]
    assert any("Voice playback stopped" in m for m in console.messages)


def test_first_chunk_failure_falls_back_to_next_backend(monkeypatch):
    broken = _Backend(fail_on="Hola, Yio. ¿Qué tal su día?")
    working = _Backend()
    session = VoiceSession(config=_Config(speech=_Speech()))
    backends = [broken, working]
    monkeypatch.setattr(session, "get_tts_backend", lambda: backends[0])
    monkeypatch.setattr(session, "discard_tts_backend", lambda: backends.pop(0))
    played: list[str] = []
    monkeypatch.setattr(
        "openjarvis.speech.voice_io.play_wav",
        lambda audio, **kwargs: played.append(audio.decode()),
    )
    speaker = StreamingSpeaker(_Console(), session)

    speaker.feed("Hola, Jhio. ¿Qué tal su día?")
    speaker.finish()

    assert played == ["Hola, Yio. ¿Qué tal su día?"]


def test_playback_failure_cancels_remaining_speech(monkeypatch):
    backend = _Backend()
    session = VoiceSession(config=_Config(speech=_Speech()))
    monkeypatch.setattr(session, "get_tts_backend", lambda: backend)

    def broken_device(audio, **kwargs):
        raise RuntimeError("device failed")

    monkeypatch.setattr("openjarvis.speech.voice_io.play_wav", broken_device)
    console = _Console()
    speaker = StreamingSpeaker(console, session)

    speaker.feed("Primera frase lo bastante larga.")
    speaker.finish()
    speaker.feed("Esto ya no debe sonar nunca porque el altavoz falló.")
    speaker.finish()

    assert any("Voice playback failed" in m for m in console.messages)
    assert backend.spoken == ["Primera frase lo bastante larga."]


def test_cancel_stops_threads_promptly(monkeypatch):
    release = threading.Event()
    backend = _Backend()
    session = VoiceSession(config=_Config(speech=_Speech()))
    monkeypatch.setattr(session, "get_tts_backend", lambda: backend)
    monkeypatch.setattr(
        "openjarvis.speech.voice_io.play_wav",
        lambda audio, **kwargs: release.wait(2),
    )
    speaker = StreamingSpeaker(_Console(), session)
    speaker.feed("Una frase que se está reproduciendo ahora mismo.")

    speaker.cancel()
    release.set()

    for thread in speaker._threads:
        thread.join(timeout=2)
        assert not thread.is_alive()


@pytest.mark.parametrize("text", ["", "   "])
def test_blank_feed_is_ignored(monkeypatch, text):
    backend = _Backend()
    speaker, _, played = _speaker(monkeypatch, backend)

    speaker.feed(text)
    speaker.finish()

    assert played == []
