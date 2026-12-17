"""Speech models warm up in parallel so the first voice turn waits less."""

from __future__ import annotations

import threading

from openjarvis.cli._voice_chat import VoiceSession


def test_warm_up_loads_stt_and_tts_concurrently(monkeypatch):
    session = VoiceSession(config=object())
    both_running = threading.Barrier(2, timeout=2)
    finished: list[str] = []

    def stt():
        both_running.wait()  # would time out if TTS only started after STT
        finished.append("stt")

    def tts():
        both_running.wait()
        finished.append("tts")

    monkeypatch.setattr(session, "_warm_up_stt", stt)
    monkeypatch.setattr(session, "_warm_up_tts", tts)

    session.warm_up()
    for thread in threading.enumerate():
        if thread.name.startswith("voice-warmup"):
            thread.join(timeout=3)

    assert sorted(finished) == ["stt", "tts"]
