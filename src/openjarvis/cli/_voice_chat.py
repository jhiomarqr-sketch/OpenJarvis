"""Voice input/output helpers for the interactive chat session."""

from __future__ import annotations

import logging
import queue
import random
import re
import threading
import unicodedata
from typing import Any, Optional

from rich.markup import escape

logger = logging.getLogger(__name__)

VOICE_EXIT = object()

# Replies are spoken sentence by sentence so playback can start after the
# first chunk is synthesized instead of after the whole reply. Fragments
# shorter than this are merged into the next one ("Sim, senhor." alone would
# add a pause for little gain).
_SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+")
_MIN_SPEECH_CHUNK_CHARS = 20
# Later chunks are synthesized while the previous one plays, so they can be
# longer without delaying playback. Longer chunks mean fewer audible seams
# between separately synthesized pieces, which makes speech sound more fluid.
_MIN_FOLLOWUP_CHUNK_CHARS = 80

# Markdown and decoration that a TTS engine would read aloud or stumble on.
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MD_CODE_FENCE = re.compile(r"```[^\n]*\n?")
_MD_LINE_PREFIX = re.compile(r"^\s*(?:#{1,6}\s+|>\s*|[-*+•]\s+|\d+[.)]\s+)")
_MD_EMPHASIS = re.compile(r"(\*{1,3}|_{2,3}|~~|`)")
_SPOKEN_PUNCTUATION_END = tuple(".!?…:;,")

# Only local backends are warmed up with a real synthesis: for API backends
# it would be a billed request the user never asked for.
_LOCAL_TTS_BACKENDS = frozenset({"kokoro"})

# Backend selection is shared with the API server and lives in
# openjarvis.speech._tts_discovery. Importing that at module level would pull
# the whole speech stack -- numpy included -- into every `jarvis` invocation,
# which tests/cli/test_cli.py guards against, so these aliases resolve lazily.
_LAZY_TTS_NAMES = {
    "_TTS_BACKEND_ORDER": "TTS_BACKEND_ORDER",
    "_BACKEND_DEFAULT_VOICE": "BACKEND_DEFAULT_VOICE",
}


def __getattr__(name: str) -> Any:
    target = _LAZY_TTS_NAMES.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from openjarvis.speech import _tts_discovery

    return getattr(_tts_discovery, target)


def _terminal_safe_text(value: object) -> str:
    """Remove terminal controls and escape Rich markup from dynamic text."""
    printable = "".join(
        char for char in str(value) if char in ("\n", "\t") or char.isprintable()
    )
    return escape(printable)


class VoiceSession:
    """Cache healthy speech backends for one interactive chat session."""

    def __init__(self, config: object | None = None) -> None:
        self._config = config
        self._stt_resolved = False
        self._stt_backend: Any = None
        self._tts_backend: Any = None
        self._tts_attempted: set[str] = set()
        self._voice_prefs: tuple[str, str, float] | None = None
        self._voice_warned: set[str] = set()
        # Held while a backend is resolved or warmed up, so a turn that starts
        # mid warm-up waits for the loaded model instead of loading a second copy.
        self._stt_lock = threading.RLock()
        self._tts_lock = threading.RLock()
        self._synthesis_lock = threading.Lock()
        # Hands-free state: awake = listening for requests without the
        # wake word; asleep = waiting for the wake word.
        self.awake = False
        self.sleep_announced = False

    def _synthesize(
        self,
        backend: Any,
        text: str,
        synth_kwargs: dict[str, Any],
        *,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        """Serialize generation across replies and cancel work waiting for a slot."""
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Speech synthesis cancelled")
            if self._synthesis_lock.acquire(timeout=0.05):
                break
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Speech synthesis cancelled")
            return backend.synthesize(text, **synth_kwargs)
        finally:
            self._synthesis_lock.release()

    def warm_up(self) -> None:
        """Load the STT and TTS models in a background thread.

        Both load lazily on first use, which on CPU adds tens of seconds to
        the first voice turn. Failures are only logged here; the real call
        reports them to the user.
        """
        # STT and TTS load in parallel: each is mostly library imports and
        # model reads, and the TTS stack alone takes several seconds on CPU.
        for target, name in (
            (self._warm_up_stt, "voice-warmup-stt"),
            (self._warm_up_tts, "voice-warmup-tts"),
        ):
            threading.Thread(target=target, name=name, daemon=True).start()

    def _warm_up(self) -> None:
        self._warm_up_stt()
        self._warm_up_tts()

    def _warm_up_stt(self) -> None:
        with self._stt_lock:
            try:
                ensure_model = getattr(self.get_stt_backend(), "_ensure_model", None)
                if callable(ensure_model):
                    ensure_model()
            except Exception:
                logger.debug("STT warm-up failed", exc_info=True)

    def _warm_up_tts(self) -> None:
        with self._tts_lock:
            try:
                backend = self.get_tts_backend()
                if getattr(backend, "backend_id", "") in _LOCAL_TTS_BACKENDS:
                    # A short synthesis also loads the language pipeline and
                    # voice tensor, not just the shared model.
                    self._synthesize(backend, "Ok.", self.synth_kwargs_for(backend))
            except Exception:
                logger.debug("TTS warm-up failed", exc_info=True)

    def get_stt_backend(self) -> Any:
        """Resolve and health-check STT once, then reuse the loaded backend."""
        with self._stt_lock:
            if not self._stt_resolved:
                from openjarvis.core.config import load_config
                from openjarvis.speech._discovery import get_speech_backend

                config = self._config if self._config is not None else load_config()
                self._stt_backend = get_speech_backend(config)
                self._stt_resolved = True
            return self._stt_backend

    def get_stt_language(self) -> Optional[str]:
        """Return the configured ``speech.language``, or None to auto-detect."""
        from openjarvis.core.config import load_config

        config = self._config if self._config is not None else load_config()
        return (getattr(config.speech, "language", "") or "").strip() or None

    def _speech_config(self) -> Any:
        from openjarvis.core.config import load_config

        config = self._config if self._config is not None else load_config()
        return getattr(config, "speech", None)

    def get_stt_hotwords(self) -> Optional[str]:
        """Return the configured ``speech.hotwords`` hint, or None."""
        hotwords = getattr(self._speech_config(), "hotwords", "")
        if isinstance(hotwords, (list, tuple)):
            hotwords = ", ".join(str(word) for word in hotwords)
        if not isinstance(hotwords, str):
            return None
        return hotwords.strip() or None

    def get_wake_words(self) -> list[str]:
        """Return the configured ``speech.wake_words`` (empty = push-to-talk)."""
        words = getattr(self._speech_config(), "wake_words", None) or []
        if isinstance(words, str):
            words = words.split(",")
        return [str(word).strip() for word in words if str(word).strip()]

    def get_wake_replies(self) -> list[str]:
        """Return the configured ``speech.wake_replies``."""
        replies = getattr(self._speech_config(), "wake_replies", None) or []
        if isinstance(replies, str):
            replies = [replies]
        return [str(reply).strip() for reply in replies if str(reply).strip()]

    def get_wake_followup_seconds(self) -> float:
        """Seconds to keep listening for a request after waking or replying."""
        value = getattr(self._speech_config(), "wake_followup_seconds", 8.0)
        try:
            return max(1.0, float(value))
        except (TypeError, ValueError):
            return 8.0

    def get_pronunciations(self) -> dict[str, str]:
        """Return the configured ``speech.pronunciations`` map (spoken only)."""
        mapping = getattr(self._speech_config(), "pronunciations", None)
        if not isinstance(mapping, dict):
            return {}
        return {
            str(word).strip(): str(spoken)
            for word, spoken in mapping.items()
            if str(word).strip()
        }

    def get_tts_backend(self) -> Any:
        """Return a cached healthy TTS backend, falling through once per key."""
        with self._tts_lock:
            if self._tts_backend is not None:
                return self._tts_backend

            from openjarvis.speech._tts_discovery import get_tts_backend

            preferred, _, _ = self.get_voice_preferences()
            self._tts_backend = get_tts_backend(
                preferred, attempted=self._tts_attempted
            )
            return self._tts_backend

    def synth_kwargs_for(self, backend: Any, console: Any = None) -> dict[str, Any]:
        """Keyword arguments for ``backend.synthesize`` from the voice config."""
        voice_id, speed = self.voice_for_backend(backend, console)
        synth_kwargs: dict[str, Any] = {"output_format": "wav", "speed": speed}
        if voice_id:
            synth_kwargs["voice_id"] = voice_id
        return synth_kwargs

    def get_voice_preferences(self) -> tuple[str, str, float]:
        """Resolve configured (tts_backend, voice_id, speed), cached per session."""
        if self._voice_prefs is None:
            from openjarvis.core.config import load_config
            from openjarvis.speech._tts_discovery import voice_preferences

            config = self._config if self._config is not None else load_config()
            self._voice_prefs = voice_preferences(config)
        return self._voice_prefs

    def voice_for_backend(self, backend: Any, console: Any = None) -> tuple[str, float]:
        """Return the voice ID valid for ``backend``, plus the configured speed.

        Voice IDs are not portable across backends, so the configured
        ``speech.voice_id`` is honored only when ``backend`` is the configured
        ``speech.tts_backend``. Otherwise the fallback backend's own default is
        used and the substitution is reported once per session.
        """
        want_backend, voice_id, speed = self.get_voice_preferences()
        active = getattr(backend, "backend_id", "") or ""
        if active == want_backend:
            return voice_id, speed

        from openjarvis.speech._tts_discovery import default_voice_for

        substitute = default_voice_for(active)
        if console is not None and active not in self._voice_warned:
            self._voice_warned.add(active)
            console.print(
                f"[dim yellow]Voice: {want_backend!r} unavailable — using "
                f"{active!r} with its default voice "
                f"({substitute or 'backend default'}).[/dim yellow]"
            )
        return substitute, speed

    def discard_tts_backend(self) -> None:
        """Forget a backend that failed synthesis and allow the next fallback."""
        self._tts_backend = None


def read_voice_input(console: Any, session: VoiceSession) -> Optional[str] | object:
    """Accept a typed command/message, or record after an empty submission.

    With ``speech.wake_words`` configured, listens hands-free instead (see
    :func:`listen_hands_free`).
    """
    if session.get_wake_words():
        return listen_hands_free(console, session)
    try:
        typed = input("You> [type, or press Enter to speak] ")
    except (EOFError, KeyboardInterrupt):
        return VOICE_EXIT
    typed = typed.strip()
    return typed if typed else record_voice(console, session)


def record_voice(
    console: Any,
    session: VoiceSession | None = None,
) -> Optional[str] | object:
    """Record from mic, transcribe, and return text or a loop sentinel."""
    from openjarvis.speech.voice_io import record_until_silence

    active_session = session or VoiceSession()
    backend = active_session.get_stt_backend()
    if backend is None:
        console.print(
            "[red]No speech-to-text backend available. "
            "Install the voice dependencies with: "
            "pip install 'OpenJarvis[speech]', or configure a healthy "
            "OpenAI/Deepgram backend.[/red]"
        )
        return VOICE_EXIT

    console.print("[dim cyan]Listening… (speak now, stops on silence)[/dim cyan]")
    try:
        audio_bytes = record_until_silence()
    except KeyboardInterrupt:
        return VOICE_EXIT
    except Exception as exc:
        # PortAudio failures are regular Exceptions (and can surface as
        # OSError), so report them without letting terminal control sequences
        # through. SystemExit deliberately continues to propagate, while
        # Ctrl-C maps to the chat loop's graceful-exit sentinel above.
        console.print(f"[red]Mic error: {_terminal_safe_text(exc)}[/red]")
        return VOICE_EXIT

    console.print("[dim]Transcribing…[/dim]")
    try:
        text = _transcribe(backend, audio_bytes, active_session)
        if text:
            console.print(f"[bold]You (voice):[/bold] {_terminal_safe_text(text)}")
            return text
        console.print("[dim]Nothing heard — try again.[/dim]")
        return None
    except Exception as exc:
        console.print(f"[red]Transcription error: {_terminal_safe_text(exc)}[/red]")
        return None


def _transcribe(backend: Any, audio_bytes: bytes, session: VoiceSession) -> str:
    """Transcribe with the session's language and vocabulary hints."""
    transcribe_kwargs: dict[str, Any] = {
        "format": "wav",
        "language": session.get_stt_language(),
    }
    hotwords = session.get_stt_hotwords()
    if hotwords and getattr(backend, "supports_hotwords", False):
        transcribe_kwargs["hotwords"] = hotwords
    result = backend.transcribe(audio_bytes, **transcribe_kwargs)
    return result.text.strip()


# What may surround the wake word without being a request of its own:
# greetings and "are you there / awake / listening?" checks.
_WAKE_ONLY = re.compile(
    r"^(?:(?:hola|oye|hey|ey|buenas|buenos dias|buenas tardes|buenas noches"
    r"|hello|hi)\s*)*"
    r"(?:(?:estas|sigues|esta usted|sigue usted)\s+"
    r"(?:ahi|aqui|despierta|conmigo|lista|escuchando|por ahi)"
    r"|me (?:escuchas|oyes|escucha|oye)|despierta|despiertate"
    r"|are you (?:there|awake|listening)|wake up)?\s*$"
)


def _normalize_speech(text: str) -> str:
    """Lowercase, strip accents and punctuation for matching spoken text."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    plain = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return " ".join(re.sub(r"[^\w]+", " ", plain).split())


def wake_request(text: str, wake_words: list[str]) -> Optional[str]:
    """Check a heard utterance for a wake word.

    Returns None when no wake word was said, ``""`` when the utterance only
    wakes the assistant ("Vivian, ¿estás ahí?"), or the whole utterance when it
    also carries a request ("Vivian, ¿qué hora es?").
    """
    heard = _normalize_speech(text)
    for word in sorted(
        (_normalize_speech(w) for w in wake_words), key=len, reverse=True
    ):
        if not word:
            continue
        match = re.search(rf"(?<!\w){re.escape(word)}(?!\w)", heard)
        if match is None:
            continue
        rest = f"{heard[: match.start()]} {heard[match.end() :]}".strip()
        return "" if _WAKE_ONLY.match(" ".join(rest.split())) else text.strip()
    return None


def listen_hands_free(console: Any, session: VoiceSession) -> Optional[str] | object:
    """Hands-free input: wait for a wake word, then take requests by voice.

    Asleep, every utterance is transcribed but only one containing a wake
    word gets a response. Awake (after waking or after a reply), the next
    utterance is a request; if nothing is said within
    ``speech.wake_followup_seconds`` the assistant goes back to sleep.
    Returns request text, None to loop again, or ``VOICE_EXIT`` (Ctrl-C).
    """
    from openjarvis.speech.voice_io import record_until_silence, wait_for_utterance

    backend = session.get_stt_backend()
    if backend is None:
        console.print(
            "[red]No speech-to-text backend available. "
            "Install the voice dependencies with: "
            "pip install 'OpenJarvis[speech]'.[/red]"
        )
        return VOICE_EXIT

    wake_words = session.get_wake_words()
    try:
        if session.awake:
            console.print(
                "[dim cyan]Listening… (stay quiet to end the conversation)[/dim cyan]"
            )
            audio_bytes = record_until_silence(
                startup_silence_seconds=session.get_wake_followup_seconds()
            )
        else:
            if not session.sleep_announced:
                console.print(
                    f"[dim cyan]Waiting for “{_terminal_safe_text(wake_words[0])}”… "
                    "(Ctrl+C to quit)[/dim cyan]"
                )
                session.sleep_announced = True
            audio_bytes = wait_for_utterance()
    except KeyboardInterrupt:
        return VOICE_EXIT
    except Exception as exc:
        console.print(f"[red]Mic error: {_terminal_safe_text(exc)}[/red]")
        return VOICE_EXIT

    try:
        text = _transcribe(backend, audio_bytes, session)
    except Exception as exc:
        console.print(f"[red]Transcription error: {_terminal_safe_text(exc)}[/red]")
        return None

    if session.awake:
        if not text:
            session.awake = False
            session.sleep_announced = False
            return None
        console.print(f"[bold]You (voice):[/bold] {_terminal_safe_text(text)}")
        return text

    request = wake_request(text, wake_words)
    if request is None:
        # Not addressed to the assistant; never echoed or kept.
        return None
    session.awake = True
    console.print(f"[bold]You (voice):[/bold] {_terminal_safe_text(text)}")
    if request:
        return request
    replies = session.get_wake_replies() or ["I'm here."]
    reply = random.choice(replies)
    console.print(f"[bold magenta]{_terminal_safe_text(reply)}[/bold magenta]")
    speak(reply, console, session)
    return None


def speak(text: str, console: Any, session: VoiceSession | None = None) -> None:
    """Synthesize and play text, reusing a healthy backend for the session."""
    from openjarvis.speech.voice_io import play_wav

    active_session = session or VoiceSession()

    # Resolved before the loop: a bad config value must surface as a config
    # error, not be swallowed by the per-backend fallback handler below.
    try:
        active_session.get_voice_preferences()
    except Exception as exc:
        console.print(f"[red]Invalid speech config: {_terminal_safe_text(exc)}[/red]")
        return

    spoken = _apply_pronunciations(
        _clean_for_speech(text), active_session.get_pronunciations()
    )
    chunks = _split_for_speech(spoken)
    while (backend := active_session.get_tts_backend()) is not None:
        try:
            synth_kwargs = active_session.synth_kwargs_for(backend, console)
            # Only the first chunk decides whether this backend works; once it
            # is playing, falling back would restart the reply from the top.
            first = active_session._synthesize(backend, chunks[0], synth_kwargs)
        except Exception as exc:
            console.print(
                f"[dim yellow]Voice backend "
                f"{getattr(backend, 'backend_id', '?')!r} failed: "
                f"{_terminal_safe_text(exc)}[/dim yellow]"
            )
            active_session.discard_tts_backend()
            continue
        _play_pipelined(
            backend, first, chunks[1:], synth_kwargs, console, play_wav, active_session
        )
        return

    console.print(
        "[dim yellow]No TTS backend available — install kokoro: "
        "pip install kokoro[/dim yellow]"
    )


def _clean_for_speech(text: str) -> str:
    """Turn a Markdown chat reply into plain text a TTS engine reads fluently.

    Removes emphasis markers, code fences, heading/list/quote prefixes and
    emoji, keeps link text, and ends each line with punctuation so lines become
    natural sentence pauses instead of run-on speech.
    """
    text = _MD_LINK.sub(r"\1", text or "")
    text = _MD_CODE_FENCE.sub("", text)
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = _MD_LINE_PREFIX.sub("", raw_line)
        line = _MD_EMPHASIS.sub("", line)
        line = "".join(
            ch
            for ch in line
            if unicodedata.category(ch) not in ("So", "Cs", "Co")
            and not 0xFE00 <= ord(ch) <= 0xFE0F  # emoji variation selectors
            and ch != "‍"  # zero-width joiner inside emoji sequences
        )
        line = " ".join(line.split())
        if not line:
            continue
        if not line.endswith(_SPOKEN_PUNCTUATION_END):
            line += "."
        lines.append(line)
    return " ".join(lines)


def _apply_pronunciations(text: str, pronunciations: dict[str, str]) -> str:
    """Replace whole words with how they should sound, for the TTS engine only.

    Matching is case-insensitive and longer entries win, so "Jhiomar" is not
    clipped by a shorter "Jhio" entry.
    """
    if not pronunciations or not text:
        return text
    by_lower = {word.lower(): spoken for word, spoken in pronunciations.items()}
    alternatives = sorted(by_lower, key=len, reverse=True)
    pattern = re.compile(
        r"(?<!\w)(" + "|".join(re.escape(word) for word in alternatives) + r")(?!\w)",
        re.IGNORECASE,
    )
    return pattern.sub(lambda match: by_lower[match.group(0).lower()], text)


def _split_for_speech(text: str) -> list[str]:
    """Split a reply into chunks for incremental playback.

    The first chunk stays short so speech starts quickly; later chunks are
    synthesized during playback, so they are merged up to a longer minimum to
    reduce the pauses between separately synthesized pieces.
    """
    chunks: list[str] = []
    pending = ""
    for sentence in _SENTENCE_BREAK.split(text.strip()):
        pending = f"{pending} {sentence}".strip()
        minimum = _MIN_FOLLOWUP_CHUNK_CHARS if chunks else _MIN_SPEECH_CHUNK_CHARS
        if len(pending) >= minimum:
            chunks.append(pending)
            pending = ""
    if pending:
        if len(chunks) > 1 and len(pending) < _MIN_FOLLOWUP_CHUNK_CHARS:
            # A short tail would be one more seam; append it to the last
            # follow-up chunk (never to the first, which must stay short).
            chunks[-1] = f"{chunks[-1]} {pending}"
        else:
            chunks.append(pending)
    return chunks or [text]


def _play_pipelined(
    backend: Any,
    first: Any,
    rest: list[str],
    synth_kwargs: dict[str, Any],
    console: Any,
    play_wav: Any,
    session: VoiceSession,
) -> None:
    """Play ``first`` while prefetching at most one subsequent chunk.

    Cancellation prevents further synthesis. An already-running synchronous
    backend call may finish, so joining it on interruption is time-bounded.
    """
    results: queue.Queue[Any] = queue.Queue(maxsize=1)
    stop = threading.Event()
    finished = threading.Event()
    slots = threading.Semaphore(1)

    def synthesize_rest() -> None:
        try:
            for chunk in rest:
                while not stop.is_set():
                    if slots.acquire(timeout=0.05):
                        break
                else:
                    return
                if stop.is_set():
                    return
                try:
                    result = session._synthesize(
                        backend, chunk, synth_kwargs, cancel_event=stop
                    )
                except Exception as exc:
                    if not stop.is_set():
                        results.put(exc)
                    return
                if stop.is_set():
                    return
                # A slot is released only when the player consumes a result.
                results.put(result)
        finally:
            finished.set()

    producer = None
    if rest:
        producer = threading.Thread(
            target=synthesize_rest, name="voice-tts", daemon=True
        )
        producer.start()

    try:
        result = first
        for remaining in range(len(rest), -1, -1):
            if isinstance(result, Exception):
                console.print(
                    f"[dim yellow]Voice playback stopped: "
                    f"{_terminal_safe_text(result)}[/dim yellow]"
                )
                return
            if result.audio:
                play_wav(result.audio, sample_rate=result.sample_rate)
            if remaining:
                while True:
                    try:
                        result = results.get(timeout=0.05)
                    except queue.Empty:
                        if finished.is_set() and results.empty():
                            raise RuntimeError(
                                "Speech synthesis ended before the next audio chunk"
                            ) from None
                    else:
                        slots.release()
                        break
    except Exception as exc:
        console.print(
            "[dim yellow]Voice playback failed: "
            f"{_terminal_safe_text(exc)}[/dim yellow]"
        )
    finally:
        stop.set()
        slots.release()
        if producer is not None:
            producer.join(timeout=0.25)


class StreamingSpeaker:
    """Speak a reply while it is still being generated.

    ``feed`` takes reply text as it arrives (finished sentences); it is
    cleaned, pronunciation-fixed and grouped into chunks with the same size
    rules as :func:`speak`. A synthesis thread turns chunks into audio while a
    playback thread plays the previous one, so speech starts after the first
    sentence instead of after the whole reply. ``finish`` waits until
    everything has been spoken; call it before recording the next utterance
    so the microphone does not pick up the reply.
    """

    _STOP = object()

    def __init__(self, console: Any, session: VoiceSession) -> None:
        self._console = console
        self._session = session
        self._pronunciations = session.get_pronunciations()
        self._buffer = ""
        self._chunks_sent = 0
        self._text_q: queue.Queue[Any] = queue.Queue()
        # At most one synthesized chunk waits for the player.
        self._audio_q: queue.Queue[Any] = queue.Queue(maxsize=1)
        # _stop aborts immediately (cancel, broken audio device); _failed only
        # stops synthesizing more text after a synthesis error.
        self._stop = threading.Event()
        self._failed = threading.Event()
        self._threads: list[threading.Thread] = []

    def feed(self, text: str) -> None:
        spoken = _apply_pronunciations(_clean_for_speech(text), self._pronunciations)
        if not spoken or self._stop.is_set() or self._failed.is_set():
            return
        self._buffer = f"{self._buffer} {spoken}".strip()
        minimum = (
            _MIN_FOLLOWUP_CHUNK_CHARS if self._chunks_sent else _MIN_SPEECH_CHUNK_CHARS
        )
        if len(self._buffer) >= minimum:
            self._send(self._buffer)
            self._buffer = ""

    def finish(self) -> None:
        """Speak any buffered text and block until playback is done."""
        if self._buffer:
            self._send(self._buffer)
            self._buffer = ""
        if not self._threads:
            return
        self._text_q.put(self._STOP)
        try:
            for thread in self._threads:
                while thread.is_alive():
                    thread.join(timeout=0.1)
        except KeyboardInterrupt:
            self.cancel()
            raise

    def cancel(self) -> None:
        """Stop speaking as soon as possible (e.g. on Ctrl-C or an error)."""
        self._stop.set()
        self._text_q.put(self._STOP)
        for thread in self._threads:
            thread.join(timeout=0.25)

    def _send(self, chunk: str) -> None:
        if not self._threads:
            self._start()
        self._chunks_sent += 1
        self._text_q.put(chunk)

    def _start(self) -> None:
        self._threads = [
            threading.Thread(
                target=self._synthesize_loop, name="voice-tts", daemon=True
            ),
            threading.Thread(target=self._play_loop, name="voice-play", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def _report(self, message: str, exc: BaseException) -> None:
        self._console.print(
            f"[dim yellow]{message}: {_terminal_safe_text(exc)}[/dim yellow]"
        )

    def _first_synthesis(self, chunk: str) -> tuple[Any, dict[str, Any], Any]:
        """Synthesize the first chunk, falling back across TTS backends."""
        try:
            self._session.get_voice_preferences()
        except Exception as exc:
            self._report("Invalid speech config", exc)
            return None, {}, None
        while (backend := self._session.get_tts_backend()) is not None:
            try:
                synth_kwargs = self._session.synth_kwargs_for(backend, self._console)
                result = self._session._synthesize(
                    backend, chunk, synth_kwargs, cancel_event=self._stop
                )
                return backend, synth_kwargs, result
            except Exception as exc:
                if self._stop.is_set():
                    return None, {}, None
                self._report(
                    f"Voice backend {getattr(backend, 'backend_id', '?')!r} failed",
                    exc,
                )
                self._session.discard_tts_backend()
        self._console.print(
            "[dim yellow]No TTS backend available — install kokoro: "
            "pip install kokoro[/dim yellow]"
        )
        return None, {}, None

    def _put_audio(self, item: Any) -> bool:
        while not self._stop.is_set():
            try:
                self._audio_q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _synthesize_loop(self) -> None:
        backend: Any = None
        synth_kwargs: dict[str, Any] = {}
        try:
            while not self._stop.is_set():
                chunk = self._text_q.get()
                if chunk is self._STOP:
                    return
                if backend is None:
                    backend, synth_kwargs, result = self._first_synthesis(chunk)
                    if backend is None:
                        self._failed.set()
                        return
                else:
                    try:
                        result = self._session._synthesize(
                            backend, chunk, synth_kwargs, cancel_event=self._stop
                        )
                    except Exception as exc:
                        # Audio already synthesized still plays; nothing
                        # after the failed chunk is synthesized.
                        if not self._stop.is_set():
                            self._report("Voice playback stopped", exc)
                        self._failed.set()
                        return
                if not self._put_audio(result):
                    return
        finally:
            self._put_audio(self._STOP)

    def _play_loop(self) -> None:
        from openjarvis.speech.voice_io import play_wav

        while True:
            try:
                result = self._audio_q.get(timeout=0.05)
            except queue.Empty:
                if self._stop.is_set():
                    return
                continue
            if result is self._STOP or self._stop.is_set():
                return
            try:
                if result.audio:
                    play_wav(result.audio, sample_rate=result.sample_rate)
            except Exception as exc:
                self._report("Voice playback failed", exc)
                self._stop.set()
                return


__all__ = [
    "VOICE_EXIT",
    "StreamingSpeaker",
    "VoiceSession",
    "read_voice_input",
    "record_voice",
    "speak",
]
