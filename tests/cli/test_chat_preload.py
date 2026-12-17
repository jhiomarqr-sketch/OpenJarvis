"""``jarvis chat`` loads a local model in the background at startup."""

from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from openjarvis.cli.chat_cmd import _preload_model, chat
from openjarvis.core.config import JarvisConfig
from openjarvis.core.types import Role


def _join_preload() -> None:
    for thread in threading.enumerate():
        if thread.name == "model-preload":
            thread.join(timeout=2)


def test_preload_requests_one_token_with_session_options():
    engine = MagicMock()

    _preload_model(engine, "vivian-4b", {"num_ctx": 8192})
    _join_preload()

    engine.generate.assert_called_once()
    (messages,), kwargs = engine.generate.call_args
    assert messages[0].role == Role.USER
    assert kwargs == {"model": "vivian-4b", "max_tokens": 1, "num_ctx": 8192}


def test_preload_failure_is_not_raised():
    engine = MagicMock()
    engine.generate.side_effect = RuntimeError("ollama is down")

    _preload_model(engine, "vivian-4b", {})
    _join_preload()

    engine.generate.assert_called_once()


@pytest.mark.parametrize(("engine_name", "preloads"), [("ollama", 1), ("mock", 0)])
def test_chat_preloads_only_local_ollama(engine_name, preloads):
    engine = MagicMock()
    engine.engine_id = engine_name
    config = JarvisConfig()
    config.intelligence.default_model = "test-model"
    config.agent.default_agent = "none"

    with (
        patch("openjarvis.cli.chat_cmd.load_config", return_value=config),
        patch("openjarvis.engine.get_engine", return_value=(engine_name, engine)),
        patch("openjarvis.intelligence.register_builtin_models"),
        patch("openjarvis.cli.chat_cmd._preload_model") as preload,
    ):
        result = CliRunner().invoke(
            chat, ["--model", "test-model", "--skip-runtime-panel"], input="/quit\n"
        )

    assert result.exit_code == 0, result.output
    assert preload.call_count == preloads
