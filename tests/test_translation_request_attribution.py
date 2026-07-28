from __future__ import annotations

import logging
import multiprocessing
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.translate_engine_model import OpenAICompatibleSettings
from pdf2zh_next.translator.translator_impl.openai import OpenAITranslator


def _capture_child_attribution(settings: SettingsModel, result_queue: object) -> None:
    result_queue.put(
        (
            settings.translation_file_id,
            settings.translation_run_id,
            settings.model_fleet_request_kind,
        )
    )


class FakeRateLimiter:
    def wait(self, rate_limit_params: dict | None = None) -> None:
        return None


class FakeCompletions:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="translated"))],
            usage=None,
        )


def _settings() -> SettingsModel:
    return SettingsModel(
        translation_file_id="opaque-file-1",
        translation_run_id="run-123",
        model_fleet_request_kind="translation",
        translate_engine_settings=OpenAICompatibleSettings(
            openai_compatible_base_url="http://127.0.0.1:8795/v1",
            openai_compatible_api_key="test-key",
            openai_compatible_model="translation-model",
        ),
    )


def test_settings_attribution_survives_spawned_child_serialization() -> None:
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(
        target=_capture_child_attribution,
        args=(_settings(), result_queue),
    )

    process.start()
    process.join(timeout=10)

    assert process.exitcode == 0
    assert result_queue.get(timeout=1) == (
        "opaque-file-1",
        "run-123",
        "translation",
    )


def test_openai_translator_batch_request_emits_correlated_headers_and_safe_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _settings()
    settings.validate_settings()
    completions = FakeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    with patch(
        "pdf2zh_next.translator.translator_impl.openai.openai.OpenAI",
        return_value=client,
    ):
        translator = OpenAITranslator(settings, FakeRateLimiter())

    with caplog.at_level(
        logging.INFO,
        logger="pdf2zh_next.translator.translator_impl.openai",
    ):
        result = translator.do_llm_translate(
            "private source text",
            rate_limit_params={"batch_id": 17},
        )

    assert result == "translated"
    assert completions.calls[0]["extra_headers"] == {
        "X-Model-Fleet-Request-Kind": "translation",
        "X-Translation-Run-ID": "run-123",
        "X-Request-ID": "tftr-run-123-17",
    }
    assert "openai_translator_request_started" in caplog.text
    assert "openai_translator_request_finished" in caplog.text
    assert "file_id=opaque-file-1" in caplog.text
    assert "request_id=tftr-run-123-17" in caplog.text
    assert "private source text" not in caplog.text
