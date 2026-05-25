from __future__ import annotations

from types import SimpleNamespace

import httpx
import openai

from pdf2zh_next.translator.translator_impl.openai import OpenAITranslator


class FakeCompletions:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _response(content: str = "ok"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _bad_request(message: str) -> openai.BadRequestError:
    request = httpx.Request("POST", "http://127.0.0.1:1234/v1/chat/completions")
    response = httpx.Response(400, request=request)
    return openai.BadRequestError(message, response=response, body=None)


def _translator(responses: list[object]) -> tuple[OpenAITranslator, FakeCompletions]:
    completions = FakeCompletions(responses)
    translator = OpenAITranslator.__new__(OpenAITranslator)
    translator.options = {}
    translator.enable_json_mode = True
    translator._json_response_format_downgrade = None
    translator.client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    translator.model = "local-model"
    return translator, completions


def test_do_llm_translate_sends_json_schema_response_format() -> None:
    translator, completions = _translator([_response()])

    result = translator.do_llm_translate(
        "translate",
        {
            "request_json_mode": True,
            "response_json_schema": {
                "name": "translation_batch_response",
                "schema": {"type": "object"},
            },
        },
    )

    assert result == "ok"
    assert completions.calls[0]["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "translation_batch_response",
            "schema": {"type": "object"},
        },
    }


def test_do_llm_translate_without_schema_uses_json_object_response_format() -> None:
    translator, completions = _translator([_response()])

    translator.do_llm_translate("translate", {"request_json_mode": True})

    assert completions.calls[0]["response_format"] == {"type": "json_object"}


def test_do_llm_translate_downgrades_schema_then_json_object_rejections() -> None:
    translator, completions = _translator(
        [
            _bad_request("response_format.type must be json_object"),
            _bad_request("response_format.type json_object is unsupported"),
            _response(),
            _response(),
        ]
    )

    result = translator.do_llm_translate(
        "translate",
        {
            "request_json_mode": True,
            "response_json_schema": {
                "name": "translation_batch_response",
                "schema": {"type": "object"},
            },
        },
    )

    assert result == "ok"
    assert completions.calls[0]["response_format"]["type"] == "json_schema"
    assert completions.calls[1]["response_format"] == {"type": "json_object"}
    assert "response_format" not in completions.calls[2]
    assert translator._json_response_format_downgrade == "prompt_only"

    translator.do_llm_translate(
        "translate again",
        {
            "request_json_mode": True,
            "response_json_schema": {
                "name": "translation_batch_response",
                "schema": {"type": "object"},
            },
        },
    )

    assert "response_format" not in completions.calls[3]


def test_do_llm_translate_reraises_unrelated_bad_request() -> None:
    translator, _completions = _translator([_bad_request("context length exceeded")])

    try:
        translator.do_llm_translate("translate", {"request_json_mode": True})
    except openai.BadRequestError as exc:
        assert "context length exceeded" in str(exc)
    else:
        raise AssertionError("Expected BadRequestError")
