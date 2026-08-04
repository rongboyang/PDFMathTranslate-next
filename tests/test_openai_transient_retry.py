from __future__ import annotations

from types import SimpleNamespace

import httpx
import openai
import pytest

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


def _status_error(status_code: int, message: str) -> openai.APIStatusError:
    request = httpx.Request("POST", "http://127.0.0.1:1234/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    return openai.APIStatusError(message, response=response, body=None)


def _translator(responses: list[object]) -> tuple[OpenAITranslator, FakeCompletions]:
    completions = FakeCompletions(responses)
    translator = OpenAITranslator.__new__(OpenAITranslator)
    translator.options = {}
    translator.enable_json_mode = False
    translator._json_response_format_downgrade = None
    translator.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    translator.model = "local-model"
    translator.lang_out = "Chinese"
    for retried in (translator.do_translate, translator.do_llm_translate):
        retried.retry.sleep = lambda _seconds: None
    return translator, completions


def test_do_llm_translate_retries_gateway_502_then_succeeds() -> None:
    translator, completions = _translator(
        [
            _status_error(
                502,
                "{'error': {'type': 'downstream_error', "
                "'message': 'gateway returned status=503'}}",
            ),
            _response(),
        ]
    )

    result = translator.do_llm_translate("translate", None)

    assert result == "ok"
    assert len(completions.calls) == 2


def test_do_llm_translate_retries_no_route_available_503_then_succeeds() -> None:
    translator, completions = _translator(
        [
            _status_error(
                503,
                "{'error': {'type': 'no_route_available', 'message': "
                "'policy=local_only has no ready local candidate'}}",
            ),
            _response(),
        ]
    )

    result = translator.do_llm_translate("translate", None)

    assert result == "ok"
    assert len(completions.calls) == 2


@pytest.mark.parametrize("status_code", [500, 504])
def test_do_translate_retries_other_transient_status_codes(status_code: int) -> None:
    translator, completions = _translator(
        [_status_error(status_code, "transient"), _response()]
    )

    result = translator.do_translate("translate", None)

    assert result == "ok"
    assert len(completions.calls) == 2


def test_do_llm_translate_does_not_retry_bad_request() -> None:
    request = httpx.Request("POST", "http://127.0.0.1:1234/v1/chat/completions")
    response = httpx.Response(400, request=request)
    translator, completions = _translator(
        [openai.BadRequestError("context length exceeded", response=response, body=None)]
    )

    with pytest.raises(openai.BadRequestError):
        translator.do_llm_translate("translate", None)

    assert len(completions.calls) == 1
