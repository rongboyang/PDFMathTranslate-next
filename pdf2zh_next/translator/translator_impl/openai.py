import logging
import threading
import time

import httpx
import openai
from babeldoc.utils.atomic_integer import AtomicInteger
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator
from tenacity import before_sleep_log
from tenacity import retry
from tenacity import retry_if_exception
from tenacity import stop_after_attempt
from tenacity import wait_exponential

logger = logging.getLogger(__name__)

_TRANSIENT_STATUS_CODES = (500, 502, 503, 504)


def _is_transient_translation_error(exc: BaseException) -> bool:
    if isinstance(exc, openai.RateLimitError):
        return True
    if isinstance(exc, openai.APIConnectionError):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in _TRANSIENT_STATUS_CODES
    return False


class OpenAITranslator(BaseTranslator):
    # https://github.com/openai/openai-python
    name = "openai"

    def __init__(
        self,
        settings: SettingsModel,
        rate_limiter: BaseRateLimiter,
    ):
        super().__init__(settings, rate_limiter)
        self.timeout = settings.translate_engine_settings.openai_timeout
        self.client = openai.OpenAI(
            base_url=settings.translate_engine_settings.openai_base_url,
            api_key=settings.translate_engine_settings.openai_api_key,
            timeout=float(self.timeout) if self.timeout else openai.NOT_GIVEN,
            http_client=httpx.Client(
                limits=httpx.Limits(
                    max_connections=None, max_keepalive_connections=None
                )
            ),
        )
        self.options = {}
        self.temperature = settings.translate_engine_settings.openai_temperature
        self.reasoning_effort = (
            settings.translate_engine_settings.openai_reasoning_effort
        )
        self.send_temperature = (
            settings.translate_engine_settings.openai_send_temprature
        )
        self.send_reasoning_effort = (
            settings.translate_engine_settings.openai_send_reasoning_effort
        )
        self.extra_body = settings.translate_engine_settings._openai_extra_body
        self.translation_file_id = settings.translation_file_id
        self.translation_run_id = settings.translation_run_id
        self.model_fleet_request_kind = settings.model_fleet_request_kind
        self._request_lock = threading.Lock()
        self._request_index = 0

        if self.send_temperature and self.temperature:
            self.add_cache_impact_parameters("temperature", self.temperature)
            self.options["temperature"] = float(self.temperature)
        if self.send_reasoning_effort and self.reasoning_effort:
            self.add_cache_impact_parameters("reasoning_effort", self.reasoning_effort)
            self.options["reasoning_effort"] = self.reasoning_effort
        if self.extra_body:
            self.add_cache_impact_parameters("extra_body", self.extra_body)
            self.options["extra_body"] = self.extra_body

        self.model = settings.translate_engine_settings.openai_model
        self.add_cache_impact_parameters("model", self.model)
        self.add_cache_impact_parameters("prompt", self.prompt(""))
        self.token_count = AtomicInteger()
        self.prompt_token_count = AtomicInteger()
        self.completion_token_count = AtomicInteger()
        self.cache_hit_prompt_token_count = AtomicInteger()

        self.enable_json_mode = (
            settings.translate_engine_settings.openai_enable_json_mode
        )
        self._json_response_format_downgrade: str | None = None
        if self.enable_json_mode:
            self.add_cache_impact_parameters("enable_json_mode", self.enable_json_mode)

    @retry(
        retry=retry_if_exception(_is_transient_translation_error),
        stop=stop_after_attempt(100),
        wait=wait_exponential(multiplier=1, min=1, max=15),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def do_translate(self, text, rate_limit_params: dict = None) -> str:
        response = self._create_chat_completion_with_json_downgrade(
            options=self._request_options(rate_limit_params),
            messages=self.prompt(text),
        )
        try:
            if hasattr(response, "usage") and response.usage:
                if hasattr(response.usage, "total_tokens"):
                    self.token_count.inc(response.usage.total_tokens)
                if hasattr(response.usage, "prompt_tokens"):
                    self.prompt_token_count.inc(response.usage.prompt_tokens)
                if hasattr(response.usage, "completion_tokens"):
                    self.completion_token_count.inc(response.usage.completion_tokens)
                if hasattr(response.usage, "prompt_cache_hit_tokens"):
                    self.cache_hit_prompt_token_count.inc(
                        response.usage.prompt_cache_hit_tokens
                    )
                elif hasattr(response.usage, "prompt_tokens_details") and hasattr(
                    response.usage.prompt_tokens_details, "cached_tokens"
                ):
                    self.cache_hit_prompt_token_count.inc(
                        response.usage.prompt_tokens_details.cached_tokens
                    )
        except Exception as e:
            logger.error(f"Error getting token usage: {e}")
            pass
        message = response.choices[0].message.content.strip()
        message = self._remove_cot_content(message)
        return message

    @retry(
        retry=retry_if_exception(_is_transient_translation_error),
        stop=stop_after_attempt(100),
        wait=wait_exponential(multiplier=1, min=1, max=15),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def do_llm_translate(self, text, rate_limit_params: dict = None):
        if text is None:
            return None
        response = self._create_chat_completion_with_json_downgrade(
            options=self._request_options(rate_limit_params),
            messages=[
                {
                    "role": "user",
                    "content": text,
                },
            ],
        )
        try:
            if hasattr(response, "usage") and response.usage:
                if hasattr(response.usage, "total_tokens"):
                    self.token_count.inc(response.usage.total_tokens)
                if hasattr(response.usage, "prompt_tokens"):
                    self.prompt_token_count.inc(response.usage.prompt_tokens)
                if hasattr(response.usage, "completion_tokens"):
                    self.completion_token_count.inc(response.usage.completion_tokens)
                if hasattr(response.usage, "prompt_cache_hit_tokens"):
                    self.cache_hit_prompt_token_count.inc(
                        response.usage.prompt_cache_hit_tokens
                    )
                elif hasattr(response.usage, "prompt_tokens_details") and hasattr(
                    response.usage.prompt_tokens_details, "cached_tokens"
                ):
                    self.cache_hit_prompt_token_count.inc(
                        response.usage.prompt_tokens_details.cached_tokens
                    )
        except Exception as e:
            logger.error(f"Error getting token usage: {e}")
            pass
        message = response.choices[0].message.content.strip()
        message = self._remove_cot_content(message)
        return message

    def _request_options(self, rate_limit_params: dict | None) -> dict:
        options = self.options.copy()
        batch_id = (rate_limit_params or {}).get("batch_id")
        request_kind = getattr(self, "model_fleet_request_kind", None)
        translation_run_id = getattr(self, "translation_run_id", None)
        headers = {}
        if request_kind:
            headers["X-Model-Fleet-Request-Kind"] = request_kind
        if translation_run_id:
            headers["X-Translation-Run-ID"] = translation_run_id
            if batch_id is not None:
                headers["X-Request-ID"] = (
                    f"tftr-{translation_run_id}-{batch_id}"
                )
        if headers:
            options["extra_headers"] = headers
        if (
            self.enable_json_mode
            and rate_limit_params
            and rate_limit_params.get("request_json_mode", False)
        ):
            response_format = self._json_response_format(rate_limit_params)
            if response_format is not None:
                options["response_format"] = response_format
        return options

    def _json_response_format(self, rate_limit_params: dict) -> dict | None:
        if self._json_response_format_downgrade == "prompt_only":
            return None
        if self._json_response_format_downgrade == "json_object":
            return {"type": "json_object"}
        response_json_schema = rate_limit_params.get("response_json_schema")
        if response_json_schema:
            return {
                "type": "json_schema",
                "json_schema": response_json_schema,
            }
        return {"type": "json_object"}

    def _create_chat_completion_with_json_downgrade(
        self,
        *,
        options: dict,
        messages: list[dict],
    ):
        request_options = options.copy()
        while True:
            request_lock = getattr(self, "_request_lock", None)
            if request_lock is None:
                request_lock = self._request_lock = threading.Lock()
                self._request_index = 0
            with request_lock:
                self._request_index += 1
                request_index = self._request_index
            headers = request_options.get("extra_headers", {})
            request_id = headers.get("X-Request-ID", "")
            started_at = time.monotonic()
            logger.info(
                "openai_translator_request_started model=%s request_index=%s "
                "file_id=%s translation_run_id=%s request_id=%s",
                self.model,
                request_index,
                getattr(self, "translation_file_id", None) or "",
                getattr(self, "translation_run_id", None) or "",
                request_id,
            )
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    **request_options,
                    messages=messages,
                )
            except openai.BadRequestError as exc:
                logger.warning(
                    "openai_translator_request_failed model=%s request_index=%s "
                    "file_id=%s translation_run_id=%s request_id=%s "
                    "elapsed_ms=%s error_type=%s",
                    self.model,
                    request_index,
                    getattr(self, "translation_file_id", None) or "",
                    getattr(self, "translation_run_id", None) or "",
                    request_id,
                    round((time.monotonic() - started_at) * 1000),
                    type(exc).__name__,
                )
                current_format = request_options.get("response_format")
                if not self._is_response_format_bad_request(exc) or not current_format:
                    raise
                next_format = self._downgrade_json_response_format(current_format)
                if next_format == current_format:
                    raise
                request_options = request_options.copy()
                if next_format is None:
                    request_options.pop("response_format", None)
                    self._json_response_format_downgrade = "prompt_only"
                else:
                    request_options["response_format"] = next_format
                    self._json_response_format_downgrade = str(next_format["type"])
                continue
            except Exception as exc:
                logger.warning(
                    "openai_translator_request_failed model=%s request_index=%s "
                    "file_id=%s translation_run_id=%s request_id=%s "
                    "elapsed_ms=%s error_type=%s",
                    self.model,
                    request_index,
                    getattr(self, "translation_file_id", None) or "",
                    getattr(self, "translation_run_id", None) or "",
                    request_id,
                    round((time.monotonic() - started_at) * 1000),
                    type(exc).__name__,
                )
                raise
            logger.info(
                "openai_translator_request_finished model=%s request_index=%s "
                "file_id=%s translation_run_id=%s request_id=%s elapsed_ms=%s",
                self.model,
                request_index,
                getattr(self, "translation_file_id", None) or "",
                getattr(self, "translation_run_id", None) or "",
                request_id,
                round((time.monotonic() - started_at) * 1000),
            )
            return response

    def _downgrade_json_response_format(self, response_format: object) -> dict | None:
        if not isinstance(response_format, dict):
            return None
        if response_format.get("type") == "json_schema":
            return {"type": "json_object"}
        if response_format.get("type") == "json_object":
            return None
        return response_format

    def _is_response_format_bad_request(self, exc: openai.BadRequestError) -> bool:
        message = str(getattr(exc, "message", "") or exc)
        return "response_format" in message or "json_schema" in message
