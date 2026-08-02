import asyncio

import pytest
from pdf2zh_next.high_level import SubprocessIdleTimeoutError
from pdf2zh_next.high_level import _translate_in_subprocess


class FakeSettings:
    pass


class FakeProcess:
    instances = []

    def __init__(self, *, target, args):
        self.target = target
        self.args = args
        self.exitcode = None
        self.started = False
        self.terminated = False
        self.killed = False
        FakeProcess.instances.append(self)

    def start(self):
        self.started = True

    def join(self, timeout=None):
        if self.terminated or self.killed:
            self.exitcode = -15

    def is_alive(self):
        return self.started and self.exitcode is None

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


def test_translate_in_subprocess_idle_timeout_terminates_child(monkeypatch):
    FakeProcess.instances.clear()
    monkeypatch.setattr("pdf2zh_next.high_level.multiprocessing.Process", FakeProcess)

    async def run_translation():
        events = []
        async for event in _translate_in_subprocess(
            FakeSettings(),
            __file__,
            idle_timeout_seconds=0.01,
        ):
            events.append(event)
        return events

    with pytest.raises(SubprocessIdleTimeoutError):
        asyncio.run(run_translation())

    assert FakeProcess.instances
    assert FakeProcess.instances[0].terminated is True


def test_translate_in_subprocess_closing_after_progress_does_not_raise_crash(
    monkeypatch,
):
    FakeProcess.instances.clear()
    monkeypatch.setattr("pdf2zh_next.high_level.multiprocessing.Process", FakeProcess)
    monkeypatch.setattr(
        "pdf2zh_next.high_level.asynchronize.AsyncCallback", SingleEventCallback
    )

    async def close_after_progress():
        events = _translate_in_subprocess(FakeSettings(), __file__)
        event = await anext(events)
        assert event == SingleEventCallback.event_payload
        await events.aclose()

    asyncio.run(close_after_progress())

    assert FakeProcess.instances
    assert FakeProcess.instances[0].terminated is True


class SingleEventCallback:
    event_payload = {
        "type": "progress_update",
        "stage": "Parse PDF and Create Intermediate Representation",
        "stage_current": 0,
        "stage_total": 14,
        "message": "page 1: interpret page content streams",
    }

    def __init__(self, *, timeout):
        self.timeout = timeout
        self.has_yielded = False

    def step_callback(self, event):
        self.event = event

    def error_callback(self, error):
        self.error = error

    def finished_callback_without_args(self):
        self.finished = True

    def has_error(self):
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.has_yielded:
            self.has_yielded = True
            return type(
                "CallbackEvent",
                (),
                {"args": [self.event_payload]},
            )()
        raise asyncio.TimeoutError


def test_translate_in_subprocess_idle_timeout_preservesLastProgress(monkeypatch):
    FakeProcess.instances.clear()
    monkeypatch.setattr("pdf2zh_next.high_level.multiprocessing.Process", FakeProcess)
    monkeypatch.setattr("pdf2zh_next.high_level.asynchronize.AsyncCallback", SingleEventCallback)

    async def run_translation():
        events = []
        async for event in _translate_in_subprocess(
            FakeSettings(),
            __file__,
            idle_timeout_seconds=0.01,
        ):
            events.append(event)
        return events

    with pytest.raises(SubprocessIdleTimeoutError) as exc_info:
        asyncio.run(run_translation())

    assert "page 1: interpret page content streams" in str(exc_info.value)
    assert exc_info.value.last_progress_event["stage_current"] == 0


def test_translate_in_subprocess_idle_timeout_preservesLlmRequestContext(
    monkeypatch,
):
    FakeProcess.instances.clear()
    monkeypatch.setattr("pdf2zh_next.high_level.multiprocessing.Process", FakeProcess)
    monkeypatch.setattr(
        "pdf2zh_next.high_level.asynchronize.AsyncCallback",
        SingleEventCallback,
    )
    SingleEventCallback.event_payload = {
        "type": "progress_update",
        "stage": "Translate Paragraphs",
        "stage_current": 1702,
        "stage_total": 2662,
        "message": "llm request waiting: batch=7",
        "llm_request_context": {
            "batch_id": 7,
            "call_reason": "primary_batch",
            "paragraphs": 8,
            "elapsed_seconds": 0.0,
        },
        "translation_metrics": {
            "active_request": {"batch_id": 7, "elapsed_seconds": 0.0},
            "throughput": {"processed_paragraphs": 1702},
        },
    }

    async def run_translation():
        events = []
        async for event in _translate_in_subprocess(
            FakeSettings(),
            __file__,
            idle_timeout_seconds=0.01,
        ):
            events.append(event)
        return events

    with pytest.raises(SubprocessIdleTimeoutError) as exc_info:
        asyncio.run(run_translation())

    assert "llm_request=batch=7" in str(exc_info.value)
    assert (
        exc_info.value.last_progress_event["llm_request_context"]["elapsed_seconds"]
        == 0.01
    )
    metrics = exc_info.value.last_progress_event["translation_metrics"]
    assert metrics["throughput"] == {"processed_paragraphs": 1702}
    assert metrics["active_request"]["elapsed_seconds"] == 0.01

    SingleEventCallback.event_payload = {
        "type": "progress_update",
        "stage": "Parse PDF and Create Intermediate Representation",
        "stage_current": 0,
        "stage_total": 14,
        "message": "page 1: interpret page content streams",
    }
