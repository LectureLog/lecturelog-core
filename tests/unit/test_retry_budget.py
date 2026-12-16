"""Тесты единого бюджета повторов и срока операции LLM (тикет 04)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import cv2
import httpx
import numpy as np
import openai
import pytest

import lecturelog.infrastructure.llm.llm_client as llm_mod
from lecturelog.api import lifespan as lifespan_mod
from lecturelog.application.error_classifier import classify_error
from lecturelog.config.settings import LlmConfig
from lecturelog.domain.enums import ErrorCode, TaskStatus
from lecturelog.domain.slides import SlideAsset
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    build_openrouter_http_client,
    llm_operation,
)
from lecturelog.infrastructure.slides.alignment.service import DocumentAlignmentService
from tests.integration.test_e2e_openrouter_attempts import _build_e2e_app, _wait_terminal


class ControlledClock:
    """Управляемые монотонные часы для детерминированной проверки сроков и границ."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    async def sleep(self, delay: float) -> None:
        self.slept.append(delay)
        self.now += delay


def _ok_body(
    content: str,
    *,
    model: str = "google/gemini-3.6-flash",
    finish_reason: str = "stop",
    native_finish_reason: str | None = None,
    prompt_tokens: int = 50,
    completion_tokens: int = 20,
) -> dict:
    choice: dict = {
        "index": 0,
        "message": {"role": "assistant", "content": content},
        "finish_reason": finish_reason,
    }
    if native_finish_reason is not None:
        choice["native_finish_reason"] = native_finish_reason
    return {
        "id": "gen-budget",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [choice],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _make_real_sdk_client(
    handler,
    *,
    telemetry: RouterTelemetryRegistry,
    clock: ControlledClock | None = None,
    operation_deadline_s: float = 300.0,
    request_timeout_s: float = 120.0,
) -> tuple[openai.AsyncOpenAI, LlmClient]:
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=telemetry,
        clock=clock,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-test-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    cooldown = ModelCooldown(time_func=clock)
    llm = LlmClient(
        sdk_client,
        cooldown,
        operation_deadline_s=operation_deadline_s,
        request_timeout_s=request_timeout_s,
        clock=clock,
        telemetry=telemetry,
    )
    return sdk_client, llm


def test_settings_expose_retry_budget_and_deadline_defaults(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    cfg = LlmConfig()
    assert cfg.retry_budget_required == 3
    assert cfg.retry_budget_optional == 2
    assert cfg.operation_deadline_s == 300.0
    assert cfg.request_timeout_s == 120.0


def test_lifespan_source_disables_sdk_retries():
    """Контракт сборки в lifespan: AsyncOpenAI обязан создаваться с max_retries=0."""
    source = Path(lifespan_mod.__file__).read_text(encoding="utf-8")
    assert "max_retries=0" in source


@pytest.mark.asyncio
async def test_real_sdk_one_http_send_per_attempt_required_and_optional(monkeypatch):
    clock = ControlledClock()
    monkeypatch.setattr(llm_mod.asyncio, "sleep", clock.sleep)
    wire_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_models.append(body["model"])
        return httpx.Response(
            429,
            headers={"retry-after": "0"},
            json={"error": {"message": "rate limited"}},
        )

    registry = RouterTelemetryRegistry()
    sdk, llm = _make_real_sdk_client(handler, telemetry=registry, clock=clock)
    models = [
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash",
        "google/gemini-3.8-flash",
    ]
    try:
        with bind_task_telemetry("task-req", registry), pytest.raises(RuntimeError):
            await llm.call("prompt", models=models, stage="render", work_unit="section:0")
        assert len(wire_models) == 3
        assert registry.summary_for("task-req").router_http_attempts == 3

        wire_models.clear()
        with bind_task_telemetry("task-opt", registry), pytest.raises(RuntimeError):
            await llm.call(
                "prompt",
                models=models,
                optional=True,
                stage="frames_qc",
                work_unit="batch:0:1",
            )
        assert len(wire_models) == 2
        assert registry.summary_for("task-opt").router_http_attempts == 2
    finally:
        await sdk.close()


@pytest.mark.asyncio
async def test_last_allowed_attempt_boundary_succeeds_for_required_and_optional(monkeypatch):
    clock = ControlledClock()
    monkeypatch.setattr(llm_mod.asyncio, "sleep", clock.sleep)
    req_calls = 0

    def req_handler(request: httpx.Request) -> httpx.Response:
        nonlocal req_calls
        req_calls += 1
        if req_calls < 3:
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return httpx.Response(200, json=_ok_body("успех на 3-й попытке"))

    registry = RouterTelemetryRegistry()
    sdk_req, llm_req = _make_real_sdk_client(req_handler, telemetry=registry, clock=clock)
    try:
        out = await llm_req.call(
            "q",
            models=[
                "google/gemini-3.6-flash",
                "google/gemini-3.5-flash",
                "google/gemini-3.8-flash",
            ],
        )
        assert out == "успех на 3-й попытке"
        assert req_calls == 3
    finally:
        await sdk_req.close()

    opt_calls = 0

    def opt_handler(request: httpx.Request) -> httpx.Response:
        nonlocal opt_calls
        opt_calls += 1
        if opt_calls < 2:
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return httpx.Response(200, json=_ok_body("успех на 2-й попытке"))

    sdk_opt, llm_opt = _make_real_sdk_client(opt_handler, telemetry=registry, clock=clock)
    try:
        out = await llm_opt.call(
            "q",
            models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
            optional=True,
        )
        assert out == "успех на 2-й попытке"
        assert opt_calls == 2
    finally:
        await sdk_opt.close()


@pytest.mark.asyncio
async def test_model_switch_and_http_200_errors_share_single_budget(monkeypatch):
    """Смена модели и ошибки HTTP 200 (empty choices, RECITATION, length) не обнуляют бюджет."""
    clock = ControlledClock()
    monkeypatch.setattr(llm_mod.asyncio, "sleep", clock.sleep)
    responses = [
        httpx.Response(429, json={"error": {"message": "limit"}}),
        httpx.Response(200, json={"choices": [], "error": {"code": 503}}),
        httpx.Response(
            200,
            json=_ok_body("обрывок", finish_reason="length", native_finish_reason="MAX_TOKENS"),
        ),
        httpx.Response(200, json=_ok_body("не должно быть отправлено")),
    ]
    wire_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal wire_calls
        resp = responses[wire_calls]
        wire_calls += 1
        return resp

    registry = RouterTelemetryRegistry()
    sdk, llm = _make_real_sdk_client(handler, telemetry=registry, clock=clock)
    try:
        with bind_task_telemetry("task-mixed", registry), pytest.raises(RuntimeError) as exc_info:
            await llm.call(
                "q",
                models=[
                    "google/gemini-3.6-flash",
                    "google/gemini-3.5-flash",
                    "google/gemini-3.8-flash",
                ],
            )
        assert wire_calls == 3
        assert classify_error(exc_info.value) is ErrorCode.INTERNAL
        summary = registry.summary_for("task-mixed")
        assert summary.router_http_attempts == 3
        assert summary.accepted_results == 0
        assert summary.rejected_results == 2
    finally:
        await sdk.close()


@pytest.mark.asyncio
async def test_deadline_caps_request_timeout_and_stops_without_consuming_attempt(monkeypatch):
    """Таймаут запроса ограничен остатком срока; истечение срока не расходует лишнюю попытку."""
    clock = ControlledClock(start=100.0)
    monkeypatch.setattr(llm_mod.asyncio, "sleep", clock.sleep)
    seen_timeouts: list[float] = []

    class TimedFakeCompletions:
        def __init__(self) -> None:
            self.calls = 0

        async def create(self, **kwargs):
            self.calls += 1
            seen_timeouts.append(kwargs["timeout"])
            if self.calls == 1:
                # Первый запрос шёл 80 с и оборвался по сети; после бэк-оффа 2 с
                # останется 18 с из 100 с срока.
                clock.advance(80.0)
                req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
                raise openai.APIConnectionError(request=req)
            # Второй запрос съел оставшиеся 18 с и тоже упал -> на 3-й попытке
            # срок уже истёк, отправка не делается.
            clock.advance(18.0)
            req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
            raise openai.APITimeoutError(request=req)

    class TimedFakeOpenAI:
        def __init__(self) -> None:
            self.chat = type("Chat", (), {"completions": TimedFakeCompletions()})()

    fake = TimedFakeOpenAI()
    registry = RouterTelemetryRegistry()
    llm = LlmClient(
        fake,
        ModelCooldown(time_func=clock),
        operation_deadline_s=100.0,
        request_timeout_s=60.0,
        clock=clock,
        telemetry=registry,
    )

    with (
        bind_task_telemetry("task-deadline", registry),
        llm_operation(stage="render", work_unit="section:0", clock=clock) as op,
        pytest.raises(RuntimeError),
    ):
        await llm.call("q", models=["google/gemini-3.6-flash"], retries=3)

    assert fake.chat.completions.calls == 2
    assert op.attempts_used == 2
    assert seen_timeouts == [60.0, 18.0]
    summary = registry.summary_for("task-deadline")
    assert summary.router_http_attempts == 2
    assert summary.indeterminate_attempts == 2


@pytest.mark.asyncio
async def test_wait_without_send_and_cancel_before_start_do_not_consume_attempt(monkeypatch):
    """Ожидание без отправки и отмена до старта не списывают попытку и не помечают indeterminate."""
    clock = ControlledClock(start=10.0)
    monkeypatch.setattr(llm_mod.asyncio, "sleep", clock.sleep)
    calls = 0

    class CountingCompletions:
        async def create(self, **kwargs):
            nonlocal calls
            calls += 1
            raise AssertionError("HTTP-запрос не должен отправляться")

    chat_ns = type("Chat", (), {"completions": CountingCompletions()})()
    fake = type("OpenAI", (), {"chat": chat_ns})()
    registry = RouterTelemetryRegistry()

    # 1) Срок операции уже истёк до старта (wait/delay до отправки) -> 0 попыток.
    llm_expired = LlmClient(
        fake,
        ModelCooldown(time_func=clock),
        operation_deadline_s=5.0,
        clock=clock,
        telemetry=registry,
    )
    with (
        bind_task_telemetry("task-expired-before-send", registry),
        llm_operation(stage="render", work_unit="section:0", clock=clock) as op_expired,
    ):
        op_expired.ensure_budget(max_attempts=3, deadline_s=5.0, clock=clock)
        clock.advance(5.0)  # ровно граница истёкшего срока
        with pytest.raises(RuntimeError, match="Истёк срок"):
            await llm_expired.call("q", models=["google/gemini-3.6-flash"])

    assert calls == 0
    assert op_expired.attempts_used == 0
    assert registry.summary_for("task-expired-before-send").router_http_attempts == 0
    assert registry.summary_for("task-expired-before-send").indeterminate_attempts == 0

    # 2) Отмена во время acquire (до старта отправки) -> 0 попыток и нет indeterminate.
    class BlockingCooldown(ModelCooldown):
        async def acquire(self, models: list[str]) -> str:
            await asyncio.sleep(60.0)
            return models[0]

    # Для отмены используем настоящий asyncio.sleep в BlockingCooldown.
    monkeypatch.undo()
    llm_cancel = LlmClient(
        fake,
        BlockingCooldown(time_func=clock),
        operation_deadline_s=60.0,
        clock=clock,
        telemetry=registry,
    )
    op_ref: list = []

    async def _runner() -> None:
        with (
            bind_task_telemetry("task-cancel-before-send", registry),
            llm_operation(stage="render", work_unit="section:1", clock=clock) as op,
        ):
            op_ref.append(op)
            await llm_cancel.call("q", models=["google/gemini-3.6-flash"])

    task = asyncio.create_task(_runner())
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert calls == 0
    assert op_ref[0].attempts_used == 0
    assert registry.summary_for("task-cancel-before-send").router_http_attempts == 0
    assert registry.summary_for("task-cancel-before-send").indeterminate_attempts == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["504", "connection_error", "empty_200", "recitation", "length_limit", "key_401", "key_403"],
)
async def test_failure_scenarios_no_partial_acceptance_no_infinite_loop_and_proper_classification(
    monkeypatch, scenario: str
):
    clock = ControlledClock()
    monkeypatch.setattr(llm_mod.asyncio, "sleep", clock.sleep)
    wire_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal wire_calls
        wire_calls += 1
        if scenario == "504":
            return httpx.Response(504, json={"error": {"message": "gateway timeout"}})
        if scenario == "connection_error":
            raise httpx.ConnectError("connection dropped", request=request)
        if scenario == "empty_200":
            return httpx.Response(200, json=_ok_body("   "))
        if scenario == "recitation":
            return httpx.Response(
                200,
                json=_ok_body(
                    "частичный текст", finish_reason="error", native_finish_reason="RECITATION"
                ),
            )
        if scenario == "length_limit":
            return httpx.Response(
                200,
                json=_ok_body(
                    "обрезанный ответ", finish_reason="length", native_finish_reason="MAX_TOKENS"
                ),
            )
        if scenario == "key_401":
            return httpx.Response(
                401,
                json={"error": {"message": "invalid api key", "metadata": {"is_byok": False}}},
            )
        return httpx.Response(403, json={"error": {"message": "forbidden key"}})

    registry = RouterTelemetryRegistry()
    sdk, llm = _make_real_sdk_client(handler, telemetry=registry, clock=clock)
    try:
        with (
            bind_task_telemetry(f"task-{scenario}", registry),
            pytest.raises(Exception) as exc_info,
        ):
            await llm.call(
                "q",
                models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
                stage="render",
                work_unit="section:0",
            )

        assert classify_error(exc_info.value) is not ErrorCode.BAD_INPUT
        assert classify_error(exc_info.value) is ErrorCode.INTERNAL
        summary = registry.summary_for(f"task-{scenario}")
        assert summary.accepted_results == 0
        if scenario in ("key_401", "key_403"):
            assert wire_calls == 1
            assert summary.router_http_attempts == 1
        else:
            assert wire_calls == 3
            assert summary.router_http_attempts == 3

        if scenario in ("504", "connection_error"):
            assert summary.indeterminate_attempts == 3
            indeterminate_events = [
                e
                for e in registry.events_for(f"task-{scenario}")
                if e.event_type == "attempt_indeterminate"
            ]
            assert len(indeterminate_events) == 3
        if scenario in ("empty_200", "recitation", "length_limit"):
            assert summary.rejected_results == 3
    finally:
        await sdk.close()


@pytest.mark.asyncio
async def test_catalog_schema_repair_respects_single_budget_and_never_runs_on_transport_error(
    tmp_path, monkeypatch
):
    """Исправление схемы в slide_catalog допустимо 1 раз и только при остатке бюджета."""
    clock = ControlledClock()
    monkeypatch.setattr(llm_mod.asyncio, "sleep", clock.sleep)

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "document_slide_catalog_v3.md").write_text("catalog prompt", encoding="utf-8")
    (prompts_dir / "document_slide_semantic_match_v1.md").write_text(
        "verify prompt", encoding="utf-8"
    )
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    slide_path = tmp_path / "slide1.png"
    assert cv2.imwrite(str(slide_path), img)
    asset = SlideAsset(
        slide_num=1,
        path=slide_path,
        origin="document",
        extracted_text="Алгоритм Шора",
        native_text_quality="good",
    )

    # Сценарий A: 1-я попытка 429, 2-я попытка 200 с битым JSON -> бюджет опциональной операции (2)
    # исчерпан, schema_repair НЕ должен запускать 3-ю отправку.
    sent_prompts_a: list[str] = []
    responses_a = [
        httpx.Response(429, json={"error": {"message": "rate limited"}}),
        httpx.Response(200, json=_ok_body('{"slides": []}')),
        httpx.Response(200, json=_ok_body("не должно вызываться")),
    ]

    def handler_a(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        content = body["messages"][0]["content"]
        sent_prompts_a.append(content[0]["text"] if isinstance(content, list) else str(content))
        return responses_a[len(sent_prompts_a) - 1]

    registry_a = RouterTelemetryRegistry()
    sdk_a, llm_a = _make_real_sdk_client(handler_a, telemetry=registry_a, clock=clock)
    try:
        aligner_a = DocumentAlignmentService(
            llm=llm_a,
            models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
            prompts_dir=prompts_dir,
        )
        with bind_task_telemetry("task-cat-exhausted", registry_a):
            _entries, verified = await aligner_a._catalog([asset], on_usage=None)
        assert verified == set()
        assert len(sent_prompts_a) == 2
        assert registry_a.summary_for("task-cat-exhausted").router_http_attempts == 2
        assert all("Предыдущий ответ отклонён" not in p for p in sent_prompts_a)
    finally:
        await sdk_a.close()

    # Сценарий B: 1-я и 2-я попытки 429 -> транспортный отказ, schema_repair НЕ вызывается.
    sent_prompts_b: list[str] = []

    def handler_b(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        content = body["messages"][0]["content"]
        sent_prompts_b.append(content[0]["text"] if isinstance(content, list) else str(content))
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    registry_b = RouterTelemetryRegistry()
    sdk_b, llm_b = _make_real_sdk_client(handler_b, telemetry=registry_b, clock=clock)
    try:
        aligner_b = DocumentAlignmentService(
            llm=llm_b,
            models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
            prompts_dir=prompts_dir,
        )
        with bind_task_telemetry("task-cat-429", registry_b):
            _entries, verified = await aligner_b._catalog([asset], on_usage=None)
        assert verified == set()
        assert len(sent_prompts_b) == 2
        assert registry_b.summary_for("task-cat-429").router_http_attempts == 2
        assert all("Предыдущий ответ отклонён" not in p for p in sent_prompts_b)
    finally:
        await sdk_b.close()


@pytest.mark.asyncio
async def test_e2e_invalid_model_schema_is_internal_not_bad_input(tmp_path):
    """Ошибка схемы ответа модели (не список в split_topics) даёт internal, а не bad_input."""
    wire_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal wire_calls
        wire_calls += 1
        return httpx.Response(200, json=_ok_body('{"not": "a list"}'))

    app, worker, repo, _storage, telemetry, sdk_client = _build_e2e_app(
        tmp_path, handler, sdk_max_retries=0
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={"audio": ("short.mp3", b"mp3", "audio/mpeg")},
            )
            task_id = r.json()["task_id"]
            status_body = await _wait_terminal(api, task_id, repo)
            assert status_body["error"] is not None
            assert status_body["error_code"] == ErrorCode.INTERNAL.value
            assert status_body["error_code"] != ErrorCode.BAD_INPUT.value
            assert status_body["result_path"] is None
    finally:
        await worker.stop()
        await sdk_client.close()

    assert wire_calls == 1
    summary = telemetry.summary_for(task_id)
    assert summary.router_http_attempts == 1
    assert summary.accepted_results == 0
    assert summary.rejected_results == 1


@pytest.mark.asyncio
async def test_e2e_504_exhausts_required_budget_and_exposes_indeterminate_telemetry(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(llm_mod, "_NETWORK_BACKOFF_S", 0.0)
    monkeypatch.setattr(llm_mod, "_UPSTREAM_ERROR_COOLDOWN_S", 0.0)
    wire_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal wire_calls
        wire_calls += 1
        return httpx.Response(504, json={"error": {"message": "gateway timeout"}})

    app, worker, repo, _storage, telemetry, sdk_client = _build_e2e_app(
        tmp_path, handler, sdk_max_retries=0
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={"audio": ("short.mp3", b"mp3", "audio/mpeg")},
            )
            task_id = r.json()["task_id"]
            status_body = await _wait_terminal(api, task_id, repo)
            assert status_body["error"] is not None
            assert status_body["error_code"] == ErrorCode.INTERNAL.value
            task = await repo.get(task_id)
            assert task is not None and task.status is TaskStatus.FAILED
    finally:
        await worker.stop()
        await sdk_client.close()

    assert wire_calls == 3
    summary = telemetry.summary_for(task_id)
    assert summary.router_http_attempts == 3
    assert summary.indeterminate_attempts == 3
    assert summary.accepted_results == 0
