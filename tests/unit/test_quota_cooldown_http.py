"""HTTP-level tests of 429 quota cooldown through real openai.AsyncOpenAI + MockTransport."""

from __future__ import annotations

import ast
import asyncio
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import openai
import pytest

from lecturelog.application.error_classifier import classify_error
from lecturelog.domain.enums import ErrorCode
from lecturelog.domain.exceptions import LlmCallError
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    build_openrouter_http_client,
)

_PACIFIC = ZoneInfo("America/Los_Angeles")


class ControlledClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    async def sleep(self, delay: float) -> None:
        self.slept.append(delay)
        self.now += delay


def _ok_body(content: str, *, model: str = "google/gemini-3.6-flash") -> dict:
    return {
        "id": "gen-quota-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
            "is_byok": True,
            "cost": 0.0,
        },
    }


def _make_sdk_llm(
    handler,
    *,
    clock: ControlledClock,
    telemetry: RouterTelemetryRegistry,
    cooldown: ModelCooldown | None = None,
    operation_deadline_s: float = 300.0,
    use_real_sleep: bool = False,
) -> tuple[openai.AsyncOpenAI, LlmClient, ModelCooldown]:
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=telemetry,
        clock=clock,
    )
    sdk = openai.AsyncOpenAI(
        api_key="sk-or-test-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    cd = cooldown or ModelCooldown(
        time_func=clock,
        sleep_func=None if use_real_sleep else clock.sleep,
    )
    llm = LlmClient(
        sdk,
        cd,
        operation_deadline_s=operation_deadline_s,
        clock=clock,
        sleep=None if use_real_sleep else clock.sleep,
        telemetry=telemetry,
    )
    return sdk, llm, cd


@pytest.mark.asyncio
async def test_http_429_real_sdk_rpm_uses_max_of_retry_after_and_retry_info_with_zero_early_sends():
    """Заменяет старый тест досрочной выдачи: через реальный SDK нет ни одной отправки до t+45s."""
    clock = ControlledClock(start=1_700_000_000.0)
    sent_times: list[float] = []
    rpm_raw = json.dumps(
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                                "quotaDimensions": {"model": "gemini-3.6-flash"},
                            }
                        ],
                    },
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "18s"},
                ],
            }
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        sent_times.append(clock.now)
        if len(sent_times) == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "45"},
                json={
                    "error": {
                        "code": 429,
                        "message": "Provider returned error",
                        "metadata": json.dumps(
                            {
                                "raw": rpm_raw,
                                "provider_name": "Google AI Studio",
                                "is_byok": True,
                            }
                        ),
                    }
                },
            )
        return httpx.Response(200, json=_ok_body("готово после ожидания"))

    registry = RouterTelemetryRegistry()
    sdk, llm, _cd = _make_sdk_llm(handler, clock=clock, telemetry=registry)
    try:
        with bind_task_telemetry("task-rpm-wait", registry):
            out = await llm.call("q", models=["google/gemini-3.6-flash"])
    finally:
        await sdk.close()

    assert out == "готово после ожидания"
    assert len(sent_times) == 2
    assert sent_times[1] - sent_times[0] == 45.0
    assert clock.slept == [45.0]
    cooldown_events = [
        e for e in registry.events_for("task-rpm-wait") if e.event_type == "quota_cooldown"
    ]
    assert any(e.quota_kind == "rpm" and e.retry_after_s == 45.0 for e in cooldown_events)


@pytest.mark.asyncio
async def test_http_429_real_sdk_tpm_with_object_metadata_and_previous_errors_not_distorting():
    clock = ControlledClock(start=1_700_000_000.0)
    calls = 0
    tpm_raw_obj = {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": (
                                "generativelanguage.googleapis.com/"
                                "generate_content_free_tier_input_token_count"
                            ),
                            "quotaId": "GenerateContentInputTokensPerModelPerMinute-FreeTier",
                        }
                    ],
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "22s"},
            ],
        }
    }
    prev_rpd_raw = json.dumps(
        {
            "error": {
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                        ],
                    }
                ]
            }
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "message": "Provider returned error",
                        "metadata": {
                            "raw": tpm_raw_obj,
                            "provider_name": "Google AI Studio",
                            "previous_errors": [
                                {
                                    "code": 429,
                                    "provider_name": "Google AI Studio",
                                    "raw": prev_rpd_raw,
                                }
                            ],
                        },
                    }
                },
            )
        return httpx.Response(200, json=_ok_body("ok-tpm"))

    registry = RouterTelemetryRegistry()
    sdk, llm, cd = _make_sdk_llm(handler, clock=clock, telemetry=registry)
    try:
        with bind_task_telemetry("task-tpm", registry), pytest.raises(LlmCallError) as exc_info:
            await llm.call("q", models=["google/gemini-3.6-flash"])
    finally:
        await sdk.close()

    # 1) Классификация самого текущего ответа TPM (22s) не искажена историей previous_errors.
    cooldown_events = [
        e for e in registry.events_for("task-tpm") if e.event_type == "quota_cooldown"
    ]
    assert any(e.quota_kind == "tpm" and e.retry_after_s == 22.0 for e in cooldown_events)
    # 2) При этом PerDay в previous_errors дополнительно фиксирует суточную блокировку RPD
    # до полуночи Pacific в ModelCooldown и не даёт повторять запрос через 22с.
    assert calls == 1
    assert clock.slept == []
    assert exc_info.value.outcome == "quota_blocked"
    assert exc_info.value.quota_kind == "rpd"
    assert any(
        e.quota_kind == "rpd" and e.outcome == "rate_limit_previous_rpd" for e in cooldown_events
    )
    block = await cd.next_available(["google/gemini-3.6-flash"])
    assert block is not None
    assert block.kind == "rpd"
    assert block.remaining_seconds == pytest.approx(cd.seconds_to_midnight(), abs=1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pt_dt", "expected_midnight_s"),
    [
        # Весенний переход на летнее время (spring-forward, 23-часовой день).
        (datetime(2026, 3, 8, 0, 30, tzinfo=_PACIFIC), 81000.0),
        # Осенний переход с летнего времени (fall-back, 25-часовой день).
        (datetime(2026, 11, 1, 0, 30, tzinfo=_PACIFIC), 88200.0),
    ],
)
async def test_http_429_rpd_dst_blocks_until_pacific_midnight_and_late_503_does_not_shorten(
    pt_dt: datetime, expected_midnight_s: float
):
    clock = ControlledClock(start=pt_dt.timestamp())
    wire_calls = 0
    rpd_and_rpm_raw = json.dumps(
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"},
                            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"},
                        ],
                    },
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "5s"},
                ],
            }
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal wire_calls
        wire_calls += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "5"},
            json={"error": {"code": 429, "metadata": {"raw": rpd_and_rpm_raw}}},
        )

    registry = RouterTelemetryRegistry()
    sdk, llm, cd = _make_sdk_llm(
        handler, clock=clock, telemetry=registry, operation_deadline_s=300.0
    )
    try:
        with bind_task_telemetry("task-rpd", registry), pytest.raises(LlmCallError) as exc_info:
            await llm.call("q", models=["google/gemini-3.6-flash"], retries=3)

        # Только 1 отправка: модель заблокирована до полуночи Pacific (> 300s срока),
        # поэтому никаких повторных отправок до разрешённого момента.
        assert wire_calls == 1
        assert clock.slept == []
        err = exc_info.value
        assert err.quota_kind == "rpd"
        assert err.retry_after_s == expected_midnight_s
        assert err.next_available_at == pt_dt.timestamp() + expected_midnight_s
        assert classify_error(err) is ErrorCode.RATE_LIMIT

        # Поздний 503 (60s) не сокращает уже выставленную суточную блокировку.
        await cd.mark_rate_limited("google/gemini-3.6-flash", 60.0, kind="upstream_5xx")
        block = await cd.next_available(["google/gemini-3.6-flash"])
        assert block is not None
        assert block.kind == "rpd"
        assert block.remaining_seconds == expected_midnight_s

        # Второй вызов сразу возвращает контролируемый отказ без единой HTTP-отправки.
        with pytest.raises(LlmCallError) as exc_info2:
            await llm.call("q", models=["google/gemini-3.6-flash"], retries=3)
        assert wire_calls == 1
        assert exc_info2.value.attempts_used == 0
        assert exc_info2.value.quota_kind == "rpd"
        assert classify_error(exc_info2.value) is ErrorCode.RATE_LIMIT
    finally:
        await sdk.close()


@pytest.mark.asyncio
async def test_http_401_byok_fixture_keeps_auth_classification_and_blocks_rpd():
    fixture_path = (
        Path(__file__).parent.parent
        / "fixtures"
        / "provider_errors"
        / "openrouter_401_with_previous_429.txt"
    )
    body = ast.literal_eval(fixture_path.read_text(encoding="utf-8").split(" - ", 1)[1])
    pt_dt = datetime(2026, 12, 15, 10, 0, tzinfo=_PACIFIC)
    clock = ControlledClock(start=pt_dt.timestamp())
    wire_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal wire_calls
        wire_calls += 1
        return httpx.Response(401, json=body)

    registry = RouterTelemetryRegistry()
    sdk, llm, cd = _make_sdk_llm(
        handler, clock=clock, telemetry=registry, operation_deadline_s=300.0
    )
    try:
        with (
            bind_task_telemetry("task-401-prev", registry),
            pytest.raises(LlmCallError) as exc_info,
        ):
            await llm.call("q", models=["google/gemini-3.6-flash"], retries=3)

        assert wire_calls == 1
        # Классификация текущего ответа НЕ искажена previous_errors: это 401 -> INTERNAL.
        assert exc_info.value.outcome == "auth_error"
        assert classify_error(exc_info.value) is ErrorCode.INTERNAL

        # При этом модель заблокирована до полуночи Pacific (не на 300с).
        block = await cd.next_available(["google/gemini-3.6-flash"])
        assert block is not None
        assert block.kind == "rpd"
        assert block.remaining_seconds > 300.0
    finally:
        await sdk.close()


@pytest.mark.asyncio
async def test_http_429_unknown_policy_escalates_from_60s_and_bounds_probes_without_daily_ban():
    clock = ControlledClock(start=1_700_000_000.0)
    wire_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal wire_calls
        wire_calls += 1
        return httpx.Response(429, json={"error": {"message": "opaque 429 without details"}})

    registry = RouterTelemetryRegistry()
    cd = ModelCooldown(time_func=clock, sleep_func=clock.sleep, max_unknown_probes=3)
    sdk, llm, _ = _make_sdk_llm(
        handler,
        clock=clock,
        telemetry=registry,
        cooldown=cd,
        operation_deadline_s=2000.0,
    )
    try:
        with bind_task_telemetry("task-unknown", registry), pytest.raises(LlmCallError) as exc_info:
            await llm.call("q", models=["google/gemini-3.6-flash"], retries=5)
    finally:
        await sdk.close()

    # Ограниченное число проб (3), паузы 60 -> 120, на 3-й пробе останавливается без 4-й отправки.
    assert wire_calls == 3
    assert clock.slept == [60.0, 120.0]
    err = exc_info.value
    assert err.quota_kind == "unknown"
    assert err.retry_after_s == 240.0
    assert err.retry_after_s < 3600.0  # не суточный запрет
    assert classify_error(err) is ErrorCode.RATE_LIMIT


@pytest.mark.asyncio
async def test_http_all_blocked_rechecks_before_send_is_cancellable_and_leaves_other_model_free():
    clock = ControlledClock(start=1_700_000_000.0)
    sent_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content.decode("utf-8"))["model"]
        sent_models.append(model)
        return httpx.Response(200, json=_ok_body(f"ok-{model}", model=model))

    registry = RouterTelemetryRegistry()
    cd = ModelCooldown(time_func=clock)
    await cd.mark_rate_limited("google/gemini-3.6-flash", ttl=30.0, kind="rpm")

    sdk, llm, _ = _make_sdk_llm(
        handler,
        clock=clock,
        telemetry=registry,
        cooldown=cd,
        operation_deadline_s=120.0,
        use_real_sleep=True,
    )
    try:
        # 1) Незатронутая модель остаётся сразу доступной.
        out = await llm.call("q", models=["google/gemini-3.8-flash"])
        assert out == "ok-google/gemini-3.8-flash"
        assert sent_models == ["google/gemini-3.8-flash"]

        # 2) Ожидание заблокированной модели можно отменить без отправки и без indeterminate.
        with bind_task_telemetry("task-cancel-wait", registry):
            task = asyncio.create_task(llm.call("q", models=["google/gemini-3.6-flash"]))
            await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert sent_models == ["google/gemini-3.8-flash"]
        summary = registry.summary_for("task-cancel-wait")
        assert summary.router_http_attempts == 0
        assert summary.indeterminate_attempts == 0
    finally:
        await sdk.close()


@pytest.mark.asyncio
async def test_http_recheck_before_send_aborts_if_cooldown_extended_during_wait():
    clock = ControlledClock(start=1_700_000_000.0)
    sent_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal sent_calls
        sent_calls += 1
        return httpx.Response(200, json=_ok_body("should-not-be-sent"))

    cd = ModelCooldown(time_func=clock)
    await cd.mark_rate_limited("google/gemini-3.6-flash", ttl=10.0, kind="rpm")

    async def extending_sleep(delay: float) -> None:
        clock.slept.append(delay)
        clock.now += delay
        # Пока ждали 10с, другой воркер получил RPD на ту же модель.
        await cd.mark_rate_limited("google/gemini-3.6-flash", ttl=5000.0, kind="rpd")

    registry = RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=registry,
        clock=clock,
    )
    sdk = openai.AsyncOpenAI(
        api_key="sk-or-test-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm = LlmClient(
        sdk,
        cd,
        operation_deadline_s=100.0,
        clock=clock,
        sleep=extending_sleep,
        telemetry=registry,
    )
    try:
        with pytest.raises(LlmCallError) as exc_info:
            await llm.call("q", models=["google/gemini-3.6-flash"])
    finally:
        await sdk.close()

    # Повторная проверка состояния перед отправкой не дала отправить запрос!
    assert sent_calls == 0
    assert clock.slept == [10.0]
    assert exc_info.value.quota_kind == "rpd"
    assert classify_error(exc_info.value) is ErrorCode.RATE_LIMIT
