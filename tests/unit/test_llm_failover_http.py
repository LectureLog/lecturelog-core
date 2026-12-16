"""Регрессионные HTTP-тесты переключения кандидатов внутри операции через реальный SDK.

Проверяют перебор доступных моделей после 503 (включая HTTP 200 error payload), 504,
таймаута и сетевых сбоев как с GlobalQuotaPacer, так и без него.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import httpx
import openai
import pytest

from lecturelog.config.model_policy import BYOK_PROVIDER
from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.domain.exceptions import LlmCallError
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.quota_pacer import GlobalQuotaPacer
from lecturelog.infrastructure.llm.quota_store import InMemoryQuotaStore
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    build_openrouter_http_client,
)

_POOL_FLASH_FIRST = [
    "google/gemini-3.6-flash",
    "google/gemini-3.8-flash",
    "google/gemini-3.5-flash-lite",
]
_POOL_LITE_FIRST = [
    "google/gemini-3.5-flash-lite",
    "google/gemini-3.6-flash",
    "google/gemini-3.8-flash",
]


class _VirtualClock:
    def __init__(self, start_wall: float = 1_700_000_000.0) -> None:
        self._mono = 0.0
        self._wall = start_wall
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self._mono

    def wall(self) -> float:
        return self._wall

    def dt(self) -> datetime:
        return datetime.fromtimestamp(self._wall, tz=UTC)

    def advance(self, seconds: float) -> None:
        self._mono += seconds
        self._wall += seconds

    async def sleep(self, delay: float) -> None:
        self.slept.append(delay)
        self.advance(delay)


def _ok_response(model: str, content: str = "ok") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-failover",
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
                "prompt_tokens": 12,
                "completion_tokens": 4,
                "total_tokens": 16,
                "cost": 0.0,
                "is_byok": True,
            },
        },
    )


def _transient_failure(mode: str, request: httpx.Request, model: str) -> httpx.Response:
    if mode == "http_503":
        return httpx.Response(
            503,
            json={"error": {"code": 503, "message": "Service temporarily overloaded"}},
        )
    if mode == "http_200_no_choices_503":
        return httpx.Response(
            200,
            json={
                "id": "gen-200-err",
                "object": "chat.completion",
                "created": 1700000000,
                "model": model,
                "choices": [],
                "error": {
                    "code": 503,
                    "message": "High demand, provider_overloaded",
                    "metadata": {"error_type": "provider_overloaded"},
                },
            },
        )
    if mode == "http_200_choice_503":
        return httpx.Response(
            200,
            json={
                "id": "gen-200-choice-err",
                "object": "chat.completion",
                "created": 1700000000,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "partial"},
                        "finish_reason": "error",
                        "error": {
                            "code": 503,
                            "message": "This model is currently experiencing high demand.",
                            "metadata": {"error_type": "provider_overloaded"},
                        },
                    }
                ],
            },
        )
    if mode == "http_504":
        return httpx.Response(
            504,
            json={"error": {"code": 504, "message": "Gateway timeout"}},
        )
    if mode == "timeout":
        raise httpx.ReadTimeout("read timed out", request=request)
    if mode == "connection_error":
        raise httpx.ConnectError("connection reset", request=request)
    raise AssertionError(f"Unknown mode: {mode}")


def _rpd_429_response() -> httpx.Response:
    raw = json.dumps(
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                        ],
                    }
                ],
            }
        }
    )
    return httpx.Response(
        429,
        json={"error": {"code": 429, "message": "quota exceeded", "metadata": {"raw": raw}}},
    )


def _rpm_429_response(delay_s: int) -> httpx.Response:
    raw = json.dumps(
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}
                        ],
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": f"{delay_s}s",
                    },
                ],
            }
        }
    )
    return httpx.Response(
        429,
        json={"error": {"code": 429, "message": "rate limited", "metadata": {"raw": raw}}},
    )


def _build_client(
    transport: httpx.AsyncBaseTransport,
    *,
    clock: _VirtualClock,
    with_pacer: bool,
    overload_threshold: int = 3,
    overload_cooldown_s: float = 60.0,
    operation_deadline_s: float = 300.0,
) -> tuple[
    openai.AsyncOpenAI,
    LlmClient,
    ModelCooldown,
    GlobalQuotaPacer | None,
    InMemoryQuotaStore | None,
]:
    telemetry = RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        transport=transport,
        telemetry=telemetry,
        clock=clock.monotonic,
        trust_env=False,
    )
    sdk = openai.AsyncOpenAI(
        api_key="sk-or-test-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    cooldown = ModelCooldown(
        time_func=clock.wall,
        sleep_func=clock.sleep,
        overload_threshold=overload_threshold,
        overload_cooldown_s=overload_cooldown_s,
    )
    store: InMemoryQuotaStore | None = None
    pacer: GlobalQuotaPacer | None = None
    if with_pacer:
        policy = QuotaPacingPolicy(
            global_max_inflight=4,
            limits={
                QuotaScope("default", "gemini-3.6-flash"): QuotaGroupLimit(rpm=120.0),
                QuotaScope("default", "gemini-3.8-flash"): QuotaGroupLimit(rpm=120.0),
                QuotaScope("default", "gemini-3.5-flash-lite"): QuotaGroupLimit(rpm=120.0),
            },
        )
        store = InMemoryQuotaStore(clock=clock.dt)
        pacer = GlobalQuotaPacer(
            store=store,
            policy=policy,
            cooldown=cooldown,
            telemetry=telemetry,
            heartbeat_interval_s=None,
            clock=clock.monotonic,
            wall_clock=clock.wall,
            sleep=clock.sleep,
        )
    llm = LlmClient(
        sdk,
        cooldown,
        pacer=pacer,
        operation_deadline_s=operation_deadline_s,
        clock=clock.monotonic,
        sleep=clock.sleep,
        jitter=lambda: 0.5,
        telemetry=telemetry,
    )
    return sdk, llm, cooldown, pacer, store


@pytest.mark.asyncio
@pytest.mark.parametrize("with_pacer", [False, True])
@pytest.mark.parametrize(
    "failure_mode",
    [
        "http_503",
        "http_200_no_choices_503",
        "http_200_choice_503",
        "http_504",
        "timeout",
        "connection_error",
    ],
)
async def test_pool_36_38_lite_reaches_lite_and_does_not_globally_block_primary(
    with_pacer: bool, failure_mode: str
) -> None:
    """В пуле 3.6->3.8->Lite при отказах 3.6 и 3.8 3-я попытка уходит на Lite;
    одиночная ошибка не закрывает 3.6 глобально для следующей операции."""
    clock = _VirtualClock()
    calls: list[str] = []
    fail_flash = True

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["provider"] == BYOK_PROVIDER
        model = body["model"]
        calls.append(model)
        if fail_flash and model in (_POOL_FLASH_FIRST[0], _POOL_FLASH_FIRST[1]):
            return _transient_failure(failure_mode, request, model)
        return _ok_response(model, f"ok:{model}")

    sdk, llm, cooldown, pacer, store = _build_client(
        httpx.MockTransport(handler), clock=clock, with_pacer=with_pacer
    )
    try:
        out = await llm.call("prompt", _POOL_FLASH_FIRST, stage="render")
        assert out == f"ok:{_POOL_FLASH_FIRST[2]}"
        assert calls == _POOL_FLASH_FIRST
        assert clock.slept == [2.0, 4.0]

        # Одиночный сбой не закрыл 3.6 и 3.8 глобально.
        assert await cooldown.seconds_until_free([_POOL_FLASH_FIRST[0]]) == 0.0
        assert await cooldown.seconds_until_free([_POOL_FLASH_FIRST[1]]) == 0.0
        if store is not None:
            assert await store.get_block(QuotaScope("default", "gemini-3.6-flash")) is None
            assert await store.get_block(QuotaScope("default", "gemini-3.8-flash")) is None

        # Следующая операция снова начинает с primary 3.6.
        fail_flash = False
        clock.advance(2.0)
        calls.clear()
        out2 = await llm.call("prompt2", _POOL_FLASH_FIRST, stage="render")
        assert out2 == f"ok:{_POOL_FLASH_FIRST[0]}"
        assert calls == [_POOL_FLASH_FIRST[0]]
    finally:
        if pacer is not None:
            await pacer.aclose()
        await sdk.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_pacer", [False, True])
@pytest.mark.parametrize("failure_mode", ["http_503", "http_504", "timeout"])
async def test_pool_lite_36_38_failover_follows_priority_order(
    with_pacer: bool, failure_mode: str
) -> None:
    """В пуле Lite->3.6->3.8 перебор идёт строго по приоритету неопробованных кандидатов."""
    clock = _VirtualClock()
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["provider"] == BYOK_PROVIDER
        model = body["model"]
        calls.append(model)
        if model in (_POOL_LITE_FIRST[0], _POOL_LITE_FIRST[1]):
            return _transient_failure(failure_mode, request, model)
        return _ok_response(model, "ok-3.8")

    sdk, llm, _cooldown, pacer, _store = _build_client(
        httpx.MockTransport(handler), clock=clock, with_pacer=with_pacer
    )
    try:
        out = await llm.call("prompt", _POOL_LITE_FIRST, stage="render")
        assert out == "ok-3.8"
        assert calls == _POOL_LITE_FIRST
    finally:
        if pacer is not None:
            await pacer.aclose()
        await sdk.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_pacer", [False, True])
async def test_untried_lite_preferred_over_expired_429_primary(with_pacer: bool) -> None:
    """После 429(1s) на 3.6 и 503(backoff 2s) на 3.8 третья попытка идёт в неопробованную Lite,
    даже если короткий RPM-cooldown на 3.6 уже успел истечь."""
    clock = _VirtualClock()
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["provider"] == BYOK_PROVIDER
        model = body["model"]
        calls.append(model)
        if model == _POOL_FLASH_FIRST[0]:
            return _rpm_429_response(1)
        if model == _POOL_FLASH_FIRST[1]:
            return _transient_failure("http_503", request, model)
        return _ok_response(model, "ok-lite")

    sdk, llm, _cooldown, pacer, _store = _build_client(
        httpx.MockTransport(handler), clock=clock, with_pacer=with_pacer
    )
    try:
        out = await llm.call("prompt", _POOL_FLASH_FIRST, stage="render")
        assert out == "ok-lite"
        assert calls == _POOL_FLASH_FIRST
    finally:
        if pacer is not None:
            await pacer.aclose()
        await sdk.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_pacer", [False, True])
@pytest.mark.parametrize("failure_mode", ["http_503", "http_504", "timeout"])
async def test_does_not_wait_for_blocked_reserve_when_healthy_alternative_exists(
    with_pacer: bool, failure_mode: str
) -> None:
    """Если резерв заблокирован RPD (или длинным cooldown), повтор не ждёт резерв и не падает
    по дедлайну, а сразу повторяет здоровую альтернативу."""
    clock = _VirtualClock()
    calls: list[str] = []
    two_models = _POOL_FLASH_FIRST[:2]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["provider"] == BYOK_PROVIDER
        model = body["model"]
        calls.append(model)
        if len(calls) == 1:
            return _transient_failure(failure_mode, request, model)
        return _ok_response(model, "recovered-primary")

    sdk, llm, cooldown, pacer, _store = _build_client(
        httpx.MockTransport(handler),
        clock=clock,
        with_pacer=with_pacer,
        operation_deadline_s=30.0,
    )
    try:
        await cooldown.mark_rate_limited(two_models[1], 36000.0, kind="rpd")
        if pacer is not None:
            await pacer.record_block(
                model=two_models[1],
                blocked_until=clock.wall() + 36000.0,
                kind="rpd",
            )
        out = await llm.call("prompt", two_models, stage="render")
        assert out == "recovered-primary"
        assert calls == [two_models[0], two_models[0]]
        assert clock.slept == [2.0]
    finally:
        if pacer is not None:
            await pacer.aclose()
        await sdk.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_pacer", [False, True])
async def test_skips_blocked_middle_candidate_straight_to_untried_lite(with_pacer: bool) -> None:
    """В пуле 3.6->3.8->Lite при RPD-блоке на 3.8 и 503 на 3.6 следующая попытка сразу
    уходит на Lite без ожидания заблокированной 3.8."""
    clock = _VirtualClock()
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["provider"] == BYOK_PROVIDER
        model = body["model"]
        calls.append(model)
        if model == _POOL_FLASH_FIRST[0]:
            return _transient_failure("http_503", request, model)
        return _ok_response(model, "ok-lite")

    sdk, llm, cooldown, pacer, _store = _build_client(
        httpx.MockTransport(handler),
        clock=clock,
        with_pacer=with_pacer,
        operation_deadline_s=30.0,
    )
    try:
        await cooldown.mark_rate_limited(_POOL_FLASH_FIRST[1], 36000.0, kind="rpd")
        if pacer is not None:
            await pacer.record_block(
                model=_POOL_FLASH_FIRST[1],
                blocked_until=clock.wall() + 36000.0,
                kind="rpd",
            )
        out = await llm.call("prompt", _POOL_FLASH_FIRST, stage="render")
        assert out == "ok-lite"
        assert calls == [_POOL_FLASH_FIRST[0], _POOL_FLASH_FIRST[2]]
        assert clock.slept == [2.0]
    finally:
        if pacer is not None:
            await pacer.aclose()
        await sdk.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_pacer", [False, True])
async def test_optional_budget_two_and_single_model_remain_intact(with_pacer: bool) -> None:
    """Опциональный бюджет (2 попытки) и одиночная модель (до 3 попыток) не сломаны."""
    clock = _VirtualClock()
    calls: list[str] = []
    single_model = [_POOL_FLASH_FIRST[0]]
    mode = "optional_all_fail"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["provider"] == BYOK_PROVIDER
        model = body["model"]
        calls.append(model)
        if mode == "optional_all_fail":
            return _transient_failure("http_503", request, model)
        if len(calls) == 1:
            return _transient_failure("http_503", request, model)
        if len(calls) == 2:
            return _transient_failure("timeout", request, model)
        return _ok_response(model, "single-ok")

    sdk, llm, _cooldown, pacer, _store = _build_client(
        httpx.MockTransport(handler), clock=clock, with_pacer=with_pacer
    )
    try:
        with pytest.raises(LlmCallError) as exc_info:
            await llm.call("opt", _POOL_FLASH_FIRST, optional=True, stage="frames_qc")
        assert exc_info.value.attempts_used == 2
        assert calls == [_POOL_FLASH_FIRST[0], _POOL_FLASH_FIRST[1]]

        mode = "single_recover"
        calls.clear()
        clock.advance(2.0)
        out = await llm.call("single", single_model, stage="render")
        assert out == "single-ok"
        assert calls == [single_model[0], single_model[0], single_model[0]]
    finally:
        if pacer is not None:
            await pacer.aclose()
        await sdk.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_pacer", [False, True])
async def test_single_recovery_probe_and_rpd_429_preserved(with_pacer: bool) -> None:
    """Серия 503 по операциям открывает circuit и допускает ровно одну пробу восстановления;
    429 RPD по всем моделям даёт deferrable quota_blocked."""
    clock = _VirtualClock()
    calls: list[str] = []
    phase = "open_circuit"
    probe_started = asyncio.Event()
    release_probe = asyncio.Event()

    class _AsyncTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            assert body["provider"] == BYOK_PROVIDER
            model = body["model"]
            calls.append(model)
            if phase == "open_circuit":
                if model == _POOL_FLASH_FIRST[0]:
                    return _transient_failure("http_503", request, model)
                return _ok_response(model, f"ok:{model}")
            if phase == "probe":
                if model == _POOL_FLASH_FIRST[0]:
                    probe_started.set()
                    await release_probe.wait()
                return _ok_response(model, f"probe:{model}")
            return _rpd_429_response()

    sdk, llm, cooldown, pacer, _store = _build_client(
        _AsyncTransport(),
        clock=clock,
        with_pacer=with_pacer,
        overload_threshold=2,
        overload_cooldown_s=60.0,
    )
    two_models = _POOL_FLASH_FIRST[:2]
    try:
        # 2 отдельные операции с 503 на 3.6 -> каждая спасается на 3.8 (backoff 2с), circuit открыт.
        assert await llm.call("op1", two_models) == f"ok:{two_models[1]}"
        clock.advance(2.0)
        assert await llm.call("op2", two_models) == f"ok:{two_models[1]}"
        assert calls == [two_models[0], two_models[1], two_models[0], two_models[1]]
        assert await cooldown.seconds_until_free([two_models[0]]) == pytest.approx(58.0, abs=0.5)

        # Пока circuit открыт, 3-я операция сразу идёт на 3.8 без попытки на 3.6.
        calls.clear()
        clock.advance(2.0)
        assert await llm.call("op3", two_models) == f"ok:{two_models[1]}"
        assert calls == [two_models[1]]

        # После истечения cooldown допускается ровно одна одновременная проба на 3.6.
        clock.advance(60.0)
        phase = "probe"
        calls.clear()
        task1 = asyncio.create_task(llm.call("probe1", two_models))
        await probe_started.wait()
        out2 = await llm.call("concurrent2", two_models)
        assert out2 == f"probe:{two_models[1]}"
        release_probe.set()
        out1 = await task1
        assert out1 == f"probe:{two_models[0]}"
        assert calls == [two_models[0], two_models[1]]

        # Все модели получили 429 RPD -> quota_blocked + rpd_deferrable=True.
        phase = "all_rpd"
        calls.clear()
        clock.advance(2.0)
        with pytest.raises(LlmCallError) as exc_info:
            await llm.call("rpd", _POOL_FLASH_FIRST)
        assert calls == _POOL_FLASH_FIRST
        assert exc_info.value.outcome == "quota_blocked"
        assert exc_info.value.quota_kind == "rpd"
        assert exc_info.value.rpd_deferrable is True
    finally:
        if pacer is not None:
            await pacer.aclose()
        await sdk.close()
