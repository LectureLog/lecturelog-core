"""Unit-тесты RPD/zero-limit/BYOK в rate_limit, quota_store, pacer и LlmClient."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from lecturelog.application.pipeline_service import _extract_deferrable_rpd_error
from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.domain.exceptions import LlmCallError
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.quota_pacer import GlobalQuotaPacer, QuotaAcquireBlocked
from lecturelog.infrastructure.llm.quota_store import InMemoryQuotaStore
from lecturelog.infrastructure.llm.rate_limit import parse_rate_limit_error
from lecturelog.infrastructure.llm.telemetry import (
    bind_task_telemetry,
    build_openrouter_http_client,
    llm_operation,
)


class _MutableClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 15, 22, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def epoch(self) -> float:
        return self.now.timestamp()


def _rpd_429_body(
    *,
    quota_value: str = "50",
    previous_errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    raw_google = {
        "error": {
            "code": 429,
            "message": "You exceeded your current quota.",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": (
                                "generativelanguage.googleapis.com/"
                                "generate_content_free_tier_requests"
                            ),
                            "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                            "quotaValue": quota_value,
                        }
                    ],
                }
            ],
        }
    }
    metadata: dict[str, Any] = {
        "raw": json.dumps(raw_google),
        "provider_name": "Google AI Studio",
    }
    if previous_errors is not None:
        metadata["previous_errors"] = previous_errors
    return {"error": {"message": "Provider returned error", "code": 429, "metadata": metadata}}


def _rpm_429_body_with_prev_rpd(*, prev_quota_value: str = "50") -> dict[str, Any]:
    rpm_raw = {
        "error": {
            "code": 429,
            "message": "Too many requests per minute.",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": (
                                "generativelanguage.googleapis.com/"
                                "generate_content_free_tier_requests"
                            ),
                            "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                            "quotaValue": "5",
                        }
                    ],
                },
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "2s",
                },
            ],
        }
    }
    prev_raw = {
        "error": {
            "code": 429,
            "message": "Daily quota exceeded.",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": (
                                "generativelanguage.googleapis.com/"
                                "generate_content_free_tier_requests"
                            ),
                            "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                            "quotaValue": prev_quota_value,
                        }
                    ],
                }
            ],
        }
    }
    return {
        "error": {
            "message": "Provider returned error",
            "code": 429,
            "metadata": {
                "raw": json.dumps(rpm_raw),
                "provider_name": "Google AI Studio",
                "previous_errors": [
                    {
                        "code": 429,
                        "provider_name": "Google AI Studio",
                        "raw": json.dumps(prev_raw),
                    }
                ],
            },
        }
    }


def _auth_401_body() -> dict[str, Any]:
    return {
        "error": {
            "message": "Invalid API key provided for BYOK provider.",
            "code": 401,
            "metadata": {"provider_name": "Google AI Studio", "is_byok": True},
        }
    }


def _ok_body(text: str = '{"ok": true}') -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1734200000,
        "model": "google/gemini-2.5-flash",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }


def _build_client(
    handler: Any,
    *,
    pacer: GlobalQuotaPacer | None = None,
    cooldown: ModelCooldown | None = None,
    clock: _MutableClock | None = None,
    max_attempts: int = 3,
) -> tuple[LlmClient, openai.AsyncOpenAI]:
    http_client = build_openrouter_http_client(transport=httpx.MockTransport(handler))
    sdk = openai.AsyncOpenAI(
        api_key="sk-or-test-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    cd = cooldown or ModelCooldown(time_func=clock.epoch if clock is not None else None)
    llm = LlmClient(
        sdk,
        cd,
        pacer=pacer,
        max_attempts_required=max_attempts,
        max_attempts_optional=max_attempts,
    )
    return llm, sdk


# ── parse_rate_limit_error ───────────────────────────────────────────────────


def test_parse_rate_limit_error_detects_zero_limit_and_nonzero_limit():
    zero_err = parse_rate_limit_error(
        SimpleNamespace(body=_rpd_429_body(quota_value="0"), response=None),
        seconds_to_midnight=3600.0,
    )
    assert zero_err.kind == "rpd"
    assert zero_err.is_zero_limit is True

    normal_err = parse_rate_limit_error(
        SimpleNamespace(body=_rpd_429_body(quota_value="50"), response=None),
        seconds_to_midnight=3600.0,
    )
    assert normal_err.kind == "rpd"
    assert normal_err.is_zero_limit is False


# ── InMemoryQuotaStore & GlobalQuotaPacer (effective_rpd == 0) ───────────────


@pytest.mark.asyncio
async def test_inmemory_quota_store_effective_rpd_zero_blocks_acquire_and_reserve():
    clock = _MutableClock()
    policy = QuotaPacingPolicy(
        limits={
            QuotaScope("default", "google/gemini-2.5-flash-lite"): QuotaGroupLimit(
                rpm=5, tpm=250_000, rpd=0, max_inflight=1
            )
        }
    )
    store = InMemoryQuotaStore(clock=clock)
    scope = policy.resolve_scope("google/gemini-2.5-flash-lite")

    dec = await store.try_acquire(
        scope=scope,
        model="google/gemini-2.5-flash-lite",
        holder_id="w1",
        policy=policy,
        permit_ttl_s=60.0,
        now=clock(),
    )
    assert dec.granted is False
    assert dec.reason == "rpd_zero_limit"

    res = await store.reserve_task_budget(
        scope=scope,
        task_id="t1",
        required_requests=2,
        policy=policy,
        now=clock(),
    )
    assert res.granted is False
    assert res.reason == "rpd_zero_limit"


@pytest.mark.asyncio
async def test_global_quota_pacer_acquire_all_zero_limit_vs_mixed_rpd():
    clock = _MutableClock()
    # 1) Все модели с rpd=0 -> rpd_zero_limit.
    policy_all_zero = QuotaPacingPolicy(
        limits={
            QuotaScope("default", "google/gemini-2.5-flash-lite"): QuotaGroupLimit(
                rpm=5, tpm=250_000, rpd=0, max_inflight=1
            ),
            QuotaScope("default", "google/gemini-2.5-flash"): QuotaGroupLimit(
                rpm=5, tpm=250_000, rpd=0, max_inflight=1
            ),
        }
    )
    pacer_zero = GlobalQuotaPacer(
        store=InMemoryQuotaStore(clock=clock),
        policy=policy_all_zero,
        cooldown=ModelCooldown(time_func=clock.epoch),
        clock=clock.epoch,
    )
    try:
        res_zero = await pacer_zero.acquire(
            models=["google/gemini-2.5-flash", "google/gemini-2.5-flash-lite"],
            wait_timeout_s=0.05,
            priority="required",
        )
        assert isinstance(res_zero, QuotaAcquireBlocked)
        assert res_zero.block.kind == "rpd_zero_limit"
    finally:
        await pacer_zero.aclose()

    # 2) Смесь [rpd=0, rpd_exhausted] -> восстанавливаемая блокировка rpd_exhausted.
    policy_mixed = QuotaPacingPolicy(
        limits={
            QuotaScope("default", "google/gemini-2.5-flash-lite"): QuotaGroupLimit(
                rpm=5, tpm=250_000, rpd=0, max_inflight=1
            ),
            QuotaScope("default", "google/gemini-2.5-flash"): QuotaGroupLimit(
                rpm=5, tpm=250_000, rpd=10, max_inflight=1
            ),
        }
    )
    pacer_mixed = GlobalQuotaPacer(
        store=InMemoryQuotaStore(clock=clock),
        policy=policy_mixed,
        cooldown=ModelCooldown(time_func=clock.epoch),
        clock=clock.epoch,
    )
    try:
        await pacer_mixed.record_block(
            model="google/gemini-2.5-flash",
            blocked_until=(clock() + timedelta(hours=6)).timestamp(),
            kind="rpd",
        )
        res_mixed = await pacer_mixed.acquire(
            models=["google/gemini-2.5-flash-lite", "google/gemini-2.5-flash"],
            wait_timeout_s=0.05,
            priority="required",
        )
        assert isinstance(res_mixed, QuotaAcquireBlocked)
        assert res_mixed.block.kind in ("rpd", "rpd_exhausted")
    finally:
        await pacer_mixed.aclose()


# ── LlmClient.call & reserve_task_budget через реальный AsyncOpenAI + MockTransport ──


@pytest.mark.asyncio
async def test_llm_client_required_vs_optional_rpd_deferrable():
    clock = _MutableClock()

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=_rpd_429_body(quota_value="50"))

    policy = QuotaPacingPolicy(
        limits={
            QuotaScope("default", "google/gemini-2.5-flash"): QuotaGroupLimit(
                rpm=5, tpm=250_000, rpd=50, max_inflight=1
            )
        }
    )
    cd = ModelCooldown(time_func=clock.epoch)
    pacer = GlobalQuotaPacer(
        store=InMemoryQuotaStore(clock=clock), policy=policy, cooldown=cd, clock=clock.epoch
    )
    llm, sdk = _build_client(handler, pacer=pacer, clock=clock, max_attempts=2)
    try:
        with (
            llm_operation(stage="render", work_unit="section:0", optional=False),
            pytest.raises(LlmCallError) as req_exc,
        ):
            await llm.call("prompt", models=["google/gemini-2.5-flash"])
        assert req_exc.value.rpd_deferrable is True
        assert req_exc.value.outcome == "quota_blocked"
        assert req_exc.value.quota_scope is not None

        with (
            llm_operation(stage="frames_qc", work_unit="batch:0", optional=True),
            pytest.raises(LlmCallError) as opt_exc,
        ):
            await llm.call("prompt", models=["google/gemini-2.5-flash"])
        assert opt_exc.value.rpd_deferrable is False
    finally:
        await sdk.close()
        await pacer.aclose()


@pytest.mark.asyncio
async def test_llm_client_zero_limit_and_byok_auth_are_not_deferrable():
    clock = _MutableClock()

    def zero_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=_rpd_429_body(quota_value="0"))

    llm_z, sdk_z = _build_client(zero_handler, clock=clock, max_attempts=2)
    try:
        with (
            llm_operation(stage="split_topics", work_unit="lecture", optional=False),
            pytest.raises(LlmCallError) as exc_z,
        ):
            await llm_z.call(
                "prompt",
                models=["google/gemini-2.5-flash-lite", "google/gemini-2.5-flash"],
            )
        assert exc_z.value.rpd_deferrable is False
        assert exc_z.value.outcome == "rpd_zero_limit"
    finally:
        await sdk_z.close()

    def auth_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json=_auth_401_body())

    llm_a, sdk_a = _build_client(auth_handler, clock=clock, max_attempts=2)
    try:
        with (
            llm_operation(stage="split_topics", work_unit="lecture", optional=False),
            pytest.raises(LlmCallError) as exc_a,
        ):
            await llm_a.call("prompt", models=["google/gemini-2.5-flash"])
        assert exc_a.value.rpd_deferrable is False
        assert exc_a.value.outcome == "auth_error"
    finally:
        await sdk_a.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_order",
    [
        ["google/gemini-2.5-flash-lite", "google/gemini-2.5-flash"],
        ["google/gemini-2.5-flash", "google/gemini-2.5-flash-lite"],
    ],
)
async def test_llm_client_mixed_rpd_and_zero_limit_is_order_independent_deferrable(
    model_order: list[str],
):
    clock = _MutableClock()

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["model"] == "google/gemini-2.5-flash-lite":
            return httpx.Response(429, json=_rpd_429_body(quota_value="50"))
        return httpx.Response(429, json=_rpd_429_body(quota_value="0"))

    policy = QuotaPacingPolicy(
        limits={
            QuotaScope("default", "google/gemini-2.5-flash-lite"): QuotaGroupLimit(
                rpm=5, tpm=250_000, rpd=50, max_inflight=1
            ),
            QuotaScope("default", "google/gemini-2.5-flash"): QuotaGroupLimit(
                rpm=5, tpm=250_000, rpd=50, max_inflight=1
            ),
        }
    )
    cd = ModelCooldown(time_func=clock.epoch)
    pacer = GlobalQuotaPacer(
        store=InMemoryQuotaStore(clock=clock), policy=policy, cooldown=cd, clock=clock.epoch
    )
    # Даже при max_attempts=2 (исчерпание попыток до следующего acquire) откладывание сохраняется.
    llm, sdk = _build_client(handler, pacer=pacer, clock=clock, max_attempts=2)
    try:
        with (
            llm_operation(stage="render", work_unit="section:0", optional=False),
            pytest.raises(LlmCallError) as exc_info,
        ):
            await llm.call("prompt", models=model_order)
        assert exc_info.value.rpd_deferrable is True
        assert exc_info.value.outcome == "quota_blocked"
        assert exc_info.value.quota_kind in ("rpd", "rpd_exhausted")
    finally:
        await sdk.close()
        await pacer.aclose()


@pytest.mark.asyncio
async def test_llm_client_exhausted_attempts_with_preblocked_primary_still_defers():
    clock = _MutableClock()

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=_rpd_429_body(quota_value="50"))

    policy = QuotaPacingPolicy(
        limits={
            QuotaScope("default", "google/gemini-2.5-flash-lite"): QuotaGroupLimit(
                rpm=5, tpm=250_000, rpd=50, max_inflight=1
            ),
            QuotaScope("default", "google/gemini-2.5-flash"): QuotaGroupLimit(
                rpm=5, tpm=250_000, rpd=50, max_inflight=1
            ),
        }
    )
    cd = ModelCooldown(time_func=clock.epoch)
    pacer = GlobalQuotaPacer(
        store=InMemoryQuotaStore(clock=clock), policy=policy, cooldown=cd, clock=clock.epoch
    )
    # Основная модель уже заблокирована по RPD (например, предыдущей секцией), а на резервной
    # осталась ровно 1 попытка -> цикл завершится по remaining_attempts == 0 без нового acquire.
    await pacer.record_block(
        model="google/gemini-2.5-flash-lite",
        blocked_until=(clock() + timedelta(hours=6)).timestamp(),
        kind="rpd",
    )
    llm, sdk = _build_client(handler, pacer=pacer, clock=clock, max_attempts=1)
    try:
        with (
            llm_operation(stage="render", work_unit="section:1", optional=False),
            pytest.raises(LlmCallError) as exc_info,
        ):
            await llm.call(
                "prompt",
                models=["google/gemini-2.5-flash-lite", "google/gemini-2.5-flash"],
            )
        assert exc_info.value.rpd_deferrable is True
        assert exc_info.value.outcome == "quota_blocked"
    finally:
        await sdk.close()
        await pacer.aclose()


@pytest.mark.asyncio
async def test_llm_client_previous_errors_zero_limit_is_not_treated_as_recoverable_rpd():
    clock = _MutableClock()

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=_rpm_429_body_with_prev_rpd(prev_quota_value="0"))

    llm, sdk = _build_client(handler, clock=clock, max_attempts=1)
    try:
        with (
            llm_operation(stage="render", work_unit="section:0", optional=False),
            pytest.raises(LlmCallError) as exc_info,
        ):
            await llm.call("prompt", models=["google/gemini-2.5-flash"])
        assert exc_info.value.rpd_deferrable is False
        assert exc_info.value.quota_kind == "rpm"
    finally:
        await sdk.close()


@pytest.mark.asyncio
async def test_llm_client_reserve_task_budget_zero_limit_vs_exhausted():
    clock = _MutableClock()
    policy = QuotaPacingPolicy(
        limits={
            QuotaScope("default", "google/gemini-2.5-flash-lite"): QuotaGroupLimit(
                rpm=5, tpm=250_000, rpd=0, max_inflight=1
            ),
            QuotaScope("default", "google/gemini-2.5-flash"): QuotaGroupLimit(
                rpm=5, tpm=250_000, rpd=2, max_inflight=1
            ),
        }
    )
    cd = ModelCooldown(time_func=clock.epoch)
    pacer = GlobalQuotaPacer(
        store=InMemoryQuotaStore(clock=clock), policy=policy, cooldown=cd, clock=clock.epoch
    )
    llm, sdk = _build_client(
        lambda _r: httpx.Response(200, json=_ok_body()), pacer=pacer, clock=clock
    )
    try:
        with pytest.raises(LlmCallError) as zero_exc:
            await llm.reserve_task_budget(
                task_id="t-zero", models=["google/gemini-2.5-flash-lite"], required_requests=1
            )
        assert zero_exc.value.rpd_deferrable is False
        assert zero_exc.value.outcome == "rpd_zero_limit"

        with pytest.raises(LlmCallError) as exh_exc:
            await llm.reserve_task_budget(
                task_id="t-exh",
                models=["google/gemini-2.5-flash-lite", "google/gemini-2.5-flash"],
                required_requests=5,
            )
        assert exh_exc.value.rpd_deferrable is True
        assert exh_exc.value.outcome == "quota_blocked"
    finally:
        await sdk.close()
        await pacer.aclose()


def test_extract_deferrable_rpd_error_rejects_mixed_non_rpd_exception_group():
    rpd_err = LlmCallError(
        "rpd",
        outcome="quota_blocked",
        quota_kind="rpd",
        rpd_deferrable=True,
    )
    mixed_group = ExceptionGroup("mixed", [rpd_err, ValueError("fatal bug")])
    assert _extract_deferrable_rpd_error(mixed_group) is None

    pure_rpd_group = ExceptionGroup("rpd", [rpd_err])
    assert _extract_deferrable_rpd_error(pure_rpd_group) is rpd_err


@pytest.mark.asyncio
async def test_llm_client_non_rpd_503_with_full_own_rpd_reservation_is_not_deferrable():
    """При полном собственном RPD-резерве (used + reserved == rpd) 503 не маскируется под RPD."""
    clock = _MutableClock()

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "Service temporarily unavailable"}})

    policy = QuotaPacingPolicy(
        limits={
            QuotaScope("default", "google/gemini-2.5-flash"): QuotaGroupLimit(
                rpm=None, tpm=250_000, rpd=3, max_inflight=2
            )
        }
    )
    cd = ModelCooldown(time_func=clock.epoch)
    pacer = GlobalQuotaPacer(
        store=InMemoryQuotaStore(clock=clock), policy=policy, cooldown=cd, clock=clock.epoch
    )
    llm, sdk = _build_client(handler, pacer=pacer, clock=clock, max_attempts=2)
    try:
        await llm.reserve_task_budget(
            task_id="task-full-rpd",
            models=["google/gemini-2.5-flash"],
            required_requests=3,
        )
        with (
            bind_task_telemetry("task-full-rpd"),
            llm_operation(stage="render", work_unit="section:0", optional=False),
            pytest.raises(LlmCallError) as exc_info,
        ):
            await llm.call("prompt", models=["google/gemini-2.5-flash"])
        assert exc_info.value.rpd_deferrable is False
        assert exc_info.value.outcome != "quota_blocked"
    finally:
        await sdk.close()
        await pacer.aclose()
