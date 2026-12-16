from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import openai
import pytest

from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.domain.exceptions import LlmCallError
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.quota_pacer import AcquiredPermit, GlobalQuotaPacer
from lecturelog.infrastructure.llm.quota_store import InMemoryQuotaStore
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    llm_operation,
)


class _VirtualClock:
    def __init__(self, start_epoch: float = 1_700_000_000.0) -> None:
        self.mono = 0.0
        self.epoch = start_epoch

    def monotonic(self) -> float:
        return self.mono

    def wall(self) -> float:
        return self.epoch

    def dt(self) -> datetime:
        return datetime.fromtimestamp(self.epoch, tz=UTC)

    def advance(self, seconds: float) -> None:
        self.mono += seconds
        self.epoch += seconds

    async def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self.advance(seconds)
        await asyncio.sleep(0)


def _ok_resp(text: str = "ok") -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                native_finish_reason="STOP",
                error=None,
                message=SimpleNamespace(content=text),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, is_byok=True),
        error=None,
    )


def _make_rate_limit_error(retry_delay: str = "10s", quota_id: str = "PerMinute") -> Exception:
    raw = json.dumps(
        {
            "error": {
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": quota_id}],
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": retry_delay,
                    },
                ]
            }
        }
    )
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp = httpx.Response(429, request=req, json={"error": {"metadata": {"raw": raw}}})
    return openai.RateLimitError("rate limited", response=resp, body=resp.json())


def _make_byok_401_error() -> Exception:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    body = {
        "error": {
            "code": 401,
            "message": "Invalid BYOK key",
            "metadata": {"is_byok": True, "provider_name": "Google AI Studio"},
        }
    }
    resp = httpx.Response(401, request=req, json=body)
    return openai.AuthenticationError("byok rejected", response=resp, body=body)


def _make_503_error() -> Exception:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp = httpx.Response(503, request=req, json={"error": {"code": 503, "message": "overloaded"}})
    return openai.InternalServerError("overloaded", response=resp, body=resp.json())


@pytest.mark.asyncio
async def test_round_robin_fairness_without_starvation():
    policy = QuotaPacingPolicy(
        global_max_inflight=1,
        limits={QuotaScope("default", "gemini-3.6-flash"): QuotaGroupLimit(rpm=6000.0)},
    )
    store = InMemoryQuotaStore()
    cd = ModelCooldown()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cd,
        heartbeat_interval_s=None,
        poll_interval_s=0.01,
    )

    # Занимаем единственный слот, чтобы выстроить очередь из двух задач.
    holder = await pacer.acquire(["google/gemini-3.6-flash"], task_id="seed")
    assert isinstance(holder, AcquiredPermit)

    served_order: list[str] = []

    async def _worker(task_id: str, count: int) -> None:
        for _ in range(count):
            lease = await pacer.acquire(["google/gemini-3.6-flash"], task_id=task_id)
            assert isinstance(lease, AcquiredPermit)
            served_order.append(task_id)
            await asyncio.sleep(0.005)
            await pacer.release(lease, outcome="ok")

    t_a = asyncio.create_task(_worker("task-A", 3))
    t_b = asyncio.create_task(_worker("task-B", 3))
    await asyncio.sleep(0.01)

    snap_mid = pacer.diagnostics_snapshot()
    assert snap_mid.queue_depth >= 2
    assert snap_mid.active_inflight == 1

    await pacer.release(holder, outcome="ok")
    await asyncio.gather(t_a, t_b)

    assert len(served_order) == 6
    assert served_order.count("task-A") == 3
    assert served_order.count("task-B") == 3
    # Строгое чередование без голодания: ни одна задача не получает 3 слота подряд.
    for i in range(0, 6, 2):
        assert {served_order[i], served_order[i + 1]} == {"task-A", "task-B"}


@pytest.mark.asyncio
async def test_independent_groups_do_not_head_of_line_block():
    policy = QuotaPacingPolicy(
        global_max_inflight=2,
        scarce_max_inflight=1,
        limits={
            QuotaScope("default", "gemini-3.8-flash"): QuotaGroupLimit(rpm=600.0, scarce=True),
            QuotaScope("default", "gemini-3.6-flash"): QuotaGroupLimit(rpm=600.0),
        },
    )
    store = InMemoryQuotaStore()
    cd = ModelCooldown()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cd,
        heartbeat_interval_s=None,
        poll_interval_s=0.01,
    )

    # Занимаем дефицитную модель (scarce=1), глобально занят 1 из 2 слотов.
    scarce_holder = await pacer.acquire(["google/gemini-3.8-flash"], task_id="task-scarce-1")
    assert isinstance(scarce_holder, AcquiredPermit)

    # task-scarce-2 встаёт первым в очередь на дефицитную модель и ждёт.
    waiter_scarce = asyncio.create_task(
        pacer.acquire(["google/gemini-3.8-flash"], task_id="task-scarce-2")
    )
    await asyncio.sleep(0.01)
    assert not waiter_scarce.done()

    # task-flash просит независимую группу gemini-3.6-flash — проходит немедленно,
    # не блокируясь головой очереди task-scarce-2.
    flash_lease = await asyncio.wait_for(
        pacer.acquire(["google/gemini-3.6-flash"], task_id="task-flash"),
        timeout=0.5,
    )
    assert isinstance(flash_lease, AcquiredPermit)
    assert flash_lease.model == "google/gemini-3.6-flash"
    assert not waiter_scarce.done()

    await pacer.release(flash_lease, outcome="ok")
    await pacer.release(scarce_holder, outcome="ok")
    scarce_lease_2 = await asyncio.wait_for(waiter_scarce, timeout=0.5)
    assert isinstance(scarce_lease_2, AcquiredPermit)
    await pacer.release(scarce_lease_2, outcome="ok")


@pytest.mark.asyncio
async def test_unconfigured_scope_diagnosed_with_warning_and_no_secrets(caplog):
    policy = QuotaPacingPolicy(default_project_group="proj-unconf", global_max_inflight=2)
    store = InMemoryQuotaStore()
    cd = ModelCooldown()
    telemetry = RouterTelemetryRegistry()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cd,
        telemetry=telemetry,
        heartbeat_interval_s=None,
    )

    with (
        caplog.at_level(logging.WARNING, logger="lecturelog.infrastructure.llm.quota_pacer"),
        bind_task_telemetry("task-unconf-1", telemetry),
        llm_operation(stage="render", work_unit="sec-1", sink=telemetry) as op,
    ):
        lease = await pacer.acquire(
            ["google/gemini-3.6-flash"],
            task_id="task-unconf-1",
            stage="render",
            operation=op,
        )
        assert isinstance(lease, AcquiredPermit)
        await pacer.release(lease, outcome="ok")

    snap = pacer.diagnostics_snapshot()
    assert snap.unconfigured_scopes == ("proj-unconf::gemini-3.6-flash",)
    assert any("Лимит квоты не настроен" in rec.message for rec in caplog.records)
    assert all("sk-or-" not in rec.message for rec in caplog.records)

    events = telemetry.events_for("task-unconf-1")
    assert any(ev.event_type == "quota_limit_unconfigured" for ev in events)
    assert any(ev.event_type == "quota_pacing" for ev in events)

    # task_id никогда не попадает в метки метрик.
    metrics_json = json.dumps(telemetry.metrics_snapshot().to_dict(), ensure_ascii=False)
    assert "task-unconf-1" not in metrics_json
    assert "quota_limit_unconfigured_total" in metrics_json


@pytest.mark.asyncio
async def test_llm_client_cancel_while_waiting_consumes_zero_attempts():
    policy = QuotaPacingPolicy(
        global_max_inflight=1,
        limits={QuotaScope("default", "gemini-3.6-flash"): QuotaGroupLimit(rpm=600.0)},
    )
    store = InMemoryQuotaStore()
    cd = ModelCooldown()
    telemetry = RouterTelemetryRegistry()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cd,
        telemetry=telemetry,
        heartbeat_interval_s=None,
        poll_interval_s=0.01,
    )

    # Занимаем единственный слот, чтобы LlmClient.call встал в очередь.
    blocker = await pacer.acquire(["google/gemini-3.6-flash"], task_id="blocker")
    assert isinstance(blocker, AcquiredPermit)

    http_calls = 0

    class _CountingOpenAI:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **_kwargs):
            nonlocal http_calls
            http_calls += 1
            return _ok_resp("should-not-run")

    client = LlmClient(_CountingOpenAI(), cd, telemetry=telemetry, pacer=pacer)

    async def _run_waiting_call() -> None:
        with (
            bind_task_telemetry("task-cancel-wait", telemetry),
            llm_operation(stage="render", work_unit="sec-1", sink=telemetry),
        ):
            await client.call("hello", ["google/gemini-3.6-flash"])

    task = asyncio.create_task(_run_waiting_call())
    await asyncio.sleep(0.02)
    assert pacer.diagnostics_snapshot().queue_depth == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert http_calls == 0
    summary = telemetry.summary_for("task-cancel-wait")
    assert summary.router_http_attempts == 0
    assert pacer.diagnostics_snapshot().queue_depth == 0

    await pacer.release(blocker, outcome="ok")
    assert (await store.active_counts()).global_inflight == 0


@pytest.mark.asyncio
async def test_llm_client_retry_acquires_new_permit_and_no_burst_after_pause():
    clock = _VirtualClock()
    # 10 RPM * 0.8 = 8 RPM -> шаг 7.5 с между всеми стартами, включая повторы.
    policy = QuotaPacingPolicy(
        rpm_utilization=0.8,
        global_max_inflight=2,
        limits={QuotaScope("default", "gemini-3.6-flash"): QuotaGroupLimit(rpm=10.0)},
    )
    store = InMemoryQuotaStore(clock=clock.dt)
    cd = ModelCooldown(time_func=clock.wall, sleep_func=clock.sleep)
    telemetry = RouterTelemetryRegistry()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cd,
        telemetry=telemetry,
        heartbeat_interval_s=None,
        clock=clock.monotonic,
        wall_clock=clock.wall,
        sleep=clock.sleep,
    )

    start_times: list[float] = []
    outcomes = [_make_503_error(), _ok_resp("recovered"), _ok_resp("after-pause")]

    class _FakeOpenAI:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **_kwargs):
            start_times.append(clock.monotonic())
            item = outcomes.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    client = LlmClient(
        _FakeOpenAI(),
        cd,
        telemetry=telemetry,
        pacer=pacer,
        clock=clock.monotonic,
        sleep=clock.sleep,
        jitter=lambda: 0.5,
    )

    # 1-й вызов: 503 (backoff 2с), повтор всё равно ждёт шаг темпа (7.5с от t=0).
    res1 = await client.call("p1", ["google/gemini-3.6-flash"])
    assert res1 == "recovered"
    assert len(start_times) == 2
    assert start_times[1] - start_times[0] >= 7.5 - 1e-6

    # Длинная пауза (120 с): после паузы 2 запроса идут равномерно, без всплеска.
    clock.advance(120.0)
    outcomes.append(_ok_resp("second-after-pause"))
    r2 = await client.call("p2", ["google/gemini-3.6-flash"])
    r3 = await client.call("p3", ["google/gemini-3.6-flash"])
    assert (r2, r3) == ("after-pause", "second-after-pause")
    assert start_times[3] - start_times[2] >= 7.5 - 1e-6
    assert (await store.active_counts()).global_inflight == 0


@pytest.mark.asyncio
async def test_llm_client_propagates_429_byok_401_and_circuit_open_blocks_to_pacer():
    clock = _VirtualClock()
    policy = QuotaPacingPolicy(
        global_max_inflight=2,
        limits={
            QuotaScope("default", "gemini-3.6-flash"): QuotaGroupLimit(rpm=60.0),
            QuotaScope("default", "gemini-3.8-flash"): QuotaGroupLimit(rpm=60.0),
            QuotaScope("default", "gemini-3.5-flash-lite"): QuotaGroupLimit(rpm=60.0),
        },
        model_aliases={"google/gemini-3.6-flash-001": "gemini-3.6-flash"},
    )
    store = InMemoryQuotaStore(clock=clock.dt)
    cd = ModelCooldown(
        time_func=clock.wall,
        sleep_func=clock.sleep,
        overload_threshold=2,
        overload_cooldown_s=60.0,
    )
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cd,
        heartbeat_interval_s=None,
        clock=clock.monotonic,
        wall_clock=clock.wall,
        sleep=clock.sleep,
    )

    # 1) 429 на google/gemini-3.6-flash распространяется в store и блокирует алиас -001.
    outcomes_1: list[object] = [_make_rate_limit_error("30s"), _ok_resp("fallback")]

    class _SeqOpenAI:
        def __init__(self, seq: list[object]) -> None:
            self._seq = seq
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **_kwargs):
            item = self._seq.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    client1 = LlmClient(
        _SeqOpenAI(outcomes_1),
        cd,
        pacer=pacer,
        clock=clock.monotonic,
        sleep=clock.sleep,
        jitter=lambda: 0.5,
    )
    assert (
        await client1.call("p", ["google/gemini-3.6-flash", "google/gemini-3.8-flash"])
        == "fallback"
    )
    blk_429 = await store.get_block(QuotaScope("default", "gemini-3.6-flash"))
    assert blk_429 is not None and blk_429.blocked_kind == "rpm"

    # Независимый pacer с чистым ModelCooldown, но общим store, видит блок для алиаса.
    pacer_other_proc = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=ModelCooldown(time_func=clock.wall, sleep_func=clock.sleep),
        heartbeat_interval_s=None,
        clock=clock.monotonic,
        wall_clock=clock.wall,
        sleep=clock.sleep,
    )
    client_other = LlmClient(
        _SeqOpenAI([_ok_resp("unused")]),
        ModelCooldown(time_func=clock.wall, sleep_func=clock.sleep),
        pacer=pacer_other_proc,
        clock=clock.monotonic,
        sleep=clock.sleep,
        operation_deadline_s=5.0,
    )
    with pytest.raises(LlmCallError) as exc_info:
        await client_other.call("p", ["google/gemini-3.6-flash-001"])
    assert exc_info.value.outcome == "quota_blocked"
    assert exc_info.value.attempts_used == 0

    # 2) BYOK 401 распространяется в store (пропускаем шаг темпа после предыдущего вызова 3.8).
    clock.advance(2.0)
    client2 = LlmClient(
        _SeqOpenAI([_make_byok_401_error(), _ok_resp("lite-ok")]),
        cd,
        pacer=pacer,
        clock=clock.monotonic,
        sleep=clock.sleep,
    )
    assert (
        await client2.call("p", ["google/gemini-3.8-flash", "google/gemini-3.5-flash-lite"])
        == "lite-ok"
    )
    blk_byok = await store.get_block(QuotaScope("default", "gemini-3.8-flash"))
    assert blk_byok is not None and blk_byok.blocked_kind == "byok_auth"

    # 3) Серия 503 (threshold=2) открывает circuit breaker и пишет upstream_5xx в store.
    client3 = LlmClient(
        _SeqOpenAI([_make_503_error(), _make_503_error()]),
        cd,
        pacer=pacer,
        clock=clock.monotonic,
        sleep=clock.sleep,
        jitter=lambda: 0.5,
        max_attempts_required=2,
    )
    with pytest.raises(LlmCallError):
        await client3.call("p", ["google/gemini-3.5-flash-lite"])
    blk_503 = await store.get_block(QuotaScope("default", "gemini-3.5-flash-lite"))
    assert blk_503 is not None and blk_503.blocked_kind == "upstream_5xx"


@pytest.mark.asyncio
async def test_pacer_heartbeat_retries_transient_errors_and_stops_on_false() -> None:
    store = InMemoryQuotaStore()
    scope = QuotaScope("default", "gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        global_max_inflight=2,
        limits={scope: QuotaGroupLimit(rpm=60.0)},
    )
    cd = ModelCooldown()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cd,
        permit_ttl_s=0.4,
        heartbeat_interval_s=0.04,
    )

    calls = 0
    orig_renew = store.renew_permit

    async def flaky_renew(permit_id: str, **kwargs):
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise RuntimeError("transient db error")
        if calls == 3:
            return await orig_renew(permit_id, **kwargs)
        return False

    store.renew_permit = flaky_renew  # type: ignore[method-assign]

    acquired = await pacer.acquire(["google/gemini-3.6-flash"])
    assert isinstance(acquired, AcquiredPermit)
    try:
        # Ждём 2 временных сбоя, 1 успешное продление и 1 возврат False -> остановка.
        for _ in range(40):
            if calls >= 4:
                break
            await asyncio.sleep(0.02)
        assert calls >= 4
        hb = pacer._heartbeats.get(acquired.permit.permit_id)
        if hb is not None:
            await asyncio.wait_for(hb, timeout=1.0)
        calls_after_stop = calls
        await asyncio.sleep(0.08)
        assert calls == calls_after_stop
    finally:
        await pacer.release(acquired, outcome="ok")
        await pacer.aclose()


@pytest.mark.asyncio
async def test_pacer_scope_cache_and_explicit_rpm_jitter() -> None:
    clock = _VirtualClock()
    store = InMemoryQuotaStore(clock=clock.dt)
    scope = QuotaScope("default", "gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        global_max_inflight=4,
        limits={scope: QuotaGroupLimit(rpm=60.0)},
    )
    cd = ModelCooldown(time_func=clock.wall, sleep_func=clock.sleep)
    await cd.mark_rate_limited("google/gemini-3.6-flash", 10.0, kind="rpm")

    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cd,
        clock=clock.monotonic,
        wall_clock=clock.wall,
        sleep=clock.sleep,
        jitter=lambda: 0.5,
        heartbeat_interval_s=None,
    )
    start_mono = clock.monotonic()
    acquired = await pacer.acquire(["google/gemini-3.6-flash"])
    assert isinstance(acquired, AcquiredPermit)
    # 10.0 + min(0.5, 10.0 * 0.15) * 0.5 = 10.25
    assert clock.monotonic() - start_mono == pytest.approx(10.25)
    await pacer.release(acquired, outcome="ok")
    await pacer.aclose()


@pytest.mark.asyncio
async def test_pacer_scope_cache_deduplicates_db_calls_in_single_pass() -> None:
    store = InMemoryQuotaStore()
    scope = QuotaScope("default", "gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        global_max_inflight=4,
        scarce_max_inflight=1,
        limits={scope: QuotaGroupLimit(rpm=5.0, max_inflight=1)},
    )
    cd = ModelCooldown()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cd,
        poll_interval_s=0.05,
        heartbeat_interval_s=None,
    )

    try_calls = 0
    orig_try = store.try_acquire

    async def counting_try(**kwargs):
        nonlocal try_calls
        try_calls += 1
        return await orig_try(**kwargs)

    store.try_acquire = counting_try  # type: ignore[method-assign]

    first = await pacer.acquire(["google/gemini-3.6-flash"], task_id="t0")
    assert isinstance(first, AcquiredPermit)
    try_calls = 0

    waiters = [
        asyncio.create_task(
            pacer.acquire(["google/gemini-3.6-flash"], task_id=f"t{i}", wait_timeout_s=0.08)
        )
        for i in range(1, 7)
    ]
    await asyncio.sleep(0.02)
    # Все 6 ожидающих за один непродуктивный цикл делят кеш scope_inflight и _next_poll_mono,
    # а не бьют в store по 6 раз на каждый проход.
    assert try_calls <= 6

    for w in waiters:
        w.cancel()
    await asyncio.gather(*waiters, return_exceptions=True)
    await pacer.release(first, outcome="ok")
    await pacer.aclose()


@pytest.mark.asyncio
async def test_pacer_wake_listener_recovers_after_connect_failure_and_closed_conn() -> None:
    base_store = InMemoryQuotaStore()
    scope = QuotaScope("default", "gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        global_max_inflight=4,
        scarce_max_inflight=1,
        limits={scope: QuotaGroupLimit(rpm=60000.0, max_inflight=1)},
    )

    class _FlakyWakeStore:
        def __init__(self, inner: InMemoryQuotaStore) -> None:
            self._inner = inner
            self.ensure_calls = 0
            self.remove_calls = 0
            self.active = False
            self._outcomes: list[bool] = [False, True, True]

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def is_wake_listener_active(self) -> bool:
            return self.active

        async def ensure_wake_listener(self, _cb) -> bool:
            self.ensure_calls += 1
            ok = self._outcomes.pop(0) if self._outcomes else True
            self.active = ok
            return ok

        async def remove_wake_listener(self, _cb) -> None:
            self.remove_calls += 1
            self.active = False

    store = _FlakyWakeStore(base_store)
    pacer = GlobalQuotaPacer(
        store=store,  # type: ignore[arg-type]
        policy=policy,
        cooldown=ModelCooldown(),
        poll_interval_s=0.01,
        heartbeat_interval_s=None,
    )

    # 1) Первая попытка ensure_wake_listener возвращает False -> повторная попытка НЕ заблокирована
    # и при следующем цикле ожидания подписка успешно восстанавливается.
    first = await pacer.acquire(["google/gemini-3.6-flash"], task_id="t1")
    assert isinstance(first, AcquiredPermit)

    waiter1 = asyncio.create_task(
        pacer.acquire(["google/gemini-3.6-flash"], task_id="t2", wait_timeout_s=0.5)
    )
    deadline = asyncio.get_running_loop().time() + 0.5
    while store.ensure_calls < 2 and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
    assert store.ensure_calls == 2
    assert pacer._wake_listener_registered is True
    assert store.active is True

    await pacer.release(first, outcome="ok")
    second = await waiter1
    assert isinstance(second, AcquiredPermit)

    # 2) Имитируем обрыв LISTEN-соединения: следующий ожидающий замечает
    # is_wake_listener_active=False и заново вызывает ensure_wake_listener.
    store.active = False
    waiter2 = asyncio.create_task(
        pacer.acquire(["google/gemini-3.6-flash"], task_id="t3", wait_timeout_s=0.5)
    )
    deadline2 = asyncio.get_running_loop().time() + 0.5
    while store.ensure_calls < 3 and asyncio.get_running_loop().time() < deadline2:
        await asyncio.sleep(0.01)
    assert store.ensure_calls == 3
    assert store.active is True
    assert pacer._wake_listener_registered is True

    await pacer.release(second, outcome="ok")
    third = await waiter2
    assert isinstance(third, AcquiredPermit)
    await pacer.release(third, outcome="ok")
    await pacer.aclose()
    assert store.remove_calls == 1
