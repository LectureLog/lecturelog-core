from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.infrastructure.llm.quota_store import InMemoryQuotaStore, PostgresQuotaStore
from lecturelog.infrastructure.persistence.orm import Base


class _MutableClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 15, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture(params=["memory", "sqlite"])
async def store_and_clock(request, tmp_path: Path):
    clock = _MutableClock()
    if request.param == "memory":
        yield InMemoryQuotaStore(clock=clock), clock
        return
    db_path = tmp_path / "quota_store.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        yield PostgresQuotaStore(session_factory=session_factory, clock=clock), clock
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrency_limits_global_scarce_and_unconfigured(store_and_clock):
    store, _clock = store_and_clock
    flash = QuotaScope("proj", "gemini-3.6-flash")
    scarce = QuotaScope("proj", "gemini-3.8-flash")
    unconf = QuotaScope("proj", "gemini-3.5-flash-lite")

    policy = QuotaPacingPolicy(
        default_project_group="proj",
        global_max_inflight=2,
        scarce_max_inflight=1,
        unconfigured_max_inflight=1,
        limits={
            flash: QuotaGroupLimit(rpm=120.0),
            scarce: QuotaGroupLimit(rpm=120.0, scarce=True),
        },
    )

    # Дефицитная модель допускает максимум 1 одновременный запрос.
    d1 = await store.try_acquire(
        scope=scarce,
        model="google/gemini-3.8-flash",
        holder_id="w1",
        policy=policy,
        permit_ttl_s=30.0,
    )
    assert d1.granted and d1.permit is not None
    assert d1.global_inflight == 1 and d1.scope_inflight == 1

    d2 = await store.try_acquire(
        scope=scarce,
        model="google/gemini-3.8-flash",
        holder_id="w2",
        policy=policy,
        permit_ttl_s=30.0,
    )
    assert not d2.granted
    assert d2.reason == "scope_inflight"

    # Независимая модель flash может занять второй глобальный слот.
    d3 = await store.try_acquire(
        scope=flash,
        model="google/gemini-3.6-flash",
        holder_id="w2",
        policy=policy,
        permit_ttl_s=30.0,
    )
    assert d3.granted and d3.permit is not None
    assert d3.global_inflight == 2

    # Третий запрос упирается в global_max_inflight=2 даже для другой области.
    d4 = await store.try_acquire(
        scope=unconf,
        model="google/gemini-3.5-flash-lite",
        holder_id="w3",
        policy=policy,
        permit_ttl_s=30.0,
    )
    assert not d4.granted
    assert d4.reason == "global_inflight"

    # Освобождаем оба слота и проверяем, что ненастроенная область ограничена 1 inflight.
    assert await store.release_permit(d1.permit.permit_id, holder_id="w1", outcome="ok")
    assert await store.release_permit(d3.permit.permit_id, holder_id="w2", outcome="ok")
    assert not await store.release_permit(d3.permit.permit_id, holder_id="w2", outcome="ok")

    u1 = await store.try_acquire(
        scope=unconf,
        model="google/gemini-3.5-flash-lite",
        holder_id="w3",
        policy=policy,
        permit_ttl_s=30.0,
    )
    assert u1.granted and u1.permit is not None
    u2 = await store.try_acquire(
        scope=unconf,
        model="google/gemini-3.5-flash-lite",
        holder_id="w4",
        policy=policy,
        permit_ttl_s=30.0,
    )
    assert not u2.granted
    assert u2.reason == "scope_inflight"


@pytest.mark.asyncio
async def test_uniform_pacing_no_burst_after_idle_and_rolling_rpm_window(store_and_clock):
    store, clock = store_and_clock
    scope = QuotaScope("default", "gemini-3.6-flash")
    # 10 RPM * 0.8 = 8.0 effective RPM -> шаг 7.5 с, окно 60 с допускает <= 8 запросов.
    policy = QuotaPacingPolicy(
        rpm_utilization=0.8,
        global_max_inflight=2,
        limits={scope: QuotaGroupLimit(rpm=10.0)},
    )

    first = await store.try_acquire(
        scope=scope, model="google/gemini-3.6-flash", holder_id="w1", policy=policy, permit_ttl_s=30
    )
    assert first.granted and first.permit is not None
    await store.release_permit(first.permit.permit_id, holder_id="w1")

    # Сразу второй запрос запрещён по равномерному шагу 7.5 с.
    too_early = await store.try_acquire(
        scope=scope, model="google/gemini-3.6-flash", holder_id="w1", policy=policy, permit_ttl_s=30
    )
    assert not too_early.granted
    assert too_early.reason == "pacing"
    assert too_early.wait_seconds == pytest.approx(7.5)

    # Долгий простой (5 минут): после простоя стартует 1 запрос, и сразу следующий
    # снова ждёт полные 7.5 с (всплеск не накапливается).
    clock.advance(300.0)
    after_idle = await store.try_acquire(
        scope=scope, model="google/gemini-3.6-flash", holder_id="w1", policy=policy, permit_ttl_s=30
    )
    assert after_idle.granted and after_idle.permit is not None
    await store.release_permit(after_idle.permit.permit_id, holder_id="w1")

    burst_check = await store.try_acquire(
        scope=scope, model="google/gemini-3.6-flash", holder_id="w1", policy=policy, permit_ttl_s=30
    )
    assert not burst_check.granted
    assert burst_check.reason == "pacing"
    assert burst_check.wait_seconds == pytest.approx(7.5)

    # Проверяем 60-секундное скользящее окно отдельно от шага (3 RPM * 0.8 = 2.4 -> window_max=2,
    # spacing=25s; на t=0 и t=25 — 2 запроса, на t=50 spacing прошёл, но окно 60 с полно до t=60).
    scope_win = QuotaScope("default", "gemini-3.8-flash")
    policy_win = QuotaPacingPolicy(
        rpm_utilization=0.8,
        global_max_inflight=2,
        limits={scope_win: QuotaGroupLimit(rpm=3.0)},
    )
    p1 = await store.try_acquire(
        scope=scope_win,
        model="google/gemini-3.8-flash",
        holder_id="w1",
        policy=policy_win,
        permit_ttl_s=10,
    )
    assert p1.granted and p1.permit is not None
    await store.release_permit(p1.permit.permit_id, holder_id="w1")

    clock.advance(25.0)
    p2 = await store.try_acquire(
        scope=scope_win,
        model="google/gemini-3.8-flash",
        holder_id="w1",
        policy=policy_win,
        permit_ttl_s=10,
    )
    assert p2.granted and p2.permit is not None
    await store.release_permit(p2.permit.permit_id, holder_id="w1")

    clock.advance(25.0)  # t = 50: pacing (25s) пройден, но в окне 60 с уже 2 запроса
    p3 = await store.try_acquire(
        scope=scope_win,
        model="google/gemini-3.8-flash",
        holder_id="w1",
        policy=policy_win,
        permit_ttl_s=10,
    )
    assert not p3.granted
    assert p3.reason == "rpm_window"
    assert p3.wait_seconds == pytest.approx(10.0)

    clock.advance(10.0)  # t = 60: первый запрос вышел из 60-секундного окна
    p4 = await store.try_acquire(
        scope=scope_win,
        model="google/gemini-3.8-flash",
        holder_id="w1",
        policy=policy_win,
        permit_ttl_s=10,
    )
    assert p4.granted and p4.permit is not None


@pytest.mark.asyncio
async def test_permit_ttl_expiry_renewal_and_monotonic_blocks(store_and_clock):
    store, clock = store_and_clock
    scope = QuotaScope("default", "gemini-3.8-flash")
    policy = QuotaPacingPolicy(
        global_max_inflight=2,
        scarce_max_inflight=1,
        limits={scope: QuotaGroupLimit(rpm=60.0, scarce=True)},
    )

    d1 = await store.try_acquire(
        scope=scope, model="google/gemini-3.8-flash", holder_id="w1", policy=policy, permit_ttl_s=10
    )
    assert d1.granted and d1.permit is not None

    # Через 6 с продлеваем разрешение ещё на 10 с (до t=16).
    clock.advance(6.0)
    assert await store.renew_permit(d1.permit.permit_id, holder_id="w1", ttl_s=10.0)
    assert not await store.renew_permit(d1.permit.permit_id, holder_id="other", ttl_s=10.0)

    # На t=12 (после исходных 10 с) разрешение всё ещё активно благодаря renew.
    clock.advance(6.0)
    d2 = await store.try_acquire(
        scope=scope, model="google/gemini-3.8-flash", holder_id="w2", policy=policy, permit_ttl_s=10
    )
    assert not d2.granted
    assert d2.reason == "scope_inflight"

    # После t=16 разрешение истекает без release (имитация падения работника).
    clock.advance(5.0)
    snap = await store.active_counts()
    assert snap.global_inflight == 0
    assert not await store.renew_permit(d1.permit.permit_id, holder_id="w1", ttl_s=10.0)

    d3 = await store.try_acquire(
        scope=scope, model="google/gemini-3.8-flash", holder_id="w2", policy=policy, permit_ttl_s=10
    )
    assert d3.granted and d3.permit is not None
    await store.release_permit(d3.permit.permit_id, holder_id="w2")

    # Монотонность блокировки: более короткий поздний блок не сокращает длинный RPD.
    long_until = clock.now + timedelta(seconds=3600)
    short_until = clock.now + timedelta(seconds=60)
    eff1 = await store.record_block(scope=scope, blocked_until=long_until, kind="rpd")
    eff2 = await store.record_block(scope=scope, blocked_until=short_until, kind="rpm")
    assert eff1 == long_until
    assert eff2 == long_until

    blk = await store.get_block(scope)
    assert blk is not None
    assert blk.blocked_kind == "rpd"
    assert blk.blocked_until == long_until

    d_blocked = await store.try_acquire(
        scope=scope, model="google/gemini-3.8-flash", holder_id="w2", policy=policy, permit_ttl_s=10
    )
    assert not d_blocked.granted
    assert d_blocked.reason == "blocked"
    assert d_blocked.blocked_kind == "rpd"


@pytest.mark.asyncio
async def test_inmemory_expired_permit_reconciles_actual_tokens_idempotently() -> None:
    clock = _MutableClock()
    store = InMemoryQuotaStore(clock=clock)
    scope = QuotaScope("default", "gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        global_max_inflight=2,
        limits={scope: QuotaGroupLimit(rpm=60.0, tpm=10_000, rpd=10)},
    )

    d1 = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="h1",
        policy=policy,
        permit_ttl_s=1.0,
        estimated_input_tokens=1000,
    )
    assert d1.granted and d1.permit is not None

    clock.advance(2.0)
    # Новый acquire явно закрывает истёкший permit как expired.
    d2 = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="h2",
        policy=policy,
        permit_ttl_s=10.0,
        estimated_input_tokens=500,
    )
    assert d2.granted and d2.permit is not None

    # Поздний release истёкшего permit сверяет actual_input_tokens один раз и возвращает False.
    ok1 = await store.release_permit(
        d1.permit.permit_id, holder_id="h1", outcome="ok", actual_input_tokens=4000
    )
    assert ok1 is False
    snap1 = await store.budget_snapshot(scope)
    assert snap1.tpm_window_used == 4500

    # Повторный поздний release не перезаписывает уже сверенные токены.
    ok2 = await store.release_permit(
        d1.permit.permit_id, holder_id="h1", outcome="ok", actual_input_tokens=999
    )
    assert ok2 is False
    snap2 = await store.budget_snapshot(scope)
    assert snap2.tpm_window_used == 4500


@pytest.mark.asyncio
async def test_inmemory_last_reserved_slot_cancel_restores_reservation_same_day_only() -> None:
    clock = _MutableClock()
    store = InMemoryQuotaStore(clock=clock)
    scope = QuotaScope("default", "gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        global_max_inflight=4,
        limits={scope: QuotaGroupLimit(rpm=600.0, tpm=100_000, rpd=5)},
    )

    res = await store.reserve_task_budget(
        task_id="lec-1", scope=scope, required_requests=1, policy=policy
    )
    assert res.granted and res.reserved_requests == 1

    # Списание последнего (1 -> 0) слота резерва.
    d1 = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="h1",
        policy=policy,
        permit_ttl_s=10.0,
        task_id="lec-1",
    )
    assert d1.granted and d1.permit is not None
    assert (await store.budget_snapshot(scope)).daily_requests_reserved == 0

    # Отмена до отправки в тот же Pacific-день восстанавливает резерв до 1.
    released = await store.release_permit(
        d1.permit.permit_id, holder_id="h1", outcome="cancelled_before_send"
    )
    assert released is True
    snap = await store.budget_snapshot(scope)
    assert snap.daily_requests_used == 0
    assert snap.daily_requests_reserved == 1

    # Повторный захват без резерва (другой task_id) не создаёт фантомный резерв при отмене.
    clock.advance(0.2)
    d_other = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="h2",
        policy=policy,
        permit_ttl_s=10.0,
        task_id="lec-no-res",
    )
    assert d_other.granted and d_other.permit is not None
    await store.release_permit(
        d_other.permit.permit_id, holder_id="h2", outcome="cancelled_before_send"
    )
    assert (await store.budget_snapshot(scope)).daily_requests_reserved == 1


@pytest.mark.asyncio
async def test_inmemory_fairness_handoff_yields_to_competing_holder() -> None:
    clock = _MutableClock()
    store = InMemoryQuotaStore(clock=clock)
    scope = QuotaScope("default", "gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        global_max_inflight=1,
        limits={scope: QuotaGroupLimit(rpm=60000.0)},
    )

    d_a1 = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="proc-A",
        policy=policy,
        permit_ttl_s=10.0,
    )
    assert d_a1.granted and d_a1.permit is not None

    # proc-B получает отказ и регистрируется как ожидающий.
    d_b_wait = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="proc-B",
        policy=policy,
        permit_ttl_s=10.0,
    )
    assert not d_b_wait.granted and d_b_wait.reason in ("scope_inflight", "global_inflight")

    # proc-A освобождает слот и сразу пытается забрать его повторно — обязан уступить proc-B.
    await store.release_permit(d_a1.permit.permit_id, holder_id="proc-A", outcome="ok")
    clock.advance(0.02)
    d_a_yield = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="proc-A",
        policy=policy,
        permit_ttl_s=10.0,
    )
    assert not d_a_yield.granted
    assert d_a_yield.reason in ("scope_inflight", "global_inflight")

    d_b_grant = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="proc-B",
        policy=policy,
        permit_ttl_s=10.0,
    )
    assert d_b_grant.granted and d_b_grant.permit is not None
    await store.release_permit(d_b_grant.permit.permit_id, holder_id="proc-B", outcome="ok")


@pytest.mark.asyncio
async def test_sql_quota_store_wake_listener_closes_conn_on_add_listener_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import sys
    import types

    from sqlalchemy.engine import make_url

    from lecturelog.infrastructure.llm.quota_store import PostgresQuotaStore

    class _FakeConn:
        def __init__(self, exc_to_raise: BaseException) -> None:
            self._exc = exc_to_raise
            self.closed = False
            self.removed: list[tuple[str, object]] = []

        def is_closed(self) -> bool:
            return self.closed

        async def add_listener(self, channel: str, cb: object) -> None:
            raise self._exc

        async def remove_listener(self, channel: str, cb: object) -> None:
            self.removed.append((channel, cb))

        async def close(self) -> None:
            self.closed = True

    def _make_pg_store() -> PostgresQuotaStore:
        store = PostgresQuotaStore(session_factory=object())
        store._is_pg = True
        store._bind_url = make_url("postgresql+asyncpg://user:pass@localhost:5432/lecturelog")
        return store

    # 1) Обычная ошибка в add_listener -> conn закрыт, ensure_wake_listener возвращает False.
    conn_err = _FakeConn(RuntimeError("add_listener boom"))

    async def _connect_err(_dsn: str) -> _FakeConn:
        return conn_err

    fake_asyncpg = types.SimpleNamespace(connect=_connect_err)
    monkeypatch.setitem(sys.modules, "asyncpg", fake_asyncpg)

    store1 = _make_pg_store()
    ok1 = await store1.ensure_wake_listener(lambda: None)
    assert ok1 is False
    assert conn_err.closed is True
    assert store1.is_wake_listener_active() is False

    # 2) CancelledError (BaseException) в add_listener -> conn закрыт и отмена пробрасывается.
    conn_cancel = _FakeConn(asyncio.CancelledError())

    async def _connect_cancel(_dsn: str) -> _FakeConn:
        return conn_cancel

    monkeypatch.setitem(sys.modules, "asyncpg", types.SimpleNamespace(connect=_connect_cancel))
    store2 = _make_pg_store()
    with pytest.raises(asyncio.CancelledError):
        await store2.ensure_wake_listener(lambda: None)
    assert conn_cancel.closed is True
    assert store2.is_wake_listener_active() is False


@pytest.mark.asyncio
async def test_sql_quota_store_wake_listener_race_with_aclose_and_remove_closes_conn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import sys
    import types

    from sqlalchemy.engine import make_url

    from lecturelog.infrastructure.llm.quota_store import PostgresQuotaStore

    class _FakeConn:
        def __init__(self) -> None:
            self.closed = False
            self.add_calls = 0

        def is_closed(self) -> bool:
            return self.closed

        async def add_listener(self, channel: str, cb: object) -> None:
            self.add_calls += 1

        async def remove_listener(self, channel: str, cb: object) -> None:
            return None

        async def close(self) -> None:
            self.closed = True

    def _make_pg_store() -> PostgresQuotaStore:
        store = PostgresQuotaStore(session_factory=object())
        store._is_pg = True
        store._bind_url = make_url("postgresql+asyncpg://user:pass@localhost:5432/lecturelog")
        return store

    # Гонка 1: aclose() вызывается пока идёт asyncpg.connect(dsn) -> новое conn закрыто.
    connect_started = asyncio.Event()
    release_connect = asyncio.Event()
    conn_race1 = _FakeConn()

    async def _slow_connect_1(_dsn: str) -> _FakeConn:
        connect_started.set()
        await release_connect.wait()
        return conn_race1

    monkeypatch.setitem(sys.modules, "asyncpg", types.SimpleNamespace(connect=_slow_connect_1))
    store1 = _make_pg_store()
    cb1 = lambda: None  # noqa: E731
    ensure_task1 = asyncio.create_task(store1.ensure_wake_listener(cb1))
    await connect_started.wait()
    close_task1 = asyncio.create_task(store1.aclose())
    await asyncio.sleep(0)
    release_connect.set()
    ok1 = await ensure_task1
    await close_task1
    assert ok1 is False
    assert conn_race1.closed is True
    assert conn_race1.add_calls == 0
    assert store1.is_wake_listener_active() is False

    # Гонка 2: remove_wake_listener(cb) вызывается пока идёт asyncpg.connect(dsn).
    connect_started2 = asyncio.Event()
    release_connect2 = asyncio.Event()
    conn_race2 = _FakeConn()

    async def _slow_connect_2(_dsn: str) -> _FakeConn:
        connect_started2.set()
        await release_connect2.wait()
        return conn_race2

    monkeypatch.setitem(sys.modules, "asyncpg", types.SimpleNamespace(connect=_slow_connect_2))
    store2 = _make_pg_store()
    cb2 = lambda: None  # noqa: E731
    ensure_task2 = asyncio.create_task(store2.ensure_wake_listener(cb2))
    await connect_started2.wait()
    remove_task2 = asyncio.create_task(store2.remove_wake_listener(cb2))
    await asyncio.sleep(0)
    release_connect2.set()
    ok2 = await ensure_task2
    await remove_task2
    assert ok2 is False
    assert conn_race2.closed is True
    assert conn_race2.add_calls == 0
    assert store2.is_wake_listener_active() is False
