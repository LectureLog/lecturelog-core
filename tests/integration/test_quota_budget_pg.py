"""Интеграционные тесты бюджета токенов, суток, резервов и 503-пробы на PostgreSQL (тикет 09)."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import text

from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.infrastructure.llm.quota_store import (
    PostgresQuotaStore,
    next_pacific_midnight_utc,
)
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory

pytestmark = [
    pytest.mark.skipif(
        not os.environ.get("TEST_PG_URL"),
        reason="PG integration test requires TEST_PG_URL env var",
    ),
    pytest.mark.asyncio,
]

_PACIFIC = ZoneInfo("America/Los_Angeles")


def _run_alembic_upgrade(pg_url: str) -> None:
    env = os.environ.copy()
    env["DATABASE_URL"] = pg_url
    proc = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"alembic upgrade head failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.fixture
async def pg_budget_env():
    pg_url = os.environ["TEST_PG_URL"]
    _run_alembic_upgrade(pg_url)
    engine = make_engine(pg_url)
    session_factory = make_session_factory(engine)
    async with session_factory() as session:
        await session.execute(
            text("TRUNCATE TABLE quota_permits, quota_pacing_state, quota_task_reservations")
        )
        await session.commit()
    try:
        yield pg_url, engine, session_factory
    finally:
        async with session_factory() as session:
            await session.execute(
                text("TRUNCATE TABLE quota_permits, quota_pacing_state, quota_task_reservations")
            )
            await session.commit()
        await engine.dispose()


async def test_pg_persists_tpm_rpd_daily_block_and_503_probe_across_restart(pg_budget_env):
    """После пересоздания движка/хранилища (или рестарта PG) сохраняются TPM, RPD,
    суточная блокировка и состояние 503 circuit breaker с единственной пробой восстановления.
    """
    pg_url, _engine, session_factory = pg_budget_env
    scope = QuotaScope("pg-restart", "gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        default_project_group="pg-restart",
        global_max_inflight=4,
        tpm_utilization=0.8,
        limits={
            scope: QuotaGroupLimit(rpm=60.0, tpm=10_000, rpd=5, production_rpd_reserve=1),
        },
    )
    t0 = datetime(2026, 5, 10, 18, 0, 0, tzinfo=UTC)

    store1 = PostgresQuotaStore(session_factory=session_factory)
    # 1) Резервируем 2 запроса, тратим 1, сверяем actual_input_tokens=3000.
    res = await store1.reserve_task_budget(
        task_id="lec-1",
        scope=scope,
        required_requests=2,
        policy=policy,
        now=t0,
    )
    assert res.granted is True
    d1 = await store1.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="proc-1",
        policy=policy,
        permit_ttl_s=30.0,
        task_id="lec-1",
        estimated_input_tokens=4000,
        now=t0,
    )
    assert d1.granted and d1.permit is not None
    await store1.release_permit(
        d1.permit.permit_id,
        holder_id="proc-1",
        outcome="ok",
        actual_input_tokens=3000,
        now=t0 + timedelta(seconds=1),
    )

    # 2) Открываем 503 circuit breaker (3 отказа) и пишем суточную блокировку на другой области.
    for i in range(3):
        opened, open_until = await store1.record_overload(
            scope=scope, threshold=3, cooldown_s=60.0, now=t0 + timedelta(seconds=2 + i)
        )
    assert opened is True and open_until is not None

    rpd_scope = QuotaScope("pg-restart", "gemini-3.8-flash")
    rpd_until = next_pacific_midnight_utc(t0)
    await store1.record_block(scope=rpd_scope, blocked_until=rpd_until, kind="rpd", now=t0)

    # Имитируем новый процесс после рестарта (новое подключение к тому же PostgreSQL).
    engine2 = make_engine(pg_url)
    try:
        store2 = PostgresQuotaStore(session_factory=make_session_factory(engine2))

        snap = await store2.budget_snapshot(scope, now=t0 + timedelta(seconds=10))
        assert snap.tpm_window_used == 3000
        assert snap.daily_requests_used == 1
        assert snap.daily_requests_reserved == 1  # 2 - 1 (без двойного списания!)
        assert snap.overload_failures == 3
        assert snap.overload_open_until is not None

        # Суточная блокировка сохранена.
        blk = await store2.get_block(rpd_scope, now=t0 + timedelta(seconds=10))
        assert blk is not None and blk.blocked_kind == "rpd"

        # После истечения cooldown 503 (t0 + 70s) допускается ровно ОДНА проба восстановления.
        t_probe = t0 + timedelta(seconds=70)
        p1 = await store2.try_acquire(
            scope=scope,
            model="google/gemini-3.6-flash",
            holder_id="proc-2a",
            policy=policy,
            permit_ttl_s=30.0,
            overload_threshold=3,
            now=t_probe,
        )
        assert p1.granted is True and p1.is_probe is True and p1.permit is not None

        p2 = await store2.try_acquire(
            scope=scope,
            model="google/gemini-3.6-flash",
            holder_id="proc-2b",
            policy=policy,
            permit_ttl_s=30.0,
            overload_threshold=3,
            now=t_probe + timedelta(milliseconds=100),
        )
        assert p2.granted is False and p2.reason == "probe_in_progress"

        # Успех пробы закрывает circuit breaker.
        await store2.release_permit(
            p1.permit.permit_id, holder_id="proc-2a", outcome="ok", now=t_probe
        )
        await store2.record_success(scope=scope, now=t_probe)
        snap_ok = await store2.budget_snapshot(scope, now=t_probe)
        assert snap_ok.overload_failures == 0
        assert snap_ok.probe_active is False
    finally:
        await engine2.dispose()


@pytest.mark.parametrize(
    ("before_midnight_pt", "after_midnight_pt"),
    [
        # Весенний переход на DST (2026-03-08 — 23-часовой день).
        (
            datetime(2026, 3, 8, 23, 59, 30, tzinfo=_PACIFIC),
            datetime(2026, 3, 9, 0, 0, 5, tzinfo=_PACIFIC),
        ),
        # Осенний переход с DST (2026-11-01 — 25-часовой день).
        (
            datetime(2026, 11, 1, 23, 59, 30, tzinfo=_PACIFIC),
            datetime(2026, 11, 2, 0, 0, 5, tzinfo=_PACIFIC),
        ),
    ],
)
async def test_pg_pacific_dst_reset_and_concurrent_starts_no_double_counting(
    pg_budget_env,
    before_midnight_pt: datetime,
    after_midnight_pt: datetime,
):
    """Сброс RPD по полуночи America/Los_Angeles с DST и одновременные старты после сброса
    без двойного списания и превышения RPD."""
    _pg_url, _engine, session_factory = pg_budget_env
    store = PostgresQuotaStore(session_factory=session_factory)
    scope = QuotaScope("pg-dst", "gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        default_project_group="pg-dst",
        global_max_inflight=10,
        limits={scope: QuotaGroupLimit(rpm=600.0, tpm=100_000, rpd=3)},
    )
    t_before = before_midnight_pt.astimezone(UTC)
    t_after = after_midnight_pt.astimezone(UTC)

    # Исчерпываем суточный лимит (3) до полуночи Pacific.
    for i in range(3):
        dec = await store.try_acquire(
            scope=scope,
            model="google/gemini-3.6-flash",
            holder_id=f"pre-{i}",
            policy=policy,
            permit_ttl_s=10.0,
            now=t_before + timedelta(milliseconds=i * 200),
        )
        assert dec.granted and dec.permit is not None
        await store.release_permit(
            dec.permit.permit_id,
            holder_id=f"pre-{i}",
            outcome="ok",
            now=t_before + timedelta(milliseconds=i * 200 + 50),
        )

    denied = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="pre-over",
        policy=policy,
        permit_ttl_s=10.0,
        now=t_before + timedelta(seconds=1),
    )
    assert denied.granted is False
    assert denied.reason == "rpd_exhausted"
    assert denied.blocked_until == next_pacific_midnight_utc(t_before)

    # 6 одновременных стартов сразу после полуночи Pacific: с учётом RPD=3 и global_max_inflight=10
    # ровно 3 должны пройти (с разнесением pacing по шагу 0.125s -> используем высокий rpm).
    policy_burst = QuotaPacingPolicy(
        default_project_group="pg-dst",
        global_max_inflight=10,
        limits={scope: QuotaGroupLimit(rpm=60000.0, tpm=100_000, rpd=3)},
    )

    async def _contend(idx: int):
        return await store.try_acquire(
            scope=scope,
            model="google/gemini-3.6-flash",
            holder_id=f"post-{idx}",
            policy=policy_burst,
            permit_ttl_s=10.0,
            now=t_after + timedelta(milliseconds=idx * 5),
        )

    results = await asyncio.gather(*[_contend(i) for i in range(6)])
    granted = [r for r in results if r.granted]
    assert len(granted) == 3

    # Отмена одного разрешения до отправки возвращает ровно 1 запрос в дневной остаток.
    first_permit = granted[0].permit
    assert first_permit is not None
    await store.release_permit(
        first_permit.permit_id,
        holder_id=first_permit.holder_id,
        outcome="cancelled_before_send",
        now=t_after + timedelta(milliseconds=50),
    )
    snap = await store.budget_snapshot(scope, now=t_after + timedelta(milliseconds=60))
    assert snap.daily_requests_used == 2


async def test_pg_expired_permit_reconciles_tokens_and_last_reserved_slot_restores(
    pg_budget_env,
):
    """NEG-04c + NEG-03c на PostgreSQL:
    1) Поздний release_permit на истёкшем permit идемпотентно сверяет actual_input_tokens.
    2) Отмена последнего слота резерва (1 -> 0) до отправки восстанавливает резерв в тот же
       Pacific-день и не восстанавливает после смены суток.
    """
    _pg_url, _engine, session_factory = pg_budget_env
    store = PostgresQuotaStore(session_factory=session_factory)
    scope = QuotaScope("pg-wave2", "gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        default_project_group="pg-wave2",
        global_max_inflight=4,
        limits={scope: QuotaGroupLimit(rpm=600.0, tpm=50_000, rpd=10)},
    )
    t0 = datetime(2026, 5, 10, 18, 0, 0, tzinfo=UTC)

    # 1) NEG-04c: истёкший permit получает позднюю сверку actual_input_tokens.
    d_exp = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="holder-exp",
        policy=policy,
        permit_ttl_s=1.0,
        estimated_input_tokens=1000,
        now=t0,
    )
    assert d_exp.granted and d_exp.permit is not None

    d_next = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="holder-next",
        policy=policy,
        permit_ttl_s=10.0,
        estimated_input_tokens=500,
        now=t0 + timedelta(seconds=2),
    )
    assert d_next.granted and d_next.permit is not None

    late_ok = await store.release_permit(
        d_exp.permit.permit_id,
        holder_id="holder-exp",
        outcome="ok",
        actual_input_tokens=3200,
        now=t0 + timedelta(seconds=3),
    )
    assert late_ok is False
    snap_tpm = await store.budget_snapshot(scope, now=t0 + timedelta(seconds=3))
    assert snap_tpm.tpm_window_used == 3700

    # Повторный вызов не перезаписывает actual_input_tokens.
    await store.release_permit(
        d_exp.permit.permit_id,
        holder_id="holder-exp",
        outcome="ok",
        actual_input_tokens=111,
        now=t0 + timedelta(seconds=4),
    )
    assert (
        await store.budget_snapshot(scope, now=t0 + timedelta(seconds=4))
    ).tpm_window_used == 3700
    await store.release_permit(
        d_next.permit.permit_id,
        holder_id="holder-next",
        outcome="ok",
        actual_input_tokens=500,
        now=t0 + timedelta(seconds=4),
    )

    # 2) NEG-03c: последний (1 -> 0) слот резерва восстанавливается при cancelled_before_send.
    res = await store.reserve_task_budget(
        task_id="lec-last-slot",
        scope=scope,
        required_requests=1,
        policy=policy,
        now=t0 + timedelta(seconds=5),
    )
    assert res.granted and res.reserved_requests == 1

    d_res = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="holder-res",
        policy=policy,
        permit_ttl_s=10.0,
        task_id="lec-last-slot",
        now=t0 + timedelta(seconds=6),
    )
    assert d_res.granted and d_res.permit is not None
    assert (
        await store.budget_snapshot(scope, now=t0 + timedelta(seconds=6))
    ).daily_requests_reserved == 0

    cancelled = await store.release_permit(
        d_res.permit.permit_id,
        holder_id="holder-res",
        outcome="cancelled_before_send",
        now=t0 + timedelta(seconds=7),
    )
    assert cancelled is True
    snap_restored = await store.budget_snapshot(scope, now=t0 + timedelta(seconds=7))
    assert snap_restored.daily_requests_reserved == 1


async def test_pg_fairness_handoff_and_wake_listener(pg_budget_env):
    """SCEN-2 на PostgreSQL: уступка слота конкурирующему holder_id и LISTEN/NOTIFY wake."""
    _pg_url, _engine, session_factory = pg_budget_env
    store = PostgresQuotaStore(session_factory=session_factory)
    scope = QuotaScope("pg-fair", "gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        default_project_group="pg-fair",
        global_max_inflight=1,
        limits={scope: QuotaGroupLimit(rpm=60000.0)},
    )
    t0 = datetime(2026, 5, 10, 18, 0, 0, tzinfo=UTC)

    woke = asyncio.Event()
    await store.ensure_wake_listener(woke.set)
    try:
        d_a = await store.try_acquire(
            scope=scope,
            model="google/gemini-3.6-flash",
            holder_id="pg-proc-A",
            policy=policy,
            permit_ttl_s=10.0,
            now=t0,
        )
        assert d_a.granted and d_a.permit is not None

        d_b_wait = await store.try_acquire(
            scope=scope,
            model="google/gemini-3.6-flash",
            holder_id="pg-proc-B",
            policy=policy,
            permit_ttl_s=10.0,
            now=t0 + timedelta(milliseconds=10),
        )
        assert not d_b_wait.granted

        await store.release_permit(
            d_a.permit.permit_id,
            holder_id="pg-proc-A",
            outcome="ok",
            now=t0 + timedelta(milliseconds=20),
        )
        await asyncio.wait_for(woke.wait(), timeout=2.0)

        d_a_again = await store.try_acquire(
            scope=scope,
            model="google/gemini-3.6-flash",
            holder_id="pg-proc-A",
            policy=policy,
            permit_ttl_s=10.0,
            now=t0 + timedelta(milliseconds=40),
        )
        assert not d_a_again.granted

        d_b_grant = await store.try_acquire(
            scope=scope,
            model="google/gemini-3.6-flash",
            holder_id="pg-proc-B",
            policy=policy,
            permit_ttl_s=10.0,
            now=t0 + timedelta(milliseconds=50),
        )
        assert d_b_grant.granted and d_b_grant.permit is not None
        await store.release_permit(
            d_b_grant.permit.permit_id,
            holder_id="pg-proc-B",
            outcome="ok",
            now=t0 + timedelta(milliseconds=60),
        )
    finally:
        await store.remove_wake_listener(woke.set)
        await store.aclose()
