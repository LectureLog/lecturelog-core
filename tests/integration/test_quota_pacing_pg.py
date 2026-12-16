"""Интеграционные тесты общего темпа на реальном PostgreSQL (два отдельных процесса).

Проверяют:
- применение миграции 0008 (`alembic upgrade head`);
- отсутствие двойной выдачи одного разрешения между двумя независимыми OS-процессами;
- отсутствие `idle in transaction` в `pg_stat_activity` во время ожидания и HTTP-выполнения;
- освобождение при отмене и автоматическое истечение TTL при потере процесса (`SIGKILL`).
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text

from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.quota_pacer import GlobalQuotaPacer
from lecturelog.infrastructure.llm.quota_store import PostgresQuotaStore
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory

pytestmark = [
    pytest.mark.skipif(
        not os.environ.get("TEST_PG_URL"),
        reason="PG integration test requires TEST_PG_URL env var",
    ),
    pytest.mark.asyncio,
]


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
async def pg_clean_env():
    pg_url = os.environ["TEST_PG_URL"]
    _run_alembic_upgrade(pg_url)
    engine = make_engine(pg_url)
    session_factory = make_session_factory(engine)
    async with session_factory() as session:
        await session.execute(text("TRUNCATE TABLE quota_permits, quota_pacing_state"))
        await session.commit()
    try:
        yield pg_url, engine, session_factory
    finally:
        async with session_factory() as session:
            await session.execute(text("TRUNCATE TABLE quota_permits, quota_pacing_state"))
            await session.commit()
        await engine.dispose()


_CONTENDER_SCRIPT = """
import asyncio, json, os, sys, time
from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.quota_pacer import AcquiredPermit, GlobalQuotaPacer
from lecturelog.infrastructure.llm.quota_store import PostgresQuotaStore
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory

async def main():
    pg_url = os.environ["TEST_PG_URL"]
    worker_name = sys.argv[1]
    iterations = int(sys.argv[2])
    hold_s = float(sys.argv[3])
    out_path = sys.argv[4]

    policy = QuotaPacingPolicy(
        default_project_group="pg-proj",
        rpm_utilization=0.8,
        global_max_inflight=1,
        scarce_max_inflight=1,
        limits={
            QuotaScope("pg-proj", "gemini-3.8-flash"): QuotaGroupLimit(rpm=1500.0, scarce=True),
        },
    )
    engine = make_engine(pg_url)
    sf = make_session_factory(engine)
    store = PostgresQuotaStore(session_factory=sf)
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=ModelCooldown(),
        holder_id=worker_name,
        permit_ttl_s=15.0,
        heartbeat_interval_s=None,
        poll_interval_s=0.02,
    )
    records = []
    try:
        for i in range(iterations):
            lease = await pacer.acquire(
                ["google/gemini-3.8-flash"],
                task_id=f"{worker_name}-t{i}",
                stage="render",
            )
            assert isinstance(lease, AcquiredPermit)
            start = time.time()
            await asyncio.sleep(hold_s)
            end = time.time()
            await pacer.release(lease, outcome="ok")
            records.append({
                "worker": worker_name,
                "permit_id": lease.permit.permit_id,
                "start": start,
                "end": end,
            })
    finally:
        await pacer.aclose()
        await engine.dispose()

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(records, fh)

asyncio.run(main())
"""


_CRASH_HOLDER_SCRIPT = """
import asyncio, os, sys
from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.quota_pacer import AcquiredPermit, GlobalQuotaPacer
from lecturelog.infrastructure.llm.quota_store import PostgresQuotaStore
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory

async def main():
    pg_url = os.environ["TEST_PG_URL"]
    ttl_s = float(sys.argv[1])
    ready_file = sys.argv[2]

    policy = QuotaPacingPolicy(
        default_project_group="pg-proj",
        global_max_inflight=1,
        scarce_max_inflight=1,
        limits={
            QuotaScope("pg-proj", "gemini-3.8-flash"): QuotaGroupLimit(rpm=6000.0, scarce=True),
        },
    )
    engine = make_engine(pg_url)
    sf = make_session_factory(engine)
    store = PostgresQuotaStore(session_factory=sf)
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=ModelCooldown(),
        holder_id="crash-worker",
        permit_ttl_s=ttl_s,
        heartbeat_interval_s=None,
    )
    lease = await pacer.acquire(["google/gemini-3.8-flash"], task_id="crash-task")
    assert isinstance(lease, AcquiredPermit)
    with open(ready_file, "w", encoding="utf-8") as fh:
        fh.write(lease.permit.permit_id)
    # Имитируем длинный HTTP-вызов: держим процесс живым без активной транзакции PG.
    await asyncio.sleep(60)

asyncio.run(main())
"""


async def test_two_processes_no_double_grant_and_no_idle_in_transaction(pg_clean_env, tmp_path):
    """Два отдельных OS-процесса делят общий PostgreSQL:
    - никогда не получают одно разрешение одновременно (интервалы не пересекаются);
    - во время ожидания и выполнения HTTP в pg_stat_activity нет `idle in transaction`."""
    pg_url, _engine, session_factory = pg_clean_env
    out1 = tmp_path / "proc1.json"
    out2 = tmp_path / "proc2.json"

    env = os.environ.copy()
    env["TEST_PG_URL"] = pg_url

    p1 = subprocess.Popen(
        [sys.executable, "-c", _CONTENDER_SCRIPT, "proc-1", "4", "0.12", str(out1)], env=env
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", _CONTENDER_SCRIPT, "proc-2", "4", "0.12", str(out2)], env=env
    )

    idle_in_tx_seen: list[tuple[int, str, str]] = []
    try:
        deadline = time.monotonic() + 20.0
        while (p1.poll() is None or p2.poll() is None) and time.monotonic() < deadline:
            async with session_factory() as session:
                rows = (
                    await session.execute(
                        text(
                            "SELECT pid, state, COALESCE(query, '') "
                            "FROM pg_stat_activity "
                            "WHERE datname = current_database() "
                            "  AND pid <> pg_backend_pid() "
                            "  AND state = 'idle in transaction' "
                            "  AND (clock_timestamp() - xact_start) > interval '50 milliseconds'"
                        )
                    )
                ).all()
                for row in rows:
                    idle_in_tx_seen.append((int(row[0]), str(row[1]), str(row[2])))
            await asyncio.sleep(0.02)

        assert p1.wait(timeout=5) == 0
        assert p2.wait(timeout=5) == 0
    finally:
        for proc in (p1, p2):
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    assert idle_in_tx_seen == [], f"обнаружены idle in transaction: {idle_in_tx_seen}"

    recs = json.loads(out1.read_text(encoding="utf-8")) + json.loads(
        out2.read_text(encoding="utf-8")
    )
    assert len(recs) == 8
    # Все permit_id уникальны.
    assert len({r["permit_id"] for r in recs}) == 8

    # Проверяем, что активные интервалы двух процессов никогда не перекрывались.
    recs.sort(key=lambda item: item["start"])
    for prev, curr in zip(recs, recs[1:], strict=False):
        assert curr["start"] >= prev["end"] - 0.005, (prev, curr)


async def test_pg_ttl_expiry_after_worker_sigkill_and_no_idle_in_tx(pg_clean_env, tmp_path):
    """При внезапной потере работника (`SIGKILL`) транзакция не висит,
    разрешение блокирует второго работника до TTL и автоматически истекает после TTL."""
    pg_url, _engine, session_factory = pg_clean_env
    ready_file = tmp_path / "ready.txt"
    env = os.environ.copy()
    env["TEST_PG_URL"] = pg_url

    ttl_s = 1.2
    holder = subprocess.Popen(
        [sys.executable, "-c", _CRASH_HOLDER_SCRIPT, str(ttl_s), str(ready_file)],
        env=env,
    )
    try:
        # Ждём, пока первый процесс захватит разрешение и уйдёт в «HTTP».
        deadline = time.monotonic() + 10.0
        while not ready_file.exists() and time.monotonic() < deadline:
            assert holder.poll() is None, "holder exited prematurely"
            await asyncio.sleep(0.02)
        assert ready_file.exists()
        crashed_permit_id = ready_file.read_text(encoding="utf-8").strip()

        # Пока holder «выполняет HTTP», в PG нет ни одной открытой idle in transaction.
        async with session_factory() as session:
            idle_rows = (
                await session.execute(
                    text(
                        "SELECT pid, state FROM pg_stat_activity "
                        "WHERE datname = current_database() "
                        "  AND pid <> pg_backend_pid() "
                        "  AND state = 'idle in transaction'"
                    )
                )
            ).all()
            assert idle_rows == []

        # Убиваем процесс жёстко (SIGKILL) — release_permit никогда не вызовется.
        os.kill(holder.pid, signal.SIGKILL)
        holder.wait(timeout=5)
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=5)

    store = PostgresQuotaStore(session_factory=session_factory)
    policy = QuotaPacingPolicy(
        default_project_group="pg-proj",
        global_max_inflight=1,
        scarce_max_inflight=1,
        limits={
            QuotaScope("pg-proj", "gemini-3.8-flash"): QuotaGroupLimit(rpm=6000.0, scarce=True),
        },
    )
    # До истечения TTL второй процесс не может получить разрешение.
    early = await store.try_acquire(
        scope=QuotaScope("pg-proj", "gemini-3.8-flash"),
        model="google/gemini-3.8-flash",
        holder_id="survivor",
        policy=policy,
        permit_ttl_s=10.0,
    )
    assert not early.granted
    assert early.reason == "scope_inflight"

    # После истечения TTL (через ~1.3 с) разрешение истекло и второй процесс свободно его берёт.
    await asyncio.sleep(ttl_s + 0.15)
    recovered = await store.try_acquire(
        scope=QuotaScope("pg-proj", "gemini-3.8-flash"),
        model="google/gemini-3.8-flash",
        holder_id="survivor",
        policy=policy,
        permit_ttl_s=10.0,
    )
    assert recovered.granted and recovered.permit is not None
    assert recovered.permit.permit_id != crashed_permit_id
    assert await store.release_permit(
        recovered.permit.permit_id, holder_id="survivor", outcome="ok"
    )

    # Проверяем также разделяемую блокировку между процессами (запись и чтение в PG).
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=ModelCooldown(),
        holder_id="survivor",
        permit_ttl_s=10.0,
        heartbeat_interval_s=None,
    )
    block_until = datetime.now(tz=UTC) + timedelta(seconds=60)
    await pacer.record_block(
        model="google/gemini-3.8-flash",
        blocked_until=block_until,
        kind="rpd",
    )
    blk = await store.get_block(QuotaScope("pg-proj", "gemini-3.8-flash"))
    assert blk is not None and blk.blocked_kind == "rpd"
    await pacer.aclose()
