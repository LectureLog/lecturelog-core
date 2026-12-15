from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from lecturelog.domain.enums import ErrorCode, PipelineStage, TaskStatus
from lecturelog.domain.models import Task
from lecturelog.infrastructure.persistence.orm import Base
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository


@pytest.fixture
async def repo():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield PostgresTaskRepository(session_factory=factory)
    await engine.dispose()


@pytest.mark.asyncio
async def test_create_then_get_returns_same_task(repo):
    task = Task(task_id="t1", source_kind="audio")
    await repo.create(task)
    fetched = await repo.get("t1")
    assert fetched is not None
    assert fetched.task_id == "t1"
    assert fetched.status == TaskStatus.PENDING


@pytest.mark.asyncio
async def test_get_missing_returns_none(repo):
    assert await repo.get("nope") is None


@pytest.mark.asyncio
async def test_update_persists_new_state(repo):
    task = Task(task_id="t2", source_kind="audio")
    await repo.create(task)
    task.status = TaskStatus.PROCESSING
    task.stage = PipelineStage.STRUCTURIZE
    task.progress_pct = 55
    await repo.update(task)
    fetched = await repo.get("t2")
    assert fetched.status == TaskStatus.PROCESSING
    assert fetched.stage == PipelineStage.STRUCTURIZE
    assert fetched.progress_pct == 55


@pytest.mark.asyncio
async def test_source_key_round_trips(repo):
    task = Task(task_id="s", source_kind="s3_object", source_key="uploads/u/lec.mp3")
    await repo.create(task)
    fetched = await repo.get("s")
    assert fetched.source_key == "uploads/u/lec.mp3"


@pytest.mark.asyncio
async def test_delete_removes_task(repo):
    await repo.create(Task(task_id="d1", source_kind="audio"))
    await repo.delete("d1")
    assert await repo.get("d1") is None


@pytest.mark.asyncio
async def test_delete_missing_is_idempotent(repo):
    # Удаление несуществующей задачи не должно падать (платформа ретраит).
    await repo.delete("ghost")
    await repo.delete("ghost")


@pytest.mark.asyncio
async def test_mark_stale_as_interrupted_only_affects_processing(repo):
    t_proc = Task(task_id="p", source_kind="audio", status=TaskStatus.PROCESSING)
    t_done = Task(task_id="d", source_kind="audio", status=TaskStatus.DONE)
    await repo.create(t_proc)
    await repo.create(t_done)
    count = await repo.mark_stale_as_interrupted()
    assert count == 1
    assert (await repo.get("p")).status == TaskStatus.INTERRUPTED
    assert (await repo.get("d")).status == TaskStatus.DONE


def _sample_manifest() -> dict:
    return {
        "schema_version": 1,
        "source_kind": "audio",
        "media_kind": "audio",
        "slides_mode": "none",
        "no_slides": False,
        "media_artifact": {
            "key": "tasks/t/inputs/media/a.mp3",
            "filename": "a.mp3",
            "sha256": "0" * 64,
            "size_bytes": 10,
        },
    }


@pytest.mark.asyncio
async def test_mark_stale_as_interrupted_preserves_recoverable_tasks(repo):
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    legacy = Task(task_id="legacy", source_kind="audio", status=TaskStatus.PROCESSING)
    recoverable = Task(
        task_id="recov",
        source_kind="audio",
        status=TaskStatus.PROCESSING,
        input_manifest=_sample_manifest(),
    )
    await repo.create(legacy)
    await repo.create(recoverable)

    count = await repo.mark_stale_as_interrupted(now=now)
    assert count == 1
    assert (await repo.get("legacy")).status == TaskStatus.INTERRUPTED
    assert (await repo.get("recov")).status == TaskStatus.PROCESSING


@pytest.mark.asyncio
async def test_claim_renew_expire_takeover_and_fencing_rejects_stale_owner(repo):
    t0 = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    task = Task(
        task_id="owned1",
        source_kind="audio",
        input_manifest=_sample_manifest(),
    )
    await repo.create(task)

    lease_ttl = timedelta(seconds=60)
    deadline_ttl = timedelta(hours=48)

    # Worker 1 claims accepted task.
    claimed1 = await repo.try_claim(
        "owned1", "worker-1", lease_ttl, now=t0, default_deadline=deadline_ttl
    )
    assert claimed1 is not None
    assert claimed1.status == TaskStatus.PROCESSING
    assert claimed1.owner_id == "worker-1"
    assert claimed1.lease_token == 1
    assert claimed1.attempt_count == 1
    assert claimed1.lease_expires_at == t0 + lease_ttl
    assert claimed1.deadline_at == t0 + deadline_ttl

    # Worker 2 cannot steal while lease is active.
    assert (
        await repo.try_claim("owned1", "worker-2", lease_ttl, now=t0 + timedelta(seconds=30))
        is None
    )
    assert (
        await repo.claim_next_recoverable("worker-2", lease_ttl, now=t0 + timedelta(seconds=30))
        is None
    )

    # Worker 1 renews its lease.
    t1 = t0 + timedelta(seconds=30)
    renewed = await repo.renew_lease("owned1", "worker-1", 1, lease_ttl, now=t1)
    assert renewed == t1 + lease_ttl
    # Wrong owner or token cannot renew.
    assert await repo.renew_lease("owned1", "worker-2", 1, lease_ttl, now=t1) is None
    assert await repo.renew_lease("owned1", "worker-1", 2, lease_ttl, now=t1) is None

    # Worker 1 records progress and usage.
    claimed1.stage = PipelineStage.STRUCTURIZE
    claimed1.progress_pct = 55
    claimed1.usage = {"transcribe": {"audio_seconds": 100, "provider": "groq"}}
    assert await repo.update_fenced(claimed1, owner_id="worker-1", lease_token=1, now=t1) is True

    # Lease expires at t1 + 60s; Worker 2 takes over once.
    t2 = t1 + timedelta(seconds=61)
    claimed2 = await repo.claim_next_recoverable(
        "worker-2", lease_ttl, now=t2, default_deadline=timedelta(hours=99)
    )
    assert claimed2 is not None
    assert claimed2.task_id == "owned1"
    assert claimed2.owner_id == "worker-2"
    assert claimed2.lease_token == 2
    assert claimed2.attempt_count == 2
    # Deadline from first claim is preserved, never reset on takeover!
    assert claimed2.deadline_at == t0 + deadline_ttl

    # Another worker cannot claim it again.
    assert await repo.claim_next_recoverable("worker-3", lease_ttl, now=t2) is None

    # Stale Worker 1 tries to update progress, usage, and terminal status -> REJECTED!
    stale = claimed1.model_copy(
        update={
            "status": TaskStatus.FAILED,
            "progress_pct": 99,
            "error": "stale crash",
            "error_code": ErrorCode.INTERNAL,
            "usage": {"stale": True},
        }
    )
    assert await repo.update_fenced(stale, owner_id="worker-1", lease_token=1, now=t2) is False
    assert await repo.renew_lease("owned1", "worker-1", 1, lease_ttl, now=t2) is None

    # DB state still belongs to Worker 2 with intact progress/usage.
    after_stale = await repo.get("owned1")
    assert after_stale is not None
    assert after_stale.status == TaskStatus.PROCESSING
    assert after_stale.owner_id == "worker-2"
    assert after_stale.progress_pct == 55
    assert after_stale.error is None
    assert after_stale.usage == {"transcribe": {"audio_seconds": 100, "provider": "groq"}}

    # Worker 2 progress update cannot regress visible progress_pct.
    claimed2.stage = PipelineStage.TRANSCRIBE
    claimed2.progress_pct = 10
    assert await repo.update_fenced(claimed2, owner_id="worker-2", lease_token=2, now=t2) is True
    assert (await repo.get("owned1")).progress_pct == 55

    # Worker 2 completes task -> terminal state clears lease and blocks second transition.
    claimed2.status = TaskStatus.DONE
    claimed2.progress_pct = 100
    claimed2.result_path = "results/owned1/"
    assert await repo.update_fenced(claimed2, owner_id="worker-2", lease_token=2, now=t2) is True
    done_row = await repo.get("owned1")
    assert done_row is not None
    assert done_row.status == TaskStatus.DONE
    assert done_row.owner_id is None
    assert done_row.lease_expires_at is None

    # Second terminal write even by Worker 2 with same token is rejected.
    claimed2.status = TaskStatus.FAILED
    claimed2.error = "late error"
    assert await repo.update_fenced(claimed2, owner_id="worker-2", lease_token=2, now=t2) is False
    assert (await repo.get("owned1")).status == TaskStatus.DONE
    # Terminal task is never re-claimed.
    assert (
        await repo.claim_next_recoverable("worker-3", lease_ttl, now=t2 + timedelta(hours=1))
        is None
    )


@pytest.mark.asyncio
async def test_mark_deleting_revokes_ownership_hides_task_and_prevents_resurrection(repo):
    t0 = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    task = Task(
        task_id="del1",
        source_kind="s3_object",
        source_key="uploads/u1/lec.mp3",
        input_manifest=_sample_manifest(),
    )
    await repo.create(task)
    claimed = await repo.try_claim("del1", "worker-1", timedelta(seconds=60), now=t0)
    assert claimed is not None

    tombstone = await repo.mark_deleting("del1", now=t0 + timedelta(seconds=5))
    assert tombstone is not None
    assert tombstone.source_key == "uploads/u1/lec.mp3"

    # Externally task is already hidden, lease is revoked, and no worker can claim it.
    assert await repo.get("del1") is None
    assert await repo.is_lease_active("del1", owner_id="worker-1", lease_token=1, now=t0) is False
    assert await repo.renew_lease("del1", "worker-1", 1, timedelta(seconds=60), now=t0) is None
    assert await repo.update_fenced(claimed, owner_id="worker-1", lease_token=1, now=t0) is False
    assert (
        await repo.claim_next_recoverable(
            "worker-2", timedelta(seconds=60), now=t0 + timedelta(hours=1)
        )
        is None
    )

    # Repeated mark_deleting (retry after partial S3 cleanup failure) still returns source_key!
    retry_tombstone = await repo.mark_deleting("del1", now=t0 + timedelta(seconds=10))
    assert retry_tombstone is not None
    assert retry_tombstone.source_key == "uploads/u1/lec.mp3"

    # Final delete removes row permanently; legacy update() also does NOT resurrect it.
    await repo.delete("del1")
    assert await repo.mark_deleting("del1", now=t0 + timedelta(seconds=15)) is None
    await repo.update(claimed)
    assert await repo.get("del1") is None
