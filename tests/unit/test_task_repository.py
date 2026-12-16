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


@pytest.mark.asyncio
async def test_defer_for_quota_fenced_and_second_deferral_preserves_deadline(repo):
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    task = Task(
        task_id="q1",
        source_kind="audio",
        input_manifest=_sample_manifest(),
    )
    await repo.create(task)
    claimed = await repo.try_claim(
        "q1",
        "worker-1",
        timedelta(hours=3),
        now=t0,
        default_deadline=timedelta(hours=48),
    )
    assert claimed is not None

    # Record progress & usage first.
    t1 = t0 + timedelta(hours=2)
    claimed.stage = PipelineStage.STRUCTURIZE
    claimed.progress_pct = 65
    claimed.usage = {"transcribe": {"audio_seconds": 300, "provider": "groq"}}
    claimed.error = "transient"
    claimed.error_code = ErrorCode.RATE_LIMIT
    assert await repo.update_fenced(claimed, owner_id="worker-1", lease_token=1, now=t1) is True

    # Stale owner/token cannot defer.
    next_retry_1 = t1 + timedelta(hours=6)
    assert (
        await repo.defer_for_quota_fenced(
            claimed,
            owner_id="worker-2",
            lease_token=1,
            reason="rpd_exhausted",
            quota_scope="default:gemini-2.5-pro",
            next_retry_at=next_retry_1,
            wait_deadline_duration=timedelta(hours=48),
            now=t1,
        )
        is None
    )

    # Current owner defers with lower in-memory progress (must NOT regress DB progress).
    claimed_lower = claimed.model_copy(
        update={
            "progress_pct": 40,
            "result_path": "stale/path",
        }
    )
    deferred1 = await repo.defer_for_quota_fenced(
        claimed_lower,
        owner_id="worker-1",
        lease_token=1,
        reason="rpd_exhausted",
        quota_scope="default:gemini-2.5-pro",
        next_retry_at=next_retry_1,
        wait_deadline_duration=timedelta(hours=48),
        now=t1,
    )
    assert deferred1 is not None
    assert deferred1.status == TaskStatus.WAITING_QUOTA
    assert deferred1.stage == PipelineStage.STRUCTURIZE
    assert deferred1.progress_pct == 65
    assert deferred1.usage == {"transcribe": {"audio_seconds": 300, "provider": "groq"}}
    assert deferred1.error is None
    assert deferred1.error_code is None
    assert deferred1.result_path is None
    assert deferred1.owner_id is None
    assert deferred1.lease_expires_at is None
    assert deferred1.defer_reason == "rpd_exhausted"
    assert deferred1.deferred_quota_scope == "default:gemini-2.5-pro"
    assert deferred1.next_retry_at == next_retry_1
    assert deferred1.defer_count == 1
    assert deferred1.first_deferred_at == t1
    assert deferred1.wait_deadline_at == t1 + timedelta(hours=48)
    # deadline_at was t0+48h, extended to >= wait_deadline_at (t1+48h = t0+50h).
    assert deferred1.deadline_at is not None
    assert deferred1.deadline_at >= deferred1.wait_deadline_at

    # Before next_retry_at -> not claimed by claim_next_recoverable or try_claim.
    assert (
        await repo.claim_next_recoverable(
            "worker-2", timedelta(seconds=60), now=next_retry_1 - timedelta(seconds=1)
        )
        is None
    )
    assert await repo.try_claim("q1", "worker-2", timedelta(seconds=60), now=next_retry_1) is None

    # At next_retry_at -> claimed once.
    resumed = await repo.claim_next_recoverable("worker-2", timedelta(minutes=10), now=next_retry_1)
    assert resumed is not None
    assert resumed.task_id == "q1"
    assert resumed.status == TaskStatus.PROCESSING
    assert resumed.lease_token == 2
    assert resumed.first_deferred_at == t1
    assert resumed.wait_deadline_at == t1 + timedelta(hours=48)

    # Brief pause / second deferral must NOT reset first_deferred_at or wait_deadline_at!
    t2 = next_retry_1 + timedelta(minutes=5)
    next_retry_2 = t2 + timedelta(hours=24)
    deferred2 = await repo.defer_for_quota_fenced(
        resumed,
        owner_id="worker-2",
        lease_token=2,
        reason="rpd_exhausted",
        quota_scope="default:gemini-2.5-flash",
        next_retry_at=next_retry_2,
        wait_deadline_duration=timedelta(hours=48),
        now=t2,
    )
    assert deferred2 is not None
    assert deferred2.defer_count == 2
    assert deferred2.first_deferred_at == t1
    assert deferred2.wait_deadline_at == t1 + timedelta(hours=48)
    assert deferred2.deferred_quota_scope == "default:gemini-2.5-flash"
    assert deferred2.next_retry_at == next_retry_2

    # When wait_deadline_at expires even though next_retry_at is in the future, it IS claimable!
    t_expired = t1 + timedelta(hours=48)
    claimed_expired = await repo.claim_next_recoverable(
        "worker-3", timedelta(seconds=60), now=t_expired
    )
    assert claimed_expired is not None
    assert claimed_expired.task_id == "q1"
    assert claimed_expired.wait_deadline_at == t1 + timedelta(hours=48)


@pytest.mark.asyncio
async def test_claim_next_recoverable_staggers_simultaneous_waiting_quota(repo):
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    reset_at = t0 + timedelta(hours=4)
    for idx, tid in enumerate(["wq1", "wq2", "wq3"]):
        await repo.create(
            Task(
                task_id=tid,
                source_kind="audio",
                status=TaskStatus.WAITING_QUOTA,
                input_manifest=_sample_manifest(),
                defer_reason="rpd_exhausted",
                deferred_quota_scope="default:gemini-2.5-pro",
                next_retry_at=reset_at,
                defer_count=1,
                first_deferred_at=t0,
                wait_deadline_at=t0 + timedelta(hours=48),
                created_at=t0 + timedelta(seconds=idx),
            )
        )

    stagger = timedelta(seconds=5)
    # At reset_at: only wq1 wakes up; wq2 and wq3 are staggered to reset_at + 5s.
    first = await repo.claim_next_recoverable(
        "worker-1", timedelta(seconds=60), now=reset_at, wakeup_stagger=stagger
    )
    assert first is not None and first.task_id == "wq1"
    assert (
        await repo.claim_next_recoverable(
            "worker-2", timedelta(seconds=60), now=reset_at, wakeup_stagger=stagger
        )
        is None
    )
    assert (await repo.get("wq2")).next_retry_at == reset_at + stagger
    assert (await repo.get("wq3")).next_retry_at == reset_at + stagger

    # At reset_at + 5s: only wq2 wakes up; wq3 shifts to reset_at + 10s.
    second = await repo.claim_next_recoverable(
        "worker-2", timedelta(seconds=60), now=reset_at + stagger, wakeup_stagger=stagger
    )
    assert second is not None and second.task_id == "wq2"
    assert (
        await repo.claim_next_recoverable(
            "worker-3", timedelta(seconds=60), now=reset_at + stagger, wakeup_stagger=stagger
        )
        is None
    )
    assert (await repo.get("wq3")).next_retry_at == reset_at + stagger * 2

    # At reset_at + 10s: wq3 wakes up.
    third = await repo.claim_next_recoverable(
        "worker-3", timedelta(seconds=60), now=reset_at + stagger * 2, wakeup_stagger=stagger
    )
    assert third is not None and third.task_id == "wq3"


@pytest.mark.asyncio
async def test_update_and_update_fenced_clear_defer_fields_on_done_and_stale_ignores_waiting(repo):
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    waiting_no_manifest = Task(
        task_id="wq-legacy",
        source_kind="audio",
        status=TaskStatus.WAITING_QUOTA,
        defer_reason="rpd_exhausted",
        deferred_quota_scope="default:gemini-2.5-pro",
        next_retry_at=t0 + timedelta(hours=1),
    )
    await repo.create(waiting_no_manifest)
    # mark_stale_as_interrupted must NOT touch WAITING_QUOTA.
    assert await repo.mark_stale_as_interrupted(now=t0) == 0
    assert (await repo.get("wq-legacy")).status == TaskStatus.WAITING_QUOTA

    # update() -> DONE clears defer_reason/deferred_quota_scope/next_retry_at.
    waiting_no_manifest.status = TaskStatus.DONE
    waiting_no_manifest.result_path = "results/wq-legacy/"
    await repo.update(waiting_no_manifest)
    done_legacy = await repo.get("wq-legacy")
    assert done_legacy.status == TaskStatus.DONE
    assert done_legacy.defer_reason is None
    assert done_legacy.deferred_quota_scope is None
    assert done_legacy.next_retry_at is None

    # update_fenced() -> DONE clears defer_reason/deferred_quota_scope/next_retry_at.
    t_fenced = Task(
        task_id="wq-fenced",
        source_kind="audio",
        status=TaskStatus.WAITING_QUOTA,
        input_manifest=_sample_manifest(),
        defer_reason="rpd_exhausted",
        deferred_quota_scope="default:gemini-2.5-pro",
        next_retry_at=t0,
        defer_count=1,
        first_deferred_at=t0 - timedelta(hours=1),
        wait_deadline_at=t0 + timedelta(hours=47),
    )
    await repo.create(t_fenced)
    claimed = await repo.claim_next_recoverable("worker-1", timedelta(seconds=60), now=t0)
    assert claimed is not None
    claimed.status = TaskStatus.DONE
    claimed.progress_pct = 100
    claimed.result_path = "results/wq-fenced/"
    assert await repo.update_fenced(claimed, owner_id="worker-1", lease_token=1, now=t0) is True
    done_fenced = await repo.get("wq-fenced")
    assert done_fenced.status == TaskStatus.DONE
    assert done_fenced.defer_reason is None
    assert done_fenced.deferred_quota_scope is None
    assert done_fenced.next_retry_at is None
    # Audit counters preserved.
    assert done_fenced.defer_count == 1
    assert done_fenced.first_deferred_at == t0 - timedelta(hours=1)


@pytest.mark.asyncio
async def test_fenced_writes_reject_exact_expiry_boundary_and_stale_tokens(repo):
    from lecturelog.domain.checkpoints import TaskCheckpoint

    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    sample_cp = TaskCheckpoint(
        task_id="fence-edge",
        stage="transcribe",
        unit_key="srt",
        fingerprint="fp-1",
        artifact_key="tasks/fence-edge/checkpoints/transcribe/transcript.srt",
        artifact_sha256="a" * 64,
        artifact_size_bytes=10,
    )
    lease_ttl = timedelta(seconds=60)
    exact_expiry = t0 + lease_ttl
    past_expiry = exact_expiry + timedelta(seconds=1)

    task = Task(task_id="fence-edge", source_kind="audio", input_manifest=_sample_manifest())
    await repo.create(task)
    claimed = await repo.try_claim("fence-edge", "worker-1", lease_ttl, now=t0)
    assert claimed is not None
    assert claimed.lease_expires_at == exact_expiry

    # За 1 секунду до истечения — аренда активна.
    assert (
        await repo.is_lease_active(
            "fence-edge",
            owner_id="worker-1",
            lease_token=1,
            now=exact_expiry - timedelta(seconds=1),
        )
        is True
    )

    # На точной границе lease_expires_at == now и после ВСЕ fenced-методы отклоняют запись.
    for expired_now in (exact_expiry, past_expiry):
        assert (
            await repo.is_lease_active(
                "fence-edge", owner_id="worker-1", lease_token=1, now=expired_now
            )
            is False
        )
        assert (
            await repo.renew_lease(
                "fence-edge",
                owner_id="worker-1",
                lease_token=1,
                lease_duration=lease_ttl,
                now=expired_now,
            )
            is None
        )
        claimed.progress_pct = 55
        assert (
            await repo.update_fenced(claimed, owner_id="worker-1", lease_token=1, now=expired_now)
            is False
        )
        assert (
            await repo.save_checkpoint_fenced(
                sample_cp,
                owner_id="worker-1",
                lease_token=1,
                now=expired_now,
            )
            is False
        )
        assert (
            await repo.defer_for_quota_fenced(
                claimed,
                owner_id="worker-1",
                lease_token=1,
                reason="rpd_exhausted",
                quota_scope="default:gemini-2.5-pro",
                next_retry_at=expired_now + timedelta(hours=1),
                wait_deadline_duration=timedelta(hours=48),
                now=expired_now,
            )
            is None
        )

    # После перехвата новым владельцем старый токен отклоняется даже с «ранним» now.
    reclaimed = await repo.try_claim("fence-edge", "worker-2", lease_ttl, now=exact_expiry)
    assert reclaimed is not None
    assert reclaimed.lease_token == 2
    assert await repo.update_fenced(claimed, owner_id="worker-1", lease_token=1, now=t0) is False
    assert (
        await repo.save_checkpoint_fenced(
            sample_cp,
            owner_id="worker-1",
            lease_token=1,
            now=t0,
        )
        is False
    )
    assert (
        await repo.renew_lease(
            "fence-edge", owner_id="worker-1", lease_token=1, lease_duration=lease_ttl, now=t0
        )
        is None
    )

    # Новый владелец успешно пишет; перевод в FAILED принудительно обнуляет result_path.
    reclaimed.status = TaskStatus.FAILED
    reclaimed.result_path = "results/fence-edge/stale/"
    reclaimed.error = "boom"
    assert (
        await repo.update_fenced(
            reclaimed, owner_id="worker-2", lease_token=2, now=exact_expiry + timedelta(seconds=5)
        )
        is True
    )
    failed = await repo.get("fence-edge")
    assert failed is not None
    assert failed.status == TaskStatus.FAILED
    assert failed.result_path is None


@pytest.mark.asyncio
async def test_mark_stale_as_interrupted_covers_legacy_pending_and_processing(repo):
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)

    # Legacy задачи без input_manifest (PENDING/PROCESSING без активной аренды) -> INTERRUPTED.
    await repo.create(Task(task_id="legacy-pend", source_kind="audio", status=TaskStatus.PENDING))
    await repo.create(
        Task(task_id="legacy-proc", source_kind="audio", status=TaskStatus.PROCESSING)
    )
    # Активная аренда без input_manifest -> НЕ трогаем.
    await repo.create(Task(task_id="legacy-active", source_kind="audio", status=TaskStatus.PENDING))
    assert (
        await repo.try_claim("legacy-active", "worker-1", timedelta(seconds=60), now=t0) is not None
    )
    # Durable задачи с input_manifest (PENDING и PROCESSING) -> НЕ трогаем.
    await repo.create(
        Task(
            task_id="durable-pend",
            source_kind="audio",
            status=TaskStatus.PENDING,
            input_manifest=_sample_manifest(),
        )
    )
    await repo.create(
        Task(
            task_id="durable-proc",
            source_kind="audio",
            status=TaskStatus.PROCESSING,
            input_manifest=_sample_manifest(),
        )
    )

    count = await repo.mark_stale_as_interrupted(now=t0 + timedelta(seconds=10))
    assert count == 2
    assert (await repo.get("legacy-pend")).status == TaskStatus.INTERRUPTED
    assert (await repo.get("legacy-proc")).status == TaskStatus.INTERRUPTED
    assert (await repo.get("legacy-active")).status == TaskStatus.PROCESSING
    assert (await repo.get("durable-pend")).status == TaskStatus.PENDING
    assert (await repo.get("durable-proc")).status == TaskStatus.PROCESSING
