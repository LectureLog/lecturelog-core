from __future__ import annotations

import asyncio
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from lecturelog.application.durable_inputs import TaskInputStore
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.use_cases.delete_task import DeleteTaskUseCase
from lecturelog.application.worker import PipelineJob, PipelineWorker, WorkDirSweeper
from lecturelog.config.settings import WorkerConfig
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.exceptions import TaskOwnershipLost
from lecturelog.domain.media_source import AudioSource
from lecturelog.domain.models import Section, Task, TaskLease, Topic
from lecturelog.domain.ports import ExportResult
from lecturelog.infrastructure.persistence.orm import Base
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from tests.support.fake_storage import FakeStorage


class _MutableClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 15, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


class _FakeUpload:
    def __init__(self, filename: str, payload: bytes) -> None:
        self.filename = filename
        self._payload = payload
        self._sent = False

    async def read(self, size: int = -1) -> bytes:
        if self._sent:
            return b""
        self._sent = True
        return self._payload


class _FakeTranscriber:
    def __init__(self, *, gate: asyncio.Event | None = None, entered: asyncio.Event | None = None):
        self.calls = 0
        self._gate = gate
        self._entered = entered

    async def transcribe(self, audio_path: Path, output_dir: Path, on_progress=None, on_usage=None):
        self.calls += 1
        if self._entered is not None:
            self._entered.set()
        if self._gate is not None:
            await self._gate.wait()
        output_dir.mkdir(parents=True, exist_ok=True)
        srt = output_dir / "transcript.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:05,000\nhello\n", encoding="utf-8")
        if on_progress is not None:
            r = on_progress(100)
            if r is not None:
                await r
        if on_usage is not None:
            r = on_usage({"audio_seconds": 30, "provider": "groq", "model": "whisper-large-v3"})
            if r is not None:
                await r
        return srt


class _FakeStructurizer:
    def __init__(self, *, gate: asyncio.Event | None = None, entered: asyncio.Event | None = None):
        self.calls = 0
        self._gate = gate
        self._entered = entered

    async def structurize(
        self, srt_path, slide_images, output_dir, on_progress=None, on_usage=None
    ):
        self.calls += 1
        if self._entered is not None:
            self._entered.set()
        if self._gate is not None:
            await self._gate.wait()
        if on_usage is not None:
            r = on_usage(
                {
                    "provider": "gemini",
                    "model": "google/gemini-3.6-flash",
                    "prompt": 10,
                    "output": 5,
                }
            )
            if r is not None:
                await r
        sec = Section(title="Раздел 1", start="0:00", end="0:05", content="Текст", slide_indices=[])
        return [Topic(title="Тема 1", start="0:00", end="0:05", sections=[sec], slide_indices=[])]


class _FakeCutter:
    async def cut(self, source_path: Path, sections, output_dir: Path) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        frag = output_dir / "s0.mp3"
        frag.write_bytes(b"mp3-frag")
        return [frag]


class _FakeExporter:
    async def export(
        self, topics, media_fragments, slide_images, output_dir: Path, media_kind: str
    ) -> ExportResult:
        out = output_dir / "output"
        out.mkdir(parents=True, exist_ok=True)
        (out / "конспект.md").write_text("# Конспект", encoding="utf-8")
        return ExportResult(output_root=out, media_targets=[], slide_targets={})


class _RecordingWebhook:
    def __init__(self) -> None:
        self.events: list[tuple[str, TaskStatus, str | None]] = []

    async def notify(self, task_id: str, status: TaskStatus, error=None, error_code=None) -> None:
        self.events.append((task_id, status, error_code))


@pytest.fixture
async def repo():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield PostgresTaskRepository(session_factory=factory)
    await engine.dispose()


def _make_service(
    repo, storage, webhook, *, clock=None, transcriber=None, structurizer=None
) -> PipelineService:
    kwargs = {
        "repository": repo,
        "transcriber": transcriber or _FakeTranscriber(),
        "structurizer": structurizer or _FakeStructurizer(),
        "audio_cutter": _FakeCutter(),
        "exporter": _FakeExporter(),
        "progress_plan_factory": ProgressPlan.for_audio,
        "webhook_notifier": webhook,
        "storage": storage,
    }
    if clock is not None:
        kwargs["clock"] = clock
    return PipelineService(**kwargs)


def test_worker_config_rejects_heartbeat_not_shorter_than_lease(monkeypatch):
    monkeypatch.setenv("TASK_LEASE_SECONDS", "30")
    monkeypatch.setenv("TASK_HEARTBEAT_INTERVAL_SECONDS", "30")
    with pytest.raises(ValueError, match="TASK_HEARTBEAT_INTERVAL_SECONDS"):
        WorkerConfig(_env_file=None)


@pytest.mark.asyncio
async def test_worker_renews_lease_and_second_worker_does_not_interrupt(repo, tmp_path):
    clock = _MutableClock()
    storage = FakeStorage()
    store = TaskInputStore(storage)
    tid = "a" * 32
    intake = await store.persist_intake(
        task_id=tid,
        work_dir=tmp_path / "w1",
        audio=_FakeUpload("lec.mp3", b"audio-bytes"),
    )
    task = Task(
        task_id=tid, source_kind="audio", input_manifest=intake.manifest.model_dump(mode="json")
    )
    await repo.create(task)

    entered = asyncio.Event()
    gate = asyncio.Event()
    webhook = _RecordingWebhook()
    svc1 = _make_service(
        repo,
        storage,
        webhook,
        clock=clock,
        transcriber=_FakeTranscriber(gate=gate, entered=entered),
    )
    svc2 = _make_service(repo, storage, webhook, clock=clock)

    worker1 = PipelineWorker(
        service=svc1,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w1",
        owner_id="worker-1",
        lease_duration=timedelta(seconds=30),
        heartbeat_interval=timedelta(milliseconds=20),
    )
    worker2 = PipelineWorker(
        service=svc2,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w2",
        owner_id="worker-2",
        lease_duration=timedelta(seconds=30),
        heartbeat_interval=timedelta(milliseconds=20),
    )

    await worker1.start()
    await worker2.start()
    try:
        await worker1.enqueue(
            PipelineJob(
                task_id=tid,
                task=task,
                source=intake.source,
                slide_provider=None,
                work_dir=intake.work_dir,
            )
        )
        await asyncio.wait_for(entered.wait(), timeout=2.0)

        first_snapshot = await repo.get(tid)
        assert first_snapshot is not None
        assert first_snapshot.owner_id == "worker-1"
        initial_expiry = first_snapshot.lease_expires_at

        # Продвигаем часы на 15 сек и даём heartbeat продлить аренду.
        clock.advance(seconds=15)
        await asyncio.sleep(0.06)

        renewed_snapshot = await repo.get(tid)
        assert renewed_snapshot is not None
        assert renewed_snapshot.lease_expires_at is not None
        assert initial_expiry is not None
        assert renewed_snapshot.lease_expires_at > initial_expiry

        # Старт второго процесса: mark_stale_as_interrupted и recover_once не прерывают worker-1.
        assert await repo.mark_stale_as_interrupted(now=clock()) == 0
        assert await worker2.recover_once() == 0

        gate.set()
        await worker1.stop()
        await worker2.stop()
    finally:
        gate.set()
        await worker1.stop(cancel_active=True)
        await worker2.stop(cancel_active=True)

    done = await repo.get(tid)
    assert done is not None
    assert done.status == TaskStatus.DONE
    assert done.attempt_count == 1
    assert len(webhook.events) == 1
    assert webhook.events[0][:2] == (tid, TaskStatus.DONE)


@pytest.mark.asyncio
async def test_restart_before_first_request_recovers_and_cleans_intermediates_after_export(
    repo, tmp_path
):
    clock = _MutableClock()
    storage = FakeStorage()
    store = TaskInputStore(storage)
    tid = "b" * 32
    intake = await store.persist_intake(
        task_id=tid,
        work_dir=tmp_path / "proc1",
        audio=_FakeUpload("lec.mp3", b"durable-audio"),
    )
    task = Task(
        task_id=tid, source_kind="audio", input_manifest=intake.manifest.model_dump(mode="json")
    )
    await repo.create(task)

    # Имитируем потерю локального work_dir до первого запроса (рестарт процесса).
    shutil.rmtree(tmp_path / "proc1")

    webhook = _RecordingWebhook()
    svc = _make_service(repo, storage, webhook, clock=clock)
    worker = PipelineWorker(
        service=svc,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "proc2",
        owner_id="worker-restarted",
        lease_duration=timedelta(seconds=60),
        heartbeat_interval=timedelta(seconds=20),
    )
    await worker.start()
    try:
        assert await repo.mark_stale_as_interrupted(now=clock()) == 0
        recovered = await worker.recover_once()
        assert recovered == 1
        await worker.stop()
    finally:
        await worker.stop(cancel_active=True)

    done = await repo.get(tid)
    assert done is not None
    assert done.status == TaskStatus.DONE
    assert done.result_path == f"results/{tid}/"
    assert await storage.list_keys(f"results/{tid}/") != []
    # После подтверждённого экспорта промежуточные артефакты tasks/<id>/ очищены.
    assert await storage.list_keys(f"tasks/{tid}/") == []
    assert not (tmp_path / "proc2" / tid).exists()


@pytest.mark.asyncio
async def test_stale_owner_loses_fencing_and_cannot_corrupt_new_owner_or_send_webhook(
    repo, tmp_path
):
    clock = _MutableClock()
    storage = FakeStorage()
    store = TaskInputStore(storage)
    tid = "c" * 32
    intake = await store.persist_intake(
        task_id=tid,
        work_dir=tmp_path / "w1",
        audio=_FakeUpload("lec.mp3", b"audio-bytes"),
    )
    task = Task(
        task_id=tid, source_kind="audio", input_manifest=intake.manifest.model_dump(mode="json")
    )
    await repo.create(task)

    # Worker 1 захватывает задачу, затем «замирает» (без heartbeat).
    claimed1 = await repo.try_claim(
        tid,
        "worker-1",
        timedelta(seconds=30),
        now=clock(),
        default_deadline=timedelta(hours=48),
    )
    assert claimed1 is not None
    lease1 = TaskLease(
        task_id=tid,
        owner_id="worker-1",
        lease_token=claimed1.lease_token,
        lease_expires_at=claimed1.lease_expires_at,
        attempt_count=claimed1.attempt_count,
        deadline_at=claimed1.deadline_at,
    )
    original_deadline = claimed1.deadline_at

    # Аренда истекает, Worker 2 подхватывает задачу один раз и доводит до DONE.
    clock.advance(seconds=35)
    webhook = _RecordingWebhook()
    svc2 = _make_service(repo, storage, webhook, clock=clock)
    worker2 = PipelineWorker(
        service=svc2,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w2",
        owner_id="worker-2",
        lease_duration=timedelta(seconds=60),
        heartbeat_interval=timedelta(seconds=20),
    )
    await worker2.start()
    try:
        assert await worker2.recover_once() == 1
        await worker2.stop()
    finally:
        await worker2.stop(cancel_active=True)

    done = await repo.get(tid)
    assert done is not None
    assert done.status == TaskStatus.DONE
    assert done.attempt_count == 2
    assert done.deadline_at == original_deadline
    assert len(webhook.events) == 1

    # Запоздалый Worker 1 пытается выполнить пайплайн со старым lease1 -> TaskOwnershipLost,
    # БД и вебхук не затронуты.
    svc1 = _make_service(repo, storage, webhook, clock=clock)
    with pytest.raises(TaskOwnershipLost):
        await svc1.run(
            task=claimed1,
            source=AudioSource(path=intake.media_path),
            slide_provider=None,
            work_dir=intake.work_dir,
            lease=lease1,
        )

    after = await repo.get(tid)
    assert after is not None
    assert after.status == TaskStatus.DONE
    assert after.result_path == f"results/{tid}/"
    assert after.attempt_count == 2
    assert len(webhook.events) == 1


@pytest.mark.asyncio
async def test_delete_during_processing_stops_new_work_and_prevents_resurrection(repo, tmp_path):
    clock = _MutableClock()
    storage = FakeStorage()
    store = TaskInputStore(storage)
    tid = "d" * 32
    intake = await store.persist_intake(
        task_id=tid,
        work_dir=tmp_path / "w1",
        audio=_FakeUpload("lec.mp3", b"audio-to-delete"),
    )
    task = Task(
        task_id=tid,
        source_kind="audio",
        input_manifest=intake.manifest.model_dump(mode="json"),
    )
    await repo.create(task)

    entered = asyncio.Event()
    gate = asyncio.Event()
    transcriber = _FakeTranscriber(gate=gate, entered=entered)
    structurizer = _FakeStructurizer()
    webhook = _RecordingWebhook()
    svc = _make_service(
        repo,
        storage,
        webhook,
        clock=clock,
        transcriber=transcriber,
        structurizer=structurizer,
    )
    worker = PipelineWorker(
        service=svc,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w1",
        owner_id="worker-1",
        lease_duration=timedelta(seconds=30),
        heartbeat_interval=timedelta(milliseconds=20),
    )
    worker2 = PipelineWorker(
        service=_make_service(repo, storage, webhook, clock=clock),
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w2",
        owner_id="worker-2",
        lease_duration=timedelta(seconds=30),
        heartbeat_interval=timedelta(milliseconds=20),
    )

    await worker.start()
    await worker2.start()
    try:
        await worker.enqueue(
            PipelineJob(
                task_id=tid,
                task=task,
                source=intake.source,
                slide_provider=None,
                work_dir=intake.work_dir,
            )
        )
        await asyncio.wait_for(entered.wait(), timeout=2.0)

        claimed = await repo.get(tid)
        assert claimed is not None
        stale_lease = TaskLease(
            task_id=tid,
            owner_id=claimed.owner_id or "worker-1",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at or (clock() + timedelta(seconds=30)),
            attempt_count=claimed.attempt_count,
            deadline_at=claimed.deadline_at,
        )

        # DELETE отзывает аренду, отменяет и дренит задачу и чистит локальный scratch + MinIO.
        uc = DeleteTaskUseCase(
            repository=repo,
            storage=storage,
            cancel_running=worker.cancel,
            work_dir=tmp_path / "w1",
        )
        await uc.execute(tid)

        # Новые стадии (structurize) не запускались, строка и артефакты удалены.
        assert structurizer.calls == 0
        assert await repo.get(tid) is None
        assert await storage.list_keys(f"tasks/{tid}/") == []
        assert await storage.list_keys(f"results/{tid}/") == []
        assert not (tmp_path / "w1" / tid).exists()
        assert len(webhook.events) == 0

        # Новый старт/подбор второго воркера не воскрешает задачу.
        assert await worker2.recover_once() == 0

        # Запоздалый запуск прежнего владельца -> TaskOwnershipLost, без артефактов.
        late_dir = tmp_path / "late" / tid
        late_dir.mkdir(parents=True)
        late_audio = late_dir / "lec.mp3"
        late_audio.write_bytes(b"late-bytes")
        late_svc = _make_service(repo, storage, webhook, clock=clock)
        with pytest.raises(TaskOwnershipLost):
            await late_svc.run(
                task=claimed,
                source=AudioSource(path=late_audio),
                slide_provider=None,
                work_dir=late_dir,
                lease=stale_lease,
            )

        assert await repo.get(tid) is None
        assert await storage.list_keys(f"tasks/{tid}/") == []
        assert await storage.list_keys(f"results/{tid}/") == []
        assert len(webhook.events) == 0
    finally:
        gate.set()
        await worker.stop(cancel_active=True)
        await worker2.stop(cancel_active=True)


@pytest.mark.asyncio
async def test_sweeper_protects_active_durable_and_sibling_tasks_and_cleans_confirmed_or_expired(
    repo, tmp_path
):
    clock = _MutableClock()
    storage = FakeStorage()
    store = TaskInputStore(storage)

    active_id = "1" * 32
    sibling_id = "2" * 32
    done_confirmed_id = "3" * 32
    done_unconfirmed_id = "4" * 32
    failed_recent_id = "5" * 32
    failed_expired_id = "6" * 32
    inflight_intake_id = "7" * 32

    same_audio = b"identical-lecture-payload"

    for tid in (
        active_id,
        sibling_id,
        done_confirmed_id,
        done_unconfirmed_id,
        failed_recent_id,
        failed_expired_id,
        inflight_intake_id,
    ):
        await store.persist_intake(
            task_id=tid,
            work_dir=tmp_path / "intake",
            audio=_FakeUpload("same.mp3", same_audio),
        )

    # 1. Активная PROCESSING с арендой.
    await repo.create(
        Task(
            task_id=active_id,
            source_kind="audio",
            status=TaskStatus.PENDING,
            input_manifest={"schema_version": 1},
            created_at=clock(),
            updated_at=clock(),
        )
    )
    assert await repo.try_claim(active_id, "w-1", timedelta(minutes=5), now=clock()) is not None

    # 2. Соседняя PENDING задача с идентичным содержимым.
    await repo.create(
        Task(
            task_id=sibling_id,
            source_kind="audio",
            status=TaskStatus.PENDING,
            input_manifest={"schema_version": 1},
            created_at=clock(),
            updated_at=clock(),
        )
    )

    # 3. DONE с подтверждённым экспортом в results/<id>/.
    await repo.create(
        Task(
            task_id=done_confirmed_id,
            source_kind="audio",
            status=TaskStatus.DONE,
            result_path=f"results/{done_confirmed_id}/",
            input_manifest={"schema_version": 1},
            created_at=clock(),
            updated_at=clock(),
        )
    )
    storage.objects[f"results/{done_confirmed_id}/output/конспект.md"] = b"# ok"

    # 4. DONE без подтверждённых объектов в results/<id>/ (экспорт не подтверждён).
    await repo.create(
        Task(
            task_id=done_unconfirmed_id,
            source_kind="audio",
            status=TaskStatus.DONE,
            result_path=f"results/{done_unconfirmed_id}/",
            input_manifest={"schema_version": 1},
            created_at=clock(),
            updated_at=clock(),
        )
    )

    # 5. FAILED в пределах retention (1 час назад при retention=24ч).
    await repo.create(
        Task(
            task_id=failed_recent_id,
            source_kind="audio",
            status=TaskStatus.FAILED,
            input_manifest={"schema_version": 1},
            created_at=clock() - timedelta(hours=1),
            updated_at=clock() - timedelta(hours=1),
        )
    )

    # 6. FAILED старше retention (30 часов назад при retention=24ч).
    await repo.create(
        Task(
            task_id=failed_expired_id,
            source_kind="audio",
            status=TaskStatus.FAILED,
            input_manifest={"schema_version": 1},
            created_at=clock() - timedelta(hours=30),
            updated_at=clock() - timedelta(hours=30),
        )
    )

    # 7. inflight_intake_id намеренно не создан в БД (идёт POST /tasks).

    sweeper = WorkDirSweeper(
        repository=repo,
        work_root=tmp_path,
        failed_retention=timedelta(hours=24),
        clock=clock,
        storage=storage,
    )
    res = await sweeper.sweep()

    assert res.artifacts_deleted == 2
    # Очищены только подтверждённая DONE и просроченная FAILED.
    assert await storage.list_keys(f"tasks/{done_confirmed_id}/") == []
    assert await storage.list_keys(f"results/{done_confirmed_id}/") != []
    assert await storage.list_keys(f"tasks/{failed_expired_id}/") == []
    # Защищены: активная, соседняя с идентичными входами, неподтверждённый экспорт,
    # свежая FAILED и незавершённый приём без строки в БД.
    assert await storage.list_keys(f"tasks/{active_id}/") != []
    assert await storage.list_keys(f"tasks/{sibling_id}/") != []
    assert await storage.list_keys(f"tasks/{done_unconfirmed_id}/") != []
    assert await storage.list_keys(f"tasks/{failed_recent_id}/") != []
    assert await storage.list_keys(f"tasks/{inflight_intake_id}/") != []


@pytest.mark.asyncio
async def test_legacy_interrupted_semantics_and_no_second_terminal_transition(repo):
    clock = _MutableClock()
    legacy_id = "e" * 32
    recoverable_id = "f" * 32
    done_id = "0" * 32

    await repo.create(
        Task(
            task_id=legacy_id,
            source_kind="audio",
            status=TaskStatus.PROCESSING,
            input_manifest=None,
        )
    )
    await repo.create(
        Task(
            task_id=recoverable_id,
            source_kind="audio",
            status=TaskStatus.PROCESSING,
            input_manifest={"schema_version": 1, "source_kind": "audio"},
        )
    )
    await repo.create(
        Task(
            task_id=done_id,
            source_kind="audio",
            status=TaskStatus.DONE,
            progress_pct=100,
            result_path=f"results/{done_id}/",
            input_manifest=None,
        )
    )

    interrupted = await repo.mark_stale_as_interrupted(now=clock())
    assert interrupted == 1

    legacy = await repo.get(legacy_id)
    assert legacy is not None and legacy.status == TaskStatus.INTERRUPTED

    recoverable = await repo.get(recoverable_id)
    assert recoverable is not None and recoverable.status == TaskStatus.PROCESSING

    # Завершённая задача читаема, не захватывается и не переводится в другой терминальный статус.
    assert await repo.try_claim(done_id, "w-1", timedelta(seconds=60), now=clock()) is None
    done = await repo.get(done_id)
    assert done is not None
    assert done.status == TaskStatus.DONE
    assert done.result_path == f"results/{done_id}/"
    done.status = TaskStatus.FAILED
    assert not await repo.update_fenced(done, owner_id="w-1", lease_token=0, now=clock())
    still_done = await repo.get(done_id)
    assert still_done is not None and still_done.status == TaskStatus.DONE
