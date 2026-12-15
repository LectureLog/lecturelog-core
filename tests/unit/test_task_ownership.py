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


class _SlowWebhook:
    """Вебхук с сетевой задержкой дольше heartbeat_interval."""

    def __init__(self, delay_s: float = 0.08) -> None:
        self._delay_s = delay_s
        self.started = asyncio.Event()
        self.events: list[tuple[str, TaskStatus, str | None, str | None]] = []
        self.cancelled = False

    async def notify(self, task_id: str, status: TaskStatus, error=None, error_code=None) -> None:
        self.started.set()
        try:
            await asyncio.sleep(self._delay_s)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        self.events.append((task_id, status, error, error_code))


@pytest.mark.asyncio
async def test_heartbeat_does_not_cancel_inflight_terminal_webhook_or_skip_cleanup(repo, tmp_path):
    clock = _MutableClock()
    storage = FakeStorage()
    store = TaskInputStore(storage)
    tid = "a1" * 16
    intake = await store.persist_intake(
        task_id=tid,
        work_dir=tmp_path / "w1",
        audio=_FakeUpload("lec.mp3", b"audio-webhook-race"),
    )
    task = Task(
        task_id=tid, source_kind="audio", input_manifest=intake.manifest.model_dump(mode="json")
    )
    await repo.create(task)

    # Вебхук спит 90 мс при heartbeat каждые 10 мс: heartbeat обязан остановиться
    # сразу после update_fenced(DONE) и не отменить доставку вебхука или cleanup.
    webhook = _SlowWebhook(delay_s=0.09)
    svc = _make_service(repo, storage, webhook, clock=clock)
    worker = PipelineWorker(
        service=svc,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w1",
        webhook_notifier=webhook,
        owner_id="worker-1",
        lease_duration=timedelta(seconds=30),
        heartbeat_interval=timedelta(milliseconds=10),
    )

    await worker.start()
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
        await worker.stop()
    finally:
        await worker.stop(cancel_active=True)

    assert not webhook.cancelled
    assert len(webhook.events) == 1
    assert webhook.events[0][:2] == (tid, TaskStatus.DONE)
    done = await repo.get(tid)
    assert done is not None and done.status == TaskStatus.DONE
    assert await storage.list_keys(f"tasks/{tid}/") == []
    assert not intake.work_dir.exists()


@pytest.mark.asyncio
async def test_delete_during_results_upload_cleans_partial_results_and_local_dir(repo, tmp_path):
    clock = _MutableClock()
    tid = "b2" * 16

    class _DeleteMidUploadStorage(FakeStorage):
        def __init__(self) -> None:
            super().__init__()
            self._triggered = False

        async def upload_file(self, src: Path, key: str) -> None:
            await super().upload_file(src, key)
            # После заливки первого файла results/<tid>/ имитируем конкурентный DELETE.
            if key.startswith(f"results/{tid}/") and not self._triggered:
                self._triggered = True
                await repo.mark_deleting(tid, now=clock())

    storage = _DeleteMidUploadStorage()
    store = TaskInputStore(storage)
    intake = await store.persist_intake(
        task_id=tid,
        work_dir=tmp_path / "w1",
        audio=_FakeUpload("lec.mp3", b"audio-mid-upload-delete"),
    )
    task = Task(
        task_id=tid, source_kind="audio", input_manifest=intake.manifest.model_dump(mode="json")
    )
    await repo.create(task)

    webhook = _RecordingWebhook()
    svc = _make_service(repo, storage, webhook, clock=clock)
    worker = PipelineWorker(
        service=svc,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w1",
        owner_id="worker-1",
        lease_duration=timedelta(seconds=30),
        heartbeat_interval=timedelta(seconds=10),
    )

    await worker.start()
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
        await worker.stop()
    finally:
        await worker.stop(cancel_active=True)

    # Частично залитый файл в results/<tid>/, промежуточные tasks/<tid>/ и scratch очищены.
    assert await storage.list_keys(f"results/{tid}/") == []
    assert await storage.list_keys(f"tasks/{tid}/") == []
    assert not intake.work_dir.exists()
    assert webhook.events == []


@pytest.mark.asyncio
async def test_stop_cancel_active_drains_job_and_releases_lease(repo, tmp_path):
    clock = _MutableClock()
    storage = FakeStorage()
    store = TaskInputStore(storage)
    tid = "c3" * 16
    intake = await store.persist_intake(
        task_id=tid,
        work_dir=tmp_path / "w1",
        audio=_FakeUpload("lec.mp3", b"audio-stop-cancel"),
    )
    task = Task(
        task_id=tid, source_kind="audio", input_manifest=intake.manifest.model_dump(mode="json")
    )
    await repo.create(task)

    entered = asyncio.Event()
    gate = asyncio.Event()
    webhook = _RecordingWebhook()
    svc = _make_service(
        repo,
        storage,
        webhook,
        clock=clock,
        transcriber=_FakeTranscriber(gate=gate, entered=entered),
    )
    worker = PipelineWorker(
        service=svc,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w1",
        owner_id="worker-1",
        lease_duration=timedelta(seconds=60),
        heartbeat_interval=timedelta(seconds=20),
    )
    await worker.start()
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

    # Принудительная остановка не должна обрывать release_lease двойной отменой.
    await worker.stop(cancel_active=True)

    released = await repo.get(tid)
    assert released is not None
    assert released.status == TaskStatus.PROCESSING
    assert released.owner_id is None
    assert released.lease_expires_at is None
    # Другой воркер может немедленно подхватить задачу без ожидания истечения аренды.
    reclaimed = await repo.claim_next_recoverable("worker-2", timedelta(seconds=60), now=clock())
    assert reclaimed is not None and reclaimed.task_id == tid


@pytest.mark.asyncio
async def test_worker_terminal_failures_for_deadline_and_integrity_notify_and_clean_workdir(
    repo, tmp_path
):
    clock = _MutableClock()
    storage = FakeStorage()
    store = TaskInputStore(storage)
    webhook = _RecordingWebhook()

    # Сценарий 1: просроченный deadline_at при recover_once -> FAILED + вебхук + очистка work_dir.
    expired_id = "d4" * 16
    intake1 = await store.persist_intake(
        task_id=expired_id,
        work_dir=tmp_path / "w1",
        audio=_FakeUpload("lec.mp3", b"audio-expired"),
    )
    await repo.create(
        Task(
            task_id=expired_id,
            source_kind="audio",
            input_manifest=intake1.manifest.model_dump(mode="json"),
            deadline_at=clock() - timedelta(minutes=1),
        )
    )
    assert intake1.work_dir.exists()

    # Сценарий 2: битый SHA-256 при recover_once -> InputIntegrityError -> FAILED + вебхук.
    corrupt_id = "e5" * 16
    intake2 = await store.persist_intake(
        task_id=corrupt_id,
        work_dir=tmp_path / "w1",
        audio=_FakeUpload("lec.mp3", b"original-bytes"),
    )
    assert intake2.manifest.media_artifact is not None
    storage.objects[intake2.manifest.media_artifact.key] = b"corrupted-bytes"
    await repo.create(
        Task(
            task_id=corrupt_id,
            source_kind="audio",
            input_manifest=intake2.manifest.model_dump(mode="json"),
        )
    )

    worker = PipelineWorker(
        service=_make_service(repo, storage, webhook, clock=clock),
        concurrency=2,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w1",
        webhook_notifier=webhook,
        owner_id="worker-1",
    )

    recovered = await worker.recover_once()
    assert recovered == 0

    t1 = await repo.get(expired_id)
    assert t1 is not None and t1.status == TaskStatus.FAILED
    assert t1.error == "Срок жизни задачи истёк"
    assert not intake1.work_dir.exists()

    t2 = await repo.get(corrupt_id)
    assert t2 is not None and t2.status == TaskStatus.FAILED
    assert not (tmp_path / "w1" / corrupt_id).exists()

    assert len(webhook.events) == 2
    assert {(tid, st) for tid, st, _ in webhook.events} == {
        (expired_id, TaskStatus.FAILED),
        (corrupt_id, TaskStatus.FAILED),
    }

    # Сценарий 3: если update_fenced вернул False (владение утрачено) — вебхук НЕ отправляется.
    lost_id = "f6" * 16
    await repo.create(
        Task(
            task_id=lost_id,
            source_kind="audio",
            input_manifest={"schema_version": 1},
            deadline_at=clock() - timedelta(minutes=1),
        )
    )
    stale_lease = TaskLease(
        task_id=lost_id,
        owner_id="other-worker",
        lease_token=99,
        lease_expires_at=clock() + timedelta(seconds=30),
        attempt_count=1,
        deadline_at=clock() - timedelta(minutes=1),
    )
    lost_task = await repo.get(lost_id)
    assert lost_task is not None
    await worker._fail_fenced_task(lost_task, stale_lease, "Срок жизни задачи истёк", clock())
    assert len(webhook.events) == 2


@pytest.mark.asyncio
async def test_heartbeat_uses_fresh_clock_after_renew_exception(tmp_path):
    clock = _MutableClock()

    class _SlowFailingRepo:
        async def renew_lease(self, task_id, owner_id, lease_token, lease_duration, *, now=None):
            # Имитируем сетевой таймаут БД: за время вызова часы ушли за expires_at.
            clock.advance(seconds=35)
            raise RuntimeError("db timeout")

    worker = PipelineWorker(
        service=object(),
        concurrency=1,
        clock=clock,
        repository=_SlowFailingRepo(),
        owner_id="worker-1",
        lease_duration=timedelta(seconds=30),
        heartbeat_interval=timedelta(milliseconds=10),
    )
    lease = TaskLease(
        task_id="1" * 32,
        owner_id="worker-1",
        lease_token=1,
        lease_expires_at=clock() + timedelta(seconds=30),
        attempt_count=1,
    )
    ownership_lost = asyncio.Event()
    job_task: asyncio.Task[str] = asyncio.create_task(asyncio.sleep(10))
    try:
        await asyncio.wait_for(
            worker._heartbeat_loop(lease, job_task, ownership_lost),
            timeout=2.0,
        )
        assert ownership_lost.is_set()
        with pytest.raises(asyncio.CancelledError):
            await job_task
    finally:
        job_task.cancel()
        await asyncio.gather(job_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_worker_cancelled_ids_does_not_leak_and_checks_after_try_claim(repo, tmp_path):
    clock = _MutableClock()
    storage = FakeStorage()
    webhook = _RecordingWebhook()

    # 1. Отмена неизвестной/уже завершённой задачи не копится в _cancelled_ids.
    worker = PipelineWorker(
        service=_make_service(repo, storage, webhook, clock=clock),
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w1",
        owner_id="worker-1",
    )
    for idx in range(50):
        assert await worker.cancel(f"missing-{idx}") is False
    assert worker._cancelled_ids == set()

    # 2. Отмена, пришедшая во время try_claim, останавливает запуск пайплайна и освобождает аренду.
    tid = "9a" * 16
    await repo.create(
        Task(
            task_id=tid,
            source_kind="audio",
            input_manifest={"schema_version": 1},
        )
    )
    claim_entered = asyncio.Event()
    claim_gate = asyncio.Event()
    orig_try_claim = repo.try_claim

    async def slow_try_claim(*args, **kwargs):
        claim_entered.set()
        await claim_gate.wait()
        return await orig_try_claim(*args, **kwargs)

    repo.try_claim = slow_try_claim  # type: ignore[method-assign]
    transcriber = _FakeTranscriber()
    worker2 = PipelineWorker(
        service=_make_service(repo, storage, webhook, clock=clock, transcriber=transcriber),
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w2",
        owner_id="worker-2",
    )
    await worker2.start()
    try:
        audio_dir = tmp_path / "w2" / tid
        audio_dir.mkdir(parents=True)
        audio_path = audio_dir / "lec.mp3"
        audio_path.write_bytes(b"audio")
        await worker2.enqueue(
            PipelineJob(
                task_id=tid,
                task=Task(task_id=tid, source_kind="audio"),
                source=AudioSource(path=audio_path),
                slide_provider=None,
                work_dir=audio_dir,
            )
        )
        await asyncio.wait_for(claim_entered.wait(), timeout=2.0)
        # Отмена приходит пока _consume ждёт try_claim.
        await worker2.cancel(tid)
        claim_gate.set()
        await worker2.stop()
    finally:
        claim_gate.set()
        await worker2.stop(cancel_active=True)

    assert transcriber.calls == 0
    assert worker2._cancelled_ids == set()
    after = await repo.get(tid)
    assert after is not None and after.owner_id is None


@pytest.mark.asyncio
async def test_pipeline_preserves_existing_usage_when_failing_before_first_stage(repo, tmp_path):
    clock = _MutableClock()
    storage = FakeStorage()
    tid = "7b" * 16
    prior_usage = {
        "transcribe": {
            "audio_seconds": 120,
            "provider": "groq",
            "model": "whisper-large-v3",
            "raw": {},
        },
        "total": {
            "audio_seconds": 120,
            "gemini_prompt": 0,
            "gemini_output": 0,
            "source": "audio",
            "slides_origin": "none",
        },
    }
    await repo.create(
        Task(
            task_id=tid,
            source_kind="audio",
            status=TaskStatus.PENDING,
            usage=prior_usage,
            input_manifest={
                "schema_version": 1,
                "source_kind": "audio",
                "media_kind": "audio",
                "slides_mode": "none",
                "no_slides": False,
            },
        )
    )
    claimed = await repo.try_claim(tid, "worker-2", timedelta(seconds=60), now=clock())
    assert claimed is not None
    lease = TaskLease(
        task_id=tid,
        owner_id="worker-2",
        lease_token=claimed.lease_token,
        lease_expires_at=claimed.lease_expires_at,
        attempt_count=claimed.attempt_count,
    )

    class _ImmediateFailTranscriber:
        async def transcribe(self, audio_path, output_dir, on_progress=None, on_usage=None):
            raise RuntimeError("boom before usage")

    svc = _make_service(
        repo,
        storage,
        _RecordingWebhook(),
        clock=clock,
        transcriber=_ImmediateFailTranscriber(),
    )
    audio = tmp_path / "lec.mp3"
    audio.write_bytes(b"audio")
    with pytest.raises(RuntimeError, match="boom before usage"):
        await svc.run(
            task=claimed,
            source=AudioSource(path=audio),
            slide_provider=None,
            work_dir=tmp_path / tid,
            lease=lease,
        )

    failed = await repo.get(tid)
    assert failed is not None
    assert failed.status == TaskStatus.FAILED
    assert failed.usage == prior_usage


@pytest.mark.asyncio
async def test_preclaimed_lease_renewed_at_consume_start_and_lost_lease_skipped(repo, tmp_path):
    clock = _MutableClock()
    storage = FakeStorage()
    tid = "d4" * 16
    await repo.create(Task(task_id=tid, source_kind="audio", status=TaskStatus.PENDING))
    claimed = await repo.try_claim(tid, "worker-pre", timedelta(seconds=60), now=clock())
    assert claimed is not None
    original_expires = claimed.lease_expires_at
    pre_lease = TaskLease(
        task_id=tid,
        owner_id="worker-pre",
        lease_token=claimed.lease_token,
        lease_expires_at=original_expires,
        attempt_count=claimed.attempt_count,
    )

    observed_leases: list[TaskLease] = []

    class _CaptureLeaseService:
        async def run(self, **kwargs):
            observed_leases.append(kwargs["lease"])
            return "results/ok/"

    # Сдвигаем часы на 45с (имитация долгого ожидания в _queue до старта _consume).
    clock.advance(seconds=45)
    audio = tmp_path / "lec.mp3"
    audio.write_bytes(b"audio-preclaimed")

    worker = PipelineWorker(
        _CaptureLeaseService(),
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "work",
        owner_id="worker-pre",
        lease_duration=timedelta(seconds=60),
        heartbeat_interval=timedelta(seconds=20),
    )
    await worker.start()
    try:
        await worker.enqueue(
            PipelineJob(
                task_id=tid,
                task=claimed,
                source=AudioSource(path=audio),
                slide_provider=None,
                work_dir=tmp_path / "work" / tid,
                lease=pre_lease,
            )
        )
        await worker.stop()
    finally:
        await worker.stop(cancel_active=True)

    assert len(observed_leases) == 1
    assert observed_leases[0].lease_expires_at > original_expires

    # Сценарий 2: pre-claimed аренда утрачена в очереди (renew_lease -> None) —
    # задача пропускается без вызова PipelineService.run и без пометки FAILED.
    tid2 = "d5" * 16
    await repo.create(Task(task_id=tid2, source_kind="audio", status=TaskStatus.PENDING))
    claimed2 = await repo.try_claim(tid2, "worker-old", timedelta(seconds=60), now=clock())
    assert claimed2 is not None
    stale_lease = TaskLease(
        task_id=tid2,
        owner_id="worker-old",
        lease_token=claimed2.lease_token,
        lease_expires_at=claimed2.lease_expires_at,
        attempt_count=claimed2.attempt_count,
    )
    await repo.release_lease(tid2, owner_id="worker-old", lease_token=claimed2.lease_token)
    clock.advance(seconds=120)

    observed_leases.clear()
    worker2 = PipelineWorker(
        _CaptureLeaseService(),
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "work2",
        owner_id="worker-old",
        lease_duration=timedelta(seconds=60),
    )
    await worker2.start()
    try:
        await worker2.enqueue(
            PipelineJob(
                task_id=tid2,
                task=claimed2,
                source=AudioSource(path=audio),
                slide_provider=None,
                work_dir=tmp_path / "work2" / tid2,
                lease=stale_lease,
            )
        )
        await worker2.stop()
    finally:
        await worker2.stop(cancel_active=True)

    assert observed_leases == []
    row2 = await repo.get(tid2)
    assert row2 is not None
    assert row2.owner_id is None
    assert row2.status != TaskStatus.FAILED
