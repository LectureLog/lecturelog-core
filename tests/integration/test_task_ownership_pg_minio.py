from __future__ import annotations

import asyncio
import io
import os
import shutil
import subprocess
import sys
import uuid
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import aioboto3
import httpx
import pytest
from aiobotocore.config import AioConfig
from sqlalchemy import text

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.use_cases.delete_task import DeleteTaskUseCase
from lecturelog.application.worker import PipelineJob, PipelineWorker, WorkDirSweeper
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.exceptions import TaskOwnershipLost
from lecturelog.domain.media_source import AudioSource
from lecturelog.domain.models import Section, Task, TaskLease, Topic
from lecturelog.domain.ports import ExportResult
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory
from lecturelog.infrastructure.persistence.orm import TaskRow
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.storage.s3_storage import S3Storage

_REQUIRED_ENV = (
    "TEST_PG_URL",
    "TEST_MINIO_ENDPOINT",
    "TEST_MINIO_ACCESS_KEY",
    "TEST_MINIO_SECRET_KEY",
    "TEST_MINIO_BUCKET",
)


def _missing_env() -> list[str]:
    return [name for name in _REQUIRED_ENV if not os.environ.get(name)]


pytestmark = [
    pytest.mark.skipif(
        bool(_missing_env()),
        reason="PG+MinIO integration test requires TEST_PG_URL and TEST_MINIO_* env vars",
    ),
    pytest.mark.asyncio,
]


class _MutableClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 15, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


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
            res = on_progress(100)
            if res is not None:
                await res
        if on_usage is not None:
            res = on_usage({"audio_seconds": 30, "provider": "groq", "model": "whisper-large-v3"})
            if res is not None:
                await res
        return srt


class _FakeStructurizer:
    def __init__(self, *, tag: str = "v1") -> None:
        self.calls = 0
        self._tag = tag

    async def structurize(
        self, srt_path, slide_images, output_dir, on_progress=None, on_usage=None
    ):
        self.calls += 1
        if on_usage is not None:
            res = on_usage(
                {
                    "provider": "gemini",
                    "model": "google/gemini-3.6-flash",
                    "prompt": 20,
                    "output": 10,
                }
            )
            if res is not None:
                await res
        sec = Section(
            title=f"Раздел {self._tag}",
            start="0:00",
            end="0:05",
            content=f"Текст {self._tag}",
            slide_indices=[],
        )
        return [
            Topic(
                title=f"Тема {self._tag}",
                start="0:00",
                end="0:05",
                sections=[sec],
                slide_indices=[],
            )
        ]


class _FakeCutter:
    async def cut(self, source_path: Path, sections, output_dir: Path) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        frag = output_dir / "s0.mp3"
        frag.write_bytes(b"mp3-frag")
        return [frag]


class _FakeExporter:
    def __init__(self, *, tag: str = "v1") -> None:
        self._tag = tag

    async def export(
        self, topics, media_fragments, slide_images, output_dir: Path, media_kind: str
    ) -> ExportResult:
        out = output_dir / "output"
        out.mkdir(parents=True, exist_ok=True)
        (out / "конспект.md").write_text(f"# Конспект {self._tag}", encoding="utf-8")
        return ExportResult(output_root=out, media_targets=[], slide_targets={})


class _RecordingWebhook:
    def __init__(self) -> None:
        self.events: list[tuple[str, TaskStatus, str | None]] = []

    async def notify(self, task_id: str, status: TaskStatus, error=None, error_code=None) -> None:
        self.events.append((task_id, status, error_code))


class _RecordingWorker:
    def __init__(self) -> None:
        self.jobs: list[PipelineJob] = []

    async def enqueue(self, job: PipelineJob) -> None:
        self.jobs.append(job)

    async def cancel(self, task_id: str) -> bool:
        return False


class _FlakyPrefixStorageProxy:
    def __init__(self, delegate: S3Storage, fail_once_prefix: str) -> None:
        self._delegate = delegate
        self._fail_once_prefix = fail_once_prefix
        self.failed_once = False

    async def delete_prefix(self, prefix: str) -> None:
        if prefix == self._fail_once_prefix and not self.failed_once:
            self.failed_once = True
            raise RuntimeError(f"simulated s3 failure for {prefix}")
        await self._delegate.delete_prefix(prefix)

    def __getattr__(self, name: str):
        return getattr(self._delegate, name)


async def _ensure_bucket(*, endpoint: str, access_key: str, secret_key: str, bucket: str) -> None:
    session = aioboto3.Session()
    cfg = AioConfig(signature_version="s3v4", s3={"addressing_style": "path"})
    async with session.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="us-east-1",
        config=cfg,
    ) as client:
        existing = await client.list_buckets()
        names = {b["Name"] for b in existing.get("Buckets", [])}
        if bucket not in names:
            await client.create_bucket(Bucket=bucket)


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


def _make_service(
    repo: PostgresTaskRepository,
    storage: S3Storage,
    webhook: _RecordingWebhook,
    *,
    clock: _MutableClock,
    transcriber=None,
    structurizer=None,
    tag: str = "v1",
) -> PipelineService:
    return PipelineService(
        repository=repo,
        transcriber=transcriber or _FakeTranscriber(),
        structurizer=structurizer or _FakeStructurizer(tag=tag),
        audio_cutter=_FakeCutter(),
        exporter=_FakeExporter(tag=tag),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        storage=storage,
        clock=clock,
    )


@pytest.fixture
async def pg_minio_env(tmp_path: Path):
    pg_url = os.environ["TEST_PG_URL"]
    endpoint = os.environ["TEST_MINIO_ENDPOINT"]
    access_key = os.environ["TEST_MINIO_ACCESS_KEY"]
    secret_key = os.environ["TEST_MINIO_SECRET_KEY"]
    bucket = os.environ["TEST_MINIO_BUCKET"]

    _run_alembic_upgrade(pg_url)
    await _ensure_bucket(
        endpoint=endpoint,
        access_key=access_key,
        secret_key=secret_key,
        bucket=bucket,
    )

    engine = make_engine(pg_url)
    session_factory = make_session_factory(engine)
    repo = PostgresTaskRepository(session_factory)
    storage = S3Storage(
        internal_endpoint=endpoint,
        public_endpoint=endpoint,
        bucket=bucket,
        access_key=access_key,
        secret_key=secret_key,
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    worker_holder: dict[str, object] = {"worker": _RecordingWorker()}

    app = create_app()
    app.dependency_overrides[deps.get_repository] = lambda: repo
    app.dependency_overrides[deps.get_worker] = lambda: worker_holder["worker"]
    app.dependency_overrides[deps.get_work_dir] = lambda: work_dir
    app.dependency_overrides[deps.get_storage] = lambda: storage
    app.state.repository = repo
    app.state.worker = worker_holder["worker"]
    app.state.work_dir = work_dir
    app.state.storage = storage
    app.state.llm = object()
    app.state.prompts_dir = tmp_path
    app.state.frames_provider_factory = None

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield {
            "client": client,
            "repo": repo,
            "session_factory": session_factory,
            "storage": storage,
            "work_dir": work_dir,
            "worker_holder": worker_holder,
            "engine": engine,
            "tmp_path": tmp_path,
        }

    await engine.dispose()


async def test_restart_before_first_request_single_owner_lease_renewal_and_concurrent_start(
    pg_minio_env,
):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    storage: S3Storage = pg_minio_env["storage"]
    work_dir: Path = pg_minio_env["work_dir"]
    tmp_path: Path = pg_minio_env["tmp_path"]

    clock = _MutableClock()
    webhook = _RecordingWebhook()

    # 1. Принимаем задачу через API, затем имитируем рестарт ДО первого запуска обработки.
    resp = await client.post(
        "/api/v1/tasks",
        files={"audio": ("lec.mp3", b"audio-restart-test-" + uuid.uuid4().bytes, "audio/mpeg")},
    )
    assert resp.status_code == 200
    tid = resp.json()["task_id"]

    try:
        shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        # Запускаем два конкурирующих процесса на общей PostgreSQL + MinIO.
        entered = asyncio.Event()
        gate = asyncio.Event()
        svc1 = _make_service(
            repo,
            storage,
            webhook,
            clock=clock,
            transcriber=_FakeTranscriber(gate=gate, entered=entered),
        )
        svc2 = _make_service(
            repo,
            storage,
            webhook,
            clock=clock,
            transcriber=_FakeTranscriber(gate=gate, entered=entered),
        )

        worker1 = PipelineWorker(
            service=svc1,
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "proc1",
            owner_id="proc-1",
            lease_duration=timedelta(seconds=30),
            heartbeat_interval=timedelta(milliseconds=25),
        )
        worker2 = PipelineWorker(
            service=svc2,
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "proc2",
            owner_id="proc-2",
            lease_duration=timedelta(seconds=30),
            heartbeat_interval=timedelta(milliseconds=25),
        )
        await worker1.start()
        await worker2.start()
        try:
            # Рестарт второго процесса и конкурентный подбор: задачу захватывает ровно один.
            assert await repo.mark_stale_as_interrupted(now=clock()) == 0
            r1, r2 = await asyncio.gather(worker1.recover_once(), worker2.recover_once())
            assert sorted([r1, r2]) == [0, 1]

            winner_owner = "proc-1" if r1 == 1 else "proc-2"
            other_worker = worker2 if r1 == 1 else worker1
            other_owner = "proc-2" if r1 == 1 else "proc-1"

            await asyncio.wait_for(entered.wait(), timeout=5.0)
            snap1 = await repo.get(tid)
            assert snap1 is not None
            assert snap1.owner_id == winner_owner
            first_expiry = snap1.lease_expires_at
            assert first_expiry is not None

            # Активный владелец продлевает аренду; повторный старт второго процесса его не срывает.
            clock.advance(seconds=15)
            await asyncio.sleep(0.08)
            snap2 = await repo.get(tid)
            assert snap2 is not None and snap2.lease_expires_at is not None
            assert snap2.lease_expires_at > first_expiry
            assert await repo.mark_stale_as_interrupted(now=clock()) == 0
            assert await other_worker.recover_once() == 0
            assert (
                await repo.try_claim(tid, other_owner, timedelta(seconds=30), now=clock()) is None
            )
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
        assert done.result_path is not None
        assert done.result_path.startswith(f"results/{tid}/attempts/")
        assert done.result_path.endswith("/")
        assert await storage.list_keys(done.result_path) != []
        assert await storage.list_keys(f"tasks/{tid}/") == []
        assert len(webhook.events) == 1
        assert webhook.events[0][:2] == (tid, TaskStatus.DONE)
    finally:
        await client.delete(f"/api/v1/tasks/{tid}")


async def test_lease_expiry_single_takeover_fencing_and_preserved_deadline(pg_minio_env):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    storage: S3Storage = pg_minio_env["storage"]
    tmp_path: Path = pg_minio_env["tmp_path"]

    clock = _MutableClock()
    webhook = _RecordingWebhook()
    resp = await client.post(
        "/api/v1/tasks",
        files={"audio": ("lec.mp3", b"audio-takeover-" + uuid.uuid4().bytes, "audio/mpeg")},
    )
    assert resp.status_code == 200
    tid = resp.json()["task_id"]

    try:
        # Процесс 1 захватывает задачу, обновляет прогресс и «теряется» без heartbeat.
        claimed1 = await repo.try_claim(
            tid,
            "dead-worker",
            timedelta(seconds=30),
            now=clock(),
            default_deadline=timedelta(hours=48),
        )
        assert claimed1 is not None
        assert claimed1.attempt_count == 1
        original_deadline = claimed1.deadline_at
        assert original_deadline is not None
        lease1 = TaskLease(
            task_id=tid,
            owner_id="dead-worker",
            lease_token=claimed1.lease_token,
            lease_expires_at=claimed1.lease_expires_at,
            attempt_count=claimed1.attempt_count,
            deadline_at=claimed1.deadline_at,
        )

        # До истечения аренды никто не может перехватить.
        clock.advance(seconds=20)
        assert (
            await repo.claim_next_recoverable(
                "worker-a", timedelta(seconds=60), now=clock(), default_deadline=timedelta(hours=48)
            )
            is None
        )

        # После истечения аренды два новых процесса конкурируют — подхватывается ровно один раз.
        clock.advance(seconds=15)
        w_a = PipelineWorker(
            service=_make_service(repo, storage, webhook, clock=clock, tag="winner"),
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "wa",
            owner_id="worker-a",
            lease_duration=timedelta(seconds=60),
            heartbeat_interval=timedelta(seconds=20),
        )
        w_b = PipelineWorker(
            service=_make_service(repo, storage, webhook, clock=clock, tag="other"),
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "wb",
            owner_id="worker-b",
            lease_duration=timedelta(seconds=60),
            heartbeat_interval=timedelta(seconds=20),
        )
        await w_a.start()
        await w_b.start()
        try:
            picked_a, picked_b = await asyncio.gather(w_a.recover_once(), w_b.recover_once())
            assert sorted([picked_a, picked_b]) == [0, 1]
            await w_a.stop()
            await w_b.stop()
        finally:
            await w_a.stop(cancel_active=True)
            await w_b.stop(cancel_active=True)

        done = await repo.get(tid)
        assert done is not None
        assert done.status == TaskStatus.DONE
        assert done.progress_pct == 100
        assert done.attempt_count == 2
        assert done.deadline_at == original_deadline
        done_usage = done.usage
        assert len(webhook.events) == 1

        # Запоздалое обновление прежнего владельца не меняет прогресс, результат, расход и статус.
        stale_dir = tmp_path / "stale" / tid
        stale_dir.mkdir(parents=True)
        stale_audio = stale_dir / "lec.mp3"
        stale_audio.write_bytes(b"stale-audio")
        stale_svc = _make_service(repo, storage, webhook, clock=clock, tag="stale")
        with pytest.raises(TaskOwnershipLost):
            await stale_svc.run(
                task=claimed1,
                source=AudioSource(path=stale_audio),
                slide_provider=None,
                work_dir=stale_dir,
                lease=lease1,
            )

        after = await repo.get(tid)
        assert after is not None
        assert after.status == TaskStatus.DONE
        assert after.progress_pct == 100
        assert after.result_path == done.result_path
        assert after.result_path is not None
        assert after.result_path.startswith(f"results/{tid}/attempts/")
        assert after.usage == done_usage
        assert after.attempt_count == 2
        assert after.deadline_at == original_deadline
        assert len(webhook.events) == 1
    finally:
        await client.delete(f"/api/v1/tasks/{tid}")


async def test_delete_during_processing_prevents_resurrection_and_partial_failure_retry(
    pg_minio_env,
):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    session_factory = pg_minio_env["session_factory"]
    storage: S3Storage = pg_minio_env["storage"]
    work_dir: Path = pg_minio_env["work_dir"]
    worker_holder = pg_minio_env["worker_holder"]
    tmp_path: Path = pg_minio_env["tmp_path"]

    clock = _MutableClock()
    webhook = _RecordingWebhook()

    # 1. Создаём s3_object-задачу с исходником в uploads/<uuid>/.
    upload_uuid = uuid.uuid4().hex
    s3_key = f"uploads/{upload_uuid}/src.mp3"
    seed_file = tmp_path / "seed_del.mp3"
    seed_file.write_bytes(b"delete-during-processing-" + uuid.uuid4().bytes)
    await storage.upload_file(seed_file, s3_key)

    entered = asyncio.Event()
    gate = asyncio.Event()
    structurizer = _FakeStructurizer()
    svc = _make_service(
        repo,
        storage,
        webhook,
        clock=clock,
        transcriber=_FakeTranscriber(gate=gate, entered=entered),
        structurizer=structurizer,
    )
    active_worker = PipelineWorker(
        service=svc,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        owner_id="active-proc",
        lease_duration=timedelta(seconds=30),
        heartbeat_interval=timedelta(milliseconds=25),
    )
    worker_holder["worker"] = active_worker
    await active_worker.start()

    tid = ""
    tid_partial = ""
    try:
        r = await client.post("/api/v1/tasks", data={"s3_key": s3_key, "media": "audio"})
        assert r.status_code == 200
        tid = r.json()["task_id"]
        await asyncio.wait_for(entered.wait(), timeout=5.0)

        claimed = await repo.get(tid)
        assert claimed is not None
        stale_lease = TaskLease(
            task_id=tid,
            owner_id=claimed.owner_id or "active-proc",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at or (clock() + timedelta(seconds=30)),
            attempt_count=claimed.attempt_count,
            deadline_at=claimed.deadline_at,
        )

        # DELETE во время обработки: прекращает новые операции, чистит MinIO, scratch и БД.
        del_resp = await client.delete(f"/api/v1/tasks/{tid}")
        assert del_resp.status_code == 204
        assert structurizer.calls == 0
        assert await repo.get(tid) is None
        assert (await client.get(f"/api/v1/tasks/{tid}")).status_code == 404
        assert await storage.list_keys(f"tasks/{tid}/") == []
        assert await storage.list_keys(f"results/{tid}/") == []
        assert await storage.list_keys(f"uploads/{upload_uuid}/") == []
        assert not (work_dir / tid).exists()

        # Повторный DELETE идемпотентен.
        assert (await client.delete(f"/api/v1/tasks/{tid}")).status_code == 204

        # Запоздалый ответ прежнего владельца и рестарт воркера не воскрешают строку и артефакты.
        late_dir = tmp_path / "late_del" / tid
        late_dir.mkdir(parents=True)
        late_audio = late_dir / "src.mp3"
        late_audio.write_bytes(b"late")
        late_svc = _make_service(repo, storage, webhook, clock=clock)
        with pytest.raises(TaskOwnershipLost):
            await late_svc.run(
                task=claimed,
                source=AudioSource(path=late_audio),
                slide_provider=None,
                work_dir=late_dir,
                lease=stale_lease,
            )

        restarted_worker = PipelineWorker(
            service=late_svc,
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "restarted",
            owner_id="restarted-proc",
        )
        assert await restarted_worker.recover_once() == 0
        assert await repo.get(tid) is None
        assert await storage.list_keys(f"tasks/{tid}/") == []
        assert await storage.list_keys(f"results/{tid}/") == []
        assert len(webhook.events) == 0

        # 2. Частичный сбой очистки MinIO + безопасный повтор DELETE.
        worker_holder["worker"] = _RecordingWorker()
        upload_uuid2 = uuid.uuid4().hex
        s3_key2 = f"uploads/{upload_uuid2}/partial.mp3"
        await storage.upload_file(seed_file, s3_key2)
        r2 = await client.post("/api/v1/tasks", data={"s3_key": s3_key2, "media": "audio"})
        assert r2.status_code == 200
        tid_partial = r2.json()["task_id"]

        flaky_storage = _FlakyPrefixStorageProxy(
            storage, fail_once_prefix=f"uploads/{upload_uuid2}/"
        )
        uc = DeleteTaskUseCase(repository=repo, storage=flaky_storage, work_dir=work_dir)
        with pytest.raises(RuntimeError, match="simulated s3 failure"):
            await uc.execute(tid_partial)

        # Задача скрыта tombstone-ом, tasks/<id>/ уже очищен, uploads ждёт ретрая.
        assert await repo.get(tid_partial) is None
        assert await storage.list_keys(f"tasks/{tid_partial}/") == []
        assert await storage.list_keys(f"uploads/{upload_uuid2}/") != []
        async with session_factory() as session:
            tombstone = await session.get(TaskRow, tid_partial)
            assert tombstone is not None and tombstone.deleted_at is not None

        # Повтор DELETE успешно дочищает uploads/<uuid2>/ и удаляет tombstone-строку.
        await uc.execute(tid_partial)
        assert await storage.list_keys(f"uploads/{upload_uuid2}/") == []
        async with session_factory() as session:
            assert await session.get(TaskRow, tid_partial) is None
    finally:
        gate.set()
        await active_worker.stop(cancel_active=True)
        worker_holder["worker"] = _RecordingWorker()
        if tid:
            await client.delete(f"/api/v1/tasks/{tid}")
        if tid_partial:
            await client.delete(f"/api/v1/tasks/{tid_partial}")


async def test_sweeper_storage_policies_and_legacy_compatibility_on_pg_minio(pg_minio_env):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    storage: S3Storage = pg_minio_env["storage"]
    engine = pg_minio_env["engine"]
    work_dir: Path = pg_minio_env["work_dir"]
    tmp_path: Path = pg_minio_env["tmp_path"]

    clock = _MutableClock()
    same_audio = b"identical-lecture-bytes-" + uuid.uuid4().bytes

    created_ids: list[str] = []
    legacy_proc_id = uuid.uuid4().hex
    legacy_done_id = uuid.uuid4().hex
    try:
        # Создаём 4 задачи с побайтово идентичными входами:
        # active, sibling, done_confirmed, failed_expired.
        tids = []
        for _ in range(4):
            r = await client.post(
                "/api/v1/tasks",
                files={"audio": ("same.mp3", same_audio, "audio/mpeg")},
            )
            assert r.status_code == 200
            tid = r.json()["task_id"]
            tids.append(tid)
            created_ids.append(tid)

        active_id, sibling_id, done_id, failed_id = tids

        # Активная задача с живой арендой.
        assert (
            await repo.try_claim(active_id, "w-live", timedelta(minutes=10), now=clock())
            is not None
        )

        # Подтверждённый экспорт для done_id.
        note_file = tmp_path / "done_note.md"
        note_file.write_text("# done", encoding="utf-8")
        await storage.upload_file(note_file, f"results/{done_id}/output/конспект.md")
        done_task = await repo.get(done_id)
        assert done_task is not None
        done_task.status = TaskStatus.DONE
        done_task.progress_pct = 100
        done_task.result_path = f"results/{done_id}/"
        await repo.update(done_task)

        # Упавшая задача старше retention.
        failed_task = await repo.get(failed_id)
        assert failed_task is not None
        failed_task.status = TaskStatus.FAILED
        failed_task.updated_at = clock() - timedelta(hours=30)
        await repo.update(failed_task)

        # Прогон WorkDirSweeper на реальных PG + MinIO.
        sweeper = WorkDirSweeper(
            repository=repo,
            work_root=work_dir,
            failed_retention=timedelta(hours=24),
            clock=clock,
            storage=storage,
        )
        sweep_res = await sweeper.sweep()
        assert sweep_res.artifacts_deleted >= 2

        assert await storage.list_keys(f"tasks/{done_id}/") == []
        assert await storage.list_keys(f"results/{done_id}/") != []
        assert await storage.list_keys(f"tasks/{failed_id}/") == []
        # Активная и соседняя задача с идентичными входами полностью сохранены.
        assert await storage.list_keys(f"tasks/{active_id}/") != []
        assert await storage.list_keys(f"tasks/{sibling_id}/") != []

        # Старые задачи без input_manifest (raw SQL pre-0006/0007):
        # PROCESSING -> INTERRUPTED на рестарте; DONE -> читаем и защищён от повторного перехода.
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    """
                    INSERT INTO tasks (
                        task_id, source_kind, source_key, status, stage, progress_pct,
                        error, error_code, result_path, usage, created_at, updated_at
                    ) VALUES
                    (
                        :proc_id, 'audio', NULL, 'processing', 'transcribe', 20,
                        NULL, NULL, NULL, '{}'::json, NOW(), NOW()
                    ),
                    (
                        :done_id, 'audio', NULL, 'done', 'export', 100,
                        NULL, NULL, :done_res, '{}'::json, NOW(), NOW()
                    )
                    """
                ),
                {
                    "proc_id": legacy_proc_id,
                    "done_id": legacy_done_id,
                    "done_res": f"results/{legacy_done_id}/",
                },
            )
        legacy_note = tmp_path / "legacy_done.md"
        legacy_note.write_text("# legacy done notes", encoding="utf-8")
        await storage.upload_file(legacy_note, f"results/{legacy_done_id}/output/конспект.md")

        # Прерывается только старая задача без input_manifest; активная восстановимая не тронута.
        interrupted = await repo.mark_stale_as_interrupted(now=clock())
        assert interrupted == 1
        legacy_proc = await repo.get(legacy_proc_id)
        assert legacy_proc is not None and legacy_proc.status == TaskStatus.INTERRUPTED
        active_after = await repo.get(active_id)
        assert active_after is not None and active_after.status == TaskStatus.PROCESSING

        # Завершённая legacy-задача читаема и не допускает повторного терминального перехода.
        res_zip = await client.get(f"/api/v1/tasks/{legacy_done_id}/result")
        assert res_zip.status_code == 200
        with zipfile.ZipFile(io.BytesIO(res_zip.content)) as zf:
            assert zf.read("output/конспект.md") == b"# legacy done notes"

        assert (
            await repo.try_claim(legacy_done_id, "w-2", timedelta(seconds=60), now=clock()) is None
        )
        legacy_done = await repo.get(legacy_done_id)
        assert legacy_done is not None
        legacy_done.status = TaskStatus.FAILED
        assert not await repo.update_fenced(legacy_done, owner_id="w-2", lease_token=0, now=clock())
        still_done = await repo.get(legacy_done_id)
        assert still_done is not None and still_done.status == TaskStatus.DONE
    finally:
        for tid in [*created_ids, legacy_proc_id, legacy_done_id]:
            await client.delete(f"/api/v1/tasks/{tid}")


async def test_pg_minio_attempt_isolation_fencing_boundary_and_legacy_pending_stale(
    pg_minio_env, tmp_path
):
    """PG16 + MinIO регрессия: test_05b (запоздалый PUT в MinIO не портит DONE),
    test_05a (граница lease_expires_at == now в PostgreSQL), test_01 (legacy PENDING)."""
    from uuid import uuid4

    from lecturelog.domain.checkpoints import TaskCheckpoint

    repo = pg_minio_env["repo"]
    storage = pg_minio_env["storage"]
    client = pg_minio_env["client"]
    engine = pg_minio_env["engine"]
    clock = _MutableClock()

    # --- test_05b: запоздалый upload_file старого воркера vs победитель DONE в реальном MinIO ---
    resp = await client.post(
        "/api/v1/tasks",
        files={"audio": ("lec.mp3", b"audio-for-05b", "audio/mpeg")},
    )
    assert resp.status_code == 200
    tid = resp.json()["task_id"]
    legacy_pend_id = uuid4().hex
    fence_tid = uuid4().hex

    try:
        claimed1 = await repo.try_claim(tid, "w-old", timedelta(seconds=30), now=clock())
        assert claimed1 is not None
        lease1 = TaskLease(
            task_id=tid,
            owner_id="w-old",
            lease_token=claimed1.lease_token,
            lease_expires_at=claimed1.lease_expires_at,
            attempt_count=claimed1.attempt_count,
        )

        paused = asyncio.Event()
        resume = asyncio.Event()

        class _PausingStorageProxy:
            def __init__(self, inner) -> None:
                self._inner = inner
                self._paused_once = False

            def __getattr__(self, name: str):
                return getattr(self._inner, name)

            async def upload_file(self, local_path: Path, key: str) -> None:
                if (
                    not self._paused_once
                    and key.startswith(f"results/{tid}/attempts/1-")
                    and key.endswith("конспект.md")
                ):
                    self._paused_once = True
                    paused.set()
                    await resume.wait()
                await self._inner.upload_file(local_path, key)

        webhook = _RecordingWebhook()
        w1_dir = tmp_path / "w1" / tid
        w1_dir.mkdir(parents=True, exist_ok=True)
        audio1 = w1_dir / "lec.mp3"
        audio1.write_bytes(b"audio-for-05b")
        svc1 = _make_service(repo, _PausingStorageProxy(storage), webhook, clock=clock)
        stale_task = asyncio.create_task(
            svc1.run(
                task=claimed1,
                source=AudioSource(path=audio1),
                slide_provider=None,
                work_dir=w1_dir,
                lease=lease1,
            )
        )
        await asyncio.wait_for(paused.wait(), timeout=10.0)

        # Аренда истекла -> w-new перехватывает и доводит до DONE.
        clock.advance(seconds=35)
        svc2 = _make_service(repo, storage, webhook, clock=clock)
        worker2 = PipelineWorker(
            service=svc2,
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "w2",
            owner_id="w-new",
            lease_duration=timedelta(seconds=60),
            heartbeat_interval=timedelta(seconds=20),
        )
        await worker2.start()
        try:
            assert await worker2.recover_once() == 1
            await worker2.stop()
        finally:
            await worker2.stop(cancel_active=True)

        winner = await repo.get(tid)
        assert winner is not None and winner.status == TaskStatus.DONE
        assert winner.result_path is not None
        assert winner.result_path.startswith(f"results/{tid}/attempts/2-")

        # Отпускаем старого воркера -> TaskOwnershipLost, победитель и API не пострадали.
        resume.set()
        with pytest.raises(TaskOwnershipLost):
            await stale_task

        all_keys = await storage.list_keys(f"results/{tid}/")
        assert f"results/{tid}/output/structure.json" in all_keys
        assert not any(k.startswith(f"results/{tid}/attempts/1-") for k in all_keys)
        assert len(webhook.events) == 1

        # HTTP-контракт: /result, /result-url, /transcript работают для победителя.
        r_zip = await client.get(f"/api/v1/tasks/{tid}/result")
        assert r_zip.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
            assert "output/конспект.md" in zf.namelist()
            assert "output/structure.json" in zf.namelist()
        r_url = await client.get(f"/api/v1/tasks/{tid}/result-url")
        assert r_url.status_code == 200
        r_tr = await client.get(f"/api/v1/tasks/{tid}/transcript?format=txt")
        assert r_tr.status_code == 200

        # --- test_05a: точная граница lease_expires_at == now в PostgreSQL ---
        await repo.create(Task(task_id=fence_tid, source_kind="audio"))
        t0 = clock()
        f_claimed = await repo.try_claim(fence_tid, "w-f", timedelta(seconds=60), now=t0)
        assert f_claimed is not None and f_claimed.lease_expires_at is not None
        exact_exp = f_claimed.lease_expires_at
        cp = TaskCheckpoint(
            task_id=fence_tid,
            stage="transcribe",
            unit_key="srt",
            fingerprint="fp",
            artifact_key=f"tasks/{fence_tid}/checkpoints/transcribe/transcript.srt",
            artifact_sha256="b" * 64,
            artifact_size_bytes=12,
        )
        assert (
            await repo.is_lease_active(fence_tid, owner_id="w-f", lease_token=1, now=exact_exp)
            is False
        )
        assert (
            await repo.renew_lease(
                fence_tid,
                owner_id="w-f",
                lease_token=1,
                lease_duration=timedelta(seconds=60),
                now=exact_exp,
            )
            is None
        )
        assert (
            await repo.update_fenced(f_claimed, owner_id="w-f", lease_token=1, now=exact_exp)
            is False
        )
        assert (
            await repo.save_checkpoint_fenced(cp, owner_id="w-f", lease_token=1, now=exact_exp)
            is False
        )
        assert (
            await repo.defer_for_quota_fenced(
                f_claimed,
                owner_id="w-f",
                lease_token=1,
                reason="rpd_exhausted",
                quota_scope="default:gemini-2.5-pro",
                next_retry_at=exact_exp + timedelta(hours=1),
                wait_deadline_duration=timedelta(hours=48),
                now=exact_exp,
            )
            is None
        )

        # --- test_01: legacy PENDING без input_manifest переводится в INTERRUPTED ---
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    """
                    INSERT INTO tasks (
                        task_id, source_kind, source_key, status, stage, progress_pct,
                        error, error_code, result_path, usage, created_at, updated_at
                    ) VALUES (
                        :pend_id, 'audio', NULL, 'pending', NULL, 0,
                        NULL, NULL, NULL, '{}'::json, NOW(), NOW()
                    )
                    """
                ),
                {"pend_id": legacy_pend_id},
            )
        interrupted = await repo.mark_stale_as_interrupted(now=clock())
        assert interrupted >= 1
        pend_after = await repo.get(legacy_pend_id)
        assert pend_after is not None and pend_after.status == TaskStatus.INTERRUPTED
    finally:
        for del_id in (tid, fence_tid, legacy_pend_id):
            await client.delete(f"/api/v1/tasks/{del_id}")


async def test_pg_minio_upload_failure_cleanup_sweeper_and_lost_ack_done(pg_minio_env, tmp_path):
    """PG16 + MinIO регрессия: test_06a (сбой заливки + sweeper) и test_06b (lost-ack)."""
    from uuid import uuid4

    from sqlalchemy.exc import OperationalError

    repo = pg_minio_env["repo"]
    storage = pg_minio_env["storage"]
    client = pg_minio_env["client"]
    clock = _MutableClock()

    fail_tid = uuid4().hex
    ack_tid = uuid4().hex
    try:
        # --- test_06a: сбой upload_file на 3-м файле чистит свой attempt_prefix в MinIO ---
        await repo.create(Task(task_id=fail_tid, source_kind="audio"))
        c_fail = await repo.try_claim(fail_tid, "w-1", timedelta(seconds=60), now=clock())
        assert c_fail is not None
        lease_fail = TaskLease(
            task_id=fail_tid,
            owner_id="w-1",
            lease_token=c_fail.lease_token,
            lease_expires_at=c_fail.lease_expires_at,
        )

        class _FailThirdProxy:
            def __init__(self, inner) -> None:
                self._inner = inner
                self.count = 0

            def __getattr__(self, name: str):
                return getattr(self._inner, name)

            async def upload_file(self, local_path: Path, key: str) -> None:
                if key.startswith(f"results/{fail_tid}/attempts/"):
                    self.count += 1
                    if self.count == 3:
                        raise RuntimeError("minio 3rd upload failed")
                await self._inner.upload_file(local_path, key)

        audio = tmp_path / "lec.mp3"
        audio.write_bytes(b"audio-bytes")
        svc_fail = _make_service(repo, _FailThirdProxy(storage), _RecordingWebhook(), clock=clock)
        with pytest.raises(RuntimeError, match="minio 3rd upload failed"):
            await svc_fail.run(
                task=c_fail,
                source=AudioSource(path=audio),
                slide_provider=None,
                work_dir=tmp_path / "wf",
                lease=lease_fail,
            )
        assert await storage.list_keys(f"results/{fail_tid}/") == []

        # --- test_06b: commit-then-lost-ack на реальном PostgreSQL ---
        await repo.create(Task(task_id=ack_tid, source_kind="audio"))
        c_ack = await repo.try_claim(ack_tid, "w-ack", timedelta(seconds=60), now=clock())
        assert c_ack is not None
        lease_ack = TaskLease(
            task_id=ack_tid,
            owner_id="w-ack",
            lease_token=c_ack.lease_token,
            lease_expires_at=c_ack.lease_expires_at,
        )

        class _LostAckRepoProxy:
            def __init__(self, inner) -> None:
                self._inner = inner
                self.done_calls = 0

            def __getattr__(self, name: str):
                return getattr(self._inner, name)

            async def update_fenced(self, task, **kwargs):
                if task.status == TaskStatus.DONE:
                    self.done_calls += 1
                    if self.done_calls == 1:
                        ok = await self._inner.update_fenced(task, **kwargs)
                        assert ok is True
                        raise OperationalError("UPDATE", {}, Exception("lost ack"))
                return await self._inner.update_fenced(task, **kwargs)

        wh_ack = _RecordingWebhook()
        svc_ack = PipelineService(
            repository=_LostAckRepoProxy(repo),
            transcriber=_FakeTranscriber(),
            structurizer=_FakeStructurizer(),
            audio_cutter=_FakeCutter(),
            exporter=_FakeExporter(),
            progress_plan_factory=ProgressPlan.for_audio,
            storage=storage,
            webhook_notifier=wh_ack,
            clock=clock,
            db_retry_attempts=3,
            db_retry_base_delay_s=0.0,
        )
        res_path = await svc_ack.run(
            task=c_ack,
            source=AudioSource(path=audio),
            slide_provider=None,
            work_dir=tmp_path / "wack",
            lease=lease_ack,
        )
        done_ack = await repo.get(ack_tid)
        assert done_ack is not None and done_ack.status == TaskStatus.DONE
        assert done_ack.result_path == res_path
        assert len(wh_ack.events) == 1
        assert f"results/{ack_tid}/output/structure.json" in await storage.list_keys(
            f"results/{ack_tid}/"
        )
    finally:
        for del_id in (fail_tid, ack_tid):
            await client.delete(f"/api/v1/tasks/{del_id}")
