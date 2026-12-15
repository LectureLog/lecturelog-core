from __future__ import annotations

import asyncio
import copy
import json
import os
import shutil
import subprocess
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import aioboto3
import httpx
import pytest
from aiobotocore.config import AioConfig
from sqlalchemy.exc import OperationalError

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.checkpoints import TaskCheckpointSession
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.usage_accumulator import UsageAccumulator
from lecturelog.application.worker import PipelineJob, PipelineWorker
from lecturelog.domain.checkpoints import (
    compute_plan_id,
    compute_topics_plan_fingerprint,
    parse_task_checkpoints,
    sha256_text,
)
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.models import TaskLease
from lecturelog.domain.ports import ExportResult
from lecturelog.infrastructure.llm.telemetry import RouterTelemetryRegistry
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.storage.s3_storage import S3Storage
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer

_REQUIRED_ENV = (
    "TEST_PG_URL",
    "TEST_MINIO_ENDPOINT",
    "TEST_MINIO_ACCESS_KEY",
    "TEST_MINIO_SECRET_KEY",
    "TEST_MINIO_BUCKET",
)

_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"

_SAMPLE_SRT = (
    "1\n"
    "00:00:00,000 --> 00:00:10,000\n"
    "Введение в распределённые системы и постановка задачи.\n\n"
    "2\n"
    "00:00:10,000 --> 00:00:20,000\n"
    "Консенсус и базовые свойства отказоустойчивости.\n\n"
    "3\n"
    "00:00:20,000 --> 00:00:30,000\n"
    "Алгоритм Raft: выборы лидера и репликация журнала.\n\n"
    "4\n"
    "00:00:30,000 --> 00:00:40,000\n"
    "Снимки состояния и компактизация лога.\n\n"
    "5\n"
    "00:00:40,000 --> 00:00:50,000\n"
    "Практические компромиссы в продакшене.\n\n"
    "6\n"
    "00:00:50,000 --> 00:01:00,000\n"
    "Итоги и рекомендации по проектированию.\n"
)

_TOPICS_RESPONSE = [
    {"title": "Тема 1: Основы", "start": "00:00:00,000", "end": "00:00:20,000"},
    {"title": "Тема 2: Raft", "start": "00:00:20,000", "end": "00:00:40,000"},
    {"title": "Тема 3: Практика", "start": "00:00:40,000", "end": "00:01:00,000"},
]

_SUBSPLIT_RESPONSES = [
    [{"title": "Подтема 1.1", "start": "00:00:00,000", "end": "00:00:20,000"}],
    [{"title": "Подтема 2.1", "start": "00:00:20,000", "end": "00:00:40,000"}],
    [{"title": "Подтема 3.1", "start": "00:00:40,000", "end": "00:01:00,000"}],
]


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

    def advance(self, **kwargs: Any) -> None:
        self.now += timedelta(**kwargs)


class _RecordingWorker:
    def __init__(self) -> None:
        self.jobs: list[PipelineJob] = []

    async def enqueue(self, job: PipelineJob) -> None:
        self.jobs.append(job)

    async def cancel(self, task_id: str) -> bool:
        return False


class _FakeTranscriber:
    def __init__(self) -> None:
        self._settings = {"provider": "groq", "model": "whisper-large-v3"}
        self.calls = 0

    async def transcribe(self, audio_path: Path, output_dir: Path, on_progress=None, on_usage=None):
        self.calls += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        srt = output_dir / "transcript.srt"
        srt.write_text(_SAMPLE_SRT, encoding="utf-8")
        if on_usage is not None:
            res = on_usage({"audio_seconds": 60, "provider": "groq", "model": "whisper-large-v3"})
            if res is not None:
                await res
        if on_progress is not None:
            res = on_progress(100)
            if res is not None:
                await res
        return srt


class _PauseableLlmClient:
    """LLM-стаб с точками останова на конкретном (stage, work_unit) до отправки запроса."""

    def __init__(
        self,
        *,
        pause_on: tuple[str, str] | None = None,
        entered_event: asyncio.Event | None = None,
        gate_event: asyncio.Event | None = None,
    ) -> None:
        self._pause_on = pause_on
        self._entered = entered_event
        self._gate = gate_event
        self.calls: list[tuple[str, str]] = []

    async def call(
        self,
        prompt: str,
        models: list[str],
        images: list[bytes] | None = None,
        on_usage: Any = None,
        effort: str = "medium",
    ) -> str:
        from lecturelog.infrastructure.llm.telemetry import _current_operation

        op = _current_operation.get()
        stage = op.stage if op is not None else "unknown"
        work_unit = op.work_unit if op is not None else "unknown"

        if self._pause_on is not None and (stage, work_unit) == self._pause_on:
            if self._entered is not None:
                self._entered.set()
            if self._gate is not None:
                await self._gate.wait()

        self.calls.append((stage, work_unit))
        used_model = models[0]
        if stage == "split_topics":
            if on_usage is not None:
                res = on_usage({"model": used_model, "prompt": 100, "output": 40})
                if res is not None:
                    await res
            return json.dumps(_TOPICS_RESPONSE, ensure_ascii=False)
        if stage == "subsplit":
            topic_idx = int(work_unit.split(":", 1)[1])
            if on_usage is not None:
                res = on_usage({"model": used_model, "prompt": 50, "output": 20})
                if res is not None:
                    await res
            return json.dumps(_SUBSPLIT_RESPONSES[topic_idx], ensure_ascii=False)
        if stage == "render":
            if on_usage is not None:
                res = on_usage({"model": used_model, "prompt": 80, "output": 30})
                if res is not None:
                    await res
            return f"Конспект {work_unit}"
        raise AssertionError(f"Unexpected stage={stage} work_unit={work_unit}")


class _FakeCutter:
    async def cut(self, source_path: Path, sections, output_dir: Path) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for idx, _ in enumerate(sections):
            p = output_dir / f"s{idx}.mp3"
            p.write_bytes(b"mp3-frag")
            paths.append(p)
        return paths


class _FakeExporter:
    async def export(
        self, topics, media_fragments, slide_assets, slide_placements, output_dir: Path, media_kind
    ) -> ExportResult:
        out = output_dir / "output"
        out.mkdir(parents=True, exist_ok=True)
        (out / "конспект.md").write_text("# Конспект", encoding="utf-8")
        return ExportResult(output_root=out, media_targets=[], slide_targets={})


class _CountingS3Proxy:
    def __init__(self, delegate: S3Storage) -> None:
        self._delegate = delegate
        self.upload_keys: list[str] = []

    async def upload_file(self, local_path: Path, key: str) -> None:
        self.upload_keys.append(key)
        await self._delegate.upload_file(local_path, key)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


class _FlakyPgRepoProxy:
    def __init__(
        self,
        delegate: PostgresTaskRepository,
        *,
        fail_update_errors: list[Exception],
    ) -> None:
        self._delegate = delegate
        self._fail_update_errors = list(fail_update_errors)
        self.update_fenced_calls = 0

    async def update_fenced(self, *args: Any, **kwargs: Any) -> bool:
        self.update_fenced_calls += 1
        if self._fail_update_errors:
            raise self._fail_update_errors.pop(0)
        return await self._delegate.update_fenced(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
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


def _make_pipeline_service(
    repo: PostgresTaskRepository,
    storage: S3Storage,
    *,
    clock: _MutableClock,
    transcriber: _FakeTranscriber,
    llm_client: _PauseableLlmClient,
    telemetry: RouterTelemetryRegistry | None = None,
) -> PipelineService:
    structurizer = GeminiStructurizer(
        gemini_client=llm_client,
        split_models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
        subsplit_models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=2,
        prompts_dir=_PROMPTS_DIR,
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="low",
    )
    return PipelineService(
        repository=repo,
        transcriber=transcriber,
        structurizer=structurizer,
        audio_cutter=_FakeCutter(),
        exporter=_FakeExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        storage=storage,
        telemetry=telemetry,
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
    app.state.prompts_dir = _PROMPTS_DIR
    app.state.frames_provider_factory = None

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield {
            "client": client,
            "repo": repo,
            "storage": storage,
            "work_dir": work_dir,
            "worker_holder": worker_holder,
            "tmp_path": tmp_path,
        }

    await engine.dispose()


async def test_interrupt_after_transcribe_topics_plan_and_partial_subsplit_resumes_pg_minio(
    pg_minio_env,
):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    storage: S3Storage = pg_minio_env["storage"]
    api_work_dir: Path = pg_minio_env["work_dir"]
    tmp_path: Path = pg_minio_env["tmp_path"]

    clock = _MutableClock()
    resp = await client.post(
        "/api/v1/tasks",
        files={"audio": ("lec.mp3", b"audio-checkpoint-e2e-" + uuid.uuid4().bytes, "audio/mpeg")},
    )
    assert resp.status_code == 200
    tid = resp.json()["task_id"]

    try:
        # Очищаем локальный work_dir API, чтобы все воркеры стартовали с чистого каталога.
        shutil.rmtree(api_work_dir)
        api_work_dir.mkdir(parents=True, exist_ok=True)

        # ── 1. Прерывание сразу после транскрипции (на входе в split_topics) ──
        e1 = asyncio.Event()
        g1 = asyncio.Event()
        tr1 = _FakeTranscriber()
        llm1 = _PauseableLlmClient(
            pause_on=("split_topics", "lecture"), entered_event=e1, gate_event=g1
        )
        wd1 = tmp_path / "w1"
        w1 = PipelineWorker(
            service=_make_pipeline_service(
                repo, storage, clock=clock, transcriber=tr1, llm_client=llm1
            ),
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=wd1,
            owner_id="worker-1",
            lease_duration=timedelta(seconds=30),
            heartbeat_interval=timedelta(seconds=10),
        )
        await w1.start()
        try:
            assert await w1.recover_once() == 1
            await asyncio.wait_for(e1.wait(), timeout=5.0)
        finally:
            await w1.stop(cancel_active=True)

        assert tr1.calls == 1
        assert llm1.calls == []
        snap1 = await repo.get(tid)
        assert snap1 is not None
        cp1 = parse_task_checkpoints(snap1.checkpoints)
        assert cp1.transcript is not None
        assert cp1.topics_plan is None
        shutil.rmtree(wd1, ignore_errors=True)

        # /transcript fallback работает из чекпоинта MinIO даже при пустом локальном work_dir.
        tr_resp = await client.get(f"/api/v1/tasks/{tid}/transcript?format=srt")
        assert tr_resp.status_code == 200
        assert "Алгоритм Raft" in tr_resp.text

        # ── 2. Прерывание сразу после общего плана (на входе в subsplit topic:0) ──
        clock.advance(seconds=45)
        e2 = asyncio.Event()
        g2 = asyncio.Event()
        tr2 = _FakeTranscriber()
        llm2 = _PauseableLlmClient(
            pause_on=("subsplit", "topic:0"), entered_event=e2, gate_event=g2
        )
        wd2 = tmp_path / "w2"
        w2 = PipelineWorker(
            service=_make_pipeline_service(
                repo, storage, clock=clock, transcriber=tr2, llm_client=llm2
            ),
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=wd2,
            owner_id="worker-2",
            lease_duration=timedelta(seconds=30),
            heartbeat_interval=timedelta(seconds=10),
        )
        await w2.start()
        try:
            assert await w2.recover_once() == 1
            await asyncio.wait_for(e2.wait(), timeout=5.0)
        finally:
            await w2.stop(cancel_active=True)

        assert tr2.calls == 0
        assert llm2.calls == [("split_topics", "lecture")]
        snap2 = await repo.get(tid)
        assert snap2 is not None
        cp2 = parse_task_checkpoints(snap2.checkpoints)
        assert cp2.topics_plan is not None
        assert cp2.topic_subsplits == {}
        shutil.rmtree(wd2, ignore_errors=True)

        # ── 3. Прерывание после части разбиений (topic:0 сохранён, стоп на topic:1) ──
        clock.advance(seconds=45)
        e3 = asyncio.Event()
        g3 = asyncio.Event()
        tr3 = _FakeTranscriber()
        llm3 = _PauseableLlmClient(
            pause_on=("subsplit", "topic:1"), entered_event=e3, gate_event=g3
        )
        wd3 = tmp_path / "w3"
        w3 = PipelineWorker(
            service=_make_pipeline_service(
                repo, storage, clock=clock, transcriber=tr3, llm_client=llm3
            ),
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=wd3,
            owner_id="worker-3",
            lease_duration=timedelta(seconds=30),
            heartbeat_interval=timedelta(seconds=10),
        )
        await w3.start()
        try:
            assert await w3.recover_once() == 1
            await asyncio.wait_for(e3.wait(), timeout=5.0)
        finally:
            await w3.stop(cancel_active=True)

        assert tr3.calls == 0
        assert llm3.calls == [("subsplit", "topic:0")]
        snap3 = await repo.get(tid)
        assert snap3 is not None
        cp3 = parse_task_checkpoints(snap3.checkpoints)
        assert sorted(cp3.topic_subsplits.keys()) == ["0"]
        shutil.rmtree(wd3, ignore_errors=True)

        # ── 4. Новый работник с пустым work_dir достраивает оставшиеся темы ──
        clock.advance(seconds=45)
        tr4 = _FakeTranscriber()
        llm4 = _PauseableLlmClient()
        telemetry4 = RouterTelemetryRegistry()
        wd4 = tmp_path / "w4"
        w4 = PipelineWorker(
            service=_make_pipeline_service(
                repo,
                storage,
                clock=clock,
                transcriber=tr4,
                llm_client=llm4,
                telemetry=telemetry4,
            ),
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=wd4,
            owner_id="worker-4",
            lease_duration=timedelta(seconds=60),
            heartbeat_interval=timedelta(seconds=20),
        )
        await w4.start()
        try:
            assert await w4.recover_once() == 1
            await w4.stop()
        finally:
            await w4.stop(cancel_active=True)

        # 0 повторных STT, 0 повторных split_topics, 0 повторных subsplit для topic:0.
        assert tr4.calls == 0
        assert ("split_topics", "lecture") not in llm4.calls
        assert ("subsplit", "topic:0") not in llm4.calls
        assert ("subsplit", "topic:1") in llm4.calls
        assert ("subsplit", "topic:2") in llm4.calls
        assert sum(1 for stage, _ in llm4.calls if stage == "render") == 3

        done = await repo.get(tid)
        assert done is not None
        assert done.status == TaskStatus.DONE
        assert done.progress_pct == 100
        assert done.result_path is not None
        assert done.result_path.startswith(f"results/{tid}/attempts/")
        assert done.result_path.endswith("/")
        assert done.usage["transcribe"]["audio_seconds"] == 60
        total_struct_calls = done.usage["structurize"]["by_model"]["google/gemini-3.6-flash"][
            "calls"
        ]
        # 1 split_topics + 3 subsplits + 3 renders = 7 уникальных LLM-вызовов.
        assert total_struct_calls == 7
        assert await storage.list_keys(f"results/{tid}/") != []
        assert await storage.list_keys(f"tasks/{tid}/") == []

        summary4 = telemetry4.summary_for(tid)
        assert summary4.by_stage["transcribe"].checkpoint_hits == 1
        assert summary4.by_stage["split_topics"].checkpoint_hits == 1
        assert summary4.by_stage["subsplit"].checkpoint_hits == 1
    finally:
        await client.delete(f"/api/v1/tasks/{tid}")


async def test_minio_pg_crash_transient_db_retry_and_cross_task_isolation_pg_minio(pg_minio_env):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    storage: S3Storage = pg_minio_env["storage"]
    tmp_path: Path = pg_minio_env["tmp_path"]

    clock = _MutableClock()
    same_audio = b"identical-audio-for-pg-minio-isolation-" + uuid.uuid4().bytes

    r_a = await client.post("/api/v1/tasks", files={"audio": ("a.mp3", same_audio, "audio/mpeg")})
    r_b = await client.post("/api/v1/tasks", files={"audio": ("b.mp3", same_audio, "audio/mpeg")})
    assert r_a.status_code == 200 and r_b.status_code == 200
    tid_a = r_a.json()["task_id"]
    tid_b = r_b.json()["task_id"]

    try:
        claimed_a = await repo.try_claim(tid_a, "w-a", timedelta(minutes=5), now=clock())
        assert claimed_a is not None
        lease_a = TaskLease(
            task_id=tid_a,
            owner_id="w-a",
            lease_token=claimed_a.lease_token,
            lease_expires_at=claimed_a.lease_expires_at,
            attempt_count=claimed_a.attempt_count,
            deadline_at=claimed_a.deadline_at,
        )

        srt_sha = sha256_text(_SAMPLE_SRT)
        plan_fp = compute_topics_plan_fingerprint(
            srt_sha256=srt_sha,
            cue_count=6,
            compact_transcript=False,
            representation_version="raw_v1",
            prompt_file="split_topics_v1.md",
            prompt_sha256="p-sha",
            effort="medium",
            models=["google/gemini-3.6-flash"],
        )
        plan_id = compute_plan_id(plan_fp, _TOPICS_RESPONSE)

        # 1. Обрыв между записью объекта в MinIO и коммитом в PG.
        counting_storage = _CountingS3Proxy(storage)
        crash_repo = _FlakyPgRepoProxy(repo, fail_update_errors=[RuntimeError("pg commit failed")])
        session_crash = TaskCheckpointSession(
            task=claimed_a,
            repository=crash_repo,
            storage=counting_storage,
            work_dir=tmp_path / "crash_a",
            usage_accumulator=UsageAccumulator(),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease_a,
            clock=clock,
            db_retry_attempts=3,
            db_retry_base_delay_s=0.0,
        )
        with pytest.raises(RuntimeError, match="pg commit failed"):
            await session_crash.save_topics_plan(
                plan_id=plan_id,
                fingerprint=plan_fp,
                srt_sha256=srt_sha,
                topics_data=_TOPICS_RESPONSE,
                model="google/gemini-3.6-flash",
                effort="medium",
            )
        # Объект в MinIO записан, но в PG ссылка не зафиксирована.
        assert await storage.list_keys(f"tasks/{tid_a}/checkpoints/plan/") != []
        pg_after_crash = await repo.get(tid_a)
        assert pg_after_crash is not None and pg_after_crash.checkpoints is None

        # 2. Временная недоступность БД (OperationalError + TimeoutError):
        # повторная фиксация в PG без повторной заливки в MinIO.
        counting_storage.upload_keys.clear()
        flaky_repo = _FlakyPgRepoProxy(
            repo,
            fail_update_errors=[
                OperationalError("UPDATE tasks", {}, Exception("pg transient")),
                TimeoutError("pg timeout"),
            ],
        )
        session_retry = TaskCheckpointSession(
            task=claimed_a,
            repository=flaky_repo,
            storage=counting_storage,
            work_dir=tmp_path / "retry_a",
            usage_accumulator=UsageAccumulator(),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease_a,
            clock=clock,
            db_retry_attempts=4,
            db_retry_base_delay_s=0.0,
        )
        ref = await session_retry.save_topics_plan(
            plan_id=plan_id,
            fingerprint=plan_fp,
            srt_sha256=srt_sha,
            topics_data=_TOPICS_RESPONSE,
            model="google/gemini-3.6-flash",
            effort="medium",
        )
        assert len(counting_storage.upload_keys) == 1
        assert flaky_repo.update_fenced_calls == 3

        pg_saved = await repo.get(tid_a)
        assert pg_saved is not None
        assert parse_task_checkpoints(pg_saved.checkpoints).topics_plan is not None

        # 3. Изоляция другой задачи tid_b: чужие ключи и скопированные объекты отклоняются.
        task_b = await repo.get(tid_b)
        assert task_b is not None
        task_b.checkpoints = copy.deepcopy(pg_saved.checkpoints)
        await repo.update(task_b)
        session_b = TaskCheckpointSession(
            task=task_b,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "iso_b",
            usage_accumulator=UsageAccumulator(),
        )
        assert (
            await session_b.load_topics_plan(
                fingerprint=plan_fp,
                srt_sha256=srt_sha,
                allowed_models=["google/gemini-3.6-flash"],
            )
            is None
        )

        # Копируем объект MinIO под префикс tid_b — внутренний task_id всё равно отклоняет чтение.
        dl_tmp = tmp_path / "copied_plan.json"
        await storage.download_file(ref.artifact.key, dl_tmp)
        copied_key = ref.artifact.key.replace(f"tasks/{tid_a}/", f"tasks/{tid_b}/")
        await storage.upload_file(dl_tmp, copied_key)
        tampered_cp = copy.deepcopy(pg_saved.checkpoints)
        tampered_cp["topics_plan"]["artifact"]["key"] = copied_key
        task_b.checkpoints = tampered_cp
        await repo.update(task_b)
        session_b2 = TaskCheckpointSession(
            task=task_b,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "iso_b2",
            usage_accumulator=UsageAccumulator(),
        )
        assert (
            await session_b2.load_topics_plan(
                fingerprint=plan_fp,
                srt_sha256=srt_sha,
                allowed_models=["google/gemini-3.6-flash"],
            )
            is None
        )
    finally:
        await client.delete(f"/api/v1/tasks/{tid_a}")
        await client.delete(f"/api/v1/tasks/{tid_b}")
