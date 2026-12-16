from __future__ import annotations

import asyncio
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

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.checkpoints import TaskCheckpointSession
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.usage_accumulator import UsageAccumulator
from lecturelog.application.worker import PipelineJob, PipelineWorker
from lecturelog.domain.checkpoints import parse_task_checkpoints
from lecturelog.domain.durable_inputs import task_artifacts_prefix
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.models import Section, TaskLease, Topic
from lecturelog.domain.ports import ExportResult
from lecturelog.domain.slides import SlideAsset, SlideAssignment, SlideCatalogEntry
from lecturelog.infrastructure.llm.telemetry import RouterTelemetryRegistry, current_operation
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.slides.alignment.service import AlignmentResult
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

_THREE_SECTION_SRT = (
    "1\n00:00:00,000 --> 00:00:10,000\nВведение в распределённые системы.\n\n"
    "2\n00:00:10,000 --> 00:00:20,000\nПротокол Raft и выборы лидера.\n\n"
    "3\n00:00:20,000 --> 00:00:30,000\nРепликация журнала и кворум.\n"
)

_TOPICS_1 = [{"title": "Тема 1", "start": "00:00:00,000", "end": "00:00:30,000"}]
_SECTIONS_3 = [
    {"title": "Раздел 1", "start": "00:00:00,000", "end": "00:00:10,000"},
    {"title": "Раздел 2", "start": "00:00:10,000", "end": "00:00:20,000"},
    {"title": "Раздел 3", "start": "00:00:20,000", "end": "00:00:30,000"},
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


class _RecordingWebhook:
    def __init__(self) -> None:
        self.events: list[tuple[str, TaskStatus]] = []

    async def notify(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        error: str | None = None,
        error_code: str | None = None,
    ) -> None:
        self.events.append((task_id, status))


class _FakeTranscriber:
    def __init__(self) -> None:
        self._settings = {"provider": "groq", "model": "whisper-large-v3"}
        self.calls = 0

    async def transcribe(self, audio_path: Path, output_dir: Path, on_progress=None, on_usage=None):
        self.calls += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        srt = output_dir / "transcript.srt"
        srt.write_text(_THREE_SECTION_SRT, encoding="utf-8")
        if on_usage is not None:
            res = on_usage({"audio_seconds": 30, "provider": "groq", "model": "whisper-large-v3"})
            if res is not None:
                await res
        if on_progress is not None:
            res = on_progress(100)
            if res is not None:
                await res
        return srt


class _ScriptedLlmClient:
    def __init__(
        self,
        *,
        render_responses: dict[str, str] | None = None,
        delays: dict[str, float] | None = None,
        pause_on: tuple[str, str] | None = None,
        entered_event: asyncio.Event | None = None,
        gate_event: asyncio.Event | None = None,
    ) -> None:
        self.calls: list[tuple[str, str]] = []
        self._render_responses = dict(render_responses or {})
        self._delays = dict(delays or {})
        self._pause_on = pause_on
        self._entered = entered_event
        self._gate = gate_event

    async def call(
        self,
        prompt: str,
        models: list[str],
        images: list[bytes] | None = None,
        on_usage: Any = None,
        effort: str = "medium",
    ) -> str:
        op = current_operation()
        stage = op.stage if op is not None else "unknown"
        work_unit = op.work_unit if op is not None else "unknown"

        if self._pause_on is not None and (stage, work_unit) == self._pause_on:
            if self._entered is not None:
                self._entered.set()
            if self._gate is not None:
                await self._gate.wait()

        if work_unit in self._delays:
            await asyncio.sleep(self._delays[work_unit])

        self.calls.append((stage, work_unit))
        used_model = models[0]
        if on_usage is not None:
            res = on_usage({"model": used_model, "prompt": 100, "output": 40})
            if res is not None:
                await res

        if stage == "split_topics":
            return json.dumps(_TOPICS_1, ensure_ascii=False)
        if stage == "subsplit":
            return json.dumps(_SECTIONS_3, ensure_ascii=False)
        if stage == "render":
            return self._render_responses.get(work_unit, f"Конспект {work_unit}.")
        raise AssertionError(f"Unexpected stage={stage} work_unit={work_unit}")


class _FakeCutter:
    def __init__(self, *, fail_once: bool = False) -> None:
        self.calls = 0
        self._fail_once = fail_once
        self.seen_timecodes: list[list[tuple[str, str]]] = []

    async def cut(self, source_path: Path, sections: list[Section], output_dir: Path) -> list[Path]:
        self.calls += 1
        self.seen_timecodes.append([(s.start, s.end) for s in sections])
        if self._fail_once:
            self._fail_once = False
            raise RuntimeError("ffmpeg cut failed")
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for idx, _sec in enumerate(sections, start=1):
            p = output_dir / f"clip_{idx:02d}.mp3"
            p.write_bytes(f"mp3-clip-{idx}".encode())
            paths.append(p)
        return paths


class _FakeExporter:
    def __init__(self, *, fail_once: bool = False) -> None:
        self.calls = 0
        self._fail_once = fail_once

    async def export(
        self,
        topics: list[Topic],
        media_fragments: list[Path],
        slide_assets: list[SlideAsset] | None = None,
        slide_placements: Any = None,
        output_dir: Path | None = None,
        media_kind: str = "audio",
    ) -> ExportResult:
        self.calls += 1
        if self._fail_once:
            self._fail_once = False
            raise RuntimeError("markdown export failed")
        assert output_dir is not None
        out = output_dir / "output"
        out.mkdir(parents=True, exist_ok=True)
        md_parts = [f"## {s.title}\n\n{s.content}" for t in topics for s in t.sections]
        (out / "конспект.md").write_text("\n\n".join(md_parts), encoding="utf-8")
        media_dir = out / media_kind
        media_dir.mkdir(parents=True, exist_ok=True)
        media_targets: list[Path] = []
        for frag in media_fragments:
            dst = media_dir / frag.name
            dst.write_bytes(frag.read_bytes())
            media_targets.append(dst)
        return ExportResult(output_root=out, media_targets=media_targets, slide_targets={})


class _FailOnceStructureUploadProxy:
    def __init__(self, delegate: S3Storage, *, fail_on_structure: bool) -> None:
        self._delegate = delegate
        self.fail_on_structure = fail_on_structure

    async def upload_file(self, local_path: Path, key: str) -> None:
        if self.fail_on_structure and key.endswith("structure.json"):
            self.fail_on_structure = False
            raise RuntimeError("partial upload failed on structure.json")
        await self._delegate.upload_file(local_path, key)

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
    storage: Any,
    *,
    clock: _MutableClock,
    transcriber: _FakeTranscriber,
    llm_client: _ScriptedLlmClient,
    cutter: _FakeCutter | None = None,
    exporter: _FakeExporter | None = None,
    webhook: _RecordingWebhook | None = None,
    telemetry: RouterTelemetryRegistry | None = None,
    concurrency_render: int = 1,
) -> PipelineService:
    structurizer = GeminiStructurizer(
        gemini_client=llm_client,  # type: ignore[arg-type]
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=concurrency_render,
        prompts_dir=_PROMPTS_DIR,
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
    )
    return PipelineService(
        repository=repo,
        transcriber=transcriber,
        structurizer=structurizer,
        audio_cutter=cutter or _FakeCutter(),
        exporter=exporter or _FakeExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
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
            "tmp_path": tmp_path,
        }

    await engine.dispose()


async def test_mid_render_interrupt_resumes_only_missing_section_and_cleans_idempotently_pg_minio(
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
        files={"audio": ("lec.mp3", b"audio-mid-render-" + uuid.uuid4().bytes, "audio/mpeg")},
    )
    assert resp.status_code == 200
    tid = resp.json()["task_id"]

    try:
        shutil.rmtree(api_work_dir)
        api_work_dir.mkdir(parents=True, exist_ok=True)

        # ── 1. Прерываемся после 2 успешных разделов (на входе в render section:2) ──
        e1 = asyncio.Event()
        g1 = asyncio.Event()
        tr1 = _FakeTranscriber()
        llm1 = _ScriptedLlmClient(
            render_responses={
                "section:0": "Готовый текст раздела 1.",
                "section:1": "Готовый текст раздела 2.",
                "section:2": "Готовый текст раздела 3.",
            },
            pause_on=("render", "section:2"),
            entered_event=e1,
            gate_event=g1,
        )
        webhook = _RecordingWebhook()
        wd1 = tmp_path / "w1"
        w1 = PipelineWorker(
            service=_make_pipeline_service(
                repo,
                storage,
                clock=clock,
                transcriber=tr1,
                llm_client=llm1,
                webhook=webhook,
                concurrency_render=1,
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

        snap1 = await repo.get(tid)
        assert snap1 is not None
        assert snap1.status == TaskStatus.PROCESSING
        assert snap1.result_path is None
        cp1 = parse_task_checkpoints(snap1.checkpoints)
        assert set(cp1.rendered_sections.keys()) == {"0", "1"}
        assert cp1.final_structure is None
        assert webhook.events == []
        shutil.rmtree(wd1, ignore_errors=True)

        # ── 2. Новый воркер без локального work_dir вызывает LLM ТОЛЬКО для section:2 ──
        clock.advance(seconds=45)
        tr2 = _FakeTranscriber()
        llm2 = _ScriptedLlmClient(
            render_responses={"section:2": "Готовый текст раздела 3."},
        )
        telemetry2 = RouterTelemetryRegistry()
        wd2 = tmp_path / "w2"
        w2 = PipelineWorker(
            service=_make_pipeline_service(
                repo,
                storage,
                clock=clock,
                transcriber=tr2,
                llm_client=llm2,
                webhook=webhook,
                telemetry=telemetry2,
                concurrency_render=2,
            ),
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=wd2,
            owner_id="worker-2",
            lease_duration=timedelta(seconds=60),
            heartbeat_interval=timedelta(seconds=20),
        )
        await w2.start()
        try:
            assert await w2.recover_once() == 1
            await w2.stop()
        finally:
            await w2.stop(cancel_active=True)

        assert tr2.calls == 0
        assert llm2.calls == [("render", "section:2")]

        done = await repo.get(tid)
        assert done is not None
        assert done.status == TaskStatus.DONE
        assert done.progress_pct == 100
        assert done.result_path is not None
        assert done.result_path.startswith(f"results/{tid}/attempts/")
        assert done.result_path.endswith("/")
        # 1 split + 1 subsplit + 3 renders = 5 уникальных LLM-вызовов, без удвоения.
        assert done.usage["transcribe"]["audio_seconds"] == 30
        assert done.usage["structurize"]["by_model"]["google/gemini-3.6-flash"]["calls"] == 5
        assert webhook.events == [(tid, TaskStatus.DONE)]

        # Порядок разделов в Markdown сохранён канонично.
        md_local = tmp_path / "downloaded.md"
        await storage.download_file(f"{done.result_path}output/конспект.md", md_local)
        md_text = md_local.read_text(encoding="utf-8")
        assert (
            md_text.index("Готовый текст раздела 1.")
            < md_text.index("Готовый текст раздела 2.")
            < md_text.index("Готовый текст раздела 3.")
        )

        # Промежуточные артефакты tasks/<tid>/ очищены после подтверждённого DONE,
        # а повторный вызов очистки идемпотентен и не трогает results/<tid>/.
        assert await storage.list_keys(f"tasks/{tid}/") == []
        result_keys_before = await storage.list_keys(f"results/{tid}/")
        assert result_keys_before != []
        await storage.delete_prefix(task_artifacts_prefix(tid))
        assert await storage.list_keys(f"tasks/{tid}/") == []
        assert await storage.list_keys(f"results/{tid}/") == result_keys_before

        summary2 = telemetry2.summary_for(tid)
        assert summary2.by_stage["render"].checkpoint_hits == 2
    finally:
        await client.delete(f"/api/v1/tasks/{tid}")


@pytest.mark.parametrize("fail_stage", ["cut", "export", "upload"])
async def test_cut_export_upload_failure_resumes_from_final_structure_pg_minio(
    pg_minio_env, fail_stage: str
):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    storage: S3Storage = pg_minio_env["storage"]
    api_work_dir: Path = pg_minio_env["work_dir"]
    tmp_path: Path = pg_minio_env["tmp_path"]

    clock = _MutableClock()
    resp = await client.post(
        "/api/v1/tasks",
        files={
            "audio": (
                f"lec_{fail_stage}.mp3",
                f"audio-{fail_stage}-".encode() + uuid.uuid4().bytes,
                "audio/mpeg",
            )
        },
    )
    assert resp.status_code == 200
    tid = resp.json()["task_id"]

    try:
        shutil.rmtree(api_work_dir)
        api_work_dir.mkdir(parents=True, exist_ok=True)

        webhook = _RecordingWebhook()
        telemetry = RouterTelemetryRegistry()

        # ── 1. Первый прогон: доходим до final_structure, падаем на cut / export / upload ──
        storage_proxy = _FailOnceStructureUploadProxy(
            storage, fail_on_structure=(fail_stage == "upload")
        )
        tr1 = _FakeTranscriber()
        llm1 = _ScriptedLlmClient(
            render_responses={
                "section:0": "Раздел A.",
                "section:1": "Раздел B.",
                "section:2": "Раздел C.",
            },
            delays={"section:0": 0.04, "section:1": 0.02, "section:2": 0.0},
        )
        cutter1 = _FakeCutter(fail_once=(fail_stage == "cut"))
        exporter1 = _FakeExporter(fail_once=(fail_stage == "export"))
        wd1 = tmp_path / f"w1_{fail_stage}"
        w1 = PipelineWorker(
            service=_make_pipeline_service(
                repo,
                storage_proxy,
                clock=clock,
                transcriber=tr1,
                llm_client=llm1,
                cutter=cutter1,
                exporter=exporter1,
                webhook=webhook,
                telemetry=telemetry,
                concurrency_render=3,
            ),
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=wd1,
            owner_id="worker-1",
            lease_duration=timedelta(seconds=60),
            heartbeat_interval=timedelta(seconds=20),
        )
        await w1.start()
        try:
            assert await w1.recover_once() == 1
            await w1.stop()
        finally:
            await w1.stop(cancel_active=True)

        failed = await repo.get(tid)
        assert failed is not None
        assert failed.status == TaskStatus.FAILED
        assert failed.result_path is None
        progress_after_fail = failed.progress_pct
        cp_after_fail = parse_task_checkpoints(failed.checkpoints)
        assert cp_after_fail.final_structure is not None
        assert failed.usage["structurize"]["by_model"]["google/gemini-3.6-flash"]["calls"] == 5
        assert webhook.events == [(tid, TaskStatus.FAILED)]
        # Промежуточные артефакты не удалены при ошибке.
        assert await storage.list_keys(f"tasks/{tid}/checkpoints/") != []
        shutil.rmtree(wd1, ignore_errors=True)

        # ── 2. Возвращаем задачу в PENDING и запускаем нового воркера с пустым work_dir ──
        failed.status = TaskStatus.PENDING
        failed.error = None
        failed.error_code = None
        await repo.update(failed)

        clock.advance(seconds=10)
        tr2 = _FakeTranscriber()
        llm2 = _ScriptedLlmClient()
        cutter2 = _FakeCutter()
        exporter2 = _FakeExporter()
        wd2 = tmp_path / f"w2_{fail_stage}"
        w2 = PipelineWorker(
            service=_make_pipeline_service(
                repo,
                storage,
                clock=clock,
                transcriber=tr2,
                llm_client=llm2,
                cutter=cutter2,
                exporter=exporter2,
                webhook=webhook,
                telemetry=telemetry,
                concurrency_render=2,
            ),
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=wd2,
            owner_id="worker-2",
            lease_duration=timedelta(seconds=60),
            heartbeat_interval=timedelta(seconds=20),
        )
        await w2.start()
        try:
            assert await w2.recover_once() == 1
            await w2.stop()
        finally:
            await w2.stop(cancel_active=True)

        # 0 повторных STT, 0 повторных LLM-вызовов, прежние таймкоды.
        assert tr2.calls == 0
        assert llm2.calls == []
        assert cutter2.seen_timecodes[0] == [
            ("00:00:00", "00:00:10"),
            ("00:00:10", "00:00:20"),
            ("00:00:20", "00:00:30"),
        ]

        done = await repo.get(tid)
        assert done is not None
        assert done.status == TaskStatus.DONE
        assert done.progress_pct == 100
        assert done.progress_pct >= progress_after_fail
        assert done.result_path is not None
        assert done.result_path.startswith(f"results/{tid}/attempts/")
        assert done.result_path.endswith("/")
        assert done.usage["transcribe"]["audio_seconds"] == 30
        assert done.usage["structurize"]["by_model"]["google/gemini-3.6-flash"]["calls"] == 5
        assert webhook.events == [(tid, TaskStatus.FAILED), (tid, TaskStatus.DONE)]

        result_keys = set(await storage.list_keys(done.result_path))
        assert f"{done.result_path}output/structure.json" in result_keys
        assert f"{done.result_path}output/transcript.srt" in result_keys
        assert f"{done.result_path}output/конспект.md" in result_keys
        assert f"{done.result_path}output/audio/clip_01.mp3" in result_keys
        assert f"{done.result_path}output/audio/clip_02.mp3" in result_keys
        assert f"{done.result_path}output/audio/clip_03.mp3" in result_keys
        assert f"results/{tid}/output/structure.json" in set(
            await storage.list_keys(f"results/{tid}/")
        )

        # Проверяем, что structure.json и transcript.srt содержат прежние таймкоды и порядок.
        struct_local = tmp_path / f"structure_{fail_stage}.json"
        await storage.download_file(f"results/{tid}/output/structure.json", struct_local)
        struct_data = json.loads(struct_local.read_text(encoding="utf-8"))
        subtopics = [st for sec in struct_data["sections"] for st in sec["subtopics"]]
        assert [st["title"] for st in subtopics] == ["Раздел 1", "Раздел 2", "Раздел 3"]
        assert [(st["media"]["start"], st["media"]["end"]) for st in subtopics] == [
            ("00:00:00", "00:00:10"),
            ("00:00:10", "00:00:20"),
            ("00:00:20", "00:00:30"),
        ]
        srt_local = tmp_path / f"transcript_{fail_stage}.srt"
        await storage.download_file(f"{done.result_path}output/transcript.srt", srt_local)
        assert "00:00:10,000 --> 00:00:20,000" in srt_local.read_text(encoding="utf-8")

        # После подтверждённого DONE промежуточные артефакты очищены.
        assert await storage.list_keys(f"tasks/{tid}/") == []
        assert telemetry.summary_for(tid).by_stage["final_structure"].checkpoint_hits == 1
    finally:
        await client.delete(f"/api/v1/tasks/{tid}")


async def test_sha256_corruption_and_selective_glossary_invalidation_pg_minio(pg_minio_env):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    storage: S3Storage = pg_minio_env["storage"]
    tmp_path: Path = pg_minio_env["tmp_path"]

    clock = _MutableClock()
    resp = await client.post(
        "/api/v1/tasks",
        files={"audio": ("glossary.mp3", b"audio-glossary-" + uuid.uuid4().bytes, "audio/mpeg")},
    )
    assert resp.status_code == 200
    tid = resp.json()["task_id"]

    try:
        claimed = await repo.try_claim(tid, "w-1", timedelta(minutes=5), now=clock())
        assert claimed is not None and claimed.lease_expires_at is not None
        lease = TaskLease(
            task_id=claimed.task_id,
            owner_id="w-1",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at,
        )

        slide_img = tmp_path / "slide1.png"
        slide_img.write_bytes(b"fake-png-slide-1")
        slide_assets = [
            SlideAsset(
                slide_num=1,
                path=slide_img,
                origin="document",
                extracted_text="Raft consensus",
                native_text_quality="good",
            )
        ]

        class _FakeAlignment:
            def __init__(self, proper_nouns: tuple[str, ...]) -> None:
                self._proper_nouns = proper_nouns

            async def align(self, **kwargs: Any) -> AlignmentResult:
                return AlignmentResult(
                    assignments=(
                        SlideAssignment(
                            slide_num=1,
                            match_status="discussed",
                            global_section_id=1,
                            evidence_block_ids=(2,),
                            anchor_s=12.0,
                            assignment_confidence="verified",
                            score=1.0,
                            reason_code="verified",
                        ),
                    ),
                    catalog={
                        1: SlideCatalogEntry(
                            slide_num=1,
                            role="content",
                            title="Raft",
                            visible_text="Raft consensus",
                            proper_nouns=self._proper_nouns,
                        )
                    },
                )

        srt = tmp_path / "transcript.srt"
        srt.write_text(_THREE_SECTION_SRT, encoding="utf-8")

        # ── 1. Первичный прогон: все 3 раздела сохранены в PG + MinIO ──
        llm1 = _ScriptedLlmClient(
            render_responses={
                "section:0": "Раздел 0 базовый.",
                "section:1": "Раздел 1 про Raft consensus.",
                "section:2": "Раздел 2 базовый.",
            }
        )
        session1 = TaskCheckpointSession(
            task=claimed,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "r1",
            usage_accumulator=UsageAccumulator(),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        s1 = GeminiStructurizer(
            gemini_client=llm1,  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
            document_alignment_mode="v2",
        )
        s1._document_alignment = _FakeAlignment(("Raft",))  # type: ignore[assignment]
        res1 = await s1.structurize(
            srt_path=srt,
            output_dir=tmp_path / "r1" / "out",
            slide_assets=slide_assets,
            checkpoints=session1,
        )
        assert res1.topics[0].sections[1].content.count("<!-- slide:1 -->") == 1

        # ── 2. Повреждаем байты чекпоинта section:0 в MinIO → пересчитывается ТОЛЬКО section:0 ──
        reloaded1 = await repo.get(tid)
        assert reloaded1 is not None
        cp1 = parse_task_checkpoints(reloaded1.checkpoints)
        corrupted_file = tmp_path / "corrupted.json"
        corrupted_file.write_bytes(b"corrupted-section-0-payload")
        await storage.upload_file(corrupted_file, cp1.rendered_sections["0"].artifact.key)

        llm2 = _ScriptedLlmClient(
            render_responses={"section:0": "Раздел 0 восстановленный после битого SHA."}
        )
        session2 = TaskCheckpointSession(
            task=reloaded1,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "r2",
            usage_accumulator=UsageAccumulator.from_existing(reloaded1.usage),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        s2 = GeminiStructurizer(
            gemini_client=llm2,  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
            document_alignment_mode="v2",
        )
        s2._document_alignment = _FakeAlignment(("Raft",))  # type: ignore[assignment]
        res2 = await s2.structurize(
            srt_path=srt,
            output_dir=tmp_path / "r2" / "out",
            slide_assets=slide_assets,
            checkpoints=session2,
        )
        assert llm2.calls == [("render", "section:0")]
        assert res2.topics[0].sections[0].content == "Раздел 0 восстановленный после битого SHA."
        assert res2.topics[0].sections[1].content.count("<!-- slide:1 -->") == 1
        assert res2.topics[0].sections[2].content == "Раздел 2 базовый."

        # ── 3. Меняем справочник слайда 1 (section:1) → пересчитывается ТОЛЬКО section:1 ──
        reloaded2 = await repo.get(tid)
        assert reloaded2 is not None
        llm3 = _ScriptedLlmClient(
            render_responses={"section:1": "Раздел 1 про Raft consensus и Paxos."}
        )
        session3 = TaskCheckpointSession(
            task=reloaded2,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "r3",
            usage_accumulator=UsageAccumulator.from_existing(reloaded2.usage),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        s3 = GeminiStructurizer(
            gemini_client=llm3,  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
            document_alignment_mode="v2",
        )
        s3._document_alignment = _FakeAlignment(("Raft", "Paxos"))  # type: ignore[assignment]
        res3 = await s3.structurize(
            srt_path=srt,
            output_dir=tmp_path / "r3" / "out",
            slide_assets=slide_assets,
            checkpoints=session3,
        )
        assert llm3.calls == [("render", "section:1")]
        assert res3.topics[0].sections[0].content == "Раздел 0 восстановленный после битого SHA."
        assert "Раздел 1 про Raft consensus и Paxos." in res3.topics[0].sections[1].content
        assert res3.topics[0].sections[1].content.count("<!-- slide:1 -->") == 1
        assert res3.topics[0].sections[2].content == "Раздел 2 базовый."
    finally:
        await client.delete(f"/api/v1/tasks/{tid}")
