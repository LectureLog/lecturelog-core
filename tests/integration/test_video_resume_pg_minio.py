"""Интеграционные тесты возобновления видеорежима на реальных PostgreSQL + MinIO.

Прогоняются только при заданных TEST_PG_URL и TEST_MINIO_* (в обычном CI скипаются).
Проверяют:
- alembic upgrade head (включая миграцию 0008_add_task_checkpoints);
- синтетическое видео через API POST /api/v1/tasks и реальный PipelineWorker
  с несколькими группами классификации и QC;
- рестарт с полной потерей локального work_dir после границ классификации и QC
  без повторных LLM-запросов и без дублирования usage;
- отсутствие дублей кадров и маркеров, порядок и привязку по времени в экспорте;
- запрет слайдов (no_slides=true) и видео с колодой (ADR-0001);
- изолированную очистку контрольных точек и артефактов при DELETE.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import aioboto3
import fitz
import httpx
import pytest
from aiobotocore.config import AioConfig

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.worker import PipelineJob, PipelineWorker
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.models import Section, Topic
from lecturelog.domain.slides import SlidePlacement, StructurizeContext, StructurizeResult
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.frames.provider import VideoFrameProvider
from lecturelog.infrastructure.frames.types import FramesTuning
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.storage.s3_storage import S3Storage
from tests.support.synthetic_video import board_frames, slides_frames, speaker_frames, write_video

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

_PROMPTS_DIR = Path("prompts")
_MARKER_RE = re.compile(r"<!-- slide:(\d+) -->")

_SRT = """1
00:00:00,000 --> 00:00:35,000
вступление и постановка задачи

2
00:00:35,000 --> 00:02:05,000
разбираем архитектуру по слайдам

3
00:02:05,000 --> 00:03:35,000
выводим формулу на доске
"""


class _MutableClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 15, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


class _RecordingWorker:
    def __init__(self) -> None:
        self.jobs: list[PipelineJob] = []

    async def enqueue(self, job: PipelineJob) -> None:
        self.jobs.append(job)

    async def cancel(self, task_id: str) -> bool:
        return False


class _LocalVideoIngestor:
    async def ingest(self, source, output_dir: Path) -> Path:
        return source.path

    async def extract_audio(self, video_path: Path, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        wav = output_dir / "audio.wav"
        wav.write_bytes(b"synthetic-wav")
        return wav


class _FixedTranscriber:
    async def transcribe(self, audio_path: Path, output_dir: Path, on_progress=None, on_usage=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        srt = output_dir / "transcript.srt"
        srt.write_text(_SRT, encoding="utf-8")
        if on_progress is not None:
            res = on_progress(100)
            if inspect.isawaitable(res):
                await res
        if on_usage is not None:
            res = on_usage({"audio_seconds": 215, "provider": "groq", "model": "whisper-large-v3"})
            if inspect.isawaitable(res):
                await res
        return srt


class _VideoStructurizer:
    def __init__(self) -> None:
        self.seen_slide_origins: list[list[str]] = []
        self.seen_contexts: list[StructurizeContext] = []

    async def structurize(
        self,
        srt_path: Path,
        slide_assets,
        context: StructurizeContext,
        output_dir: Path,
        on_progress=None,
        on_usage=None,
    ) -> StructurizeResult:
        self.seen_slide_origins.append([a.origin for a in slide_assets])
        self.seen_contexts.append(context)
        if on_usage is not None:
            res = on_usage(
                {
                    "provider": "gemini",
                    "model": "google/gemini-3.6-flash",
                    "prompt": 50,
                    "output": 25,
                }
            )
            if inspect.isawaitable(res):
                await res
        sec1 = Section(
            title="Слайды по архитектуре",
            start="0:35",
            end="2:05",
            content=(
                "Первый абзац про архитектуру.\n\nВторой абзац про компоненты.\n\nТретий абзац."
            ),
            slide_indices=[a.slide_num for a in slide_assets] if slide_assets else [],
        )
        sec2 = Section(
            title="Разбор на доске",
            start="2:05",
            end="3:35",
            content="Начало вывода на доске.\n\nИтоговая формула.",
            slide_indices=[],
        )
        placements = tuple(
            SlidePlacement(a.slide_num, "inline", 0, anchor_confidence="verified")
            for a in slide_assets
        )
        return StructurizeResult(
            topics=[
                Topic(
                    title="Основная часть",
                    start="0:35",
                    end="3:35",
                    sections=[sec1, sec2],
                    slide_indices=[a.slide_num for a in slide_assets] if slide_assets else [],
                )
            ],
            slide_placements=placements,
        )


class _DummyCutter:
    async def cut(self, source_path: Path, sections, output_dir: Path) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        out: list[Path] = []
        for idx, _sec in enumerate(sections, start=1):
            p = output_dir / f"s{idx}.mp4"
            p.write_bytes(b"mp4-frag")
            out.append(p)
        return out


class _BoundaryInterruptLlm:
    """VLM, позволяющий прервать выполнение (CancelledError) после указанного вызова,
    имитируя падение процесса воркера прямо на границе между группами."""

    def __init__(
        self,
        *,
        crash_on_classify_index: int | None = None,
        crash_on_qc_index: int | None = None,
    ) -> None:
        self.classify_calls: list[int] = []
        self.qc_calls: list[int] = []
        self._crash_classify = crash_on_classify_index
        self._crash_qc = crash_on_qc_index

    async def call(
        self,
        prompt: str,
        models: list[str],
        images=None,
        *,
        on_usage=None,
        response_json: bool = False,
        effort: str | None = None,
        retries: int = 5,
    ) -> str:
        n = len(images or [])
        is_qc = "Кадры:" in prompt
        if not is_qc:
            idx = len(self.classify_calls) + 1
            if self._crash_classify == idx:
                raise asyncio.CancelledError("simulated worker crash mid-classify")
            self.classify_calls.append(n)
            if on_usage is not None:
                res = on_usage({"model": models[0], "prompt": 100, "output": 10})
                if inspect.isawaitable(res):
                    await res
            # Оставляем типы из сигнатур B (передаём пустой список вердиктов не нужно —
            # возвращаем валидные вердикты с сохранением контента)
            return json.dumps(
                {
                    "results": [
                        {"idx": i + 1, "type": "slides", "content_bbox": None, "board_kind": "none"}
                        for i in range(n)
                    ]
                }
            )

        idx = len(self.qc_calls) + 1
        if self._crash_qc == idx:
            raise asyncio.CancelledError("simulated worker crash mid-qc")
        self.qc_calls.append(n)
        if on_usage is not None:
            res = on_usage({"model": models[0], "prompt": 60, "output": 15})
            if inspect.isawaitable(res):
                await res
        return json.dumps(
            {
                "results": [
                    {
                        "idx": i + 1,
                        "keep": True,
                        "caption": f"Кадр QC-{idx}-{i + 1}",
                        "dup_group": None,
                    }
                    for i in range(n)
                ]
            }
        )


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


def _make_synthetic_video(path: Path) -> Path:
    frames = (
        speaker_frames(total_secs=35, seed=7)
        + slides_frames(n_slides=3, secs_per_slide=30, seed=1)
        + board_frames(write_secs=40, erase_at=50, total_secs=90, seed=3, with_teacher=False)
    )
    return write_video(frames, path, fps=1)


def _make_pdf_deck(path: Path) -> Path:
    doc = fitz.open()
    for i in range(1, 3):
        page = doc.new_page(width=400, height=300)
        page.insert_text((40, 80), f"Deck Slide {i}: Architecture", fontsize=18)
    doc.save(str(path))
    doc.close()
    return path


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
    work_dir = tmp_path / "api_work"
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
            "app": app,
            "client": client,
            "repo": repo,
            "storage": storage,
            "work_dir": work_dir,
            "tmp_path": tmp_path,
        }

    await engine.dispose()


async def test_video_resume_across_classify_and_qc_boundaries_on_pg_minio(pg_minio_env):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    storage: S3Storage = pg_minio_env["storage"]
    tmp_path: Path = pg_minio_env["tmp_path"]

    video_path = _make_synthetic_video(tmp_path / "lecture.mp4")
    tuning = FramesTuning(vlm_batch=2)
    clock = _MutableClock()

    resp = await client.post(
        "/api/v1/tasks",
        files={"video": ("lecture.mp4", video_path.read_bytes(), "video/mp4")},
    )
    assert resp.status_code == 200
    tid = resp.json()["task_id"]

    try:
        # Этап 1: воркер 1 падает на 2-й группе классификации после сохранения 1-й группы.
        llm1 = _BoundaryInterruptLlm(crash_on_classify_index=2)
        work1 = tmp_path / "w1"
        svc1 = PipelineService(
            repository=repo,
            transcriber=_FixedTranscriber(),
            structurizer=_VideoStructurizer(),
            audio_cutter=_DummyCutter(),
            video_cutter=_DummyCutter(),
            ingestor=_LocalVideoIngestor(),
            exporter=ObsidianExporter(),
            progress_plan_factory=ProgressPlan.for_video,
            storage=storage,
            clock=clock,
        )
        worker1 = PipelineWorker(
            service=svc1,
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=work1,
            frames_provider_factory=lambda v, s: VideoFrameProvider(
                video_path=v,
                srt_path=s,
                llm=llm1,
                models=["google/gemini-3.5-flash-lite"],
                effort="low",
                classify_models=["google/gemini-3.6-flash"],
                classify_effort="high",
                tuning=tuning,
                prompts_dir=_PROMPTS_DIR,
            ),
            owner_id="worker-1",
            lease_duration=timedelta(seconds=30),
            heartbeat_interval=timedelta(seconds=20),
        )
        await worker1.start()
        try:
            assert await worker1.recover_once() == 1
            await worker1.stop()
        finally:
            await worker1.stop(cancel_active=True)

        assert len(llm1.classify_calls) == 1
        assert llm1.qc_calls == []
        # Полная потеря локального каталога после рестарта!
        shutil.rmtree(work1, ignore_errors=True)

        # Этап 2: истекает аренда; воркер 2 добирает задачу, НЕ вызывает 1-ю группу классификации,
        # сохраняет оставшиеся группы классификации + рендер + 1-ю группу QC, падает на 2-й QC.
        clock.advance(seconds=60)
        llm2 = _BoundaryInterruptLlm(crash_on_qc_index=2)
        work2 = tmp_path / "w2"
        svc2 = PipelineService(
            repository=repo,
            transcriber=_FixedTranscriber(),
            structurizer=_VideoStructurizer(),
            audio_cutter=_DummyCutter(),
            video_cutter=_DummyCutter(),
            ingestor=_LocalVideoIngestor(),
            exporter=ObsidianExporter(),
            progress_plan_factory=ProgressPlan.for_video,
            storage=storage,
            clock=clock,
        )
        worker2 = PipelineWorker(
            service=svc2,
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=work2,
            frames_provider_factory=lambda v, s: VideoFrameProvider(
                video_path=v,
                srt_path=s,
                llm=llm2,
                models=["google/gemini-3.5-flash-lite"],
                effort="low",
                classify_models=["google/gemini-3.6-flash"],
                classify_effort="high",
                tuning=tuning,
                prompts_dir=_PROMPTS_DIR,
            ),
            owner_id="worker-2",
            lease_duration=timedelta(seconds=30),
            heartbeat_interval=timedelta(seconds=20),
        )
        await worker2.start()
        try:
            assert await worker2.recover_once() == 1
            await worker2.stop()
        finally:
            await worker2.stop(cancel_active=True)

        assert len(llm2.classify_calls) >= 1
        assert len(llm2.qc_calls) == 1
        shutil.rmtree(work2, ignore_errors=True)

        # Этап 3: воркер 3 завершает задачу без повторных classify и без повторного QC батча 1.
        clock.advance(seconds=60)
        llm3 = _BoundaryInterruptLlm()
        work3 = tmp_path / "w3"
        svc3 = PipelineService(
            repository=repo,
            transcriber=_FixedTranscriber(),
            structurizer=_VideoStructurizer(),
            audio_cutter=_DummyCutter(),
            video_cutter=_DummyCutter(),
            ingestor=_LocalVideoIngestor(),
            exporter=ObsidianExporter(),
            progress_plan_factory=ProgressPlan.for_video,
            storage=storage,
            clock=clock,
        )
        worker3 = PipelineWorker(
            service=svc3,
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=work3,
            frames_provider_factory=lambda v, s: VideoFrameProvider(
                video_path=v,
                srt_path=s,
                llm=llm3,
                models=["google/gemini-3.5-flash-lite"],
                effort="low",
                classify_models=["google/gemini-3.6-flash"],
                classify_effort="high",
                tuning=tuning,
                prompts_dir=_PROMPTS_DIR,
            ),
            owner_id="worker-3",
            lease_duration=timedelta(seconds=30),
            heartbeat_interval=timedelta(seconds=20),
        )
        await worker3.start()
        try:
            assert await worker3.recover_once() == 1
            await worker3.stop()
        finally:
            await worker3.stop(cancel_active=True)

        assert llm3.classify_calls == [], "готовые группы классификации не должны повторяться"
        assert len(llm3.qc_calls) >= 1

        done = await repo.get(tid)
        assert done is not None
        assert done.status == TaskStatus.DONE
        assert done.result_path is not None
        assert done.result_path.startswith(f"results/{tid}/attempts/")
        assert done.result_path.endswith("/")

        # Проверяем, что usage не удвоен попаданиями в контрольные точки.
        total_classify = len(llm1.classify_calls) + len(llm2.classify_calls)
        total_qc = len(llm2.qc_calls) + len(llm3.qc_calls)
        vs_usage = done.usage["video_slides"]["by_model"]
        assert vs_usage["google/gemini-3.6-flash"]["calls"] == total_classify
        assert vs_usage["google/gemini-3.5-flash-lite"]["calls"] == total_qc
        assert done.usage["total"]["slides_origin"] == "video_extracted"

        # Проверяем structure.json: порядок, нет дублей кадров и маркеров.
        struct_local = tmp_path / "structure.json"
        await storage.download_file(f"results/{tid}/output/structure.json", struct_local)
        structure = json.loads(struct_local.read_text(encoding="utf-8"))
        all_slide_nums: list[int] = []
        all_slide_keys: list[str] = []
        all_markers: list[int] = []
        for topic in structure["sections"]:
            for sub in topic["subtopics"]:
                all_slide_nums.extend(sub["slide_nums"])
                all_slide_keys.extend(sub["slide_keys"])
                all_markers.extend(int(m) for m in _MARKER_RE.findall(sub["content_md"]))
        assert len(all_slide_nums) >= 3
        assert all_slide_nums == list(range(1, len(all_slide_nums) + 1))
        assert len(all_slide_keys) == len(set(all_slide_keys)) == len(all_slide_nums)
        assert sorted(all_markers) == all_slide_nums
        assert len(all_markers) == len(set(all_markers)), "дубли маркеров в конспекте"
        result_keys = set(await storage.list_keys(f"results/{tid}/"))
        assert set(all_slide_keys).issubset(result_keys)

        # Промежуточные артефакты tasks/<tid>/ очищены после DONE.
        assert await storage.list_keys(f"tasks/{tid}/") == []
    finally:
        await client.delete(f"/api/v1/tasks/{tid}")


async def test_no_slides_video_with_deck_adr0001_and_delete_isolation_on_pg_minio(pg_minio_env):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    storage: S3Storage = pg_minio_env["storage"]
    tmp_path: Path = pg_minio_env["tmp_path"]

    video_path = _make_synthetic_video(tmp_path / "lecture_modes.mp4")
    video_bytes = video_path.read_bytes()
    pdf_path = _make_pdf_deck(tmp_path / "deck.pdf")
    clock = _MutableClock()

    # 1. Запрет слайдов: 0 визуальных запросов.
    r_off = await client.post(
        "/api/v1/tasks",
        data={"no_slides": "true"},
        files={"video": ("v.mp4", video_bytes, "video/mp4")},
    )
    assert r_off.status_code == 200
    tid_off = r_off.json()["task_id"]

    # 2. Видео с колодой (ADR-0001): только страницы колоды, VideoFrameProvider не вызывается.
    r_deck = await client.post(
        "/api/v1/tasks",
        files={
            "video": ("v.mp4", video_bytes, "video/mp4"),
            "slides": ("deck.pdf", pdf_path.read_bytes(), "application/pdf"),
        },
    )
    assert r_deck.status_code == 200
    tid_deck = r_deck.json()["task_id"]

    # 3. Две задачи в видеорежиме для проверки изолированного DELETE.
    r_del1 = await client.post(
        "/api/v1/tasks",
        files={"video": ("v.mp4", video_bytes, "video/mp4")},
    )
    r_del2 = await client.post(
        "/api/v1/tasks",
        files={"video": ("v.mp4", video_bytes, "video/mp4")},
    )
    assert r_del1.status_code == 200 and r_del2.status_code == 200
    tid_del1 = r_del1.json()["task_id"]
    tid_del2 = r_del2.json()["task_id"]

    try:
        frame_factory_calls = 0

        def _forbid_frames_factory(v: Path, s: Path):
            nonlocal frame_factory_calls
            frame_factory_calls += 1
            raise AssertionError("VideoFrameProvider не должен вызываться для no_slides/deck")

        structurizer = _VideoStructurizer()
        svc = PipelineService(
            repository=repo,
            transcriber=_FixedTranscriber(),
            structurizer=structurizer,
            audio_cutter=_DummyCutter(),
            video_cutter=_DummyCutter(),
            ingestor=_LocalVideoIngestor(),
            exporter=ObsidianExporter(),
            progress_plan_factory=ProgressPlan.for_video,
            storage=storage,
            clock=clock,
        )
        worker = PipelineWorker(
            service=svc,
            concurrency=2,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "modes_work",
            frames_provider_factory=_forbid_frames_factory,
            owner_id="modes-worker",
        )
        await worker.start()
        try:
            # Обрабатываем только tid_off и tid_deck (tid_del1/tid_del2 не трогаем этим воркером:
            # пометим их временно активными арендами, чтобы recover_once забрал именно off и deck).
            assert (
                await repo.try_claim(tid_del1, "hold-1", timedelta(minutes=10), now=clock())
                is not None
            )
            assert (
                await repo.try_claim(tid_del2, "hold-2", timedelta(minutes=10), now=clock())
                is not None
            )
            assert await worker.recover_once() == 2
            await worker.stop()
        finally:
            await worker.stop(cancel_active=True)

        assert frame_factory_calls == 0

        done_off = await repo.get(tid_off)
        assert done_off is not None and done_off.status == TaskStatus.DONE
        assert "video_slides" not in done_off.usage
        assert done_off.usage["total"]["slides_origin"] == "none"

        done_deck = await repo.get(tid_deck)
        assert done_deck is not None and done_deck.status == TaskStatus.DONE
        assert "video_slides" not in done_deck.usage
        assert done_deck.usage["total"]["slides_origin"] == "document"
        assert ["document", "document"] in structurizer.seen_slide_origins
        assert any(ctx.local_video_path is not None for ctx in structurizer.seen_contexts)

        # Проверяем изолированную очистку DELETE для tid_del1 vs tid_del2.
        from lecturelog.domain.models import TaskLease
        from lecturelog.infrastructure.frames.checkpoints import VideoFrameCheckpointStore

        t1 = await repo.get(tid_del1)
        t2 = await repo.get(tid_del2)
        assert t1 is not None and t2 is not None
        for t, owner in ((t1, "hold-1"), (t2, "hold-2")):
            cp_store = VideoFrameCheckpointStore(
                task_id=t.task_id,
                repository=repo,
                storage=storage,
                work_dir=tmp_path / f"cp_{t.task_id}",
                lease=TaskLease(
                    task_id=t.task_id,
                    owner_id=owner,
                    lease_token=t.lease_token,
                    lease_expires_at=t.lease_expires_at,
                ),
                clock=clock,
            )
            await cp_store.save_classify_batch(
                "batch:0:1", "fp-1", {1: {"idx": 1, "type": "slides"}}, model="m", effort="high"
            )

        assert (await client.delete(f"/api/v1/tasks/{tid_del1}")).status_code == 204
        assert await repo.list_checkpoints(tid_del1) == []
        assert await storage.list_keys(f"tasks/{tid_del1}/") == []
        # Вторая задача полностью сохранена!
        assert len(await repo.list_checkpoints(tid_del2)) == 1
        assert await storage.list_keys(f"tasks/{tid_del2}/") != []
    finally:
        for tid in (tid_off, tid_deck, tid_del1, tid_del2):
            await client.delete(f"/api/v1/tasks/{tid}")
