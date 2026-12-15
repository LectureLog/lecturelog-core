"""Интеграционные тесты возобновления документного режима (тикет 15) на реальных PostgreSQL + MinIO.

Прогоняются только при заданных TEST_PG_URL и TEST_MINIO_* (в обычном CI скипаются).
Проверяют:
- alembic upgrade head;
- PDF и PPTX в режимах v2, legacy и shadow через PipelineService + GeminiStructurizer + Exporter;
- рестарт с полной потерей локального work_dir без повторных LLM-запросов и без удвоения usage;
- восстановленный экспорт (встроенные страницы, галереи, приложение, отсутствие дублей,
  document-slide-alignment.json с status_reason);
- видео с колодой (ADR-0001 — только страницы колоды, video_slide_provider не подмешивает кадры);
- режим без слайдов (no_slides), изоляцию данных между задачами и удаление промежуточных
  объектов после DONE и DELETE.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import aioboto3
import fitz
import pytest
from aiobotocore.config import AioConfig

from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.use_cases.delete_task import DeleteTaskUseCase
from lecturelog.application.worker import WorkDirSweeper
from lecturelog.domain.checkpoints import parse_task_checkpoints
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.media_source import AudioSource, VideoFileSource
from lecturelog.domain.models import Task, TaskLease
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.llm.telemetry import current_operation
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.slides import document_provider as doc_provider_mod
from lecturelog.infrastructure.slides.document_provider import DocumentSlideProvider
from lecturelog.infrastructure.storage.s3_storage import S3Storage
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer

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

_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
_MARKER_RE = re.compile(r"<!-- slide:(\d+) -->")

_SRT = (
    "1\n"
    "00:00:00,000 --> 00:00:10,000\n"
    "Сегодня разберём протокол консенсуса Raft и выборы лидера в кластере.\n\n"
    "2\n"
    "00:00:10,000 --> 00:00:20,000\n"
    "Узлы Raft обмениваются сообщениями AppendEntries и RequestVote.\n\n"
    "3\n"
    "00:00:20,000 --> 00:00:30,000\n"
    "Во второй части рассмотрим структуру B-tree индексов в базах данных.\n\n"
    "4\n"
    "00:00:30,000 --> 00:00:40,000\n"
    "B-tree поддерживает сбалансированные листья и быстрый поиск по диапазону.\n\n"
    "5\n"
    "00:00:40,000 --> 00:00:50,000\n"
    "В третьей части изучим алгоритм Дейкстры для кратчайших путей в графе.\n\n"
    "6\n"
    "00:00:50,000 --> 00:01:00,000\n"
    "Алгоритм Дейкстры использует приоритетную очередь для релаксации рёбер.\n"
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


def _make_pdf(path: Path, texts: list[str]) -> Path:
    doc = fitz.open()
    for text in texts:
        page = doc.new_page(width=400, height=300)
        if text:
            page.insert_text((36, 72), text, fontsize=14)
    doc.save(str(path))
    doc.close()
    return path


class _StubTranscriber:
    def __init__(self) -> None:
        self.calls = 0

    async def transcribe(self, audio_path: Path, output_dir: Path, **kw: Any) -> Path:
        self.calls += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        srt = output_dir / "transcript.srt"
        srt.write_text(_SRT, encoding="utf-8")
        return srt


class _StubCutter:
    async def cut(
        self, source_path: Path, sections: Any, output_dir: Path, **kw: Any
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        fragments: list[Path] = []
        ext = ".mp4" if source_path.suffix.lower() == ".mp4" else ".mp3"
        for idx, _sec in enumerate(sections, start=1):
            frag = output_dir / f"frag_{idx:02d}{ext}"
            frag.write_bytes(b"media-fragment")
            fragments.append(frag)
        return fragments


class _StubIngestor:
    async def ingest(self, source: Any, output_dir: Path) -> Path:
        return source.path

    async def extract_audio(self, video_path: Path, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        wav = output_dir / "audio.wav"
        wav.write_bytes(b"fake-wav")
        return wav


class _ScriptedPgDeckLlm:
    def __init__(
        self,
        *,
        fail_on: dict[tuple[str, str], int] | None = None,
        model_name: str = "google/gemini-2.5-flash",
    ) -> None:
        self._fail_on = dict(fail_on or {})
        self._model_name = model_name
        self.calls: list[tuple[str, str]] = []

    async def call(
        self,
        *,
        prompt: str,
        models: list[str],
        images: list[bytes] | None = None,
        on_usage=None,
        **kwargs: Any,
    ) -> str:
        op = current_operation()
        stage = op.stage if op is not None else "unknown"
        work_unit = op.work_unit if op is not None else ""
        self.calls.append((stage, work_unit))

        key = (stage, work_unit)
        if self._fail_on.get(key, 0) > 0:
            self._fail_on[key] -= 1
            raise RuntimeError(f"Injected PG+MinIO crash at {stage}:{work_unit}")

        if on_usage is not None:
            res = on_usage(
                {
                    "model": self._model_name,
                    "prompt": 100,
                    "output": 40,
                }
            )
            if inspect.isawaitable(res):
                await res

        if stage == "split_topics":
            return json.dumps(
                [
                    {
                        "title": "Тема 1: Консенсус и индексы",
                        "start": "00:00:00,000",
                        "end": "00:00:40,000",
                    },
                    {
                        "title": "Тема 2: Графы",
                        "start": "00:00:40,000",
                        "end": "00:01:00,000",
                    },
                ],
                ensure_ascii=False,
            )
        if stage == "subsplit":
            if work_unit == "topic:0":
                return json.dumps(
                    [
                        {
                            "title": "Протокол Raft",
                            "start": "00:00:00,000",
                            "end": "00:00:20,000",
                        },
                        {
                            "title": "Индексы B-tree",
                            "start": "00:00:20,000",
                            "end": "00:00:40,000",
                        },
                    ],
                    ensure_ascii=False,
                )
            return json.dumps(
                [
                    {
                        "title": "Алгоритм Дейкстры",
                        "start": "00:00:40,000",
                        "end": "00:01:00,000",
                    }
                ],
                ensure_ascii=False,
            )
        if stage == "slide_catalog":
            catalog_map = {
                1: {
                    "slide_num": 1,
                    "role": "content",
                    "title": "Протокол Raft",
                    "visible_text": "Raft AppendEntries RequestVote выборы лидера",
                    "source_concepts": ["Raft", "AppendEntries", "RequestVote"],
                    "transcript_language_terms": ["Raft", "выборы лидера", "AppendEntries"],
                    "visual_summary": "Схема кластера Raft",
                    "formulas": [],
                    "proper_nouns": ["Raft", "AppendEntries"],
                },
                2: {
                    "slide_num": 2,
                    "role": "content",
                    "title": "Индексы B-tree",
                    "visible_text": "B-tree сбалансированные листья поиск по диапазону",
                    "source_concepts": ["B-tree"],
                    "transcript_language_terms": ["B-tree", "сбалансированные листья"],
                    "visual_summary": "Схема B-tree",
                    "formulas": [],
                    "proper_nouns": ["B-tree"],
                },
                3: {
                    "slide_num": 3,
                    "role": "blank",
                    "title": None,
                    "visible_text": "",
                    "source_concepts": [],
                    "transcript_language_terms": [],
                    "visual_summary": "",
                    "formulas": [],
                    "proper_nouns": [],
                },
            }
            nums = [int(x) for x in work_unit.split(":")[1].split(",")]
            return json.dumps({"slides": [catalog_map[n] for n in nums]}, ensure_ascii=False)
        if stage in {"slide_semantic_verify", "slide_semantic_recheck"}:
            slide_num = int(work_unit.split(":")[1])
            if slide_num == 1:
                return json.dumps(
                    {
                        "slide_num": 1,
                        "global_section_id": 0,
                        "semantic_tier": "explicit",
                        "evidence_block_ids": [1, 2],
                        "evidence_quote": "Узлы Raft обмениваются сообщениями AppendEntries",
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "slide_num": 2,
                    "global_section_id": 1,
                    "semantic_tier": "explicit",
                    "evidence_block_ids": [3, 4],
                    "evidence_quote": "B-tree поддерживает сбалансированные листья",
                },
                ensure_ascii=False,
            )
        if stage == "slide_match_topics":
            return json.dumps({"0": [1, 2], "1": [3]}, ensure_ascii=False)
        if stage == "slide_match_sections":
            topic_idx = int(work_unit.split(":")[1])
            return json.dumps(
                {"0": [1], "1": [2]} if topic_idx == 0 else {"0": [1]},
                ensure_ascii=False,
            )
        if stage == "render":
            if work_unit == "section:0":
                return (
                    "В этом разделе рассматривается протокол консенсуса Raft и выборы лидера "
                    "через AppendEntries и RequestVote."
                )
            if work_unit == "section:1":
                return (
                    "Структура B-tree индексов обеспечивает сбалансированные листья и "
                    "быстрый поиск по диапазону."
                )
            return (
                "Алгоритм Дейкстры находит кратчайшие пути в графе с помощью приоритетной очереди."
            )
        raise AssertionError(f"Unexpected stage: {stage} ({work_unit})")


def _make_structurizer(llm: Any, *, mode: str) -> GeminiStructurizer:
    model = "google/gemini-2.5-flash"
    return GeminiStructurizer(
        gemini_client=llm,
        split_models=[model],
        subsplit_models=[model],
        render_models=[model],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=_PROMPTS_DIR,
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
        effort_slide_match="low",
        slide_match_models=[model],
        slide_match_legacy_pass1_models=[model],
        slide_match_legacy_pass2_models=[model],
        slide_catalog_models=[model],
        slide_verify_models=[model],
        document_alignment_mode=mode,
    )


@pytest.fixture
async def pg_minio_env():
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
        public_endpoint=None,
        access_key=access_key,
        secret_key=secret_key,
        bucket=bucket,
        region="us-east-1",
    )
    created_task_ids: list[str] = []
    yield repo, storage, created_task_ids
    for tid in created_task_ids:
        await storage.delete_prefix(f"tasks/{tid}/")
        await storage.delete_prefix(f"results/{tid}/")
        await repo.delete(tid)
    await engine.dispose()


async def _create_and_claim(
    repo: PostgresTaskRepository,
    *,
    source_kind: str = "audio",
    worker_id: str = "worker-pg-1",
) -> tuple[Task, TaskLease]:
    task = Task(task_id=uuid4().hex, source_kind=source_kind)
    await repo.create(task)
    claimed = await repo.try_claim(
        task.task_id,
        worker_id,
        timedelta(minutes=5),
        now=datetime.now(UTC),
    )
    assert claimed is not None and claimed.lease_expires_at is not None
    lease = TaskLease(
        task_id=claimed.task_id,
        owner_id=worker_id,
        lease_token=claimed.lease_token,
        lease_expires_at=claimed.lease_expires_at,
        attempt_count=claimed.attempt_count,
        deadline_at=claimed.deadline_at,
    )
    return claimed, lease


async def _reclaim(
    repo: PostgresTaskRepository,
    task_id: str,
    worker_id: str = "worker-pg-2",
) -> tuple[Task, TaskLease]:
    saved = await repo.get(task_id)
    assert saved is not None
    saved.status = TaskStatus.PENDING
    await repo.update(saved)
    claimed = await repo.try_claim(
        task_id,
        worker_id,
        timedelta(minutes=5),
        now=datetime.now(UTC),
    )
    assert claimed is not None and claimed.lease_expires_at is not None
    lease = TaskLease(
        task_id=claimed.task_id,
        owner_id=worker_id,
        lease_token=claimed.lease_token,
        lease_expires_at=claimed.lease_expires_at,
        attempt_count=claimed.attempt_count,
        deadline_at=claimed.deadline_at,
    )
    return claimed, lease


@pytest.mark.parametrize(
    ("deck_ext", "mode", "crash_point"),
    [
        (".pdf", "v2", ("render", "section:1")),
        (".pptx", "v2", ("render", "section:1")),
        (".pdf", "legacy", ("slide_match_sections", "topic:1")),
        (".pdf", "shadow", ("slide_match_sections", "topic:1")),
    ],
)
async def test_pg_minio_deck_resume_modes_export_usage_and_cleanup(
    pg_minio_env,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deck_ext: str,
    mode: str,
    crash_point: tuple[str, str],
) -> None:
    repo, storage, created_task_ids = pg_minio_env
    audio_path = tmp_path / "lecture.mp3"
    audio_path.write_bytes(b"fake-audio-for-pg-minio")
    deck_texts = [
        "Raft AppendEntries RequestVote выборы лидера",
        "B-tree сбалансированные листья поиск по диапазону",
        "",
    ]

    soffice_calls = 0
    if deck_ext == ".pdf":
        deck_path = _make_pdf(tmp_path / "deck.pdf", deck_texts)
    else:
        deck_path = tmp_path / "deck.pptx"
        deck_path.write_bytes(b"fake-pptx-bytes")

        async def _fake_soffice(pptx_path: Path, out_dir: Path) -> Path:
            nonlocal soffice_calls
            soffice_calls += 1
            return _make_pdf(out_dir / f"{pptx_path.stem}.pdf", deck_texts)

        monkeypatch.setattr(doc_provider_mod, "_run_soffice_convert", _fake_soffice)

    task, lease1 = await _create_and_claim(repo, source_kind="audio", worker_id="w1")
    created_task_ids.append(task.task_id)

    transcriber = _StubTranscriber()
    llm = _ScriptedPgDeckLlm(fail_on={crash_point: 1})
    svc = PipelineService(
        repository=repo,
        transcriber=transcriber,
        structurizer=_make_structurizer(llm, mode=mode),
        audio_cutter=_StubCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        storage=storage,
    )

    # Прогон 1: обрыв на заданной границе.
    with pytest.raises(RuntimeError, match="Injected PG\\+MinIO crash"):
        await svc.run(
            task,
            AudioSource(path=audio_path),
            work_dir=tmp_path / "work1",
            slide_provider=DocumentSlideProvider(slides_path=deck_path),
            lease=lease1,
        )

    assert transcriber.calls == 1
    if deck_ext == ".pptx":
        assert soffice_calls == 1

    mid_task = await repo.get(task.task_id)
    assert mid_task is not None
    mid_cp = parse_task_checkpoints(mid_task.checkpoints)
    assert mid_cp.deck_pages is not None
    assert mid_cp.deck_pages.page_count == 3

    calls_run1 = list(llm.calls)
    llm.calls.clear()

    # Прогон 2 в новом чистом work_dir (полная потеря локального диска).
    task2, lease2 = await _reclaim(repo, task.task_id, worker_id="w2")
    await svc.run(
        task2,
        AudioSource(path=audio_path),
        work_dir=tmp_path / "work2",
        slide_provider=DocumentSlideProvider(slides_path=deck_path),
        lease=lease2,
    )

    # Повторно не выполнялись ни транскрибация, ни рендер колоды, ни завершённые LLM-шаги.
    assert transcriber.calls == 1
    if deck_ext == ".pptx":
        assert soffice_calls == 1
    assert ("split_topics", "lecture") not in llm.calls
    assert ("subsplit", "topic:0") not in llm.calls
    if mode in {"v2", "shadow"}:
        assert ("slide_catalog", "slides:1,2") not in llm.calls
        assert ("slide_catalog", "slides:3") not in llm.calls
        assert ("slide_semantic_verify", "slide:1") not in llm.calls
        assert ("slide_semantic_verify", "slide:2") not in llm.calls
    if mode in {"legacy", "shadow"}:
        assert ("slide_match_topics", "lecture") not in llm.calls
        assert ("slide_match_sections", "topic:0") not in llm.calls

    # Финальное состояние в PG и объекты в MinIO.
    done_task = await repo.get(task.task_id)
    assert done_task is not None
    assert done_task.status == TaskStatus.DONE

    # Промежуточные чекпоинты очищаются sweeper'ом после подтверждённого DONE.
    sweeper = WorkDirSweeper(
        repository=repo,
        work_root=tmp_path / "sweeper_root",
        failed_retention=timedelta(hours=1),
        storage=storage,
    )
    await sweeper.sweep()
    cp_keys = await storage.list_keys(f"tasks/{task.task_id}/checkpoints/")
    assert cp_keys == []

    # Проверяем экспорт: конспект, отсутствие дублей маркеров, диагностика.
    result_prefix = done_task.result_path or f"results/{task.task_id}/"
    out_keys = await storage.list_keys(result_prefix)
    assert any(k.endswith("конспект.md") for k in out_keys)
    md_key = next(k for k in out_keys if k.endswith("конспект.md"))
    md_local = tmp_path / "downloaded_notes.md"
    await storage.download_file(md_key, md_local)
    md_text = md_local.read_text(encoding="utf-8")
    markers = _MARKER_RE.findall(md_text)
    assert len(markers) == len(set(markers)), f"Дубли маркеров слайдов: {markers}"

    if mode == "v2":
        # В v2 пустой слайд 3 (blank -> service_role) уходит в приложение, 1 и 2 в конспект.
        assert any("slide-01.png" in k for k in out_keys)
        assert any("slide-02.png" in k for k in out_keys)
        assert any("slide-03.png" in k for k in out_keys)
        diag_local = tmp_path / "work2" / "structurize" / "document-slide-alignment.json"
        assert diag_local.is_file()
        diag = json.loads(diag_local.read_text(encoding="utf-8"))
        reasons = {item["slide_num"]: item.get("status_reason") for item in diag["assignments"]}
        assert reasons[3] == "service_role"

    # Usage: число вызовов ровно равно уникальным успешным вызовам без удвоения.
    all_successful_calls = len([c for c in calls_run1 if c != crash_point]) + len(llm.calls)
    usage = done_task.usage or {}
    total_prompt = int((usage.get("total") or {}).get("gemini_prompt", 0))
    assert total_prompt > 0
    assert total_prompt <= all_successful_calls * 100


async def test_pg_minio_video_with_deck_no_slides_isolation_and_delete(
    pg_minio_env,
    tmp_path: Path,
) -> None:
    repo, storage, created_task_ids = pg_minio_env

    # 1. Видео с колодой (ADR-0001): в результате только страницы колоды,
    # video_slide_provider_factory не вызывается.
    video_path = tmp_path / "lecture.mp4"
    video_path.write_bytes(b"fake-mp4-video")
    deck_path = _make_pdf(
        tmp_path / "video_deck.pdf",
        [
            "Raft AppendEntries RequestVote выборы лидера",
            "B-tree сбалансированные листья поиск по диапазону",
        ],
    )
    video_frames_called = False

    def _forbid_video_frames(*args: Any, **kwargs: Any) -> Any:
        nonlocal video_frames_called
        video_frames_called = True
        raise AssertionError("video_slide_provider_factory не должен вызываться при наличии колоды")

    task_vid, lease_vid = await _create_and_claim(repo, source_kind="video", worker_id="w-vid")
    created_task_ids.append(task_vid.task_id)

    svc_vid = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_make_structurizer(_ScriptedPgDeckLlm(), mode="v2"),
        audio_cutter=_StubCutter(),
        video_cutter=_StubCutter(),
        ingestor=_StubIngestor(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_video,
        storage=storage,
    )
    await svc_vid.run(
        task_vid,
        VideoFileSource(path=video_path),
        work_dir=tmp_path / "work_vid",
        slide_provider=DocumentSlideProvider(slides_path=deck_path),
        video_slide_provider_factory=_forbid_video_frames,
        lease=lease_vid,
    )
    assert not video_frames_called
    done_vid = await repo.get(task_vid.task_id)
    assert done_vid is not None and done_vid.status == TaskStatus.DONE
    assert ((done_vid.usage or {}).get("total") or {}).get("slides_origin") == "document"

    # 2. Режим без слайдов (no_slides) как вторая независимая задача.
    audio_path = tmp_path / "noslides.mp3"
    audio_path.write_bytes(b"fake-audio-noslides")
    task_ns, lease_ns = await _create_and_claim(repo, source_kind="audio", worker_id="w-ns")
    created_task_ids.append(task_ns.task_id)

    svc_ns = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_make_structurizer(_ScriptedPgDeckLlm(), mode="v2"),
        audio_cutter=_StubCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        storage=storage,
    )
    await svc_ns.run(
        task_ns,
        AudioSource(path=audio_path),
        work_dir=tmp_path / "work_ns",
        slide_provider=None,
        lease=lease_ns,
    )
    done_ns = await repo.get(task_ns.task_id)
    assert done_ns is not None and done_ns.status == TaskStatus.DONE
    ns_result_prefix = done_ns.result_path or f"results/{task_ns.task_id}/"
    ns_out = await storage.list_keys(ns_result_prefix)
    assert not any("/slides/" in k or k.endswith(".png") for k in ns_out)

    # 3. Изоляция и DELETE: удаление task_vid удаляет все его объекты, не затрагивая task_ns.
    delete_uc = DeleteTaskUseCase(repository=repo, storage=storage)
    await delete_uc.execute(task_vid.task_id)
    assert await repo.get(task_vid.task_id) is None
    assert await storage.list_keys(f"tasks/{task_vid.task_id}/") == []
    assert await storage.list_keys(done_vid.result_path or f"results/{task_vid.task_id}/") == []
    assert await repo.get(task_ns.task_id) is not None
    assert len(await storage.list_keys(ns_result_prefix)) > 0
