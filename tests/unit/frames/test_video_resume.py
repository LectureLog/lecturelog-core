"""Unit-тесты возобновления видеорежима: чекпоинты, отпечатки, деградация, пары и fencing."""

from __future__ import annotations

import inspect
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.use_cases.delete_task import DeleteTaskUseCase
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.exceptions import TaskOwnershipLost
from lecturelog.domain.media_source import VideoFileSource
from lecturelog.domain.models import Section, Task, TaskLease, Topic
from lecturelog.domain.ports import ExportResult, Storage
from lecturelog.infrastructure.frames.binding import bind_frames_to_sections
from lecturelog.infrastructure.frames.checkpoints import (
    STAGE_FRAMES_CLASSIFY,
    STAGE_FRAMES_QC,
    VideoFrameCheckpointStore,
)
from lecturelog.infrastructure.frames.placement import MARKER_TEMPLATE, place_slides_in_sections
from lecturelog.infrastructure.frames.provider import VideoFrameProvider
from lecturelog.infrastructure.frames.types import FramesTuning
from lecturelog.infrastructure.persistence.orm import Base
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from tests.support.synthetic_video import (
    board_frames,
    slides_frames,
    speaker_frames,
    typing_frames,
    write_video,
)

PROMPTS_DIR = Path("prompts")

SRT_MIXED = """1
00:00:00,000 --> 00:00:35,000
вступление и план

2
00:00:35,000 --> 00:02:05,000
разбираем слайды по архитектуре

3
00:02:05,000 --> 00:03:35,000
рисуем схему на доске
"""


class _MemoryStorage(Storage):
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    async def upload_file(self, local_path: Path, key: str) -> None:
        self.objects[key] = local_path.read_bytes()

    async def download_file(self, key: str, local_path: Path) -> None:
        if key not in self.objects:
            raise FileNotFoundError(key)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(self.objects[key])

    async def presigned_put(self, key: str, expires_in: int | None = None) -> str | None:
        return None

    async def presigned_get(
        self,
        key: str,
        expires_in: int | None = None,
        download_filename: str | None = None,
        content_type: str | None = None,
    ) -> str | None:
        return None

    async def delete_prefix(self, prefix: str) -> None:
        for k in [k for k in self.objects if k.startswith(prefix)]:
            del self.objects[k]

    async def list_keys(self, prefix: str) -> list[str]:
        return sorted(k for k in self.objects if k.startswith(prefix))


class _ScriptedFramesLlm:
    """Управляемый VLM для классификации и QC с подсчётом вызовов и инъекцией сбоев."""

    def __init__(
        self,
        *,
        fail_classify_calls: set[int] | None = None,
        fail_qc_calls: set[int] | None = None,
        cancel_after_classify_call: int | None = None,
        cancel_after_qc_call: int | None = None,
        classify_error: Exception | None = None,
        qc_error: Exception | None = None,
    ) -> None:
        self.classify_calls: list[int] = []
        self.qc_calls: list[list[str]] = []
        self._fail_classify = set(fail_classify_calls or ())
        self._fail_qc = set(fail_qc_calls or ())
        self._cancel_after_classify = cancel_after_classify_call
        self._cancel_after_qc = cancel_after_qc_call
        self._classify_error = classify_error or RuntimeError("classify failed")
        self._qc_error = qc_error or RuntimeError("qc failed")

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
            call_num = len(self.classify_calls) + 1
            self.classify_calls.append(n)
            if call_num in self._fail_classify:
                raise self._classify_error
            if on_usage is not None:
                res = on_usage({"model": models[0], "prompt": 100 * n, "output": 10 * n})
                if inspect.isawaitable(res):
                    await res
            # Возвращаем нейтральные вердикты без принудительного перебития,
            # сохраняя разнообразие режимов на синтетике (или передаём пустой список
            # для проверки применения).
            results = [
                {"idx": i + 1, "type": "slides", "content_bbox": None, "board_kind": "none"}
                for i in range(n)
            ]
            if self._cancel_after_classify == call_num:
                raise RuntimeError("injected crash on classify")
            return json.dumps({"results": results})

        call_num = len(self.qc_calls) + 1
        lines = [line for line in prompt.splitlines() if "ts=" in line]
        self.qc_calls.append(lines)
        if call_num in self._fail_qc:
            raise self._qc_error
        if on_usage is not None:
            res = on_usage({"model": models[0], "prompt": 80 * n, "output": 20 * n})
            if inspect.isawaitable(res):
                await res
        results = [
            {
                "idx": i + 1,
                "keep": True,
                "caption": f"Подпись {call_num}-{i + 1}",
                "dup_group": None,
            }
            for i in range(n)
        ]
        if self._cancel_after_qc == call_num:
            raise RuntimeError("injected crash on qc")
        return json.dumps({"results": results})


@pytest.fixture
async def sqlite_repo(tmp_path: Path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'cp.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    repo = PostgresTaskRepository(factory)
    yield repo
    await engine.dispose()


def _build_mixed_video(tmp_path: Path) -> tuple[Path, Path]:
    frames = (
        speaker_frames(total_secs=35, seed=7)
        + slides_frames(n_slides=3, secs_per_slide=30, seed=1)
        + board_frames(write_secs=40, erase_at=50, total_secs=90, seed=3, with_teacher=False)
    )
    video = write_video(frames, tmp_path / "mixed.mp4", fps=1)
    srt = tmp_path / "mixed.srt"
    srt.write_text(SRT_MIXED, encoding="utf-8")
    return video, srt


def _build_code_pair_video(tmp_path: Path) -> tuple[Path, Path]:
    # 30 сек live-coding на 4 fps: печать в 2..12с -> тишина 12..17с -> переключение окна
    # на 18с (инверсия контента по образцу test_coding_policy.py ->
    # полноэкранный дифф >= switch_area_min).
    frames = typing_frames(total_secs=30, fps=4, burst_ranges=[(2, 12)], seed=5)
    for idx in range(18 * 4, len(frames)):
        frames[idx] = 255 - frames[idx]
    video = write_video(frames, tmp_path / "coding.mp4", fps=4)
    srt = tmp_path / "coding.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:30,000\nпишем код и запустим программу\n",
        encoding="utf-8",
    )
    return video, srt


async def test_video_resume_reuses_classify_and_qc_batches_without_duplicate_usage(
    sqlite_repo: PostgresTaskRepository, tmp_path: Path
):
    video, srt = _build_mixed_video(tmp_path)
    storage = _MemoryStorage()
    tid = "a" * 32
    await sqlite_repo.create(Task(task_id=tid, source_kind="video_file", status=TaskStatus.PENDING))
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    claimed = await sqlite_repo.try_claim(tid, "w1", timedelta(minutes=5), now=now)
    assert claimed is not None
    lease = TaskLease(
        task_id=tid,
        owner_id="w1",
        lease_token=claimed.lease_token,
        lease_expires_at=claimed.lease_expires_at,
    )

    tuning = FramesTuning(vlm_batch=2)
    usage_events: list[dict] = []

    def _make_store(work_dir: Path) -> VideoFrameCheckpointStore:
        return VideoFrameCheckpointStore(
            task_id=tid,
            repository=sqlite_repo,
            storage=storage,
            work_dir=work_dir,
            lease=lease,
            clock=lambda: now,
        )

    # Прогон 1: classify батч 1 успешен (сохранён), батч 2 падает -> локальный резерв B.
    llm1 = _ScriptedFramesLlm(fail_classify_calls={2}, fail_qc_calls={2})
    work1 = tmp_path / "run1"
    provider1 = VideoFrameProvider(
        video_path=video,
        srt_path=srt,
        llm=llm1,
        models=["google/gemini-3.5-flash-lite", "google/gemini-3.6-flash"],
        effort="low",
        classify_models=["google/gemini-3.6-flash", "google/gemini-3.8-flash"],
        classify_effort="high",
        tuning=tuning,
        prompts_dir=PROMPTS_DIR,
        checkpoint_store=_make_store(work1),
    )
    items1 = await provider1.get_slides(work1 / "frames", on_usage=usage_events.append)
    assert items1, "при деградации classify/QC полезные кадры должны сохраняться"
    assert len(llm1.classify_calls) == 2  # батч 1 ок, батч 2 упал
    # QC батч 1 прошёл (с подписями), батч 2 упал -> оставшиеся кадры без подписей
    assert len(llm1.qc_calls) >= 1
    if len(items1) > 2:
        assert all(i.caption is not None for i in items1[:2])
        assert all(i.caption is None for i in items1[2:])

    # Уничтожаем локальный work_dir — имитируем рестарт со свежим диском.
    shutil.rmtree(work1)

    # Прогон 2: LLM полностью доступен.
    # Classify батч 1 НЕ должен вызываться повторно (только оставшиеся батчи)!
    llm2 = _ScriptedFramesLlm()
    work2 = tmp_path / "run2"
    provider2 = VideoFrameProvider(
        video_path=video,
        srt_path=srt,
        llm=llm2,
        models=["google/gemini-3.5-flash-lite", "google/gemini-3.6-flash"],
        effort="low",
        classify_models=["google/gemini-3.6-flash", "google/gemini-3.8-flash"],
        classify_effort="high",
        tuning=tuning,
        prompts_dir=PROMPTS_DIR,
        checkpoint_store=_make_store(work2),
    )
    usage_run2: list[dict] = []
    items2 = await provider2.get_slides(work2 / "frames", on_usage=usage_run2.append)
    assert items2
    # Батч 0 классификации взят из контрольной точки -> вызовов классификации меньше всего батчей
    classify_cps = await sqlite_repo.list_checkpoints(tid, STAGE_FRAMES_CLASSIFY)
    assert len(classify_cps) >= 2
    assert len(llm2.classify_calls) == len(classify_cps) - 1
    assert all(i.caption is not None for i in items2)

    # Уничтожаем локальный work_dir снова и делаем полный повторный прогон.
    shutil.rmtree(work2)

    # Прогон 3: перестановка равноценных резервных моделей НЕ сбрасывает контрольные точки!
    llm3 = _ScriptedFramesLlm()
    work3 = tmp_path / "run3"
    usage_run3: list[dict] = []
    provider3 = VideoFrameProvider(
        video_path=video,
        srt_path=srt,
        llm=llm3,
        models=["google/gemini-3.6-flash", "google/gemini-3.5-flash-lite"],
        effort="low",
        classify_models=["google/gemini-3.8-flash", "google/gemini-3.6-flash"],
        classify_effort="high",
        tuning=tuning,
        prompts_dir=PROMPTS_DIR,
        checkpoint_store=_make_store(work3),
    )
    items3 = await provider3.get_slides(work3 / "frames", on_usage=usage_run3.append)
    assert llm3.classify_calls == []
    assert llm3.qc_calls == []
    assert usage_run3 == []
    assert [(i.timestamp, i.caption, i.path.name) for i in items3] == [
        (i.timestamp, i.caption, i.path.name) for i in items2
    ]
    assert all(i.path.is_file() for i in items3)


async def test_corrupting_one_qc_batch_only_recomputes_that_batch(
    sqlite_repo: PostgresTaskRepository, tmp_path: Path
):
    video, srt = _build_mixed_video(tmp_path)
    storage = _MemoryStorage()
    tid = "b" * 32
    await sqlite_repo.create(Task(task_id=tid, source_kind="video_file", status=TaskStatus.PENDING))
    tuning = FramesTuning(vlm_batch=1)

    def _make_store(work_dir: Path) -> VideoFrameCheckpointStore:
        return VideoFrameCheckpointStore(
            task_id=tid,
            repository=sqlite_repo,
            storage=storage,
            work_dir=work_dir,
        )

    llm1 = _ScriptedFramesLlm()
    work1 = tmp_path / "c1"
    p1 = VideoFrameProvider(
        video_path=video,
        srt_path=srt,
        llm=llm1,
        models=["m-qc"],
        effort="low",
        classify_models=["m-cls"],
        classify_effort="high",
        tuning=tuning,
        prompts_dir=PROMPTS_DIR,
        checkpoint_store=_make_store(work1),
    )
    items1 = await p1.get_slides(work1 / "frames")
    assert len(items1) >= 2

    qc_cps = await sqlite_repo.list_checkpoints(tid, STAGE_FRAMES_QC)
    assert len(qc_cps) >= 2

    # Повреждаем артефакт ровно одной QC-группы (второй).
    victim = qc_cps[1]
    storage.objects[victim.artifact_key] = b"{corrupted-json"
    shutil.rmtree(work1)

    llm2 = _ScriptedFramesLlm()
    work2 = tmp_path / "c2"
    p2 = VideoFrameProvider(
        video_path=video,
        srt_path=srt,
        llm=llm2,
        models=["m-qc"],
        effort="low",
        classify_models=["m-cls"],
        classify_effort="high",
        tuning=tuning,
        prompts_dir=PROMPTS_DIR,
        checkpoint_store=_make_store(work2),
    )
    items2 = await p2.get_slides(work2 / "frames")
    assert llm2.classify_calls == []
    assert len(llm2.qc_calls) == 1  # пересчитана ТОЛЬКО повреждённая QC-группа
    assert len(items2) == len(items1)

    # Изменяем реплику SRT для последнего временного диапазона -> пересчитываются только
    # затронутые QC-группы, классификация и ранние QC-группы не тронуты.
    srt_changed = tmp_path / "mixed_changed.srt"
    srt_changed.write_text(
        SRT_MIXED.replace("рисуем схему на доске", "пишем новую формулу на доске"),
        encoding="utf-8",
    )
    shutil.rmtree(work2)
    llm3 = _ScriptedFramesLlm()
    work3 = tmp_path / "c3"
    p3 = VideoFrameProvider(
        video_path=video,
        srt_path=srt_changed,
        llm=llm3,
        models=["m-qc"],
        effort="low",
        classify_models=["m-cls"],
        classify_effort="high",
        tuning=tuning,
        prompts_dir=PROMPTS_DIR,
        checkpoint_store=_make_store(work3),
    )
    await p3.get_slides(work3 / "frames")
    assert llm3.classify_calls == []
    assert 0 < len(llm3.qc_calls) < len(qc_cps)


async def test_code_output_pairs_preserved_across_resume_without_duplicate_markers(
    sqlite_repo: PostgresTaskRepository, tmp_path: Path
):
    video, srt = _build_code_pair_video(tmp_path)
    storage = _MemoryStorage()
    tid = "c" * 32
    await sqlite_repo.create(Task(task_id=tid, source_kind="video_file", status=TaskStatus.PENDING))

    class _CodeClassifyLlm(_ScriptedFramesLlm):
        async def call(self, prompt, models, images=None, **kwargs):
            if "Кадры:" not in prompt:
                n = len(images or [])
                self.classify_calls.append(n)
                return json.dumps(
                    {
                        "results": [
                            {
                                "idx": i + 1,
                                "type": "code",
                                "content_bbox": None,
                                "board_kind": "none",
                            }
                            for i in range(n)
                        ]
                    }
                )
            return await super().call(prompt, models, images=images, **kwargs)

    tuning = FramesTuning(vlm_batch=1)
    llm1 = _CodeClassifyLlm()
    work1 = tmp_path / "code1"
    p1 = VideoFrameProvider(
        video_path=video,
        srt_path=srt,
        llm=llm1,
        models=["m-qc"],
        effort="low",
        classify_models=["m-cls"],
        classify_effort="high",
        tuning=tuning,
        prompts_dir=PROMPTS_DIR,
        checkpoint_store=VideoFrameCheckpointStore(
            task_id=tid, repository=sqlite_repo, storage=storage, work_dir=work1
        ),
    )
    items1 = await p1.get_slides(work1 / "frames")
    assert len(items1) >= 2, "ожидалась пара кадров «код + вывод»"
    assert all(i.path.suffix == ".png" for i in items1)
    assert [i.timestamp for i in items1] == sorted(i.timestamp for i in items1)

    shutil.rmtree(work1)

    llm2 = _CodeClassifyLlm()
    work2 = tmp_path / "code2"
    p2 = VideoFrameProvider(
        video_path=video,
        srt_path=srt,
        llm=llm2,
        models=["m-qc"],
        effort="low",
        classify_models=["m-cls"],
        classify_effort="high",
        tuning=tuning,
        prompts_dir=PROMPTS_DIR,
        checkpoint_store=VideoFrameCheckpointStore(
            task_id=tid, repository=sqlite_repo, storage=storage, work_dir=work2
        ),
    )
    items2 = await p2.get_slides(work2 / "frames")
    assert llm2.classify_calls == []
    assert llm2.qc_calls == []
    assert [(i.timestamp, i.caption, i.path.name) for i in items2] == [
        (i.timestamp, i.caption, i.path.name) for i in items1
    ]

    # Привязка и расстановка маркеров без дублей
    topics = [
        Topic(
            title="Live coding",
            start="0:00",
            end="0:30",
            sections=[
                Section(
                    title="Пишем и запускаем",
                    start="0:00",
                    end="0:30",
                    content="Первый абзац кода.\n\nВторой абзац с запуском и выводом.",
                )
            ],
        )
    ]
    bind_frames_to_sections(items2, topics)
    place_slides_in_sections(items2, topics)
    sec = topics[0].sections[0]
    assert sec.slide_indices == list(range(1, len(items2) + 1))
    for n in sec.slide_indices:
        assert sec.content.count(MARKER_TEMPLATE.format(n=n)) == 1


async def test_stale_lease_cannot_save_checkpoint_and_delete_is_isolated(
    sqlite_repo: PostgresTaskRepository, tmp_path: Path
):
    video, srt = _build_mixed_video(tmp_path)
    storage = _MemoryStorage()
    tid_a = "d" * 32
    tid_b = "e" * 32
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    await sqlite_repo.create(
        Task(
            task_id=tid_a,
            source_kind="video_file",
            status=TaskStatus.PENDING,
            input_manifest={"video_key": f"inputs/{tid_a}/video.mp4"},
        )
    )
    await sqlite_repo.create(
        Task(
            task_id=tid_b,
            source_kind="video_file",
            status=TaskStatus.PENDING,
            input_manifest={"video_key": f"inputs/{tid_b}/video.mp4"},
        )
    )
    claimed_a = await sqlite_repo.try_claim(tid_a, "w-old", timedelta(seconds=30), now=now)
    claimed_b = await sqlite_repo.try_claim(tid_b, "w-b", timedelta(minutes=5), now=now)
    assert claimed_a is not None and claimed_b is not None

    # Задача B успешно сохраняет контрольные точки
    store_b = VideoFrameCheckpointStore(
        task_id=tid_b,
        repository=sqlite_repo,
        storage=storage,
        work_dir=tmp_path / "wb",
        lease=TaskLease(
            task_id=tid_b,
            owner_id="w-b",
            lease_token=claimed_b.lease_token,
            lease_expires_at=claimed_b.lease_expires_at,
        ),
        clock=lambda: now,
    )
    await store_b.save_classify_batch(
        "batch:0:1", "fp-b", {1: {"idx": 1, "type": "slides"}}, model="m", effort="high"
    )

    # Аренда задачи A истекает и перехватывается новым владельцем
    later = now + timedelta(seconds=60)
    claimed_a2 = await sqlite_repo.try_claim(tid_a, "w-new", timedelta(minutes=5), now=later)
    assert claimed_a2 is not None and claimed_a2.lease_token > claimed_a.lease_token

    stale_lease = TaskLease(
        task_id=tid_a,
        owner_id="w-old",
        lease_token=claimed_a.lease_token,
        lease_expires_at=claimed_a.lease_expires_at,
    )
    stale_provider = VideoFrameProvider(
        video_path=video,
        srt_path=srt,
        llm=_ScriptedFramesLlm(),
        models=["m"],
        effort="low",
        tuning=FramesTuning(vlm_batch=2),
        prompts_dir=PROMPTS_DIR,
        checkpoint_store=VideoFrameCheckpointStore(
            task_id=tid_a,
            repository=sqlite_repo,
            storage=storage,
            work_dir=tmp_path / "wa_stale",
            lease=stale_lease,
            clock=lambda: later,
        ),
    )

    # TaskOwnershipLost НЕ должен глушиться ни VideoFrameProvider, ни PipelineService!
    with pytest.raises(TaskOwnershipLost):
        await stale_provider.get_slides(tmp_path / "wa_stale" / "frames")

    class _DummyIngestor:
        async def ingest(self, source, output_dir: Path) -> Path:
            return video

        async def extract_audio(self, video_path: Path, output_dir: Path) -> Path:
            output_dir.mkdir(parents=True, exist_ok=True)
            a = output_dir / "a.wav"
            a.write_bytes(b"wav")
            return a

    class _DummyTranscriber:
        async def transcribe(self, audio_path, output_dir, on_progress=None, on_usage=None):
            return srt

    class _DummyStructurizer:
        async def structurize(self, srt_path, slide_images, output_dir, **kwargs):
            return []

    class _DummyCutter:
        async def cut(self, source_path, sections, output_dir):
            return []

    class _DummyExporter:
        async def export(self, topics, media_fragments, slide_images, output_dir, media_kind):
            out = output_dir / "output"
            out.mkdir(parents=True, exist_ok=True)
            return ExportResult(output_root=out, media_targets=[], slide_targets={})

    svc = PipelineService(
        repository=sqlite_repo,
        transcriber=_DummyTranscriber(),
        structurizer=_DummyStructurizer(),
        audio_cutter=_DummyCutter(),
        video_cutter=_DummyCutter(),
        ingestor=_DummyIngestor(),
        exporter=_DummyExporter(),
        progress_plan_factory=ProgressPlan.for_video,
        storage=storage,
        clock=lambda: later,
    )
    with pytest.raises(TaskOwnershipLost):
        await svc.run(
            task=claimed_a,
            source=VideoFileSource(path=video),
            slide_provider=None,
            work_dir=tmp_path / "svc_stale",
            video_slide_provider_factory=lambda v, s: VideoFrameProvider(
                video_path=v,
                srt_path=s,
                llm=_ScriptedFramesLlm(),
                models=["m"],
                effort="low",
                tuning=FramesTuning(vlm_batch=2),
                prompts_dir=PROMPTS_DIR,
            ),
            lease=stale_lease,
        )

    # Новый владелец задачи A сохраняет контрольную точку, затем DELETE удаляет только задачу A.
    store_a_new = VideoFrameCheckpointStore(
        task_id=tid_a,
        repository=sqlite_repo,
        storage=storage,
        work_dir=tmp_path / "wa_new",
        lease=TaskLease(
            task_id=tid_a,
            owner_id="w-new",
            lease_token=claimed_a2.lease_token,
            lease_expires_at=claimed_a2.lease_expires_at,
        ),
        clock=lambda: later,
    )
    await store_a_new.save_classify_batch(
        "batch:0:1", "fp-a", {1: {"idx": 1, "type": "slides"}}, model="m", effort="high"
    )
    assert await sqlite_repo.list_checkpoints(tid_a) != []
    assert await storage.list_keys(f"tasks/{tid_a}/") != []

    await DeleteTaskUseCase(repository=sqlite_repo, storage=storage, work_dir=tmp_path).execute(
        tid_a
    )
    assert await sqlite_repo.list_checkpoints(tid_a) == []
    assert await storage.list_keys(f"tasks/{tid_a}/") == []
    # Задача B полностью не затронута!
    assert len(await sqlite_repo.list_checkpoints(tid_b)) == 1
    assert await storage.list_keys(f"tasks/{tid_b}/") != []


@pytest.mark.asyncio
async def test_frame_checkpoint_policy_invalidation_and_transient_storage_error(
    sqlite_repo: PostgresTaskRepository, tmp_path: Path
):
    from lecturelog.infrastructure.frames.checkpoints import (
        classify_batch_fingerprint,
        qc_batch_fingerprint,
    )

    fp_cls_a = classify_batch_fingerprint(
        video_sha256="vid",
        tuning_fp="tun",
        prompt_fp="prm",
        start=0,
        end=1,
        total_regimes=2,
        regime_entries=[{"kind": "slides"}],
        allowed_models=["google/gemini-3.6-flash"],
        effort="high",
    )
    fp_cls_b = classify_batch_fingerprint(
        video_sha256="vid",
        tuning_fp="tun",
        prompt_fp="prm",
        start=0,
        end=1,
        total_regimes=2,
        regime_entries=[{"kind": "slides"}],
        allowed_models=["google/gemini-3.8-flash"],
        effort="high",
    )
    fp_cls_c = classify_batch_fingerprint(
        video_sha256="vid",
        tuning_fp="tun",
        prompt_fp="prm",
        start=0,
        end=1,
        total_regimes=2,
        regime_entries=[{"kind": "slides"}],
        allowed_models=["google/gemini-3.6-flash"],
        effort="low",
    )
    assert fp_cls_a != fp_cls_b
    assert fp_cls_a != fp_cls_c

    fp_qc_a = qc_batch_fingerprint(
        video_sha256="vid",
        tuning_fp="tun",
        prompt_fp="prm",
        start=0,
        end=1,
        frame_entries=[{"filename": "f1.jpg"}],
        allowed_models=["google/gemini-3.6-flash"],
        effort="medium",
    )
    fp_qc_b = qc_batch_fingerprint(
        video_sha256="vid",
        tuning_fp="tun",
        prompt_fp="prm",
        start=0,
        end=1,
        frame_entries=[{"filename": "f1.jpg"}],
        allowed_models=["google/gemini-3.5-flash-lite"],
        effort="medium",
    )
    assert fp_qc_a != fp_qc_b

    tid = "e" * 32
    await sqlite_repo.create(Task(task_id=tid, source_kind="video_file", status=TaskStatus.PENDING))
    now = datetime(2026, 12, 15, 14, 0, tzinfo=UTC)
    claimed = await sqlite_repo.try_claim(tid, "w-cp", timedelta(minutes=5), now=now)
    assert claimed is not None
    lease = TaskLease(
        task_id=tid,
        owner_id="w-cp",
        lease_token=claimed.lease_token,
        lease_expires_at=claimed.lease_expires_at,
    )

    class _FlakyDownloadStorage(_MemoryStorage):
        def __init__(self) -> None:
            super().__init__()
            self.fail_mode: str | None = None

        async def download_file(self, key: str, dest: Path) -> None:
            if self.fail_mode == "503":
                raise RuntimeError("503 Service Unavailable")
            if self.fail_mode == "404":
                raise FileNotFoundError(f"NoSuchKey: {key}")
            await super().download_file(key, dest)

    storage = _FlakyDownloadStorage()
    store = VideoFrameCheckpointStore(
        task_id=tid,
        repository=sqlite_repo,
        storage=storage,
        work_dir=tmp_path / "wcp",
        lease=lease,
        clock=lambda: now,
    )
    await store.save_classify_batch(
        "batch:0:1",
        fp_cls_a,
        {1: {"idx": 1, "type": "slides"}},
        model="google/gemini-3.6-flash",
        effort="high",
    )
    # Совместимая политика — чекпоинт загружается.
    loaded_ok = await store.load_classify_batch(
        "batch:0:1",
        fp_cls_a,
        allowed_models=["google/gemini-3.6-flash", "google/gemini-3.8-flash"],
        expected_effort="high",
    )
    assert loaded_ok == {1: {"idx": 1, "type": "slides"}}

    # Несовместимая модель или effort — промах (без повторного использования чужого профиля).
    assert (
        await store.load_classify_batch(
            "batch:0:1",
            fp_cls_a,
            allowed_models=["google/gemini-3.8-flash"],
            expected_effort="high",
        )
        is None
    )
    assert (
        await store.load_classify_batch(
            "batch:0:1",
            fp_cls_a,
            allowed_models=["google/gemini-3.6-flash"],
            expected_effort="low",
        )
        is None
    )

    # 404 / NotFound возвращает None (разрешая пересборку).
    storage.fail_mode = "404"
    assert (
        await store.load_classify_batch(
            "batch:0:1",
            fp_cls_a,
            allowed_models=["google/gemini-3.6-flash"],
            expected_effort="high",
        )
        is None
    )

    # Транзиентная ошибка 503 пробрасывается наверх (не скрывается как промах).
    storage.fail_mode = "503"
    with pytest.raises(RuntimeError, match="503 Service Unavailable"):
        await store.load_classify_batch(
            "batch:0:1",
            fp_cls_a,
            allowed_models=["google/gemini-3.6-flash"],
            expected_effort="high",
        )
