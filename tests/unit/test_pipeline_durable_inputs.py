from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from lecturelog.application.durable_inputs import TaskInputStore
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.domain.enums import ErrorCode, TaskStatus
from lecturelog.domain.exceptions import InputIntegrityError
from lecturelog.domain.media_source import (
    AudioSource,
    S3ObjectSource,
    VideoFileSource,
    VideoUrlSource,
)
from lecturelog.domain.models import Section, Task, Topic
from lecturelog.domain.ports import ExportResult
from tests.support.fake_storage import FakeStorage


class InMemoryRepo:
    def __init__(self):
        self.tasks: dict[str, Task] = {}

    async def create(self, task: Task) -> None:
        self.tasks[task.task_id] = task

    async def get(self, tid: str) -> Task | None:
        return self.tasks.get(tid)

    async def update(self, task: Task) -> None:
        self.tasks[task.task_id] = task

    async def mark_stale_as_interrupted(self) -> int:
        return 0

    async def delete(self, tid: str) -> None:
        self.tasks.pop(tid, None)


class FakeUpload:
    def __init__(self, filename: str, payload: bytes):
        self.filename = filename
        self._payload = payload
        self._done = False

    async def read(self, size: int = -1) -> bytes:
        if self._done:
            return b""
        self._done = True
        return self._payload


class RecordingIngestor:
    def __init__(self, payload: bytes = b"captured-video-bytes"):
        self.payload = payload
        self.url_downloads = 0
        self.file_ingests = 0

    async def ingest(self, source, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / "video.mp4"
        if isinstance(source, VideoUrlSource):
            self.url_downloads += 1
            target.write_bytes(self.payload)
            return target
        if isinstance(source, VideoFileSource):
            self.file_ingests += 1
            shutil.copy2(source.path, target)
            return target
        raise AssertionError(f"unexpected source: {source}")

    async def extract_audio(self, video_path: Path, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / "audio.mp3"
        out.write_bytes(b"extracted-audio")
        return out


class FailOnceTranscriber:
    def __init__(
        self, *, fail_first: bool, srt_text: str = "1\n00:00:00,000 --> 00:00:01,000\nhi\n"
    ):
        self.fail_first = fail_first
        self.calls = 0
        self.srt_text = srt_text

    async def transcribe(self, audio_path: Path, output_dir: Path, on_progress=None, on_usage=None):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise RuntimeError("transient stt crash after ingest")
        output_dir.mkdir(parents=True, exist_ok=True)
        srt = output_dir / "transcript.srt"
        srt.write_text(self.srt_text, encoding="utf-8")
        return srt


class FakeStructurizer:
    def __init__(self):
        self.calls = 0

    async def structurize(
        self, srt_path, slide_images, output_dir, on_progress=None, on_usage=None
    ):
        self.calls += 1
        sec = Section(title="S1", start="0:00", end="1:00", content="text", slide_indices=[])
        return [Topic(title="T1", start="0:00", end="1:00", sections=[sec], slide_indices=[])]


class FakeCutter:
    async def cut(self, source_path: Path, sections, output_dir: Path) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        frag = output_dir / "frag_0.mp4"
        frag.write_bytes(b"frag")
        return [frag]


class FakeExporter:
    async def export(
        self, topics, media_fragments, slide_images, output_dir: Path, media_kind: str
    ):
        output_root = output_dir / "output"
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "конспект.md").write_text("# ok", encoding="utf-8")
        return ExportResult(output_root=output_root, media_targets=[], slide_targets={})


@pytest.mark.asyncio
async def test_video_url_captured_before_generation_and_recovered_without_redownload(tmp_path):
    repo = InMemoryRepo()
    storage = FakeStorage()
    store = TaskInputStore(storage)
    tid = "a" * 32
    url = "https://cdn.example.com/lecture.mp4?token=secret-token"

    intake = await store.persist_intake(task_id=tid, work_dir=tmp_path, video_url=url)
    task = Task(
        task_id=tid,
        source_kind="video_url",
        input_manifest=intake.manifest.model_dump(mode="json"),
    )
    await repo.create(task)

    ingestor = RecordingIngestor(payload=b"fixed-video-recording")
    transcriber = FailOnceTranscriber(fail_first=True)
    structurizer = FakeStructurizer()
    service = PipelineService(
        repository=repo,
        transcriber=transcriber,
        structurizer=structurizer,
        audio_cutter=FakeCutter(),
        video_cutter=FakeCutter(),
        ingestor=ingestor,
        exporter=FakeExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        storage=storage,
    )

    # Первый запуск: видео скачано и зафиксировано в хранилище, затем падает на STT до LLM.
    with pytest.raises(RuntimeError, match="transient stt crash"):
        await service.run(
            task=task,
            source=intake.source,
            slide_provider=None,
            work_dir=intake.work_dir,
        )

    assert ingestor.url_downloads == 1
    assert structurizer.calls == 0
    saved = await repo.get(tid)
    assert saved is not None
    assert saved.input_manifest["media_artifact"] is not None
    captured_key = saved.input_manifest["media_artifact"]["key"]
    assert storage.objects[captured_key] == b"fixed-video-recording"

    # Полностью теряем локальный work_dir задачи и восстанавливаем входы.
    shutil.rmtree(tmp_path / tid)
    restored = await store.restore_inputs(saved, work_dir=tmp_path)
    assert isinstance(restored.source, VideoFileSource)
    assert restored.source.path.read_bytes() == b"fixed-video-recording"

    # Повторный запуск завершает пайплайн БЕЗ повторного скачивания по URL.
    await service.run(
        task=saved,
        source=restored.source,
        slide_provider=restored.slide_provider,
        work_dir=restored.work_dir,
    )
    assert ingestor.url_downloads == 1
    assert ingestor.file_ingests == 1
    assert structurizer.calls == 1
    assert (await repo.get(tid)).status == TaskStatus.DONE


@pytest.mark.asyncio
async def test_video_url_pipeline_reuses_captured_media_even_if_called_with_url_source(tmp_path):
    repo = InMemoryRepo()
    storage = FakeStorage()
    store = TaskInputStore(storage)
    tid = "b" * 32
    url = "https://cdn.example.com/lecture.mp4?sig=abc"

    intake = await store.persist_intake(task_id=tid, work_dir=tmp_path, video_url=url)
    task = Task(
        task_id=tid,
        source_kind="video_url",
        input_manifest=intake.manifest.model_dump(mode="json"),
    )
    # Эмулируем уже зафиксированное видео в MinIO.
    video_file = tmp_path / "seed.mp4"
    video_file.write_bytes(b"already-captured")
    await store.capture_video_url_media(task, video_file)
    await repo.create(task)
    shutil.rmtree(tmp_path / tid)

    ingestor = RecordingIngestor(payload=b"would-be-different-download")
    service = PipelineService(
        repository=repo,
        transcriber=FailOnceTranscriber(fail_first=False),
        structurizer=FakeStructurizer(),
        audio_cutter=FakeCutter(),
        video_cutter=FakeCutter(),
        ingestor=ingestor,
        exporter=FakeExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        storage=storage,
    )
    await service.run(
        task=task,
        source=VideoUrlSource(url=url),
        slide_provider=None,
        work_dir=tmp_path / tid,
    )
    assert ingestor.url_downloads == 0
    assert (await repo.get(tid)).status == TaskStatus.DONE


@pytest.mark.asyncio
async def test_pipeline_rejects_tampered_local_media_and_deck_checksums(tmp_path):
    repo = InMemoryRepo()
    storage = FakeStorage()
    store = TaskInputStore(storage)
    tid = "c" * 32

    intake = await store.persist_intake(
        task_id=tid,
        work_dir=tmp_path,
        audio=FakeUpload("a.mp3", b"orig-audio"),
        slides=FakeUpload("d.pdf", b"%PDF-orig"),
    )
    task = Task(
        task_id=tid,
        source_kind="audio",
        input_manifest=intake.manifest.model_dump(mode="json"),
    )
    await repo.create(task)

    # Портим локальный файл аудио на диске.
    intake.media_path.write_bytes(b"tampered-audio")

    transcriber = FailOnceTranscriber(fail_first=False)
    service = PipelineService(
        repository=repo,
        transcriber=transcriber,
        structurizer=FakeStructurizer(),
        audio_cutter=FakeCutter(),
        exporter=FakeExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        storage=storage,
    )
    with pytest.raises(InputIntegrityError):
        await service.run(
            task=task,
            source=AudioSource(path=intake.media_path),
            slide_provider=intake.slide_provider,
            work_dir=intake.work_dir,
        )
    assert transcriber.calls == 0
    failed = await repo.get(tid)
    assert failed.status == TaskStatus.FAILED
    assert failed.error_code == ErrorCode.INTERNAL

    # Восстанавливаем аудио, портим колоду на диске.
    intake.media_path.write_bytes(b"orig-audio")
    intake.deck_path.write_bytes(b"%PDF-tampered")
    with pytest.raises(InputIntegrityError):
        await service.run(
            task=task,
            source=AudioSource(path=intake.media_path),
            slide_provider=intake.slide_provider,
            work_dir=intake.work_dir,
        )
    assert transcriber.calls == 0


@pytest.mark.asyncio
async def test_pipeline_s3_object_reads_immutable_snapshot_and_detects_tampering(tmp_path):
    repo = InMemoryRepo()
    storage = FakeStorage()
    storage.objects["uploads/u1/lec.mp3"] = b"immutable-audio"
    store = TaskInputStore(storage)
    tid = "d" * 32

    intake = await store.persist_intake(
        task_id=tid,
        work_dir=tmp_path,
        s3_key="uploads/u1/lec.mp3",
        s3_media="audio",
    )
    task = Task(
        task_id=tid,
        source_kind="s3_object",
        source_key="uploads/u1/lec.mp3",
        input_manifest=intake.manifest.model_dump(mode="json"),
    )
    await repo.create(task)

    # Удаляем uploads/ и подменяем снапшот -> пайплайн должен отклонить подменённый объект.
    await storage.delete_prefix("uploads/u1/")
    storage.objects[intake.manifest.media_artifact.key] = b"corrupted-audio"

    service = PipelineService(
        repository=repo,
        transcriber=FailOnceTranscriber(fail_first=False),
        structurizer=FakeStructurizer(),
        audio_cutter=FakeCutter(),
        exporter=FakeExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        storage=storage,
    )
    with pytest.raises(InputIntegrityError):
        await service.run(
            task=task,
            source=S3ObjectSource(key="uploads/u1/lec.mp3", media="audio"),
            slide_provider=None,
            work_dir=intake.work_dir,
        )
    assert (await repo.get(tid)).status == TaskStatus.FAILED
