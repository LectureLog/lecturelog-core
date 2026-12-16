from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from lecturelog.application.durable_inputs import TaskInputStore, sha256_file
from lecturelog.domain.exceptions import InputIntegrityError, InvalidSource
from lecturelog.domain.media_source import (
    AudioSource,
    S3ObjectSource,
    VideoFileSource,
    VideoUrlSource,
)
from lecturelog.domain.models import Task
from lecturelog.infrastructure.slides.document_provider import DocumentSlideProvider
from tests.support.fake_storage import FakeStorage


class FakeUpload:
    def __init__(self, filename: str, payload: bytes):
        self.filename = filename
        self._payload = payload
        self._offset = 0

    async def read(self, size: int = -1) -> bytes:
        if self._offset >= len(self._payload):
            return b""
        if size < 0:
            chunk = self._payload[self._offset :]
            self._offset = len(self._payload)
            return chunk
        chunk = self._payload[self._offset : self._offset + size]
        self._offset += len(chunk)
        return chunk


def _frames_factory(video_path: Path, srt_path: Path):
    return object()


@pytest.mark.asyncio
async def test_audio_with_pdf_persists_and_restores_after_work_dir_deleted(tmp_path):
    storage = FakeStorage()
    store = TaskInputStore(storage)
    task_id = "1" * 32
    audio_bytes = b"fake-mp3-content"
    pdf_bytes = b"%PDF-1.4 fake deck"

    intake = await store.persist_intake(
        task_id=task_id,
        work_dir=tmp_path,
        audio=FakeUpload("lecture.mp3", audio_bytes),
        slides=FakeUpload("deck.pdf", pdf_bytes),
        no_slides=False,
        frames_provider_factory=_frames_factory,
    )

    assert intake.manifest.source_kind == "audio"
    assert intake.manifest.media_kind == "audio"
    assert intake.manifest.slides_mode == "document"
    assert intake.manifest.media_artifact is not None
    assert intake.manifest.media_artifact.sha256 == hashlib.sha256(audio_bytes).hexdigest()
    assert intake.manifest.deck_artifact is not None
    assert intake.manifest.deck_artifact.sha256 == hashlib.sha256(pdf_bytes).hexdigest()
    assert intake.video_slide_provider_factory is None
    assert isinstance(intake.slide_provider, DocumentSlideProvider)

    # Полная потеря локального рабочего каталога задачи.
    shutil.rmtree(tmp_path / task_id)
    assert not (tmp_path / task_id).exists()

    task = Task(
        task_id=task_id,
        source_kind="audio",
        input_manifest=intake.manifest.model_dump(mode="json"),
    )
    restored = await store.restore_inputs(
        task, work_dir=tmp_path, frames_provider_factory=_frames_factory
    )
    assert restored.task.task_id == task_id
    assert isinstance(restored.source, AudioSource)
    assert restored.source.path.read_bytes() == audio_bytes
    assert isinstance(restored.slide_provider, DocumentSlideProvider)
    assert restored.deck_path is not None
    assert restored.deck_path.read_bytes() == pdf_bytes
    assert restored.video_slide_provider_factory is None


@pytest.mark.asyncio
async def test_video_with_pptx_and_no_slides_restore_modes_faithfully(tmp_path):
    storage = FakeStorage()
    store = TaskInputStore(storage)
    video_bytes = b"fake-mp4-bytes"
    pptx_bytes = b"PK\x03\x04 fake pptx"

    # Видео + PPTX колода.
    tid_doc = "2" * 32
    intake_doc = await store.persist_intake(
        task_id=tid_doc,
        work_dir=tmp_path,
        video=FakeUpload("lec.mp4", video_bytes),
        slides=FakeUpload("slides.pptx", pptx_bytes),
        no_slides=False,
        frames_provider_factory=_frames_factory,
    )
    shutil.rmtree(tmp_path / tid_doc)
    restored_doc = await store.restore_inputs(
        Task(
            task_id=tid_doc,
            source_kind="video_file",
            input_manifest=intake_doc.manifest.model_dump(mode="json"),
        ),
        work_dir=tmp_path,
        frames_provider_factory=_frames_factory,
    )
    assert isinstance(restored_doc.source, VideoFileSource)
    assert restored_doc.source.path.read_bytes() == video_bytes
    assert restored_doc.manifest.slides_mode == "document"
    assert isinstance(restored_doc.slide_provider, DocumentSlideProvider)
    assert restored_doc.deck_path.suffix == ".pptx"
    assert restored_doc.deck_path.read_bytes() == pptx_bytes
    assert restored_doc.video_slide_provider_factory is None

    # Видео с запретом слайдов (no_slides=True).
    tid_off = "3" * 32
    intake_off = await store.persist_intake(
        task_id=tid_off,
        work_dir=tmp_path,
        video=FakeUpload("lec.mp4", video_bytes),
        slides=FakeUpload("ignored.pdf", b"%PDF"),
        no_slides=True,
        frames_provider_factory=_frames_factory,
    )
    assert intake_off.manifest.slides_mode == "disabled"
    assert intake_off.manifest.no_slides is True
    assert intake_off.manifest.deck_artifact is None
    shutil.rmtree(tmp_path / tid_off)
    restored_off = await store.restore_inputs(
        Task(
            task_id=tid_off,
            source_kind="video_file",
            input_manifest=intake_off.manifest.model_dump(mode="json"),
        ),
        work_dir=tmp_path,
        frames_provider_factory=_frames_factory,
    )
    assert restored_off.manifest.no_slides is True
    assert restored_off.slide_provider is None
    assert restored_off.video_slide_provider_factory is None

    # Видео без колоды и без запрета слайдов -> видеокадры.
    tid_frames = "4" * 32
    intake_frames = await store.persist_intake(
        task_id=tid_frames,
        work_dir=tmp_path,
        video=FakeUpload("lec.mp4", video_bytes),
        no_slides=False,
        frames_provider_factory=_frames_factory,
    )
    assert intake_frames.manifest.slides_mode == "video_frames"
    shutil.rmtree(tmp_path / tid_frames)
    restored_frames = await store.restore_inputs(
        Task(
            task_id=tid_frames,
            source_kind="video_file",
            input_manifest=intake_frames.manifest.model_dump(mode="json"),
        ),
        work_dir=tmp_path,
        frames_provider_factory=_frames_factory,
    )
    assert restored_frames.slide_provider is None
    assert restored_frames.video_slide_provider_factory is _frames_factory


@pytest.mark.asyncio
async def test_s3_object_snapshot_survives_uploads_cleanup(tmp_path):
    storage = FakeStorage()
    storage.objects["uploads/u1/lecture.mp3"] = b"s3-audio-payload"
    store = TaskInputStore(storage)
    tid = "5" * 32

    intake = await store.persist_intake(
        task_id=tid,
        work_dir=tmp_path,
        s3_key="uploads/u1/lecture.mp3",
        s3_media="audio",
    )
    assert isinstance(intake.source, S3ObjectSource)
    assert intake.source.key.startswith(f"tasks/{tid}/inputs/media/")
    assert intake.manifest.original_s3_key == "uploads/u1/lecture.mp3"

    # Очищаем uploads/ и удаляем локальный work_dir.
    await storage.delete_prefix("uploads/u1/")
    shutil.rmtree(tmp_path / tid)
    assert "uploads/u1/lecture.mp3" not in storage.objects

    restored = await store.restore_inputs(
        Task(
            task_id=tid,
            source_kind="s3_object",
            source_key="uploads/u1/lecture.mp3",
            input_manifest=intake.manifest.model_dump(mode="json"),
        ),
        work_dir=tmp_path,
    )
    assert isinstance(restored.source, AudioSource)
    assert restored.source.path.read_bytes() == b"s3-audio-payload"


@pytest.mark.asyncio
async def test_s3_object_missing_raises_invalid_source(tmp_path):
    storage = FakeStorage()
    store = TaskInputStore(storage)
    with pytest.raises(InvalidSource):
        await store.persist_intake(
            task_id="6" * 32,
            work_dir=tmp_path,
            s3_key="uploads/missing/file.mp3",
            s3_media="audio",
        )


@pytest.mark.asyncio
async def test_video_url_protected_before_capture_and_reused_after_capture(tmp_path):
    storage = FakeStorage()
    store = TaskInputStore(storage)
    tid = "7" * 32
    secret_url = "https://user:pass@cdn.example.com/v/lecture.mp4?token=TOPSECRET&sig=XYZ"

    intake = await store.persist_intake(
        task_id=tid,
        work_dir=tmp_path,
        video_url=secret_url,
        frames_provider_factory=_frames_factory,
    )
    manifest_dump = intake.manifest.model_dump(mode="json")
    # В БД-манифесте нет ни токенов, ни пароля, ни query-параметров.
    assert "TOPSECRET" not in str(manifest_dump)
    assert "pass" not in str(manifest_dump)
    assert "sig=XYZ" not in str(manifest_dump)
    assert intake.manifest.video_source is not None
    assert intake.manifest.video_source.safe_url == "https://cdn.example.com/v/lecture.mp4"
    assert intake.manifest.media_artifact is None

    # Восстановление ДО скачивания возвращает VideoUrlSource с исходным URL.
    shutil.rmtree(tmp_path / tid)
    task = Task(task_id=tid, source_kind="video_url", input_manifest=manifest_dump)
    restored_before = await store.restore_inputs(
        task, work_dir=tmp_path, frames_provider_factory=_frames_factory
    )
    assert isinstance(restored_before.source, VideoUrlSource)
    assert restored_before.source.url == secret_url

    # Фиксация скачанного видео до первой генерации.
    downloaded = tmp_path / tid / "video_src" / "video.mp4"
    downloaded.parent.mkdir(parents=True, exist_ok=True)
    downloaded.write_bytes(b"downloaded-video-v1")
    ref = await store.capture_video_url_media(task, downloaded)
    assert ref.key == f"tasks/{tid}/inputs/captured/video.mp4"
    assert ref.sha256 == sha256_file(downloaded)[0]

    # Повторная фиксация другого файла под тем же task_id отклоняется (не смешиваем входы).
    altered = tmp_path / "other.mp4"
    altered.write_bytes(b"different-video-v2")
    with pytest.raises(InputIntegrityError):
        await store.capture_video_url_media(task, altered)

    # Восстановление после потери work_dir использует зафиксированный файл (VideoFileSource).
    shutil.rmtree(tmp_path / tid)
    restored_after = await store.restore_inputs(
        task, work_dir=tmp_path, frames_provider_factory=_frames_factory
    )
    assert isinstance(restored_after.source, VideoFileSource)
    assert restored_after.source.path.read_bytes() == b"downloaded-video-v1"


@pytest.mark.asyncio
async def test_restore_detects_checksum_mismatch_in_storage(tmp_path):
    storage = FakeStorage()
    store = TaskInputStore(storage)
    tid = "8" * 32
    intake = await store.persist_intake(
        task_id=tid,
        work_dir=tmp_path,
        audio=FakeUpload("a.mp3", b"original-audio"),
    )
    # Подменяем байты в хранилище.
    storage.objects[intake.manifest.media_artifact.key] = b"tampered-audio"
    shutil.rmtree(tmp_path / tid)

    with pytest.raises(InputIntegrityError):
        await store.restore_inputs(
            Task(
                task_id=tid,
                source_kind="audio",
                input_manifest=intake.manifest.model_dump(mode="json"),
            ),
            work_dir=tmp_path,
        )


@pytest.mark.asyncio
async def test_two_identical_uploads_for_different_tasks_are_isolated(tmp_path):
    storage = FakeStorage()
    store = TaskInputStore(storage)
    payload = b"identical-lecture-audio"

    first = await store.persist_intake(
        task_id="a" * 32,
        work_dir=tmp_path,
        audio=FakeUpload("same.mp3", payload),
    )
    second = await store.persist_intake(
        task_id="b" * 32,
        work_dir=tmp_path,
        audio=FakeUpload("same.mp3", payload),
    )

    assert first.manifest.media_artifact.key != second.manifest.media_artifact.key
    assert first.manifest.media_artifact.sha256 == second.manifest.media_artifact.sha256

    # Удаление артефактов первой задачи не затрагивает вторую.
    await storage.delete_prefix(f"tasks/{'a' * 32}/")
    assert second.manifest.media_artifact.key in storage.objects
    shutil.rmtree(tmp_path / ("b" * 32))
    restored = await store.restore_inputs(
        Task(
            task_id="b" * 32,
            source_kind="audio",
            input_manifest=second.manifest.model_dump(mode="json"),
        ),
        work_dir=tmp_path,
    )
    assert restored.source.path.read_bytes() == payload
