from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from pydantic import ValidationError

from lecturelog.application.worker import PipelineJob
from lecturelog.domain.durable_inputs import (
    INPUT_MANIFEST_VERSION,
    MediaKind,
    SlidesMode,
    StoredArtifactRef,
    TaskInputManifest,
    VideoUrlDescriptor,
    captured_video_key,
    deck_input_key,
    media_input_key,
    safe_input_filename,
    sanitize_video_url,
    task_inputs_prefix,
    video_source_descriptor_key,
)
from lecturelog.domain.exceptions import InputIntegrityError, InvalidSource
from lecturelog.domain.media_source import (
    AudioSource,
    MediaSource,
    S3ObjectSource,
    VideoFileSource,
    VideoUrlSource,
)
from lecturelog.domain.models import Task
from lecturelog.domain.ports import SlideProvider, Storage
from lecturelog.infrastructure.media.url_utils import classify_video_url
from lecturelog.infrastructure.slides.document_provider import DocumentSlideProvider

logger = logging.getLogger(__name__)

# Размер чанка стриминговой записи и хеширования (1 МиБ): не грузим медиа целиком в RAM.
_STREAM_CHUNK_BYTES = 1024 * 1024


class UploadStream(Protocol):
    filename: str | None

    async def read(self, size: int = -1) -> bytes: ...


def sha256_file(path: Path) -> tuple[str, int]:
    """Потоково вычислить (sha256_hex, size_bytes) локального файла."""
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
            size += len(chunk)
    return hasher.hexdigest(), size


def _write_and_hash_chunk(fh: Any, hasher: Any, chunk: bytes) -> None:
    fh.write(chunk)
    hasher.update(chunk)


async def _write_upload_with_sha256(upload: UploadStream, target: Path) -> tuple[str, int]:
    """Потоково сохранить UploadFile на диск, одновременно считая SHA-256 и размер."""
    target.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    size = 0
    with target.open("wb") as f:
        while True:
            chunk = await upload.read(_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            await asyncio.to_thread(_write_and_hash_chunk, f, hasher, chunk)
            size += len(chunk)
    return hasher.hexdigest(), size


def _is_storage_not_found(exc: BaseException) -> bool:
    if isinstance(exc, (KeyError, FileNotFoundError)):
        return True
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = str(response.get("Error", {}).get("Code", ""))
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
            return True
    return False


def parse_manifest(raw: dict | None) -> TaskInputManifest | None:
    """Разобрать и проверить версию манифеста входов. None допустим для старых задач."""
    if raw is None:
        return None
    try:
        manifest = TaskInputManifest.model_validate(raw)
    except ValidationError as exc:
        raise InputIntegrityError("некорректная структура input_manifest") from exc
    if manifest.schema_version != INPUT_MANIFEST_VERSION:
        raise InputIntegrityError(
            f"неподдерживаемая версия input_manifest: {manifest.schema_version}"
        )
    return manifest


def verify_local_artifact(path: Path, ref: StoredArtifactRef, *, label: str = "input") -> None:
    """Проверить существование и SHA-256/размер локального файла против StoredArtifactRef."""
    if not path.is_file():
        raise InputIntegrityError(f"отсутствует файл артефакта ({label})")
    digest, size = sha256_file(path)
    if size != ref.size_bytes or digest != ref.sha256:
        raise InputIntegrityError(f"несовпадение контрольной суммы артефакта ({label})")


def _resolve_slides_mode(
    *,
    media_kind: MediaKind,
    has_deck: bool,
    no_slides: bool,
) -> SlidesMode:
    if no_slides:
        return "disabled"
    if has_deck:
        return "document"
    if media_kind == "video":
        return "video_frames"
    return "none"


@dataclass(frozen=True)
class PersistedIntake:
    manifest: TaskInputManifest
    source: MediaSource
    slide_provider: SlideProvider | None
    video_slide_provider_factory: Callable[[Path, Path], SlideProvider] | None
    work_dir: Path
    media_path: Path | None
    deck_path: Path | None


@dataclass(frozen=True)
class RestoredTaskInputs:
    task: Task
    manifest: TaskInputManifest
    source: MediaSource
    slide_provider: SlideProvider | None
    video_slide_provider_factory: Callable[[Path, Path], SlideProvider] | None
    work_dir: Path
    media_path: Path | None
    deck_path: Path | None

    def to_pipeline_job(self) -> PipelineJob:
        return PipelineJob(
            task_id=self.task.task_id,
            task=self.task,
            source=self.source,
            slide_provider=self.slide_provider,
            work_dir=self.work_dir,
            video_slide_provider_factory=self.video_slide_provider_factory,
        )


class TaskInputStore:
    """Долговечное сохранение, фиксация и восстановление входов задачи с проверкой SHA-256."""

    def __init__(self, storage: Storage):
        self._storage = storage

    async def persist_intake(
        self,
        *,
        task_id: str,
        work_dir: Path,
        audio: UploadStream | None = None,
        video: UploadStream | None = None,
        video_url: str | None = None,
        s3_key: str | None = None,
        s3_media: MediaKind = "audio",
        slides: UploadStream | None = None,
        no_slides: bool = False,
        frames_provider_factory: Callable[[Path, Path], SlideProvider] | None = None,
    ) -> PersistedIntake:
        """Сохранить принятые входы в пространство tasks/<task_id>/inputs/ ДО ответа API."""
        task_dir = work_dir / task_id
        task_dir.mkdir(parents=True, exist_ok=True)

        media_artifact: StoredArtifactRef | None = None
        video_source: VideoUrlDescriptor | None = None
        media_path: Path | None = None
        original_s3_key: str | None = None

        if s3_key is not None:
            source_kind = "s3_object"
            media_kind: MediaKind = s3_media
            original_s3_key = s3_key
            safe_name = safe_input_filename(PurePosixPath(s3_key).name, default="media.bin")
            local_media = task_dir / "inputs" / "media" / safe_name
            try:
                await self._storage.download_file(s3_key, local_media)
            except Exception as exc:
                if _is_storage_not_found(exc):
                    raise InvalidSource("Исходный объект не найден в хранилище") from exc
                raise
            digest, size = await asyncio.to_thread(sha256_file, local_media)
            snapshot_key = media_input_key(task_id, safe_name)
            await self._storage.upload_file(local_media, snapshot_key)
            media_artifact = StoredArtifactRef(
                key=snapshot_key,
                filename=safe_name,
                sha256=digest,
                size_bytes=size,
            )
            media_path = local_media
            # Пайплайн читает неизменяемый снапшот задачи, независимый от очистки uploads/.
            source: MediaSource = S3ObjectSource(key=snapshot_key, media=media_kind)
        elif video_url is not None:
            source_kind = "video_url"
            media_kind = "video"
            cleaned_url = video_url.strip()
            descriptor_path = task_dir / "inputs" / "source" / "video-url.json"
            descriptor_path.parent.mkdir(parents=True, exist_ok=True)
            descriptor_bytes = json.dumps(
                {"schema_version": INPUT_MANIFEST_VERSION, "url": cleaned_url},
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
            descriptor_path.write_bytes(descriptor_bytes)
            desc_digest = hashlib.sha256(descriptor_bytes).hexdigest()
            desc_key = video_source_descriptor_key(task_id)
            await self._storage.upload_file(descriptor_path, desc_key)
            video_source = VideoUrlDescriptor(
                safe_url=sanitize_video_url(cleaned_url),
                url_kind=classify_video_url(cleaned_url).value,
                url_sha256=hashlib.sha256(cleaned_url.encode("utf-8")).hexdigest(),
                descriptor_artifact=StoredArtifactRef(
                    key=desc_key,
                    filename="video-url.json",
                    sha256=desc_digest,
                    size_bytes=len(descriptor_bytes),
                ),
            )
            source = VideoUrlSource(url=cleaned_url)
        else:
            upload = video if video is not None else audio
            if upload is None:
                raise InvalidSource("Не передан источник медиа")
            is_video = video is not None
            source_kind = "video_file" if is_video else "audio"
            media_kind = "video" if is_video else "audio"
            safe_name = safe_input_filename(upload.filename, default="media.bin")
            local_media = task_dir / "inputs" / "media" / safe_name
            digest, size = await _write_upload_with_sha256(upload, local_media)
            key = media_input_key(task_id, safe_name)
            await self._storage.upload_file(local_media, key)
            media_artifact = StoredArtifactRef(
                key=key,
                filename=safe_name,
                sha256=digest,
                size_bytes=size,
            )
            media_path = local_media
            source = (
                VideoFileSource(path=local_media) if is_video else AudioSource(path=local_media)
            )

        deck_artifact: StoredArtifactRef | None = None
        deck_path: Path | None = None
        slide_provider: SlideProvider | None = None
        if slides is not None and not no_slides:
            safe_deck = safe_input_filename(slides.filename, default="slides.bin")
            local_deck = task_dir / "inputs" / "deck" / safe_deck
            deck_digest, deck_size = await _write_upload_with_sha256(slides, local_deck)
            deck_key = deck_input_key(task_id, safe_deck)
            await self._storage.upload_file(local_deck, deck_key)
            deck_artifact = StoredArtifactRef(
                key=deck_key,
                filename=safe_deck,
                sha256=deck_digest,
                size_bytes=deck_size,
            )
            deck_path = local_deck
            slide_provider = DocumentSlideProvider(slides_path=local_deck)

        slides_mode = _resolve_slides_mode(
            media_kind=media_kind,
            has_deck=deck_artifact is not None,
            no_slides=no_slides,
        )
        effective_frames_factory = (
            frames_provider_factory if slides_mode == "video_frames" else None
        )
        manifest = TaskInputManifest(
            source_kind=source_kind,
            media_kind=media_kind,
            slides_mode=slides_mode,
            no_slides=no_slides,
            media_artifact=media_artifact,
            deck_artifact=deck_artifact,
            original_s3_key=original_s3_key,
            video_source=video_source,
        )
        logger.info(
            "Долговечные входы сохранены для task=%s: %s",
            task_id,
            manifest.diagnostic_dict(),
        )
        return PersistedIntake(
            manifest=manifest,
            source=source,
            slide_provider=slide_provider,
            video_slide_provider_factory=effective_frames_factory,
            work_dir=task_dir,
            media_path=media_path,
            deck_path=deck_path,
        )

    async def capture_video_url_media(self, task: Task, local_video: Path) -> StoredArtifactRef:
        """Зафиксировать скачанное видео по ссылке в долговечном хранилище ДО генерации."""
        if not local_video.is_file():
            raise InputIntegrityError("скачанный видеофайл отсутствует для фиксации")
        digest, size = await asyncio.to_thread(sha256_file, local_video)
        manifest = parse_manifest(task.input_manifest)
        if manifest is not None and manifest.media_artifact is not None:
            existing = manifest.media_artifact
            if existing.sha256 != digest or existing.size_bytes != size:
                raise InputIntegrityError(
                    "зафиксированный вход видеоссылки не совпадает с новой записью"
                )
            return existing

        safe_name = safe_input_filename(local_video.name, default="video.mp4")
        key = captured_video_key(task.task_id, safe_name)
        await self._storage.upload_file(local_video, key)
        ref = StoredArtifactRef(
            key=key,
            filename=safe_name,
            sha256=digest,
            size_bytes=size,
        )
        if manifest is None:
            manifest = TaskInputManifest(
                source_kind="video_url",
                media_kind="video",
                slides_mode="none",
                no_slides=False,
                media_artifact=ref,
            )
        else:
            manifest = manifest.model_copy(update={"media_artifact": ref})
        task.input_manifest = manifest.model_dump(mode="json")
        logger.info(
            "Видео по ссылке зафиксировано в хранилище для task=%s: %s",
            task.task_id,
            manifest.diagnostic_dict(),
        )
        return ref

    async def download_verified_artifact(
        self,
        ref: StoredArtifactRef,
        target_path: Path,
        *,
        label: str = "input",
        task_id: str | None = None,
    ) -> Path:
        """Скачать артефакт из долговечного хранилища и проверить его SHA-256."""
        if ".." in PurePosixPath(ref.key).parts:
            raise InputIntegrityError(f"недопустимый ключ артефакта ({label})")
        if task_id is not None and not ref.key.startswith(task_inputs_prefix(task_id)):
            raise InputIntegrityError(f"ключ артефакта выходит за границы задачи ({label})")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            await self._storage.download_file(ref.key, target_path)
        except Exception as exc:
            target_path.unlink(missing_ok=True)
            if _is_storage_not_found(exc):
                raise InputIntegrityError(f"отсутствует объект в хранилище ({label})") from exc
            raise
        try:
            await asyncio.to_thread(verify_local_artifact, target_path, ref, label=label)
        except InputIntegrityError:
            target_path.unlink(missing_ok=True)
            raise
        return target_path

    async def restore_inputs(
        self,
        task: Task,
        *,
        work_dir: Path,
        frames_provider_factory: Callable[[Path, Path], SlideProvider] | None = None,
    ) -> RestoredTaskInputs:
        """Восстановить локальные входы, параметры и режимы задачи после потери work_dir."""
        manifest = parse_manifest(task.input_manifest)
        if manifest is None:
            raise InputIntegrityError("у задачи отсутствует input_manifest для восстановления")

        task_dir = work_dir / task.task_id
        task_dir.mkdir(parents=True, exist_ok=True)

        media_path: Path | None = None
        source: MediaSource
        if manifest.media_artifact is not None:
            safe_name = safe_input_filename(manifest.media_artifact.filename, default="media.bin")
            media_path = await self.download_verified_artifact(
                manifest.media_artifact,
                task_dir / "inputs" / "media" / safe_name,
                label="media",
                task_id=task.task_id,
            )
            if manifest.media_kind == "video":
                source = VideoFileSource(path=media_path)
            else:
                source = AudioSource(path=media_path)
        elif manifest.source_kind == "video_url":
            if manifest.video_source is None:
                raise InputIntegrityError("отсутствует описание источника video_url")
            desc_path = await self.download_verified_artifact(
                manifest.video_source.descriptor_artifact,
                task_dir / "inputs" / "source" / "video-url.json",
                label="video_source",
                task_id=task.task_id,
            )
            try:
                payload = json.loads(desc_path.read_text(encoding="utf-8"))
                raw_url = payload["url"]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise InputIntegrityError("повреждён дескриптор video_url") from exc
            if (
                not isinstance(raw_url, str)
                or hashlib.sha256(raw_url.encode("utf-8")).hexdigest()
                != manifest.video_source.url_sha256
            ):
                raise InputIntegrityError("несовпадение контрольной суммы источника video_url")
            source = VideoUrlSource(url=raw_url)
        else:
            raise InputIntegrityError("отсутствует ссылка на зафиксированный медиа-артефакт")

        deck_path: Path | None = None
        slide_provider: SlideProvider | None = None
        if manifest.deck_artifact is not None and not manifest.no_slides:
            safe_deck = safe_input_filename(manifest.deck_artifact.filename, default="slides.bin")
            deck_path = await self.download_verified_artifact(
                manifest.deck_artifact,
                task_dir / "inputs" / "deck" / safe_deck,
                label="deck",
                task_id=task.task_id,
            )
            slide_provider = DocumentSlideProvider(slides_path=deck_path)

        effective_frames_factory = (
            frames_provider_factory
            if (not manifest.no_slides and manifest.slides_mode == "video_frames")
            else None
        )
        logger.info(
            "Долговечные входы восстановлены для task=%s: %s",
            task.task_id,
            manifest.diagnostic_dict(),
        )
        return RestoredTaskInputs(
            task=task,
            manifest=manifest,
            source=source,
            slide_provider=slide_provider,
            video_slide_provider_factory=effective_frames_factory,
            work_dir=task_dir,
            media_path=media_path,
            deck_path=deck_path,
        )
