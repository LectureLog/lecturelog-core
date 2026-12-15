from __future__ import annotations

from pathlib import PurePosixPath
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel

INPUT_MANIFEST_VERSION = 1

InputSourceKind = Literal["audio", "video_file", "video_url", "s3_object"]
MediaKind = Literal["audio", "video"]
SlidesMode = Literal["disabled", "document", "video_frames", "none"]


def safe_input_filename(filename: str | None, *, default: str) -> str:
    """Оставить только безопасный basename без traversal-сегментов, NUL и разделителей."""
    raw = (filename or "").replace("\x00", "").replace("\\", "/").strip()
    name = PurePosixPath(raw).name if raw else ""
    if not name or name in {".", ".."}:
        return default
    return name


def sanitize_video_url(url: str) -> str:
    """Нормализованный URL для метаданных и диагностики без userinfo, query и fragment.

    Любые query-параметры (токены, подписи presigned URL) и учётные данные удаляются,
    чтобы секреты не попадали в БД и диагностические логи.
    """
    parsed = urlsplit(url.strip())
    scheme = (parsed.scheme or "https").lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    try:
        port = parsed.port
    except ValueError:
        port = None
    host_part = f"[{host}]" if ":" in host and not host.startswith("[") else host
    default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    netloc = host_part if (port is None or default_port) else f"{host_part}:{port}"
    path = parsed.path or "/"
    return urlunsplit((scheme, netloc, path, "", ""))


def task_artifacts_prefix(task_id: str) -> str:
    """Корневой префикс внутренних артефактов задачи, изолированный от results/ и uploads/."""
    return f"tasks/{task_id}/"


def task_inputs_prefix(task_id: str) -> str:
    return f"tasks/{task_id}/inputs/"


def media_input_key(task_id: str, filename: str) -> str:
    return f"tasks/{task_id}/inputs/media/{safe_input_filename(filename, default='media.bin')}"


def captured_video_key(task_id: str, filename: str) -> str:
    return f"tasks/{task_id}/inputs/captured/{safe_input_filename(filename, default='video.mp4')}"


def deck_input_key(task_id: str, filename: str) -> str:
    return f"tasks/{task_id}/inputs/deck/{safe_input_filename(filename, default='slides.bin')}"


def video_source_descriptor_key(task_id: str) -> str:
    return f"tasks/{task_id}/inputs/source/video-url.json"


class StoredArtifactRef(BaseModel):
    """Неизменяемая ссылка на входной артефакт в долговечном хранилище с SHA-256."""

    key: str
    filename: str
    sha256: str
    size_bytes: int


class VideoUrlDescriptor(BaseModel):
    """Защищённое описание video_url в БД.

    Сырой URL хранится отдельно в закрытом объекте хранилища (descriptor_artifact),
    чтобы query-токены и подписанные ссылки не оседали в строках таблицы tasks.
    """

    safe_url: str
    url_kind: str
    url_sha256: str
    descriptor_artifact: StoredArtifactRef


class TaskInputManifest(BaseModel):
    """Версионированное описание принятых входов и режимов задачи для восстановления."""

    schema_version: int = INPUT_MANIFEST_VERSION
    source_kind: InputSourceKind
    media_kind: MediaKind
    slides_mode: SlidesMode
    no_slides: bool = False
    media_artifact: StoredArtifactRef | None = None
    deck_artifact: StoredArtifactRef | None = None
    original_s3_key: str | None = None
    video_source: VideoUrlDescriptor | None = None

    def diagnostic_dict(self) -> dict[str, object]:
        """Безопасная сводка для логов и диагностики: без ключей хранилища,
        хешей, секретов, подписанных ссылок и содержимого лекции."""
        return {
            "schema_version": self.schema_version,
            "source_kind": self.source_kind,
            "media_kind": self.media_kind,
            "slides_mode": self.slides_mode,
            "no_slides": self.no_slides,
            "has_media_artifact": self.media_artifact is not None,
            "media_size_bytes": (
                self.media_artifact.size_bytes if self.media_artifact is not None else None
            ),
            "has_deck_artifact": self.deck_artifact is not None,
            "deck_size_bytes": (
                self.deck_artifact.size_bytes if self.deck_artifact is not None else None
            ),
            "video_url_kind": (
                self.video_source.url_kind if self.video_source is not None else None
            ),
            "safe_video_url": (
                self.video_source.safe_url if self.video_source is not None else None
            ),
        }
