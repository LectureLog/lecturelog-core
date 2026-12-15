"""Долговечные контрольные точки видеорежима (классификация, рендер кадров, QC).

Каждый артефакт пишется неизменяемым объектом под `tasks/<task_id>/`, затем
ссылка, контрольная сумма, отпечаток зависимостей и (при наличии) usage
атомарно фиксируются в PostgreSQL с fencing-проверкой владельца.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from lecturelog.domain.checkpoints import (
    VIDEO_CHECKPOINT_SCHEMA_VERSION,
    TaskCheckpoint,
    canonical_models_set,
    is_model_allowed,
    task_checkpoint_artifact_key,
    task_frame_image_key,
)
from lecturelog.domain.durable_inputs import safe_input_filename, task_artifacts_prefix
from lecturelog.domain.exceptions import TaskOwnershipLost
from lecturelog.domain.models import TaskLease
from lecturelog.domain.ports import SlideImage, Storage
from lecturelog.infrastructure.frames.types import FramesTuning, Regime

logger = logging.getLogger(__name__)

STAGE_FRAMES_CLASSIFY = "frames_classify"
STAGE_FRAMES_RENDERED = "frames_rendered"
STAGE_FRAMES_QC = "frames_qc"
RENDERED_MANIFEST_UNIT = "manifest"

_HASH_CHUNK_BYTES = 1024 * 1024


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file_sync(path: Path) -> tuple[str, int]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
            size += len(chunk)
    return hasher.hexdigest(), size


def tuning_fingerprint(tuning: FramesTuning) -> str:
    return sha256_bytes(canonical_json_bytes(dataclasses.asdict(tuning)))


def prompt_fingerprint(name: str, text: str) -> str:
    return sha256_bytes(
        canonical_json_bytes({"name": name, "sha256": sha256_bytes(text.encode("utf-8"))})
    )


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


def classify_batch_fingerprint(
    *,
    video_sha256: str,
    tuning_fp: str,
    prompt_fp: str,
    start: int,
    end: int,
    total_regimes: int,
    regime_entries: list[dict[str, Any]],
    allowed_models: Sequence[str] = (),
    effort: str | None = None,
) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {
                "schema_version": VIDEO_CHECKPOINT_SCHEMA_VERSION,
                "stage": STAGE_FRAMES_CLASSIFY,
                "video_sha256": video_sha256,
                "tuning_fp": tuning_fp,
                "prompt_fp": prompt_fp,
                "start": start,
                "end": end,
                "total_regimes": total_regimes,
                "regimes": regime_entries,
                "allowed_models": canonical_models_set(allowed_models),
                "effort": effort,
            }
        )
    )


def rendered_frames_fingerprint(
    *,
    video_sha256: str,
    tuning_fp: str,
    regimes: list[Regime],
    srt_blocks: list[tuple[float, str]] | None,
) -> str:
    regime_rows = [
        {
            "start_s": round(r.start_s, 6),
            "end_s": round(r.end_s, 6),
            "kind": r.kind,
            "bbox": [round(v, 6) for v in r.bbox] if r.bbox is not None else None,
            "board_kind": r.board_kind,
        }
        for r in regimes
    ]
    uses_coding_oracle = any(r.kind in ("code", "terminal") for r in regimes)
    coding_srt_fp = (
        sha256_bytes(
            canonical_json_bytes([[round(ts, 6), text] for ts, text in (srt_blocks or [])])
        )
        if uses_coding_oracle
        else None
    )
    return sha256_bytes(
        canonical_json_bytes(
            {
                "schema_version": VIDEO_CHECKPOINT_SCHEMA_VERSION,
                "stage": STAGE_FRAMES_RENDERED,
                "video_sha256": video_sha256,
                "tuning_fp": tuning_fp,
                "regimes": regime_rows,
                "coding_srt_fp": coding_srt_fp,
            }
        )
    )


def qc_batch_fingerprint(
    *,
    video_sha256: str,
    tuning_fp: str,
    prompt_fp: str,
    start: int,
    end: int,
    frame_entries: list[dict[str, Any]],
    allowed_models: Sequence[str] = (),
    effort: str | None = None,
) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {
                "schema_version": VIDEO_CHECKPOINT_SCHEMA_VERSION,
                "stage": STAGE_FRAMES_QC,
                "video_sha256": video_sha256,
                "tuning_fp": tuning_fp,
                "prompt_fp": prompt_fp,
                "start": start,
                "end": end,
                "frames": frame_entries,
                "allowed_models": canonical_models_set(allowed_models),
                "effort": effort,
            }
        )
    )


def _is_valid_task_key(task_id: str, key: str, *, required_subprefix: str = "") -> bool:
    if not key or ".." in PurePosixPath(key).parts:
        return False
    expected = task_artifacts_prefix(task_id) + required_subprefix
    return key.startswith(expected)


def _validate_verdict_map(raw_verdicts: Any) -> dict[int, dict[str, Any]] | None:
    if not isinstance(raw_verdicts, dict):
        return None
    parsed: dict[int, dict[str, Any]] = {}
    for k, v in raw_verdicts.items():
        if not isinstance(v, dict):
            return None
        try:
            idx = int(k)
        except (TypeError, ValueError):
            return None
        if idx < 1:
            return None
        parsed[idx] = v
    return parsed


@dataclass(frozen=True)
class RenderedFrameRecord:
    path: Path
    timestamp: float
    filename: str
    sha256: str
    size_bytes: int
    storage_key: str


class VideoFrameCheckpointStore:
    """Чтение и атомарная fenced-запись контрольных точек видеорежима."""

    def __init__(
        self,
        *,
        task_id: str,
        repository: Any,
        storage: Storage,
        work_dir: Path,
        video_sha256: str | None = None,
        lease: TaskLease | None = None,
        clock: Callable[[], datetime] = _utcnow,
        usage_provider: Callable[[], dict | None] | None = None,
        db_commit_retries: int = 3,
    ) -> None:
        self._task_id = task_id
        self._repo = repository
        self._storage = storage
        self._work_dir = work_dir
        self._video_sha256 = video_sha256
        self._lease = lease
        self._clock = clock
        self._usage_provider = usage_provider
        self._db_commit_retries = max(1, db_commit_retries)

    async def resolve_video_sha256(self, video_path: Path) -> str:
        if self._video_sha256:
            return self._video_sha256
        digest, _ = await asyncio.to_thread(sha256_file_sync, video_path)
        self._video_sha256 = digest
        return digest

    async def _ensure_lease_active(self) -> None:
        if self._lease is None or not hasattr(self._repo, "is_lease_active"):
            return
        active = await self._repo.is_lease_active(
            self._task_id,
            owner_id=self._lease.owner_id,
            lease_token=self._lease.lease_token,
            now=self._clock(),
        )
        if not active:
            raise TaskOwnershipLost(
                self._task_id,
                self._lease.owner_id,
                self._lease.lease_token,
            )

    def _staging_path(self, suffix: str) -> Path:
        tmp_dir = self._work_dir / "_checkpoint_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir / f"{uuid4().hex}{suffix}"

    async def _upload_bytes(self, key: str, data: bytes) -> None:
        tmp = self._staging_path(".tmp")
        try:
            await asyncio.to_thread(tmp.write_bytes, data)
            await self._storage.upload_file(tmp, key)
        finally:
            tmp.unlink(missing_ok=True)

    async def _download_verified_bytes(
        self,
        key: str,
        *,
        expected_sha256: str,
        expected_size: int,
        required_subprefix: str = "",
    ) -> bytes | None:
        if not _is_valid_task_key(self._task_id, key, required_subprefix=required_subprefix):
            logger.warning("Контрольная точка task=%s: недопустимый ключ %s", self._task_id, key)
            return None
        tmp = self._staging_path(".dl")
        try:
            try:
                await self._storage.download_file(key, tmp)
            except Exception as exc:
                if _is_storage_not_found(exc):
                    logger.warning(
                        "Контрольная точка task=%s: объект %s не найден (404): %s",
                        self._task_id,
                        key,
                        exc,
                    )
                    return None
                # Транзиентная ошибка хранилища (не 404) не разрешает повторную VLM-генерацию.
                raise
            data = await asyncio.to_thread(tmp.read_bytes)
        finally:
            tmp.unlink(missing_ok=True)

        if len(data) != expected_size or sha256_bytes(data) != expected_sha256:
            logger.warning(
                "Контрольная точка task=%s: повреждена контрольная сумма %s",
                self._task_id,
                key,
            )
            return None
        return data

    async def _commit_checkpoint(
        self,
        checkpoint: TaskCheckpoint,
        *,
        include_usage: bool,
    ) -> None:
        owner_id = self._lease.owner_id if self._lease is not None else None
        lease_token = self._lease.lease_token if self._lease is not None else None
        last_exc: Exception | None = None
        for attempt in range(1, self._db_commit_retries + 1):
            usage = self._usage_provider() if (include_usage and self._usage_provider) else None
            try:
                ok = await self._repo.save_checkpoint_fenced(
                    checkpoint,
                    owner_id=owner_id,
                    lease_token=lease_token,
                    usage=usage,
                    now=self._clock(),
                )
            except TaskOwnershipLost:
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self._db_commit_retries:
                    logger.warning(
                        "Контрольная точка task=%s %s/%s: повтор фиксации БД (%d/%d): %s",
                        self._task_id,
                        checkpoint.stage,
                        checkpoint.unit_key,
                        attempt,
                        self._db_commit_retries,
                        exc,
                    )
                    await asyncio.sleep(0.05 * attempt)
                    continue
                raise
            if not ok:
                raise TaskOwnershipLost(
                    self._task_id,
                    owner_id or "",
                    lease_token or 0,
                )
            return
        if last_exc is not None:
            raise last_exc

    async def _load_verdict_batch(
        self,
        *,
        stage: str,
        work_unit: str,
        expected_fingerprint: str,
        allowed_models: Sequence[str] | None = None,
        expected_effort: str | None = None,
    ) -> dict[int, dict[str, Any]] | None:
        cp = await self._repo.get_checkpoint(self._task_id, stage, work_unit)
        if cp is None:
            return None
        if (
            cp.schema_version != VIDEO_CHECKPOINT_SCHEMA_VERSION
            or cp.fingerprint != expected_fingerprint
        ):
            return None
        if allowed_models is not None and not is_model_allowed(cp.model, allowed_models):
            return None
        if expected_effort is not None and cp.effort != expected_effort:
            return None
        raw = await self._download_verified_bytes(
            cp.artifact_key,
            expected_sha256=cp.artifact_sha256,
            expected_size=cp.artifact_size_bytes,
            required_subprefix="checkpoints/",
        )
        if raw is None:
            return None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            logger.warning(
                "Контрольная точка task=%s %s/%s: некорректный JSON",
                self._task_id,
                stage,
                work_unit,
            )
            return None
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != VIDEO_CHECKPOINT_SCHEMA_VERSION
            or payload.get("stage") != stage
            or payload.get("work_unit") != work_unit
            or payload.get("fingerprint") != expected_fingerprint
        ):
            return None
        return _validate_verdict_map(payload.get("verdicts"))

    async def _save_verdict_batch(
        self,
        *,
        stage: str,
        work_unit: str,
        fingerprint: str,
        verdicts: dict[int, dict[str, Any]],
        model: str | None,
        effort: str | None,
    ) -> None:
        await self._ensure_lease_active()
        payload = {
            "schema_version": VIDEO_CHECKPOINT_SCHEMA_VERSION,
            "stage": stage,
            "work_unit": work_unit,
            "fingerprint": fingerprint,
            "model": model,
            "effort": effort,
            "verdicts": {str(k): v for k, v in sorted(verdicts.items())},
        }
        data = canonical_json_bytes(payload)
        digest = sha256_bytes(data)
        key = task_checkpoint_artifact_key(self._task_id, stage, work_unit, digest)
        await self._upload_bytes(key, data)
        now = self._clock()
        checkpoint = TaskCheckpoint(
            task_id=self._task_id,
            stage=stage,
            unit_key=work_unit,
            schema_version=VIDEO_CHECKPOINT_SCHEMA_VERSION,
            fingerprint=fingerprint,
            artifact_key=key,
            artifact_sha256=digest,
            artifact_size_bytes=len(data),
            model=model,
            effort=effort,
            created_at=now,
            updated_at=now,
        )
        await self._commit_checkpoint(checkpoint, include_usage=True)

    async def load_classify_batch(
        self,
        work_unit: str,
        expected_fingerprint: str,
        *,
        allowed_models: Sequence[str] | None = None,
        expected_effort: str | None = None,
    ) -> dict[int, dict[str, Any]] | None:
        return await self._load_verdict_batch(
            stage=STAGE_FRAMES_CLASSIFY,
            work_unit=work_unit,
            expected_fingerprint=expected_fingerprint,
            allowed_models=allowed_models,
            expected_effort=expected_effort,
        )

    async def save_classify_batch(
        self,
        work_unit: str,
        fingerprint: str,
        verdicts: dict[int, dict[str, Any]],
        *,
        model: str | None,
        effort: str | None,
    ) -> None:
        await self._save_verdict_batch(
            stage=STAGE_FRAMES_CLASSIFY,
            work_unit=work_unit,
            fingerprint=fingerprint,
            verdicts=verdicts,
            model=model,
            effort=effort,
        )

    async def load_qc_batch(
        self,
        work_unit: str,
        expected_fingerprint: str,
        *,
        allowed_models: Sequence[str] | None = None,
        expected_effort: str | None = None,
    ) -> dict[int, dict[str, Any]] | None:
        return await self._load_verdict_batch(
            stage=STAGE_FRAMES_QC,
            work_unit=work_unit,
            expected_fingerprint=expected_fingerprint,
            allowed_models=allowed_models,
            expected_effort=expected_effort,
        )

    async def save_qc_batch(
        self,
        work_unit: str,
        fingerprint: str,
        verdicts: dict[int, dict[str, Any]],
        *,
        model: str | None,
        effort: str | None,
    ) -> None:
        await self._save_verdict_batch(
            stage=STAGE_FRAMES_QC,
            work_unit=work_unit,
            fingerprint=fingerprint,
            verdicts=verdicts,
            model=model,
            effort=effort,
        )

    async def load_rendered_frames(
        self,
        expected_fingerprint: str,
        output_dir: Path,
    ) -> list[RenderedFrameRecord] | None:
        cp = await self._repo.get_checkpoint(
            self._task_id, STAGE_FRAMES_RENDERED, RENDERED_MANIFEST_UNIT
        )
        if cp is None:
            return None
        if (
            cp.schema_version != VIDEO_CHECKPOINT_SCHEMA_VERSION
            or cp.fingerprint != expected_fingerprint
        ):
            return None
        raw = await self._download_verified_bytes(
            cp.artifact_key,
            expected_sha256=cp.artifact_sha256,
            expected_size=cp.artifact_size_bytes,
            required_subprefix="checkpoints/",
        )
        if raw is None:
            return None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != VIDEO_CHECKPOINT_SCHEMA_VERSION
            or payload.get("fingerprint") != expected_fingerprint
            or not isinstance(payload.get("frames"), list)
        ):
            return None

        output_dir.mkdir(parents=True, exist_ok=True)
        records: list[RenderedFrameRecord] = []
        for entry in payload["frames"]:
            if not isinstance(entry, dict):
                return None
            filename = entry.get("filename")
            storage_key = entry.get("storage_key")
            expected_sha = entry.get("sha256")
            expected_size = entry.get("size_bytes")
            ts = entry.get("timestamp")
            if (
                not isinstance(filename, str)
                or safe_input_filename(filename, default="") != filename
                or not isinstance(storage_key, str)
                or not _is_valid_task_key(
                    self._task_id, storage_key, required_subprefix="frames/rendered/"
                )
                or not isinstance(expected_sha, str)
                or not isinstance(expected_size, int)
                or not isinstance(ts, (int, float))
            ):
                return None

            local_path = output_dir / filename
            local_ok = False
            if local_path.is_file():
                digest, size = await asyncio.to_thread(sha256_file_sync, local_path)
                local_ok = digest == expected_sha and size == expected_size

            if not local_ok:
                img_bytes = await self._download_verified_bytes(
                    storage_key,
                    expected_sha256=expected_sha,
                    expected_size=expected_size,
                    required_subprefix="frames/rendered/",
                )
                if img_bytes is None:
                    return None
                await asyncio.to_thread(local_path.write_bytes, img_bytes)

            records.append(
                RenderedFrameRecord(
                    path=local_path,
                    timestamp=float(ts),
                    filename=filename,
                    sha256=expected_sha,
                    size_bytes=expected_size,
                    storage_key=storage_key,
                )
            )
        return records

    async def save_rendered_frames(
        self,
        fingerprint: str,
        items: list[SlideImage],
    ) -> list[RenderedFrameRecord]:
        await self._ensure_lease_active()
        records: list[RenderedFrameRecord] = []
        manifest_entries: list[dict[str, Any]] = []
        for index, item in enumerate(items):
            if item.timestamp is None:
                raise ValueError("видеокадр должен иметь timestamp для контрольной точки")
            digest, size = await asyncio.to_thread(sha256_file_sync, item.path)
            filename = safe_input_filename(item.path.name, default=f"frame-{index + 1:02d}.jpg")
            storage_key = task_frame_image_key(self._task_id, filename, digest)
            await self._storage.upload_file(item.path, storage_key)
            records.append(
                RenderedFrameRecord(
                    path=item.path,
                    timestamp=float(item.timestamp),
                    filename=filename,
                    sha256=digest,
                    size_bytes=size,
                    storage_key=storage_key,
                )
            )
            manifest_entries.append(
                {
                    "index": index,
                    "timestamp": float(item.timestamp),
                    "filename": filename,
                    "sha256": digest,
                    "size_bytes": size,
                    "storage_key": storage_key,
                }
            )

        payload = {
            "schema_version": VIDEO_CHECKPOINT_SCHEMA_VERSION,
            "stage": STAGE_FRAMES_RENDERED,
            "fingerprint": fingerprint,
            "frames": manifest_entries,
        }
        data = canonical_json_bytes(payload)
        manifest_digest = sha256_bytes(data)
        manifest_key = task_checkpoint_artifact_key(
            self._task_id, STAGE_FRAMES_RENDERED, RENDERED_MANIFEST_UNIT, manifest_digest
        )
        await self._upload_bytes(manifest_key, data)
        now = self._clock()
        checkpoint = TaskCheckpoint(
            task_id=self._task_id,
            stage=STAGE_FRAMES_RENDERED,
            unit_key=RENDERED_MANIFEST_UNIT,
            schema_version=VIDEO_CHECKPOINT_SCHEMA_VERSION,
            fingerprint=fingerprint,
            artifact_key=manifest_key,
            artifact_sha256=manifest_digest,
            artifact_size_bytes=len(data),
            created_at=now,
            updated_at=now,
        )
        await self._commit_checkpoint(checkpoint, include_usage=False)
        return records
