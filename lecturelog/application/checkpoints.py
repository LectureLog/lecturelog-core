from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import json
import logging
import os
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError

from lecturelog.application.durable_inputs import _is_storage_not_found
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.usage_accumulator import UsageAccumulator
from lecturelog.domain.checkpoints import (
    CHECKPOINTS_SCHEMA_VERSION,
    DECK_PAGES_PROCESSING_VERSION,
    DEFAULT_QUALITY_POLICY_VERSION,
    FINAL_STRUCTURE_PROCESSING_VERSION,
    LEGACY_SLIDE_MATCH_SECTIONS_PROCESSING_VERSION,
    LEGACY_SLIDE_MATCH_TOPICS_PROCESSING_VERSION,
    SECTION_PLAN_PROCESSING_VERSION,
    SECTION_RENDER_PROCESSING_VERSION,
    SLIDE_CATALOG_PROCESSING_VERSION,
    SLIDE_SEMANTIC_RECHECK_PROCESSING_VERSION,
    SLIDE_SEMANTIC_VERIFY_PROCESSING_VERSION,
    TOPIC_SUBSPLIT_PROCESSING_VERSION,
    TOPICS_PLAN_PROCESSING_VERSION,
    TRANSCRIPT_PROCESSING_VERSION,
    DeckPagesCheckpointRef,
    FinalStructureCheckpointRef,
    IndeterminateUnitRef,
    LegacySlideMatchSectionCheckpointRef,
    LegacySlideMatchTopicsCheckpointRef,
    RenderedSectionCheckpointRef,
    SectionPlanCheckpointRef,
    SlideCatalogBatchCheckpointRef,
    SlideSemanticRecheckCheckpointRef,
    SlideSemanticVerifyCheckpointRef,
    TaskCheckpoints,
    TopicsPlanCheckpointRef,
    TopicSubsplitCheckpointRef,
    TranscriptCheckpointRef,
    compute_plan_id,
    deck_page_image_checkpoint_key,
    deck_pages_checkpoint_key,
    final_structure_checkpoint_key,
    is_model_allowed,
    is_valid_checkpoint_key,
    legacy_slide_match_section_checkpoint_key,
    legacy_slide_match_topics_checkpoint_key,
    parse_srt_time,
    parse_task_checkpoints,
    rendered_section_checkpoint_key,
    section_plan_checkpoint_key,
    sha256_text,
    slide_catalog_batch_checkpoint_key,
    slide_semantic_recheck_checkpoint_key,
    slide_semantic_verify_checkpoint_key,
    task_checkpoints_prefix,
    topic_subsplit_checkpoint_key,
    topics_plan_checkpoint_key,
    transcript_checkpoint_key,
    validate_plan_boundaries,
    validate_rendered_section_content,
    validate_topic_sections,
    validate_topics_data,
)
from lecturelog.domain.durable_inputs import StoredArtifactRef, safe_input_filename
from lecturelog.domain.enums import PipelineStage
from lecturelog.domain.exceptions import TaskOwnershipLost
from lecturelog.domain.models import Task, TaskLease, Topic
from lecturelog.domain.ports import Storage, TaskRepository
from lecturelog.domain.slides import (
    SlideAsset,
    SlideCatalogEntry,
    SlidePlacement,
    TranscriptRepresentationInfo,
)
from lecturelog.infrastructure.srt import parse_ordered_cues

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _is_transient_db_error(exc: BaseException) -> bool:
    if isinstance(exc, (OperationalError, InterfaceError, OSError, TimeoutError)):
        return True
    return isinstance(exc, DBAPIError) and bool(getattr(exc, "connection_invalidated", False))


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


@dataclass(frozen=True)
class LoadedTranscript:
    srt_path: Path
    srt_content: str
    ref: TranscriptCheckpointRef


@dataclass(frozen=True)
class LoadedTopicsPlan:
    plan_id: str
    topics_data: list[dict[str, str]]
    ref: TopicsPlanCheckpointRef


@dataclass(frozen=True)
class LoadedTopicSubsplit:
    topic_index: int
    sections: list[dict[str, str]]
    ref: TopicSubsplitCheckpointRef


@dataclass(frozen=True)
class LoadedSectionPlan:
    plan_id: str
    topics_sections: list[list[dict[str, str]]]
    cue_ranges: list[tuple[int, int]] | None
    ref: SectionPlanCheckpointRef


@dataclass(frozen=True)
class LoadedRenderedSection:
    section_index: int
    title: str
    start: str
    end: str
    content: str
    ref: RenderedSectionCheckpointRef


@dataclass(frozen=True)
class LoadedFinalStructure:
    topics: list[Topic]
    slide_placements: tuple[SlidePlacement, ...]
    representation: TranscriptRepresentationInfo | None
    alignment_diagnostic: dict[str, Any] | None
    ref: FinalStructureCheckpointRef


@dataclass(frozen=True)
class LoadedDeckPages:
    assets: list[SlideAsset]
    ref: DeckPagesCheckpointRef


@dataclass(frozen=True)
class LoadedSlideCatalogBatch:
    work_unit: str
    entries: list[SlideCatalogEntry]
    ref: SlideCatalogBatchCheckpointRef


@dataclass(frozen=True)
class LoadedSlideSemanticVerify:
    slide_num: int
    decision: str
    raw_response: str
    first_verdict_section_id: int | None
    first_verdict_tier: str | None
    ref: SlideSemanticVerifyCheckpointRef


@dataclass(frozen=True)
class LoadedSlideSemanticRecheck:
    slide_num: int
    confirmed: bool
    raw_response: str
    ref: SlideSemanticRecheckCheckpointRef


@dataclass(frozen=True)
class LoadedLegacySlideMatchTopics:
    topic_slides: list[list[int]]
    ref: LegacySlideMatchTopicsCheckpointRef


@dataclass(frozen=True)
class LoadedLegacySlideMatchSection:
    topic_index: int
    mapping: dict[int, list[int]]
    ref: LegacySlideMatchSectionCheckpointRef


class TaskCheckpointSession:
    """Координатор двухфазного атомарного сохранения и чтения чекпоинтов текущей задачи.

    Протокол записи:
    1. Проверка действующей аренды владельца (`_ensure_lease_active`).
    2. Проверка полноты и инвариантов результата.
    3. Запись целого неизменяемого объекта в Storage под `tasks/<task_id>/checkpoints/`.
    4. Под `asyncio.Lock` атомарный `update_fenced` в БД (ссылка `checkpoints` +
       монотонный `progress_pct` + `usage` + fencing владельца).

    При временной недоступности БД повторяется только фиксация в БД (без повторной
    генерации и повторной заливки в Storage). При `TaskOwnershipLost` состояние
    мгновенно откатывается в памяти без повторов, а при удалённой задаче
    подчищаются stray-объекты.
    """

    def __init__(
        self,
        *,
        task: Task,
        repository: TaskRepository,
        storage: Storage,
        work_dir: Path,
        usage_accumulator: UsageAccumulator,
        progress_plan: ProgressPlan | None = None,
        lease: TaskLease | None = None,
        clock: Callable[[], datetime] = _utcnow,
        db_retry_attempts: int = 4,
        db_retry_base_delay_s: float = 0.2,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._task = task
        self._repo = repository
        self._storage = storage
        self._work_dir = work_dir
        self._staging_dir = work_dir / ".checkpoint_tmp"
        self._usage_acc = usage_accumulator
        self._progress_plan = progress_plan
        self._lease = lease
        self._clock = clock
        self._db_retry_attempts = max(1, int(db_retry_attempts))
        self._db_retry_base_delay_s = max(0.0, float(db_retry_base_delay_s))
        self._sleep = sleep
        self._state: TaskCheckpoints = parse_task_checkpoints(task.checkpoints)
        self._commit_lock = asyncio.Lock()

    @property
    def state(self) -> TaskCheckpoints:
        return self._state.model_copy(deep=True)

    def diagnostic_dict(self) -> dict[str, object]:
        return self._state.diagnostic_dict()

    def _now_iso(self) -> str:
        return self._clock().astimezone(UTC).isoformat()

    def _resolve_progress_pct(
        self,
        *,
        stage: PipelineStage | None,
        progress_pct: int | None,
        stage_progress_pct: int | None,
    ) -> int | None:
        if progress_pct is not None:
            return progress_pct
        if stage_progress_pct is not None and stage is not None and self._progress_plan is not None:
            return self._progress_plan.scale(stage, stage_progress_pct)
        return stage_progress_pct

    def _sync_usage(self) -> None:
        if any(k != "total" for k in self._usage_acc.usage) or not self._task.usage:
            self._usage_acc.compute_total()
            self._task.usage = copy.deepcopy(self._usage_acc.usage)

    async def _ensure_lease_active(self) -> None:
        if self._lease is None or not hasattr(self._repo, "is_lease_active"):
            return
        active = False
        for attempt in range(1, self._db_retry_attempts + 1):
            try:
                active = await self._repo.is_lease_active(
                    self._task.task_id,
                    owner_id=self._lease.owner_id,
                    lease_token=self._lease.lease_token,
                    now=self._clock(),
                )
                break
            except Exception as exc:
                if not _is_transient_db_error(exc) or attempt >= self._db_retry_attempts:
                    raise
                delay = self._db_retry_base_delay_s * (2 ** (attempt - 1))
                logger.warning(
                    "Временная недоступность БД при проверке аренды task=%s "
                    "(попытка %d/%d, повтор через %.2fс): %s",
                    self._task.task_id,
                    attempt,
                    self._db_retry_attempts,
                    delay,
                    exc,
                )
                await self._sleep(delay)
        if not active:
            raise TaskOwnershipLost(
                self._task.task_id,
                self._lease.owner_id,
                self._lease.lease_token,
            )

    async def _persist_once(self) -> None:
        if self._lease is not None and hasattr(self._repo, "update_fenced"):
            ok = await self._repo.update_fenced(
                self._task,
                owner_id=self._lease.owner_id,
                lease_token=self._lease.lease_token,
                now=self._clock(),
            )
            if not ok:
                raise TaskOwnershipLost(
                    self._task.task_id,
                    self._lease.owner_id,
                    self._lease.lease_token,
                )
            return
        await self._repo.update(self._task)

    async def _persist_with_retry(self) -> None:
        for attempt in range(1, self._db_retry_attempts + 1):
            try:
                await self._persist_once()
                return
            except TaskOwnershipLost:
                raise
            except Exception as exc:
                if not _is_transient_db_error(exc) or attempt >= self._db_retry_attempts:
                    raise
                delay = self._db_retry_base_delay_s * (2 ** (attempt - 1))
                logger.warning(
                    "Временная недоступность БД при фиксации чекпоинта task=%s "
                    "(попытка %d/%d, повтор через %.2fс без перегенерации): %s",
                    self._task.task_id,
                    attempt,
                    self._db_retry_attempts,
                    delay,
                    exc,
                )
                await self._sleep(delay)

    async def _cleanup_stray_if_deleted(self) -> None:
        try:
            existing = await self._repo.get(self._task.task_id)
        except Exception:  # noqa: BLE001
            return
        if existing is not None:
            # Задачу перехватил другой владелец — его чекпоинты не трогаем.
            return
        with contextlib.suppress(Exception):
            await self._storage.delete_prefix(task_checkpoints_prefix(self._task.task_id))

    async def _upload_bytes(self, key: str, data: bytes) -> tuple[str, int]:
        if not is_valid_checkpoint_key(self._task.task_id, key):
            raise ValueError(f"недопустимый ключ чекпоинта: {key!r}")
        digest = hashlib.sha256(data).hexdigest()
        size = len(data)
        self._staging_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self._staging_dir / f"up-{uuid4().hex}.tmp"
        try:
            await asyncio.to_thread(tmp_path.write_bytes, data)
            await self._storage.upload_file(tmp_path, key)
        finally:
            tmp_path.unlink(missing_ok=True)
        return digest, size

    async def _download_and_verify_bytes(
        self,
        ref: StoredArtifactRef,
        *,
        label: str,
    ) -> bytes | None:
        if not is_valid_checkpoint_key(self._task.task_id, ref.key):
            logger.warning(
                "Отклонён ключ чекпоинта %s вне пространства task=%s",
                label,
                self._task.task_id,
            )
            return None
        self._staging_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self._staging_dir / f"dl-{uuid4().hex}.tmp"
        try:
            try:
                await self._storage.download_file(ref.key, tmp_path)
            except Exception as exc:
                if _is_storage_not_found(exc):
                    logger.warning(
                        "Объект чекпоинта %s для task=%s не найден (404), пересобираем",
                        label,
                        self._task.task_id,
                    )
                    return None
                # Недоступность хранилища (не 404) не разрешает бесконтрольную перегенерацию.
                raise
            data = await asyncio.to_thread(tmp_path.read_bytes)
        finally:
            tmp_path.unlink(missing_ok=True)

        if len(data) != ref.size_bytes or hashlib.sha256(data).hexdigest() != ref.sha256:
            logger.warning(
                "Повреждённый чекпоинт %s для task=%s (несовпадение SHA-256/размера), пересобираем",
                label,
                self._task.task_id,
            )
            return None
        return data

    async def _download_and_verify_json(
        self,
        ref: StoredArtifactRef,
        *,
        label: str,
        expected_kind: str,
        expected_fingerprint: str,
        expected_srt_sha256: str | None = None,
        expected_plan_id: str | None = None,
    ) -> dict[str, Any] | None:
        data = await self._download_and_verify_bytes(ref, label=label)
        if data is None:
            return None
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.warning(
                "Повреждённый JSON чекпоинта %s для task=%s (%s), пересобираем",
                label,
                self._task.task_id,
                exc,
            )
            return None
        if not isinstance(payload, dict):
            logger.warning(
                "Чекпоинт %s для task=%s не является JSON-объектом", label, self._task.task_id
            )
            return None
        if payload.get("schema_version") != CHECKPOINTS_SCHEMA_VERSION:
            return None
        if payload.get("kind") != expected_kind:
            return None
        if payload.get("task_id") != self._task.task_id:
            logger.warning(
                "Несовпадение task_id внутри чекпоинта %s для task=%s, отклоняем",
                label,
                self._task.task_id,
            )
            return None
        if payload.get("fingerprint") != expected_fingerprint:
            return None
        if expected_srt_sha256 is not None and payload.get("srt_sha256") != expected_srt_sha256:
            return None
        if expected_plan_id is not None and payload.get("plan_id") != expected_plan_id:
            return None
        return payload

    async def _commit_state(
        self,
        mutate_fn: Callable[[TaskCheckpoints], None],
        *,
        stage: PipelineStage | None = None,
        progress_pct: int | None = None,
        stage_progress_pct: int | None = None,
    ) -> None:
        target_progress = self._resolve_progress_pct(
            stage=stage,
            progress_pct=progress_pct,
            stage_progress_pct=stage_progress_pct,
        )
        async with self._commit_lock:
            prev_state = self._state.model_copy(deep=True)
            prev_checkpoints = copy.deepcopy(self._task.checkpoints)
            prev_progress = self._task.progress_pct
            prev_stage = self._task.stage
            prev_usage = copy.deepcopy(self._task.usage)

            try:
                mutate_fn(self._state)
                self._task.checkpoints = self._state.model_dump(mode="json")
                if stage is not None:
                    self._task.stage = stage
                if target_progress is not None:
                    self._task.progress_pct = max(self._task.progress_pct, target_progress)
                self._sync_usage()
                await self._persist_with_retry()
            except TaskOwnershipLost:
                self._state = prev_state
                self._task.checkpoints = prev_checkpoints
                self._task.progress_pct = prev_progress
                self._task.stage = prev_stage
                self._task.usage = prev_usage
                await self._cleanup_stray_if_deleted()
                raise
            except BaseException:
                self._state = prev_state
                self._task.checkpoints = prev_checkpoints
                self._task.progress_pct = prev_progress
                self._task.stage = prev_stage
                self._task.usage = prev_usage
                raise

    # ── Transcript ────────────────────────────────────────────────────────

    async def load_transcript(
        self,
        *,
        fingerprint: str,
        target_path: Path,
        processing_version: str = TRANSCRIPT_PROCESSING_VERSION,
    ) -> LoadedTranscript | None:
        ref = self._state.transcript
        if ref is None:
            return None
        if (
            ref.schema_version != CHECKPOINTS_SCHEMA_VERSION
            or ref.processing_version != processing_version
            or ref.fingerprint != fingerprint
        ):
            return None
        data = await self._download_and_verify_bytes(ref.artifact, label="transcript")
        if data is None:
            return None
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            logger.warning("Повреждённая UTF-8 кодировка транскрипта task=%s", self._task.task_id)
            return None
        if not text.strip():
            return None
        if sha256_text(text) != ref.srt_sha256:
            return None
        if len(parse_ordered_cues(text)) != ref.cue_count:
            return None

        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = target_path.parent / f".{target_path.name}.{uuid4().hex}.tmp"
        try:
            await asyncio.to_thread(tmp_target.write_text, text, encoding="utf-8")
            await asyncio.to_thread(os.replace, tmp_target, target_path)
        except BaseException:
            tmp_target.unlink(missing_ok=True)
            raise
        return LoadedTranscript(srt_path=target_path, srt_content=text, ref=ref)

    async def save_transcript(
        self,
        *,
        srt_path: Path,
        fingerprint: str,
        transcribe_provider: str | None = None,
        transcribe_model: str | None = None,
        processing_version: str = TRANSCRIPT_PROCESSING_VERSION,
        stage: PipelineStage | None = PipelineStage.TRANSCRIBE,
        progress_pct: int | None = None,
        stage_progress_pct: int | None = 100,
    ) -> TranscriptCheckpointRef:
        await self._ensure_lease_active()
        if not srt_path.is_file():
            raise ValueError("файл транскрипта отсутствует перед сохранением чекпоинта")
        text = await asyncio.to_thread(srt_path.read_text, encoding="utf-8")
        if not text.strip():
            raise ValueError("пустой транскрипт не может быть сохранён как чекпоинт")
        data = text.encode("utf-8")
        srt_sha256 = hashlib.sha256(data).hexdigest()
        cue_count = len(parse_ordered_cues(text))
        key = transcript_checkpoint_key(self._task.task_id, srt_sha256)
        digest, size = await self._upload_bytes(key, data)
        ref = TranscriptCheckpointRef(
            schema_version=CHECKPOINTS_SCHEMA_VERSION,
            processing_version=processing_version,
            fingerprint=fingerprint,
            srt_sha256=srt_sha256,
            cue_count=cue_count,
            transcribe_provider=transcribe_provider,
            transcribe_model=transcribe_model,
            artifact=StoredArtifactRef(
                key=key,
                filename="transcript.srt",
                sha256=digest,
                size_bytes=size,
            ),
            created_at=self._now_iso(),
        )

        def _mutate(state: TaskCheckpoints) -> None:
            prev_srt_sha = state.transcript.srt_sha256 if state.transcript is not None else None
            state.transcript = ref
            if (prev_srt_sha is not None and prev_srt_sha != srt_sha256) or (
                state.topics_plan is not None and state.topics_plan.srt_sha256 != srt_sha256
            ):
                state.topics_plan = None
                state.topic_subsplits = {}
                state.section_plan = None
                state.rendered_sections = {}
                state.final_structure = None
                state.slide_semantic_verifications = {}
                state.slide_semantic_rechecks = {}
                state.legacy_slide_match_topics = None
                state.legacy_slide_match_sections = {}

        await self._commit_state(
            _mutate,
            stage=stage,
            progress_pct=progress_pct,
            stage_progress_pct=stage_progress_pct,
        )
        return ref

    # ── Topics Plan (Stage 1) ─────────────────────────────────────────────

    async def load_topics_plan(
        self,
        *,
        fingerprint: str,
        srt_sha256: str,
        allowed_models: Sequence[str],
        processing_version: str = TOPICS_PLAN_PROCESSING_VERSION,
    ) -> LoadedTopicsPlan | None:
        ref = self._state.topics_plan
        if ref is None:
            return None
        if (
            ref.schema_version != CHECKPOINTS_SCHEMA_VERSION
            or ref.processing_version != processing_version
            or ref.fingerprint != fingerprint
            or ref.srt_sha256 != srt_sha256
            or not is_model_allowed(ref.model, allowed_models)
        ):
            return None
        payload = await self._download_and_verify_json(
            ref.artifact,
            label="topics_plan",
            expected_kind="topics_plan",
            expected_fingerprint=fingerprint,
            expected_srt_sha256=srt_sha256,
            expected_plan_id=ref.plan_id,
        )
        if payload is None:
            return None
        if not is_model_allowed(payload.get("model"), allowed_models):
            return None
        try:
            topics_data = validate_topics_data(payload.get("topics"))
        except ValueError as exc:
            logger.warning(
                "Невалидный topics_plan task=%s (%s), пересобираем", self._task.task_id, exc
            )
            return None
        if len(topics_data) != ref.topic_count:
            return None
        if compute_plan_id(fingerprint, topics_data) != ref.plan_id:
            return None
        return LoadedTopicsPlan(plan_id=ref.plan_id, topics_data=topics_data, ref=ref)

    async def save_topics_plan(
        self,
        *,
        plan_id: str,
        fingerprint: str,
        srt_sha256: str,
        topics_data: Sequence[dict[str, Any]],
        model: str | None = None,
        effort: str | None = None,
        quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
        processing_version: str = TOPICS_PLAN_PROCESSING_VERSION,
        stage: PipelineStage | None = PipelineStage.STRUCTURIZE,
        progress_pct: int | None = None,
        stage_progress_pct: int | None = 10,
    ) -> TopicsPlanCheckpointRef:
        await self._ensure_lease_active()
        validated = validate_topics_data(list(topics_data))
        expected_plan_id = compute_plan_id(fingerprint, validated)
        if plan_id != expected_plan_id:
            raise ValueError(
                f"plan_id ({plan_id}) не соответствует отпечатку и темам ({expected_plan_id})"
            )
        envelope = {
            "schema_version": CHECKPOINTS_SCHEMA_VERSION,
            "kind": "topics_plan",
            "processing_version": processing_version,
            "task_id": self._task.task_id,
            "plan_id": plan_id,
            "fingerprint": fingerprint,
            "srt_sha256": srt_sha256,
            "model": model,
            "effort": effort,
            "quality_policy_version": quality_policy_version,
            "topics": validated,
        }
        payload_bytes = _canonical_json_bytes(envelope)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        key = topics_plan_checkpoint_key(self._task.task_id, plan_id, payload_sha)
        digest, size = await self._upload_bytes(key, payload_bytes)
        ref = TopicsPlanCheckpointRef(
            schema_version=CHECKPOINTS_SCHEMA_VERSION,
            processing_version=processing_version,
            plan_id=plan_id,
            fingerprint=fingerprint,
            srt_sha256=srt_sha256,
            topic_count=len(validated),
            model=model,
            effort=effort,
            quality_policy_version=quality_policy_version,
            artifact=StoredArtifactRef(
                key=key,
                filename=f"{payload_sha}.json",
                sha256=digest,
                size_bytes=size,
            ),
            created_at=self._now_iso(),
        )

        def _mutate(state: TaskCheckpoints) -> None:
            state.topics_plan = ref
            state.topic_subsplits = {
                idx_key: item
                for idx_key, item in state.topic_subsplits.items()
                if item.plan_id == plan_id
            }
            if state.section_plan is not None and state.section_plan.plan_id != plan_id:
                state.section_plan = None
            state.rendered_sections = {
                idx_key: item
                for idx_key, item in state.rendered_sections.items()
                if item.plan_id == plan_id
            }
            if state.final_structure is not None and state.final_structure.plan_id != plan_id:
                state.final_structure = None
            state.slide_semantic_verifications = {
                k: item
                for k, item in state.slide_semantic_verifications.items()
                if item.plan_id == plan_id
            }
            state.slide_semantic_rechecks = {
                k: item
                for k, item in state.slide_semantic_rechecks.items()
                if item.plan_id == plan_id
            }
            if (
                state.legacy_slide_match_topics is not None
                and state.legacy_slide_match_topics.plan_id != plan_id
            ):
                state.legacy_slide_match_topics = None
            state.legacy_slide_match_sections = {
                k: item
                for k, item in state.legacy_slide_match_sections.items()
                if item.plan_id == plan_id
            }

        await self._commit_state(
            _mutate,
            stage=stage,
            progress_pct=progress_pct,
            stage_progress_pct=stage_progress_pct,
        )
        return ref

    # ── Topic Subsplit (Stage 2 per topic) ────────────────────────────────

    async def load_topic_subsplit(
        self,
        *,
        plan_id: str,
        topic_index: int,
        fingerprint: str,
        srt_sha256: str,
        allowed_models: Sequence[str],
        processing_version: str = TOPIC_SUBSPLIT_PROCESSING_VERSION,
    ) -> LoadedTopicSubsplit | None:
        ref = self._state.topic_subsplits.get(str(topic_index))
        if ref is None:
            return None
        if (
            ref.schema_version != CHECKPOINTS_SCHEMA_VERSION
            or ref.processing_version != processing_version
            or ref.plan_id != plan_id
            or ref.topic_index != topic_index
            or ref.fingerprint != fingerprint
            or ref.srt_sha256 != srt_sha256
            or not is_model_allowed(ref.model, allowed_models)
        ):
            return None
        payload = await self._download_and_verify_json(
            ref.artifact,
            label=f"topic_subsplit[{topic_index}]",
            expected_kind="topic_subsplit",
            expected_fingerprint=fingerprint,
            expected_srt_sha256=srt_sha256,
            expected_plan_id=plan_id,
        )
        if payload is None:
            return None
        if payload.get("topic_index") != topic_index:
            return None
        if not is_model_allowed(payload.get("model"), allowed_models):
            return None
        try:
            sections = validate_topic_sections(payload.get("sections"))
        except ValueError as exc:
            logger.warning(
                "Невалидный topic_subsplit[%d] task=%s (%s), пересобираем",
                topic_index,
                self._task.task_id,
                exc,
            )
            return None
        if len(sections) != ref.section_count:
            return None
        return LoadedTopicSubsplit(topic_index=topic_index, sections=sections, ref=ref)

    async def save_topic_subsplit(
        self,
        *,
        plan_id: str,
        topic_index: int,
        fingerprint: str,
        srt_sha256: str,
        sections: Sequence[dict[str, Any]],
        model: str | None = None,
        effort: str | None = None,
        quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
        fallback_used: bool = False,
        processing_version: str = TOPIC_SUBSPLIT_PROCESSING_VERSION,
        stage: PipelineStage | None = PipelineStage.STRUCTURIZE,
        progress_pct: int | None = None,
        stage_progress_pct: int | None = None,
    ) -> TopicSubsplitCheckpointRef:
        await self._ensure_lease_active()
        validated = validate_topic_sections(list(sections))
        envelope = {
            "schema_version": CHECKPOINTS_SCHEMA_VERSION,
            "kind": "topic_subsplit",
            "processing_version": processing_version,
            "task_id": self._task.task_id,
            "plan_id": plan_id,
            "topic_index": int(topic_index),
            "fingerprint": fingerprint,
            "srt_sha256": srt_sha256,
            "model": model,
            "effort": effort,
            "quality_policy_version": quality_policy_version,
            "fallback_used": bool(fallback_used),
            "sections": validated,
        }
        payload_bytes = _canonical_json_bytes(envelope)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        key = topic_subsplit_checkpoint_key(self._task.task_id, plan_id, topic_index, payload_sha)
        digest, size = await self._upload_bytes(key, payload_bytes)
        ref = TopicSubsplitCheckpointRef(
            schema_version=CHECKPOINTS_SCHEMA_VERSION,
            processing_version=processing_version,
            plan_id=plan_id,
            topic_index=int(topic_index),
            fingerprint=fingerprint,
            srt_sha256=srt_sha256,
            section_count=len(validated),
            model=model,
            effort=effort,
            quality_policy_version=quality_policy_version,
            fallback_used=bool(fallback_used),
            artifact=StoredArtifactRef(
                key=key,
                filename=f"topic_{topic_index}_{payload_sha}.json",
                sha256=digest,
                size_bytes=size,
            ),
            created_at=self._now_iso(),
        )

        def _mutate(state: TaskCheckpoints) -> None:
            if state.topics_plan is not None and state.topics_plan.plan_id != plan_id:
                raise ValueError(
                    f"несовместимый plan_id={plan_id} при плане {state.topics_plan.plan_id}"
                )
            state.topic_subsplits[str(topic_index)] = ref
            state.section_plan = None
            state.final_structure = None

        await self._commit_state(
            _mutate,
            stage=stage,
            progress_pct=progress_pct,
            stage_progress_pct=stage_progress_pct,
        )
        return ref

    # ── Verified Section Plan (after snap + boundary validation) ──────────

    async def load_section_plan(
        self,
        *,
        plan_id: str,
        fingerprint: str,
        srt_sha256: str,
        cue_count: int,
        expected_topic_count: int | None = None,
        processing_version: str = SECTION_PLAN_PROCESSING_VERSION,
    ) -> LoadedSectionPlan | None:
        ref = self._state.section_plan
        if ref is None:
            return None
        if (
            ref.schema_version != CHECKPOINTS_SCHEMA_VERSION
            or ref.processing_version != processing_version
            or ref.plan_id != plan_id
            or ref.fingerprint != fingerprint
            or ref.srt_sha256 != srt_sha256
            or ref.cue_count != cue_count
        ):
            return None
        if expected_topic_count is not None and ref.topic_count != expected_topic_count:
            return None
        payload = await self._download_and_verify_json(
            ref.artifact,
            label="section_plan",
            expected_kind="section_plan",
            expected_fingerprint=fingerprint,
            expected_srt_sha256=srt_sha256,
            expected_plan_id=plan_id,
        )
        if payload is None:
            return None
        if payload.get("cue_count") != cue_count:
            return None

        raw_ranges = payload.get("cue_ranges")
        cue_ranges: list[tuple[int, int]] | None
        if raw_ranges is None:
            cue_ranges = None
        elif isinstance(raw_ranges, list):
            try:
                cue_ranges = [(int(pair[0]), int(pair[1])) for pair in raw_ranges]
            except (TypeError, ValueError, IndexError):
                return None
        else:
            return None

        try:
            validated_topics_sections = validate_plan_boundaries(
                payload.get("topics_sections"),
                cue_ranges,
                cue_count,
            )
        except (ValueError, TypeError) as exc:
            logger.warning(
                "Невалидный section_plan task=%s (%s), пересобираем",
                self._task.task_id,
                exc,
            )
            return None
        if len(validated_topics_sections) != ref.topic_count:
            return None
        if sum(len(sections) for sections in validated_topics_sections) != ref.section_count:
            return None
        return LoadedSectionPlan(
            plan_id=plan_id,
            topics_sections=validated_topics_sections,
            cue_ranges=cue_ranges,
            ref=ref,
        )

    async def save_section_plan(
        self,
        *,
        plan_id: str,
        fingerprint: str,
        srt_sha256: str,
        topics_sections: Sequence[Sequence[dict[str, Any]]],
        cue_ranges: Sequence[tuple[int, int]] | None,
        cue_count: int,
        processing_version: str = SECTION_PLAN_PROCESSING_VERSION,
        stage: PipelineStage | None = PipelineStage.STRUCTURIZE,
        progress_pct: int | None = None,
        stage_progress_pct: int | None = 30,
    ) -> SectionPlanCheckpointRef:
        await self._ensure_lease_active()
        validated = validate_plan_boundaries(topics_sections, cue_ranges, cue_count)
        serialized_ranges = (
            [[int(first), int(last)] for first, last in cue_ranges]
            if cue_ranges is not None
            else None
        )
        envelope = {
            "schema_version": CHECKPOINTS_SCHEMA_VERSION,
            "kind": "section_plan",
            "processing_version": processing_version,
            "task_id": self._task.task_id,
            "plan_id": plan_id,
            "fingerprint": fingerprint,
            "srt_sha256": srt_sha256,
            "cue_count": int(cue_count),
            "topics_sections": validated,
            "cue_ranges": serialized_ranges,
        }
        payload_bytes = _canonical_json_bytes(envelope)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        key = section_plan_checkpoint_key(self._task.task_id, plan_id, payload_sha)
        digest, size = await self._upload_bytes(key, payload_bytes)
        ref = SectionPlanCheckpointRef(
            schema_version=CHECKPOINTS_SCHEMA_VERSION,
            processing_version=processing_version,
            plan_id=plan_id,
            fingerprint=fingerprint,
            srt_sha256=srt_sha256,
            topic_count=len(validated),
            section_count=sum(len(sections) for sections in validated),
            cue_count=int(cue_count),
            artifact=StoredArtifactRef(
                key=key,
                filename=f"{payload_sha}.json",
                sha256=digest,
                size_bytes=size,
            ),
            created_at=self._now_iso(),
        )

        def _mutate(state: TaskCheckpoints) -> None:
            if state.topics_plan is not None and state.topics_plan.plan_id != plan_id:
                raise ValueError(
                    f"несовместимый plan_id={plan_id} при плане {state.topics_plan.plan_id}"
                )
            if state.section_plan is not None and state.section_plan.fingerprint != fingerprint:
                state.final_structure = None
            state.section_plan = ref

        await self._commit_state(
            _mutate,
            stage=stage,
            progress_pct=progress_pct,
            stage_progress_pct=stage_progress_pct,
        )
        return ref

    # ── Indeterminate outcomes & shared attempt budget ────────────────────

    def get_indeterminate_attempts(self, *, stage: str, work_unit: str) -> int:
        key = f"{stage}:{work_unit}"
        entry = self._state.indeterminate_units.get(key)
        return int(entry.attempts) if entry is not None else 0

    async def record_indeterminate_unit(
        self,
        *,
        stage: str,
        work_unit: str,
        reason: str,
        attempts_delta: int = 1,
        model: str | None = None,
        effort: str | None = None,
    ) -> IndeterminateUnitRef:
        await self._ensure_lease_active()
        key = f"{stage}:{work_unit}"
        delta = max(1, int(attempts_delta))
        created_ref: list[IndeterminateUnitRef] = []

        def _mutate(state: TaskCheckpoints) -> None:
            existing = state.indeterminate_units.get(key)
            prev_attempts = existing.attempts if existing is not None else 0
            ref = IndeterminateUnitRef(
                stage=stage,
                work_unit=work_unit,
                attempts=prev_attempts + delta,
                reason=reason,
                model=model,
                effort=effort,
                updated_at=self._now_iso(),
            )
            state.indeterminate_units[key] = ref
            created_ref.clear()
            created_ref.append(ref)

        await self._commit_state(_mutate)
        return created_ref[0]

    # ── Rendered Section (Stage 4 per section, before slide markers) ──────

    async def load_rendered_section(
        self,
        *,
        plan_id: str,
        section_index: int,
        fingerprint: str,
        srt_sha256: str,
        allowed_models: Sequence[str],
        processing_version: str = SECTION_RENDER_PROCESSING_VERSION,
    ) -> LoadedRenderedSection | None:
        ref = self._state.rendered_sections.get(str(section_index))
        if ref is None:
            return None
        if (
            ref.schema_version != CHECKPOINTS_SCHEMA_VERSION
            or ref.processing_version != processing_version
            or ref.plan_id != plan_id
            or ref.section_index != section_index
            or ref.fingerprint != fingerprint
            or ref.srt_sha256 != srt_sha256
            or not is_model_allowed(ref.model, allowed_models)
        ):
            return None
        payload = await self._download_and_verify_json(
            ref.artifact,
            label=f"rendered_section[{section_index}]",
            expected_kind="rendered_section",
            expected_fingerprint=fingerprint,
            expected_srt_sha256=srt_sha256,
            expected_plan_id=plan_id,
        )
        if payload is None:
            return None
        if payload.get("section_index") != section_index:
            return None
        if not is_model_allowed(payload.get("model"), allowed_models):
            return None
        try:
            content = validate_rendered_section_content(payload.get("content"))
        except ValueError as exc:
            logger.warning(
                "Невалидный rendered_section[%d] task=%s (%s), пересобираем",
                section_index,
                self._task.task_id,
                exc,
            )
            return None
        if sha256_text(content) != ref.content_sha256:
            return None
        title = payload.get("title")
        start = payload.get("start")
        end = payload.get("end")
        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(start, str)
            or not start.strip()
            or not isinstance(end, str)
            or not end.strip()
        ):
            return None
        return LoadedRenderedSection(
            section_index=section_index,
            title=title.strip(),
            start=start.strip(),
            end=end.strip(),
            content=content,
            ref=ref,
        )

    async def save_rendered_section(
        self,
        *,
        plan_id: str,
        section_index: int,
        fingerprint: str,
        srt_sha256: str,
        title: str,
        start: str,
        end: str,
        content: str,
        model: str | None = None,
        effort: str | None = None,
        quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
        processing_version: str = SECTION_RENDER_PROCESSING_VERSION,
        stage: PipelineStage | None = PipelineStage.STRUCTURIZE,
        progress_pct: int | None = None,
        stage_progress_pct: int | None = None,
    ) -> RenderedSectionCheckpointRef:
        await self._ensure_lease_active()
        cleaned_content = validate_rendered_section_content(content)
        if not isinstance(title, str) or not title.strip():
            raise ValueError("отсутствует заголовок раздела")
        content_sha = sha256_text(cleaned_content)
        envelope = {
            "schema_version": CHECKPOINTS_SCHEMA_VERSION,
            "kind": "rendered_section",
            "processing_version": processing_version,
            "task_id": self._task.task_id,
            "plan_id": plan_id,
            "section_index": int(section_index),
            "fingerprint": fingerprint,
            "srt_sha256": srt_sha256,
            "title": title.strip(),
            "start": str(start).strip(),
            "end": str(end).strip(),
            "content": cleaned_content,
            "model": model,
            "effort": effort,
            "quality_policy_version": quality_policy_version,
        }
        payload_bytes = _canonical_json_bytes(envelope)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        key = rendered_section_checkpoint_key(
            self._task.task_id, plan_id, section_index, payload_sha
        )
        digest, size = await self._upload_bytes(key, payload_bytes)
        ref = RenderedSectionCheckpointRef(
            schema_version=CHECKPOINTS_SCHEMA_VERSION,
            processing_version=processing_version,
            plan_id=plan_id,
            section_index=int(section_index),
            fingerprint=fingerprint,
            srt_sha256=srt_sha256,
            content_sha256=content_sha,
            model=model,
            effort=effort,
            quality_policy_version=quality_policy_version,
            artifact=StoredArtifactRef(
                key=key,
                filename=f"section_{section_index}_{payload_sha}.json",
                sha256=digest,
                size_bytes=size,
            ),
            created_at=self._now_iso(),
        )

        def _mutate(state: TaskCheckpoints) -> None:
            if state.topics_plan is not None and state.topics_plan.plan_id != plan_id:
                raise ValueError(
                    f"несовместимый plan_id={plan_id} при плане {state.topics_plan.plan_id}"
                )
            state.rendered_sections[str(section_index)] = ref
            state.indeterminate_units.pop(f"render:section:{section_index}", None)
            state.final_structure = None

        await self._commit_state(
            _mutate,
            stage=stage,
            progress_pct=progress_pct,
            stage_progress_pct=stage_progress_pct,
        )
        return ref

    # ── Final Structure (with slide markers, before cut / export / upload) ─

    @staticmethod
    def _validate_final_topics(raw_topics: Any) -> list[Topic]:
        if not isinstance(raw_topics, list) or not raw_topics:
            raise ValueError("final_structure должен содержать непустой список тем")
        topics: list[Topic] = []
        total_sections = 0
        for t_idx, item in enumerate(raw_topics):
            topic = Topic.model_validate(item)
            if not topic.title.strip():
                raise ValueError(f"topic[{t_idx}]: пустой заголовок")
            if parse_srt_time(topic.end) <= parse_srt_time(topic.start):
                raise ValueError(f"topic[{t_idx}]: end <= start")
            for s_idx, sec in enumerate(topic.sections):
                if not sec.title.strip():
                    raise ValueError(f"topic[{t_idx}].section[{s_idx}]: пустой заголовок")
                if parse_srt_time(sec.end) <= parse_srt_time(sec.start):
                    raise ValueError(f"topic[{t_idx}].section[{s_idx}]: end <= start")
                validate_rendered_section_content(sec.content)
                total_sections += 1
            topics.append(topic)
        if total_sections == 0:
            raise ValueError("final_structure не содержит ни одного раздела")
        return topics

    async def load_final_structure(
        self,
        *,
        fingerprint: str,
        srt_sha256: str,
        media_kind: str,
        slides_origin: str,
        plan_id: str | None = None,
        processing_version: str = FINAL_STRUCTURE_PROCESSING_VERSION,
    ) -> LoadedFinalStructure | None:
        ref = self._state.final_structure
        if ref is None:
            return None
        if (
            ref.schema_version != CHECKPOINTS_SCHEMA_VERSION
            or ref.processing_version != processing_version
            or ref.fingerprint != fingerprint
            or ref.srt_sha256 != srt_sha256
            or ref.media_kind != media_kind
            or ref.slides_origin != slides_origin
        ):
            return None
        if plan_id is not None and ref.plan_id is not None and ref.plan_id != plan_id:
            return None
        payload = await self._download_and_verify_json(
            ref.artifact,
            label="final_structure",
            expected_kind="final_structure",
            expected_fingerprint=fingerprint,
            expected_srt_sha256=srt_sha256,
            expected_plan_id=ref.plan_id,
        )
        if payload is None:
            return None
        if payload.get("media_kind") != media_kind or payload.get("slides_origin") != slides_origin:
            return None
        try:
            topics = self._validate_final_topics(payload.get("topics"))
        except (ValueError, TypeError) as exc:
            logger.warning(
                "Невалидный final_structure task=%s (%s), пересобираем",
                self._task.task_id,
                exc,
            )
            return None
        if len(topics) != ref.topic_count:
            return None
        if sum(len(t.sections) for t in topics) != ref.section_count:
            return None

        raw_placements = payload.get("slide_placements") or []
        if not isinstance(raw_placements, list):
            return None
        try:
            placements = tuple(SlidePlacement(**item) for item in raw_placements)
        except (TypeError, ValueError):
            return None

        raw_rep = payload.get("representation")
        representation: TranscriptRepresentationInfo | None = None
        if isinstance(raw_rep, dict):
            try:
                representation = TranscriptRepresentationInfo(
                    version=str(raw_rep["version"]),
                    fingerprint=str(raw_rep["fingerprint"]),
                    compact_enabled=bool(raw_rep["compact_enabled"]),
                    prompt_versions={
                        str(k): str(v) for k, v in dict(raw_rep["prompt_versions"]).items()
                    },
                    source_srt_sha256=str(raw_rep["source_srt_sha256"]),
                    cue_count=int(raw_rep["cue_count"]),
                )
            except (KeyError, TypeError, ValueError):
                return None

        raw_diag = payload.get("alignment_diagnostic")
        alignment_diagnostic = raw_diag if isinstance(raw_diag, dict) else None

        return LoadedFinalStructure(
            topics=topics,
            slide_placements=placements,
            representation=representation,
            alignment_diagnostic=alignment_diagnostic,
            ref=ref,
        )

    async def save_final_structure(
        self,
        *,
        fingerprint: str,
        srt_sha256: str,
        media_kind: str,
        slides_origin: str,
        topics: Sequence[Topic],
        slide_placements: Sequence[SlidePlacement] = (),
        representation: TranscriptRepresentationInfo | None = None,
        alignment_diagnostic: dict[str, Any] | None = None,
        plan_id: str | None = None,
        processing_version: str = FINAL_STRUCTURE_PROCESSING_VERSION,
        stage: PipelineStage | None = PipelineStage.STRUCTURIZE,
        progress_pct: int | None = None,
        stage_progress_pct: int | None = 100,
    ) -> FinalStructureCheckpointRef:
        await self._ensure_lease_active()
        validated_topics = self._validate_final_topics(
            [topic.model_dump(mode="json") for topic in topics]
        )
        envelope = {
            "schema_version": CHECKPOINTS_SCHEMA_VERSION,
            "kind": "final_structure",
            "processing_version": processing_version,
            "task_id": self._task.task_id,
            "plan_id": plan_id,
            "fingerprint": fingerprint,
            "srt_sha256": srt_sha256,
            "media_kind": media_kind,
            "slides_origin": slides_origin,
            "topics": [topic.model_dump(mode="json") for topic in validated_topics],
            "slide_placements": [asdict(item) for item in slide_placements],
            "representation": representation.to_dict() if representation is not None else None,
            "alignment_diagnostic": alignment_diagnostic,
        }
        payload_bytes = _canonical_json_bytes(envelope)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        key = final_structure_checkpoint_key(self._task.task_id, payload_sha)
        digest, size = await self._upload_bytes(key, payload_bytes)
        ref = FinalStructureCheckpointRef(
            schema_version=CHECKPOINTS_SCHEMA_VERSION,
            processing_version=processing_version,
            plan_id=plan_id,
            fingerprint=fingerprint,
            srt_sha256=srt_sha256,
            media_kind=media_kind,
            slides_origin=slides_origin,
            topic_count=len(validated_topics),
            section_count=sum(len(t.sections) for t in validated_topics),
            artifact=StoredArtifactRef(
                key=key,
                filename=f"{payload_sha}.json",
                sha256=digest,
                size_bytes=size,
            ),
            created_at=self._now_iso(),
        )

        def _mutate(state: TaskCheckpoints) -> None:
            state.final_structure = ref

        await self._commit_state(
            _mutate,
            stage=stage,
            progress_pct=progress_pct,
            stage_progress_pct=stage_progress_pct,
        )
        return ref

    # ── Deck Rendered Pages (independent of transcript & plan) ────────────

    async def load_deck_pages(
        self,
        *,
        fingerprint: str,
        deck_sha256: str,
        output_dir: Path,
        processing_version: str = DECK_PAGES_PROCESSING_VERSION,
    ) -> LoadedDeckPages | None:
        ref = self._state.deck_pages
        if ref is None:
            return None
        if (
            ref.schema_version != CHECKPOINTS_SCHEMA_VERSION
            or ref.processing_version != processing_version
            or ref.fingerprint != fingerprint
            or ref.deck_sha256 != deck_sha256
        ):
            return None
        payload = await self._download_and_verify_json(
            ref.artifact,
            label="deck_pages",
            expected_kind="deck_pages",
            expected_fingerprint=fingerprint,
            expected_srt_sha256=None,
            expected_plan_id=None,
        )
        if payload is None or payload.get("deck_sha256") != deck_sha256:
            return None
        raw_pages = payload.get("pages")
        if not isinstance(raw_pages, list) or len(raw_pages) != ref.page_count or not raw_pages:
            return None
        output_dir.mkdir(parents=True, exist_ok=True)
        assets: list[SlideAsset] = []
        for idx, item in enumerate(raw_pages, start=1):
            if not isinstance(item, dict):
                return None
            slide_num = item.get("slide_num")
            filename = item.get("filename")
            key = item.get("storage_key")
            expected_sha = item.get("sha256")
            expected_size = item.get("size_bytes")
            extracted_text = item.get("extracted_text")
            text_quality = item.get("native_text_quality")
            if (
                isinstance(slide_num, bool)
                or slide_num != idx
                or not isinstance(filename, str)
                or safe_input_filename(filename, default="") != filename
                or not isinstance(key, str)
                or not is_valid_checkpoint_key(self._task.task_id, key)
                or not isinstance(expected_sha, str)
                or not isinstance(expected_size, int)
                or isinstance(expected_size, bool)
                or expected_size <= 0
                or not isinstance(extracted_text, str)
                or text_quality not in {"good", "sparse", "none"}
            ):
                return None
            local_path = output_dir / filename
            local_ok = False
            if local_path.is_file():
                existing_bytes = await asyncio.to_thread(local_path.read_bytes)
                local_ok = (
                    len(existing_bytes) == expected_size
                    and hashlib.sha256(existing_bytes).hexdigest() == expected_sha
                )
            if not local_ok:
                img_bytes = await self._download_and_verify_bytes(
                    StoredArtifactRef(
                        key=key,
                        filename=filename,
                        sha256=expected_sha,
                        size_bytes=expected_size,
                    ),
                    label=f"deck_page[{slide_num}]",
                )
                if img_bytes is None:
                    return None
                tmp_target = local_path.parent / f".{filename}.{uuid4().hex}.tmp"
                try:
                    await asyncio.to_thread(tmp_target.write_bytes, img_bytes)
                    await asyncio.to_thread(os.replace, tmp_target, local_path)
                except BaseException:
                    tmp_target.unlink(missing_ok=True)
                    raise
            assets.append(
                SlideAsset(
                    slide_num=slide_num,
                    path=local_path,
                    origin="document",
                    extracted_text=extracted_text,
                    native_text_quality=text_quality,
                )
            )
        return LoadedDeckPages(assets=assets, ref=ref)

    async def save_deck_pages(
        self,
        *,
        fingerprint: str,
        deck_sha256: str,
        assets: Sequence[SlideAsset],
        processing_version: str = DECK_PAGES_PROCESSING_VERSION,
        stage: PipelineStage | None = PipelineStage.SLIDES,
        progress_pct: int | None = None,
        stage_progress_pct: int | None = 100,
    ) -> DeckPagesCheckpointRef:
        await self._ensure_lease_active()
        if not assets:
            raise ValueError("пустой список страниц колоды не может быть сохранён")
        pages_manifest: list[dict[str, Any]] = []
        for idx, asset in enumerate(assets, start=1):
            if asset.origin != "document" or asset.slide_num != idx:
                raise ValueError("некорректный порядок или origin страниц колоды")
            if not asset.path.is_file():
                raise ValueError(f"файл страницы колоды {asset.slide_num} отсутствует")
            img_bytes = await asyncio.to_thread(asset.path.read_bytes)
            if not img_bytes:
                raise ValueError(f"файл страницы колоды {asset.slide_num} пуст")
            img_sha = hashlib.sha256(img_bytes).hexdigest()
            filename = safe_input_filename(asset.path.name, default=f"slide-{idx:02d}.png")
            img_key = deck_page_image_checkpoint_key(self._task.task_id, filename, img_sha)
            digest, size = await self._upload_bytes(img_key, img_bytes)
            pages_manifest.append(
                {
                    "slide_num": idx,
                    "filename": filename,
                    "storage_key": img_key,
                    "sha256": digest,
                    "size_bytes": size,
                    "extracted_text": asset.extracted_text or "",
                    "native_text_quality": asset.native_text_quality or "none",
                }
            )
        envelope = {
            "schema_version": CHECKPOINTS_SCHEMA_VERSION,
            "kind": "deck_pages",
            "processing_version": processing_version,
            "task_id": self._task.task_id,
            "fingerprint": fingerprint,
            "deck_sha256": deck_sha256,
            "pages": pages_manifest,
        }
        payload_bytes = _canonical_json_bytes(envelope)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        key = deck_pages_checkpoint_key(self._task.task_id, payload_sha)
        digest, size = await self._upload_bytes(key, payload_bytes)
        ref = DeckPagesCheckpointRef(
            schema_version=CHECKPOINTS_SCHEMA_VERSION,
            processing_version=processing_version,
            fingerprint=fingerprint,
            deck_sha256=deck_sha256,
            page_count=len(pages_manifest),
            artifact=StoredArtifactRef(
                key=key,
                filename=f"manifest_{payload_sha}.json",
                sha256=digest,
                size_bytes=size,
            ),
            created_at=self._now_iso(),
        )

        def _mutate(state: TaskCheckpoints) -> None:
            state.deck_pages = ref

        await self._commit_state(
            _mutate,
            stage=stage,
            progress_pct=progress_pct,
            stage_progress_pct=stage_progress_pct,
        )
        return ref

    # ── Slide Catalog Batch (independent of transcript & plan) ────────────

    @staticmethod
    def _serialize_catalog_entry(entry: SlideCatalogEntry) -> dict[str, Any]:
        return {
            "slide_num": entry.slide_num,
            "role": entry.role,
            "title": entry.title,
            "visible_text": entry.visible_text,
            "source_concepts": list(entry.source_concepts),
            "transcript_language_terms": list(entry.transcript_language_terms),
            "visual_summary": entry.visual_summary,
            "formulas": list(entry.formulas),
            "proper_nouns": list(entry.proper_nouns),
        }

    @staticmethod
    def _deserialize_catalog_entry(raw: Any) -> SlideCatalogEntry:
        if not isinstance(raw, dict):
            raise ValueError("запись каталога должна быть словарём")
        role = raw.get("role")
        if role not in {
            "content",
            "title",
            "agenda",
            "section_divider",
            "closing",
            "appendix",
            "blank",
        }:
            raise ValueError(f"недопустимая роль слайда: {role!r}")
        slide_num = raw.get("slide_num")
        if not isinstance(slide_num, int) or isinstance(slide_num, bool) or slide_num < 1:
            raise ValueError(f"некорректный slide_num: {slide_num!r}")
        title = raw.get("title")
        if title is not None and not isinstance(title, str):
            raise ValueError("некорректный тип title")
        visible_text = raw.get("visible_text")
        visual_summary = raw.get("visual_summary", "")
        if not isinstance(visible_text, str) or not isinstance(visual_summary, str):
            raise ValueError("visible_text и visual_summary должны быть строками")
        return SlideCatalogEntry(
            slide_num=slide_num,
            role=role,
            title=title,
            visible_text=visible_text,
            source_concepts=tuple(str(v) for v in (raw.get("source_concepts") or [])),
            transcript_language_terms=tuple(
                str(v) for v in (raw.get("transcript_language_terms") or [])
            ),
            visual_summary=visual_summary,
            formulas=tuple(str(v) for v in (raw.get("formulas") or [])),
            proper_nouns=tuple(str(v) for v in (raw.get("proper_nouns") or [])),
        )

    async def load_slide_catalog_batch(
        self,
        *,
        work_unit: str,
        expected_slide_nums: Sequence[int],
        fingerprint: str,
        allowed_models: Sequence[str],
        processing_version: str = SLIDE_CATALOG_PROCESSING_VERSION,
    ) -> LoadedSlideCatalogBatch | None:
        ref = self._state.slide_catalog_batches.get(work_unit)
        if ref is None:
            return None
        expected_list = [int(n) for n in expected_slide_nums]
        if (
            ref.schema_version != CHECKPOINTS_SCHEMA_VERSION
            or ref.processing_version != processing_version
            or ref.work_unit != work_unit
            or ref.slide_nums != expected_list
            or ref.fingerprint != fingerprint
            or not is_model_allowed(ref.model, allowed_models)
        ):
            return None
        payload = await self._download_and_verify_json(
            ref.artifact,
            label=f"slide_catalog[{work_unit}]",
            expected_kind="slide_catalog_batch",
            expected_fingerprint=fingerprint,
            expected_srt_sha256=None,
            expected_plan_id=None,
        )
        if payload is None:
            return None
        if payload.get("work_unit") != work_unit:
            return None
        if not is_model_allowed(payload.get("model"), allowed_models):
            return None
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, list):
            return None
        try:
            entries = [self._deserialize_catalog_entry(item) for item in raw_entries]
        except (ValueError, TypeError) as exc:
            logger.warning(
                "Невалидный slide_catalog[%s] task=%s (%s), пересобираем",
                work_unit,
                self._task.task_id,
                exc,
            )
            return None
        if [e.slide_num for e in entries] != expected_list:
            return None
        return LoadedSlideCatalogBatch(work_unit=work_unit, entries=entries, ref=ref)

    async def save_slide_catalog_batch(
        self,
        *,
        work_unit: str,
        fingerprint: str,
        entries: Sequence[SlideCatalogEntry],
        model: str | None = None,
        effort: str | None = None,
        quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
        processing_version: str = SLIDE_CATALOG_PROCESSING_VERSION,
    ) -> SlideCatalogBatchCheckpointRef:
        await self._ensure_lease_active()
        if not entries:
            raise ValueError("пустая группа каталога не может быть сохранена")
        slide_nums = [int(entry.slide_num) for entry in entries]
        envelope = {
            "schema_version": CHECKPOINTS_SCHEMA_VERSION,
            "kind": "slide_catalog_batch",
            "processing_version": processing_version,
            "task_id": self._task.task_id,
            "work_unit": work_unit,
            "slide_nums": slide_nums,
            "fingerprint": fingerprint,
            "model": model,
            "effort": effort,
            "quality_policy_version": quality_policy_version,
            "entries": [self._serialize_catalog_entry(entry) for entry in entries],
        }
        payload_bytes = _canonical_json_bytes(envelope)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        key = slide_catalog_batch_checkpoint_key(self._task.task_id, work_unit, payload_sha)
        digest, size = await self._upload_bytes(key, payload_bytes)
        ref = SlideCatalogBatchCheckpointRef(
            schema_version=CHECKPOINTS_SCHEMA_VERSION,
            processing_version=processing_version,
            work_unit=work_unit,
            slide_nums=slide_nums,
            fingerprint=fingerprint,
            model=model,
            effort=effort,
            quality_policy_version=quality_policy_version,
            artifact=StoredArtifactRef(
                key=key,
                filename=f"{payload_sha}.json",
                sha256=digest,
                size_bytes=size,
            ),
            created_at=self._now_iso(),
        )

        def _mutate(state: TaskCheckpoints) -> None:
            state.slide_catalog_batches[work_unit] = ref

        await self._commit_state(_mutate)
        return ref

    # ── Slide Semantic Verify & Independent Strong Recheck ────────────────

    async def load_slide_semantic_verify(
        self,
        *,
        plan_id: str,
        slide_num: int,
        fingerprint: str,
        srt_sha256: str,
        allowed_models: Sequence[str],
        processing_version: str = SLIDE_SEMANTIC_VERIFY_PROCESSING_VERSION,
    ) -> LoadedSlideSemanticVerify | None:
        ref = self._state.slide_semantic_verifications.get(str(slide_num))
        if ref is None:
            return None
        if (
            ref.schema_version != CHECKPOINTS_SCHEMA_VERSION
            or ref.processing_version != processing_version
            or ref.plan_id != plan_id
            or ref.slide_num != slide_num
            or ref.fingerprint != fingerprint
            or ref.srt_sha256 != srt_sha256
            or ref.decision not in {"explicit", "not_strong", "strong_pending_recheck"}
            or not is_model_allowed(ref.model, allowed_models)
        ):
            return None
        payload = await self._download_and_verify_json(
            ref.artifact,
            label=f"slide_semantic_verify[{slide_num}]",
            expected_kind="slide_semantic_verify",
            expected_fingerprint=fingerprint,
            expected_srt_sha256=srt_sha256,
            expected_plan_id=plan_id,
        )
        if payload is None:
            return None
        if payload.get("slide_num") != slide_num or payload.get("decision") != ref.decision:
            return None
        if not is_model_allowed(payload.get("model"), allowed_models):
            return None
        raw_response = payload.get("raw_response")
        if not isinstance(raw_response, str) or not raw_response.strip():
            return None
        raw_sec_id = payload.get("first_verdict_section_id")
        if raw_sec_id is None:
            first_verdict_section_id = None
        elif isinstance(raw_sec_id, bool):
            return None
        else:
            try:
                first_verdict_section_id = int(raw_sec_id)
            except (TypeError, ValueError):
                return None
        raw_tier = payload.get("first_verdict_tier")
        first_verdict_tier = str(raw_tier) if raw_tier is not None else None
        return LoadedSlideSemanticVerify(
            slide_num=slide_num,
            decision=ref.decision,
            raw_response=raw_response,
            first_verdict_section_id=first_verdict_section_id,
            first_verdict_tier=first_verdict_tier,
            ref=ref,
        )

    async def save_slide_semantic_verify(
        self,
        *,
        plan_id: str,
        slide_num: int,
        decision: str,
        fingerprint: str,
        srt_sha256: str,
        raw_response: str,
        first_verdict_section_id: int | None = None,
        first_verdict_tier: str | None = None,
        model: str | None = None,
        effort: str | None = None,
        quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
        processing_version: str = SLIDE_SEMANTIC_VERIFY_PROCESSING_VERSION,
    ) -> SlideSemanticVerifyCheckpointRef:
        await self._ensure_lease_active()
        if decision not in {"explicit", "not_strong", "strong_pending_recheck"}:
            raise ValueError(f"недопустимое решение slide_semantic_verify: {decision!r}")
        if not isinstance(raw_response, str) or not raw_response.strip():
            raise ValueError("пустой raw_response для slide_semantic_verify")
        envelope = {
            "schema_version": CHECKPOINTS_SCHEMA_VERSION,
            "kind": "slide_semantic_verify",
            "processing_version": processing_version,
            "task_id": self._task.task_id,
            "plan_id": plan_id,
            "slide_num": int(slide_num),
            "decision": decision,
            "fingerprint": fingerprint,
            "srt_sha256": srt_sha256,
            "raw_response": raw_response,
            "first_verdict_section_id": first_verdict_section_id,
            "first_verdict_tier": first_verdict_tier,
            "model": model,
            "effort": effort,
            "quality_policy_version": quality_policy_version,
        }
        payload_bytes = _canonical_json_bytes(envelope)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        key = slide_semantic_verify_checkpoint_key(
            self._task.task_id, plan_id, slide_num, payload_sha
        )
        digest, size = await self._upload_bytes(key, payload_bytes)
        ref = SlideSemanticVerifyCheckpointRef(
            schema_version=CHECKPOINTS_SCHEMA_VERSION,
            processing_version=processing_version,
            plan_id=plan_id,
            slide_num=int(slide_num),
            decision=decision,
            fingerprint=fingerprint,
            srt_sha256=srt_sha256,
            model=model,
            effort=effort,
            quality_policy_version=quality_policy_version,
            artifact=StoredArtifactRef(
                key=key,
                filename=f"slide_{slide_num}_{payload_sha}.json",
                sha256=digest,
                size_bytes=size,
            ),
            created_at=self._now_iso(),
        )

        def _mutate(state: TaskCheckpoints) -> None:
            state.slide_semantic_verifications[str(slide_num)] = ref
            existing_recheck = state.slide_semantic_rechecks.get(str(slide_num))
            if existing_recheck is not None and existing_recheck.verify_fingerprint != fingerprint:
                state.slide_semantic_rechecks.pop(str(slide_num), None)

        await self._commit_state(_mutate)
        return ref

    async def load_slide_semantic_recheck(
        self,
        *,
        plan_id: str,
        slide_num: int,
        fingerprint: str,
        verify_fingerprint: str,
        srt_sha256: str,
        allowed_models: Sequence[str],
        processing_version: str = SLIDE_SEMANTIC_RECHECK_PROCESSING_VERSION,
    ) -> LoadedSlideSemanticRecheck | None:
        ref = self._state.slide_semantic_rechecks.get(str(slide_num))
        if ref is None:
            return None
        if (
            ref.schema_version != CHECKPOINTS_SCHEMA_VERSION
            or ref.processing_version != processing_version
            or ref.plan_id != plan_id
            or ref.slide_num != slide_num
            or ref.fingerprint != fingerprint
            or ref.verify_fingerprint != verify_fingerprint
            or ref.srt_sha256 != srt_sha256
            or not is_model_allowed(ref.model, allowed_models)
        ):
            return None
        payload = await self._download_and_verify_json(
            ref.artifact,
            label=f"slide_semantic_recheck[{slide_num}]",
            expected_kind="slide_semantic_recheck",
            expected_fingerprint=fingerprint,
            expected_srt_sha256=srt_sha256,
            expected_plan_id=plan_id,
        )
        if payload is None:
            return None
        if (
            payload.get("slide_num") != slide_num
            or payload.get("verify_fingerprint") != verify_fingerprint
            or bool(payload.get("confirmed")) != ref.confirmed
        ):
            return None
        if not is_model_allowed(payload.get("model"), allowed_models):
            return None
        raw_response = payload.get("raw_response")
        if not isinstance(raw_response, str) or not raw_response.strip():
            return None
        return LoadedSlideSemanticRecheck(
            slide_num=slide_num,
            confirmed=ref.confirmed,
            raw_response=raw_response,
            ref=ref,
        )

    async def save_slide_semantic_recheck(
        self,
        *,
        plan_id: str,
        slide_num: int,
        confirmed: bool,
        fingerprint: str,
        verify_fingerprint: str,
        srt_sha256: str,
        raw_response: str,
        model: str | None = None,
        effort: str | None = None,
        quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
        processing_version: str = SLIDE_SEMANTIC_RECHECK_PROCESSING_VERSION,
    ) -> SlideSemanticRecheckCheckpointRef:
        await self._ensure_lease_active()
        if not isinstance(raw_response, str) or not raw_response.strip():
            raise ValueError("пустой raw_response для slide_semantic_recheck")
        envelope = {
            "schema_version": CHECKPOINTS_SCHEMA_VERSION,
            "kind": "slide_semantic_recheck",
            "processing_version": processing_version,
            "task_id": self._task.task_id,
            "plan_id": plan_id,
            "slide_num": int(slide_num),
            "confirmed": bool(confirmed),
            "fingerprint": fingerprint,
            "verify_fingerprint": verify_fingerprint,
            "srt_sha256": srt_sha256,
            "raw_response": raw_response,
            "model": model,
            "effort": effort,
            "quality_policy_version": quality_policy_version,
        }
        payload_bytes = _canonical_json_bytes(envelope)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        key = slide_semantic_recheck_checkpoint_key(
            self._task.task_id, plan_id, slide_num, payload_sha
        )
        digest, size = await self._upload_bytes(key, payload_bytes)
        ref = SlideSemanticRecheckCheckpointRef(
            schema_version=CHECKPOINTS_SCHEMA_VERSION,
            processing_version=processing_version,
            plan_id=plan_id,
            slide_num=int(slide_num),
            confirmed=bool(confirmed),
            fingerprint=fingerprint,
            verify_fingerprint=verify_fingerprint,
            srt_sha256=srt_sha256,
            model=model,
            effort=effort,
            quality_policy_version=quality_policy_version,
            artifact=StoredArtifactRef(
                key=key,
                filename=f"slide_{slide_num}_{payload_sha}.json",
                sha256=digest,
                size_bytes=size,
            ),
            created_at=self._now_iso(),
        )

        def _mutate(state: TaskCheckpoints) -> None:
            state.slide_semantic_rechecks[str(slide_num)] = ref

        await self._commit_state(_mutate)
        return ref

    # ── Legacy Slide Match (Stage 3a rough & Stage 3b fine) ───────────────

    async def load_legacy_slide_match_topics(
        self,
        *,
        plan_id: str,
        fingerprint: str,
        srt_sha256: str,
        expected_topic_count: int,
        allowed_models: Sequence[str],
        processing_version: str = LEGACY_SLIDE_MATCH_TOPICS_PROCESSING_VERSION,
    ) -> LoadedLegacySlideMatchTopics | None:
        ref = self._state.legacy_slide_match_topics
        if ref is None:
            return None
        if (
            ref.schema_version != CHECKPOINTS_SCHEMA_VERSION
            or ref.processing_version != processing_version
            or ref.plan_id != plan_id
            or ref.fingerprint != fingerprint
            or ref.srt_sha256 != srt_sha256
            or ref.topic_count != expected_topic_count
            or not is_model_allowed(ref.model, allowed_models)
        ):
            return None
        payload = await self._download_and_verify_json(
            ref.artifact,
            label="legacy_slide_match_topics",
            expected_kind="legacy_slide_match_topics",
            expected_fingerprint=fingerprint,
            expected_srt_sha256=srt_sha256,
            expected_plan_id=plan_id,
        )
        if payload is None:
            return None
        if not is_model_allowed(payload.get("model"), allowed_models):
            return None
        raw_slides = payload.get("topic_slides")
        if not isinstance(raw_slides, list) or len(raw_slides) != expected_topic_count:
            return None
        parsed: list[list[int]] = []
        for item in raw_slides:
            if not isinstance(item, list):
                return None
            try:
                parsed.append([int(x) for x in item])
            except (TypeError, ValueError):
                return None
        return LoadedLegacySlideMatchTopics(topic_slides=parsed, ref=ref)

    async def save_legacy_slide_match_topics(
        self,
        *,
        plan_id: str,
        fingerprint: str,
        srt_sha256: str,
        topic_slides: Sequence[Sequence[int]],
        model: str | None = None,
        effort: str | None = None,
        quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
        processing_version: str = LEGACY_SLIDE_MATCH_TOPICS_PROCESSING_VERSION,
        stage: PipelineStage | None = PipelineStage.STRUCTURIZE,
        progress_pct: int | None = None,
        stage_progress_pct: int | None = 40,
    ) -> LegacySlideMatchTopicsCheckpointRef:
        await self._ensure_lease_active()
        normalized = [[int(x) for x in item] for item in topic_slides]
        envelope = {
            "schema_version": CHECKPOINTS_SCHEMA_VERSION,
            "kind": "legacy_slide_match_topics",
            "processing_version": processing_version,
            "task_id": self._task.task_id,
            "plan_id": plan_id,
            "fingerprint": fingerprint,
            "srt_sha256": srt_sha256,
            "model": model,
            "effort": effort,
            "quality_policy_version": quality_policy_version,
            "topic_slides": normalized,
        }
        payload_bytes = _canonical_json_bytes(envelope)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        key = legacy_slide_match_topics_checkpoint_key(self._task.task_id, plan_id, payload_sha)
        digest, size = await self._upload_bytes(key, payload_bytes)
        ref = LegacySlideMatchTopicsCheckpointRef(
            schema_version=CHECKPOINTS_SCHEMA_VERSION,
            processing_version=processing_version,
            plan_id=plan_id,
            fingerprint=fingerprint,
            srt_sha256=srt_sha256,
            topic_count=len(normalized),
            model=model,
            effort=effort,
            quality_policy_version=quality_policy_version,
            artifact=StoredArtifactRef(
                key=key,
                filename=f"{payload_sha}.json",
                sha256=digest,
                size_bytes=size,
            ),
            created_at=self._now_iso(),
        )

        def _mutate(state: TaskCheckpoints) -> None:
            state.legacy_slide_match_topics = ref
            state.final_structure = None

        await self._commit_state(
            _mutate,
            stage=stage,
            progress_pct=progress_pct,
            stage_progress_pct=stage_progress_pct,
        )
        return ref

    async def load_legacy_slide_match_section(
        self,
        *,
        plan_id: str,
        topic_index: int,
        fingerprint: str,
        srt_sha256: str,
        allowed_models: Sequence[str],
        processing_version: str = LEGACY_SLIDE_MATCH_SECTIONS_PROCESSING_VERSION,
    ) -> LoadedLegacySlideMatchSection | None:
        ref = self._state.legacy_slide_match_sections.get(str(topic_index))
        if ref is None:
            return None
        if (
            ref.schema_version != CHECKPOINTS_SCHEMA_VERSION
            or ref.processing_version != processing_version
            or ref.plan_id != plan_id
            or ref.topic_index != topic_index
            or ref.fingerprint != fingerprint
            or ref.srt_sha256 != srt_sha256
            or not is_model_allowed(ref.model, allowed_models)
        ):
            return None
        payload = await self._download_and_verify_json(
            ref.artifact,
            label=f"legacy_slide_match_section[{topic_index}]",
            expected_kind="legacy_slide_match_section",
            expected_fingerprint=fingerprint,
            expected_srt_sha256=srt_sha256,
            expected_plan_id=plan_id,
        )
        if payload is None:
            return None
        if payload.get("topic_index") != topic_index:
            return None
        if not is_model_allowed(payload.get("model"), allowed_models):
            return None
        raw_mapping = payload.get("mapping")
        if not isinstance(raw_mapping, dict):
            return None
        mapping: dict[int, list[int]] = {}
        try:
            for k, v in raw_mapping.items():
                if not isinstance(v, list):
                    return None
                mapping[int(k)] = [int(x) for x in v]
        except (TypeError, ValueError):
            return None
        return LoadedLegacySlideMatchSection(topic_index=topic_index, mapping=mapping, ref=ref)

    async def save_legacy_slide_match_section(
        self,
        *,
        plan_id: str,
        topic_index: int,
        fingerprint: str,
        srt_sha256: str,
        mapping: dict[int, list[int]],
        model: str | None = None,
        effort: str | None = None,
        quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
        processing_version: str = LEGACY_SLIDE_MATCH_SECTIONS_PROCESSING_VERSION,
        stage: PipelineStage | None = PipelineStage.STRUCTURIZE,
        progress_pct: int | None = None,
        stage_progress_pct: int | None = None,
    ) -> LegacySlideMatchSectionCheckpointRef:
        await self._ensure_lease_active()
        serialized_mapping = {str(int(k)): [int(x) for x in v] for k, v in sorted(mapping.items())}
        envelope = {
            "schema_version": CHECKPOINTS_SCHEMA_VERSION,
            "kind": "legacy_slide_match_section",
            "processing_version": processing_version,
            "task_id": self._task.task_id,
            "plan_id": plan_id,
            "topic_index": int(topic_index),
            "fingerprint": fingerprint,
            "srt_sha256": srt_sha256,
            "model": model,
            "effort": effort,
            "quality_policy_version": quality_policy_version,
            "mapping": serialized_mapping,
        }
        payload_bytes = _canonical_json_bytes(envelope)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        key = legacy_slide_match_section_checkpoint_key(
            self._task.task_id, plan_id, topic_index, payload_sha
        )
        digest, size = await self._upload_bytes(key, payload_bytes)
        ref = LegacySlideMatchSectionCheckpointRef(
            schema_version=CHECKPOINTS_SCHEMA_VERSION,
            processing_version=processing_version,
            plan_id=plan_id,
            topic_index=int(topic_index),
            fingerprint=fingerprint,
            srt_sha256=srt_sha256,
            model=model,
            effort=effort,
            quality_policy_version=quality_policy_version,
            artifact=StoredArtifactRef(
                key=key,
                filename=f"topic_{topic_index}_{payload_sha}.json",
                sha256=digest,
                size_bytes=size,
            ),
            created_at=self._now_iso(),
        )

        def _mutate(state: TaskCheckpoints) -> None:
            state.legacy_slide_match_sections[str(topic_index)] = ref
            state.final_structure = None

        await self._commit_state(
            _mutate,
            stage=stage,
            progress_pct=progress_pct,
            stage_progress_pct=stage_progress_pct,
        )
        return ref
