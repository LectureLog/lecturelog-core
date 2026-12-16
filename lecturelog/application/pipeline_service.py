from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import shutil
import traceback
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import openai

from lecturelog.application.checkpoints import TaskCheckpointSession, _is_transient_db_error
from lecturelog.application.durable_inputs import (
    TaskInputStore,
    parse_manifest,
    sha256_file,
    verify_local_artifact,
)
from lecturelog.application.error_classifier import classify_error, primary_exception
from lecturelog.application.factories import cutter_factory
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.usage_accumulator import UsageAccumulator
from lecturelog.domain.checkpoints import (
    compute_deck_pages_fingerprint,
    compute_final_structure_fingerprint,
    compute_transcript_fingerprint,
    sha256_text,
)
from lecturelog.domain.durable_inputs import safe_input_filename, task_artifacts_prefix
from lecturelog.domain.enums import PipelineStage, TaskStatus
from lecturelog.domain.exceptions import (
    LlmCallError,
    MediaIngestError,
    TaskDeferredForQuota,
    TaskOwnershipLost,
)
from lecturelog.domain.media_source import (
    AudioSource,
    MediaSource,
    S3ObjectSource,
    VideoFileSource,
    VideoUrlSource,
    is_video_source,
)
from lecturelog.domain.models import Task, TaskLease
from lecturelog.domain.ports import (
    Exporter,
    MediaCutter,
    MediaIngestor,
    SlideImage,
    SlideProvider,
    Storage,
    Structurizer,
    TaskRepository,
    Transcriber,
    WebhookNotifier,
)
from lecturelog.domain.slides import (
    SlideAsset,
    SlidePlacement,
    StructurizeContext,
    StructurizeResult,
)
from lecturelog.infrastructure.export.structure import (
    attempt_results_prefix,
    build_structure,
    result_key,
    structure_result_key,
    task_results_prefix,
)
from lecturelog.infrastructure.export.zip_utils import zip_dir
from lecturelog.infrastructure.frames.binding import bind_frames_to_sections
from lecturelog.infrastructure.frames.checkpoints import VideoFrameCheckpointStore
from lecturelog.infrastructure.frames.placement import place_slides_in_sections
from lecturelog.infrastructure.llm.quota_store import next_pacific_midnight_utc
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetrySink,
    bind_task_telemetry,
    record_checkpoint_hit,
)
from lecturelog.infrastructure.slides.document_provider import DocumentSlideProvider
from lecturelog.infrastructure.transcribe.deepgram_transcriber import DeepgramTranscriber
from lecturelog.infrastructure.transcribe.groq_transcriber import WHISPER_MODEL, GroqTranscriber

logger = logging.getLogger(__name__)

# Терминальные статусы: только на них шлём вебхук платформе.
_TERMINAL = {TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.INTERRUPTED}


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _flatten_leaves(exc: BaseException) -> list[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        leaves: list[BaseException] = []
        for sub in exc.exceptions:
            leaves.extend(_flatten_leaves(sub))
        return leaves
    return [exc]


def _extract_ownership_loss(exc: BaseException) -> TaskOwnershipLost | None:
    for leaf in _flatten_leaves(exc):
        if isinstance(leaf, TaskOwnershipLost):
            return leaf
    return None


def _is_non_deferrable_fatal_llm(exc: BaseException) -> bool:
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return True
    if isinstance(exc, LlmCallError):
        return exc.outcome in ("auth_error", "rpd_zero_limit") or exc.quota_kind in (
            "byok_auth",
            "rpd_zero_limit",
        )
    return False


def _extract_non_deferrable_fatal_llm(exc: BaseException) -> Exception | None:
    for leaf in _flatten_leaves(exc):
        if isinstance(leaf, Exception) and _is_non_deferrable_fatal_llm(leaf):
            return leaf
    return None


def _extract_deferrable_rpd_error(exc: BaseException) -> LlmCallError | None:
    leaves = _flatten_leaves(exc)
    non_cancelled = [leaf for leaf in leaves if not isinstance(leaf, asyncio.CancelledError)]
    if not non_cancelled:
        return None
    if not all(
        isinstance(leaf, LlmCallError)
        and leaf.rpd_deferrable
        and not _is_non_deferrable_fatal_llm(leaf)
        for leaf in non_cancelled
    ):
        return None
    deferrable: list[LlmCallError] = non_cancelled  # type: ignore[assignment]
    with_ts = [err for err in deferrable if err.next_available_at is not None]
    if with_ts:
        return min(with_ts, key=lambda err: err.next_available_at or 0.0)
    return deferrable[0]


async def _await_uninterruptible(awaitable: Awaitable[Any]) -> Any:
    """Дождаться завершения короткой операции очистки без прерывания отложенной отменой."""
    task = asyncio.ensure_future(awaitable)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    try:
        return await task
    finally:
        if cancelled:
            raise asyncio.CancelledError


_TRANSIENT_DEFERRABLE_OUTCOMES = frozenset(
    {"timeout", "network_error", "upstream_unavailable", "gateway_timeout"}
)


def _is_transient_deferrable_llm_error(exc: BaseException) -> bool:
    if not isinstance(exc, LlmCallError):
        return False
    if _is_non_deferrable_fatal_llm(exc) or exc.rpd_deferrable:
        return False
    if exc.outcome in _TRANSIENT_DEFERRABLE_OUTCOMES:
        return True
    if exc.outcome == "deadline_expired":
        return exc.quota_kind == "upstream_5xx" or (exc.indeterminate and exc.quota_kind is None)
    return False


def _extract_deferrable_transient_llm_error(exc: BaseException) -> LlmCallError | None:
    leaves = _flatten_leaves(exc)
    non_cancelled = [leaf for leaf in leaves if not isinstance(leaf, asyncio.CancelledError)]
    if not non_cancelled:
        return None
    if not all(_is_transient_deferrable_llm_error(leaf) for leaf in non_cancelled):
        return None
    deferrable: list[LlmCallError] = non_cancelled  # type: ignore[assignment]
    with_ts = [err for err in deferrable if err.next_available_at is not None]
    if with_ts:
        return max(with_ts, key=lambda err: err.next_available_at or 0.0)
    return deferrable[0]


def _transient_defer_reason(err: LlmCallError) -> str:
    if err.outcome == "deadline_expired":
        if err.quota_kind == "upstream_5xx":
            return "transient_upstream_unavailable"
        return "transient_timeout"
    return f"transient_{err.outcome}"


def _resolve_transient_next_retry_at(
    err: LlmCallError,
    now: datetime,
    *,
    base_delay: timedelta,
    defer_count: int,
) -> datetime:
    delay = base_delay * (2 ** max(0, defer_count))
    candidate = now + delay
    if err.next_available_at is not None:
        hint = datetime.fromtimestamp(err.next_available_at, tz=UTC)
        if hint > candidate:
            return hint
    if err.retry_after_s is not None and err.retry_after_s > 0:
        hint = now + timedelta(seconds=err.retry_after_s)
        if hint > candidate:
            return hint
    return candidate


def _clear_indeterminate_units(checkpoints: dict | None) -> dict | None:
    if isinstance(checkpoints, dict) and checkpoints.get("indeterminate_units"):
        return {**checkpoints, "indeterminate_units": {}}
    return checkpoints


def _resolve_next_retry_at(err: LlmCallError, now: datetime) -> datetime:
    if err.next_available_at is not None:
        candidate = datetime.fromtimestamp(err.next_available_at, tz=UTC)
        if candidate > now:
            return candidate
    if err.retry_after_s is not None and err.retry_after_s > 0:
        return now + timedelta(seconds=err.retry_after_s)
    return next_pacific_midnight_utc(now)


def _compute_slides_signature(slide_items: list[SlideAsset]) -> str:
    """Детерминированный отпечаток набора слайдов для проверки актуальности final_structure."""
    if not slide_items:
        return "none"
    entries = []
    for asset in slide_items:
        file_sha = sha256_file(asset.path)[0] if asset.path.is_file() else ""
        entries.append(
            {
                "slide_num": asset.slide_num,
                "origin": asset.origin,
                "timestamp": asset.timestamp,
                "caption": asset.caption,
                "extracted_text_sha": (
                    sha256_text(asset.extracted_text) if asset.extracted_text else ""
                ),
                "native_text_quality": asset.native_text_quality,
                "file_sha256": file_sha,
            }
        )
    return sha256_text(
        json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def _transcribe_settings_for(transcriber: Transcriber) -> dict[str, object]:
    """Извлечь влияющие на текст настройки транскрибера для отпечатка чекпоинта."""
    cached_settings = getattr(transcriber, "_settings", None)
    if isinstance(cached_settings, dict):
        return dict(cached_settings)
    if isinstance(transcriber, GroqTranscriber):
        return {"provider": "groq", "model": WHISPER_MODEL}
    if isinstance(transcriber, DeepgramTranscriber):
        detect = bool(getattr(transcriber, "_detect_language", True))
        lang = getattr(transcriber, "_language", "auto")
        return {
            "provider": "deepgram",
            "model": getattr(transcriber, "_model", None),
            "language": "auto" if detect else lang,
            "detect_language": detect,
            "utt_split": getattr(transcriber, "_utt_split", None),
        }
    return {}


class PipelineService:
    def __init__(
        self,
        repository: TaskRepository,
        transcriber: Transcriber,
        structurizer: Structurizer,
        audio_cutter: MediaCutter,
        exporter: Exporter,
        progress_plan_factory: Callable[[], ProgressPlan],
        video_cutter: MediaCutter | None = None,
        ingestor: MediaIngestor | None = None,
        webhook_notifier: WebhookNotifier | None = None,
        storage: Storage | None = None,
        telemetry: RouterTelemetrySink | None = None,
        clock: Callable[[], datetime] = _utcnow,
        quota_defer_enabled: bool = True,
        quota_wait_deadline: timedelta = timedelta(hours=48),
        transient_defer_max_attempts: int = 2,
        transient_defer_base_delay: timedelta = timedelta(seconds=60),
        quota_pacer: Any | None = None,
        db_retry_attempts: int = 4,
        db_retry_base_delay_s: float = 0.2,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self._repo = repository
        self._transcriber = transcriber
        self._structurizer = structurizer
        self._audio_cutter = audio_cutter
        self._video_cutter = video_cutter
        self._ingestor = ingestor
        self._exporter = exporter
        self._plan_factory = progress_plan_factory
        # Опциональный нотификатор: None в автономном режиме (без PLATFORM_CALLBACK_URL).
        self._webhook = webhook_notifier
        # Хранилище лекций: исходник-внутрь (s3_object) и результат-наружу папкой
        # объектов под results/<task_id>/. None — автономия (результат: локальный zip).
        self._storage = storage
        self._telemetry = telemetry
        self._clock = clock
        self._quota_defer_enabled = quota_defer_enabled
        self._quota_wait_deadline = quota_wait_deadline
        self._transient_defer_max_attempts = max(0, int(transient_defer_max_attempts))
        self._transient_defer_base_delay = max(timedelta(0), transient_defer_base_delay)
        self._quota_pacer = quota_pacer
        self._db_retry_attempts = max(1, int(db_retry_attempts))
        self._db_retry_base_delay_s = max(0.0, float(db_retry_base_delay_s))
        self._sleep = sleep

    async def _release_task_rpd_reservation(self, task_id: str) -> None:
        """Best-effort освобождение суточного RPD-резерва задачи при откладывании/отказе."""
        if self._quota_pacer is not None and hasattr(self._quota_pacer, "release_task_reservation"):
            with contextlib.suppress(Exception):
                await _await_uninterruptible(
                    self._quota_pacer.release_task_reservation(task_id=task_id)
                )
            return
        if hasattr(self._structurizer, "release_task_budget"):
            with contextlib.suppress(Exception):
                await _await_uninterruptible(self._structurizer.release_task_budget(task_id))

    async def _verify_done_committed(self, task_id: str, expected_result_path: str) -> bool:
        """Проверить факт уже зафиксированного DONE нашей попытки (commit-then-lost-ack)."""
        existing = await self._repo.get(task_id)
        return (
            existing is not None
            and existing.status == TaskStatus.DONE
            and existing.result_path == expected_result_path
        )

    async def _persist_task(self, task: Task, lease: TaskLease | None) -> None:
        """Зафиксировать состояние задачи; при наличии аренды — с fencing и ретраем на сбой БД."""
        use_fenced = lease is not None and hasattr(self._repo, "update_fenced")
        had_transient_error = False
        for attempt in range(1, self._db_retry_attempts + 1):
            try:
                if use_fenced and lease is not None:
                    ok = await self._repo.update_fenced(
                        task,
                        owner_id=lease.owner_id,
                        lease_token=lease.lease_token,
                        now=self._clock(),
                    )
                    if ok:
                        return
                    if (
                        had_transient_error
                        and task.status == TaskStatus.DONE
                        and task.result_path
                        and await self._verify_done_committed(task.task_id, task.result_path)
                    ):
                        logger.info(
                            "Фиксация DONE для task=%s уже состоялась на предыдущей попытке "
                            "(commit-then-lost-ack), подтверждено чтением БД",
                            task.task_id,
                        )
                        return
                    raise TaskOwnershipLost(task.task_id, lease.owner_id, lease.lease_token)
                await self._repo.update(task)
                return
            except Exception as exc:
                if not _is_transient_db_error(exc):
                    raise
                had_transient_error = True
                if attempt < self._db_retry_attempts:
                    delay = self._db_retry_base_delay_s * (2 ** (attempt - 1))
                    logger.warning(
                        "Временный сбой БД при сохранении task=%s status=%s "
                        "(попытка %d/%d), повтор через %.2fs: %s",
                        task.task_id,
                        task.status.value,
                        attempt,
                        self._db_retry_attempts,
                        delay,
                        exc,
                    )
                    if delay > 0:
                        await self._sleep(delay)
                    continue
                if task.status == TaskStatus.DONE and task.result_path:
                    with contextlib.suppress(Exception):
                        if await self._verify_done_committed(task.task_id, task.result_path):
                            logger.info(
                                "Фиксация DONE для task=%s подтверждена чтением БД "
                                "после последнего транзиентного сбоя",
                                task.task_id,
                            )
                            return
                raise

    async def _ensure_lease_active(self, task_id: str, lease: TaskLease | None) -> None:
        """Проверить действующее право владения до записи новых объектов в хранилище."""
        if lease is None or not hasattr(self._repo, "is_lease_active"):
            return
        active = await self._repo.is_lease_active(
            task_id,
            owner_id=lease.owner_id,
            lease_token=lease.lease_token,
            now=self._clock(),
        )
        if not active:
            raise TaskOwnershipLost(task_id, lease.owner_id, lease.lease_token)

    async def _delete_attempt_prefix_best_effort(self, attempt_prefix: str | None) -> None:
        if self._storage is None or not attempt_prefix:
            return
        with contextlib.suppress(Exception):
            await _await_uninterruptible(self._storage.delete_prefix(attempt_prefix))

    async def _cleanup_lost_attempt_artifacts(
        self, task_id: str, attempt_prefix: str | None
    ) -> None:
        """При утрате владения: если задача удалена — чистим всё; иначе только СВОЮ попытку."""
        if self._storage is None:
            return
        try:
            existing = await self._repo.get(task_id)
        except Exception:  # noqa: BLE001
            return
        if existing is None:
            with contextlib.suppress(Exception):
                await self._storage.delete_prefix(task_results_prefix(task_id))
            with contextlib.suppress(Exception):
                await self._storage.delete_prefix(task_artifacts_prefix(task_id))
            return
        if attempt_prefix and attempt_prefix != existing.result_path:
            await self._delete_attempt_prefix_best_effort(attempt_prefix)

    async def _publish_canonical_structure_pointer(
        self, task_id: str, structure_path: Path
    ) -> bool:
        """Выложить канонический results/<id>/output/structure.json от единственного победителя."""
        if self._storage is None:
            return True
        if not structure_path.is_file():
            logger.error(
                "Не найден локальный structure.json для публикации канонического указателя task=%s",
                task_id,
            )
            return False
        canonical_key = structure_result_key(task_id)
        attempts = 3
        for attempt in range(1, attempts + 1):
            try:
                await self._storage.upload_file(structure_path, canonical_key)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt < attempts:
                    delay = self._db_retry_base_delay_s * (2 ** (attempt - 1))
                    if delay > 0:
                        await self._sleep(delay)
                    continue
                logger.error(
                    "Не удалось выложить канонический structure.json для task=%s: %s",
                    task_id,
                    exc,
                )
                return False
        # Защита от гонки с DELETE сразу после DONE: если задача уже удалена, подчищаем.
        with contextlib.suppress(Exception):
            if await self._repo.get(task_id) is None:
                await self._storage.delete_prefix(task_results_prefix(task_id))
                return False
        return True

    async def _cleanup_stray_artifacts_if_deleted(
        self, task_id: str, *, include_results: bool = False, captured_only: bool = False
    ) -> None:
        """Убрать артефакты, залитые в узком окне гонки с DELETE (только если задача удалена)."""
        if self._storage is None:
            return
        try:
            existing = await self._repo.get(task_id)
        except Exception:  # noqa: BLE001
            return
        if existing is not None:
            # Задача не удалена — её перехватил другой владелец; его артефакты не трогаем.
            return
        if captured_only:
            with contextlib.suppress(Exception):
                await self._storage.delete_prefix(f"tasks/{task_id}/inputs/captured/")
            return
        if include_results:
            with contextlib.suppress(Exception):
                await self._storage.delete_prefix(task_results_prefix(task_id))
        with contextlib.suppress(Exception):
            await self._storage.delete_prefix(task_artifacts_prefix(task_id))

    async def _set(
        self,
        task: Task,
        *,
        status=None,
        stage=None,
        progress=None,
        error=None,
        error_code=None,
        result_path=None,
        terminal_state: dict[str, bool] | None = None,
        lease: TaskLease | None = None,
        on_terminal_persisted: Callable[[], Awaitable[None] | None] | None = None,
        after_terminal_persisted: Callable[[], Awaitable[bool | None] | bool | None] | None = None,
    ):
        is_terminal = status in _TERMINAL
        if is_terminal and terminal_state is not None and terminal_state.get("published"):
            return
        prev_status = task.status
        prev_stage = task.stage
        prev_progress_pct = task.progress_pct
        prev_error = task.error
        prev_error_code = task.error_code
        prev_result_path = task.result_path
        prev_defer_reason = task.defer_reason
        prev_deferred_quota_scope = task.deferred_quota_scope
        prev_next_retry_at = task.next_retry_at

        if status is not None:
            task.status = status
        if stage is not None:
            task.stage = stage
        if progress is not None:
            # При возобновлении видимый прогресс не откатывается назад.
            task.progress_pct = max(task.progress_pct, progress)
        if error is not None:
            task.error = error
        # Машинный код ошибки ставится только при наличии (на успешных стадиях остаётся None).
        if error_code is not None:
            task.error_code = error_code
        if result_path is not None:
            task.result_path = result_path
        if status == TaskStatus.FAILED:
            task.result_path = None
        if status == TaskStatus.DONE:
            task.error = None
            task.error_code = None
            task.defer_reason = None
            task.deferred_quota_scope = None
            task.next_retry_at = None
        try:
            await self._persist_task(task, lease)
        except BaseException:
            task.status = prev_status
            task.stage = prev_stage
            task.progress_pct = prev_progress_pct
            task.error = prev_error
            task.error_code = prev_error_code
            task.result_path = prev_result_path
            task.defer_reason = prev_defer_reason
            task.deferred_quota_scope = prev_deferred_quota_scope
            task.next_retry_at = prev_next_retry_at
            raise

        # Пуш платформе только на терминальных статусах и только после успешного
        # атомарного фикса в БД (исключает дублирующие вебхуки от устаревших владельцев).
        if is_terminal:
            if terminal_state is not None:
                terminal_state["published"] = True
            # Останавливаем heartbeat сразу после фикса терминального статуса в БД и ДО
            # сетевых вызовов, чтобы renew_lease не принял сброшенную аренду за потерю владения.
            if on_terminal_persisted is not None:
                callback_result = on_terminal_persisted()
                if inspect.isawaitable(callback_result):
                    await callback_result
            should_notify_webhook = True
            if after_terminal_persisted is not None:
                try:
                    post_result = after_terminal_persisted()
                    if inspect.isawaitable(post_result):
                        post_result = await post_result
                    if post_result is False:
                        should_notify_webhook = False
                except Exception as exc:  # noqa: BLE001 — не откатываем уже зафиксированный DONE
                    should_notify_webhook = False
                    logger.error(
                        "Пост-фиксация для task=%s завершилась с ошибкой; вебхук не отправлен: %s",
                        task.task_id,
                        exc,
                    )
            if self._webhook is not None and should_notify_webhook:
                try:
                    await self._webhook.notify(
                        task.task_id,
                        status,
                        error=task.error,
                        error_code=task.error_code.value if task.error_code else None,
                    )
                except Exception as exc:  # noqa: BLE001 — намеренно глушим любой сбой нотификации
                    logger.warning("Вебхук для task=%s не доставлен: %s", task.task_id, exc)

    async def _persist_usage(
        self, task: Task, acc: UsageAccumulator, *, lease: TaskLease | None = None
    ) -> None:
        """Гранулярность персиста = стадия: пересчитать total и сохранить usage.
        НЕ звать на каждый LLM-колбэк (иначе DB-шторм)."""
        if any(k != "total" for k in acc.usage) or not task.usage:
            acc.compute_total()
            task.usage = acc.usage
        await self._persist_task(task, lease)

    async def run(
        self,
        task: Task,
        source: MediaSource,
        slide_provider: SlideProvider | None,
        work_dir: Path,
        video_slide_provider_factory: Callable[[Path, Path], SlideProvider] | None = None,
        lease: TaskLease | None = None,
        on_terminal_persisted: Callable[[], Awaitable[None] | None] | None = None,
    ) -> str:
        with bind_task_telemetry(task.task_id, self._telemetry):
            return await self._run_in_context(
                task=task,
                source=source,
                slide_provider=slide_provider,
                work_dir=work_dir,
                video_slide_provider_factory=video_slide_provider_factory,
                lease=lease,
                on_terminal_persisted=on_terminal_persisted,
            )

    async def _run_in_context(
        self,
        task: Task,
        source: MediaSource,
        slide_provider: SlideProvider | None,
        work_dir: Path,
        video_slide_provider_factory: Callable[[Path, Path], SlideProvider] | None = None,
        lease: TaskLease | None = None,
        on_terminal_persisted: Callable[[], Awaitable[None] | None] | None = None,
    ) -> str:
        is_video = is_video_source(source)
        plan = ProgressPlan.for_video() if is_video else self._plan_factory()

        # Накопитель расхода: восстанавливаем ранее учтённый расход без удвоения;
        # source-ось известна сразу, slides_origin уточняется после выбора провайдера слайдов.
        acc = UsageAccumulator.from_existing(task.usage)
        acc.set_mode(source="video" if is_video else "audio", slides_origin="none")
        terminal_state: dict[str, bool] = {"published": False}
        done_commit_transient_failure = False
        transcribe_meta: dict[str, object] = {}

        def sync_usage_if_applicable() -> None:
            # Не затираем ранее сохранённый расход предыдущей попытки пустым acc.usage
            # при падении или отмене до первой стадии.
            if any(k != "total" for k in acc.usage) or not task.usage:
                acc.compute_total()
                task.usage = acc.usage

        # Нейтральное зерно от провайдеров; стадию навешивают эти closure'ы.
        async def transcribe_usage(payload: dict):
            transcribe_meta.update(payload)
            acc.record_transcribe(payload)

        async def structurize_usage(payload: dict):
            acc.record_llm("structurize", payload)

        try:
            manifest = parse_manifest(task.input_manifest)
            input_store = TaskInputStore(self._storage) if self._storage is not None else None
            checkpoints = (
                TaskCheckpointSession(
                    task=task,
                    repository=self._repo,
                    storage=self._storage,
                    work_dir=work_dir,
                    usage_accumulator=acc,
                    progress_plan=plan,
                    lease=lease,
                    clock=self._clock,
                )
                if self._storage is not None
                else None
            )

            # Проверка целостности приложенной колоды (если есть в манифесте).
            if (
                manifest is not None
                and manifest.deck_artifact is not None
                and isinstance(slide_provider, DocumentSlideProvider)
            ):
                await asyncio.to_thread(
                    verify_local_artifact,
                    slide_provider.slides_path,
                    manifest.deck_artifact,
                    label="deck",
                )

            # Граница S3-вход: при наличии зафиксированного снапшота в манифесте всегда
            # читаем именно его с проверкой SHA-256 (независимо от очистки uploads/).
            if isinstance(source, S3ObjectSource):
                if (
                    manifest is not None
                    and manifest.media_artifact is not None
                    and input_store is not None
                ):
                    safe_name = safe_input_filename(
                        manifest.media_artifact.filename, default="media.bin"
                    )
                    local_src = await input_store.download_verified_artifact(
                        manifest.media_artifact,
                        work_dir / "src" / safe_name,
                        label="media",
                        task_id=task.task_id,
                    )
                else:
                    local_src = work_dir / "src" / Path(source.key).name
                    await self._storage.download_file(source.key, local_src)
                if source.media == "video":
                    source = VideoFileSource(path=local_src)
                else:
                    source = AudioSource(path=local_src)
            elif (
                isinstance(source, (AudioSource, VideoFileSource))
                and manifest is not None
                and manifest.media_artifact is not None
            ):
                await asyncio.to_thread(
                    verify_local_artifact,
                    source.path,
                    manifest.media_artifact,
                    label="media",
                )

            # Видео: источник аудио для транскрибации — извлечённая дорожка,
            # источник для нарезки — скачанное/локальное видео. Для аудио оба = source.path.
            transcribe_settings = _transcribe_settings_for(self._transcriber)
            transcript_fp: str | None = None
            srt_path: Path | None = None

            if is_video:
                if task.status != TaskStatus.PROCESSING or task.stage is None:
                    await self._set(
                        task,
                        status=TaskStatus.PROCESSING,
                        stage=PipelineStage.VIDEO_INGEST,
                        progress=0,
                        error=None,
                        lease=lease,
                    )
                if (
                    isinstance(source, VideoUrlSource)
                    and manifest is not None
                    and manifest.media_artifact is not None
                    and input_store is not None
                ):
                    # Видео по ссылке уже зафиксировано в хранилище — повторно по URL не качаем.
                    safe_video_name = safe_input_filename(
                        manifest.media_artifact.filename, default="video.mp4"
                    )
                    local_video = await input_store.download_verified_artifact(
                        manifest.media_artifact,
                        work_dir / "video_src" / safe_video_name,
                        label="media",
                        task_id=task.task_id,
                    )
                    source = VideoFileSource(path=local_video)
                else:
                    local_video = await self._ingestor.ingest(
                        source, output_dir=work_dir / "video_src"
                    )
                    if isinstance(source, VideoUrlSource) and input_store is not None:
                        # До извлечения аудио и первой генерации фиксируем скачанное видео
                        # в долговечном хранилище с SHA-256 и обновляем манифест в БД.
                        await self._ensure_lease_active(task.task_id, lease)
                        prev_manifest = task.input_manifest
                        captured_ref = await input_store.capture_video_url_media(task, local_video)
                        try:
                            await self._persist_task(task, lease)
                        except TaskOwnershipLost:
                            task.input_manifest = prev_manifest
                            await self._cleanup_stray_artifacts_if_deleted(
                                task.task_id, captured_only=True
                            )
                            raise
                        except Exception:
                            # Откатываем in-memory манифест, чтобы except-ветка не сохранила
                            # ссылку на удалённый captured-объект при восстановлении БД.
                            task.input_manifest = prev_manifest
                            with contextlib.suppress(Exception):
                                await self._storage.delete_prefix(
                                    f"tasks/{task.task_id}/inputs/captured/"
                                )
                            raise
                        manifest = parse_manifest(task.input_manifest)
                        _ = captured_ref

                cut_source = local_video
                cut_stage = PipelineStage.VIDEO_CUT

                if checkpoints is not None:
                    media_sha256: str | None = None
                    if manifest is not None and manifest.media_artifact is not None:
                        media_sha256 = manifest.media_artifact.sha256
                    elif local_video.is_file():
                        media_sha256, _ = await asyncio.to_thread(sha256_file, local_video)
                    if media_sha256 is not None:
                        transcript_fp = compute_transcript_fingerprint(
                            media_sha256=media_sha256,
                            transcribe_settings=transcribe_settings,
                        )
                        loaded_transcript = await checkpoints.load_transcript(
                            fingerprint=transcript_fp,
                            target_path=work_dir / "transcribe" / "transcript.srt",
                        )
                        if loaded_transcript is not None:
                            srt_path = loaded_transcript.srt_path
                            record_checkpoint_hit(
                                stage="transcribe",
                                work_unit="lecture",
                                model=loaded_transcript.ref.transcribe_model,
                                effort=None,
                            )
                            if task.progress_pct < plan.scale(PipelineStage.TRANSCRIBE, 100):
                                await self._set(
                                    task,
                                    stage=task.stage or PipelineStage.TRANSCRIBE,
                                    progress=plan.scale(PipelineStage.TRANSCRIBE, 100),
                                    lease=lease,
                                )

                if srt_path is None:
                    await self._set(
                        task,
                        stage=PipelineStage.AUDIO_EXTRACT,
                        progress=plan.stage_start(PipelineStage.AUDIO_EXTRACT),
                        lease=lease,
                    )
                    audio_for_transcribe = await self._ingestor.extract_audio(
                        local_video, output_dir=work_dir / "extracted_audio"
                    )
            else:
                audio_for_transcribe = source.path
                cut_source = source.path
                cut_stage = PipelineStage.AUDIO_CUT

                if checkpoints is not None:
                    media_sha256 = None
                    if manifest is not None and manifest.media_artifact is not None:
                        media_sha256 = manifest.media_artifact.sha256
                    elif source.path.is_file():
                        media_sha256, _ = await asyncio.to_thread(sha256_file, source.path)
                    if media_sha256 is not None:
                        transcript_fp = compute_transcript_fingerprint(
                            media_sha256=media_sha256,
                            transcribe_settings=transcribe_settings,
                        )
                        loaded_transcript = await checkpoints.load_transcript(
                            fingerprint=transcript_fp,
                            target_path=work_dir / "transcribe" / "transcript.srt",
                        )
                        if loaded_transcript is not None:
                            srt_path = loaded_transcript.srt_path
                            record_checkpoint_hit(
                                stage="transcribe",
                                work_unit="lecture",
                                model=loaded_transcript.ref.transcribe_model,
                                effort=None,
                            )
                            if (
                                task.status != TaskStatus.PROCESSING
                                or task.progress_pct < plan.scale(PipelineStage.TRANSCRIBE, 100)
                            ):
                                await self._set(
                                    task,
                                    status=TaskStatus.PROCESSING,
                                    stage=task.stage or PipelineStage.TRANSCRIBE,
                                    progress=plan.scale(PipelineStage.TRANSCRIBE, 100),
                                    lease=lease,
                                )

                if srt_path is None:
                    await self._set(
                        task,
                        status=TaskStatus.PROCESSING,
                        stage=PipelineStage.TRANSCRIBE,
                        progress=0,
                        error=None,
                        lease=lease,
                    )

            if srt_path is None:
                await self._set(
                    task,
                    stage=PipelineStage.TRANSCRIBE,
                    progress=plan.stage_start(PipelineStage.TRANSCRIBE),
                    lease=lease,
                )

                async def transcribe_progress(pct: int):
                    # При активных чекпоинтах 100% стадии TRANSCRIBE фиксируется только
                    # атомарно в save_transcript() после заливки SRT в хранилище.
                    capped = min(pct, 99) if checkpoints is not None else pct
                    await self._set(
                        task,
                        stage=PipelineStage.TRANSCRIBE,
                        progress=plan.scale(PipelineStage.TRANSCRIBE, capped),
                        lease=lease,
                    )

                srt_path = await self._transcriber.transcribe(
                    audio_path=audio_for_transcribe,
                    output_dir=work_dir / "transcribe",
                    on_progress=transcribe_progress,
                    on_usage=transcribe_usage,
                )
                if checkpoints is not None and transcript_fp is not None and srt_path.is_file():
                    raw_provider = transcribe_meta.get("provider") or transcribe_settings.get(
                        "provider"
                    )
                    raw_model = transcribe_meta.get("model") or transcribe_settings.get("model")
                    await checkpoints.save_transcript(
                        srt_path=srt_path,
                        fingerprint=transcript_fp,
                        transcribe_provider=str(raw_provider) if raw_provider else None,
                        transcribe_model=str(raw_model) if raw_model else None,
                        stage=PipelineStage.TRANSCRIBE,
                        stage_progress_pct=100,
                    )
                else:
                    # Инкрементальный персист: transcribe доезжает ДО появления structurize.
                    await self._persist_usage(task, acc, lease=lease)

            # Стадия кадров из видео: только когда нет документа (документ приоритетнее)
            # и источник — видео. Кадры НЕ влияют на структуризацию (дизайн §4):
            # привязка к секциям — после structurize по таймкодам.
            video_frames: list[SlideImage] = []
            if slide_provider is None and video_slide_provider_factory is not None and is_video:
                acc.set_mode(source="video", slides_origin="video_extracted")
                if task.stage not in (
                    PipelineStage.STRUCTURIZE,
                    PipelineStage.AUDIO_CUT,
                    PipelineStage.VIDEO_CUT,
                    PipelineStage.EXPORT,
                ):
                    await self._set(
                        task,
                        stage=PipelineStage.VIDEO_SLIDES,
                        progress=plan.stage_start(PipelineStage.VIDEO_SLIDES),
                        lease=lease,
                    )

                async def frames_usage(payload: dict):
                    acc.record_llm("video_slides", payload)

                frames_provider = video_slide_provider_factory(local_video, srt_path)
                if (
                    self._storage is not None
                    and hasattr(self._repo, "save_checkpoint_fenced")
                    and hasattr(frames_provider, "attach_checkpoint_store")
                ):

                    def _snapshot_usage() -> dict:
                        acc.compute_total()
                        task.usage = acc.usage
                        return task.usage

                    frames_provider.attach_checkpoint_store(
                        VideoFrameCheckpointStore(
                            task_id=task.task_id,
                            repository=self._repo,
                            storage=self._storage,
                            work_dir=work_dir / "frames",
                            video_sha256=(
                                manifest.media_artifact.sha256
                                if (manifest is not None and manifest.media_artifact is not None)
                                else None
                            ),
                            lease=lease,
                            clock=self._clock,
                            usage_provider=_snapshot_usage,
                        )
                    )
                try:
                    video_frames = await frames_provider.get_slides(
                        output_dir=work_dir / "frames",
                        on_usage=frames_usage,
                    )
                except TaskOwnershipLost:
                    await self._cleanup_stray_artifacts_if_deleted(task.task_id)
                    raise
                except Exception as frames_error:  # noqa: BLE001 — стадия кадров
                    # никогда не роняет задачу (философия no_slides, дизайн §10)
                    logger.warning(
                        "Стадия кадров упала для task=%s, конспект без кадров: %s",
                        task.task_id,
                        frames_error,
                    )
                    video_frames = []
                await self._persist_usage(task, acc, lease=lease)

            slide_items: list[SlideAsset] = []
            if slide_provider is not None:
                # Единственный источник документных слайдов — приложенный документ,
                # slides_origin — "document". Видео-кадры (см. выше) идут отдельным
                # путём и объединяются с slide_items только после structurize.
                acc.set_mode(
                    source="video" if is_video else "audio",
                    slides_origin="document",
                )
                if task.stage not in (
                    PipelineStage.STRUCTURIZE,
                    PipelineStage.AUDIO_CUT,
                    PipelineStage.VIDEO_CUT,
                    PipelineStage.EXPORT,
                ):
                    await self._set(
                        task,
                        stage=PipelineStage.SLIDES,
                        progress=plan.stage_start(PipelineStage.SLIDES),
                        lease=lease,
                    )
                loaded_deck_pages = None
                deck_fp: str | None = None
                deck_sha256: str | None = None
                if checkpoints is not None and isinstance(slide_provider, DocumentSlideProvider):
                    if manifest is not None and manifest.deck_artifact is not None:
                        deck_sha256 = manifest.deck_artifact.sha256
                    elif slide_provider.slides_path.is_file():
                        deck_sha256, _ = await asyncio.to_thread(
                            sha256_file, slide_provider.slides_path
                        )
                    if deck_sha256 is not None:
                        deck_fp = compute_deck_pages_fingerprint(
                            deck_sha256=deck_sha256,
                            deck_suffix=slide_provider.slides_path.suffix.lower(),
                        )
                        loaded_deck_pages = await checkpoints.load_deck_pages(
                            fingerprint=deck_fp,
                            deck_sha256=deck_sha256,
                            output_dir=work_dir / "slides",
                        )
                if loaded_deck_pages is not None:
                    slide_items = loaded_deck_pages.assets
                    record_checkpoint_hit(
                        stage="slides",
                        work_unit="deck",
                        model=None,
                        effort=None,
                    )
                    if task.progress_pct < plan.scale(PipelineStage.SLIDES, 100):
                        await self._set(
                            task,
                            stage=task.stage or PipelineStage.SLIDES,
                            progress=plan.scale(PipelineStage.SLIDES, 100),
                            lease=lease,
                        )
                else:
                    provided_slides = await slide_provider.get_slides(
                        output_dir=work_dir / "slides",
                        on_usage=None,
                    )
                    slide_items = [
                        item
                        if isinstance(item, SlideAsset)
                        else SlideAsset(
                            slide_num=index,
                            path=item.path,
                            origin="document",
                            extracted_text=item.extracted_text or "",
                            native_text_quality="good" if item.extracted_text else "none",
                        )
                        for index, item in enumerate(provided_slides, start=1)
                    ]
                    if (
                        checkpoints is not None
                        and deck_fp is not None
                        and deck_sha256 is not None
                        and slide_items
                    ):
                        await checkpoints.save_deck_pages(
                            fingerprint=deck_fp,
                            deck_sha256=deck_sha256,
                            assets=slide_items,
                            stage=PipelineStage.SLIDES,
                            stage_progress_pct=100,
                        )

            media_kind = "video" if is_video else "audio"
            slides_origin = (
                "document"
                if slide_provider is not None
                else (
                    "video_extracted"
                    if (video_slide_provider_factory is not None and is_video)
                    else "none"
                )
            )
            if video_frames:
                slide_items = [
                    SlideAsset(
                        slide_num=index,
                        path=item.path,
                        origin="video",
                        timestamp=item.timestamp,
                        caption=item.caption,
                    )
                    for index, item in enumerate(video_frames, start=1)
                ]

            loaded_final = None
            srt_sha256_for_final: str | None = None
            slides_signature: str | None = None
            structurize_config: dict[str, object] = {}
            if checkpoints is not None:
                if checkpoints.state.transcript is not None:
                    srt_sha256_for_final = checkpoints.state.transcript.srt_sha256
                elif srt_path.is_file():
                    srt_sha256_for_final = sha256_text(
                        await asyncio.to_thread(srt_path.read_text, encoding="utf-8")
                    )
                if srt_sha256_for_final is not None:
                    slides_signature = await asyncio.to_thread(
                        _compute_slides_signature, slide_items
                    )
                    if hasattr(self._structurizer, "structurize_fingerprint_inputs"):
                        structurize_config = self._structurizer.structurize_fingerprint_inputs()
                    existing_plan_id = (
                        checkpoints.state.topics_plan.plan_id
                        if checkpoints.state.topics_plan is not None
                        else None
                    )
                    final_fp = compute_final_structure_fingerprint(
                        srt_sha256=srt_sha256_for_final,
                        media_kind=media_kind,
                        slides_origin=slides_origin,
                        slides_signature=slides_signature,
                        structurize_config=structurize_config,
                        plan_id=existing_plan_id,
                    )
                    loaded_final = await checkpoints.load_final_structure(
                        fingerprint=final_fp,
                        srt_sha256=srt_sha256_for_final,
                        media_kind=media_kind,
                        slides_origin=slides_origin,
                        plan_id=existing_plan_id,
                    )

            alignment_diagnostic = work_dir / "structurize" / "document-slide-alignment.json"
            if loaded_final is not None:
                topics = loaded_final.topics
                slide_placements = loaded_final.slide_placements
                representation = loaded_final.representation
                if loaded_final.alignment_diagnostic is not None:
                    alignment_diagnostic.parent.mkdir(parents=True, exist_ok=True)
                    await asyncio.to_thread(
                        alignment_diagnostic.write_text,
                        json.dumps(loaded_final.alignment_diagnostic, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                record_checkpoint_hit(
                    stage="final_structure",
                    work_unit="lecture",
                    model=None,
                    effort=None,
                    transcript_representation=(representation.version if representation else None),
                    representation_fingerprint=(
                        representation.fingerprint if representation else None
                    ),
                )
                if task.progress_pct < plan.scale(PipelineStage.STRUCTURIZE, 100):
                    await self._set(
                        task,
                        stage=task.stage or PipelineStage.STRUCTURIZE,
                        progress=plan.scale(PipelineStage.STRUCTURIZE, 100),
                        lease=lease,
                    )
            else:
                await self._set(
                    task,
                    stage=PipelineStage.STRUCTURIZE,
                    progress=plan.stage_start(PipelineStage.STRUCTURIZE),
                    lease=lease,
                )

                async def structurize_progress(pct: int):
                    # При активных чекпоинтах 100% STRUCTURIZE фиксируется атомарно
                    # в save_final_structure() перед нарезкой и экспортом.
                    capped = min(pct, 99) if checkpoints is not None else pct
                    await self._set(
                        task,
                        stage=PipelineStage.STRUCTURIZE,
                        progress=plan.scale(PipelineStage.STRUCTURIZE, capped),
                        lease=lease,
                    )

                structurize_kwargs = {
                    "srt_path": srt_path,
                    "output_dir": work_dir / "structurize",
                    "on_progress": structurize_progress,
                    "on_usage": structurize_usage,
                }
                structurize_parameters = inspect.signature(
                    self._structurizer.structurize
                ).parameters
                if "slide_assets" in structurize_parameters:
                    structurize_kwargs["slide_assets"] = (
                        slide_items if slides_origin == "document" else []
                    )
                    structurize_kwargs["context"] = StructurizeContext(
                        source_kind="video" if is_video else "audio",
                        local_video_path=local_video if is_video else None,
                    )
                else:  # transitional compatibility for third-party/test adapters
                    structurize_kwargs["slide_images"] = (
                        [asset.path for asset in slide_items] if slides_origin == "document" else []
                    )
                if checkpoints is not None and "checkpoints" in structurize_parameters:
                    structurize_kwargs["checkpoints"] = checkpoints
                raw_structurize_result = await self._structurizer.structurize(**structurize_kwargs)
                structurize_result = (
                    raw_structurize_result
                    if isinstance(raw_structurize_result, StructurizeResult)
                    else StructurizeResult(raw_structurize_result)
                )
                topics = structurize_result.topics
                slide_placements = structurize_result.slide_placements
                representation = structurize_result.representation
                await self._persist_usage(task, acc, lease=lease)

                if video_frames:
                    # G: привязка кадров к секциям по таймкодам + монотонизация
                    bind_frames_to_sections(video_frames, topics)
                    # Маркеры <!-- slide:N --> внутри content секций — позиция
                    # кадра между абзацами (взвешенная пропорция по timestamp)
                    place_slides_in_sections(video_frames, topics)
                    placement_by_slide: dict[int, SlidePlacement] = {}
                    for global_section_id, section in enumerate(
                        section for topic in topics for section in topic.sections
                    ):
                        for slide_num in section.slide_indices:
                            placement_by_slide[slide_num] = SlidePlacement(
                                slide_num,
                                "inline",
                                global_section_id,
                                anchor_confidence="fallback",
                                fallback_reason="video_timestamp",
                            )
                    slide_placements = tuple(
                        placement_by_slide.get(
                            asset.slide_num,
                            SlidePlacement(
                                asset.slide_num,
                                "appendix",
                                None,
                                anchor_confidence="none",
                                fallback_reason="video_unassigned",
                            ),
                        )
                        for asset in slide_items
                    )

                # Долговечно сохраняем полную структуру (с маркерами слайдов) ДО нарезки и экспорта.
                if (
                    checkpoints is not None
                    and srt_sha256_for_final is not None
                    and slides_signature is not None
                ):
                    saved_plan_id = (
                        checkpoints.state.topics_plan.plan_id
                        if checkpoints.state.topics_plan is not None
                        else None
                    )
                    final_save_fp = compute_final_structure_fingerprint(
                        srt_sha256=srt_sha256_for_final,
                        media_kind=media_kind,
                        slides_origin=slides_origin,
                        slides_signature=slides_signature,
                        structurize_config=structurize_config,
                        plan_id=saved_plan_id,
                    )
                    alignment_diag_payload: dict[str, object] | None = None
                    if alignment_diagnostic.is_file():
                        with contextlib.suppress(OSError, json.JSONDecodeError):
                            loaded_diag = json.loads(
                                await asyncio.to_thread(
                                    alignment_diagnostic.read_text, encoding="utf-8"
                                )
                            )
                            if isinstance(loaded_diag, dict):
                                alignment_diag_payload = loaded_diag
                    await checkpoints.save_final_structure(
                        plan_id=saved_plan_id,
                        fingerprint=final_save_fp,
                        srt_sha256=srt_sha256_for_final,
                        media_kind=media_kind,
                        slides_origin=slides_origin,
                        topics=topics,
                        slide_placements=slide_placements,
                        representation=representation,
                        alignment_diagnostic=alignment_diag_payload,
                        stage=PipelineStage.STRUCTURIZE,
                        stage_progress_pct=100,
                    )

            sections = [s for t in topics for s in t.sections]
            cutter = cutter_factory(
                source, audio_cutter=self._audio_cutter, video_cutter=self._video_cutter
            )
            await self._set(
                task, stage=cut_stage, progress=plan.stage_start(cut_stage), lease=lease
            )
            fragments = await cutter.cut(
                source_path=cut_source,
                sections=sections,
                output_dir=work_dir / ("video" if is_video else "audio"),
            )

            await self._set(
                task,
                stage=PipelineStage.EXPORT,
                progress=plan.stage_start(PipelineStage.EXPORT),
                lease=lease,
            )
            export_kwargs = {
                "topics": topics,
                "media_fragments": fragments,
                "output_dir": work_dir / "export",
                "media_kind": media_kind,
            }
            export_parameters = inspect.signature(self._exporter.export).parameters
            if "slide_assets" in export_parameters:
                export_kwargs["slide_assets"] = slide_items
                export_kwargs["slide_placements"] = slide_placements
            else:  # transitional compatibility for third-party/test adapters
                export_kwargs["slide_images"] = slide_items
            export_result = await self._exporter.export(**export_kwargs)
            output_root = export_result.output_root

            if alignment_diagnostic.is_file():
                try:
                    shutil.copy2(alignment_diagnostic, output_root / alignment_diagnostic.name)
                except OSError as error:
                    logger.warning("document alignment diagnostics export failed: %s", error)

            # После DONE локальный work_dir удаляется worker-ом. Сохраняем SRT
            # рядом с экспортом, чтобы /transcript не зависел от scratch.
            if srt_path.is_file():
                shutil.copy2(srt_path, output_root / "transcript.srt")

            # structure.json — нейтральное дерево с РЕАЛЬНЫМИ ключами MinIO.
            # При публикации в хранилище каждая попытка получает неизменяемый
            # изолированный префикс results/<task_id>/attempts/<token>-<uuid>/,
            # поэтому просроченный владелец не может стереть или перезаписать
            # объекты победителя даже запоздалым delete_prefix или PUT.
            attempt_prefix: str | None = None
            if self._storage is not None:
                token_part = lease.lease_token if lease is not None else 0
                attempt_prefix = attempt_results_prefix(
                    task.task_id, f"{token_part}-{uuid4().hex[:12]}"
                )

            structure_metadata = (
                {"transcript_representation": representation.to_dict()}
                if representation is not None
                else None
            )
            structure = build_structure(
                topics=topics,
                media_targets=export_result.media_targets,
                slide_targets=export_result.slide_targets,
                output_root=output_root,
                task_id=task.task_id,
                media_kind=media_kind,
                metadata=structure_metadata,
                result_prefix=attempt_prefix,
            )
            structure_path = output_root / "structure.json"
            structure_path.write_text(
                json.dumps(structure, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            # Граница S3-выход: результат — папка объектов под уникальным префиксом
            # попытки results/<task_id>/attempts/<attempt_id>/; после атомарного
            # выбора победителя в БД единственный победитель публикует канонический
            # указатель results/<task_id>/output/structure.json для читального зала.
            try:
                if self._storage is not None and attempt_prefix is not None:
                    await self._ensure_lease_active(task.task_id, lease)
                    await self._storage.delete_prefix(attempt_prefix)
                    try:
                        # ЕДИНАЯ формула ключа (result_key) с build_structure -> ключи в
                        # structure.json совпадают с реально залитыми объектами попытки.
                        for path in sorted(output_root.rglob("*")):
                            if path.is_file():
                                await self._ensure_lease_active(task.task_id, lease)
                                await self._storage.upload_file(
                                    path,
                                    result_key(
                                        path,
                                        output_root,
                                        task.task_id,
                                        result_prefix=attempt_prefix,
                                    ),
                                )
                    except TaskOwnershipLost:
                        await self._cleanup_lost_attempt_artifacts(task.task_id, attempt_prefix)
                        raise
                    except BaseException:
                        await self._delete_attempt_prefix_best_effort(attempt_prefix)
                        raise
                    result_path = attempt_prefix
                else:
                    local_zip = work_dir / "export" / "result.zip"
                    zip_dir(output_root, local_zip, base=output_root.parent)
                    result_path = str(local_zip)

                async def _after_done_persisted() -> bool:
                    if self._storage is not None:
                        published = await self._publish_canonical_structure_pointer(
                            task.task_id, structure_path
                        )
                        if not published:
                            logger.error(
                                "Канонический structure.json для task=%s не опубликован; "
                                "done-вебхук не отправлен (DONE уже зафиксирован в БД)",
                                task.task_id,
                            )
                            return False
                    return True

                try:
                    await self._set(
                        task,
                        status=TaskStatus.DONE,
                        stage=PipelineStage.EXPORT,
                        progress=100,
                        result_path=result_path,
                        error=None,
                        terminal_state=terminal_state,
                        lease=lease,
                        on_terminal_persisted=on_terminal_persisted,
                        after_terminal_persisted=_after_done_persisted,
                    )
                except Exception as done_exc:
                    if _is_transient_db_error(done_exc):
                        # БД недоступна после исчерпания ретраев на фиксации DONE:
                        # не переводим задачу в ложный FAILED, не шлём failed-вебхук и
                        # не удаляем attempt_prefix (исход последнего коммита неизвестен).
                        done_commit_transient_failure = True
                        logger.error(
                            "Не удалось зафиксировать DONE для task=%s из-за транзиентного "
                            "сбоя БД; задача не переводится в FAILED: %s",
                            task.task_id,
                            done_exc,
                        )
                    raise
            except TaskOwnershipLost:
                await self._cleanup_lost_attempt_artifacts(task.task_id, attempt_prefix)
                raise
            return result_path
        except TaskOwnershipLost:
            logger.warning(
                "Потеряно право владения task=%s, останавливаем пайплайн без изменения БД",
                task.task_id,
            )
            raise
        except asyncio.CancelledError:
            # Пересчитываем принятый расход в памяти, но не пишем FAILED и не
            # воскрешаем удалённую задачу в БД.
            sync_usage_if_applicable()
            raise
        except (Exception, BaseExceptionGroup) as exc:
            if done_commit_transient_failure:
                await self._release_task_rpd_reservation(task.task_id)
                raise
            if any(
                not isinstance(leaf, (Exception, asyncio.CancelledError))
                for leaf in _flatten_leaves(exc)
            ):
                raise
            ownership_err = _extract_ownership_loss(exc)
            if ownership_err is not None:
                logger.warning(
                    "Потеряно право владения task=%s, останавливаем пайплайн без изменения БД",
                    task.task_id,
                )
                raise ownership_err from exc
            root_exc = _extract_non_deferrable_fatal_llm(exc) or primary_exception(exc)
            if isinstance(root_exc, asyncio.CancelledError):
                sync_usage_if_applicable()
                raise root_exc from exc
            if not isinstance(root_exc, Exception):
                raise

            deferrable_err = _extract_deferrable_rpd_error(exc)
            if (
                deferrable_err is not None
                and self._quota_defer_enabled
                and task.input_manifest is not None
                and hasattr(self._repo, "defer_for_quota_fenced")
            ):
                now = _as_utc(self._clock())
                wait_deadline_expired = task.wait_deadline_at is not None and now >= _as_utc(
                    task.wait_deadline_at
                )
                if not wait_deadline_expired:
                    sync_usage_if_applicable()
                    next_retry_at = _resolve_next_retry_at(deferrable_err, now)
                    reason = deferrable_err.quota_kind or deferrable_err.outcome or "rpd_exhausted"
                    # Освобождаем резерв и останавливаем heartbeat ДО сброса аренды в БД,
                    # чтобы renew_lease не увидел обнулённый owner_id и не отменил финализацию.
                    await self._release_task_rpd_reservation(task.task_id)
                    if on_terminal_persisted is not None:
                        callback_result = on_terminal_persisted()
                        if inspect.isawaitable(callback_result):
                            await callback_result
                    deferred = await self._repo.defer_for_quota_fenced(
                        task,
                        owner_id=lease.owner_id if lease is not None else None,
                        lease_token=lease.lease_token if lease is not None else None,
                        reason=reason,
                        quota_scope=deferrable_err.quota_scope,
                        next_retry_at=next_retry_at,
                        wait_deadline_duration=self._quota_wait_deadline,
                        now=now,
                    )
                    if deferred is None:
                        raise TaskOwnershipLost(
                            task.task_id,
                            lease.owner_id if lease is not None else "unknown",
                            lease.lease_token if lease is not None else 0,
                        ) from exc
                    task.status = deferred.status
                    task.progress_pct = deferred.progress_pct
                    task.error = None
                    task.error_code = None
                    task.result_path = None
                    task.owner_id = None
                    task.lease_expires_at = None
                    task.defer_reason = deferred.defer_reason
                    task.deferred_quota_scope = deferred.deferred_quota_scope
                    task.next_retry_at = deferred.next_retry_at
                    task.defer_count = deferred.defer_count
                    task.first_deferred_at = deferred.first_deferred_at
                    task.wait_deadline_at = deferred.wait_deadline_at
                    task.deadline_at = deferred.deadline_at
                    logger.info(
                        "Пайплайн отложил task=%s до сброса RPD "
                        "(reason=%s, scope=%s, next_retry_at=%s, defer_count=%d)",
                        task.task_id,
                        deferred.defer_reason,
                        deferred.deferred_quota_scope,
                        deferred.next_retry_at,
                        deferred.defer_count,
                    )
                    raise TaskDeferredForQuota(
                        task.task_id,
                        reason=deferred.defer_reason or reason,
                        quota_scope=deferred.deferred_quota_scope,
                        next_retry_at=deferred.next_retry_at,
                        defer_count=deferred.defer_count,
                        wait_deadline_at=deferred.wait_deadline_at,
                    ) from exc
                root_exc = deferrable_err

            transient_err = _extract_deferrable_transient_llm_error(exc)
            if (
                transient_err is not None
                and self._quota_defer_enabled
                and self._transient_defer_max_attempts > 0
                and task.defer_count < self._transient_defer_max_attempts
                and task.input_manifest is not None
                and hasattr(self._repo, "defer_for_quota_fenced")
            ):
                now = _as_utc(self._clock())
                next_retry_at = _resolve_transient_next_retry_at(
                    transient_err,
                    now,
                    base_delay=self._transient_defer_base_delay,
                    defer_count=task.defer_count,
                )
                wait_deadline_expired = task.wait_deadline_at is not None and (
                    now >= _as_utc(task.wait_deadline_at)
                    or next_retry_at >= _as_utc(task.wait_deadline_at)
                )
                task_deadline_expired = task.deadline_at is not None and now >= _as_utc(
                    task.deadline_at
                )
                if not wait_deadline_expired and not task_deadline_expired:
                    sync_usage_if_applicable()
                    reason = _transient_defer_reason(transient_err)
                    prev_checkpoints = task.checkpoints
                    task.checkpoints = _clear_indeterminate_units(task.checkpoints)
                    await self._release_task_rpd_reservation(task.task_id)
                    if on_terminal_persisted is not None:
                        callback_result = on_terminal_persisted()
                        if inspect.isawaitable(callback_result):
                            await callback_result
                    deferred = await self._repo.defer_for_quota_fenced(
                        task,
                        owner_id=lease.owner_id if lease is not None else None,
                        lease_token=lease.lease_token if lease is not None else None,
                        reason=reason,
                        quota_scope=transient_err.quota_scope,
                        next_retry_at=next_retry_at,
                        wait_deadline_duration=self._quota_wait_deadline,
                        now=now,
                    )
                    if deferred is None:
                        task.checkpoints = prev_checkpoints
                        raise TaskOwnershipLost(
                            task.task_id,
                            lease.owner_id if lease is not None else "unknown",
                            lease.lease_token if lease is not None else 0,
                        ) from exc
                    task.status = deferred.status
                    task.progress_pct = deferred.progress_pct
                    task.checkpoints = deferred.checkpoints
                    task.error = None
                    task.error_code = None
                    task.result_path = None
                    task.owner_id = None
                    task.lease_expires_at = None
                    task.defer_reason = deferred.defer_reason
                    task.deferred_quota_scope = deferred.deferred_quota_scope
                    task.next_retry_at = deferred.next_retry_at
                    task.defer_count = deferred.defer_count
                    task.first_deferred_at = deferred.first_deferred_at
                    task.wait_deadline_at = deferred.wait_deadline_at
                    task.deadline_at = deferred.deadline_at
                    logger.info(
                        "Пайплайн отложил task=%s после временного сбоя LLM "
                        "(reason=%s, next_retry_at=%s, defer_count=%d/%d)",
                        task.task_id,
                        deferred.defer_reason,
                        deferred.next_retry_at,
                        deferred.defer_count,
                        self._transient_defer_max_attempts,
                    )
                    raise TaskDeferredForQuota(
                        task.task_id,
                        reason=deferred.defer_reason or reason,
                        quota_scope=deferred.deferred_quota_scope,
                        next_retry_at=deferred.next_retry_at,
                        defer_count=deferred.defer_count,
                        wait_deadline_at=deferred.wait_deadline_at,
                    ) from exc
                root_exc = transient_err

            await self._release_task_rpd_reservation(task.task_id)
            logger.warning("Пайплайн упал для task=%s: %s", task.task_id, root_exc)
            if isinstance(root_exc, MediaIngestError) and root_exc.diagnostic:
                logger.warning(
                    "Диагностика media ingest task=%s source=%s reason=%s: %s",
                    task.task_id,
                    root_exc.source_kind,
                    root_exc.reason,
                    root_exc.diagnostic,
                )
            # Best-effort: пересчитать total и сохранить частичный расход,
            # чтобы он доехал на FAILED/INTERRUPTED.
            sync_usage_if_applicable()
            # Классифицируем исходное исключение в машинный код для платформы (retry-решение).
            code = classify_error(root_exc)
            tb = "".join(
                traceback.format_exception(type(root_exc), root_exc, root_exc.__traceback__)
            )
            await self._set(
                task,
                status=TaskStatus.FAILED,
                error=f"{root_exc}\n{tb}",
                error_code=code,
                terminal_state=terminal_state,
                lease=lease,
                on_terminal_persisted=on_terminal_persisted,
            )
            if root_exc is exc:
                raise
            raise root_exc from exc
