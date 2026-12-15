from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import shutil
import traceback
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

from lecturelog.application.durable_inputs import (
    TaskInputStore,
    parse_manifest,
    verify_local_artifact,
)
from lecturelog.application.error_classifier import classify_error, primary_exception
from lecturelog.application.factories import cutter_factory
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.usage_accumulator import UsageAccumulator
from lecturelog.domain.durable_inputs import safe_input_filename, task_artifacts_prefix
from lecturelog.domain.enums import PipelineStage, TaskStatus
from lecturelog.domain.exceptions import MediaIngestError, TaskOwnershipLost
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
from lecturelog.infrastructure.export.structure import build_structure, result_key
from lecturelog.infrastructure.export.zip_utils import zip_dir
from lecturelog.infrastructure.frames.binding import bind_frames_to_sections
from lecturelog.infrastructure.frames.placement import place_slides_in_sections
from lecturelog.infrastructure.llm.telemetry import RouterTelemetrySink, bind_task_telemetry
from lecturelog.infrastructure.slides.document_provider import DocumentSlideProvider

logger = logging.getLogger(__name__)

# Терминальные статусы: только на них шлём вебхук платформе.
_TERMINAL = {TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.INTERRUPTED}


def _utcnow() -> datetime:
    return datetime.now(UTC)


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

    async def _persist_task(self, task: Task, lease: TaskLease | None) -> None:
        """Зафиксировать состояние задачи; при наличии аренды — с fencing-проверкой в БД."""
        if lease is not None and hasattr(self._repo, "update_fenced"):
            ok = await self._repo.update_fenced(
                task,
                owner_id=lease.owner_id,
                lease_token=lease.lease_token,
                now=self._clock(),
            )
            if not ok:
                raise TaskOwnershipLost(task.task_id, lease.owner_id, lease.lease_token)
            return
        await self._repo.update(task)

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
                await self._storage.delete_prefix(f"results/{task_id}/")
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
    ):
        is_terminal = status in _TERMINAL
        if is_terminal and terminal_state is not None and terminal_state.get("published"):
            return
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
        await self._persist_task(task, lease)

        # Пуш платформе только на терминальных статусах и только после успешного
        # атомарного фикса в БД (исключает дублирующие вебхуки от устаревших владельцев).
        if is_terminal:
            if terminal_state is not None:
                terminal_state["published"] = True
            # Останавливаем heartbeat сразу после фикса терминального статуса в БД и ДО
            # сетевого вызова вебхука, чтобы renew_lease не принял сброшенную аренду за
            # потерю владения и не отменил доставку вебхука.
            if on_terminal_persisted is not None:
                callback_result = on_terminal_persisted()
                if inspect.isawaitable(callback_result):
                    await callback_result
            if self._webhook is not None:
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

        # Накопитель расхода: source-ось известна сразу; slides_origin уточняется
        # после того, как определится фактически отработавший провайдер слайдов.
        acc = UsageAccumulator()
        acc.set_mode(source="video" if is_video else "audio", slides_origin="none")
        terminal_state: dict[str, bool] = {"published": False}

        def sync_usage_if_applicable() -> None:
            # Не затираем ранее сохранённый расход предыдущей попытки пустым acc.usage
            # при падении или отмене до первой стадии.
            if any(k != "total" for k in acc.usage) or not task.usage:
                acc.compute_total()
                task.usage = acc.usage

        # Нейтральное зерно от провайдеров; стадию навешивают эти closure'ы.
        async def transcribe_usage(payload: dict):
            acc.record_transcribe(payload)

        async def structurize_usage(payload: dict):
            acc.record_llm("structurize", payload)

        try:
            manifest = parse_manifest(task.input_manifest)
            input_store = TaskInputStore(self._storage) if self._storage is not None else None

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
            if is_video:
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

                await self._set(
                    task,
                    stage=PipelineStage.AUDIO_EXTRACT,
                    progress=plan.stage_start(PipelineStage.AUDIO_EXTRACT),
                    lease=lease,
                )
                audio_for_transcribe = await self._ingestor.extract_audio(
                    local_video, output_dir=work_dir / "extracted_audio"
                )
                cut_source = local_video
                cut_stage = PipelineStage.VIDEO_CUT
            else:
                await self._set(
                    task,
                    status=TaskStatus.PROCESSING,
                    stage=PipelineStage.TRANSCRIBE,
                    progress=0,
                    error=None,
                    lease=lease,
                )
                audio_for_transcribe = source.path
                cut_source = source.path
                cut_stage = PipelineStage.AUDIO_CUT

            await self._set(
                task,
                stage=PipelineStage.TRANSCRIBE,
                progress=plan.stage_start(PipelineStage.TRANSCRIBE),
                lease=lease,
            )

            async def transcribe_progress(pct: int):
                await self._set(
                    task,
                    stage=PipelineStage.TRANSCRIBE,
                    progress=plan.scale(PipelineStage.TRANSCRIBE, pct),
                    lease=lease,
                )

            srt_path = await self._transcriber.transcribe(
                audio_path=audio_for_transcribe,
                output_dir=work_dir / "transcribe",
                on_progress=transcribe_progress,
                on_usage=transcribe_usage,
            )
            # Инкрементальный персист: transcribe доезжает ДО появления structurize.
            await self._persist_usage(task, acc, lease=lease)

            # Стадия кадров из видео: только когда нет документа (документ приоритетнее)
            # и источник — видео. Кадры НЕ влияют на структуризацию (дизайн §4):
            # привязка к секциям — после structurize по таймкодам.
            video_frames: list[SlideImage] = []
            if slide_provider is None and video_slide_provider_factory is not None and is_video:
                acc.set_mode(source="video", slides_origin="video_extracted")
                await self._set(
                    task,
                    stage=PipelineStage.VIDEO_SLIDES,
                    progress=plan.stage_start(PipelineStage.VIDEO_SLIDES),
                    lease=lease,
                )

                async def frames_usage(payload: dict):
                    acc.record_llm("video_slides", payload)

                frames_provider = video_slide_provider_factory(local_video, srt_path)
                try:
                    video_frames = await frames_provider.get_slides(
                        output_dir=work_dir / "frames",
                        on_usage=frames_usage,
                    )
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
                await self._set(
                    task,
                    stage=PipelineStage.SLIDES,
                    progress=plan.stage_start(PipelineStage.SLIDES),
                    lease=lease,
                )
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

            await self._set(
                task,
                stage=PipelineStage.STRUCTURIZE,
                progress=plan.stage_start(PipelineStage.STRUCTURIZE),
                lease=lease,
            )

            async def structurize_progress(pct: int):
                await self._set(
                    task,
                    stage=PipelineStage.STRUCTURIZE,
                    progress=plan.scale(PipelineStage.STRUCTURIZE, pct),
                    lease=lease,
                )

            structurize_kwargs = {
                "srt_path": srt_path,
                "output_dir": work_dir / "structurize",
                "on_progress": structurize_progress,
                "on_usage": structurize_usage,
            }
            structurize_parameters = inspect.signature(self._structurizer.structurize).parameters
            if "slide_assets" in structurize_parameters:
                structurize_kwargs["slide_assets"] = slide_items
                structurize_kwargs["context"] = StructurizeContext(
                    source_kind="video" if is_video else "audio",
                    local_video_path=local_video if is_video else None,
                )
            else:  # transitional compatibility for third-party/test adapters
                structurize_kwargs["slide_images"] = [asset.path for asset in slide_items]
            raw_structurize_result = await self._structurizer.structurize(**structurize_kwargs)
            structurize_result = (
                raw_structurize_result
                if isinstance(raw_structurize_result, StructurizeResult)
                else StructurizeResult(raw_structurize_result)
            )
            topics = structurize_result.topics
            slide_placements = structurize_result.slide_placements
            await self._persist_usage(task, acc, lease=lease)

            if video_frames:
                # G: привязка кадров к секциям по таймкодам + монотонизация
                bind_frames_to_sections(video_frames, topics)
                # Маркеры <!-- slide:N --> внутри content секций — позиция
                # кадра между абзацами (взвешенная пропорция по timestamp)
                place_slides_in_sections(video_frames, topics)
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
            media_kind = "video" if is_video else "audio"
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

            alignment_diagnostic = work_dir / "structurize" / "document-slide-alignment.json"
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
            # Кладём в output_root, чтобы он попал и в пофайловую заливку, и в
            # автономный локальный zip.
            structure_metadata = (
                {"transcript_representation": structurize_result.representation.to_dict()}
                if structurize_result.representation is not None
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
            )
            (output_root / "structure.json").write_text(
                json.dumps(structure, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            # Граница S3-выход: результат — ПАПКА отдельных объектов под префиксом
            # results/<task_id>/, zip не хранится (собирается на лету при скачивании).
            # result_path хранит сам префикс. Без storage (автономия/unit-тесты) —
            # локальный zip из output/, result_path — путь к нему.
            try:
                if self._storage is not None:
                    await self._ensure_lease_active(task.task_id, lease)
                    prefix = f"results/{task.task_id}/"
                    # ЕДИНАЯ формула ключа (result_key) с build_structure -> ключи в
                    # structure.json совпадают с реально залитыми объектами.
                    for path in sorted(output_root.rglob("*")):
                        if path.is_file():
                            await self._ensure_lease_active(task.task_id, lease)
                            await self._storage.upload_file(
                                path, result_key(path, output_root, task.task_id)
                            )
                    result_path = prefix
                else:
                    local_zip = work_dir / "export" / "result.zip"
                    zip_dir(output_root, local_zip, base=output_root.parent)
                    result_path = str(local_zip)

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
                )
            except TaskOwnershipLost:
                await self._cleanup_stray_artifacts_if_deleted(task.task_id, include_results=True)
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
            root_exc = primary_exception(exc)
            if isinstance(root_exc, TaskOwnershipLost):
                logger.warning(
                    "Потеряно право владения task=%s, останавливаем пайплайн без изменения БД",
                    task.task_id,
                )
                raise root_exc from exc
            if isinstance(root_exc, asyncio.CancelledError):
                sync_usage_if_applicable()
                raise root_exc from exc
            if not isinstance(root_exc, Exception):
                raise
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
