from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.background import BackgroundTask

from lecturelog.api.dependencies import (
    get_cookie_store,
    get_presign_expiry,
    get_repository,
    get_storage,
    get_work_dir,
    get_worker,
)
from lecturelog.api.schemas import (
    CookieStatusResponse,
    CreateTaskResponse,
    ErrorResponse,
    ResultUrlResponse,
    TaskStatusResponse,
    TranscriptFailedError,
    TranscriptGoneError,
    TranscriptInvalidFormatError,
    TranscriptNotFoundError,
    UploadUrlRequest,
    UploadUrlResponse,
)
from lecturelog.application.durable_inputs import TaskInputStore, parse_manifest, sha256_file
from lecturelog.application.use_cases.create_task import CreateTaskUseCase
from lecturelog.application.use_cases.delete_task import DeleteTaskUseCase
from lecturelog.application.use_cases.get_result import GetResultUseCase
from lecturelog.application.use_cases.get_status import GetStatusUseCase
from lecturelog.application.use_cases.get_transcript import GetTranscriptUseCase
from lecturelog.application.worker import (
    TERMINAL_MARKER,
    PipelineJob,
    _has_active_lease,
    safe_task_dir,
)
from lecturelog.domain.checkpoints import is_valid_checkpoint_key, parse_task_checkpoints
from lecturelog.domain.durable_inputs import task_artifacts_prefix, task_inputs_prefix
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.exceptions import (
    DurableInputPersistError,
    InputIntegrityError,
    InvalidSource,
    ResultNotReady,
    TranscribeFailed,
)
from lecturelog.infrastructure.export.structure import (
    is_valid_task_result_prefix,
    transcript_result_key,
)
from lecturelog.infrastructure.export.zip_utils import zip_dir
from lecturelog.infrastructure.media.url_utils import is_url
from lecturelog.infrastructure.srt import srt_to_plain_text
from lecturelog.infrastructure.youtube.cookie_validation import (
    InvalidCookieFormat,
    validate_netscape_cookies,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1")

# Защита от заливки мусора: cookies.txt всегда мал (десятки КБ).
_MAX_COOKIE_BYTES = 1 * 1024 * 1024  # 1 МБ


def _transcript_srt_path(work_dir: Path, task_id: str) -> Path:
    return work_dir / task_id / "transcribe" / "transcript.srt"


def _safe_filename(filename: str) -> str:
    # Берём только basename и режем потенциально опасные сепараторы,
    # чтобы клиент не задал ключ вне своего uploads/<uuid>/ префикса.
    name = Path(filename).name.replace("\\", "_")
    return name or "upload.bin"


async def _assemble_result_zip(storage, prefix: str, dest_dir: Path) -> Path:
    """Собрать zip результата НА ЛЕТУ из объектов output/ под префиксом результата.

    Листит ключи строго под <prefix>/output/ (исключая чужие attempts/ при legacy-префиксе),
    скачивает их в dest_dir/src/output/... и зипует. Пустой листинг -> ResultNotReady.
    """
    prefix_norm = prefix.rstrip("/") + "/"
    output_prefix = f"{prefix_norm}output/"
    keys = await storage.list_keys(output_prefix)
    if not keys:
        raise ResultNotReady(prefix)
    src_root = dest_dir / "src"
    for key in keys:
        rel = key[len(prefix_norm) :]  # <prefix>/output/... -> output/...
        rel_path = PurePosixPath(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            continue
        await storage.download_file(key, src_root / rel)
    zip_path = dest_dir / "result.zip"
    zip_dir(src_root / "output", zip_path, base=src_root)
    return zip_path


@router.post(
    "/tasks",
    response_model=CreateTaskResponse,
    summary="Создать задачу обработки лекции",
    description="Принимает ровно один источник: audio | video | video_url | s3_key.",
    tags=["tasks"],
    responses={
        400: {"model": ErrorResponse, "description": "Некорректный или неоднозначный источник"},
        503: {
            "model": ErrorResponse,
            "description": "Не удалось сохранить входные данные в хранилище или БД",
        },
    },
)
async def create_task(
    request: Request,
    audio: Annotated[UploadFile | None, File()] = None,
    video: Annotated[UploadFile | None, File()] = None,
    video_url: Annotated[str | None, Form()] = None,
    s3_key: Annotated[str | None, Form()] = None,
    media: Annotated[str | None, Form()] = None,
    slides: Annotated[UploadFile | None, File()] = None,
    no_slides: Annotated[bool, Form()] = False,
    repository=Depends(get_repository),
    storage=Depends(get_storage),
    worker=Depends(get_worker),
    work_dir: Path = Depends(get_work_dir),
):
    sources_count = sum(x is not None for x in (audio, video, video_url, s3_key))
    if sources_count != 1:
        return JSONResponse(
            status_code=400,
            content={"detail": "Specify exactly one of: audio, video, video_url, s3_key"},
        )
    if video_url is not None and not is_url(video_url):
        return JSONResponse(
            status_code=400,
            content={"detail": "video_url должен быть http/https URL"},
        )
    if s3_key is not None and (media or "audio") not in ("audio", "video"):
        return JSONResponse(
            status_code=400,
            content={"detail": "media должен быть audio или video"},
        )
    # Инвариант «исходник-внутрь только через uploads/»: клиент не должен иметь
    # возможности протащить чужой/произвольный ключ бакета (IDOR) или выйти за
    # пределы uploads/ через traversal-сегменты (..).
    if s3_key is not None and (
        ".." in PurePosixPath(s3_key).parts or not s3_key.startswith("uploads/")
    ):
        return JSONResponse(
            status_code=400,
            content={"detail": "s3_key должен быть в uploads/"},
        )

    task_id = uuid4().hex
    task_dir = work_dir / task_id
    input_store = TaskInputStore(storage)
    frames_factory = request.app.state.frames_provider_factory

    async def _compensate_intake_failure() -> None:
        # Компенсирующая очистка: не оставляем бесхозных объектов в хранилище
        # и локальных файлов при отказе записи в MinIO, БД или очередь.
        try:
            await storage.delete_prefix(task_artifacts_prefix(task_id))
        except Exception as cleanup_exc:  # noqa: BLE001 — не маскируем исходную ошибку
            logger.warning(
                "Компенсирующая очистка хранилища для task=%s не удалась: %s",
                task_id,
                cleanup_exc.__class__.__name__,
            )
        shutil.rmtree(task_dir, ignore_errors=True)

    try:
        # Сначала фиксируем все входы и колоду в долговечном хранилище (tasks/<id>/inputs/),
        # затем пишем строку задачи в БД и ставим в очередь. Ответ API идёт только после этого.
        intake = await input_store.persist_intake(
            task_id=task_id,
            work_dir=work_dir,
            audio=audio,
            video=video,
            video_url=video_url,
            s3_key=s3_key,
            s3_media=media or "audio",
            slides=slides,
            no_slides=no_slides,
            frames_provider_factory=frames_factory,
        )

        async def enqueue(created_task_id: str) -> None:
            task = await repository.get(created_task_id)
            await worker.enqueue(
                PipelineJob(
                    task_id=created_task_id,
                    task=task,
                    source=intake.source,
                    slide_provider=intake.slide_provider,
                    work_dir=intake.work_dir,
                    video_slide_provider_factory=intake.video_slide_provider_factory,
                )
            )

        use_case = CreateTaskUseCase(repository=repository, enqueue=enqueue)
        # source_key сохраняем только для s3-источника (uploads/...), чтобы DELETE
        # позже мог удалить исходник; для остальных источников исходного объекта в
        # MinIO нет.
        created_id = await use_case.execute(
            source=intake.source,
            slides_path=intake.deck_path,
            source_key=s3_key if s3_key is not None else None,
            task_id=task_id,
            input_manifest=intake.manifest.model_dump(mode="json"),
        )
    except InvalidSource:
        await _compensate_intake_failure()
        raise
    except Exception as exc:
        logger.warning(
            "Отказ долговечного приёма task=%s: %s",
            task_id,
            exc.__class__.__name__,
        )
        await _compensate_intake_failure()
        raise DurableInputPersistError() from exc

    return CreateTaskResponse(task_id=created_id)


@router.post(
    "/uploads",
    response_model=UploadUrlResponse,
    summary="Получить presigned PUT для загрузки исходника",
    tags=["tasks"],
    responses={
        400: {"model": ErrorResponse, "description": "Некорректный источник (InvalidSource)"},
        409: {
            "model": ErrorResponse,
            "description": "Presigned upload недоступен: S3_PUBLIC_ENDPOINT не задан",
        },
    },
)
async def create_upload_url(
    body: UploadUrlRequest,
    storage=Depends(get_storage),
    expires_in: int = Depends(get_presign_expiry),
):
    # Презентуем платформе presigned PUT в uploads/<uuid>/<safe-filename>.
    key = f"uploads/{uuid4().hex}/{_safe_filename(body.filename)}"
    url = await storage.presigned_put(key, expires_in=expires_in)
    if url is None:
        return JSONResponse(
            status_code=409,
            content={"detail": "presigned upload недоступен: S3_PUBLIC_ENDPOINT не задан"},
        )
    return UploadUrlResponse(key=key, url=url, expires_in=expires_in)


async def _has_usable_durable_inputs(task, storage) -> bool:
    """Проверить валидность input_manifest и наличие требуемых входных объектов в хранилище."""
    try:
        manifest = parse_manifest(task.input_manifest)
    except InputIntegrityError:
        return False
    if manifest is None:
        return False

    required_keys: list[str] = []
    if manifest.media_artifact is not None:
        required_keys.append(manifest.media_artifact.key)
    elif manifest.source_kind == "video_url" and manifest.video_source is not None:
        required_keys.append(manifest.video_source.descriptor_artifact.key)
    else:
        return False

    if manifest.deck_artifact is not None and not manifest.no_slides:
        required_keys.append(manifest.deck_artifact.key)

    inputs_prefix = task_inputs_prefix(task.task_id)
    for key in required_keys:
        if not key or ".." in PurePosixPath(key).parts or not key.startswith(inputs_prefix):
            return False

    existing_keys = set(await storage.list_keys(inputs_prefix))
    return all(key in existing_keys for key in required_keys)


@router.post(
    "/tasks/{task_id}/retry",
    operation_id="retryTask",
    response_model=CreateTaskResponse,
    summary="Повторить упавшую задачу с сохранением чекпоинтов",
    description=(
        "Атомарно переводит FAILED-задачу без активной аренды и с пригодным "
        "input_manifest обратно в PENDING, сохраняя usage, checkpoints и прогресс."
    ),
    tags=["tasks"],
    responses={
        404: {"model": ErrorResponse, "description": "Задача не найдена или удалена"},
        409: {
            "model": ErrorResponse,
            "description": "Задача уже активна, завершена или конфликт состояния",
        },
        410: {
            "model": ErrorResponse,
            "description": "Нет пригодных долговечных входов для возобновления",
        },
    },
)
async def retry_task(
    task_id: str,
    repository=Depends(get_repository),
    storage=Depends(get_storage),
    worker=Depends(get_worker),
    work_dir: Path = Depends(get_work_dir),
):
    task = await repository.get(task_id)
    if task is None:
        return JSONResponse(status_code=404, content={"detail": "Task not found"})

    if task.status in (
        TaskStatus.PENDING,
        TaskStatus.PROCESSING,
        TaskStatus.WAITING_QUOTA,
        TaskStatus.DONE,
    ):
        return JSONResponse(
            status_code=409,
            content={"detail": f"Task cannot be retried in status {task.status.value}"},
        )

    now = datetime.now(UTC)
    if _has_active_lease(task, now):
        return JSONResponse(status_code=409, content={"detail": "Task has an active lease"})

    if task.status != TaskStatus.FAILED:
        if task.input_manifest is None:
            return JSONResponse(
                status_code=410,
                content={"detail": "Durable task inputs are unavailable"},
            )
        return JSONResponse(
            status_code=409,
            content={"detail": f"Task cannot be retried in status {task.status.value}"},
        )

    if not await _has_usable_durable_inputs(task, storage):
        return JSONResponse(
            status_code=410,
            content={"detail": "Durable task inputs are unavailable"},
        )

    retried = await repository.retry_failed_task(task_id, now=now)
    if retried is None:
        latest = await repository.get(task_id)
        if latest is None:
            return JSONResponse(status_code=404, content={"detail": "Task not found"})
        return JSONResponse(
            status_code=409,
            content={"detail": f"Task retry conflict (status={latest.status.value})"},
        )

    task_dir = work_dir / task_id
    if safe_task_dir(task_dir, work_dir):
        with contextlib.suppress(OSError):
            (task_dir / TERMINAL_MARKER).unlink(missing_ok=True)

    if hasattr(worker, "trigger_recovery"):
        worker.trigger_recovery()

    return CreateTaskResponse(task_id=retried.task_id)


@router.get(
    "/tasks/{task_id}",
    response_model=TaskStatusResponse,
    summary="Статус задачи и накопленный usage",
    tags=["tasks"],
    responses={404: {"model": ErrorResponse, "description": "Task not found"}},
)
async def get_task_status(task_id: str, repository=Depends(get_repository)):
    use_case = GetStatusUseCase(repository=repository)
    task = await use_case.execute(task_id)
    # response_model=TaskStatusResponse оставлен ТОЛЬКО для OpenAPI-схемы
    # (типизированная Usage документирует контракт). Фактически отдаём usage
    # сырым passthrough'ом из task.usage — байт-в-байт как писал аккумулятор и
    # как отдавал старый роут. Это сохраняет wire-формат: ключ transcribe.model:null
    # не теряется (response_model_exclude_none рекурсивно резал его), пустой usage
    # остаётся пустым объектом, отсутствующие стадии не материализуются как null.
    # Побочно: путь чтения статуса не валидирует usage через Usage и не падает 500
    # при неожиданной форме usage (NON-BLOCKING 4).
    return JSONResponse(content=TaskStatusResponse.wire_body(task))


@router.delete(
    "/tasks/{task_id}",
    status_code=204,
    summary="Идемпотентно удалить задачу и её объекты MinIO",
    description=(
        "Удаляет объекты ядра в MinIO (results/<task_id>/ и связанный uploads/<...>) "
        "и строку задачи. Идемпотентно: повтор на уже удалённую/неизвестную задачу -> 204."
    ),
    tags=["tasks"],
)
async def delete_task(
    task_id: str,
    repository=Depends(get_repository),
    storage=Depends(get_storage),
    worker=Depends(get_worker),
    work_dir: Path = Depends(get_work_dir),
):
    # За HMAC-контуром платформа<->ядро (внутренний контракт, как POST /tasks).
    # Платформа ретраит при обрыве -> use-case идемпотентен, всегда 204.
    use_case = DeleteTaskUseCase(
        repository=repository,
        storage=storage,
        cancel_running=getattr(worker, "cancel", None),
        work_dir=work_dir,
    )
    await use_case.execute(task_id)
    return Response(status_code=204)


@router.get(
    "/tasks/{task_id}/transcript",
    summary="Скачать транскрипт (srt|txt)",
    tags=["tasks"],
    responses={
        200: {
            "content": {"application/x-subrip": {}, "text/plain": {}},
            "description": "Готовый транскрипт файлом",
        },
        202: {"description": "Транскрипт ещё не готов, повторить позже"},
        # Этот роут отдаёт ошибки в форме {"error": ...}, а не {"detail": ...},
        # поэтому документируем фактические модели, а не общий ErrorResponse.
        400: {
            "model": TranscriptInvalidFormatError,
            "description": "Недопустимый format",
        },
        404: {"model": TranscriptNotFoundError, "description": "Задача не найдена"},
        409: {
            "model": TranscriptFailedError,
            "description": "Транскрибация завершилась ошибкой",
        },
        410: {
            "model": TranscriptGoneError,
            "description": "Задача упала, транскрипта нет (не дошла до STT или удалён по TTL)",
        },
    },
)
async def get_task_transcript(
    task_id: str,
    format: str = "srt",
    repository=Depends(get_repository),
    storage=Depends(get_storage),
    work_dir: Path = Depends(get_work_dir),
):
    # Валидация формата заранее, до проверки статуса задачи.
    if format not in ("srt", "txt"):
        return JSONResponse(
            status_code=400,
            content={"error": "invalid_format", "allowed": ["srt", "txt"]},
        )

    use_case = GetTranscriptUseCase(
        repository=repository,
        srt_path_for=lambda tid: _transcript_srt_path(work_dir, tid),
    )
    task = await repository.get(task_id)
    if task is None:
        return JSONResponse(status_code=404, content={"error": "task_not_found"})

    try:
        result = await use_case.execute(task_id)
    except TranscribeFailed:
        return JSONResponse(
            status_code=409,
            content={"error": "transcribe_failed", "detail": task.error},
        )

    if not result.ready and task.status == TaskStatus.DONE:
        # Успешная задача уже очищена worker-ом: SRT хранится в MinIO вместе с
        # результатом (в попытке победителя или в legacy-префиксе results/<id>/).
        candidate_keys: list[str] = []
        if is_valid_task_result_prefix(task_id, task.result_path):
            candidate_keys.append(transcript_result_key(task_id, result_prefix=task.result_path))
        legacy_key = transcript_result_key(task_id)
        if legacy_key not in candidate_keys:
            candidate_keys.append(legacy_key)

        tmp_dir = work_dir / "results_tmp" / task_id / uuid4().hex
        srt_path = tmp_dir / "transcript.srt"
        downloaded = False
        for key in candidate_keys:
            try:
                await storage.download_file(key, srt_path)
            except Exception:
                continue
            downloaded = True
            break
        if not downloaded:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            if format == "srt":
                return FileResponse(
                    path=srt_path,
                    filename="transcript.srt",
                    media_type="application/x-subrip",
                    background=BackgroundTask(lambda: shutil.rmtree(tmp_dir, ignore_errors=True)),
                )
            content = srt_to_plain_text(srt_path.read_text(encoding="utf-8"))
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return Response(
                content=content,
                media_type="text/plain; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="transcript.txt"'},
            )

    if not result.ready and task.checkpoints:
        # Фоллбэк при потере локального work_dir (рестарт/перезапуск воркера):
        # читаем проверенный транскрипт из чекпоинта текущей задачи (включая FAILED
        # после STT до истечения TTL, пока чекпоинт ещё существует и верифицирован).
        task_checkpoints = parse_task_checkpoints(task.checkpoints)
        transcript_ref = task_checkpoints.transcript
        if transcript_ref is not None and is_valid_checkpoint_key(
            task_id, transcript_ref.artifact.key
        ):
            tmp_dir = work_dir / "results_tmp" / task_id / uuid4().hex
            srt_path = tmp_dir / "transcript.srt"
            try:
                await storage.download_file(transcript_ref.artifact.key, srt_path)
                digest, size = await asyncio.to_thread(sha256_file, srt_path)
                if (
                    size != transcript_ref.artifact.size_bytes
                    or digest != transcript_ref.artifact.sha256
                ):
                    raise ValueError("transcript checkpoint checksum mismatch")
            except Exception:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            else:
                if format == "srt":
                    return FileResponse(
                        path=srt_path,
                        filename="transcript.srt",
                        media_type="application/x-subrip",
                        background=BackgroundTask(
                            lambda: shutil.rmtree(tmp_dir, ignore_errors=True)
                        ),
                    )
                content = srt_to_plain_text(srt_path.read_text(encoding="utf-8"))
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return Response(
                    content=content,
                    media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="transcript.txt"'},
                )

    if not result.ready and task.status == TaskStatus.FAILED:
        # Упавшая задача без доступного верифицированного транскрипта: не маскируем под 202.
        return JSONResponse(
            status_code=410,
            content={"error": "transcript_unavailable", "detail": task.error},
        )

    if not result.ready:
        return JSONResponse(
            status_code=202,
            content={
                "status": "in_progress",
                "stage": result.stage.value if result.stage else None,
                "progress": result.progress_pct,
                "message": "Transcript not ready yet, retry later",
            },
        )

    if format == "srt":
        return FileResponse(
            path=result.path,
            filename="transcript.srt",
            media_type="application/x-subrip",
        )

    plain = srt_to_plain_text(result.path.read_text(encoding="utf-8"))
    return Response(
        content=plain,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="transcript.txt"'},
    )


@router.get(
    "/tasks/{task_id}/result",
    summary="Собрать и отдать ZIP-результат на лету",
    tags=["tasks"],
    responses={
        200: {"content": {"application/zip": {}}, "description": "ZIP с результатом"},
        404: {"model": ErrorResponse, "description": "Задача не найдена или результат не готов"},
    },
)
async def get_task_result(
    task_id: str,
    repository=Depends(get_repository),
    storage=Depends(get_storage),
    work_dir: Path = Depends(get_work_dir),
):
    # Папочный результат: листим объекты под results/<id>/, скачиваем во временный
    # uuid-подкаталог и собираем zip на лету (zip не хранится в MinIO — нет дублирования).
    # MinIO клиенту не виден — работает даже без public endpoint (дефолт автономии).
    use_case = GetResultUseCase(repository=repository)
    prefix = await use_case.execute(task_id)
    # Уникальный каталог на запрос: параллельные обращения к одному task_id не мешают друг другу.
    tmp_dir = work_dir / "results_tmp" / task_id / uuid4().hex
    try:
        zip_path = await _assemble_result_zip(storage, prefix, tmp_dir)
    except Exception:
        # На пути ошибки (download_file упал в середине сборки и т.п.) FileResponse
        # с BackgroundTask не создаётся — чистим tmp-каталог сразу, иначе disk leak.
        # Поведение ошибки для клиента не меняем: пробрасываем исключение дальше.
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    # На успехе каталог должен дожить до стрима — удаляем его через BackgroundTask
    # ПОСЛЕ отдачи файла (иначе disk leak на каждый запрос).
    return FileResponse(
        path=zip_path,
        filename="result.zip",
        media_type="application/zip",
        background=BackgroundTask(lambda: shutil.rmtree(tmp_dir, ignore_errors=True)),
    )


@router.get(
    "/tasks/{task_id}/result-url",
    response_model=ResultUrlResponse,
    summary="Presigned GET на готовый ZIP",
    tags=["tasks"],
    responses={
        404: {"model": ErrorResponse, "description": "Задача не найдена или результат не готов"},
        409: {
            "model": ErrorResponse,
            "description": "Presigned download недоступен: S3_PUBLIC_ENDPOINT не задан",
        },
    },
)
async def get_task_result_url(
    task_id: str,
    filename: str = "result",
    repository=Depends(get_repository),
    storage=Depends(get_storage),
    work_dir: Path = Depends(get_work_dir),
):
    # Папочный результат: собираем zip на лету тем же helper'ом, что /result, заливаем
    # ВРЕМЕННЫМ объектом results-tmp/<id>/<uuid>.zip и выдаём presigned GET (1 час) с
    # override-заголовками (attachment; filename="X.zip" + zip). tmp-объект чистится
    # lifecycle MinIO (префикс results-tmp/) и DELETE. Без public endpoint -> 409.
    use_case = GetResultUseCase(repository=repository)
    prefix = await use_case.execute(task_id)
    tmp_dir = work_dir / "results_tmp" / task_id / uuid4().hex
    try:
        zip_path = await _assemble_result_zip(storage, prefix, tmp_dir)
        tmp_key = f"results-tmp/{task_id}/{uuid4().hex}.zip"
        await storage.upload_file(zip_path, tmp_key)
    finally:
        # Локальный zip нужен только для заливки — чистим весь tmp-каталог движка.
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # expires_in фиксирован 1 час (tmp-объект живёт коротко: lifecycle 1 день).
    expires_in = 3600
    url = await storage.presigned_get(
        tmp_key,
        expires_in=expires_in,
        download_filename=filename,
        content_type="application/zip",
    )
    if url is None:
        # tmp-zip уже залит — допустимый orphan (подберёт lifecycle/DELETE).
        return JSONResponse(
            status_code=409,
            content={"detail": "presigned download недоступен: S3_PUBLIC_ENDPOINT не задан"},
        )
    return ResultUrlResponse(url=url, expires_in=expires_in)


@router.get("/health", summary="Проверка живости сервиса", tags=["health"])
async def health():
    return {"status": "ok"}


@router.get(
    "/youtube/cookies",
    response_model=CookieStatusResponse,
    summary="Статус YouTube-cookies (без содержимого)",
    tags=["youtube"],
)
async def get_youtube_cookies(cookie_store=Depends(get_cookie_store)):
    st = await cookie_store.status()
    return CookieStatusResponse(exists=st.exists, updated_at=st.updated_at, size=st.size)


@router.put(
    "/youtube/cookies",
    response_model=CookieStatusResponse,
    summary="Загрузить/заменить YouTube-cookies (cookies.txt)",
    tags=["youtube"],
    responses={
        400: {"model": ErrorResponse, "description": "Некорректный формат cookies"},
        413: {"model": ErrorResponse, "description": "Файл слишком большой"},
    },
)
async def put_youtube_cookies(
    file: Annotated[UploadFile, File()],
    cookie_store=Depends(get_cookie_store),
):
    content = await file.read()
    if len(content) > _MAX_COOKIE_BYTES:
        return JSONResponse(status_code=413, content={"detail": "Файл cookies слишком большой"})
    try:
        validate_netscape_cookies(content)
    except InvalidCookieFormat as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})
    st = await cookie_store.save(content)
    return CookieStatusResponse(exists=st.exists, updated_at=st.updated_at, size=st.size)


@router.delete(
    "/youtube/cookies",
    status_code=204,
    summary="Удалить YouTube-cookies (вернуться к анонимному режиму)",
    tags=["youtube"],
)
async def delete_youtube_cookies(cookie_store=Depends(get_cookie_store)):
    await cookie_store.delete()
    return Response(status_code=204)
