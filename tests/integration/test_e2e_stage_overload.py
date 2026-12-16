"""Сквозные API-тесты (тикет 07): перегрузка, ошибки отдельных стадий, видео и документный режим."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path

import httpx
import openai
import pymupdf
import pytest

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.worker import PipelineWorker
from lecturelog.domain.enums import ErrorCode, TaskStatus
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.frames.provider import VideoFrameProvider
from lecturelog.infrastructure.frames.types import FramesTuning
from lecturelog.infrastructure.llm import llm_client as llm_client_mod
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    build_openrouter_http_client,
)
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from tests.support.fake_storage import FakeStorage
from tests.support.synthetic_video import slides_frames, speaker_frames, write_video

_MULTI_SECTION_SRT = (
    "1\n00:00:00,000 --> 00:00:10,000\n"
    "Сегодня разберём теорему Байеса и бинарное дерево поиска.\n\n"
    "2\n00:00:10,000 --> 00:00:20,000\n"
    "Рассмотрим операции вставки и удаления элементов.\n\n"
    "3\n00:00:20,000 --> 00:00:30,000\n"
    "Перейдём к балансировке АВЛ и красно-чёрных деревьев.\n"
)

_VIDEO_SRT = (
    "1\n00:00:00,000 --> 00:00:30,000\n"
    "Вступление к лекции про алгоритмы.\n\n"
    "2\n00:00:30,000 --> 00:02:00,000\n"
    "Смотрим слайды с примерами структур данных.\n"
)


class _InMemoryRepo:
    def __init__(self) -> None:
        self.tasks: dict[str, object] = {}

    async def create(self, task) -> None:
        self.tasks[task.task_id] = task

    async def get(self, task_id: str):
        return self.tasks.get(task_id)

    async def update(self, task) -> None:
        self.tasks[task.task_id] = task

    async def mark_stale_as_interrupted(self) -> int:
        return 0

    async def delete(self, task_id: str) -> None:
        self.tasks.pop(task_id, None)


class _FixedSrtTranscriber:
    def __init__(self, srt_text: str = _MULTI_SECTION_SRT) -> None:
        self._srt_text = srt_text

    async def transcribe(self, audio_path, output_dir, on_progress=None, on_usage=None) -> Path:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        srt_path = out_dir / "transcript.srt"
        srt_path.write_text(self._srt_text, encoding="utf-8")
        if on_progress is not None:
            res = on_progress(100)
            if res is not None:
                await res
        if on_usage is not None:
            res = on_usage({"audio_seconds": 30, "provider": "groq", "model": "whisper-large-v3"})
            if res is not None:
                await res
        return srt_path


class _LocalCutter:
    def __init__(self, ext: str = ".mp3") -> None:
        self._ext = ext

    async def cut(self, source_path, sections, output_dir) -> list[Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fragments: list[Path] = []
        for idx, _section in enumerate(sections):
            frag = out / f"section_{idx}{self._ext}"
            frag.write_bytes(b"fragment-bytes")
            fragments.append(frag)
        return fragments


class _LocalVideoIngestor:
    async def ingest(self, source, output_dir) -> Path:
        return Path(source.path)

    async def extract_audio(self, video_path: Path, output_dir: Path) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        audio = out / "extracted.mp3"
        audio.write_bytes(b"ID3-extracted-audio")
        return audio


def _chat_response(
    content: str,
    *,
    model: str = "google/gemini-3.5-flash",
    finish_reason: str = "stop",
    prompt_tokens: int = 100,
    completion_tokens: int = 30,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-stage-overload",
            "object": "chat.completion",
            "created": 1700000000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        },
    )


def _http_503_response() -> httpx.Response:
    return httpx.Response(
        503,
        json={"error": {"code": 503, "message": "Service temporarily overloaded"}},
    )


def _http_200_overload_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "error": {
                "code": 503,
                "message": "provider_overloaded: high demand, please try again",
            }
        },
    )


def _http_429_response() -> httpx.Response:
    raw = json.dumps(
        {
            "error": {
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": "GenerateContentPerMinutePerProjectPerModel"}],
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "1s",
                    },
                ]
            }
        }
    )
    return httpx.Response(
        429,
        headers={"retry-after": "0"},
        json={"error": {"message": "RATE_LIMIT_RAW_SENSITIVE", "metadata": {"raw": raw}}},
    )


def _http_401_response() -> httpx.Response:
    return httpx.Response(
        401,
        json={"error": {"code": 401, "message": "Invalid API key"}},
    )


def _make_pdf(path: Path, page_texts: list[str]) -> Path:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def _build_app(
    tmp_path: Path,
    handler,
    *,
    srt_text: str = _MULTI_SECTION_SRT,
    cooldown: ModelCooldown | None = None,
    split_models: list[str] | None = None,
    subsplit_models: list[str] | None = None,
    render_models: list[str] | None = None,
    slide_catalog_models: list[str] | None = None,
    slide_verify_models: list[str] | None = None,
    document_alignment_mode: str = "legacy",
    concurrency_render: int = 3,
    enable_video: bool = False,
    vlm_models: list[str] | None = None,
    jitter=None,
):
    repo = _InMemoryRepo()
    storage = FakeStorage(public=False)
    telemetry = RouterTelemetryRegistry()
    cd = cooldown or ModelCooldown()
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=telemetry,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-ci-fake-secret-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm = LlmClient(sdk_client, cd, telemetry=telemetry, jitter=jitter)
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=split_models or ["google/gemini-3.5-flash", "google/gemini-3.6-flash"],
        subsplit_models=subsplit_models or ["google/gemini-3.5-flash", "google/gemini-3.6-flash"],
        render_models=render_models or ["google/gemini-3.5-flash", "google/gemini-3.6-flash"],
        slide_catalog_models=slide_catalog_models,
        slide_verify_models=slide_verify_models,
        concurrency_subsplit=2,
        concurrency_render=concurrency_render,
        prompts_dir=Path("prompts"),
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
        document_alignment_mode=document_alignment_mode,
    )
    frames_factory = None
    if enable_video:
        chosen_vlm = vlm_models or ["google/gemini-3.5-flash-lite"]

        def frames_factory(video_path: Path, srt_path: Path) -> VideoFrameProvider:
            return VideoFrameProvider(
                video_path=video_path,
                srt_path=srt_path,
                llm=llm,
                models=chosen_vlm,
                classify_models=chosen_vlm,
                effort="low",
                classify_effort="low",
                tuning=FramesTuning(vlm_batch=1),
            )

    service = PipelineService(
        repository=repo,
        transcriber=_FixedSrtTranscriber(srt_text),
        structurizer=structurizer,
        audio_cutter=_LocalCutter(".mp3"),
        video_cutter=_LocalCutter(".mp4") if enable_video else None,
        ingestor=_LocalVideoIngestor() if enable_video else None,
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        storage=storage,
        telemetry=telemetry,
    )
    worker = PipelineWorker(service=service, concurrency=2)
    app = create_app()
    app.dependency_overrides[deps.get_repository] = lambda: repo
    app.dependency_overrides[deps.get_worker] = lambda: worker
    app.dependency_overrides[deps.get_work_dir] = lambda: tmp_path
    app.dependency_overrides[deps.get_storage] = lambda: storage
    app.state.repository = repo
    app.state.worker = worker
    app.state.work_dir = tmp_path
    app.state.storage = storage
    app.state.llm = llm
    app.state.llm_telemetry = telemetry
    app.state.prompts_dir = Path("prompts")
    app.state.frames_provider_factory = frames_factory
    return app, worker, repo, storage, telemetry, sdk_client, cd


async def _wait_terminal(client: httpx.AsyncClient, task_id: str, repo: _InMemoryRepo) -> dict:
    for _ in range(300):
        task = await repo.get(task_id)
        if task is not None and task.status in (TaskStatus.DONE, TaskStatus.FAILED):
            resp = await client.get(f"/api/v1/tasks/{task_id}")
            assert resp.status_code == 200
            return resp.json()
        await asyncio.sleep(0.01)
    raise TimeoutError(f"Task {task_id} did not reach terminal state")


def _patch_backoff_sleep(monkeypatch) -> list[float]:
    """Перехватывает длинные backoff-паузы (>= 0.05 с), сохраняя короткие паузы поллинга."""
    real_sleep = asyncio.sleep
    recorded: list[float] = []

    async def fast_sleep(delay: float, result=None):
        if delay >= 0.05:
            recorded.append(delay)
            await real_sleep(0)
            return result
        return await real_sleep(delay, result)

    monkeypatch.setattr(llm_client_mod.asyncio, "sleep", fast_sleep)
    return recorded


@pytest.mark.asyncio
async def test_e2e_text_single_503_retries_same_model_without_group_failover(tmp_path, monkeypatch):
    """Одиночный 503 при одновременном рендере переключает на резерв только повтор этой
    операции с backoff+jitter; остальные разделы остаются на основной модели без группового
    failover."""
    sleeps = _patch_backoff_sleep(monkeypatch)

    models_used: list[str] = []
    render_hits = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal render_hits
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        models_used.append(model)
        call_no = len(models_used)
        if call_no == 1:
            return _chat_response(
                json.dumps(
                    [{"title": "Деревья поиска", "start": "00:00:00,000", "end": "00:00:30,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if call_no == 2:
            return _chat_response(
                json.dumps(
                    [
                        {"title": "Раздел 1", "start": "00:00:00,000", "end": "00:00:10,000"},
                        {"title": "Раздел 2", "start": "00:00:10,000", "end": "00:00:20,000"},
                        {"title": "Раздел 3", "start": "00:00:20,000", "end": "00:00:30,000"},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        render_hits += 1
        if render_hits == 2:
            return _http_503_response()
        return _chat_response(f"Конспект раздела #{render_hits}.", model=model)

    app, worker, repo, _storage, telemetry, sdk_client, cd = _build_app(
        tmp_path,
        handler,
        concurrency_render=3,
        jitter=lambda: 0.5,
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={"audio": ("lecture.mp3", b"mp3", "audio/mpeg")},
            )
            assert r.status_code == 200
            task_id = r.json()["task_id"]
            status = await _wait_terminal(api, task_id, repo)
            assert status["error"] is None
            assert status["result_path"] is not None
            assert status["result_path"].startswith(f"results/{task_id}/attempts/")
    finally:
        await worker.stop()
        await sdk_client.close()

    # 5 из 6 запросов (split + subsplit + 3 первичных render) шли на основную модель,
    # и только повтор упавшего раздела ушёл на резерв без глобальной блокировки primary.
    assert len(models_used) == 6
    assert models_used.count("google/gemini-3.5-flash") == 5
    assert models_used.count("google/gemini-3.6-flash") == 1
    assert await cd.seconds_until_free(["google/gemini-3.5-flash"]) == 0.0
    assert sleeps and all(delay > 0 for delay in sleeps)
    summary = telemetry.summary_for(task_id)
    assert summary.by_stage["render"].router_http_attempts == 4
    assert summary.by_stage["render"].accepted_results == 3


@pytest.mark.asyncio
async def test_e2e_text_http200_overload_series_and_recitation_timeout_and_401(
    tmp_path, monkeypatch
):
    """Серия перегрузок (HTTP 503 + HTTP 200 overload) открывает circuit, после cooldown
    идёт одна проба восстановления; RECITATION и таймаут не закрывают маршрут для другой лекции;
    неверный общий ключ (401) сразу прекращает перебор."""

    _patch_backoff_sleep(monkeypatch)

    # 1) RECITATION в лекции 1 не закрывает основную модель для лекции 2.
    lecture_render_calls: list[str] = []
    recitation_sent = False

    def recitation_handler(request: httpx.Request) -> httpx.Response:
        nonlocal recitation_sent
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        text = json.dumps(body["messages"], ensure_ascii=False)
        if "split_topics" in text or "Разбей лекцию на крупные" in text or "темы" in text:
            pass
        # Определяем стадию по числу вызовов в рамках двух последовательных задач (3+1 и 3)
        lecture_render_calls.append(model)
        n = len(lecture_render_calls)
        if n in (1, 5):
            return _chat_response(
                json.dumps(
                    [{"title": "Тема", "start": "00:00:00,000", "end": "00:00:10,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if n in (2, 6):
            return _chat_response(
                json.dumps(
                    [{"title": "Раздел", "start": "00:00:00,000", "end": "00:00:10,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if n == 3 and not recitation_sent:
            recitation_sent = True
            return _chat_response("", model=model, finish_reason="RECITATION")
        return _chat_response("Готовый конспект.", model=model)

    shared_cd = ModelCooldown(overload_threshold=3, overload_cooldown_s=60.0)
    app, worker, repo, _storage, _telemetry, sdk_client, _cd = _build_app(
        tmp_path / "recit",
        recitation_handler,
        cooldown=shared_cd,
        concurrency_render=1,
        jitter=lambda: 0.0,
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r1 = await api.post("/api/v1/tasks", files={"audio": ("l1.mp3", b"mp3", "audio/mpeg")})
            t1 = r1.json()["task_id"]
            st1 = await _wait_terminal(api, t1, repo)
            assert st1["error"] is None

            r2 = await api.post("/api/v1/tasks", files={"audio": ("l2.mp3", b"mp3", "audio/mpeg")})
            t2 = r2.json()["task_id"]
            st2 = await _wait_terminal(api, t2, repo)
            assert st2["error"] is None
    finally:
        await worker.stop()
        await sdk_client.close()

    # В лекции 1 render ушёл на резерв (вызов #4), но лекция 2 (вызовы #5..#7) вся на основной.
    assert lecture_render_calls[3] == "google/gemini-3.6-flash"
    assert lecture_render_calls[4:7] == ["google/gemini-3.5-flash"] * 3

    # 1b) ReadTimeout в лекции 1 тоже не закрывает основную модель для лекции 2.
    timeout_calls: list[str] = []
    timeout_sent = False

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        nonlocal timeout_sent
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        timeout_calls.append(model)
        n = len(timeout_calls)
        if n in (1, 5):
            return _chat_response(
                json.dumps(
                    [{"title": "Тема", "start": "00:00:00,000", "end": "00:00:10,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if n in (2, 6):
            return _chat_response(
                json.dumps(
                    [{"title": "Раздел", "start": "00:00:00,000", "end": "00:00:10,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if n == 3 and not timeout_sent:
            timeout_sent = True
            raise httpx.ReadTimeout("read timed out", request=request)
        return _chat_response("Конспект после таймаута.", model=model)

    timeout_cd = ModelCooldown(overload_threshold=3, overload_cooldown_s=60.0)
    app_t, worker_t, repo_t, _st_t, _tel_t, sdk_t, _cd_t = _build_app(
        tmp_path / "timeout",
        timeout_handler,
        cooldown=timeout_cd,
        concurrency_render=1,
        jitter=lambda: 0.0,
    )
    await worker_t.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_t),
            base_url="http://test",
        ) as api:
            r1 = await api.post("/api/v1/tasks", files={"audio": ("t1.mp3", b"mp3", "audio/mpeg")})
            st1 = await _wait_terminal(api, r1.json()["task_id"], repo_t)
            assert st1["error"] is None

            r2 = await api.post("/api/v1/tasks", files={"audio": ("t2.mp3", b"mp3", "audio/mpeg")})
            st2 = await _wait_terminal(api, r2.json()["task_id"], repo_t)
            assert st2["error"] is None
    finally:
        await worker_t.stop()
        await sdk_t.close()

    assert await timeout_cd.seconds_until_free(["google/gemini-3.5-flash"]) == 0.0
    assert timeout_calls[4:7] == ["google/gemini-3.5-flash"] * 3

    # 2) Неверный общий ключ (401) сразу прекращает перебор — ровно 1 HTTP-отправка.
    auth_calls: list[str] = []

    def auth_401_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        auth_calls.append(body["model"])
        return _http_401_response()

    app2, worker2, repo2, _st2, telemetry2, sdk2, _cd2 = _build_app(
        tmp_path / "auth401",
        auth_401_handler,
        jitter=lambda: 0.0,
    )
    await worker2.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2),
            base_url="http://test",
        ) as api:
            r = await api.post("/api/v1/tasks", files={"audio": ("a.mp3", b"mp3", "audio/mpeg")})
            tid = r.json()["task_id"]
            st = await _wait_terminal(api, tid, repo2)
            assert st["error_code"] == ErrorCode.INTERNAL.value
    finally:
        await worker2.stop()
        await sdk2.close()

    assert auth_calls == ["google/gemini-3.5-flash"]
    assert telemetry2.summary_for(tid).router_http_attempts == 1


@pytest.mark.asyncio
async def test_e2e_text_http200_overload_opens_circuit_and_allows_single_probe(
    tmp_path, monkeypatch
):
    """Перегрузка в теле HTTP 200 обрабатывается как 503; после серии открывается circuit,
    а по истечении cooldown допускается одна проба восстановления."""

    _patch_backoff_sleep(monkeypatch)

    now = [1000.0]
    cd = ModelCooldown(
        time_func=lambda: now[0],
        overload_threshold=2,
        overload_cooldown_s=30.0,
    )
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        calls.append(model)
        # 1-я перегрузка на primary -> текущая операция (split) уходит на резерв,
        # но primary ещё не закрыт глобально (threshold=2).
        if len(calls) == 1:
            return _http_200_overload_response()
        # split_topics (на резерве после 1-го overload)
        if len(calls) == 2:
            return _chat_response(
                json.dumps(
                    [{"title": "Тема", "start": "00:00:00,000", "end": "00:00:10,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        # subsplit начинает с primary и получает 2-й overload -> circuit открыт!
        if len(calls) == 3:
            return _http_200_overload_response()
        # subsplit retry уходит на резерв; затем сдвигаем часы на +35с (cooldown истёк).
        if len(calls) == 4:
            now[0] += 35.0
            return _chat_response(
                json.dumps(
                    [{"title": "Раздел", "start": "00:00:00,000", "end": "00:00:10,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        # render: cooldown истёк -> одиночная проба на primary и закрытие circuit!
        return _chat_response("Восстановленный конспект.", model=model)

    app, worker, repo, _storage, telemetry, sdk_client, _cd = _build_app(
        tmp_path,
        handler,
        cooldown=cd,
        jitter=lambda: 0.0,
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r = await api.post("/api/v1/tasks", files={"audio": ("l.mp3", b"mp3", "audio/mpeg")})
            tid = r.json()["task_id"]
            st = await _wait_terminal(api, tid, repo)
            assert st["error"] is None
    finally:
        await worker.stop()
        await sdk_client.close()

    assert calls == [
        "google/gemini-3.5-flash",  # split: overload #1 (HTTP 200 payload, не закрывает глобально)
        "google/gemini-3.6-flash",  # split: переключение внутри операции на резерв
        "google/gemini-3.5-flash",  # subsplit: overload #2 -> circuit open
        "google/gemini-3.6-flash",  # subsplit: резерв (circuit open)
        "google/gemini-3.5-flash",  # render: проба восстановления на primary после cooldown
    ]
    assert await cd.seconds_until_free(["google/gemini-3.5-flash"]) == 0.0
    assert telemetry.summary_for(tid).router_http_attempts == 5


@pytest.mark.asyncio
async def test_e2e_subsplit_quota_exhaustion_does_not_collapse_topic_to_single_section(
    tmp_path, monkeypatch
):
    """Исчерпание квоты (429) в subsplit проваливает задачу и не превращает тему в один раздел."""

    _patch_backoff_sleep(monkeypatch)

    call_no = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_no
        call_no += 1
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        if call_no == 1:
            return _chat_response(
                json.dumps(
                    [{"title": "Длинная тема", "start": "00:00:00,000", "end": "00:00:30,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        # Все попытки subsplit получают 429 до исчерпания бюджета обязательной операции.
        return _http_429_response()

    app, worker, repo, _storage, telemetry, sdk_client, _cd = _build_app(
        tmp_path,
        handler,
        jitter=lambda: 0.0,
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r = await api.post("/api/v1/tasks", files={"audio": ("long.mp3", b"mp3", "audio/mpeg")})
            tid = r.json()["task_id"]
            st = await _wait_terminal(api, tid, repo)
            assert st["error_code"] == ErrorCode.RATE_LIMIT.value
            assert st["result_path"] is None
    finally:
        await worker.stop()
        await sdk_client.close()

    summary = telemetry.summary_for(tid)
    assert "render" not in summary.by_stage
    assert summary.by_stage["subsplit"].router_http_attempts == 3


@pytest.mark.asyncio
async def test_e2e_video_mode_vlm_budget_degradation_preserves_frames_and_skips_qc(
    tmp_path, monkeypatch
):
    """Видеорежим: отказ frames_classify по 429 сохраняет локальные кадры без подписей,
    оставшиеся батчи classify и вся стадия frames_qc по тому же маршруту пропускаются
    без новых отправок и отражаются в диагностике."""

    _patch_backoff_sleep(monkeypatch)

    video_path = write_video(
        speaker_frames(total_secs=30, seed=1) + slides_frames(n_slides=3, secs_per_slide=30),
        tmp_path / "lecture.mp4",
        fps=1,
    )
    vlm_sends = 0
    text_sends = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal vlm_sends, text_sends
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        if model == "google/gemini-3.5-flash-lite":
            vlm_sends += 1
            return _http_429_response()
        text_sends += 1
        if text_sends == 1:
            return _chat_response(
                json.dumps(
                    [{"title": "Алгоритмы", "start": "00:00:00,000", "end": "00:02:00,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if text_sends == 2:
            return _chat_response(
                json.dumps(
                    [
                        {
                            "title": "Слайды и структуры",
                            "start": "00:00:00,000",
                            "end": "00:02:00,000",
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        return _chat_response("Конспект видеолекции со слайдами.", model=model)

    app, worker, repo, _storage, telemetry, sdk_client, _cd = _build_app(
        tmp_path / "work",
        handler,
        srt_text=_VIDEO_SRT,
        enable_video=True,
        vlm_models=["google/gemini-3.5-flash-lite"],
        split_models=["google/gemini-3.5-flash"],
        subsplit_models=["google/gemini-3.5-flash"],
        render_models=["google/gemini-3.5-flash"],
        jitter=lambda: 0.0,
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={"video": ("lecture.mp4", video_path.read_bytes(), "video/mp4")},
            )
            assert r.status_code == 200
            tid = r.json()["task_id"]
            st = await _wait_terminal(api, tid, repo)
            assert st["error"] is None
            assert st["result_path"] is not None
            assert st["result_path"].startswith(f"results/{tid}/attempts/")

            res = await api.get(f"/api/v1/tasks/{tid}/result")
            assert res.status_code == 200
            with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
                slide_files = [n for n in zf.namelist() if n.endswith((".jpg", ".jpeg", ".png"))]
                assert len(slide_files) >= 1
    finally:
        await worker.stop()
        await sdk_client.close()

    # Опциональная frames_classify сделала не более 2 отправок (бюджет опциональной операции);
    # оставшиеся батчи classify и вся frames_qc пропущены без единой новой отправки.
    assert vlm_sends <= 2
    summary = telemetry.summary_for(tid)
    assert summary.by_stage["frames_qc"].router_http_attempts == 0
    assert summary.by_stage["frames_qc"].skipped_operations >= 1
    assert summary.skipped_operations >= 1


@pytest.mark.asyncio
async def test_e2e_document_mode_v2_transport_skip_and_schema_repair_cap(tmp_path, monkeypatch):
    """Документный режим (v2):
    - транспортный отказ каталога не запускает schema_repair и не добавляет текст исключения
      в промпт; оставшиеся батчи каталога и verify по тому же маршруту пропускаются;
    - невалидная схема каталога чинится не более 1 раза в общем бюджете."""

    _patch_backoff_sleep(monkeypatch)

    pdf_path = _make_pdf(
        tmp_path / "deck.pdf",
        [
            "Бинарное дерево поиска",
            "Операции вставки и удаления",
            "Балансировка АВЛ",
            "Красно-чёрные деревья",
            "B-деревья",
            "Кучи и приоритетные очереди",
        ],
    )
    catalog_prompts: list[str] = []
    stage_calls = 0

    def transport_fail_handler(request: httpx.Request) -> httpx.Response:
        nonlocal stage_calls
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        stage_calls += 1
        if stage_calls == 1:
            return _chat_response(
                json.dumps(
                    [{"title": "Деревья", "start": "00:00:00,000", "end": "00:00:30,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if stage_calls == 2:
            return _chat_response(
                json.dumps(
                    [
                        {
                            "title": "Бинарное дерево",
                            "start": "00:00:00,000",
                            "end": "00:00:15,000",
                        },
                        {"title": "Балансировка", "start": "00:00:15,000", "end": "00:00:30,000"},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        # Каталог и verify идут по модели slide-vlm: батч 1 успешен, батч 2 -> 429.
        if model == "google/gemini-3.5-flash-lite":
            catalog_prompts.append(json.dumps(body["messages"], ensure_ascii=False))
            if len(catalog_prompts) == 1:
                return _chat_response(
                    json.dumps(
                        {
                            "slides": [
                                {
                                    "slide_num": 1,
                                    "role": "content",
                                    "title": "Бинарное дерево поиска",
                                    "visible_text": "Бинарное дерево поиска",
                                    "source_concepts": ["бинарное дерево поиска"],
                                    "transcript_language_terms": [],
                                    "visual_summary": "",
                                    "formulas": [],
                                },
                                {
                                    "slide_num": 2,
                                    "role": "content",
                                    "title": "Операции вставки",
                                    "visible_text": "Операции вставки и удаления",
                                    "source_concepts": ["вставка"],
                                    "transcript_language_terms": [],
                                    "visual_summary": "",
                                    "formulas": [],
                                },
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    model=model,
                )
            return _http_429_response()
        # Render
        return _chat_response("Конспект по деревьям поиска.", model=model)

    app, worker, repo, _storage, telemetry, sdk_client, _cd = _build_app(
        tmp_path / "doc_transport",
        transport_fail_handler,
        document_alignment_mode="v2",
        slide_catalog_models=["google/gemini-3.5-flash-lite"],
        slide_verify_models=["google/gemini-3.5-flash-lite"],
        split_models=["google/gemini-3.5-flash"],
        subsplit_models=["google/gemini-3.5-flash"],
        render_models=["google/gemini-3.5-flash"],
        jitter=lambda: 0.0,
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={
                    "audio": ("lecture.mp3", b"mp3", "audio/mpeg"),
                    "slides": ("deck.pdf", pdf_path.read_bytes(), "application/pdf"),
                },
            )
            assert r.status_code == 200
            tid = r.json()["task_id"]
            st = await _wait_terminal(api, tid, repo)
            assert st["error"] is None
            assert st["result_path"] is not None
            assert st["result_path"].startswith(f"results/{tid}/attempts/")
    finally:
        await worker.stop()
        await sdk_client.close()

    # Батч 1 (1 отправка) + батч 2 (2 отправки по опциональному бюджету) = 3 отправки;
    # батч 3 (slides:5,6) и verify по тому же маршруту пропущены без новых отправок.
    assert len(catalog_prompts) == 3
    assert all("RATE_LIMIT_RAW_SENSITIVE" not in p for p in catalog_prompts)
    assert all("Предыдущий ответ отклонён валидацией" not in p for p in catalog_prompts)
    summary = telemetry.summary_for(tid)
    assert summary.by_stage["slide_catalog"].skipped_reasons == (("slides:5,6", "rate_limit"),)
    assert summary.by_stage["slide_semantic_verify"].router_http_attempts == 0
    assert summary.by_stage["slide_semantic_verify"].skipped_operations >= 1

    # Подкейс B: невалидная схема каталога чинится не более 1 раза в общем бюджете.
    small_pdf = _make_pdf(tmp_path / "small.pdf", ["Бинарное дерево поиска"])
    schema_calls = 0
    schema_catalog_calls = 0

    def invalid_schema_handler(request: httpx.Request) -> httpx.Response:
        nonlocal schema_calls, schema_catalog_calls
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        schema_calls += 1
        if schema_calls == 1:
            return _chat_response(
                json.dumps(
                    [{"title": "Деревья", "start": "00:00:00,000", "end": "00:00:30,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if schema_calls == 2:
            return _chat_response(
                json.dumps(
                    [{"title": "Бинарное дерево", "start": "00:00:00,000", "end": "00:00:30,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if model == "google/gemini-3.5-flash-lite":
            schema_catalog_calls += 1
            return _chat_response("{broken json", model=model)
        return _chat_response("Конспект после native fallback.", model=model)

    app2, worker2, repo2, _st2, telemetry2, sdk2, _cd2 = _build_app(
        tmp_path / "doc_schema",
        invalid_schema_handler,
        document_alignment_mode="v2",
        slide_catalog_models=["google/gemini-3.5-flash-lite"],
        slide_verify_models=["google/gemini-3.5-flash-lite"],
        split_models=["google/gemini-3.5-flash"],
        subsplit_models=["google/gemini-3.5-flash"],
        render_models=["google/gemini-3.5-flash"],
        jitter=lambda: 0.0,
    )
    await worker2.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2),
            base_url="http://test",
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={
                    "audio": ("lecture.mp3", b"mp3", "audio/mpeg"),
                    "slides": ("small.pdf", small_pdf.read_bytes(), "application/pdf"),
                },
            )
            assert r.status_code == 200
            tid2 = r.json()["task_id"]
            st2 = await _wait_terminal(api, tid2, repo2)
            assert st2["error"] is None
    finally:
        await worker2.stop()
        await sdk2.close()

    assert schema_catalog_calls == 2
    sum2 = telemetry2.summary_for(tid2)
    assert sum2.by_stage["slide_catalog"].router_http_attempts == 2
    assert sum2.by_stage["slide_catalog"].rejected_results == 2
