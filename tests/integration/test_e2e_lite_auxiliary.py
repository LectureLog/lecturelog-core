"""Сквозные API-тесты (тикет 18): Lite для массовых вспомогательных операций.

Реальный FastAPI + PipelineWorker + PipelineService + GeminiStructurizer +
VideoFrameProvider + AsyncOpenAI + httpx.MockTransport (0 живых ключей).
"""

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
from lecturelog.config.model_policy import BYOK_PROVIDER, DEFAULT_LITE_MODEL
from lecturelog.config.settings import DocumentSlidesConfig, FramesConfig, LlmConfig
from lecturelog.domain.enums import TaskStatus
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.frames.provider import VideoFrameProvider
from lecturelog.infrastructure.frames.types import FramesTuning
from lecturelog.infrastructure.llm import llm_client as llm_client_mod
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    build_openrouter_http_client,
    compare_auxiliary_operation_runs,
)
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from tests.support.fake_storage import FakeStorage
from tests.support.synthetic_video import slides_frames, speaker_frames, write_video

_TWO_TOPIC_SRT = (
    "1\n00:00:00,000 --> 00:00:15,000\n"
    "В первой части лекции разберём бинарное дерево поиска и операции вставки.\n\n"
    "2\n00:00:15,000 --> 00:00:30,000\n"
    "Также рассмотрим удаление узлов и балансировку АВЛ-деревьев.\n\n"
    "3\n00:00:30,000 --> 00:00:45,000\n"
    "Во второй части изучим алгоритм Дейкстры для кратчайших путей в графе.\n\n"
    "4\n00:00:45,000 --> 00:01:00,000\n"
    "Разберём приоритетную очередь и оценку сложности алгоритма Дейкстры.\n"
)

_VIDEO_SRT = (
    "1\n00:00:00,000 --> 00:00:30,000\n"
    "Вступление к лекции про алгоритмы на графах.\n\n"
    "2\n00:00:30,000 --> 00:02:00,000\n"
    "Смотрим слайды с примерами деревьев и графов.\n"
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
    def __init__(self, srt_text: str = _TWO_TOPIC_SRT) -> None:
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
            res = on_usage({"audio_seconds": 60, "provider": "groq", "model": "whisper-large-v3"})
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
    model: str,
    prompt_tokens: int = 120,
    completion_tokens: int = 35,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-lite-aux",
            "object": "chat.completion",
            "created": 1700000000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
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
        json={"error": {"message": "QUOTA_EXHAUSTED", "metadata": {"raw": raw}}},
    )


def _make_pdf(path: Path, page_texts: list[str]) -> Path:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def _patch_fast_sleep(monkeypatch) -> None:
    real_sleep = asyncio.sleep

    async def fast_sleep(delay: float, result=None):
        if delay >= 0.05:
            await real_sleep(0)
            return result
        return await real_sleep(delay, result)

    monkeypatch.setattr(llm_client_mod.asyncio, "sleep", fast_sleep)


def _clear_lite_env(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-ci-fake-key")
    for var in (
        "LLM_MODELS_SPLIT",
        "LLM_MODELS_SUBSPLIT",
        "LLM_MODELS_RENDER",
        "LLM_MODELS_SLIDE_MATCH",
        "LLM_MODELS_SLIDE_MATCH_LEGACY_PASS1",
        "LLM_MODELS_SLIDE_MATCH_LEGACY_PASS2",
        "LLM_MODELS_SLIDE_CATALOG",
        "LLM_MODELS_SLIDE_VERIFY",
        "LLM_MODELS_VIDEO_SLIDES",
        "LLM_MODELS_FRAMES_CLASSIFY",
        "LLM_LITE_SUBSPLIT",
        "LLM_LITE_VIDEO_SLIDES",
        "LLM_LITE_SLIDE_MATCH_LEGACY",
        "LLM_LITE_SLIDE_MATCH_LEGACY_PASS1",
        "LLM_LITE_SLIDE_MATCH_LEGACY_PASS2",
        "LLM_LITE_SLIDE_CATALOG",
        "LLM_LITE_SLIDE_VERIFY",
        "DOCUMENT_SLIDE_ALIGNMENT_MODE",
    ):
        monkeypatch.delenv(var, raising=False)


def _assert_byok_and_no_hydrogen(wire_requests: list[dict]) -> None:
    assert wire_requests, "должен быть хотя бы один HTTP-запрос"
    for body in wire_requests:
        assert body.get("provider") == BYOK_PROVIDER
        model = str(body.get("model") or "")
        assert "hydrogen" not in model.lower()
        assert model.startswith("google/gemini-")


def _build_app_from_config(
    tmp_path: Path,
    handler,
    *,
    llm_cfg: LlmConfig,
    frames_cfg: FramesConfig,
    doc_cfg: DocumentSlidesConfig,
    srt_text: str = _TWO_TOPIC_SRT,
    enable_video: bool = False,
    vlm_batch: int = 4,
    telemetry: RouterTelemetryRegistry | None = None,
):
    repo = _InMemoryRepo()
    storage = FakeStorage(public=False)
    reg = telemetry or RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=reg,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key=llm_cfg.openrouter_key,
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm = LlmClient(sdk_client, ModelCooldown(), telemetry=reg, jitter=lambda: 0.0)
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=llm_cfg.split_models,
        subsplit_models=llm_cfg.subsplit_models,
        render_models=llm_cfg.render_models,
        slide_match_models=llm_cfg.slide_match_models,
        slide_match_legacy_pass1_models=llm_cfg.slide_match_legacy_pass1_models,
        slide_match_legacy_pass2_models=llm_cfg.slide_match_legacy_pass2_models,
        slide_catalog_models=llm_cfg.slide_catalog_models,
        slide_verify_models=llm_cfg.slide_verify_models,
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split=llm_cfg.effort_split,
        effort_subsplit=llm_cfg.effort_subsplit,
        effort_render=llm_cfg.effort_render,
        effort_slide_match=llm_cfg.effort_slide_match,
        document_alignment_mode=doc_cfg.alignment_mode,
    )
    frames_factory = None
    if enable_video:

        def frames_factory(video_path: Path, srt_path: Path) -> VideoFrameProvider:
            return VideoFrameProvider(
                video_path=video_path,
                srt_path=srt_path,
                llm=llm,
                models=frames_cfg.models,
                effort=frames_cfg.effort,
                classify_models=frames_cfg.classify_models,
                classify_effort=frames_cfg.classify_effort,
                tuning=FramesTuning(vlm_batch=vlm_batch),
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
        telemetry=reg,
    )
    worker = PipelineWorker(service=service, concurrency=1)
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
    app.state.llm_telemetry = reg
    app.state.prompts_dir = Path("prompts")
    app.state.frames_provider_factory = frames_factory
    return app, worker, repo, reg, sdk_client


async def _wait_terminal(client: httpx.AsyncClient, task_id: str, repo: _InMemoryRepo) -> dict:
    for _ in range(300):
        task = await repo.get(task_id)
        if task is not None and task.status in (TaskStatus.DONE, TaskStatus.FAILED):
            resp = await client.get(f"/api/v1/tasks/{task_id}")
            assert resp.status_code == 200
            return resp.json()
        await asyncio.sleep(0.01)
    raise TimeoutError(f"Task {task_id} did not reach terminal state")


def _prompt_text(body: dict) -> str:
    content = body["messages"][0]["content"]
    if isinstance(content, str):
        return content
    return " ".join(part.get("text", "") for part in content if part.get("type") == "text")


@pytest.mark.asyncio
async def test_e2e_lite_subsplit_toggle_isolation_and_comparison(tmp_path, monkeypatch):
    """Поочерёдное включение LLM_LITE_SUBSPLIT меняет только subsplit, не трогает
    split/render, соблюдает BYOK без Hydrogen и записывает телеметрию сравнения."""
    _clear_lite_env(monkeypatch)
    telemetry = RouterTelemetryRegistry()

    async def _run_once(enable_lite_subsplit: bool, run_dir: Path) -> tuple[str, list[dict]]:
        if enable_lite_subsplit:
            monkeypatch.setenv("LLM_LITE_SUBSPLIT", "true")
        else:
            monkeypatch.setenv("LLM_LITE_SUBSPLIT", "false")
        llm_cfg = LlmConfig()
        frames_cfg = FramesConfig()
        doc_cfg = DocumentSlidesConfig()
        assert doc_cfg.alignment_mode == "legacy"

        wire: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            wire.append(body)
            model = body["model"]
            idx = len(wire)
            if idx == 1:
                return _chat_response(
                    json.dumps(
                        [
                            {
                                "title": "Бинарные деревья поиска",
                                "start": "00:00:00,000",
                                "end": "00:00:30,000",
                            },
                            {
                                "title": "Алгоритм Дейкстры",
                                "start": "00:00:30,000",
                                "end": "00:01:00,000",
                            },
                        ],
                        ensure_ascii=False,
                    ),
                    model=model,
                    prompt_tokens=200,
                    completion_tokens=40,
                )
            if idx == 2:
                return _chat_response(
                    json.dumps(
                        [
                            {
                                "title": "Вставка и балансировка",
                                "start": "00:00:00,000",
                                "end": "00:00:30,000",
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    model=model,
                    prompt_tokens=150 if model == DEFAULT_LITE_MODEL else 180,
                    completion_tokens=25,
                )
            if idx == 3:
                return _chat_response(
                    json.dumps(
                        [
                            {
                                "title": "Кратчайшие пути и очередь",
                                "start": "00:00:30,000",
                                "end": "00:01:00,000",
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    model=model,
                    prompt_tokens=140 if model == DEFAULT_LITE_MODEL else 170,
                    completion_tokens=25,
                )
            return _chat_response("Конспект раздела лекции.", model=model)

        app, worker, repo, _reg, sdk = _build_app_from_config(
            run_dir,
            handler,
            llm_cfg=llm_cfg,
            frames_cfg=frames_cfg,
            doc_cfg=doc_cfg,
            telemetry=telemetry,
        )
        await worker.start()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as api:
                r = await api.post(
                    "/api/v1/tasks",
                    files={"audio": ("lecture.mp3", b"mp3", "audio/mpeg")},
                )
                assert r.status_code == 200
                tid = r.json()["task_id"]
                st = await _wait_terminal(api, tid, repo)
                assert st["error"] is None
        finally:
            await worker.stop()
            await sdk.close()
        _assert_byok_and_no_hydrogen(wire)
        return tid, wire

    base_tid, base_wire = await _run_once(False, tmp_path / "base")
    lite_tid, lite_wire = await _run_once(True, tmp_path / "lite")

    assert all(req["model"] == "google/gemini-3.6-flash" for req in base_wire)
    assert lite_wire[0]["model"] == "google/gemini-3.6-flash"  # split
    assert lite_wire[1]["model"] == DEFAULT_LITE_MODEL  # subsplit topic 0
    assert lite_wire[2]["model"] == DEFAULT_LITE_MODEL  # subsplit topic 1
    assert all(req["model"] == "google/gemini-3.6-flash" for req in lite_wire[3:])  # render

    comp = compare_auxiliary_operation_runs(
        telemetry.summary_for(base_tid),
        telemetry.summary_for(lite_tid),
        stage="subsplit",
    )
    assert comp.baseline_models_and_efforts == (("google/gemini-3.6-flash", "medium"),)
    assert comp.candidate_models_and_efforts == ((DEFAULT_LITE_MODEL, "medium"),)
    assert comp.baseline_http_attempts == 2
    assert comp.candidate_http_attempts == 2
    assert comp.baseline_rejected_results == 0
    assert comp.candidate_rejected_results == 0
    assert comp.saved_prompt_tokens == 60


@pytest.mark.asyncio
async def test_e2e_subsplit_local_defect_repairs_only_affected_topic_and_429_fails(
    tmp_path, monkeypatch
):
    """Локальный дефект subsplit в теме 0 чинится только в теме 0 на Flash-резерве
    (тема 1 не переделывается); 429 квоты не принимается за валидное разбиение."""
    _clear_lite_env(monkeypatch)
    _patch_fast_sleep(monkeypatch)
    monkeypatch.setenv("LLM_LITE_SUBSPLIT", "true")

    llm_cfg = LlmConfig()
    frames_cfg = FramesConfig()
    doc_cfg = DocumentSlidesConfig()

    subsplit_models_seen: list[str] = []
    calls = 0

    def repair_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        calls += 1
        if calls == 1:
            return _chat_response(
                json.dumps(
                    [
                        {
                            "title": "Бинарные деревья поиска",
                            "start": "00:00:00,000",
                            "end": "00:00:30,000",
                        },
                        {
                            "title": "Алгоритм Дейкстры",
                            "start": "00:00:30,000",
                            "end": "00:01:00,000",
                        },
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        prompt = _prompt_text(body)
        if "Бинарное дерево" in prompt or "бинарное дерево" in prompt:
            if len(subsplit_models_seen) == 0:
                subsplit_models_seen.append(model)
                # Дефект темы 0 на Lite: нерусский заголовок
                return _chat_response(
                    json.dumps(
                        [
                            {
                                "title": "Binary Search Trees",
                                "start": "00:00:00,000",
                                "end": "00:00:30,000",
                            }
                        ]
                    ),
                    model=model,
                )
            if len(subsplit_models_seen) == 1:
                subsplit_models_seen.append(model)
                # Точечный повтор темы 0 на Flash-резерве
                return _chat_response(
                    json.dumps(
                        [
                            {
                                "title": "Вставка и балансировка деревьев",
                                "start": "00:00:00,000",
                                "end": "00:00:30,000",
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    model=model,
                )
        if "Дейкстры" in prompt and len(subsplit_models_seen) == 2:
            subsplit_models_seen.append(model)
            return _chat_response(
                json.dumps(
                    [
                        {
                            "title": "Алгоритм Дейкстры и приоритетная очередь",
                            "start": "00:00:30,000",
                            "end": "00:01:00,000",
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        return _chat_response("Конспект раздела.", model=model)

    app, worker, repo, telemetry, sdk = _build_app_from_config(
        tmp_path / "repair",
        repair_handler,
        llm_cfg=llm_cfg,
        frames_cfg=frames_cfg,
        doc_cfg=doc_cfg,
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={"audio": ("lecture.mp3", b"mp3", "audio/mpeg")},
            )
            assert r.status_code == 200
            tid = r.json()["task_id"]
            st = await _wait_terminal(api, tid, repo)
            assert st["error"] is None
            res = await api.get(f"/api/v1/tasks/{tid}/result")
            assert res.status_code == 200
            with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
                structure = json.loads(zf.read("output/structure.json").decode("utf-8"))
    finally:
        await worker.stop()
        await sdk.close()

    # Тема 0: Lite -> дефект -> Flash-резерв; Тема 1: один проход на Lite (не переделывалась)
    assert subsplit_models_seen == [
        DEFAULT_LITE_MODEL,
        "google/gemini-3.6-flash",
        DEFAULT_LITE_MODEL,
    ]
    assert structure["sections"][0]["subtopics"][0]["title"] == "Вставка и балансировка деревьев"
    assert (
        structure["sections"][1]["subtopics"][0]["title"]
        == "Алгоритм Дейкстры и приоритетная очередь"
    )
    summary = telemetry.summary_for(tid)
    assert summary.by_stage["subsplit"].rejected_reasons == (("topic:0", "non_russian_title"),)
    assert summary.by_stage["subsplit"].accepted_results == 2

    # Подкейс B: ошибка квоты 429 на subsplit не принимается за корректное разбиение
    quota_calls = 0

    def quota_handler(request: httpx.Request) -> httpx.Response:
        nonlocal quota_calls
        body = json.loads(request.content.decode("utf-8"))
        quota_calls += 1
        if quota_calls == 1:
            return _chat_response(
                json.dumps(
                    [
                        {
                            "title": "Бинарные деревья поиска",
                            "start": "00:00:00,000",
                            "end": "00:01:00,000",
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=body["model"],
            )
        return _http_429_response()

    app2, worker2, repo2, _tel2, sdk2 = _build_app_from_config(
        tmp_path / "quota",
        quota_handler,
        llm_cfg=llm_cfg,
        frames_cfg=frames_cfg,
        doc_cfg=doc_cfg,
    )
    await worker2.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://test"
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={"audio": ("lecture.mp3", b"mp3", "audio/mpeg")},
            )
            assert r.status_code == 200
            tid2 = r.json()["task_id"]
            st2 = await _wait_terminal(api, tid2, repo2)
            task2 = await repo2.get(tid2)
            assert task2 is not None and task2.status == TaskStatus.FAILED
            assert st2["error"] is not None
    finally:
        await worker2.stop()
        await sdk2.close()


@pytest.mark.asyncio
async def test_e2e_video_qc_lite_classify_flash_fallback_and_no_slides(tmp_path, monkeypatch):
    """QC кадров на Lite сохраняет порядок кадров при валидном ответе, деградирует при
    битом JSON и при недоступности LLM (429/503) с сохранением локальных кадров и
    skipped_operations; классификация остаётся на Flash (high); no_slides=true — 0 VLM."""
    _clear_lite_env(monkeypatch)
    _patch_fast_sleep(monkeypatch)
    monkeypatch.setenv("LLM_LITE_VIDEO_SLIDES", "true")

    llm_cfg = LlmConfig()
    frames_cfg = FramesConfig()
    doc_cfg = DocumentSlidesConfig()
    assert frames_cfg.models[0] == DEFAULT_LITE_MODEL
    assert frames_cfg.classify_models[0] == "google/gemini-3.6-flash"
    assert frames_cfg.classify_effort == "high"

    video_path = write_video(
        speaker_frames(total_secs=30, seed=1) + slides_frames(n_slides=3, secs_per_slide=30),
        tmp_path / "lecture.mp4",
        fps=1,
    )

    def _classify_response(content: list[dict], model: str) -> httpx.Response:
        n_imgs = sum(1 for p in content if p.get("type") == "image_url")
        return _chat_response(
            json.dumps(
                {
                    "results": [
                        {
                            "index": i + 1,
                            "type": "slides" if i > 0 else "speaker",
                            "content_bbox": None,
                            "board_kind": "none",
                        }
                        for i in range(n_imgs)
                    ]
                }
            ),
            model=model,
        )

    def _text_stage_response(body: dict, wire_len: int) -> httpx.Response:
        model = body["model"]
        prompt = _prompt_text(body)
        if "Алгоритмы" not in prompt and wire_len <= 5:
            return _chat_response(
                json.dumps(
                    [{"title": "Алгоритмы", "start": "00:00:00,000", "end": "00:02:00,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if "Слайды и структуры" not in prompt and "конспект" not in prompt.lower():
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
        return _chat_response("Конспект видеолекции.", model=model)

    # Подкейс A: валидный ответ Lite на QC (вердикты отданы в обратном порядке idx: 3, 1, 2)
    # должен сохранить исходный хронологический порядок кадров.
    wire_valid: list[dict] = []

    def qc_valid_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_valid.append(body)
        model = body["model"]
        content = body["messages"][0]["content"]
        if isinstance(content, list):
            effort = (body.get("reasoning") or {}).get("effort")
            if effort == "high":
                return _classify_response(content, model)
            n_imgs = sum(1 for p in content if p.get("type") == "image_url")
            captions = {
                1: "Кадр 1 — введение в деревья",
                2: "Кадр 2 — графы и пути",
                3: "Кадр 3 — итоги лекции",
            }
            # Отдаём вердикты в перемешанном порядке, чтобы проверить сохранение порядка кадров
            order = list(reversed(range(1, n_imgs + 1)))
            return _chat_response(
                json.dumps(
                    {
                        "results": [
                            {
                                "idx": idx,
                                "keep": True,
                                "caption": captions.get(idx, f"Кадр {idx}"),
                                "dup_group": None,
                            }
                            for idx in order
                        ]
                    },
                    ensure_ascii=False,
                ),
                model=model,
            )
        return _text_stage_response(body, len(wire_valid))

    app_v, worker_v, repo_v, telemetry_v, sdk_v = _build_app_from_config(
        tmp_path / "video_qc_valid",
        qc_valid_handler,
        llm_cfg=llm_cfg,
        frames_cfg=frames_cfg,
        doc_cfg=doc_cfg,
        srt_text=_VIDEO_SRT,
        enable_video=True,
    )
    await worker_v.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_v), base_url="http://test"
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={"video": ("lecture.mp4", video_path.read_bytes(), "video/mp4")},
            )
            assert r.status_code == 200
            tid_v = r.json()["task_id"]
            st_v = await _wait_terminal(api, tid_v, repo_v)
            assert st_v["error"] is None
            res_v = await api.get(f"/api/v1/tasks/{tid_v}/result")
            assert res_v.status_code == 200
            with zipfile.ZipFile(io.BytesIO(res_v.content)) as zf:
                valid_slide_files = sorted(
                    n for n in zf.namelist() if n.endswith((".jpg", ".jpeg", ".png"))
                )
                valid_md = zf.read("output/конспект.md").decode("utf-8")
                assert len(valid_slide_files) >= 2
                expected_captions = [
                    "Кадр 1 — введение в деревья",
                    "Кадр 2 — графы и пути",
                    "Кадр 3 — итоги лекции",
                ][: len(valid_slide_files)]
                positions = [valid_md.index(cap) for cap in expected_captions]
                assert positions == sorted(positions)
    finally:
        await worker_v.stop()
        await sdk_v.close()

    _assert_byok_and_no_hydrogen(wire_valid)
    sum_v = telemetry_v.summary_for(tid_v)
    assert sum_v.by_stage["frames_classify"].models_and_efforts == (
        ("google/gemini-3.6-flash", "high"),
    )
    assert sum_v.by_stage["frames_qc"].models_and_efforts == ((DEFAULT_LITE_MODEL, "medium"),)
    assert sum_v.by_stage["frames_qc"].accepted_results >= 1
    assert sum_v.by_stage["frames_qc"].rejected_results == 0

    # Подкейс B: битый JSON от Lite на QC -> деградация с сохранением локальных кадров
    wire_ok: list[dict] = []

    def qc_fail_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_ok.append(body)
        model = body["model"]
        content = body["messages"][0]["content"]
        if isinstance(content, list):
            effort = (body.get("reasoning") or {}).get("effort")
            if effort == "high":
                return _classify_response(content, model)
            return _chat_response("{broken qc json", model=model)
        return _text_stage_response(body, len(wire_ok))

    app, worker, repo, telemetry, sdk = _build_app_from_config(
        tmp_path / "video_qc",
        qc_fail_handler,
        llm_cfg=llm_cfg,
        frames_cfg=frames_cfg,
        doc_cfg=doc_cfg,
        srt_text=_VIDEO_SRT,
        enable_video=True,
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={"video": ("lecture.mp4", video_path.read_bytes(), "video/mp4")},
            )
            assert r.status_code == 200
            tid = r.json()["task_id"]
            st = await _wait_terminal(api, tid, repo)
            assert st["error"] is None
            res = await api.get(f"/api/v1/tasks/{tid}/result")
            assert res.status_code == 200
            with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
                slide_files = sorted(
                    n for n in zf.namelist() if n.endswith((".jpg", ".jpeg", ".png"))
                )
                assert len(slide_files) == len(valid_slide_files)
    finally:
        await worker.stop()
        await sdk.close()

    _assert_byok_and_no_hydrogen(wire_ok)
    summary = telemetry.summary_for(tid)
    assert summary.by_stage["frames_classify"].models_and_efforts == (
        ("google/gemini-3.6-flash", "high"),
    )
    assert summary.by_stage["frames_qc"].models_and_efforts == ((DEFAULT_LITE_MODEL, "medium"),)
    assert summary.by_stage["frames_qc"].rejected_results >= 1

    # Подкейс C: недоступность LLM на QC (HTTP 429 на Lite, HTTP 503 на Flash-резерве) ->
    # задача завершается DONE, локальные кадры сохраняются, оставшийся батч в skipped_operations.
    wire_unavail: list[dict] = []

    def qc_unavailable_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_unavail.append(body)
        model = body["model"]
        content = body["messages"][0]["content"]
        if isinstance(content, list):
            effort = (body.get("reasoning") or {}).get("effort")
            if effort == "high":
                return _classify_response(content, model)
            if model == DEFAULT_LITE_MODEL:
                return _http_429_response()
            return httpx.Response(
                503,
                json={"error": {"message": "upstream unavailable"}},
            )
        return _text_stage_response(body, len(wire_unavail))

    app_u, worker_u, repo_u, telemetry_u, sdk_u = _build_app_from_config(
        tmp_path / "video_qc_unavail",
        qc_unavailable_handler,
        llm_cfg=llm_cfg,
        frames_cfg=frames_cfg,
        doc_cfg=doc_cfg,
        srt_text=_VIDEO_SRT,
        enable_video=True,
        vlm_batch=1,
    )
    await worker_u.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_u), base_url="http://test"
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={"video": ("lecture.mp4", video_path.read_bytes(), "video/mp4")},
            )
            assert r.status_code == 200
            tid_u = r.json()["task_id"]
            st_u = await _wait_terminal(api, tid_u, repo_u)
            assert st_u["error"] is None
            res_u = await api.get(f"/api/v1/tasks/{tid_u}/result")
            assert res_u.status_code == 200
            with zipfile.ZipFile(io.BytesIO(res_u.content)) as zf:
                unavail_slide_files = sorted(
                    n for n in zf.namelist() if n.endswith((".jpg", ".jpeg", ".png"))
                )
                assert len(unavail_slide_files) == len(valid_slide_files)
    finally:
        await worker_u.stop()
        await sdk_u.close()

    _assert_byok_and_no_hydrogen(wire_unavail)
    sum_u = telemetry_u.summary_for(tid_u)
    assert sum_u.by_stage["frames_qc"].skipped_operations >= 1
    assert sum_u.skipped_operations >= 1

    # Подкейс D: no_slides=true делает 0 визуальных запросов
    wire_no_slides: list[dict] = []

    def no_slides_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_no_slides.append(body)
        model = body["model"]
        assert isinstance(body["messages"][0]["content"], str), "VLM не должен вызываться"
        if len(wire_no_slides) == 1:
            return _chat_response(
                json.dumps(
                    [{"title": "Алгоритмы", "start": "00:00:00,000", "end": "00:02:00,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if len(wire_no_slides) == 2:
            return _chat_response(
                json.dumps(
                    [
                        {
                            "title": "Без слайдов",
                            "start": "00:00:00,000",
                            "end": "00:02:00,000",
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        return _chat_response("Конспект без слайдов.", model=model)

    app2, worker2, repo2, telemetry2, sdk2 = _build_app_from_config(
        tmp_path / "video_no_slides",
        no_slides_handler,
        llm_cfg=llm_cfg,
        frames_cfg=frames_cfg,
        doc_cfg=doc_cfg,
        srt_text=_VIDEO_SRT,
        enable_video=True,
    )
    await worker2.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://test"
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                data={"no_slides": "true"},
                files={"video": ("lecture.mp4", video_path.read_bytes(), "video/mp4")},
            )
            assert r.status_code == 200
            tid2 = r.json()["task_id"]
            st2 = await _wait_terminal(api, tid2, repo2)
            assert st2["error"] is None
    finally:
        await worker2.stop()
        await sdk2.close()

    sum2 = telemetry2.summary_for(tid2)
    assert "frames_classify" not in sum2.by_stage
    assert "frames_qc" not in sum2.by_stage


@pytest.mark.asyncio
async def test_e2e_document_slides_legacy_shadow_and_v2_with_lite(tmp_path, monkeypatch):
    """Колода в legacy, shadow и v2:
    - выбор Lite для колоды не включает v2 (по умолчанию остаётся legacy);
    - выключение одного переключателя не отключает прочие;
    - в v2 проверяются нумерация, полнота каталога, 1 schema repair, explicit/strong/отказ
      на неподтверждённой цитате и размещение."""
    _clear_lite_env(monkeypatch)
    _patch_fast_sleep(monkeypatch)

    pdf_path = _make_pdf(
        tmp_path / "deck.pdf",
        [
            "Бинарное дерево поиска и операции вставки",
            "Алгоритм Дейкстры для кратчайших путей",
            "Квантовая криптография и фотоны",
        ],
    )

    # 1) Legacy: включаем LLM_LITE_SLIDE_MATCH_LEGACY + LLM_LITE_SUBSPLIT, затем выключаем subsplit
    monkeypatch.setenv("LLM_LITE_SLIDE_MATCH_LEGACY", "true")
    monkeypatch.setenv("LLM_LITE_SUBSPLIT", "false")
    llm_legacy = LlmConfig()
    doc_legacy = DocumentSlidesConfig()
    assert doc_legacy.alignment_mode == "legacy"
    assert llm_legacy.subsplit_models[0] == "google/gemini-3.6-flash"
    assert llm_legacy.slide_match_legacy_pass1_models[0] == DEFAULT_LITE_MODEL
    assert llm_legacy.slide_match_legacy_pass2_models[0] == DEFAULT_LITE_MODEL

    legacy_wire: list[dict] = []

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        legacy_wire.append(body)
        model = body["model"]
        idx = len(legacy_wire)
        if idx == 1:
            return _chat_response(
                json.dumps(
                    [
                        {
                            "title": "Бинарные деревья",
                            "start": "00:00:00,000",
                            "end": "00:00:30,000",
                        },
                        {
                            "title": "Алгоритм Дейкстры",
                            "start": "00:00:30,000",
                            "end": "00:01:00,000",
                        },
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if idx == 2:
            return _chat_response(
                json.dumps(
                    [
                        {
                            "title": "Дерево поиска",
                            "start": "00:00:00,000",
                            "end": "00:00:30,000",
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if idx == 3:
            return _chat_response(
                json.dumps(
                    [
                        {
                            "title": "Кратчайшие пути",
                            "start": "00:00:30,000",
                            "end": "00:01:00,000",
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if isinstance(body["messages"][0]["content"], list):
            # Legacy pass1 (темы -> слайды) и pass2 (подтемы -> слайды)
            prompt = _prompt_text(body)
            if "Темы лекции" in prompt:
                return _chat_response(json.dumps({"0": [1], "1": [2]}), model=model)
            return _chat_response(json.dumps({"0": [1]}), model=model)
        return _chat_response("Конспект секции с привязанными слайдами.", model=model)

    app_leg, worker_leg, repo_leg, tel_leg, sdk_leg = _build_app_from_config(
        tmp_path / "legacy",
        legacy_handler,
        llm_cfg=llm_legacy,
        frames_cfg=FramesConfig(),
        doc_cfg=doc_legacy,
    )
    await worker_leg.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_leg), base_url="http://test"
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={
                    "audio": ("lecture.mp3", b"mp3", "audio/mpeg"),
                    "slides": ("deck.pdf", pdf_path.read_bytes(), "application/pdf"),
                },
            )
            assert r.status_code == 200
            tid_leg = r.json()["task_id"]
            st_leg = await _wait_terminal(api, tid_leg, repo_leg)
            assert st_leg["error"] is None
            res_leg = await api.get(f"/api/v1/tasks/{tid_leg}/result")
            assert res_leg.status_code == 200
            with zipfile.ZipFile(io.BytesIO(res_leg.content)) as zf:
                leg_structure = json.loads(zf.read("output/structure.json").decode("utf-8"))
                leg_md = zf.read("output/конспект.md").decode("utf-8")
    finally:
        await worker_leg.stop()
        await sdk_leg.close()

    assert leg_structure["sections"][0]["subtopics"][0]["slide_nums"] == [1]
    assert leg_structure["sections"][1]["subtopics"][0]["slide_nums"] == [2, 3]
    assert "slides/slide-01" in leg_md
    assert "slides/slide-02" in leg_md
    assert "slides/slide-03" in leg_md
    assert "# Непривязанные слайды" not in leg_md

    _assert_byok_and_no_hydrogen(legacy_wire)
    sum_leg = tel_leg.summary_for(tid_leg)
    assert sum_leg.by_stage["split_topics"].models_and_efforts == (
        ("google/gemini-3.6-flash", "medium"),
    )
    assert sum_leg.by_stage["subsplit"].models_and_efforts == (
        ("google/gemini-3.6-flash", "medium"),
    )
    assert sum_leg.by_stage["render"].models_and_efforts == (("google/gemini-3.6-flash", "medium"),)
    assert sum_leg.by_stage["slide_match_topics"].models_and_efforts == (
        (DEFAULT_LITE_MODEL, "medium"),
    )
    assert sum_leg.by_stage["slide_match_sections"].models_and_efforts == (
        (DEFAULT_LITE_MODEL, "medium"),
    )
    assert "slide_catalog" not in sum_leg.by_stage

    # 2) v2 и shadow с LLM_LITE_SLIDE_CATALOG=true и LLM_LITE_SLIDE_VERIFY=true
    monkeypatch.setenv("LLM_LITE_SLIDE_MATCH_LEGACY", "false")
    monkeypatch.setenv("LLM_LITE_SLIDE_CATALOG", "true")
    monkeypatch.setenv("LLM_LITE_SLIDE_VERIFY", "true")

    for mode in ("v2", "shadow"):
        monkeypatch.setenv("DOCUMENT_SLIDE_ALIGNMENT_MODE", mode)
        llm_v2 = LlmConfig()
        doc_v2 = DocumentSlidesConfig()
        assert doc_v2.alignment_mode == mode
        assert llm_v2.slide_catalog_models[0] == DEFAULT_LITE_MODEL
        assert llm_v2.slide_verify_models[0] == DEFAULT_LITE_MODEL

        v2_wire: list[dict] = []
        batch12_attempts = 0
        batch3_attempts = 0
        verify_calls: dict[int, int] = {}

        def v2_handler(
            request: httpx.Request,
            _wire: list[dict] = v2_wire,
            _verify_calls: dict[int, int] = verify_calls,
        ) -> httpx.Response:
            nonlocal batch12_attempts, batch3_attempts
            body = json.loads(request.content.decode("utf-8"))
            _wire.append(body)
            model = body["model"]
            resp_fmt = body.get("response_format") or {}
            schema_name = (resp_fmt.get("json_schema") or {}).get("name")

            if schema_name == "slide_catalog":
                prompt = _prompt_text(body)
                if "[1, 2]" in prompt:
                    batch12_attempts += 1
                    if batch12_attempts == 1:
                        # Дефект полноты каталога: отсутствует слайд 2 -> 1 schema repair
                        return _chat_response(
                            json.dumps(
                                {
                                    "slides": [
                                        {
                                            "slide_num": 1,
                                            "role": "content",
                                            "title": "Бинарное дерево поиска",
                                            "visible_text": (
                                                "Бинарное дерево поиска и операции вставки"
                                            ),
                                            "source_concepts": ["бинарное дерево поиска"],
                                            "transcript_language_terms": ["бинарное дерево поиска"],
                                            "visual_summary": "",
                                            "formulas": [],
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                            model=model,
                        )
                    return _chat_response(
                        json.dumps(
                            {
                                "slides": [
                                    {
                                        "slide_num": 1,
                                        "role": "content",
                                        "title": "Бинарное дерево поиска",
                                        "visible_text": "Бинарное дерево поиска и операции вставки",
                                        "source_concepts": ["бинарное дерево поиска"],
                                        "transcript_language_terms": ["бинарное дерево поиска"],
                                        "visual_summary": "",
                                        "formulas": [],
                                    },
                                    {
                                        "slide_num": 2,
                                        "role": "content",
                                        "title": "Алгоритм Дейкстры",
                                        "visible_text": "Алгоритм Дейкстры для кратчайших путей",
                                        "source_concepts": ["алгоритм Дейкстры"],
                                        "transcript_language_terms": ["алгоритм Дейкстры"],
                                        "visual_summary": "",
                                        "formulas": [],
                                    },
                                ]
                            },
                            ensure_ascii=False,
                        ),
                        model=model,
                    )
                batch3_attempts += 1
                if batch3_attempts == 1:
                    # Дефект нумерации каталога: неверный slide_num=99 вместо 3 -> 1 schema repair
                    return _chat_response(
                        json.dumps(
                            {
                                "slides": [
                                    {
                                        "slide_num": 99,
                                        "role": "content",
                                        "title": "Квантовая криптография",
                                        "visible_text": "Квантовая криптография и фотоны",
                                        "source_concepts": ["квантовая криптография"],
                                        "transcript_language_terms": ["квантовая криптография"],
                                        "visual_summary": "",
                                        "formulas": [],
                                    }
                                ]
                            },
                            ensure_ascii=False,
                        ),
                        model=model,
                    )
                return _chat_response(
                    json.dumps(
                        {
                            "slides": [
                                {
                                    "slide_num": 3,
                                    "role": "content",
                                    "title": "Квантовая криптография",
                                    "visible_text": "Квантовая криптография и фотоны",
                                    "source_concepts": ["квантовая криптография"],
                                    "transcript_language_terms": ["квантовая криптография"],
                                    "visual_summary": "",
                                    "formulas": [],
                                }
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    model=model,
                )

            if schema_name == "slide_semantic_match":
                json_line = next(
                    line
                    for line in reversed(_prompt_text(body).splitlines())
                    if line.lstrip().startswith("{")
                )
                prompt_payload = json.loads(json_line)
                slide_num = prompt_payload["slide"]["slide_num"]
                if slide_num == 1:
                    return _chat_response(
                        json.dumps(
                            {
                                "slide_num": 1,
                                "global_section_id": 0,
                                "semantic_tier": "explicit",
                                "evidence_block_ids": [1],
                                "evidence_quote": "бинарное дерево поиска и операции вставки",
                            },
                            ensure_ascii=False,
                        ),
                        model=model,
                    )
                if slide_num == 2:
                    _verify_calls[2] = _verify_calls.get(2, 0) + 1
                    return _chat_response(
                        json.dumps(
                            {
                                "slide_num": 2,
                                "global_section_id": 1,
                                "semantic_tier": "strong",
                                "evidence_block_ids": [3],
                                "evidence_quote": "алгоритм Дейкстры для кратчайших путей",
                            },
                            ensure_ascii=False,
                        ),
                        model=model,
                    )
                # Слайд 3: неподтверждённая цитата -> reject + fail-closed
                return _chat_response(
                    json.dumps(
                        {
                            "slide_num": 3,
                            "global_section_id": 0,
                            "semantic_tier": "explicit",
                            "evidence_block_ids": [1],
                            "evidence_quote": "выдуманная цитата про фотоны",
                        },
                        ensure_ascii=False,
                    ),
                    model=model,
                )

            # split / subsplit / legacy match / render
            call_no = len(_wire)
            if call_no == 1:
                return _chat_response(
                    json.dumps(
                        [
                            {
                                "title": "Бинарные деревья",
                                "start": "00:00:00,000",
                                "end": "00:00:30,000",
                            },
                            {
                                "title": "Алгоритм Дейкстры",
                                "start": "00:00:30,000",
                                "end": "00:01:00,000",
                            },
                        ],
                        ensure_ascii=False,
                    ),
                    model=model,
                )
            if call_no == 2:
                return _chat_response(
                    json.dumps(
                        [
                            {
                                "title": "Дерево поиска",
                                "start": "00:00:00,000",
                                "end": "00:00:30,000",
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    model=model,
                )
            if call_no == 3:
                return _chat_response(
                    json.dumps(
                        [
                            {
                                "title": "Кратчайшие пути",
                                "start": "00:00:30,000",
                                "end": "00:01:00,000",
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    model=model,
                )
            if isinstance(body["messages"][0]["content"], list):
                # Legacy pass1/pass2 в shadow-режиме: намеренно привязываем слайд 3 к теме 0,
                # чтобы отличить legacy-размещение в shadow от v2 (где слайд 3 уходит в приложение).
                prompt = _prompt_text(body)
                if "Темы лекции" in prompt:
                    return _chat_response(json.dumps({"0": [1, 3], "1": [2]}), model=model)
                if "Дерево поиска" in prompt:
                    return _chat_response(json.dumps({"0": [1, 2]}), model=model)
                return _chat_response(json.dumps({"0": [1]}), model=model)
            return _chat_response("Конспект секции с доказательными слайдами.", model=model)

        app_m, worker_m, repo_m, tel_m, sdk_m = _build_app_from_config(
            tmp_path / f"doc_{mode}",
            v2_handler,
            llm_cfg=llm_v2,
            frames_cfg=FramesConfig(),
            doc_cfg=doc_v2,
        )
        await worker_m.start()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_m), base_url="http://test"
            ) as api:
                r = await api.post(
                    "/api/v1/tasks",
                    files={
                        "audio": ("lecture.mp3", b"mp3", "audio/mpeg"),
                        "slides": ("deck.pdf", pdf_path.read_bytes(), "application/pdf"),
                    },
                )
                assert r.status_code == 200
                tid_m = r.json()["task_id"]
                st_m = await _wait_terminal(api, tid_m, repo_m)
                assert st_m["error"] is None
                res_m = await api.get(f"/api/v1/tasks/{tid_m}/result")
                assert res_m.status_code == 200
                with zipfile.ZipFile(io.BytesIO(res_m.content)) as zf:
                    m_structure = json.loads(zf.read("output/structure.json").decode("utf-8"))
                    m_md = zf.read("output/конспект.md").decode("utf-8")
        finally:
            await worker_m.stop()
            await sdk_m.close()

        if mode == "v2":
            assert m_structure["sections"][0]["subtopics"][0]["slide_nums"] == [1]
            assert m_structure["sections"][1]["subtopics"][0]["slide_nums"] == [2]
            assert "# Непривязанные слайды" in m_md
            appendix_md = m_md.split("# Непривязанные слайды", 1)[1]
            assert "## Слайд 3" in appendix_md
            assert "slides/slide-03" in appendix_md
        else:
            # shadow сохраняет legacy-размещение (слайд 3 в теме 0, без приложения)
            assert m_structure["sections"][0]["subtopics"][0]["slide_nums"] == [1, 3]
            assert m_structure["sections"][1]["subtopics"][0]["slide_nums"] == [2]
            assert "# Непривязанные слайды" not in m_md

        _assert_byok_and_no_hydrogen(v2_wire)
        sum_m = tel_m.summary_for(tid_m)
        assert sum_m.by_stage["slide_catalog"].models_and_efforts == ((DEFAULT_LITE_MODEL, "low"),)
        assert sum_m.by_stage["slide_catalog"].rejected_results == 2
        assert sum_m.by_stage["slide_catalog"].rejected_reasons == (
            ("slides:1,2", "schema_error"),
            ("slides:3", "schema_error"),
        )
        assert sum_m.by_stage["slide_semantic_verify"].models_and_efforts == (
            (DEFAULT_LITE_MODEL, "low"),
        )
        # Двойной проход strong для слайда 2
        assert verify_calls.get(2) == 2
        assert sum_m.by_stage["slide_semantic_recheck"].accepted_results == 1
        assert sum_m.by_stage["split_topics"].models_and_efforts == (
            ("google/gemini-3.6-flash", "medium"),
        )
        assert sum_m.by_stage["render"].models_and_efforts == (
            ("google/gemini-3.6-flash", "medium"),
        )


@pytest.mark.asyncio
async def test_e2e_lite_slide_catalog_and_verify_toggles_independent(tmp_path, monkeypatch):
    """Поочерёдное включение LLM_LITE_SLIDE_CATALOG и LLM_LITE_SLIDE_VERIFY через API+HTTP:
    включение одного переключателя не переводит вторую операцию на Lite."""
    _clear_lite_env(monkeypatch)
    _patch_fast_sleep(monkeypatch)
    monkeypatch.setenv("DOCUMENT_SLIDE_ALIGNMENT_MODE", "v2")

    pdf_path = _make_pdf(
        tmp_path / "deck.pdf",
        [
            "Бинарное дерево поиска и операции вставки",
            "Алгоритм Дейкстры для кратчайших путей",
        ],
    )

    cases = [
        ("catalog_only", "true", "false", DEFAULT_LITE_MODEL, "google/gemini-3.6-flash"),
        ("verify_only", "false", "true", "google/gemini-3.6-flash", DEFAULT_LITE_MODEL),
    ]

    for case_name, catalog_flag, verify_flag, expected_catalog, expected_verify in cases:
        monkeypatch.setenv("LLM_LITE_SLIDE_CATALOG", catalog_flag)
        monkeypatch.setenv("LLM_LITE_SLIDE_VERIFY", verify_flag)
        llm_cfg = LlmConfig()
        doc_cfg = DocumentSlidesConfig()
        assert doc_cfg.alignment_mode == "v2"

        wire: list[dict] = []

        def handler(request: httpx.Request, _wire: list[dict] = wire) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            _wire.append(body)
            model = body["model"]
            resp_fmt = body.get("response_format") or {}
            schema_name = (resp_fmt.get("json_schema") or {}).get("name")

            if schema_name == "slide_catalog":
                return _chat_response(
                    json.dumps(
                        {
                            "slides": [
                                {
                                    "slide_num": 1,
                                    "role": "content",
                                    "title": "Бинарное дерево поиска",
                                    "visible_text": "Бинарное дерево поиска и операции вставки",
                                    "source_concepts": ["бинарное дерево поиска"],
                                    "transcript_language_terms": ["бинарное дерево поиска"],
                                    "visual_summary": "",
                                    "formulas": [],
                                },
                                {
                                    "slide_num": 2,
                                    "role": "content",
                                    "title": "Алгоритм Дейкстры",
                                    "visible_text": "Алгоритм Дейкстры для кратчайших путей",
                                    "source_concepts": ["алгоритм Дейкстры"],
                                    "transcript_language_terms": ["алгоритм Дейкстры"],
                                    "visual_summary": "",
                                    "formulas": [],
                                },
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    model=model,
                )

            if schema_name == "slide_semantic_match":
                json_line = next(
                    line
                    for line in reversed(_prompt_text(body).splitlines())
                    if line.lstrip().startswith("{")
                )
                slide_num = json.loads(json_line)["slide"]["slide_num"]
                if slide_num == 1:
                    return _chat_response(
                        json.dumps(
                            {
                                "slide_num": 1,
                                "global_section_id": 0,
                                "semantic_tier": "explicit",
                                "evidence_block_ids": [1],
                                "evidence_quote": "бинарное дерево поиска и операции вставки",
                            },
                            ensure_ascii=False,
                        ),
                        model=model,
                    )
                return _chat_response(
                    json.dumps(
                        {
                            "slide_num": 2,
                            "global_section_id": 1,
                            "semantic_tier": "explicit",
                            "evidence_block_ids": [3],
                            "evidence_quote": "алгоритм Дейкстры для кратчайших путей",
                        },
                        ensure_ascii=False,
                    ),
                    model=model,
                )

            call_no = len(_wire)
            if call_no == 1:
                return _chat_response(
                    json.dumps(
                        [
                            {
                                "title": "Бинарные деревья",
                                "start": "00:00:00,000",
                                "end": "00:00:30,000",
                            },
                            {
                                "title": "Алгоритм Дейкстры",
                                "start": "00:00:30,000",
                                "end": "00:01:00,000",
                            },
                        ],
                        ensure_ascii=False,
                    ),
                    model=model,
                )
            if call_no == 2:
                return _chat_response(
                    json.dumps(
                        [
                            {
                                "title": "Дерево поиска",
                                "start": "00:00:00,000",
                                "end": "00:00:30,000",
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    model=model,
                )
            if call_no == 3:
                return _chat_response(
                    json.dumps(
                        [
                            {
                                "title": "Кратчайшие пути",
                                "start": "00:00:30,000",
                                "end": "00:01:00,000",
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    model=model,
                )
            return _chat_response("Конспект раздела.", model=model)

        app, worker, repo, telemetry, sdk = _build_app_from_config(
            tmp_path / case_name,
            handler,
            llm_cfg=llm_cfg,
            frames_cfg=FramesConfig(),
            doc_cfg=doc_cfg,
        )
        await worker.start()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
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
        finally:
            await worker.stop()
            await sdk.close()

        _assert_byok_and_no_hydrogen(wire)
        summary = telemetry.summary_for(tid)
        assert summary.by_stage["slide_catalog"].models_and_efforts == ((expected_catalog, "low"),)
        assert summary.by_stage["slide_semantic_verify"].models_and_efforts == (
            (expected_verify, "low"),
        )
        assert summary.by_stage["split_topics"].models_and_efforts == (
            ("google/gemini-3.6-flash", "medium"),
        )
        assert summary.by_stage["subsplit"].models_and_efforts == (
            ("google/gemini-3.6-flash", "medium"),
        )
        assert summary.by_stage["render"].models_and_efforts == (
            ("google/gemini-3.6-flash", "medium"),
        )
