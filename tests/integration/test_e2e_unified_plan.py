"""Сквозные тесты единого плана (тикет 20):
API → воркер → пайплайн → структуризатор → SDK → MockTransport → экспорт,
плюс локальный ремонт, однократный fallback, квота, рестарт, изоляция версий и порча части."""

from __future__ import annotations

import asyncio
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.checkpoints import TaskCheckpointSession
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.usage_accumulator import UsageAccumulator
from lecturelog.application.worker import PipelineWorker
from lecturelog.domain.checkpoints import UNIFIED_PLAN_PROCESSING_VERSION
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.exceptions import LlmCallError
from lecturelog.domain.models import Task
from lecturelog.domain.slides import SlideAsset, StructurizeContext
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    build_openrouter_http_client,
    compare_planning_runs,
)
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from tests.support.fake_storage import FakeStorage

_LECTURE_SRT = (
    "1\n"
    "00:00:00,000 --> 00:01:30,000\n"
    "Введение в архитектуру сетей и базовые понятия передачи пакетов.\n\n"
    "2\n"
    "00:01:30,000 --> 00:03:00,000\n"
    "Модель OSI и инкапсуляция заголовков на каждом уровне.\n\n"
    "3\n"
    "00:03:00,000 --> 00:04:30,000\n"
    "Протокол TCP: трёхстороннее рукопожатие и скользящее окно.\n\n"
    "4\n"
    "00:04:30,000 --> 00:06:00,000\n"
    "Управление перегрузкой и повторная передача потерянных сегментов.\n\n"
    "5\n"
    "00:06:00,000 --> 00:07:30,000\n"
    "Протокол UDP и сценарии потокового мультимедиа.\n\n"
    "6\n"
    "00:07:30,000 --> 00:09:00,000\n"
    "Итоги сравнения TCP и UDP для практических систем.\n"
)

# Лекция с длинной темой 1 (8 реплик по 60с = 8 мин > 6 мин) для проверки missing_boundary
_LONG_TOPIC_SRT = "\n\n".join(
    [
        "1\n00:00:00,000 --> 00:01:30,000\nВведение и мотивация курса.",
        "2\n00:01:30,000 --> 00:03:00,000\nПлан лекции и структура тем.",
        *[
            f"{i}\n00:{3 + (i - 3):02d}:00,000 --> 00:{4 + (i - 3):02d}:00,000\n"
            f"Подробный разбор алгоритма шаг {i - 2}."
            for i in range(3, 11)
        ],
        "11\n00:11:00,000 --> 00:12:30,000\nПрактические выводы.",
        "12\n00:12:30,000 --> 00:14:00,000\nОтветы на вопросы.",
    ]
)


class _InMemoryRepo:
    def __init__(self) -> None:
        self.tasks: dict[str, Task] = {}

    async def create(self, task: Task) -> None:
        self.tasks[task.task_id] = task

    async def get(self, task_id: str) -> Task | None:
        return self.tasks.get(task_id)

    async def update(self, task: Task) -> None:
        self.tasks[task.task_id] = task

    async def mark_stale_as_interrupted(self) -> int:
        return 0

    async def delete(self, task_id: str) -> None:
        self.tasks.pop(task_id, None)


class _FixedSrtTranscriber:
    def __init__(self, srt_text: str = _LECTURE_SRT) -> None:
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
            res = on_usage({"audio_seconds": 540, "provider": "groq", "model": "whisper-large-v3"})
            if res is not None:
                await res
        return srt_path


class _RecordingAudioCutter:
    def __init__(self) -> None:
        self.recorded_sections: list[tuple[str, str, str]] = []

    async def cut(self, source_path, sections, output_dir) -> list[Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fragments: list[Path] = []
        for idx, section in enumerate(sections):
            self.recorded_sections.append((section.title, section.start, section.end))
            frag = out / f"section_{idx}.mp3"
            frag.write_bytes(b"ID3-audio")
            fragments.append(frag)
        return fragments


def _chat_ok(
    content: str,
    *,
    model: str = "google/gemini-3.6-flash",
    prompt_tokens: int = 120,
    completion_tokens: int = 40,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-unified",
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


async def _wait_terminal(client: httpx.AsyncClient, task_id: str, repo: _InMemoryRepo) -> dict:
    for _ in range(200):
        task = await repo.get(task_id)
        if task is not None and task.status in (TaskStatus.DONE, TaskStatus.FAILED):
            resp = await client.get(f"/api/v1/tasks/{task_id}")
            assert resp.status_code == 200
            return resp.json()
        await asyncio.sleep(0.01)
    raise TimeoutError(f"Task {task_id} did not reach terminal state")


def _make_llm(
    handler: Any,
    telemetry: RouterTelemetryRegistry,
    *,
    max_attempts_required: int = 3,
) -> LlmClient:
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=telemetry,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-ci-fake-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    return LlmClient(
        sdk_client,
        ModelCooldown(),
        telemetry=telemetry,
        max_attempts_required=max_attempts_required,
    )


async def _run_api_lecture(
    tmp_path: Path,
    *,
    unified_plan: bool,
    compact_transcript: bool,
    telemetry: RouterTelemetryRegistry,
) -> tuple[str, list[dict], list[tuple[str, str, str]], bytes]:
    wire_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_requests.append(body)
        model = body["model"]
        prompt = str(body["messages"][0]["content"])

        if "start_cue" in prompt:
            return _chat_ok(
                json.dumps(
                    [
                        {
                            "title": "Архитектура сетей",
                            "sections": [
                                {"title": "Основы передачи пакетов и OSI", "start_cue": 1},
                            ],
                        },
                        {
                            "title": "Транспортный уровень",
                            "sections": [
                                {"title": "Протокол TCP и окна", "start_cue": 3},
                                {"title": "Протокол UDP и сравнение", "start_cue": 5},
                            ],
                        },
                    ],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=220,
                completion_tokens=45,
            )
        if "КРУПНОЙ темы" in prompt:
            return _chat_ok(
                json.dumps(
                    [
                        {"title": "Архитектура сетей", "start": "00:00:00", "end": "00:03:00"},
                        {"title": "Транспортный уровень", "start": "00:03:00", "end": "00:09:00"},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=210,
                completion_tokens=35,
            )
        if "разбей его на смысловые разделы" in prompt:
            if "архитектуру сетей" in prompt:
                return _chat_ok(
                    json.dumps(
                        [
                            {
                                "title": "Основы передачи пакетов и OSI",
                                "start": "00:00:00",
                                "end": "00:03:00",
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    model=model,
                    prompt_tokens=110,
                    completion_tokens=25,
                )
            return _chat_ok(
                json.dumps(
                    [
                        {"title": "Протокол TCP и окна", "start": "00:03:00", "end": "00:06:00"},
                        {
                            "title": "Протокол UDP и сравнение",
                            "start": "00:06:00",
                            "end": "00:09:00",
                        },
                    ],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=140,
                completion_tokens=30,
            )
        return _chat_ok(
            "Подробный конспект раздела по лекции с сохранением всех деталей.",
            model=model,
            prompt_tokens=95,
            completion_tokens=30,
        )

    repo = _InMemoryRepo()
    storage = FakeStorage(public=False)
    cutter = _RecordingAudioCutter()
    llm = _make_llm(handler, telemetry)
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        compact_transcript=compact_transcript,
        unified_plan=unified_plan,
    )
    service = PipelineService(
        repository=repo,
        transcriber=_FixedSrtTranscriber(_LECTURE_SRT),
        structurizer=structurizer,
        audio_cutter=cutter,
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        storage=storage,
        telemetry=telemetry,
    )
    worker = PipelineWorker(service=service, concurrency=1)
    app = create_app()
    app.dependency_overrides[deps.get_repository] = lambda: repo
    app.dependency_overrides[deps.get_worker] = lambda: worker
    app.dependency_overrides[deps.get_storage] = lambda: storage
    app.dependency_overrides[deps.get_work_dir] = lambda: tmp_path
    app.state.repository = repo
    app.state.worker = worker
    app.state.work_dir = tmp_path
    app.state.storage = storage
    app.state.llm = llm
    app.state.llm_telemetry = telemetry
    app.state.prompts_dir = Path("prompts")
    app.state.frames_provider_factory = None

    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            resp = await client.post(
                "/api/v1/tasks",
                files={"audio": ("lecture.mp3", b"fake-audio-bytes", "audio/mpeg")},
            )
            assert resp.status_code in (200, 202)
            task_id = resp.json()["task_id"]
            _ = await _wait_terminal(client, task_id, repo)
            task_obj = await repo.get(task_id)
            assert task_obj is not None and task_obj.status == TaskStatus.DONE, task_obj
            dl_resp = await client.get(f"/api/v1/tasks/{task_id}/result")
            assert dl_resp.status_code == 200
            zip_bytes = dl_resp.content
    finally:
        await worker.stop()

    return task_id, wire_requests, cutter.recorded_sections, zip_bytes


@pytest.mark.asyncio
async def test_e2e_unified_plan_single_planning_request_and_telemetry_comparison(
    tmp_path: Path,
) -> None:
    telemetry = RouterTelemetryRegistry()

    # 1. Контрольный прогон: unified_plan=False (двухэтапная схема: 1 split_topics + 2 subsplit = 3)
    base_id, base_reqs, base_clips, _ = await _run_api_lecture(
        tmp_path / "base",
        unified_plan=False,
        compact_transcript=False,
        telemetry=telemetry,
    )
    # 2. Единый план с raw SRT (unified_plan=True, compact_transcript=False) -> 1 запрос!
    uni_raw_id, uni_raw_reqs, uni_raw_clips, uni_raw_zip = await _run_api_lecture(
        tmp_path / "uni_raw",
        unified_plan=True,
        compact_transcript=False,
        telemetry=telemetry,
    )
    # 3. Единый план с compact транскриптом (независимые переключатели) -> 1 запрос планирования!
    uni_cmp_id, uni_cmp_reqs, uni_cmp_clips, _ = await _run_api_lecture(
        tmp_path / "uni_cmp",
        unified_plan=True,
        compact_transcript=True,
        telemetry=telemetry,
    )

    base_summary = telemetry.summary_for(base_id)
    uni_raw_summary = telemetry.summary_for(uni_raw_id)
    uni_cmp_summary = telemetry.summary_for(uni_cmp_id)

    # До оформления в едином плане ровно 1 запрос планирования (против 3 в двухэтапном)
    assert base_summary.by_stage["split_topics"].router_http_attempts == 1
    assert base_summary.by_stage["subsplit"].router_http_attempts == 2
    assert "unified_plan" not in base_summary.by_stage

    assert uni_raw_summary.by_stage["unified_plan"].router_http_attempts == 1
    assert "split_topics" not in uni_raw_summary.by_stage
    assert "subsplit" not in uni_raw_summary.by_stage
    assert uni_cmp_summary.by_stage["unified_plan"].router_http_attempts == 1
    assert "split_topics" not in uni_cmp_summary.by_stage
    assert "subsplit" not in uni_cmp_summary.by_stage

    # Порядок разделов и таймкоды нарезки полностью совпадают с двухэтапной схемой
    assert uni_raw_clips == [
        ("Основы передачи пакетов и OSI", "00:00:00", "00:03:00"),
        ("Протокол TCP и окна", "00:03:00", "00:06:00"),
        ("Протокол UDP и сравнение", "00:06:00", "00:09:00"),
    ]
    assert uni_raw_clips == base_clips
    assert uni_cmp_clips == base_clips

    # Проверяем готовый экспортированный конспект (порядок и содержимое)
    import io

    with zipfile.ZipFile(io.BytesIO(uni_raw_zip)) as zf:
        md_names = [n for n in zf.namelist() if n.endswith(".md")]
        assert md_names
        combined = "\n".join(zf.read(n).decode("utf-8") for n in md_names)
        pos1 = combined.find("Основы передачи пакетов и OSI")
        pos2 = combined.find("Протокол TCP и окна")
        pos3 = combined.find("Протокол UDP и сравнение")
        assert 0 <= pos1 < pos2 < pos3

    # Отдельные измерения стадии планирования
    cmp = compare_planning_runs(base_summary, uni_raw_summary)
    assert cmp.baseline_planning_http_attempts == 3
    assert cmp.candidate_planning_http_attempts == 1
    assert cmp.saved_planning_http_attempts == 2
    assert cmp.candidate_unified_plan_attempts == 1
    assert cmp.candidate_local_repair_attempts == 0
    assert cmp.candidate_fallback_split_topics_attempts == 0
    assert cmp.saved_planning_prompt_tokens > 0


@pytest.mark.asyncio
async def test_local_defect_repairs_only_affected_topic_without_replanning_others(
    tmp_path: Path,
) -> None:
    telemetry = RouterTelemetryRegistry()
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(_LONG_TOPIC_SRT, encoding="utf-8")
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        model = body["model"]
        if "start_cue" in prompt:
            calls.append("unified_plan")
            # Тема 0 и тема 2 валидны (по 3 мин), тема 1 — 8 минут одним разделом (missing_boundary)
            return _chat_ok(
                json.dumps(
                    [
                        {"title": "Введение", "sections": [{"title": "Обзор", "start_cue": 1}]},
                        {
                            "title": "Основной алгоритм",
                            "sections": [{"title": "Весь алгоритм целиком", "start_cue": 3}],
                        },
                        {"title": "Итоги", "sections": [{"title": "Выводы", "start_cue": 11}]},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if "разбей его на смысловые разделы" in prompt:
            calls.append("subsplit")
            # Пересчитывается ТОЛЬКО тема 1 (03:00..11:00)
            assert "шаг 1" in prompt
            assert "мотивация курса" not in prompt
            return _chat_ok(
                json.dumps(
                    [
                        {
                            "title": "Первая половина алгоритма",
                            "start": "00:03:00",
                            "end": "00:07:00",
                        },
                        {
                            "title": "Вторая половина алгоритма",
                            "start": "00:07:00",
                            "end": "00:11:00",
                        },
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        calls.append("render")
        return _chat_ok("Конспект раздела.", model=model)

    llm = _make_llm(handler, telemetry)
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
    )
    with bind_task_telemetry("task-local-repair", telemetry):
        res = await structurizer.structurize(srt_path, tmp_path / "out")

    # Ровно 1 unified_plan + ровно 1 subsplit (только для дефектной темы 1) + 4 render
    assert calls.count("unified_plan") == 1
    assert calls.count("subsplit") == 1
    assert calls.count("render") == 4
    flat = [sec for topic in res.topics for sec in topic.sections]
    assert [s.title for s in flat] == [
        "Обзор",
        "Первая половина алгоритма",
        "Вторая половина алгоритма",
        "Выводы",
    ]
    assert [(s.start, s.end) for s in flat] == [
        ("00:00:00", "00:03:00"),
        ("00:03:00", "00:07:00"),
        ("00:07:00", "00:11:00"),
        ("00:11:00", "00:14:00"),
    ]


@pytest.mark.asyncio
async def test_unusable_plan_falls_back_once_to_two_stage_non_recursively(
    tmp_path: Path,
) -> None:
    telemetry = RouterTelemetryRegistry()
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(_LECTURE_SRT, encoding="utf-8")
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        model = body["model"]
        if "start_cue" in prompt:
            calls.append("unified_plan")
            return _chat_ok("{not valid json", model=model)
        if "КРУПНОЙ темы" in prompt:
            calls.append("split_topics")
            return _chat_ok(
                json.dumps(
                    [{"title": "Сети и транспорт", "start": "00:00:00", "end": "00:09:00"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if "разбей его на смысловые разделы" in prompt:
            calls.append("subsplit")
            return _chat_ok(
                json.dumps(
                    [
                        {"title": "Сетевые основы", "start": "00:00:00", "end": "00:04:30"},
                        {"title": "Протоколы TCP и UDP", "start": "00:04:30", "end": "00:09:00"},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        calls.append("render")
        return _chat_ok("Текст конспекта.", model=model)

    llm = _make_llm(handler, telemetry)
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
    )
    with bind_task_telemetry("task-fallback", telemetry):
        res = await structurizer.structurize(srt_path, tmp_path / "out")

    # Строго 1 попытка unified_plan -> 1 переход на двухэтапный путь (без рекурсии)
    assert calls == ["unified_plan", "split_topics", "subsplit", "render", "render"]
    assert len(res.topics) == 1
    assert len(res.topics[0].sections) == 2


@pytest.mark.asyncio
async def test_oversized_input_skips_unified_plan_and_uses_two_stage_once(
    tmp_path: Path,
) -> None:
    telemetry = RouterTelemetryRegistry()
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(_LECTURE_SRT, encoding="utf-8")
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        model = body["model"]
        if "start_cue" in prompt:
            calls.append("unified_plan")
            raise AssertionError("unified_plan не должен отправляться при чрезмерном входе")
        if "КРУПНОЙ темы" in prompt:
            calls.append("split_topics")
            return _chat_ok(
                json.dumps(
                    [{"title": "Сети", "start": "00:00:00", "end": "00:09:00"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if "разбей его на смысловые разделы" in prompt:
            calls.append("subsplit")
            return _chat_ok(
                json.dumps(
                    [{"title": "Обзор сетей", "start": "00:00:00", "end": "00:09:00"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        calls.append("render")
        return _chat_ok("Текст конспекта.", model=model)

    llm = _make_llm(handler, telemetry)
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
        # Порог ниже размера промпта -> детерминированный переход на двухэтапный путь
        unified_plan_max_input_tokens=1000,
    )
    # Дополним SRT, чтобы гарантированно превысить порог 1000 токенов
    srt_path.write_text(
        _LECTURE_SRT + "\n\n" + ("7\n00:09:00,000 --> 00:09:10,000\n" + "слово " * 1500),
        encoding="utf-8",
    )
    with bind_task_telemetry("task-oversized", telemetry):
        res = await structurizer.structurize(srt_path, tmp_path / "out")

    assert calls == ["split_topics", "subsplit", "render"]
    assert len(res.topics) == 1
    summary = telemetry.summary_for("task-oversized")
    assert summary.by_stage["unified_plan"].skipped_operations == 1


@pytest.mark.asyncio
async def test_quota_exhaustion_on_unified_plan_does_not_trigger_extra_planning(
    tmp_path: Path,
) -> None:
    telemetry = RouterTelemetryRegistry()
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(_LECTURE_SRT, encoding="utf-8")
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            calls.append("unified_plan")
            rpd_raw = {
                "error": {
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [
                                {
                                    "quotaMetric": (
                                        "generativelanguage.googleapis.com/"
                                        "generate_requests_per_model_per_day"
                                    ),
                                    "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                                }
                            ],
                        }
                    ]
                }
            }
            return httpx.Response(
                429,
                json={
                    "error": {
                        "message": "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel",
                        "code": 429,
                        "metadata": {"raw": json.dumps(rpd_raw)},
                    }
                },
            )
        calls.append("unexpected_extra_planning")
        raise AssertionError("При исчерпании квоты дополнительное планирование запрещено")

    llm = _make_llm(handler, telemetry, max_attempts_required=1)
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
    )
    with bind_task_telemetry("task-quota", telemetry), pytest.raises(LlmCallError):
        await structurizer.structurize(srt_path, tmp_path / "out")

    assert calls == ["unified_plan"]


@pytest.mark.asyncio
async def test_checkpoints_reuse_unified_plan_isolate_versions_and_survive_partial_corruption(
    tmp_path: Path,
) -> None:
    telemetry = RouterTelemetryRegistry()
    repo = _InMemoryRepo()
    storage = FakeStorage(public=False)
    task = Task(task_id="task-uni-cp", source_kind="audio")
    await repo.create(task)
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(_LONG_TOPIC_SRT, encoding="utf-8")

    # ── Прогон 1: unified_plan с дефектом темы 1, падает на рендере после чекпоинтов
    run1_calls: list[str] = []

    def handler_run1(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        model = body["model"]
        if "start_cue" in prompt:
            run1_calls.append("unified_plan")
            return _chat_ok(
                json.dumps(
                    [
                        {"title": "Введение", "sections": [{"title": "Обзор", "start_cue": 1}]},
                        {
                            "title": "Основной алгоритм",
                            "sections": [{"title": "Слишком длинный раздел", "start_cue": 3}],
                        },
                        {"title": "Итоги", "sections": [{"title": "Выводы", "start_cue": 11}]},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if "разбей его на смысловые разделы" in prompt:
            run1_calls.append("subsplit")
            return _chat_ok(
                json.dumps(
                    [
                        {"title": "Часть 1 алгоритма", "start": "00:03:00", "end": "00:07:00"},
                        {"title": "Часть 2 алгоритма", "start": "00:07:00", "end": "00:11:00"},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        run1_calls.append("render_fail")
        return httpx.Response(503, json={"error": {"message": "service unavailable"}})

    cp1 = TaskCheckpointSession(
        task=task,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w1",
        usage_accumulator=UsageAccumulator(),
    )
    s1 = GeminiStructurizer(
        gemini_client=_make_llm(handler_run1, telemetry, max_attempts_required=1),
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
    )
    with pytest.raises(LlmCallError):
        await s1.structurize(srt_path, tmp_path / "out1", checkpoints=cp1)

    assert run1_calls[:2] == ["unified_plan", "subsplit"]
    assert cp1.state.topics_plan is not None
    assert cp1.state.topics_plan.processing_version == UNIFIED_PLAN_PROCESSING_VERSION
    assert set(cp1.state.topic_subsplits.keys()) == {"0", "1", "2"}

    # ── Прогон 2 (рестарт с unified_plan=True): план и ремонт переиспользуются (0 планирований)
    run2_calls: list[str] = []

    def handler_run2(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        model = body["model"]
        if (
            "start_cue" in prompt
            or "разбей его на смысловые разделы" in prompt
            or "КРУПНОЙ темы" in prompt
        ):
            run2_calls.append("unexpected_plan")
            raise AssertionError(
                "После рестарта план и готовые исправления должны переиспользоваться"
            )
        run2_calls.append("render")
        return _chat_ok("Готовый конспект раздела.", model=model)

    cp2 = TaskCheckpointSession(
        task=task,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w2",
        usage_accumulator=UsageAccumulator(),
    )
    s2 = GeminiStructurizer(
        gemini_client=_make_llm(handler_run2, telemetry),
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
    )
    res2 = await s2.structurize(srt_path, tmp_path / "out2", checkpoints=cp2)
    assert run2_calls == ["render", "render", "render", "render"]
    assert len(res2.topics) == 3

    # ── Прогон 3 (порча артефакта темы 1 в хранилище): пересчитывается ТОЛЬКО тема 1,
    #    единый план и темы 0 и 2 не уничтожаются и не пересчитываются!
    topic1_key = cp2.state.topic_subsplits["1"].artifact.key
    storage.objects[topic1_key] = b"corrupted-json-bytes"
    run3_calls: list[str] = []

    def handler_run3(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        model = body["model"]
        if "start_cue" in prompt:
            run3_calls.append("unified_plan")
            raise AssertionError("Повреждение одной темы не должно пересчитывать единый план")
        if "разбей его на смысловые разделы" in prompt:
            run3_calls.append("subsplit")
            return _chat_ok(
                json.dumps(
                    [
                        {
                            "title": "Восстановленная часть 1",
                            "start": "00:03:00",
                            "end": "00:07:00",
                        },
                        {
                            "title": "Восстановленная часть 2",
                            "start": "00:07:00",
                            "end": "00:11:00",
                        },
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        run3_calls.append("render")
        return _chat_ok("Конспект после частичного восстановления.", model=model)

    cp3 = TaskCheckpointSession(
        task=task,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w3",
        usage_accumulator=UsageAccumulator(),
    )
    s3 = GeminiStructurizer(
        gemini_client=_make_llm(handler_run3, telemetry),
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
    )
    await s3.structurize(srt_path, tmp_path / "out3", checkpoints=cp3)
    assert run3_calls.count("unified_plan") == 0
    assert run3_calls.count("subsplit") == 1

    # ── Прогон 4 (переключение на двухэтапный режим unified_plan=False):
    #    версии старого (plan_v1) и нового (unified_plan_v1) плана НЕ смешиваются!
    run4_calls: list[str] = []

    def handler_run4(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        model = body["model"]
        if "КРУПНОЙ темы" in prompt:
            run4_calls.append("split_topics")
            return _chat_ok(
                json.dumps(
                    [{"title": "Двухэтапная тема", "start": "00:00:00", "end": "00:14:00"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if "разбей его на смысловые разделы" in prompt:
            run4_calls.append("subsplit")
            return _chat_ok(
                json.dumps(
                    [{"title": "Двухэтапный раздел", "start": "00:00:00", "end": "00:14:00"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        run4_calls.append("render")
        return _chat_ok("Двухэтапный конспект.", model=model)

    cp4 = TaskCheckpointSession(
        task=task,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w4",
        usage_accumulator=UsageAccumulator(),
    )
    s4 = GeminiStructurizer(
        gemini_client=_make_llm(handler_run4, telemetry),
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=False,
    )
    res4 = await s4.structurize(srt_path, tmp_path / "out4", checkpoints=cp4)
    assert run4_calls == ["split_topics", "subsplit", "render"]
    assert cp4.state.topics_plan is not None
    assert cp4.state.topics_plan.processing_version == "plan_v1"
    assert res4.topics[0].title == "Двухэтапная тема"


@pytest.mark.asyncio
async def test_unified_plan_consistent_with_document_slide_alignment_v2(tmp_path: Path) -> None:
    telemetry = RouterTelemetryRegistry()
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(_LECTURE_SRT, encoding="utf-8")
    slide1 = tmp_path / "slide1.png"
    slide2 = tmp_path / "slide2.png"
    slide1.write_bytes(b"\x89PNG\r\n\x1a\nfake1")
    slide2.write_bytes(b"\x89PNG\r\n\x1a\nfake2")
    assets = [
        SlideAsset(
            slide_num=1,
            path=slide1,
            origin="document",
            extracted_text="Модель OSI инкапсуляция заголовков передача пакетов",
            native_text_quality="good",
        ),
        SlideAsset(
            slide_num=2,
            path=slide2,
            origin="document",
            extracted_text="Протокол TCP трёхстороннее рукопожатие скользящее окно",
            native_text_quality="good",
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        model = body["model"]
        if "start_cue" in prompt:
            return _chat_ok(
                json.dumps(
                    [
                        {
                            "title": "Сетевые протоколы",
                            "sections": [
                                {"title": "Модель OSI", "start_cue": 1},
                                {"title": "Протокол TCP", "start_cue": 3},
                                {"title": "Протокол UDP", "start_cue": 5},
                            ],
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if "Модель OSI" in prompt and "Написания" not in prompt and "start_cue" not in prompt:
            return _chat_ok("Разбор модели OSI и инкапсуляции заголовков.", model=model)
        if "Протокол TCP" in prompt and "start_cue" not in prompt:
            return _chat_ok("Разбор TCP, трёхстороннего рукопожатия и окна.", model=model)
        return _chat_ok("Разбор UDP и практического сравнения.", model=model)

    llm = _make_llm(handler, telemetry)
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        document_alignment_mode="v2",
        unified_plan=True,
    )
    res = await structurizer.structurize(
        srt_path,
        tmp_path / "out",
        slide_assets=assets,
        context=StructurizeContext(source_kind="audio"),
    )
    flat = [sec for topic in res.topics for sec in topic.sections]
    assert len(flat) == 3
    assert [s.title for s in flat] == ["Модель OSI", "Протокол TCP", "Протокол UDP"]
    # Каждый привязанный слайд ссылается на валидный индекс раздела в [0, len(flat))
    for assignment in res.slide_assignments:
        if assignment.global_section_id is not None:
            assert 0 <= assignment.global_section_id < len(flat)
    for placement in res.slide_placements:
        if placement.global_section_id is not None:
            assert 0 <= placement.global_section_id < len(flat)


@pytest.mark.asyncio
async def test_resume_after_unified_plan_fallback_to_plan_v1_reuses_plan_and_rendered_sections(
    tmp_path: Path,
) -> None:
    telemetry = RouterTelemetryRegistry()
    repo = _InMemoryRepo()
    storage = FakeStorage(public=False)
    task = Task(task_id="task-uni-fallback-resume", source_kind="audio")
    await repo.create(task)
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(_LECTURE_SRT, encoding="utf-8")

    # ── Прогон 1: unified_plan=True -> fallback в plan_v1 -> sec_0 готов -> сбой на sec_1
    run1_calls: list[str] = []
    render_attempt = 0

    def handler_run1(request: httpx.Request) -> httpx.Response:
        nonlocal render_attempt
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        model = body["model"]
        if "start_cue" in prompt:
            run1_calls.append("unified_plan")
            return _chat_ok("{broken unified json", model=model)
        if "КРУПНОЙ темы" in prompt:
            run1_calls.append("split_topics")
            return _chat_ok(
                json.dumps(
                    [{"title": "Сети и транспорт", "start": "00:00:00", "end": "00:09:00"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if "разбей его на смысловые разделы" in prompt:
            run1_calls.append("subsplit")
            return _chat_ok(
                json.dumps(
                    [
                        {"title": "Сетевые основы", "start": "00:00:00", "end": "00:04:30"},
                        {"title": "Протоколы TCP и UDP", "start": "00:04:30", "end": "00:09:00"},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        render_attempt += 1
        if render_attempt == 1:
            run1_calls.append("render_sec0")
            return _chat_ok("Готовый конспект первого раздела из прогона 1.", model=model)
        run1_calls.append("render_sec1_fail")
        return httpx.Response(503, json={"error": {"message": "service unavailable"}})

    cp1 = TaskCheckpointSession(
        task=task,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w1",
        usage_accumulator=UsageAccumulator(),
    )
    s1 = GeminiStructurizer(
        gemini_client=_make_llm(handler_run1, telemetry, max_attempts_required=1),
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
    )
    with pytest.raises(LlmCallError):
        await s1.structurize(srt_path, tmp_path / "out1", checkpoints=cp1)

    assert run1_calls == [
        "unified_plan",
        "split_topics",
        "subsplit",
        "render_sec0",
        "render_sec1_fail",
    ]
    assert cp1.state.topics_plan is not None
    assert cp1.state.topics_plan.processing_version == "plan_v1"
    saved_plan_id = cp1.state.topics_plan.plan_id
    assert "0" in cp1.state.rendered_sections
    assert "1" not in cp1.state.rendered_sections

    # ── Прогон 2: resume с unified_plan=True -> переиспользует plan_v1 и sec_0
    #    (0 unified_plan, 0 split_topics, 0 subsplit, 0 перерендеров sec_0; plan_id сохранён)
    run2_calls: list[str] = []

    def handler_run2(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        model = body["model"]
        if "start_cue" in prompt:
            run2_calls.append("unexpected_unified_plan")
            raise AssertionError("unified_plan не должен вызываться при валидном чекпоинте plan_v1")
        if "КРУПНОЙ темы" in prompt or "разбей его на смысловые разделы" in prompt:
            run2_calls.append("unexpected_two_stage")
            raise AssertionError("Двухэтапное планирование не должно повторяться при resume")
        assert "Протоколы TCP и UDP" in prompt
        run2_calls.append("render_sec1")
        return _chat_ok("Готовый конспект второго раздела после resume.", model=model)

    cp2 = TaskCheckpointSession(
        task=task,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w2",
        usage_accumulator=UsageAccumulator(),
    )
    s2 = GeminiStructurizer(
        gemini_client=_make_llm(handler_run2, telemetry, max_attempts_required=1),
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
    )
    res2 = await s2.structurize(srt_path, tmp_path / "out2", checkpoints=cp2)

    assert run2_calls == ["render_sec1"]
    assert cp2.state.topics_plan is not None
    assert cp2.state.topics_plan.plan_id == saved_plan_id
    assert cp2.state.topics_plan.processing_version == "plan_v1"
    assert res2.topics[0].sections[0].content == "Готовый конспект первого раздела из прогона 1."
    assert res2.topics[0].sections[1].content == "Готовый конспект второго раздела после resume."

    # ── Прогон 3: смена compact_transcript=True чисто инвалидирует plan_v1 и запускает unified_plan
    run3_calls: list[str] = []

    def handler_run3(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        model = body["model"]
        if "start_cue" in prompt:
            run3_calls.append("unified_plan")
            return _chat_ok(
                json.dumps(
                    [
                        {
                            "title": "Компактная тема",
                            "sections": [
                                {"title": "Компактный раздел 1", "start_cue": 1},
                                {"title": "Компактный раздел 2", "start_cue": 4},
                            ],
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        run3_calls.append("render")
        return _chat_ok("Компактный конспект раздела.", model=model)

    cp3 = TaskCheckpointSession(
        task=task,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w3",
        usage_accumulator=UsageAccumulator(),
    )
    s3 = GeminiStructurizer(
        gemini_client=_make_llm(handler_run3, telemetry, max_attempts_required=1),
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        compact_transcript=True,
        unified_plan=True,
    )
    res3 = await s3.structurize(srt_path, tmp_path / "out3", checkpoints=cp3)

    assert run3_calls == ["unified_plan", "render", "render"]
    assert cp3.state.topics_plan is not None
    assert cp3.state.topics_plan.processing_version == UNIFIED_PLAN_PROCESSING_VERSION
    assert res3.topics[0].title == "Компактная тема"
