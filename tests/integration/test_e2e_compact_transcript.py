"""Сквозные тесты компактного представления транскрипта (тикет 17):
API → воркер → пайплайн → структуризатор → SDK → MockTransport → экспорт."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import openai
import pytest

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.worker import PipelineWorker
from lecturelog.config.settings import LlmConfig
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.ports import SlideImage
from lecturelog.domain.slides import (
    SlideAsset,
    SlideAssignment,
    SlideCatalogEntry,
    StructurizeContext,
)
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.frames.binding import bind_frames_to_sections
from lecturelog.infrastructure.frames.placement import place_slides_in_sections
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    build_openrouter_http_client,
    compare_representation_runs,
)
from lecturelog.infrastructure.slides.alignment.service import AlignmentResult
from lecturelog.infrastructure.srt import (
    TRANSCRIPT_REPRESENTATION_COMPACT,
    TRANSCRIPT_REPRESENTATION_RAW_SRT,
)
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from tests.support.fake_storage import FakeStorage

_RICH_SRT = (
    "1\n"
    "00:00:00,000 --> 00:00:06,000\n"
    "Сегодня разберём машину Бэббиджа и формулу E = mc^2...\n"
    "она НЕ является универсальной для квантовых эффектов.\n\n"
    "2\n"
    "00:00:05,000 --> 00:00:12,000\n"
    "Перекрытие реплик: константа 3.14159 и отступление про дедлайн в пятницу.\n\n"
    "3\n"
    "00:05:00,000 --> 00:05:08,000\n"
    "После длинной паузы переходим к алгоритму Беллмана-Форда со сложностью O(V * E).\n\n"
    "4\n"
    "00:05:08,000 --> 00:05:15,000\n"
    "Никогда не игнорируйте циклы отрицательного веса в графе.\n"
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
    def __init__(self, srt_text: str = _RICH_SRT) -> None:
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
            res = on_usage({"audio_seconds": 315, "provider": "groq", "model": "whisper-large-v3"})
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


def _chat_completion_response(
    content: str,
    *,
    model: str = "google/gemini-3.5-flash",
    prompt_tokens: int = 100,
    completion_tokens: int = 30,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-compact",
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


async def _run_e2e_lecture(
    tmp_path: Path,
    *,
    compact_transcript: bool,
    telemetry: RouterTelemetryRegistry,
) -> tuple[str, list[dict], dict, str, list[tuple[str, str, str]]]:
    wire_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_requests.append(body)
        model = body["model"]
        prompt_text = str(body["messages"][0]["content"])
        call_no = len(wire_requests)
        if call_no == 1:
            # split_topics
            return _chat_completion_response(
                json.dumps(
                    [{"title": "Алгоритмы и вычисления", "start": "00:00", "end": "05:15"}],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=200,
                completion_tokens=20,
            )
        if call_no == 2:
            # subsplit: два раздела на границе длинной паузы
            return _chat_completion_response(
                json.dumps(
                    [
                        {"title": "Машина Бэббиджа и формулы", "start": "00:00", "end": "00:12"},
                        {"title": "Алгоритм Беллмана-Форда", "start": "05:00", "end": "05:15"},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=180,
                completion_tokens=30,
            )
        if "Бэббиджа" in prompt_text:
            return _chat_completion_response(
                "Конспект про машину Бэббиджа и формулу E = mc^2.",
                model=model,
                prompt_tokens=120,
                completion_tokens=25,
            )
        return _chat_completion_response(
            "Конспект про алгоритм Беллмана-Форда и отрицательные циклы.",
            model=model,
            prompt_tokens=115,
            completion_tokens=25,
        )

    repo = _InMemoryRepo()
    storage = FakeStorage(public=False)
    cutter = _RecordingAudioCutter()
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
    llm = LlmClient(sdk_client, ModelCooldown(), telemetry=telemetry)
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=["google/gemini-3.5-flash"],
        subsplit_models=["google/gemini-3.5-flash"],
        render_models=["google/gemini-3.5-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        document_alignment_mode="legacy",
        compact_transcript=compact_transcript,
    )
    service = PipelineService(
        repository=repo,
        transcriber=_FixedSrtTranscriber(_RICH_SRT),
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
    app.dependency_overrides[deps.get_work_dir] = lambda: tmp_path
    app.dependency_overrides[deps.get_storage] = lambda: storage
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
            base_url="http://test",
        ) as api:
            create_resp = await api.post(
                "/api/v1/tasks",
                files={"audio": ("lecture.mp3", b"fake-mp3", "audio/mpeg")},
            )
            assert create_resp.status_code == 200
            task_id = create_resp.json()["task_id"]
            status_body = await _wait_terminal(api, task_id, repo)
            assert status_body["error"] is None

            result_resp = await api.get(f"/api/v1/tasks/{task_id}/result")
            assert result_resp.status_code == 200
            with zipfile.ZipFile(io.BytesIO(result_resp.content)) as zf:
                structure = json.loads(zf.read("output/structure.json").decode("utf-8"))
                exported_srt = zf.read("output/transcript.srt").decode("utf-8")
    finally:
        await worker.stop()
        await sdk_client.close()

    return task_id, wire_requests, structure, exported_srt, cutter.recorded_sections


def test_compact_transcript_setting_defaults_to_false(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("LLM_COMPACT_TRANSCRIPT", raising=False)
    cfg = LlmConfig()
    assert cfg.compact_transcript is False

    monkeypatch.setenv("LLM_COMPACT_TRANSCRIPT", "true")
    cfg_enabled = LlmConfig()
    assert cfg_enabled.compact_transcript is True


@pytest.mark.asyncio
async def test_e2e_raw_vs_compact_and_rollback_preserves_srt_clips_and_distinguishes_versions(
    tmp_path: Path,
) -> None:
    telemetry = RouterTelemetryRegistry()

    raw_id, raw_reqs, raw_struct, raw_srt, raw_cuts = await _run_e2e_lecture(
        tmp_path / "raw",
        compact_transcript=False,
        telemetry=telemetry,
    )
    compact_id, compact_reqs, compact_struct, compact_srt, compact_cuts = await _run_e2e_lecture(
        tmp_path / "compact",
        compact_transcript=True,
        telemetry=telemetry,
    )
    rollback_id, _rb_reqs, rollback_struct, rollback_srt, rollback_cuts = await _run_e2e_lecture(
        tmp_path / "rollback",
        compact_transcript=False,
        telemetry=telemetry,
    )

    # 1. Выключенная опция сохраняет исходный путь (полный SRT в промптах).
    assert "00:00:00,000 --> 00:00:06,000" in raw_reqs[0]["messages"][0]["content"]
    assert "00:00:00,000 --> 00:00:06,000" in raw_reqs[1]["messages"][0]["content"]
    assert "00:00:00,000 --> 00:00:06,000" in raw_reqs[2]["messages"][0]["content"]

    # 2. Включённая опция: в планировании стабильные номера и короткие ориентиры,
    # в оформлении — упорядоченная речь и заголовок без SRT-разметки.
    split_prompt = compact_reqs[0]["messages"][0]["content"]
    subsplit_prompt = compact_reqs[1]["messages"][0]["content"]
    render1_prompt = compact_reqs[2]["messages"][0]["content"]
    render2_prompt = compact_reqs[3]["messages"][0]["content"]

    assert "[1 00:00]" in split_prompt
    assert "[3 05:00]" in split_prompt
    assert "-->" not in split_prompt
    assert "[1 00:00]" in subsplit_prompt
    assert "[3 05:00]" in subsplit_prompt
    assert "-->" not in subsplit_prompt

    assert "Машина Бэббиджа и формулы" in render1_prompt
    assert "-->" not in render1_prompt
    assert "[1 00:00]" not in render1_prompt
    assert "E = mc^2..." in render1_prompt
    assert "НЕ является" in render1_prompt
    assert "3.14159" in render1_prompt
    assert "дедлайн в пятницу" in render1_prompt
    assert "Беллмана-Форда" not in render1_prompt  # контекст другого раздела не подмешан

    assert "Алгоритм Беллмана-Форда" in render2_prompt
    assert "-->" not in render2_prompt
    assert "O(V * E)" in render2_prompt
    assert "Никогда не игнорируйте" in render2_prompt
    assert "Бэббиджа" not in render2_prompt

    # 3. В выдаче сохраняются полный оригинальный SRT и одинаковые границы клипов.
    assert raw_srt == _RICH_SRT
    assert compact_srt == _RICH_SRT
    assert rollback_srt == _RICH_SRT
    assert compact_cuts == raw_cuts
    assert rollback_cuts == raw_cuts

    # 4. Версия и отпечаток представления различимы в артефактах; откат не смешивает прогоны.
    raw_meta = raw_struct["metadata"]["transcript_representation"]
    compact_meta = compact_struct["metadata"]["transcript_representation"]
    rollback_meta = rollback_struct["metadata"]["transcript_representation"]

    assert raw_meta["version"] == TRANSCRIPT_REPRESENTATION_RAW_SRT
    assert compact_meta["version"] == TRANSCRIPT_REPRESENTATION_COMPACT
    assert rollback_meta["version"] == TRANSCRIPT_REPRESENTATION_RAW_SRT
    assert raw_meta["fingerprint"] != compact_meta["fingerprint"]
    assert rollback_meta["fingerprint"] == raw_meta["fingerprint"]

    # 5. Сравнение при одной модели и effort: объём текста реально уменьшился,
    # измеренные токены показаны отдельно, а тестовые ответы не выдаются за реальную экономию.
    cmp = compare_representation_runs(
        telemetry.summary_for(raw_id),
        telemetry.summary_for(compact_id),
    )
    assert cmp.same_model_and_effort is True
    assert cmp.baseline_representations == (TRANSCRIPT_REPRESENTATION_RAW_SRT,)
    assert cmp.candidate_representations == (TRANSCRIPT_REPRESENTATION_COMPACT,)
    assert cmp.baseline_fingerprints != cmp.candidate_fingerprints
    assert cmp.sent_text.candidate_chars < cmp.sent_text.baseline_chars
    assert cmp.sent_text.candidate_bytes < cmp.sent_text.baseline_bytes
    assert cmp.measured_prompt_tokens is not None
    assert cmp.real_token_savings_verified is False
    assert (
        telemetry.summary_for(rollback_id).representation_fingerprints == cmp.baseline_fingerprints
    )


@pytest.mark.asyncio
async def test_compact_transcript_document_glossary_isolation_and_video_timeline(
    tmp_path: Path,
) -> None:
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(_RICH_SRT, encoding="utf-8")
    slide1 = tmp_path / "s1.png"
    slide2 = tmp_path / "s2.png"
    slide1.write_bytes(b"\x89PNG\r\n\x1a\n1")
    slide2.write_bytes(b"\x89PNG\r\n\x1a\n2")

    recorded_prompts: list[str] = []
    responses = [
        json.dumps([{"title": "Тема", "start": "00:00", "end": "05:15"}], ensure_ascii=False),
        json.dumps(
            [
                {"title": "Раздел 1", "start": "00:00", "end": "00:12"},
                {"title": "Раздел 2", "start": "05:00", "end": "05:15"},
            ],
            ensure_ascii=False,
        ),
        "Текст раздела 1 про ENIAC.",
        "Текст раздела 2 про Дейкстру.",
    ]

    class _FakeLlm:
        async def call(self, prompt, models, images=None, *, on_usage=None, effort=None, **kwargs):
            recorded_prompts.append(prompt)
            return responses[len(recorded_prompts) - 1]

    structurizer = GeminiStructurizer(
        gemini_client=_FakeLlm(),
        split_models=["google/gemini-3.5-flash"],
        subsplit_models=["google/gemini-3.5-flash"],
        render_models=["google/gemini-3.5-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        document_alignment_mode="v2",
        compact_transcript=True,
    )

    # Слайд 1 привязан к разделу 0, слайд 3 — к разделу 1 (не соседи, чтобы не перекрылись ±1).
    slide_assets = [
        SlideAsset(
            slide_num=1,
            path=slide1,
            origin="document",
            extracted_text="Babbage analytical engine",
            native_text_quality="good",
        ),
        SlideAsset(
            slide_num=2,
            path=slide2,
            origin="document",
            extracted_text="Empty divider",
            native_text_quality="good",
        ),
        SlideAsset(
            slide_num=3,
            path=slide2,
            origin="document",
            extracted_text="Bellman-Ford algorithm",
            native_text_quality="good",
        ),
    ]
    alignment_result = AlignmentResult(
        assignments=(
            SlideAssignment(1, "discussed", 0, (1,), 1.0, "verified", 0.9, "ok"),
            SlideAssignment(3, "discussed", 1, (3,), 300.0, "verified", 0.9, "ok"),
        ),
        catalog={
            1: SlideCatalogEntry(
                1, "content", "Babbage", "Babbage", proper_nouns=("Чарльз Бэббидж",)
            ),
            3: SlideCatalogEntry(
                3, "content", "Bellman-Ford", "Bellman-Ford", proper_nouns=("Беллман-Форд",)
            ),
        },
    )
    structurizer._document_alignment.align = AsyncMock(return_value=alignment_result)

    out_dir = tmp_path / "structurize"
    res = await structurizer.structurize(
        srt_path=srt_path,
        output_dir=out_dir,
        slide_assets=slide_assets,
        context=StructurizeContext(source_kind="audio"),
    )

    # Локальный справочник раздела 0 не утекает в раздел 1 и наоборот.
    render_sec0 = recorded_prompts[2]
    render_sec1 = recorded_prompts[3]
    assert "Чарльз Бэббидж" in render_sec0
    assert "Беллман-Форд" not in render_sec0
    assert "Беллман-Форд" in render_sec1
    assert "Чарльз Бэббидж" not in render_sec1
    assert "-->" not in render_sec0
    assert "-->" not in render_sec1

    # Диагностика документного режима фиксирует версию и отпечаток компактного представления.
    diag = json.loads((out_dir / "document-slide-alignment.json").read_text(encoding="utf-8"))
    assert diag["prompt_versions"]["transcript_representation"] == TRANSCRIPT_REPRESENTATION_COMPACT
    assert diag["prompt_versions"]["representation_fingerprint"] == res.representation.fingerprint

    # Видеорежим (без колоды): привязка кадров к секциям работает на исходной шкале времени.
    recorded_prompts.clear()
    video_res = await structurizer.structurize(
        srt_path=srt_path,
        output_dir=tmp_path / "structurize_video",
        slide_assets=[],
        context=StructurizeContext(source_kind="video"),
    )
    video_frames = [
        SlideImage(path=slide1, timestamp=4.0, caption="Кадр 1"),
        SlideImage(path=slide2, timestamp=304.0, caption="Кадр 2"),
    ]
    bind_frames_to_sections(video_frames, video_res.topics)
    place_slides_in_sections(video_frames, video_res.topics)
    sections = [s for t in video_res.topics for s in t.sections]
    assert sections[0].slide_indices == [1]
    assert sections[1].slide_indices == [2]
    assert "<!-- slide:1 -->" in sections[0].content
    assert "<!-- slide:2 -->" in sections[1].content
