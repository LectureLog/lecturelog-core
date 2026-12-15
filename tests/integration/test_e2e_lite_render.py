"""Сквозные интеграционные тесты оформления разделов через Lite/Flash (тикет 19):
API → воркер → пайплайн → структуризатор → LlmClient → AsyncOpenAI → MockTransport → экспорт."""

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
from lecturelog.domain.slides import (
    SlideAsset,
    SlideAssignment,
    SlideCatalogEntry,
    StructurizeContext,
)
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    build_openrouter_http_client,
    compare_render_profile_runs,
)
from lecturelog.infrastructure.slides.alignment.service import AlignmentResult
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from tests.support.fake_storage import FakeStorage

_MIXED_LECTURE_SRT = (
    "1\n"
    "00:00:00,000 --> 00:00:10,000\n"
    "Сегодня спокойно обсудим организацию курса, расписание семинаров "
    "и правила сдачи домашних работ.\n\n"
    "2\n"
    "00:00:10,000 --> 00:00:20,000\n"
    "Выведем формулу E = mc^2 и алгоритм со сложностью O(V * E) при 2048 узлах, "
    "1024 рёбрах, 4096 буфере, 16 потоках и 99.9%.\n\n"
    "3\n"
    "00:00:20,000 --> 00:00:30,000\n"
    "В заключение разберём практические советы по подготовке к зачёту "
    "в 2026 году и тайминг 150 мс.\n"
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
    def __init__(self, srt_text: str = _MIXED_LECTURE_SRT) -> None:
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
    model: str,
    prompt_tokens: int = 120,
    completion_tokens: int = 40,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-e2e-lite",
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
                "is_byok": True,
            },
        },
    )


def _overload_503() -> httpx.Response:
    return httpx.Response(
        503,
        json={"error": {"code": 503, "message": "Provider overloaded"}},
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
    render_profile: str,
    telemetry: RouterTelemetryRegistry,
    inject_sec1_overload: bool = False,
    inject_sec3_lite_defect: bool = False,
) -> tuple[str, list[dict], dict, str, dict[str, str], list[tuple[str, str, str]]]:
    wire_requests: list[dict] = []
    sec1_overload_done = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal sec1_overload_done
        body = json.loads(request.content.decode("utf-8"))
        wire_requests.append(body)
        model = body["model"]
        assert body["provider"] == {"only": ["google-ai-studio"], "allow_fallbacks": False}
        assert "hydrogen" not in model.lower()
        assert "pro" not in model.lower()

        prompt_text = str(body["messages"][0]["content"])
        call_no = len(wire_requests)
        if call_no == 1:
            return _chat_completion_response(
                json.dumps(
                    [{"title": "Вводная лекция", "start": "00:00", "end": "00:30"}],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=200,
                completion_tokens=25,
            )
        if call_no == 2:
            return _chat_completion_response(
                json.dumps(
                    [
                        {"title": "Организация курса", "start": "00:00", "end": "00:10"},
                        {"title": "Формулы и оценка сложности", "start": "00:10", "end": "00:20"},
                        {"title": "Практические рекомендации", "start": "00:20", "end": "00:30"},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=180,
                completion_tokens=40,
            )

        if "Организация курса" in prompt_text:
            if inject_sec1_overload and not sec1_overload_done:
                sec1_overload_done = True
                return _overload_503()
            return _chat_completion_response(
                "Обсудили организацию курса:\n"
                "- расписание семинаров;\n"
                "- правила сдачи домашних работ.",
                model=model,
                prompt_tokens=110,
                completion_tokens=30,
            )

        if "Формулы и оценка сложности" in prompt_text:
            return _chat_completion_response(
                "Выведена формула $E = mc^2$ и оценка $O(V \\cdot E)$ для 2048 узлов, "
                "1024 рёбер, буфера 4096, 16 потоков и точности 99.9%.",
                model=model,
                prompt_tokens=150,
                completion_tokens=55,
            )

        # Раздел 3: при inject_sec3_lite_defect Lite отдаёт дефектный обрывок, Flash исправляет.
        if inject_sec3_lite_defect and model == "google/gemini-3.5-flash-lite":
            return _chat_completion_response(
                "Пример плана:\n```python\ncheck_deadline = 2026",
                model=model,
                prompt_tokens=105,
                completion_tokens=15,
            )
        return _chat_completion_response(
            "Практические рекомендации к зачёту в 2026 году:\n"
            "```python\nmax_latency_ms = 150\n```\n"
            "Соблюдайте тайминг 150 мс на контрольных проверках.",
            model=model,
            prompt_tokens=115,
            completion_tokens=45,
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

    async def _no_sleep(_: float) -> None:
        return None

    llm = LlmClient(
        sdk_client,
        ModelCooldown(),
        max_attempts_required=3,
        sleep=_no_sleep,
        telemetry=telemetry,
    )
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash", "google/gemini-3.8-flash"],
        render_profile=render_profile,
        render_lite_models=["google/gemini-3.5-flash-lite"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        effort_render_lite="low",
        document_alignment_mode="legacy",
    )
    service = PipelineService(
        repository=repo,
        transcriber=_FixedSrtTranscriber(_MIXED_LECTURE_SRT),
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
            terminal_task = await repo.get(task_id)
            assert terminal_task is not None
            assert terminal_task.status == TaskStatus.DONE

            result_resp = await api.get(f"/api/v1/tasks/{task_id}/result")
            assert result_resp.status_code == 200
            markdown_files: dict[str, str] = {}
            with zipfile.ZipFile(io.BytesIO(result_resp.content)) as zf:
                structure = json.loads(zf.read("output/structure.json").decode("utf-8"))
                exported_srt = zf.read("output/transcript.srt").decode("utf-8")
                for name in zf.namelist():
                    if name.endswith(".md"):
                        markdown_files[name] = zf.read(name).decode("utf-8")
    finally:
        await worker.stop()
        await sdk_client.close()

    return (
        task_id,
        wire_requests,
        structure,
        exported_srt,
        markdown_files,
        cutter.recorded_sections,
    )


def test_render_profile_is_disabled_by_default(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("LLM_RENDER_PROFILE", raising=False)
    monkeypatch.delenv("LLM_MODELS_RENDER_LITE", raising=False)
    monkeypatch.delenv("LLM_EFFORT_RENDER_LITE", raising=False)

    cfg = LlmConfig()
    assert cfg.render_profile == "flash"
    assert cfg.render_lite_models == ["google/gemini-3.5-flash-lite"]
    assert cfg.effort_render_lite_resolved == cfg.effort_render

    monkeypatch.setenv("LLM_RENDER_PROFILE", "complexity")
    monkeypatch.setenv("LLM_EFFORT_RENDER_LITE", "low")
    cfg_enabled = LlmConfig()
    assert cfg_enabled.render_profile == "complexity"
    assert cfg_enabled.effort_render_lite_resolved == "low"


@pytest.mark.asyncio
async def test_e2e_lite_render_mixed_sections_repair_overload_and_comparison(
    tmp_path: Path,
) -> None:
    telemetry = RouterTelemetryRegistry()

    (
        flash_id,
        flash_reqs,
        flash_struct,
        flash_srt,
        flash_mds,
        flash_cuts,
    ) = await _run_e2e_lecture(
        tmp_path / "flash_control",
        render_profile="flash",
        telemetry=telemetry,
    )

    (
        comp_id,
        comp_reqs,
        comp_struct,
        comp_srt,
        comp_mds,
        comp_cuts,
    ) = await _run_e2e_lecture(
        tmp_path / "complexity_candidate",
        render_profile="complexity",
        telemetry=telemetry,
        inject_sec1_overload=True,
        inject_sec3_lite_defect=True,
    )

    # 1. Контрольный профиль Flash: 1 split + 1 subsplit + 3 Flash render = 5 вызовов.
    assert len(flash_reqs) == 5
    flash_render_reqs = flash_reqs[2:]
    assert [r["model"] for r in flash_render_reqs] == [
        "google/gemini-3.6-flash",
        "google/gemini-3.6-flash",
        "google/gemini-3.6-flash",
    ]
    assert all(r["reasoning"]["effort"] == "medium" for r in flash_render_reqs)

    # 2. Режим complexity на одной лекции:
    #    - Раздел 1 (обычный): Lite (503 overload) -> Lite (200 OK), effort=low
    #    - Раздел 2 (сложный): сразу Flash (без понижения до Lite!), effort=medium
    #    - Раздел 3 (обычный, дефект Lite): Lite (обрывок) -> точечный ремонт на Flash
    #    Итого: 1 split + 1 subsplit + 5 render HTTP-попыток (0 доп. LLM-вызовов на сложность).
    assert len(comp_reqs) == 7
    comp_render_reqs = comp_reqs[2:]
    assert [(r["model"], r["reasoning"]["effort"]) for r in comp_render_reqs] == [
        ("google/gemini-3.5-flash-lite", "low"),
        ("google/gemini-3.5-flash-lite", "low"),
        ("google/gemini-3.6-flash", "medium"),
        ("google/gemini-3.5-flash-lite", "low"),
        ("google/gemini-3.6-flash", "medium"),
    ]

    # 3. Сохранность порядка разделов, клипов, исходного SRT и валидной Markdown-разметки.
    expected_titles = [
        "Организация курса",
        "Формулы и оценка сложности",
        "Практические рекомендации",
    ]
    flash_sections = flash_struct["sections"][0]["subtopics"]
    comp_sections = comp_struct["sections"][0]["subtopics"]
    assert [s["title"] for s in flash_sections] == expected_titles
    assert [s["title"] for s in comp_sections] == expected_titles
    assert (
        comp_cuts
        == flash_cuts
        == [
            ("Организация курса", "00:00:00", "00:00:10"),
            ("Формулы и оценка сложности", "00:00:10", "00:00:20"),
            ("Практические рекомендации", "00:00:20", "00:00:30"),
        ]
    )
    assert flash_srt == _MIXED_LECTURE_SRT
    assert comp_srt == _MIXED_LECTURE_SRT

    # Раздел 3 в экспорте содержит исправленный Flash-ответ, а не обрывок Lite.
    assert "check_deadline" not in comp_sections[2]["content_md"]
    assert "max_latency_ms = 150" in comp_sections[2]["content_md"]
    assert comp_sections[2]["content_md"].count("```") == 2
    assert comp_mds
    joined_md = "\n".join(comp_mds.values())
    assert "Организация курса" in joined_md
    assert "Формулы и оценка сложности" in joined_md
    assert "Практические рекомендации" in joined_md
    assert "E = mc^2" in joined_md
    assert "max_latency_ms = 150" in joined_md
    assert "check_deadline" not in joined_md
    assert joined_md.index("Организация курса") < joined_md.index("Формулы и оценка сложности")
    assert joined_md.index("Формулы и оценка сложности") < joined_md.index(
        "Практические рекомендации"
    )
    assert len(flash_mds) == len(comp_mds)

    # 4. Раздельный учёт перегрузки и ошибок качества + сравнение прогонов.
    cmp = compare_render_profile_runs(
        telemetry.summary_for(flash_id),
        telemetry.summary_for(comp_id),
    )
    assert cmp.baseline_render_sections == 3
    assert cmp.candidate_render_sections == 3
    assert cmp.candidate_lite_routed == 2
    assert cmp.candidate_complex_routed == 1
    assert cmp.candidate_quality_escalations == 1
    assert cmp.candidate_escalation_rate == round(1 / 3, 4)
    assert cmp.candidate_lite_escalation_rate == 0.5
    assert cmp.candidate_overload_errors == 1
    assert cmp.candidate_quality_errors == 1
    assert cmp.baseline_http_attempts == 3
    assert cmp.candidate_http_attempts == 5
    assert cmp.baseline_duration_ms >= 0.0
    assert cmp.candidate_duration_ms >= 0.0
    assert cmp.baseline_prompt_tokens > 0
    assert cmp.candidate_prompt_tokens > 0
    assert cmp.baseline_output_tokens > 0
    assert cmp.candidate_output_tokens > 0
    assert cmp.is_live_measurement is False

    # Метрики телеметрии низкокардинальны (без task_id).
    series = telemetry.metrics_snapshot().series()
    assert all("task_id" not in item["labels"] for item in series)


@pytest.mark.asyncio
async def test_e2e_lite_render_local_glossary_isolation_across_mixed_routes(
    tmp_path: Path,
) -> None:
    """Локальные справочники разделов (document alignment v2) не протекают между соседями
    на разных маршрутах Lite и Flash, а неоднозначное имя переводит раздел на Flash."""
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(
        "1\n00:00:00,000 --> 00:00:10,000\n"
        "В первом разделе Чарльз Бэббидж упоминается в спокойном историческом обзоре курса.\n\n"
        "2\n00:00:10,000 --> 00:00:20,000\n"
        "Во втором разделе лектор говорит про алгоритм Белмана Форда "
        "для поиска кратчайших путей.\n",
        encoding="utf-8",
    )
    slide1 = tmp_path / "s1.png"
    slide2 = tmp_path / "s2.png"
    slide3 = tmp_path / "s3.png"
    for p in (slide1, slide2, slide3):
        p.write_bytes(b"\x89PNG\r\n\x1a\n1")

    wire_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_requests.append(body)
        model = body["model"]
        if len(wire_requests) == 1:
            return _chat_completion_response(
                json.dumps(
                    [{"title": "История и алгоритмы", "start": "00:00", "end": "00:20"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if len(wire_requests) == 2:
            return _chat_completion_response(
                json.dumps(
                    [
                        {"title": "Исторический обзор", "start": "00:00", "end": "00:10"},
                        {"title": "Кратчайшие пути", "start": "00:10", "end": "00:20"},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        prompt_text = str(body["messages"][0]["content"])
        if "Исторический обзор" in prompt_text:
            return _chat_completion_response(
                "Исторический обзор работ, которые вёл Чарльз Бэббидж.",
                model=model,
            )
        return _chat_completion_response(
            "Алгоритм Беллман-Форд для поиска кратчайших путей в графе.",
            model=model,
        )

    telemetry = RouterTelemetryRegistry()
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
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        render_profile="complexity",
        render_lite_models=["google/gemini-3.5-flash-lite"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        effort_render_lite="low",
        document_alignment_mode="v2",
    )

    slide_assets = [
        SlideAsset(
            slide_num=1,
            path=slide1,
            origin="document",
            extracted_text="Charles Babbage history",
            native_text_quality="good",
        ),
        SlideAsset(
            slide_num=2,
            path=slide2,
            origin="document",
            extracted_text="Divider",
            native_text_quality="good",
        ),
        SlideAsset(
            slide_num=3,
            path=slide3,
            origin="document",
            extracted_text="Bellman-Ford shortest paths",
            native_text_quality="good",
        ),
    ]
    alignment_result = AlignmentResult(
        assignments=(
            SlideAssignment(1, "discussed", 0, (1,), 2.0, "verified", 0.9, "ok"),
            SlideAssignment(3, "discussed", 1, (3,), 12.0, "verified", 0.9, "ok"),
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

    try:
        with bind_task_telemetry("task-glossary-mixed", telemetry):
            res = await structurizer.structurize(
                srt_path=srt_path,
                output_dir=tmp_path / "structurize",
                slide_assets=slide_assets,
                context=StructurizeContext(source_kind="audio"),
            )
    finally:
        await sdk_client.close()

    # 1 split + 1 subsplit + 2 renders (0 доп. LLM-вызовов)
    assert len(wire_requests) == 4
    render0, render1 = wire_requests[2], wire_requests[3]

    # Раздел 0: имя из справочника совпадает с речью -> обычный -> Lite.
    # Раздел 1: расхождение «Белмана Форда» vs «Беллман-Форд» -> ambiguous_names -> Flash.
    assert render0["model"] == "google/gemini-3.5-flash-lite"
    assert render0["reasoning"]["effort"] == "low"
    assert render1["model"] == "google/gemini-3.6-flash"
    assert render1["reasoning"]["effort"] == "medium"

    prompt0 = str(render0["messages"][0]["content"])
    prompt1 = str(render1["messages"][0]["content"])
    assert "Чарльз Бэббидж" in prompt0
    assert "Беллман-Форд" not in prompt0
    assert "Беллман-Форд" in prompt1
    assert "Чарльз Бэббидж" not in prompt1

    sections = [s for t in res.topics for s in t.sections]
    assert [s.title for s in sections] == ["Исторический обзор", "Кратчайшие пути"]
    assert sections[0].slide_indices == [1]
    assert sections[1].slide_indices == [3]

    render_summary = telemetry.summary_for("task-glossary-mixed").by_stage["render"]
    assert render_summary.render_sections_total == 2
    assert render_summary.render_lite_routed == 1
    assert render_summary.render_complex_routed == 1
