"""Сквозные интеграционные тесты парного оформления разделов (тикет 21):
реальный GeminiStructurizer + реальный LlmClient + AsyncOpenAI SDK + httpx.MockTransport
+ TaskCheckpointSession + FakeStorage."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest

from lecturelog.application.checkpoints import TaskCheckpointSession
from lecturelog.application.usage_accumulator import UsageAccumulator
from lecturelog.config.settings import LlmConfig
from lecturelog.domain.exceptions import LlmCallError, LlmOutputError
from lecturelog.domain.models import Task
from lecturelog.domain.slides import (
    SlideAsset,
    SlideAssignment,
    SlideCatalogEntry,
    StructurizeContext,
)
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    build_openrouter_http_client,
)
from lecturelog.infrastructure.slides.alignment.service import AlignmentResult
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from tests.support.fake_storage import FakeStorage

_SECTION_ID_RE = re.compile(r"section_id:\s*(sec_\d+)")


class _InMemoryRepo:
    def __init__(self) -> None:
        self.tasks: dict[str, Task] = {}

    async def create(self, task: Task) -> None:
        self.tasks[task.task_id] = task

    async def get(self, task_id: str) -> Task | None:
        return self.tasks.get(task_id)

    async def update(self, task: Task) -> None:
        self.tasks[task.task_id] = task

    async def delete(self, task_id: str) -> None:
        self.tasks.pop(task_id, None)


def _fmt_srt_ts(total_seconds: int) -> str:
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},000"


def _build_synthetic_srt(section_count: int, *, step_s: int = 30) -> str:
    blocks: list[str] = []
    for i in range(section_count):
        start = _fmt_srt_ts(i * step_s)
        end = _fmt_srt_ts((i + 1) * step_s)
        blocks.append(
            f"{i + 1}\n{start} --> {end}\n"
            f"Спокойный рассказ преподавателя про понятие раздела номер {i + 1} "
            f"с простым примером из практики."
        )
    return "\n\n".join(blocks) + "\n"


def _chat_ok(
    content: str,
    *,
    model: str = "google/gemini-3.6-flash",
    prompt_tokens: int = 180,
    completion_tokens: int = 60,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-paired",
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


def _is_paired_render_request(body: dict[str, Any]) -> bool:
    rf = body.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        js = rf.get("json_schema")
        if isinstance(js, dict) and js.get("name") == "paired_section_render":
            return True
    return False


def test_paired_render_config_flag_defaults_false_and_toggles_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.delenv("LLM_PAIRED_RENDER", raising=False)
    cfg_default = LlmConfig()
    assert cfg_default.paired_render is False
    assert cfg_default.unified_plan is False
    assert cfg_default.compact_transcript is False

    monkeypatch.setenv("LLM_PAIRED_RENDER", "true")
    monkeypatch.setenv("LLM_PAIRED_RENDER_MAX_INPUT_TOKENS", "12000")
    cfg_enabled = LlmConfig()
    assert cfg_enabled.paired_render is True
    assert cfg_enabled.paired_render_max_input_tokens == 12000
    assert cfg_enabled.unified_plan is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("total_sections", "topic_sizes", "expected_render_calls", "expected_total_calls"),
    [
        # 5 тем, 12 коротких разделов (2+2+2+4+2 = 12) -> 1 unified_plan + 6 пар = 7 HTTP-запросов
        (12, [2, 2, 2, 4, 2], 6, 7),
        # 7 тем, 18 коротких разделов (2+2+2+4+2+4+2 = 18) -> 1 unified_plan + 9 пар = 10 HTTP
        (18, [2, 2, 2, 4, 2, 4, 2], 9, 10),
    ],
)
async def test_paired_render_12_and_18_short_sections_exact_http_counts(
    tmp_path: Path,
    total_sections: int,
    topic_sizes: list[int],
    expected_render_calls: int,
    expected_total_calls: int,
) -> None:
    telemetry = RouterTelemetryRegistry()
    srt_path = tmp_path / f"lecture_{total_sections}.srt"
    srt_path.write_text(_build_synthetic_srt(total_sections), encoding="utf-8")

    unified_topics: list[dict[str, Any]] = []
    cue_cursor = 1
    for t_idx, size in enumerate(topic_sizes):
        secs = []
        for _s_idx in range(size):
            secs.append(
                {
                    "title": f"Раздел {cue_cursor}",
                    "start_cue": cue_cursor,
                }
            )
            cue_cursor += 1
        unified_topics.append({"title": f"Тема {t_idx + 1}", "sections": secs})

    wire_requests: list[dict[str, Any]] = []
    render_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_requests.append(body)
        model = body["model"]
        assert body["provider"] == {"only": ["google-ai-studio"], "allow_fallbacks": False}
        assert "hydrogen" not in model.lower()
        prompt = str(body["messages"][0]["content"])

        if "start_cue" in prompt:
            return _chat_ok(json.dumps(unified_topics, ensure_ascii=False), model=model)

        render_requests.append(body)
        assert _is_paired_render_request(body)
        ids = _SECTION_ID_RE.findall(prompt)
        assert len(ids) == 2
        return _chat_ok(
            json.dumps(
                {
                    "sections": [
                        {
                            "section_id": ids[0],
                            "markdown": (
                                f"Подробный конспект первого блока {ids[0].replace('_', ' ')}."
                            ),
                        },
                        {
                            "section_id": ids[1],
                            "markdown": (
                                f"Подробный конспект второго блока {ids[1].replace('_', ' ')}."
                            ),
                        },
                    ]
                },
                ensure_ascii=False,
            ),
            model=model,
        )

    llm = _make_llm(handler, telemetry)
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=2,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
        paired_render=True,
    )
    with bind_task_telemetry(f"task-paired-{total_sections}", telemetry):
        res = await structurizer.structurize(srt_path, tmp_path / "out")

    assert len(render_requests) == expected_render_calls
    assert len(wire_requests) == expected_total_calls
    flat_sections = [s for t in res.topics for s in t.sections]
    assert len(flat_sections) == total_sections
    assert [s.title for s in flat_sections] == [f"Раздел {i + 1}" for i in range(total_sections)]
    # У каждого раздела свои раздельные границы клипа (start/end)
    for i, sec in enumerate(flat_sections):
        assert sec.start == _fmt_srt_ts(i * 30).split(",")[0]
        assert sec.end == _fmt_srt_ts((i + 1) * 30).split(",")[0]


@pytest.mark.asyncio
async def test_paired_render_respects_odd_topic_boundary_complex_legacy_and_tangent_slides(
    tmp_path: Path,
) -> None:
    telemetry = RouterTelemetryRegistry()
    # 5 реплик:
    # Тема 0: sec 0 (обычный), sec 1 (обычный + отступление), sec 2 (нечётный остаток темы 0)
    # Тема 1: sec 3 (сложный с формулами -> одиночный), sec 4 (обычный -> одиночный)
    srt_text = (
        "1\n00:00:00,000 --> 00:00:30,000\n"
        "Введение в архитектуру систем и базовые принципы Modularity при построении модулей.\n\n"
        "2\n00:00:30,000 --> 00:01:00,000\n"
        "Разбираем структуру интерфейса и немного шутим про расписание экзамена.\n\n"
        "3\n00:01:00,000 --> 00:01:30,000\n"
        "Подводим итоги первой темы на простом практическом примере.\n\n"
        "4\n00:01:30,000 --> 00:02:00,000\n"
        "Выведем формулу E = mc^2 и сложность O(V * E) для 1024 узлов и 2048 рёбер.\n\n"
        "5\n00:02:00,000 --> 00:02:30,000\n"
        "Завершаем лекцию обзором рекомендуемой литературы.\n"
    )
    srt_path = tmp_path / "lecture_mixed.srt"
    srt_path.write_text(srt_text, encoding="utf-8")

    paired_calls: list[list[str]] = []
    single_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            return _chat_ok(
                json.dumps(
                    [
                        {
                            "title": "Тема 1",
                            "sections": [
                                {"title": "Архитектура модулей", "start_cue": 1},
                                {"title": "Интерфейсы и оргвопрос", "start_cue": 2},
                                {"title": "Итоги первой темы", "start_cue": 3},
                            ],
                        },
                        {
                            "title": "Тема 2",
                            "sections": [
                                {"title": "Формулы и сложность", "start_cue": 4},
                                {"title": "Литература", "start_cue": 5},
                            ],
                        },
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if _is_paired_render_request(body):
            ids = _SECTION_ID_RE.findall(prompt)
            paired_calls.append(ids)
            return _chat_ok(
                json.dumps(
                    {
                        "sections": [
                            {
                                "section_id": ids[0],
                                "markdown": (
                                    "Рассмотрена архитектура модулей и базовые "
                                    "принципы **Modularity**."
                                ),
                            },
                            {
                                "section_id": ids[1],
                                "markdown": (
                                    "Разобрана структура интерфейса.\n\n"
                                    "> [!tangent]- Отступление от темы\n"
                                    "> Лектор пошутил про расписание экзамена."
                                ),
                            },
                        ]
                    },
                    ensure_ascii=False,
                ),
                model=model,
            )
        single_calls.append(prompt)
        return _chat_ok("Одиночно оформленный конспект раздела с формулой E = mc^2.", model=model)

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
        paired_render=True,
        document_alignment_mode="v2",
    )

    # Подключим v2-выравнивание с двумя слайдами в разных разделах (справочники и размещение)
    slide_a_path = tmp_path / "slide_1.png"
    slide_b_path = tmp_path / "slide_2.png"
    slide_a_path.write_bytes(b"\x89PNG\r\n\x1a\nfake1")
    slide_b_path.write_bytes(b"\x89PNG\r\n\x1a\nfake2")
    slide_assets = [
        SlideAsset(
            slide_num=1,
            path=slide_a_path,
            origin="document",
            extracted_text="Modularity principles",
            native_text_quality="good",
        ),
        SlideAsset(
            slide_num=2,
            path=slide_a_path,
            origin="document",
            extracted_text="Divider",
            native_text_quality="good",
        ),
        SlideAsset(
            slide_num=3,
            path=slide_b_path,
            origin="document",
            extracted_text="Literature",
            native_text_quality="good",
        ),
    ]

    async def _fake_align(**_kwargs: Any) -> AlignmentResult:
        return AlignmentResult(
            catalog={
                1: SlideCatalogEntry(
                    1, "content", "Модульность", "Modularity", proper_nouns=("Modularity",)
                ),
                2: SlideCatalogEntry(2, "divider", "Разделитель", "", proper_nouns=()),
                3: SlideCatalogEntry(
                    3, "content", "Литература", "Literature", proper_nouns=("BibTeX",)
                ),
            },
            assignments=(
                SlideAssignment(1, "discussed", 0, (1,), 5.0, "verified", 0.9, "ok"),
                SlideAssignment(3, "unbound", 4, (), None, "unresolved", 0.3, "weak_evidence"),
            ),
        )

    structurizer._document_alignment.align = _fake_align  # type: ignore[method-assign]

    res = await structurizer.structurize(
        srt_path,
        tmp_path / "out",
        slide_assets=slide_assets,
        context=StructurizeContext(source_kind="audio"),
    )

    # В пару попали ТОЛЬКО (sec_0, sec_1); sec_2, sec_3 (сложный), sec_4 -> одиночные
    assert paired_calls == [["sec_0", "sec_1"]]
    assert len(single_calls) == 3

    flat = [s for t in res.topics for s in t.sections]
    assert len(flat) == 5
    assert "> [!tangent]- Отступление от темы" in flat[1].content
    assert flat[0].slide_indices == [1]
    assert flat[1].slide_indices == []
    assert flat[4].slide_indices == [3]


@pytest.mark.asyncio
async def test_paired_render_localized_defect_persists_valid_half_across_restart_and_toggle_off(
    tmp_path: Path,
) -> None:
    telemetry = RouterTelemetryRegistry()
    srt_path = tmp_path / "lecture_pair.srt"
    srt_path.write_text(_build_synthetic_srt(4), encoding="utf-8")

    storage = FakeStorage()
    repo = _InMemoryRepo()
    task = Task(task_id="task-paired-restart", source_kind="audio")
    await repo.create(task)

    # Прогон 1:
    # - Пара (sec_0, sec_1): sec_0 валиден, sec_1 имеет локализованный дефект (незакрытый код-блок).
    #   Попытка одиночного восстановления sec_1 падает с 503 -> стадия прерывается.
    #   НО sec_0 уже обязан быть сохранён в чекпоинт!
    run1_calls: list[str] = []

    def handler_run1(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            run1_calls.append("unified_plan")
            return _chat_ok(
                json.dumps(
                    [
                        {
                            "title": "Основная тема",
                            "sections": [
                                {"title": "Раздел 1", "start_cue": 1},
                                {"title": "Раздел 2", "start_cue": 2},
                                {"title": "Раздел 3", "start_cue": 3},
                                {"title": "Раздел 4", "start_cue": 4},
                            ],
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if _is_paired_render_request(body):
            ids = _SECTION_ID_RE.findall(prompt)
            run1_calls.append(f"pair:{ids[0]}-{ids[1]}")
            if ids == ["sec_0", "sec_1"]:
                return _chat_ok(
                    json.dumps(
                        {
                            "sections": [
                                {
                                    "section_id": "sec_0",
                                    "markdown": (
                                        "Валидный конспект первого раздела сохранён навсегда."
                                    ),
                                },
                                {
                                    "section_id": "sec_1",
                                    "markdown": "Сломанный блок кода:\n```python\nx = 1",
                                },
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    model=model,
                )
        run1_calls.append("single_recovery_503")
        return httpx.Response(503, json={"error": {"code": 503, "message": "Overloaded"}})

    cp1 = TaskCheckpointSession(
        task=task,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w1",
        usage_accumulator=UsageAccumulator(),
    )
    s1 = GeminiStructurizer(
        gemini_client=_make_llm(handler_run1, telemetry, max_attempts_required=2),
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
        paired_render=True,
    )
    with pytest.raises(LlmCallError):
        await s1.structurize(srt_path, tmp_path / "out1", checkpoints=cp1)

    assert "0" in cp1.state.rendered_sections
    assert "1" not in cp1.state.rendered_sections

    # Прогон 2 (рестарт с новым GeminiStructurizer и новым TaskCheckpointSession):
    # - sec_0 взят из чекпоинта (0 запросов к модели для sec_0!).
    # - Оставшиеся [sec_1, sec_2, sec_3]: (sec_1, sec_2) идут парой, sec_3 — одиночным.
    run2_calls: list[str] = []

    def handler_run2(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = str(body["messages"][0]["content"])
        assert "Раздел 1" not in prompt or "sec_0" not in prompt
        if _is_paired_render_request(body):
            ids = _SECTION_ID_RE.findall(prompt)
            run2_calls.append(f"pair:{ids[0]}-{ids[1]}")
            return _chat_ok(
                json.dumps(
                    {
                        "sections": [
                            {
                                "section_id": ids[0],
                                "markdown": (
                                    f"Конспект после рестарта для {ids[0].replace('_', ' ')}."
                                ),
                            },
                            {
                                "section_id": ids[1],
                                "markdown": (
                                    f"Конспект после рестарта для {ids[1].replace('_', ' ')}."
                                ),
                            },
                        ]
                    },
                    ensure_ascii=False,
                ),
                model=model,
            )
        run2_calls.append("single")
        return _chat_ok("Конспект последнего одиночного раздела.", model=model)

    cp2 = TaskCheckpointSession(
        task=task,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w2",
        usage_accumulator=UsageAccumulator(),
    )
    s2 = GeminiStructurizer(
        gemini_client=_make_llm(handler_run2, telemetry, max_attempts_required=3),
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
        paired_render=True,
    )
    res2 = await s2.structurize(srt_path, tmp_path / "out2", checkpoints=cp2)
    assert run2_calls == ["pair:sec_1-sec_2", "single"]
    assert (
        res2.topics[0].sections[0].content == "Валидный конспект первого раздела сохранён навсегда."
    )

    # Прогон 3: выключение paired_render=False использует ВСЕ сохранённые из парного прогона
    # разделы без единого HTTP-запроса и без потери данных!
    run3_calls: list[str] = []

    def handler_run3(request: httpx.Request) -> httpx.Response:
        run3_calls.append("unexpected_http")
        raise AssertionError(
            "При выключении paired_render готовые разделы не должны пересчитываться"
        )

    cp3 = TaskCheckpointSession(
        task=task,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "w3",
        usage_accumulator=UsageAccumulator(),
    )
    s3 = GeminiStructurizer(
        gemini_client=_make_llm(handler_run3, telemetry, max_attempts_required=3),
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
        paired_render=False,
    )
    res3 = await s3.structurize(srt_path, tmp_path / "out3", checkpoints=cp3)
    assert run3_calls == []
    assert [s.content for s in res3.topics[0].sections] == [
        s.content for s in res2.topics[0].sections
    ]


@pytest.mark.asyncio
async def test_paired_render_duplicate_ids_splits_once_within_budget_and_never_recurses(
    tmp_path: Path,
) -> None:
    telemetry = RouterTelemetryRegistry()
    srt_path = tmp_path / "lecture_dup.srt"
    srt_path.write_text(_build_synthetic_srt(2), encoding="utf-8")

    # Сценарий A: бюджет = 3 -> 1 парный с дублирующимся ID (отклоняется целиком)
    # -> ровно 2 одиночных запроса (без рекурсии) -> успех.
    calls_a: list[str] = []

    def handler_a(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            calls_a.append("plan")
            return _chat_ok(
                json.dumps(
                    [
                        {
                            "title": "Тема",
                            "sections": [
                                {"title": "Первый", "start_cue": 1},
                                {"title": "Второй", "start_cue": 2},
                            ],
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if _is_paired_render_request(body):
            calls_a.append("pair")
            return _chat_ok(
                json.dumps(
                    {
                        "sections": [
                            {"section_id": "sec_0", "markdown": "Сомнительный текст А."},
                            {"section_id": "sec_0", "markdown": "Сомнительный текст Б."},
                        ]
                    },
                    ensure_ascii=False,
                ),
                model=model,
            )
        calls_a.append("single")
        return _chat_ok("Надёжный одиночный конспект раздела.", model=model)

    s_a = GeminiStructurizer(
        gemini_client=_make_llm(handler_a, telemetry, max_attempts_required=3),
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
        paired_render=True,
    )
    res_a = await s_a.structurize(srt_path, tmp_path / "out_a")
    assert calls_a == ["plan", "pair", "single", "single"]
    assert all(
        s.content == "Надёжный одиночный конспект раздела." for s in res_a.topics[0].sections
    )

    # Сценарий B: бюджет = 1 -> после невалидного парного ответа остаток бюджета = 0,
    # никаких одиночных запросов сверх бюджета не отправляется.
    calls_b: list[str] = []

    def handler_b(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            calls_b.append("plan")
            return _chat_ok(
                json.dumps(
                    [
                        {
                            "title": "Тема",
                            "sections": [
                                {"title": "Первый", "start_cue": 1},
                                {"title": "Второй", "start_cue": 2},
                            ],
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        calls_b.append("pair")
        return _chat_ok("{truncated json", model=model)

    s_b = GeminiStructurizer(
        gemini_client=_make_llm(handler_b, telemetry, max_attempts_required=1),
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
        paired_render=True,
    )
    with pytest.raises(LlmOutputError):
        await s_b.structurize(srt_path, tmp_path / "out_b")
    assert calls_b == ["plan", "pair"]


def _chat_length_truncated(
    content: str = '{"sections": [{"section_id": "sec_0", "markdown": "Обрывок',
    *,
    model: str = "google/gemini-3.6-flash",
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-length",
            "object": "chat.completion",
            "created": 1700000000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "length",
                    "native_finish_reason": "MAX_TOKENS",
                }
            ],
            "usage": {"prompt_tokens": 180, "completion_tokens": 200, "total_tokens": 380},
        },
    )


@pytest.mark.asyncio
async def test_paired_render_length_limit_splits_immediately_and_transient_503_retries_pair(
    tmp_path: Path,
) -> None:
    srt_path = tmp_path / "lecture_split.srt"
    srt_path.write_text(_build_synthetic_srt(2), encoding="utf-8")

    plan_json = json.dumps(
        [
            {
                "title": "Тема",
                "sections": [
                    {"title": "Первый", "start_cue": 1},
                    {"title": "Второй", "start_cue": 2},
                ],
            }
        ],
        ensure_ascii=False,
    )

    # ── Кейс 1: 1 модель + max_attempts_required=3 -> 1 парный с MAX_TOKENS -> сразу 2 одиночных
    calls_1: list[str] = []

    def handler_1(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            calls_1.append("plan")
            return _chat_ok(plan_json, model=model)
        if _is_paired_render_request(body):
            calls_1.append("pair_length")
            return _chat_length_truncated(model=model)
        calls_1.append("single")
        return _chat_ok("Полный одиночный конспект раздела.", model=model)

    s_1 = GeminiStructurizer(
        gemini_client=_make_llm(handler_1, RouterTelemetryRegistry(), max_attempts_required=3),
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
        paired_render=True,
    )
    res_1 = await s_1.structurize(srt_path, tmp_path / "out_1")
    assert calls_1 == ["plan", "pair_length", "single", "single"]
    assert all(s.content == "Полный одиночный конспект раздела." for s in res_1.topics[0].sections)

    # ── Кейс 2: 2 модели + max_attempts_required=2 -> 1 парный с MAX_TOKENS -> сразу 2 одиночных
    calls_2: list[str] = []

    def handler_2(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            calls_2.append("plan")
            return _chat_ok(plan_json, model=model)
        if _is_paired_render_request(body):
            calls_2.append(f"pair_length:{model}")
            return _chat_length_truncated(model=model)
        calls_2.append("single")
        return _chat_ok("Одиночный конспект на двух моделях.", model=model)

    s_2 = GeminiStructurizer(
        gemini_client=_make_llm(handler_2, RouterTelemetryRegistry(), max_attempts_required=2),
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash", "google/gemini-3.8-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
        paired_render=True,
    )
    res_2 = await s_2.structurize(srt_path, tmp_path / "out_2")
    assert len(calls_2) == 4
    assert calls_2[0] == "plan"
    assert calls_2[1].startswith("pair_length:")
    assert calls_2[2:] == ["single", "single"]
    assert all(s.content == "Одиночный конспект на двух моделях." for s in res_2.topics[0].sections)

    # ── Кейс 3: бюджет=1 -> 1 парный с MAX_TOKENS -> ошибка без одиночных сверх бюджета
    calls_3: list[str] = []

    def handler_3(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            calls_3.append("plan")
            return _chat_ok(plan_json, model=model)
        if _is_paired_render_request(body):
            calls_3.append("pair_length")
            return _chat_length_truncated(model=model)
        calls_3.append("unexpected_single")
        return _chat_ok("Не должен вызываться.", model=model)

    s_3 = GeminiStructurizer(
        gemini_client=_make_llm(handler_3, RouterTelemetryRegistry(), max_attempts_required=1),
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
        paired_render=True,
    )
    with pytest.raises(LlmCallError):
        await s_3.structurize(srt_path, tmp_path / "out_3")
    assert calls_3 == ["plan", "pair_length"]

    # ── Кейс 4: транзиентный 503 на паре -> ретраит пару (без дробления) и успешно завершает
    calls_4: list[str] = []
    pair_attempts_4 = 0

    def handler_4(request: httpx.Request) -> httpx.Response:
        nonlocal pair_attempts_4
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            calls_4.append("plan")
            return _chat_ok(plan_json, model=model)
        if _is_paired_render_request(body):
            pair_attempts_4 += 1
            if pair_attempts_4 == 1:
                calls_4.append("pair_503")
                return httpx.Response(
                    503, json={"error": {"code": 503, "message": "Service overloaded"}}
                )
            calls_4.append("pair_ok")
            return _chat_ok(
                json.dumps(
                    {
                        "sections": [
                            {
                                "section_id": "sec_0",
                                "markdown": "Конспект первого раздела после ретрая пары.",
                            },
                            {
                                "section_id": "sec_1",
                                "markdown": "Конспект второго раздела после ретрая пары.",
                            },
                        ]
                    },
                    ensure_ascii=False,
                ),
                model=model,
            )
        calls_4.append("unexpected_single")
        return _chat_ok("Не должен вызываться.", model=model)

    s_4 = GeminiStructurizer(
        gemini_client=_make_llm(handler_4, RouterTelemetryRegistry(), max_attempts_required=3),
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
        paired_render=True,
    )
    res_4 = await s_4.structurize(srt_path, tmp_path / "out_4")
    assert calls_4 == ["plan", "pair_503", "pair_ok"]
    assert res_4.topics[0].sections[0].content == "Конспект первого раздела после ретрая пары."
    assert res_4.topics[0].sections[1].content == "Конспект второго раздела после ретрая пары."


@pytest.mark.asyncio
async def test_paired_render_falls_back_across_models_on_rpd_zero_limit_and_byok_401(
    tmp_path: Path,
) -> None:
    srt_path = tmp_path / "lecture_fallback.srt"
    srt_path.write_text(_build_synthetic_srt(2), encoding="utf-8")

    plan_json = json.dumps(
        [
            {
                "title": "Тема",
                "sections": [
                    {"title": "Первый", "start_cue": 1},
                    {"title": "Второй", "start_cue": 2},
                ],
            }
        ],
        ensure_ascii=False,
    )
    pair_ok_json = json.dumps(
        {
            "sections": [
                {
                    "section_id": "sec_0",
                    "markdown": "Конспект первого раздела на резервной модели.",
                },
                {
                    "section_id": "sec_1",
                    "markdown": "Конспект второго раздела на резервной модели.",
                },
            ]
        },
        ensure_ascii=False,
    )

    model_a = "google/gemini-3.6-flash"
    model_b = "google/gemini-3.8-flash"

    # ── Кейс 1: model_A отдаёт 429 rpd_zero_limit (limit: 0) -> пара рендерится на model_B
    calls_zero: list[str] = []

    def handler_zero(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            calls_zero.append(f"plan:{model}")
            return _chat_ok(plan_json, model=model)
        if _is_paired_render_request(body):
            if model == model_a:
                calls_zero.append(f"pair_zero:{model}")
                return httpx.Response(
                    429,
                    json={
                        "error": {
                            "code": 429,
                            "message": "Provider returned error",
                            "metadata": {
                                "provider_name": "Google AI Studio",
                                "raw": json.dumps(
                                    {
                                        "error": {
                                            "code": 429,
                                            "status": "RESOURCE_EXHAUSTED",
                                            "message": (
                                                "Quota exceeded for metric: "
                                                "generativelanguage.googleapis.com/"
                                                "generate_content_free_tier_requests, limit: 0"
                                            ),
                                            "details": [
                                                {
                                                    "@type": (
                                                        "type.googleapis.com/"
                                                        "google.rpc.QuotaFailure"
                                                    ),
                                                    "violations": [
                                                        {
                                                            "quotaId": (
                                                                "GenerateRequestsPerDay"
                                                                "PerProjectPerModel-FreeTier"
                                                            ),
                                                            "quotaMetric": (
                                                                "generativelanguage.googleapis.com/"
                                                                "generate_content_free_tier_requests"
                                                            ),
                                                            "quotaValue": "0",
                                                        }
                                                    ],
                                                }
                                            ],
                                        }
                                    }
                                ),
                            },
                        }
                    },
                )
            calls_zero.append(f"pair_ok:{model}")
            return _chat_ok(pair_ok_json, model=model)
        calls_zero.append(f"unexpected_single:{model}")
        return _chat_ok("Не должен вызываться.", model=model)

    s_zero = GeminiStructurizer(
        gemini_client=_make_llm(handler_zero, RouterTelemetryRegistry(), max_attempts_required=3),
        split_models=[model_b],
        subsplit_models=[model_b],
        render_models=[model_a, model_b],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
        paired_render=True,
    )
    res_zero = await s_zero.structurize(srt_path, tmp_path / "out_zero")
    assert calls_zero == [f"plan:{model_b}", f"pair_zero:{model_a}", f"pair_ok:{model_b}"]
    assert res_zero.topics[0].sections[0].content == "Конспект первого раздела на резервной модели."
    assert res_zero.topics[0].sections[1].content == "Конспект второго раздела на резервной модели."

    # ── Кейс 2: model_A отдаёт Google BYOK 401 -> пара рендерится на model_B
    calls_byok: list[str] = []

    def handler_byok(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            calls_byok.append(f"plan:{model}")
            return _chat_ok(plan_json, model=model)
        if _is_paired_render_request(body):
            if model == model_a:
                calls_byok.append(f"pair_401:{model}")
                return httpx.Response(
                    401,
                    json={
                        "error": {
                            "code": 401,
                            "message": "Provider returned error",
                            "metadata": {
                                "provider_name": "Google AI Studio",
                                "is_byok": True,
                                "raw": "API key not valid",
                            },
                        }
                    },
                )
            calls_byok.append(f"pair_ok:{model}")
            return _chat_ok(pair_ok_json, model=model)
        calls_byok.append(f"unexpected_single:{model}")
        return _chat_ok("Не должен вызываться.", model=model)

    s_byok = GeminiStructurizer(
        gemini_client=_make_llm(handler_byok, RouterTelemetryRegistry(), max_attempts_required=3),
        split_models=[model_b],
        subsplit_models=[model_b],
        render_models=[model_a, model_b],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
        paired_render=True,
    )
    res_byok = await s_byok.structurize(srt_path, tmp_path / "out_byok")
    assert calls_byok == [f"plan:{model_b}", f"pair_401:{model_a}", f"pair_ok:{model_b}"]
    assert res_byok.topics[0].sections[0].content == "Конспект первого раздела на резервной модели."
    assert res_byok.topics[0].sections[1].content == "Конспект второго раздела на резервной модели."

    # ── Кейс 3: stop_on_outcomes при finish_reason=length на цепочке [model_A, model_B]
    # не тратит 2-ю попытку пары на model_B, а сразу дробит пару в 2 одиночных рендера.
    calls_split: list[str] = []

    def handler_split(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            calls_split.append(f"plan:{model}")
            return _chat_ok(plan_json, model=model)
        if _is_paired_render_request(body):
            calls_split.append(f"pair_length:{model}")
            return _chat_length_truncated(model=model)
        calls_split.append(f"single:{model}")
        return _chat_ok("Одиночный конспект после мгновенного дробления.", model=model)

    s_split = GeminiStructurizer(
        gemini_client=_make_llm(handler_split, RouterTelemetryRegistry(), max_attempts_required=3),
        split_models=[model_a],
        subsplit_models=[model_a],
        render_models=[model_a, model_b],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
        paired_render=True,
    )
    res_split = await s_split.structurize(srt_path, tmp_path / "out_split")
    assert calls_split == [
        f"plan:{model_a}",
        f"pair_length:{model_a}",
        f"single:{model_a}",
        f"single:{model_a}",
    ]
    assert all(
        s.content == "Одиночный конспект после мгновенного дробления."
        for s in res_split.topics[0].sections
    )
