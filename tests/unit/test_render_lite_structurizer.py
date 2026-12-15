"""Unit-тесты маршрутизации Lite/Flash, проверки качества и ремонта в Structurizer."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import openai
import pytest

from lecturelog.domain.exceptions import LlmOutputError
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    build_openrouter_http_client,
)
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer


def _ok_response(
    content: str,
    *,
    model: str,
    prompt_tokens: int = 120,
    completion_tokens: int = 40,
):
    return httpx.Response(
        200,
        json={
            "id": "gen-lite-test",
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


def _make_structurizer(
    handler,
    *,
    telemetry: RouterTelemetryRegistry,
    render_profile: str = "flash",
    effort_render: str = "medium",
    effort_render_lite: str | None = None,
    max_attempts_required: int = 3,
) -> GeminiStructurizer:
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=telemetry,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )

    async def _no_sleep(_: float) -> None:
        return None

    llm = LlmClient(
        sdk_client,
        ModelCooldown(),
        max_attempts_required=max_attempts_required,
        sleep=_no_sleep,
        telemetry=telemetry,
    )
    return GeminiStructurizer(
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
        effort_render=effort_render,
        effort_render_lite=effort_render_lite,
    )


@pytest.mark.asyncio
async def test_complexity_profile_routes_ordinary_to_lite_and_complex_to_flash(tmp_path: Path):
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(
        "1\n00:00:00,000 --> 00:00:10,000\n"
        "Сегодня мы спокойно обсудим организацию курса и порядок сдачи домашних работ.\n\n"
        "2\n00:00:10,000 --> 00:00:20,000\n"
        "Выведем формулу E = mc^2 и алгоритм со сложностью O(V * E) при 2048 узлах и 99.9%.\n",
        encoding="utf-8",
    )
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests.append(body)
        model = body["model"]
        assert body["provider"] == {"only": ["google-ai-studio"], "allow_fallbacks": False}
        assert "hydrogen" not in model.lower()
        assert "pro" not in model.lower()
        if len(requests) == 1:
            return _ok_response(
                json.dumps([{"title": "Введение", "start": "00:00", "end": "00:20"}]),
                model=model,
            )
        if len(requests) == 2:
            return _ok_response(
                json.dumps(
                    [
                        {"title": "Организация курса", "start": "00:00", "end": "00:10"},
                        {"title": "Формулы и сложность", "start": "00:10", "end": "00:20"},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        prompt = str(body["messages"][0]["content"])
        if "Организация курса" in prompt:
            return _ok_response(
                "Обсудили организацию курса и порядок сдачи домашних работ.",
                model=model,
            )
        return _ok_response(
            "Рассмотрели формулу E = mc^2 и сложность O(V * E) для 2048 узлов при 99.9%.",
            model=model,
        )

    telemetry = RouterTelemetryRegistry()
    structurizer = _make_structurizer(
        handler,
        telemetry=telemetry,
        render_profile="complexity",
        effort_render="medium",
        effort_render_lite="low",
    )

    with bind_task_telemetry("task-complexity", telemetry):
        res = await structurizer.structurize(srt_path, tmp_path / "out")

    # 1 split + 1 subsplit + 2 renders = 4 вызова (0 доп. LLM-вызовов на оценку сложности!)
    assert len(requests) == 4
    render_reqs = requests[2:]
    assert render_reqs[0]["model"] == "google/gemini-3.5-flash-lite"
    assert render_reqs[0]["reasoning"]["effort"] == "low"
    assert render_reqs[1]["model"] == "google/gemini-3.6-flash"
    assert render_reqs[1]["reasoning"]["effort"] == "medium"

    sections = res.topics[0].sections
    assert [s.title for s in sections] == ["Организация курса", "Формулы и сложность"]

    summary = telemetry.summary_for("task-complexity").by_stage["render"]
    assert summary.render_sections_total == 2
    assert summary.render_lite_routed == 1
    assert summary.render_complex_routed == 1
    assert summary.render_quality_escalations == 0


@pytest.mark.asyncio
async def test_lite_quality_defect_repairs_only_that_section_on_flash_within_budget(tmp_path: Path):
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(
        "1\n00:00:00,000 --> 00:00:10,000\n"
        "В первом разделе спокойно обсуждаем расписание и правила курса.\n\n"
        "2\n00:00:10,000 --> 00:00:20,000\n"
        "Во втором разделе фиксируем порог 2026 года и задержку 150 мс.\n",
        encoding="utf-8",
    )
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests.append(body)
        model = body["model"]
        if len(requests) == 1:
            return _ok_response(
                json.dumps([{"title": "Тема 1", "start": "00:00", "end": "00:20"}]),
                model=model,
            )
        if len(requests) == 2:
            return _ok_response(
                json.dumps(
                    [
                        {"title": "Раздел 1", "start": "00:00", "end": "00:10"},
                        {"title": "Раздел 2", "start": "00:10", "end": "00:20"},
                    ],
                    ensure_ascii=False,
                ),
                model=model,
            )
        prompt = str(body["messages"][0]["content"])
        if "Раздел 1" in prompt:
            return _ok_response("Обсудили расписание и правила курса.", model=model)
        # Раздел 2: Lite отдаёт обрывок (незакрытый code fence), Flash чинит
        if model == "google/gemini-3.5-flash-lite":
            return _ok_response("Пример:\n```python\nx = 1", model=model)
        return _ok_response(
            "Во втором разделе зафиксирован порог 2026 года и задержка 150 мс.",
            model=model,
        )

    telemetry = RouterTelemetryRegistry()
    structurizer = _make_structurizer(
        handler,
        telemetry=telemetry,
        render_profile="lite",
        max_attempts_required=3,
    )

    with bind_task_telemetry("task-repair", telemetry):
        res = await structurizer.structurize(srt_path, tmp_path / "out")

    render_reqs = requests[2:]
    # Раздел 1 -> только Lite; Раздел 2 -> Lite (дефект) + Flash (ремонт)
    assert [r["model"] for r in render_reqs] == [
        "google/gemini-3.5-flash-lite",
        "google/gemini-3.5-flash-lite",
        "google/gemini-3.6-flash",
    ]
    assert "2026" in res.topics[0].sections[1].content
    assert "```python" not in res.topics[0].sections[1].content

    summary = telemetry.summary_for("task-repair").by_stage["render"]
    assert summary.render_quality_escalations == 1
    assert summary.quality_errors == 1
    assert summary.overload_errors == 0


@pytest.mark.asyncio
async def test_overload_and_quality_share_budget_and_never_return_fragment(tmp_path: Path):
    """2x 503 overload + 1x обрывок Lite исчерпывают бюджет (3/3):
    4-й запрос не уходит, обрывок не отдаётся."""
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(
        "1\n00:00:00,000 --> 00:00:10,000\nОбычная речь про план занятия и домашнюю работу.\n",
        encoding="utf-8",
    )
    requests: list[dict] = []
    render_attempt = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal render_attempt
        body = json.loads(request.content.decode("utf-8"))
        requests.append(body)
        model = body["model"]
        if len(requests) == 1:
            return _ok_response(
                json.dumps([{"title": "Тема", "start": "00:00", "end": "00:10"}]),
                model=model,
            )
        if len(requests) == 2:
            return _ok_response(
                json.dumps([{"title": "Раздел", "start": "00:00", "end": "00:10"}]),
                model=model,
            )
        render_attempt += 1
        if render_attempt <= 2:
            return _overload_503()
        return _ok_response("Обрывок:\n```python\nbroken", model=model)

    telemetry = RouterTelemetryRegistry()
    structurizer = _make_structurizer(
        handler,
        telemetry=telemetry,
        render_profile="lite",
        max_attempts_required=3,
    )

    with (
        bind_task_telemetry("task-exhausted", telemetry),
        pytest.raises(LlmOutputError),
    ):
        await structurizer.structurize(srt_path, tmp_path / "out")

    # Строго 3 HTTP-попытки на render (2 overload + 1 defective Lite), 4-я не отправлена!
    render_reqs = requests[2:]
    assert len(render_reqs) == 3
    assert all(r["model"] == "google/gemini-3.5-flash-lite" for r in render_reqs)

    summary = telemetry.summary_for("task-exhausted").by_stage["render"]
    assert summary.overload_errors == 2
    assert summary.quality_errors == 1
    assert summary.render_quality_escalations == 0
