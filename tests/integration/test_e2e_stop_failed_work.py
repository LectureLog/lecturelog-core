"""Сквозные e2e-тесты тикета 05: остановка работы упавшей или удалённой лекции.

Проверяют через публичный HTTP API (`httpx.ASGITransport`) с настоящими
`PipelineWorker`, `PipelineService`, `GeminiStructurizer`, `LlmClient`,
`AsyncOpenAI` + `AttemptTrackingTransport` + `MockTransport`:
- падение одного раздела, когда другие выполняются, ждут места и спят в backoff;
- 0 новых HTTP-отправок после терминального события даже после продвижения часов;
- сохранение принятого usage и пометка in-flight отменённых как indeterminate=True;
- отсутствие `Task exception was never retrieved` и дублирования терминального вебхука;
- успешное выполнение следующей лекции в том же воркере;
- внешняя отмена через `DELETE /api/v1/tasks/{task_id}` во время ожидания.
"""

from __future__ import annotations

import asyncio
import gc
import json
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.worker import PipelineWorker
from lecturelog.domain.enums import ErrorCode, TaskStatus
from lecturelog.domain.media_source import AudioSource
from lecturelog.domain.models import Task
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    build_openrouter_http_client,
    current_operation,
    current_task_id,
)
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from tests.support.fake_storage import FakeStorage

_FIVE_SECTION_SRT = (
    "1\n00:00:00,000 --> 00:00:10,000\nВведение в теорию вероятностей.\n\n"
    "2\n00:00:10,000 --> 00:00:20,000\nАксиомы Колмогорова и события.\n\n"
    "3\n00:00:20,000 --> 00:00:30,000\nУсловная вероятность и формула Байеса.\n\n"
    "4\n00:00:30,000 --> 00:00:40,000\nСлучайные величины и распределения.\n\n"
    "5\n00:00:40,000 --> 00:00:50,000\nМатематическое ожидание и дисперсия.\n"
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
    async def transcribe(self, audio_path, output_dir, on_progress=None, on_usage=None) -> Path:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        srt_path = out_dir / "transcript.srt"
        srt_path.write_text(_FIVE_SECTION_SRT, encoding="utf-8")
        if on_progress is not None:
            res = on_progress(100)
            if res is not None:
                await res
        if on_usage is not None:
            res = on_usage({"audio_seconds": 50, "provider": "groq", "model": "whisper-large-v3"})
            if res is not None:
                await res
        return srt_path


class _LocalAudioCutter:
    async def cut(self, source_path, sections, output_dir) -> list[Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fragments: list[Path] = []
        for idx, _section in enumerate(sections):
            frag = out / f"section_{idx}.mp3"
            frag.write_bytes(b"ID3-audio")
            fragments.append(frag)
        return fragments


class _RecordingWebhook:
    def __init__(self, on_notify: Any = None) -> None:
        self.events: list[dict[str, Any]] = []
        self._on_notify = on_notify

    async def notify(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        error: str | None = None,
        error_code: str | None = None,
    ) -> None:
        self.events.append(
            {
                "task_id": task_id,
                "status": status,
                "error": error,
                "error_code": error_code,
            }
        )
        if self._on_notify is not None:
            self._on_notify(task_id, status)


def _ok_response(
    content: str,
    *,
    model: str = "google/gemini-3.6-flash",
    prompt_tokens: int = 120,
    completion_tokens: int = 40,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-e2e",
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


def _make_prompts_dir(tmp_path: Path) -> Path:
    d = tmp_path / "prompts"
    d.mkdir()
    for name in (
        "split_topics_v1.md",
        "split_v1.md",
        "section_v1.md",
        "slide_match_topics_v1.md",
        "slide_match_v1.md",
    ):
        (d / name).write_text("prompt", encoding="utf-8")
    return d


@pytest.mark.asyncio
async def test_e2e_section_failure_stops_in_flight_queued_and_backoff_then_next_lecture_succeeds(
    tmp_path: Path,
) -> None:
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, object]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: unhandled.append(dict(ctx)))

    now = 0.0
    backoff_entered = asyncio.Event()
    in_flight_entered = asyncio.Event()
    backoff_gate = asyncio.Event()
    in_flight_gate = asyncio.Event()

    task1_id: str | None = None
    http_sends: list[tuple[str | None, str, str]] = []
    terminal_send_snapshot: dict[str, int] = {}

    async def fake_sleep(_seconds: float) -> None:
        backoff_entered.set()
        await backoff_gate.wait()

    topics_json = json.dumps([{"title": "Теория вероятностей", "start": "0:00", "end": "0:50"}])
    sections_json = json.dumps(
        [
            {
                "title": f"Раздел {i}",
                "start": f"0:{i * 10:02d}",
                "end": f"0:{(i + 1) * 10:02d}",
            }
            for i in range(5)
        ]
    )

    async def transport_handler(request: httpx.Request) -> httpx.Response:
        op = current_operation()
        tid = current_task_id()
        stage = op.stage if op is not None else "unknown"
        unit = op.work_unit if op is not None else "unknown"
        http_sends.append((tid, stage, unit))

        if stage == "split_topics":
            return _ok_response(topics_json, model="google/gemini-3.8-flash", prompt_tokens=100)
        if stage == "subsplit":
            return _ok_response(sections_json, prompt_tokens=80)

        assert stage == "render"
        # Для второй лекции все разделы завершаются успешно.
        if tid != task1_id:
            return _ok_response(f"Конспект {unit} для второй лекции.")

        # Для первой (падающей) лекции воспроизводим одновременно:
        # - section:0 -> принятый 200 с usage (не должен потеряться),
        # - section:1 -> 503 и уход в паузу перед повтором (backoff),
        # - section:2 -> in-flight HTTP-запрос (будет отменён -> indeterminate=True),
        # - section:3 -> фатальный 401 (роняет стадию после того, как 1 в backoff и 2 in-flight),
        # - section:4 -> ждёт места в очереди (никогда не стартует).
        if unit == "section:0":
            return _ok_response("Готовый раздел 0.", prompt_tokens=150, completion_tokens=45)
        if unit == "section:1":
            return httpx.Response(
                503,
                request=request,
                json={"error": {"message": "UNAVAILABLE"}},
            )
        if unit == "section:2":
            in_flight_entered.set()
            await in_flight_gate.wait()
            return _ok_response("Не должен быть принят")
        if unit == "section:3":
            await asyncio.wait_for(
                asyncio.gather(backoff_entered.wait(), in_flight_entered.wait()),
                timeout=5.0,
            )
            return httpx.Response(
                401,
                request=request,
                json={"error": {"message": "Invalid API key"}},
            )
        raise AssertionError(f"Ожидающая секция {unit} не должна была стартовать!")

    telemetry = RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        telemetry=telemetry,
        transport=httpx.MockTransport(transport_handler),
        timeout=30.0,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm_client = LlmClient(
        sdk_client,
        ModelCooldown(time_func=lambda: now, sleep_func=fake_sleep),
        clock=lambda: now,
        sleep=fake_sleep,
        telemetry=telemetry,
    )
    structurizer = GeminiStructurizer(
        gemini_client=llm_client,
        split_models=["google/gemini-3.8-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
        slide_match_legacy_pass1_models=["google/gemini-3.6-flash"],
        slide_match_legacy_pass2_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=2,
        concurrency_render=3,
        prompts_dir=_make_prompts_dir(tmp_path),
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
        document_alignment_mode="legacy",
    )

    repo = _InMemoryRepo()
    storage = FakeStorage()
    terminal_event = asyncio.Event()

    def _on_webhook(tid: str, status: TaskStatus) -> None:
        if tid == task1_id:
            terminal_send_snapshot[tid] = sum(1 for t, _, _ in http_sends if t == tid)
            terminal_event.set()

    webhook = _RecordingWebhook(on_notify=_on_webhook)
    service = PipelineService(
        repository=repo,
        transcriber=_FixedSrtTranscriber(),
        structurizer=structurizer,
        exporter=ObsidianExporter(),
        storage=storage,
        audio_cutter=_LocalAudioCutter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        telemetry=telemetry,
    )
    worker = PipelineWorker(service=service, concurrency=1)
    await worker.start()

    app = create_app()
    app.state.frames_provider_factory = None
    app.dependency_overrides[deps.get_repository] = lambda: repo
    app.dependency_overrides[deps.get_worker] = lambda: worker
    app.dependency_overrides[deps.get_storage] = lambda: storage
    app.dependency_overrides[deps.get_work_dir] = lambda: tmp_path / "work"

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as api:
            # 1) Отправляем первую (падающую) лекцию через публичный API.
            resp1 = await api.post(
                "/api/v1/tasks",
                files={"audio": ("lecture1.mp3", b"fake-mp3-1", "audio/mpeg")},
            )
            assert resp1.status_code == 200
            task1_id = resp1.json()["task_id"]

            await asyncio.wait_for(terminal_event.wait(), timeout=5.0)

            # Продвигаем часы и открываем все гейты: после терминального события
            # должно быть ровно 0 новых HTTP-отправок для task1.
            now += 3600.0
            backoff_gate.set()
            in_flight_gate.set()
            for _ in range(5):
                await asyncio.sleep(0)
            gc.collect()
            await asyncio.sleep(0)

            task1_sends = [u for t, _, u in http_sends if t == task1_id]
            assert len(task1_sends) == terminal_send_snapshot[task1_id]
            assert "section:4" not in task1_sends

            # Проверяем статус, сохранённый usage и единственность вебхука.
            st1 = await api.get(f"/api/v1/tasks/{task1_id}")
            assert st1.status_code == 200
            body1 = st1.json()
            assert body1["error"] is not None
            assert body1["error_code"] == ErrorCode.INTERNAL.value
            assert body1["result_path"] is None
            assert body1["usage"] is not None
            # split_topics (100) + subsplit (80) + section:0 (150) = 330 prompt tokens минимум.
            assert body1["usage"]["total"]["gemini_prompt"] >= 330
            assert body1["usage"]["total"]["gemini_output"] >= 45
            stored1 = await repo.get(task1_id)
            assert stored1 is not None and stored1.status == TaskStatus.FAILED

            task1_webhooks = [e for e in webhook.events if e["task_id"] == task1_id]
            assert len(task1_webhooks) == 1
            assert task1_webhooks[0]["status"] == TaskStatus.FAILED

            # Отменённый in-flight запрос (section:2) помечен как indeterminate=True.
            task1_events = list(telemetry.events_for(task1_id))
            in_flight_attempts = [
                e
                for e in task1_events
                if e.event_type == "router_http_attempt" and e.work_unit == "section:2"
            ]
            assert len(in_flight_attempts) == 1
            assert in_flight_attempts[0].indeterminate is True

            assert unhandled == []

            # 2) Отправляем вторую лекцию в тот же воркер — она должна успешно завершиться.
            resp2 = await api.post(
                "/api/v1/tasks",
                files={"audio": ("lecture2.mp3", b"fake-mp3-2", "audio/mpeg")},
            )
            assert resp2.status_code == 200
            task2_id = resp2.json()["task_id"]

            for _ in range(100):
                st2 = (await api.get(f"/api/v1/tasks/{task2_id}")).json()
                if st2["result_path"] is not None or st2["error"] is not None:
                    break
                await asyncio.sleep(0.02)

            assert st2["error"] is None
            assert st2["result_path"] is not None
            assert st2["progress_pct"] == 100
            stored2 = await repo.get(task2_id)
            assert stored2 is not None and stored2.status == TaskStatus.DONE
            # После завершения второй лекции новых отправок от первой всё так же 0.
            assert (
                sum(1 for t, _, _ in http_sends if t == task1_id)
                == terminal_send_snapshot[task1_id]
            )
            assert unhandled == []
    finally:
        await worker.stop()
        await http_client.aclose()
        loop.set_exception_handler(prev_handler)


@pytest.mark.asyncio
async def test_e2e_delete_during_wait_cancels_drains_and_allows_next_lecture(
    tmp_path: Path,
) -> None:
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, object]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: unhandled.append(dict(ctx)))

    now = 0.0
    backoff_entered = asyncio.Event()
    in_flight_entered = asyncio.Event()
    backoff_gate = asyncio.Event()
    in_flight_gate = asyncio.Event()

    task1_id: str | None = None
    http_sends: list[tuple[str | None, str, str]] = []

    async def fake_sleep(_seconds: float) -> None:
        backoff_entered.set()
        await backoff_gate.wait()

    topics_json = json.dumps([{"title": "Т", "start": "0:00", "end": "0:50"}])
    sections_json = json.dumps(
        [
            {"title": f"Р{i}", "start": f"0:{i * 10:02d}", "end": f"0:{(i + 1) * 10:02d}"}
            for i in range(4)
        ]
    )

    async def transport_handler(request: httpx.Request) -> httpx.Response:
        op = current_operation()
        tid = current_task_id()
        stage = op.stage if op is not None else "unknown"
        unit = op.work_unit if op is not None else "unknown"
        http_sends.append((tid, stage, unit))

        if stage == "split_topics":
            return _ok_response(topics_json, model="google/gemini-3.8-flash")
        if stage == "subsplit":
            return _ok_response(sections_json)
        if tid != task1_id:
            return _ok_response(f"OK {unit}")

        if unit == "section:0":
            return httpx.Response(503, request=request, json={"error": {"message": "UNAVAILABLE"}})
        if unit == "section:1":
            in_flight_entered.set()
            await in_flight_gate.wait()
            return _ok_response("unreachable")
        raise AssertionError(f"Ожидающая секция {unit} не должна была стартовать")

    telemetry = RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        telemetry=telemetry,
        transport=httpx.MockTransport(transport_handler),
        timeout=30.0,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm_client = LlmClient(
        sdk_client,
        ModelCooldown(time_func=lambda: now, sleep_func=fake_sleep),
        clock=lambda: now,
        sleep=fake_sleep,
        telemetry=telemetry,
    )
    structurizer = GeminiStructurizer(
        gemini_client=llm_client,
        split_models=["google/gemini-3.8-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
        slide_match_legacy_pass1_models=["google/gemini-3.6-flash"],
        slide_match_legacy_pass2_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=2,
        concurrency_render=2,
        prompts_dir=_make_prompts_dir(tmp_path),
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
        document_alignment_mode="legacy",
    )

    repo = _InMemoryRepo()
    storage = FakeStorage()
    webhook = _RecordingWebhook()
    service = PipelineService(
        repository=repo,
        transcriber=_FixedSrtTranscriber(),
        structurizer=structurizer,
        exporter=ObsidianExporter(),
        storage=storage,
        audio_cutter=_LocalAudioCutter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        telemetry=telemetry,
    )
    worker = PipelineWorker(service=service, concurrency=1)
    await worker.start()

    app = create_app()
    app.state.frames_provider_factory = None
    app.dependency_overrides[deps.get_repository] = lambda: repo
    app.dependency_overrides[deps.get_worker] = lambda: worker
    app.dependency_overrides[deps.get_storage] = lambda: storage
    app.dependency_overrides[deps.get_work_dir] = lambda: tmp_path / "work"

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as api:
            resp1 = await api.post(
                "/api/v1/tasks",
                files={"audio": ("lecture1.mp3", b"fake-mp3-1", "audio/mpeg")},
            )
            assert resp1.status_code == 200
            task1_id = resp1.json()["task_id"]

            await asyncio.wait_for(
                asyncio.gather(backoff_entered.wait(), in_flight_entered.wait()),
                timeout=5.0,
            )

            del_resp = await api.delete(f"/api/v1/tasks/{task1_id}")
            assert del_resp.status_code == 204
            sends_at_delete = sum(1 for t, _, _ in http_sends if t == task1_id)

            # Продвигаем часы и разблокируем гейты — 0 новых отправок и задача не воскресает.
            now += 3600.0
            backoff_gate.set()
            in_flight_gate.set()
            for _ in range(5):
                await asyncio.sleep(0)
            gc.collect()
            await asyncio.sleep(0)

            assert sum(1 for t, _, _ in http_sends if t == task1_id) == sends_at_delete
            assert await repo.get(task1_id) is None
            assert [e for e in webhook.events if e["task_id"] == task1_id] == []
            assert unhandled == []

            # Следующая лекция в том же воркере успешно завершается.
            resp2 = await api.post(
                "/api/v1/tasks",
                files={"audio": ("lecture2.mp3", b"fake-mp3-2", "audio/mpeg")},
            )
            assert resp2.status_code == 200
            task2_id = resp2.json()["task_id"]

            for _ in range(100):
                st2 = (await api.get(f"/api/v1/tasks/{task2_id}")).json()
                if st2["result_path"] is not None or st2["error"] is not None:
                    break
                await asyncio.sleep(0.02)

            assert st2["error"] is None
            assert st2["result_path"] is not None
            stored2 = await repo.get(task2_id)
            assert stored2 is not None and stored2.status == TaskStatus.DONE
            assert unhandled == []
    finally:
        await worker.stop()
        await http_client.aclose()
        loop.set_exception_handler(prev_handler)


@pytest.mark.asyncio
async def test_pipeline_service_unwraps_exception_group_and_single_terminal_webhook(
    tmp_path: Path,
) -> None:
    repo = _InMemoryRepo()
    webhook = _RecordingWebhook()

    class _ExplodingStructurizer:
        async def structurize(self, **_kwargs: Any) -> Any:
            raise BaseExceptionGroup(
                "stage",
                [
                    asyncio.CancelledError(),
                    RuntimeError("Error code: 429 - RESOURCE_EXHAUSTED"),
                    ValueError("secondary"),
                ],
            )

    service = PipelineService(
        repository=repo,
        transcriber=_FixedSrtTranscriber(),
        structurizer=_ExplodingStructurizer(),
        exporter=ObsidianExporter(),
        audio_cutter=_LocalAudioCutter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
    )
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"mp3")
    task = Task(task_id="a" * 32, source_kind="audio")
    await repo.create(task)

    with pytest.raises(RuntimeError, match="429"):
        await service.run(
            task=task,
            source=AudioSource(path=audio),
            slide_provider=None,
            work_dir=tmp_path / "work",
        )

    assert task.status == TaskStatus.FAILED
    assert task.error_code == ErrorCode.RATE_LIMIT
    assert task.error is not None and "RESOURCE_EXHAUSTED" in task.error
    assert len(webhook.events) == 1
    assert webhook.events[0]["status"] == TaskStatus.FAILED
    assert webhook.events[0]["error_code"] == ErrorCode.RATE_LIMIT.value
