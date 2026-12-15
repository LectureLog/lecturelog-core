"""Сквозные CI-тесты: API → воркер → пайплайн → структуризатор → SDK → MockTransport → экспорт."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path

import httpx
import openai
import pytest

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.worker import PipelineWorker
from lecturelog.domain.enums import ErrorCode, TaskStatus
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    build_openrouter_http_client,
)
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from tests.support.fake_storage import FakeStorage

_SHORT_SRT = (
    "1\n00:00:00,000 --> 00:00:05,000\n"
    "Сегодня разберём теорему Байеса и условную вероятность.\n\n"
    "2\n00:00:05,000 --> 00:00:10,000\n"
    "Априорная вероятность обновляется после наблюдения данных.\n"
)


class _InMemoryRepo:
    def __init__(self) -> None:
        self.tasks: dict[str, object] = {}

    async def create(self, task) -> None:
        self.tasks[task.task_id] = task

    async def get(self, task_id: str):
        return self.tasks.get(task_id)

    async def update(self, task) -> None:
        self.tasks[task_id := task.task_id] = task
        _ = task_id

    async def mark_stale_as_interrupted(self) -> int:
        return 0

    async def delete(self, task_id: str) -> None:
        self.tasks.pop(task_id, None)


class _FixedSrtTranscriber:
    def __init__(self, srt_text: str = _SHORT_SRT) -> None:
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
            res = on_usage({"audio_seconds": 10, "provider": "groq", "model": "whisper-large-v3"})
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
            frag.write_bytes(b"ID3-short-audio-fragment")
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


def _rate_limit_429_response() -> httpx.Response:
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
        json={
            "error": {
                "message": "SENSITIVE_RAW_UPSTREAM_BODY_429",
                "metadata": {"raw": raw},
            }
        },
    )


def _build_e2e_app(
    tmp_path: Path,
    handler,
    *,
    sdk_max_retries: int = 0,
    concurrency: int = 1,
    split_models: list[str] | None = None,
    render_models: list[str] | None = None,
):
    repo = _InMemoryRepo()
    storage = FakeStorage(public=False)
    telemetry = RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=telemetry,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-ci-fake-secret-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=sdk_max_retries,
    )
    llm = LlmClient(sdk_client, ModelCooldown(), telemetry=telemetry)
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=split_models or ["google/gemini-3.5-flash", "google/gemini-3.6-flash"],
        subsplit_models=split_models or ["google/gemini-3.5-flash", "google/gemini-3.6-flash"],
        render_models=render_models or ["google/gemini-3.5-flash", "google/gemini-3.6-flash"],
        concurrency_subsplit=2,
        concurrency_render=2,
        prompts_dir=Path("prompts"),
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
        document_alignment_mode="legacy",
    )
    service = PipelineService(
        repository=repo,
        transcriber=_FixedSrtTranscriber(),
        structurizer=structurizer,
        audio_cutter=_LocalAudioCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        storage=storage,
        telemetry=telemetry,
    )
    worker = PipelineWorker(service=service, concurrency=concurrency)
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
    return app, worker, repo, storage, telemetry, sdk_client


async def _wait_terminal(client: httpx.AsyncClient, task_id: str, repo: _InMemoryRepo) -> dict:
    for _ in range(200):
        task = await repo.get(task_id)
        if task is not None and task.status in (TaskStatus.DONE, TaskStatus.FAILED):
            resp = await client.get(f"/api/v1/tasks/{task_id}")
            assert resp.status_code == 200
            return resp.json()
        await asyncio.sleep(0.01)
    raise TimeoutError(f"Task {task_id} did not reach terminal state")


@pytest.mark.asyncio
async def test_e2e_api_to_openrouter_happy_path(tmp_path):
    wire_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        wire_calls.append(model)
        if len(wire_calls) == 1:
            return _chat_completion_response(
                json.dumps(
                    [{"title": "Теорема Байеса", "start": "00:00:00,000", "end": "00:00:10,000"}],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=100,
                completion_tokens=25,
            )
        if len(wire_calls) == 2:
            return _chat_completion_response(
                json.dumps(
                    [
                        {
                            "title": "Условная вероятность",
                            "start": "00:00:00,000",
                            "end": "00:00:10,000",
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=110,
                completion_tokens=30,
            )
        return _chat_completion_response(
            "Априорная вероятность обновляется после наблюдения данных.",
            model=model,
            prompt_tokens=150,
            completion_tokens=50,
        )

    app, worker, repo, _storage, telemetry, sdk_client = _build_e2e_app(tmp_path, handler)
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            create_resp = await api.post(
                "/api/v1/tasks",
                files={"audio": ("short.mp3", b"fake-mp3-bytes", "audio/mpeg")},
            )
            assert create_resp.status_code == 200
            task_id = create_resp.json()["task_id"]

            status_body = await _wait_terminal(api, task_id, repo)
            assert status_body["stage"] == "export"
            assert status_body["progress_pct"] == 100
            assert status_body["error"] is None
            assert status_body["error_code"] is None
            assert status_body["result_path"] is not None
            assert status_body["result_path"].startswith(f"results/{task_id}/attempts/")
            assert status_body["usage"]["structurize"]["by_model"]["google/gemini-3.5-flash"] == {
                "prompt": 360,
                "output": 105,
                "calls": 3,
            }
            assert status_body["usage"]["total"] == {
                "audio_seconds": 10,
                "gemini_prompt": 360,
                "gemini_output": 105,
                "source": "audio",
                "slides_origin": "none",
            }

            result_resp = await api.get(f"/api/v1/tasks/{task_id}/result")
            assert result_resp.status_code == 200
            with zipfile.ZipFile(io.BytesIO(result_resp.content)) as zf:
                names = set(zf.namelist())
                assert "output/structure.json" in names
                assert "output/transcript.srt" in names
                md_files = [n for n in names if n.endswith(".md")]
                assert md_files
                md_text = "\n".join(zf.read(n).decode("utf-8") for n in md_files)
                assert "Априорная вероятность обновляется" in md_text
    finally:
        await worker.stop()
        await sdk_client.close()

    summary = telemetry.summary_for(task_id)
    assert len(wire_calls) == 3
    assert summary.logical_operations == 3
    assert summary.router_http_attempts == 3
    assert summary.responses_with_usage == 3
    assert summary.accepted_results == 3
    assert set(summary.by_stage) == {"split_topics", "subsplit", "render"}


@pytest.mark.asyncio
@pytest.mark.parametrize("sdk_max_retries", [0, 2])
async def test_e2e_reproduces_429_then_success_and_counts_all_http_sends(
    tmp_path, sdk_max_retries: int
):
    wire_calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_calls.append(body)
        model = body["model"]
        call_no = len(wire_calls)
        if call_no == 1:
            return _rate_limit_429_response()
        if call_no == 2:
            return _chat_completion_response(
                json.dumps(
                    [{"title": "Теорема Байеса", "start": "00:00:00,000", "end": "00:00:10,000"}],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=100,
                completion_tokens=20,
            )
        if call_no == 3:
            return _chat_completion_response(
                json.dumps(
                    [
                        {
                            "title": "Условная вероятность",
                            "start": "00:00:00,000",
                            "end": "00:00:10,000",
                        }
                    ],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=90,
                completion_tokens=25,
            )
        return _chat_completion_response(
            "Конспект после 429.",
            model=model,
            prompt_tokens=120,
            completion_tokens=40,
        )

    app, worker, repo, _storage, telemetry, sdk_client = _build_e2e_app(
        tmp_path, handler, sdk_max_retries=sdk_max_retries
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={"audio": ("short.mp3", b"mp3", "audio/mpeg")},
            )
            task_id = r.json()["task_id"]
            status_body = await _wait_terminal(api, task_id, repo)
            assert status_body["error"] is None
            assert status_body["result_path"] is not None
            assert status_body["result_path"].startswith(f"results/{task_id}/attempts/")
    finally:
        await worker.stop()
        await sdk_client.close()

    summary = telemetry.summary_for(task_id)
    assert len(wire_calls) == 4
    assert summary.router_http_attempts == 4
    assert summary.logical_operations == 3
    assert summary.responses_with_usage == 3
    assert summary.accepted_results == 3
    split_http = [
        e
        for e in telemetry.events_for(task_id)
        if e.stage == "split_topics" and e.event_type == "router_http_attempt"
    ]
    assert [e.http_status for e in split_http] == [429, 200]
    assert split_http[1].route_change_reason == (
        "rate_limit_429" if sdk_max_retries == 0 else "sdk_retry"
    )


@pytest.mark.asyncio
async def test_e2e_partial_usage_persisted_on_render_failure(tmp_path):
    call_no = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_no
        call_no += 1
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        if call_no == 1:
            return _chat_completion_response(
                json.dumps(
                    [{"title": "Тема 1", "start": "00:00:00,000", "end": "00:00:10,000"}],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=100,
                completion_tokens=20,
            )
        if call_no == 2:
            return _chat_completion_response(
                json.dumps(
                    [{"title": "Раздел 1", "start": "00:00:00,000", "end": "00:00:10,000"}],
                    ensure_ascii=False,
                ),
                model=model,
                prompt_tokens=80,
                completion_tokens=15,
            )
        # Render исчерпывает единый бюджет обязательной операции (3 попытки 429)
        return _rate_limit_429_response()

    app, worker, repo, _storage, telemetry, sdk_client = _build_e2e_app(
        tmp_path, handler, sdk_max_retries=0
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r = await api.post(
                "/api/v1/tasks",
                files={"audio": ("short.mp3", b"mp3", "audio/mpeg")},
            )
            task_id = r.json()["task_id"]
            status_body = await _wait_terminal(api, task_id, repo)
            assert status_body["error"] is not None
            assert status_body["error_code"] == ErrorCode.RATE_LIMIT.value
            assert status_body["result_path"] is None
            # Частичный расход split_topics + subsplit сохранён на FAILED
            assert status_body["usage"]["total"]["gemini_prompt"] == 180
            assert status_body["usage"]["total"]["gemini_output"] == 35
            assert (
                status_body["usage"]["structurize"]["by_model"]["google/gemini-3.5-flash"]["calls"]
                == 2
            )
    finally:
        await worker.stop()
        await sdk_client.close()

    summary = telemetry.summary_for(task_id)
    assert summary.responses_with_usage == 2
    assert summary.accepted_results == 2
    assert summary.router_http_attempts == call_no
    assert summary.by_stage["render"].router_http_attempts == 3
    assert summary.by_stage["render"].responses_with_usage == 0


@pytest.mark.asyncio
async def test_e2e_two_parallel_lectures_do_not_mix_events_or_leak_secrets(tmp_path):
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.01)
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt_text = str(body["messages"][0]["content"])
        if (
            "split_topics" in prompt_text
            or "крупные темы" in prompt_text.lower()
            or "на темы" in prompt_text.lower()
        ):
            return _chat_completion_response(
                json.dumps(
                    [{"title": "Тема", "start": "00:00:00,000", "end": "00:00:10,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        if (
            "подтем" in prompt_text.lower()
            or "3-5" in prompt_text.lower()
            or "3–5" in prompt_text.lower()
        ):
            return _chat_completion_response(
                json.dumps(
                    [{"title": "Раздел", "start": "00:00:00,000", "end": "00:00:10,000"}],
                    ensure_ascii=False,
                ),
                model=model,
            )
        return _chat_completion_response("Готовый текст раздела.", model=model)

    app, worker, repo, _storage, telemetry, sdk_client = _build_e2e_app(
        tmp_path, handler, concurrency=2
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r1, r2 = await asyncio.gather(
                api.post("/api/v1/tasks", files={"audio": ("a1.mp3", b"1", "audio/mpeg")}),
                api.post("/api/v1/tasks", files={"audio": ("a2.mp3", b"2", "audio/mpeg")}),
            )
            t1, t2 = r1.json()["task_id"], r2.json()["task_id"]
            assert t1 != t2
            s1, s2 = await asyncio.gather(
                _wait_terminal(api, t1, repo),
                _wait_terminal(api, t2, repo),
            )
            assert s1["error"] is None and s2["error"] is None
    finally:
        await worker.stop()
        await sdk_client.close()

    ev1 = telemetry.events_for(t1)
    ev2 = telemetry.events_for(t2)
    assert ev1 and ev2
    assert {e.task_id for e in ev1} == {t1}
    assert {e.task_id for e in ev2} == {t2}
    assert telemetry.summary_for(t1).router_http_attempts == 3
    assert telemetry.summary_for(t2).router_http_attempts == 3

    all_serialized = json.dumps([e.to_dict() for e in telemetry.all_events()], ensure_ascii=False)
    for secret in ("sk-or-ci-fake-secret-key", "теорему Байеса", "Готовый текст раздела"):
        assert secret not in all_serialized

    metrics_serialized = json.dumps(telemetry.metrics_snapshot().to_dict(), ensure_ascii=False)
    assert t1 not in metrics_serialized
    assert t2 not in metrics_serialized
    assert "task_id" not in metrics_serialized
