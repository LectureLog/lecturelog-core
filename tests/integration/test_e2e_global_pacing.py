"""Сквозные API-тесты (тикет 08): общий темп запросов, параллелизм, видеорежим, отмена и формат."""

from __future__ import annotations

import asyncio
import io
import json
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import httpx
import openai
import pytest

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.worker import PipelineWorker
from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.domain.enums import TaskStatus
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.frames.provider import VideoFrameProvider
from lecturelog.infrastructure.frames.types import FramesTuning
from lecturelog.infrastructure.llm import llm_client as llm_client_mod
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.quota_pacer import GlobalQuotaPacer
from lecturelog.infrastructure.llm.quota_store import InMemoryQuotaStore
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    build_openrouter_http_client,
)
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from tests.support.fake_storage import FakeStorage
from tests.support.synthetic_video import slides_frames, speaker_frames, write_video

_SRT_TEXT = (
    "1\n00:00:00,000 --> 00:00:20,000\n"
    "Сегодня разберём графы и поиск в ширину.\n\n"
    "2\n00:00:20,000 --> 00:00:40,000\n"
    "Рассмотрим очередь и сложность алгоритма.\n\n"
    "3\n00:00:40,000 --> 00:01:00,000\n"
    "Перейдём к алгоритму Дейкстры и примерам.\n"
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


class _FixedTranscriber:
    async def transcribe(self, audio_path, output_dir, on_progress=None, on_usage=None) -> Path:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        srt_path = out_dir / "transcript.srt"
        srt_path.write_text(_SRT_TEXT, encoding="utf-8")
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


def _chat_response(content: str, *, model: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-global-pacing",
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
                "prompt_tokens": 80,
                "completion_tokens": 25,
                "total_tokens": 105,
                "is_byok": True,
            },
        },
    )


def _http_503() -> httpx.Response:
    return httpx.Response(
        503,
        json={"error": {"code": 503, "message": "Service temporarily overloaded"}},
    )


def _build_paced_app(
    tmp_path: Path,
    transport: httpx.AsyncBaseTransport,
    *,
    policy: QuotaPacingPolicy,
    enable_video: bool = True,
    concurrency_render: int = 4,
    worker_concurrency: int = 2,
    split_models: list[str] | None = None,
    subsplit_models: list[str] | None = None,
    render_models: list[str] | None = None,
    vlm_models: list[str] | None = None,
    clock=None,
    wall_clock=None,
    sleep=None,
):
    repo = _InMemoryRepo()
    storage = FakeStorage(public=False)
    telemetry = RouterTelemetryRegistry()
    cd = ModelCooldown(time_func=wall_clock, sleep_func=sleep)
    store = InMemoryQuotaStore()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cd,
        telemetry=telemetry,
        permit_ttl_s=30.0,
        heartbeat_interval_s=None,
        poll_interval_s=0.01,
        clock=clock,
        wall_clock=wall_clock,
        sleep=sleep,
    )
    http_client = build_openrouter_http_client(
        transport=transport,
        telemetry=telemetry,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-ci-pacing-secret",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm = LlmClient(
        sdk_client,
        cd,
        telemetry=telemetry,
        pacer=pacer,
        clock=clock,
        sleep=sleep,
        jitter=lambda: 0.0,
    )
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=split_models or ["google/gemini-3.8-flash"],
        subsplit_models=subsplit_models or ["google/gemini-3.6-flash"],
        render_models=render_models or ["google/gemini-3.6-flash"],
        concurrency_subsplit=2,
        concurrency_render=concurrency_render,
        prompts_dir=Path("prompts"),
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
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
        transcriber=_FixedTranscriber(),
        structurizer=structurizer,
        audio_cutter=_LocalCutter(".mp3"),
        video_cutter=_LocalCutter(".mp4") if enable_video else None,
        ingestor=_LocalVideoIngestor() if enable_video else None,
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        storage=storage,
        telemetry=telemetry,
    )
    worker = PipelineWorker(service=service, concurrency=worker_concurrency)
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
    app.state.llm_pacer = pacer
    app.state.llm_telemetry = telemetry
    app.state.prompts_dir = Path("prompts")
    app.state.frames_provider_factory = frames_factory
    return app, worker, repo, telemetry, pacer, store, sdk_client


async def _wait_terminal(client: httpx.AsyncClient, task_id: str, repo: _InMemoryRepo) -> dict:
    for _ in range(600):
        task = await repo.get(task_id)
        if task is not None and task.status in (TaskStatus.DONE, TaskStatus.FAILED):
            resp = await client.get(f"/api/v1/tasks/{task_id}")
            assert resp.status_code == 200
            return resp.json()
        await asyncio.sleep(0.01)
    raise TimeoutError(f"Task {task_id} did not reach terminal state")


def _extract_prompt_text(body: dict) -> str:
    msg = body["messages"][0]["content"]
    if isinstance(msg, str):
        return msg
    return " ".join(part.get("text", "") for part in msg if part.get("type") == "text")


def _make_deterministic_llm_reply(body: dict) -> httpx.Response:
    model = body["model"]
    prompt = _extract_prompt_text(body)
    resp_fmt = body.get("response_format") or {}
    schema_name = (resp_fmt.get("json_schema") or {}).get("name", "")
    # Классификация и QC кадров видеорежима.
    if model == "google/gemini-3.5-flash-lite":
        if "segment" in prompt.lower() or "mode" in prompt.lower() or "classify" in schema_name:
            return _chat_response(
                json.dumps(
                    {
                        "segments": [
                            {"index": 0, "kind": "speaker"},
                            {"index": 1, "kind": "slides"},
                        ]
                    }
                ),
                model=model,
            )
        return _chat_response(
            json.dumps({"items": [{"index": 0, "keep": True, "caption": "Графы и слайд"}]}),
            model=model,
        )
    # Стадия split (темы).
    if model == "google/gemini-3.8-flash":
        return _chat_response(
            json.dumps(
                [{"title": "Алгоритмы на графах", "start": "00:00:00,000", "end": "00:01:00,000"}],
                ensure_ascii=False,
            ),
            model=model,
        )
    # Стадия subsplit (разделы) vs render (markdown).
    if resp_fmt.get("type") in ("json_object", "json_schema") or "JSON-массив" in prompt:
        return _chat_response(
            json.dumps(
                [
                    {"title": "Поиск в ширину", "start": "00:00:00,000", "end": "00:00:20,000"},
                    {
                        "title": "Очередь и сложность",
                        "start": "00:00:20,000",
                        "end": "00:00:40,000",
                    },
                    {"title": "Алгоритм Дейкстры", "start": "00:00:40,000", "end": "00:01:00,000"},
                ],
                ensure_ascii=False,
            ),
            model=model,
        )
    return _chat_response("Подробный конспект раздела по алгоритмам на графах.", model=model)


@pytest.mark.asyncio
async def test_e2e_two_competing_lectures_audio_and_video_obey_rpm_and_concurrency(
    tmp_path, monkeypatch
):
    """Две конкурирующие лекции (аудио + видео) с повтором идут через настоящий SDK:
    старты всех стадий укладываются в 80% скользящее окно RPM и лимит параллелизма
    (2 глобально / 1 дефицитная), обе лекции завершаются без голодания."""
    monkeypatch.setattr(llm_client_mod, "_NETWORK_BACKOFF_S", 0.02)

    policy = QuotaPacingPolicy(
        rpm_utilization=0.8,
        global_max_inflight=2,
        scarce_max_inflight=1,
        limits={
            # 80% от 1500 = 1200 RPM -> шаг 0.05 с
            QuotaScope("default", "gemini-3.6-flash"): QuotaGroupLimit(rpm=1500.0),
            # 80% от 1000 = 800 RPM -> шаг 0.075 с, дефицитная (max_inflight=1)
            QuotaScope("default", "gemini-3.8-flash"): QuotaGroupLimit(rpm=1000.0, scarce=True),
            # 80% от 1500 = 1200 RPM -> шаг 0.05 с (VLM видеорежима)
            QuotaScope("default", "gemini-3.5-flash-lite"): QuotaGroupLimit(rpm=1500.0),
        },
    )

    class _ObservingTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.active_global = 0
            self.max_active_global = 0
            self.active_by_scope: dict[str, int] = defaultdict(int)
            self.max_active_by_scope: dict[str, int] = defaultdict(int)
            self.starts_by_scope: dict[str, list[float]] = defaultdict(list)
            self.injected_503 = False

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            model = body["model"]
            scope_key = policy.resolve_scope(model).key
            started = time.monotonic()

            self.active_global += 1
            self.max_active_global = max(self.max_active_global, self.active_global)
            self.active_by_scope[scope_key] += 1
            self.max_active_by_scope[scope_key] = max(
                self.max_active_by_scope[scope_key], self.active_by_scope[scope_key]
            )
            self.starts_by_scope[scope_key].append(started)
            try:
                await asyncio.sleep(0.03)
                if model == "google/gemini-3.6-flash" and not self.injected_503:
                    self.injected_503 = True
                    return _http_503()
                return _make_deterministic_llm_reply(body)
            finally:
                self.active_global -= 1
                self.active_by_scope[scope_key] -= 1

    video_path = write_video(
        speaker_frames(total_secs=20, seed=7) + slides_frames(n_slides=2, secs_per_slide=20),
        tmp_path / "video_lecture.mp4",
        fps=1,
    )
    transport = _ObservingTransport()
    app, worker, repo, telemetry, pacer, store, sdk_client = _build_paced_app(
        tmp_path / "work",
        transport,
        policy=policy,
        enable_video=True,
        concurrency_render=4,
        worker_concurrency=2,
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r_audio = await api.post(
                "/api/v1/tasks",
                files={"audio": ("lecture.mp3", b"ID3-audio-payload", "audio/mpeg")},
            )
            r_video = await api.post(
                "/api/v1/tasks",
                files={"video": ("lecture.mp4", video_path.read_bytes(), "video/mp4")},
            )
            assert r_audio.status_code == 200
            assert r_video.status_code == 200
            tid_audio = r_audio.json()["task_id"]
            tid_video = r_video.json()["task_id"]

            st_audio, st_video = await asyncio.gather(
                _wait_terminal(api, tid_audio, repo),
                _wait_terminal(api, tid_video, repo),
            )
            assert st_audio["error"] is None and st_audio["result_path"].startswith(
                f"results/{tid_audio}/attempts/"
            )
            assert st_video["error"] is None and st_video["result_path"].startswith(
                f"results/{tid_video}/attempts/"
            )
    finally:
        await worker.stop()
        await pacer.aclose()
        await sdk_client.close()

    # 1) Лимиты параллелизма: <= 2 глобально, <= 1 для дефицитной 3.8-flash.
    assert transport.max_active_global <= 2
    assert transport.max_active_by_scope["default::gemini-3.8-flash"] <= 1
    assert transport.injected_503 is True

    # 2) Скользящее 60-секундное окно 80% RPM и равномерный шаг (включая ретраи).
    for scope_key, starts in transport.starts_by_scope.items():
        proj, model_grp = scope_key.split("::", 1)
        sc = QuotaScope(proj, model_grp)
        spacing = policy.min_spacing_seconds(sc)
        window_max = policy.window_max_requests(sc)
        assert spacing is not None and window_max is not None
        starts_sorted = sorted(starts)
        for prev, curr in zip(starts_sorted, starts_sorted[1:], strict=False):
            assert curr - prev >= spacing - 0.012, (scope_key, curr - prev, spacing)
        for i, t0 in enumerate(starts_sorted):
            in_win = sum(1 for t in starts_sorted[i:] if t - t0 < 60.0)
            assert in_win <= window_max

    # 3) Обе лекции продвинулись и получили результаты; повтор засчитан в попытках.
    sum_audio = telemetry.summary_for(tid_audio)
    sum_video = telemetry.summary_for(tid_video)
    assert sum_audio.router_http_attempts >= 5
    assert sum_video.router_http_attempts >= 5
    assert (sum_audio.router_http_attempts + sum_video.router_http_attempts) > (
        sum_audio.accepted_results + sum_video.accepted_results
    )

    # 4) Диагностика диспетчера и телеметрии: видны wait_ms, queue_depth, active_inflight;
    #    после завершения активных разрешений не остаётся, task_id не утекает в метрики.
    snap = pacer.diagnostics_snapshot()
    assert snap.wait_ms > 0
    assert snap.max_queue_depth >= 1
    assert 1 <= snap.max_active_inflight <= 2
    assert snap.active_inflight == 0
    assert (await store.active_counts()).global_inflight == 0

    metrics_str = json.dumps(telemetry.metrics_snapshot().to_dict(), ensure_ascii=False)
    assert "quota_pacing_wait_ms_total" in metrics_str
    assert "quota_pacing_queue_depth_max" in metrics_str
    assert "quota_pacing_active_inflight_max" in metrics_str
    assert tid_audio not in metrics_str
    assert tid_video not in metrics_str


@pytest.mark.asyncio
async def test_e2e_cancel_waiting_lecture_spends_zero_attempts(tmp_path):
    """Отмена ожидающей в очереди диспетчера задачи (DELETE /api/v1/tasks/{id})
    не расходует ни одной HTTP-попытки и не оставляет висящих разрешений."""
    policy = QuotaPacingPolicy(
        global_max_inflight=1,
        limits={
            QuotaScope("default", "gemini-3.8-flash"): QuotaGroupLimit(rpm=6000.0, scarce=True),
            QuotaScope("default", "gemini-3.6-flash"): QuotaGroupLimit(rpm=6000.0),
        },
    )
    first_entered = asyncio.Event()
    release_first = asyncio.Event()

    class _GatedTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.gated_once = False

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if not self.gated_once:
                self.gated_once = True
                first_entered.set()
                await release_first.wait()
            return _make_deterministic_llm_reply(body)

    app, worker, repo, telemetry, pacer, store, sdk_client = _build_paced_app(
        tmp_path / "work",
        _GatedTransport(),
        policy=policy,
        enable_video=False,
        concurrency_render=2,
        worker_concurrency=2,
    )
    await worker.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as api:
            r1 = await api.post(
                "/api/v1/tasks",
                files={"audio": ("first.mp3", b"ID3-first", "audio/mpeg")},
            )
            assert r1.status_code == 200
            tid1 = r1.json()["task_id"]
            await asyncio.wait_for(first_entered.wait(), timeout=2.0)

            r2 = await api.post(
                "/api/v1/tasks",
                files={"audio": ("second.mp3", b"ID3-second", "audio/mpeg")},
            )
            assert r2.status_code == 200
            tid2 = r2.json()["task_id"]

            # Ждём, пока вторая задача встанет в очередь диспетчера.
            for _ in range(200):
                if pacer.diagnostics_snapshot().queue_depth >= 1:
                    break
                await asyncio.sleep(0.01)
            assert pacer.diagnostics_snapshot().queue_depth >= 1

            del_resp = await api.delete(f"/api/v1/tasks/{tid2}")
            assert del_resp.status_code in (200, 204)

            release_first.set()
            st1 = await _wait_terminal(api, tid1, repo)
            assert st1["error"] is None and st1["result_path"].startswith(
                f"results/{tid1}/attempts/"
            )
    finally:
        await worker.stop()
        await pacer.aclose()
        await sdk_client.close()

    assert telemetry.summary_for(tid2).router_http_attempts == 0
    assert pacer.diagnostics_snapshot().active_inflight == 0
    assert (await store.active_counts()).global_inflight == 0


@pytest.mark.asyncio
async def test_e2e_changing_concurrency_preserves_result_format(tmp_path):
    """Временная смена параллелизма (1 vs 2) не меняет структуру и формат итогового конспекта."""

    async def _run_once(run_dir: Path, global_inflight: int, render_conc: int) -> dict[str, bytes]:
        policy = QuotaPacingPolicy(
            global_max_inflight=global_inflight,
            scarce_max_inflight=1,
            limits={
                QuotaScope("default", "gemini-3.8-flash"): QuotaGroupLimit(rpm=6000.0, scarce=True),
                QuotaScope("default", "gemini-3.6-flash"): QuotaGroupLimit(rpm=6000.0),
            },
        )

        class _StaticTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                return _make_deterministic_llm_reply(body)

        app, worker, repo, _telemetry, pacer, _store, sdk_client = _build_paced_app(
            run_dir,
            _StaticTransport(),
            policy=policy,
            enable_video=False,
            concurrency_render=render_conc,
            worker_concurrency=global_inflight,
        )
        await worker.start()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as api:
                r = await api.post(
                    "/api/v1/tasks",
                    files={"audio": ("lec.mp3", b"ID3-audio", "audio/mpeg")},
                )
                assert r.status_code == 200
                tid = r.json()["task_id"]
                st = await _wait_terminal(api, tid, repo)
                assert st["error"] is None and st["result_path"].startswith(
                    f"results/{tid}/attempts/"
                )
                res = await api.get(f"/api/v1/tasks/{tid}/result")
                assert res.status_code == 200
                prefix_bytes = st["result_path"].encode("utf-8")
                with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
                    return {
                        name: zf.read(name)
                        .replace(prefix_bytes, b"results/<TASK_ID>/")
                        .replace(tid.encode("utf-8"), b"<TASK_ID>")
                        for name in sorted(zf.namelist())
                    }
        finally:
            await worker.stop()
            await pacer.aclose()
            await sdk_client.close()

    out_serial = await _run_once(tmp_path / "serial", global_inflight=1, render_conc=1)
    out_parallel = await _run_once(tmp_path / "parallel", global_inflight=2, render_conc=4)

    assert sorted(out_serial.keys()) == sorted(out_parallel.keys())
    for name in out_serial:
        assert out_serial[name] == out_parallel[name], f"различие в файле {name}"
