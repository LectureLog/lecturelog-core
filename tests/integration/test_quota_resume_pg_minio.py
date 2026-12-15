"""Интеграционные тесты автоматического продолжения после RPD на реальных PostgreSQL + MinIO.

Прогоняются при заданных TEST_PG_URL и TEST_MINIO_* (в обычном CI скипаются).
Проверяют полный сквозной контур тикета 16:
- миграция 0012 (alembic upgrade head);
- RPD после части готовых разделов -> атомарное откладывание, свободный воркер для другой лекции;
- GET /tasks/{id} (прежняя схема, stage/progress сохранены, error/error_code/result_path пусты),
  GET /tasks/{id}/transcript (из чекпоинта), отсутствие терминального вебхука во время ожидания;
- удаление work_dir + рестарт процессов, 0 досрочных отправок до сброса, пробуждение ровно одним
  владельцем без повторного расхода на подтверждённые операции — для текста, видео и колоды;
- одновременное пробуждение очереди без всплеска (pg_advisory_xact_lock + wakeup_stagger);
- краткая пауза не сбрасывает срок ожидания; 48h предел -> один FAILED (RATE_LIMIT) с расходом;
- zero-limit и неверный ключ -> немедленный отказ без вечного ожидания;
- Sweeper не трогает ожидающую задачу; DELETE во время ожидания исключает пробуждение и данные;
- единый подписанный вебхук ("status": "done" + X-Webhook-Signature) после полного экспорта;
- откат (TASK_QUOTA_DEFER_ENABLED=False): новые задачи не откладываются, уже отложенная завершается.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import aioboto3
import fitz
import httpx
import openai
import pytest
from aiobotocore.config import AioConfig
from sqlalchemy import text

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.api.schemas import TaskStatusResponse
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.worker import (
    TERMINAL_MARKER,
    PipelineWorker,
    WorkDirSweeper,
)
from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.domain.enums import ErrorCode, TaskStatus
from lecturelog.domain.models import Section, Task
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.frames.provider import VideoFrameProvider
from lecturelog.infrastructure.frames.types import FramesTuning
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.quota_pacer import GlobalQuotaPacer
from lecturelog.infrastructure.llm.quota_store import PostgresQuotaStore, next_pacific_midnight_utc
from lecturelog.infrastructure.llm.telemetry import build_openrouter_http_client, current_operation
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.storage.s3_storage import S3Storage
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from lecturelog.infrastructure.webhook.http_notifier import SIGNATURE_HEADER, HttpWebhookNotifier
from tests.support.synthetic_video import board_frames, slides_frames, speaker_frames, write_video

_REQUIRED_ENV = (
    "TEST_PG_URL",
    "TEST_MINIO_ENDPOINT",
    "TEST_MINIO_ACCESS_KEY",
    "TEST_MINIO_SECRET_KEY",
    "TEST_MINIO_BUCKET",
)


def _missing_env() -> list[str]:
    return [name for name in _REQUIRED_ENV if not os.environ.get(name)]


pytestmark = [
    pytest.mark.skipif(
        bool(_missing_env()),
        reason="PG+MinIO integration test requires TEST_PG_URL and TEST_MINIO_* env vars",
    ),
    pytest.mark.asyncio,
]

_PROMPTS_DIR = Path("prompts")
_WEBHOOK_SECRET = "pg-minio-webhook-secret"

_THREE_SECTION_SRT = (
    "1\n"
    "00:00:00,000 --> 00:00:30,000\n"
    "Раздел первый: введение в распределённые системы и архитектура узлов.\n\n"
    "2\n"
    "00:00:30,000 --> 00:01:00,000\n"
    "Раздел второй: алгоритмы консенсуса и журнал репликации.\n\n"
    "3\n"
    "00:01:00,000 --> 00:01:30,000\n"
    "Раздел третий: отказоустойчивость и восстановление после сбоев.\n"
)

_TOPICS_1 = [
    {"title": "Распределённые системы", "start": "00:00:00", "end": "00:01:30"},
]

_SECTIONS_3 = [
    {"title": "Введение", "start": "00:00:00", "end": "00:00:30"},
    {"title": "Консенсус", "start": "00:00:30", "end": "00:01:00"},
    {"title": "Восстановление", "start": "00:01:00", "end": "00:01:30"},
]


class _MutableClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 15, 10, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def unix_now(self) -> float:
        return self.now.timestamp()

    def advance(self, **kwargs: Any) -> None:
        self.now += timedelta(**kwargs)


class _RecordingWebhookServer:
    """Перехватывает реальные POST-вызовы HttpWebhookNotifier и проверяет HMAC-подпись."""

    def __init__(self, secret: str = _WEBHOOK_SECRET) -> None:
        self.secret = secret
        self.deliveries: list[tuple[dict[str, Any], str, bytes]] = []
        self._transport = httpx.MockTransport(self._handle)
        self._client = httpx.AsyncClient(transport=self._transport)
        self.notifier = HttpWebhookNotifier(
            callback_url="https://platform.test/api/webhook",
            secret=secret,
            client=self._client,
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        raw = request.content
        sig = request.headers[SIGNATURE_HEADER]
        expected = hmac.new(self.secret.encode(), raw, hashlib.sha256).hexdigest()
        assert sig == expected, "Invalid X-Webhook-Signature"
        self.deliveries.append((json.loads(raw.decode("utf-8")), sig, raw))
        return httpx.Response(200)

    async def aclose(self) -> None:
        await self._client.aclose()


class _FakeTranscriber:
    def __init__(self, srt_text: str = _THREE_SECTION_SRT) -> None:
        self._settings = {"provider": "groq", "model": "whisper-large-v3"}
        self._srt_text = srt_text
        self.calls = 0

    async def transcribe(self, audio_path: Path, output_dir: Path, on_progress=None, on_usage=None):
        self.calls += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        srt = output_dir / "transcript.srt"
        srt.write_text(self._srt_text, encoding="utf-8")
        if on_usage is not None:
            res = on_usage({"audio_seconds": 90, "provider": "groq", "model": "whisper-large-v3"})
            if res is not None:
                await res
        if on_progress is not None:
            res = on_progress(100)
            if res is not None:
                await res
        return srt


class _FakeCutter:
    async def cut(self, source_path: Path, sections: list[Section], output_dir: Path) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        ext = ".mp4" if source_path.suffix.lower() == ".mp4" else ".mp3"
        out: list[Path] = []
        for idx, _sec in enumerate(sections, start=1):
            p = output_dir / f"clip_{idx:02d}{ext}"
            p.write_bytes(f"media-{idx}".encode())
            out.append(p)
        return out


class _FakeIngestor:
    async def ingest(self, source: Any, output_dir: Path) -> Path:
        return source.path

    async def extract_audio(self, video_path: Path, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        audio = output_dir / "extracted.mp3"
        audio.write_bytes(b"fake-extracted-audio")
        return audio


def _http_rpd_429(quota_value: str = "50") -> httpx.Response:
    raw_google = {
        "error": {
            "code": 429,
            "message": "You exceeded your current quota.",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": (
                                "generativelanguage.googleapis.com/"
                                "generate_content_free_tier_requests"
                            ),
                            "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                            "quotaValue": quota_value,
                        }
                    ],
                }
            ],
        }
    }
    return httpx.Response(
        429,
        json={
            "error": {
                "message": "Provider returned error",
                "code": 429,
                "metadata": {
                    "raw": json.dumps(raw_google),
                    "provider_name": "Google AI Studio",
                },
            }
        },
    )


def _http_byok_401() -> httpx.Response:
    return httpx.Response(
        401,
        json={
            "error": {
                "message": "Invalid BYOK API key",
                "code": 401,
                "metadata": {"provider_name": "Google AI Studio", "is_byok": True},
            }
        },
    )


def _http_ok(model: str, content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-pg-minio",
            "object": "chat.completion",
            "created": 1734200000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
        },
    )


class _QuotaBackedScriptedLlm:
    """Реальный LlmClient + AsyncOpenAI SDK поверх httpx.MockTransport и PG GlobalQuotaPacer."""

    def __init__(
        self,
        *,
        pacer: GlobalQuotaPacer,
        clock: _MutableClock,
        rpd_fail_on: set[tuple[str, str]] | None = None,
        zero_limit_on: set[tuple[str, str]] | None = None,
        auth_fail_on: set[tuple[str, str]] | None = None,
        allow_after: datetime | None = None,
    ) -> None:
        self._pacer = pacer
        self._clock = clock
        self._rpd_fail_on = set(rpd_fail_on or set())
        self._zero_limit_on = set(zero_limit_on or set())
        self._auth_fail_on = set(auth_fail_on or set())
        self._allow_after = allow_after
        self.calls: list[tuple[str, str, str]] = []
        self._http_client = build_openrouter_http_client(
            transport=httpx.MockTransport(self._handle_http)
        )
        self._sdk = openai.AsyncOpenAI(
            api_key="sk-or-pg-minio-test",
            base_url="https://openrouter.ai/api/v1",
            http_client=self._http_client,
            max_retries=0,
        )
        self._client = LlmClient(
            self._sdk,
            pacer._cooldown,
            pacer=pacer,
            operation_deadline_s=5.0,
            max_attempts_required=2,
            max_attempts_optional=2,
        )

    @property
    def pacer(self) -> GlobalQuotaPacer:
        return self._pacer

    async def aclose(self) -> None:
        await self._sdk.close()

    async def reserve_task_budget(
        self, *, task_id: str, models: list[str], required_requests: int
    ) -> None:
        await self._client.reserve_task_budget(
            task_id=task_id,
            models=models,
            required_requests=required_requests,
        )

    async def release_task_reservation(self, *, task_id: str, model: str | None = None) -> int:
        return await self._client.release_task_reservation(task_id=task_id, model=model)

    def _handle_http(self, request: httpx.Request) -> httpx.Response:
        op = current_operation()
        stage = op.stage if op is not None else "unknown"
        work_unit = op.work_unit if op is not None else "unknown"
        body = json.loads(request.content.decode("utf-8"))
        model = str(body.get("model", "google/gemini-2.5-flash"))
        n_images = sum(
            1
            for msg in body.get("messages", [])
            for part in (msg.get("content") if isinstance(msg.get("content"), list) else [])
            if isinstance(part, dict) and part.get("type") == "image_url"
        )

        if (stage, work_unit) in self._zero_limit_on:
            return _http_rpd_429(quota_value="0")
        if (stage, work_unit) in self._auth_fail_on:
            return _http_byok_401()
        if (stage, work_unit) in self._rpd_fail_on and (
            self._allow_after is None or self._clock() < self._allow_after
        ):
            return _http_rpd_429(quota_value="50")

        self.calls.append((stage, work_unit, model))
        if stage == "split_topics":
            content = json.dumps(_TOPICS_1, ensure_ascii=False)
        elif stage == "subsplit":
            content = json.dumps(_SECTIONS_3, ensure_ascii=False)
        elif stage == "render":
            content = f"Конспект раздела {work_unit} (проверено)."
        elif stage == "frames_classify":
            content = json.dumps(
                [{"idx": i + 1, "kind": "slides"} for i in range(n_images)],
                ensure_ascii=False,
            )
        elif stage == "frames_qc":
            content = json.dumps(
                [{"idx": i + 1, "keep": True, "caption": f"Кадр {i + 1}"} for i in range(n_images)],
                ensure_ascii=False,
            )
        elif stage == "slide_catalog":
            content = json.dumps(
                {
                    "slides": [
                        {
                            "index": i,
                            "title": f"Слайд {i + 1}",
                            "summary": "Распределённые системы, консенсус и восстановление",
                            "terms": ["консенсус", "репликация"],
                            "role": "content",
                        }
                        for i in range(n_images)
                    ]
                },
                ensure_ascii=False,
            )
        elif stage == "slide_verify":
            content = json.dumps({"verdicts": []}, ensure_ascii=False)
        else:
            content = json.dumps({}, ensure_ascii=False)
        return _http_ok(model, content)

    async def call(
        self,
        prompt: str,
        models: list[str],
        images: list[bytes] | None = None,
        on_usage: Any = None,
        effort: str = "medium",
        **kwargs: Any,
    ) -> str:
        return await self._client.call(
            prompt=prompt,
            models=models,
            images=images,
            on_usage=on_usage,
            effort=effort,
            **kwargs,
        )


async def _ensure_bucket(*, endpoint: str, access_key: str, secret_key: str, bucket: str) -> None:
    session = aioboto3.Session()
    cfg = AioConfig(signature_version="s3v4", s3={"addressing_style": "path"})
    async with session.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="us-east-1",
        config=cfg,
    ) as client:
        existing = await client.list_buckets()
        names = {b["Name"] for b in existing.get("Buckets", [])}
        if bucket not in names:
            await client.create_bucket(Bucket=bucket)


def _run_alembic_upgrade(pg_url: str) -> None:
    env = os.environ.copy()
    env["DATABASE_URL"] = pg_url
    proc = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"alembic upgrade head failed:\n{proc.stdout}\n{proc.stderr}"


def _make_pdf(path: Path, texts: list[str]) -> Path:
    doc = fitz.open()
    for page_text in texts:
        page = doc.new_page(width=400, height=300)
        page.insert_text((36, 72), page_text, fontsize=14)
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
async def pg_minio_env(tmp_path: Path):
    pg_url = os.environ["TEST_PG_URL"]
    endpoint = os.environ["TEST_MINIO_ENDPOINT"]
    access_key = os.environ["TEST_MINIO_ACCESS_KEY"]
    secret_key = os.environ["TEST_MINIO_SECRET_KEY"]
    bucket = os.environ["TEST_MINIO_BUCKET"]

    _run_alembic_upgrade(pg_url)
    await _ensure_bucket(
        endpoint=endpoint, access_key=access_key, secret_key=secret_key, bucket=bucket
    )

    engine = make_engine(pg_url)
    session_factory = make_session_factory(engine)
    async with session_factory() as session:
        await session.execute(text("DELETE FROM task_checkpoints"))
        await session.execute(text("DELETE FROM tasks"))
        await session.execute(text("DELETE FROM quota_task_reservations"))
        await session.execute(text("DELETE FROM quota_permits"))
        await session.execute(text("DELETE FROM quota_pacing_state"))
        await session.commit()

    repo = PostgresTaskRepository(session_factory=session_factory)
    storage = S3Storage(
        internal_endpoint=endpoint,
        public_endpoint=endpoint,
        access_key=access_key,
        secret_key=secret_key,
        bucket=bucket,
    )
    for prefix in ("tasks/", "results/", "results-tmp/", "uploads/"):
        await storage.delete_prefix(prefix)

    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    yield repo, storage, session_factory, work_dir
    await engine.dispose()


def _make_pacer(
    session_factory, clock: _MutableClock, *, daily_limit: int = 100
) -> GlobalQuotaPacer:
    store = PostgresQuotaStore(session_factory=session_factory, clock=clock)
    lim = QuotaGroupLimit(rpm=None, tpm=1_000_000, rpd=daily_limit, max_inflight=4)
    policy = QuotaPacingPolicy(
        global_max_inflight=4,
        limits={
            QuotaScope("default", "google/gemini-2.5-pro"): lim,
            QuotaScope("default", "google/gemini-2.5-flash"): lim,
            QuotaScope("default", "google/gemini-2.5-flash-lite"): lim,
        },
    )
    cooldown = ModelCooldown(time_func=clock.unix_now)
    return GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cooldown,
        clock=time.monotonic,
        wall_clock=clock.unix_now,
    )


def _make_structurizer(
    llm: _QuotaBackedScriptedLlm,
    *,
    models: list[str] | None = None,
) -> GeminiStructurizer:
    m = models or ["google/gemini-2.5-flash"]
    return GeminiStructurizer(
        gemini_client=llm,
        split_models=m,
        subsplit_models=m,
        render_models=m,
        render_lite_models=["google/gemini-2.5-flash-lite"],
        slide_catalog_models=m,
        slide_verify_models=m,
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=_PROMPTS_DIR,
    )


async def _submit_via_api(
    *,
    repo: PostgresTaskRepository,
    storage: S3Storage,
    work_dir: Path,
    worker: PipelineWorker,
    files: dict[str, tuple[str, bytes, str]],
    data: dict[str, str] | None = None,
) -> tuple[str, httpx.AsyncClient, Any]:
    app = create_app()
    app.dependency_overrides[deps.get_repository] = lambda: repo
    app.dependency_overrides[deps.get_storage] = lambda: storage
    app.dependency_overrides[deps.get_worker] = lambda: worker
    app.dependency_overrides[deps.get_work_dir] = lambda: work_dir
    app.state.frames_provider_factory = None
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://test")
    resp = await client.post("/api/v1/tasks", files=files, data=data or {})
    assert resp.status_code == 200, resp.text
    return resp.json()["task_id"], client, app


async def test_rpd_partial_sections_defers_frees_worker_restarts_and_resumes_text_mode(
    pg_minio_env,
):
    repo, storage, session_factory, work_dir = pg_minio_env
    clock = _MutableClock(datetime(2026, 12, 15, 22, 0, tzinfo=UTC))
    reset_at = next_pacific_midnight_utc(clock())

    webhook_srv = _RecordingWebhookServer()
    pacer1 = _make_pacer(session_factory, clock)
    # Fail section:1 on RPD before reset_at; section:0 succeeds and checkpoints!
    llm1 = _QuotaBackedScriptedLlm(
        pacer=pacer1,
        clock=clock,
        rpd_fail_on={("render", "section:1")},
        allow_after=reset_at,
    )
    transcriber1 = _FakeTranscriber()
    service1 = PipelineService(
        repository=repo,
        transcriber=transcriber1,
        structurizer=_make_structurizer(llm1),
        audio_cutter=_FakeCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook_srv.notifier,
        storage=storage,
        clock=clock,
        quota_pacer=pacer1,
    )
    worker1 = PipelineWorker(
        service=service1,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        webhook_notifier=webhook_srv.notifier,
        owner_id="worker-proc-1",
    )
    await worker1.start()

    try:
        task_a, client, _app = await _submit_via_api(
            repo=repo,
            storage=storage,
            work_dir=work_dir,
            worker=worker1,
            files={"audio": ("lecture_a.mp3", b"audio-a-bytes", "audio/mpeg")},
        )
        await worker1._queue.join()

        # Verify atomic deferral in PG after section:0 completed.
        row_a = await repo.get(task_a)
        assert row_a is not None
        assert row_a.status == TaskStatus.WAITING_QUOTA
        assert row_a.defer_reason == "rpd"
        assert row_a.deferred_quota_scope is not None
        assert row_a.next_retry_at == reset_at
        assert row_a.defer_count == 1
        assert row_a.first_deferred_at == clock()
        assert row_a.wait_deadline_at == clock() + timedelta(hours=48)
        assert row_a.progress_pct > 0
        assert row_a.owner_id is None
        assert row_a.error is None
        assert row_a.error_code is None
        assert row_a.result_path is None
        assert not (work_dir / task_a / TERMINAL_MARKER).exists()
        assert webhook_srv.deliveries == []

        # Poll API during WAITING_QUOTA: existing schema, stage/progress kept, error/result empty.
        st_resp = await client.get(f"/api/v1/tasks/{task_a}")
        assert st_resp.status_code == 200
        st_body = st_resp.json()
        assert set(st_body.keys()) == set(TaskStatusResponse.model_fields.keys())
        assert st_body["stage"] == "structurize"
        assert st_body["progress_pct"] == row_a.progress_pct
        assert st_body["error"] is None
        assert st_body["error_code"] is None
        assert st_body["result_path"] is None

        # Sweeper must NOT delete waiting task scratch or MinIO artifacts.
        sweeper = WorkDirSweeper(
            repository=repo,
            work_root=work_dir,
            failed_retention=timedelta(seconds=0),
            clock=lambda: clock() + timedelta(hours=10),
            storage=storage,
        )
        sweep_res = await sweeper.sweep()
        assert sweep_res.deleted == 0
        assert sweep_res.artifacts_deleted == 0
        assert await storage.list_keys(f"tasks/{task_a}/")

        # Worker slot is free for another lecture B on an unblocked route while Task A waits.
        llm1._rpd_fail_on.clear()
        service1._structurizer = _make_structurizer(llm1, models=["google/gemini-2.5-flash-lite"])
        resp_b = await client.post(
            "/api/v1/tasks",
            files={"audio": ("lecture_b.mp3", b"audio-b-bytes", "audio/mpeg")},
        )
        assert resp_b.status_code == 200
        task_b = resp_b.json()["task_id"]
        await worker1._queue.join()
        assert (await repo.get(task_b)).status == TaskStatus.DONE
        assert len(webhook_srv.deliveries) == 1
        assert webhook_srv.deliveries[0][0]["task_id"] == task_b
        assert webhook_srv.deliveries[0][0]["status"] == "done"

        # Wipe local work_dir completely and simulate process restart!
        await worker1.stop()
        shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        # Even without work_dir, /transcript still serves verified checkpoint from MinIO.
        tr_resp = await client.get(f"/api/v1/tasks/{task_a}/transcript?format=txt")
        assert tr_resp.status_code == 200
        assert "распределённые системы" in tr_resp.text.lower()

        pacer2 = _make_pacer(session_factory, clock)
        llm2 = _QuotaBackedScriptedLlm(pacer=pacer2, clock=clock, allow_after=reset_at)
        transcriber2 = _FakeTranscriber()
        service2 = PipelineService(
            repository=repo,
            transcriber=transcriber2,
            structurizer=_make_structurizer(llm2),
            audio_cutter=_FakeCutter(),
            exporter=ObsidianExporter(),
            progress_plan_factory=ProgressPlan.for_audio,
            webhook_notifier=webhook_srv.notifier,
            storage=storage,
            clock=clock,
            quota_pacer=pacer2,
        )
        worker_r1 = PipelineWorker(
            service=service2,
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=work_dir,
            webhook_notifier=webhook_srv.notifier,
            owner_id="restarted-worker-1",
        )
        worker_r2 = PipelineWorker(
            service=service2,
            concurrency=1,
            clock=clock,
            repository=repo,
            storage=storage,
            work_dir=work_dir,
            webhook_notifier=webhook_srv.notifier,
            owner_id="restarted-worker-2",
        )
        await worker_r1.start()
        await worker_r2.start()
        try:
            # Before reset: 0 claims, 0 premature LLM calls!
            clock.now = reset_at - timedelta(seconds=10)
            c1, c2 = await asyncio.gather(worker_r1.recover_once(), worker_r2.recover_once())
            assert c1 + c2 == 0
            assert llm2.calls == []
            assert transcriber2.calls == 0

            # After reset: exactly ONE owner wakes Task A and completes ONLY remaining sections!
            clock.now = reset_at + timedelta(seconds=1)
            c1, c2 = await asyncio.gather(worker_r1.recover_once(), worker_r2.recover_once())
            assert c1 + c2 == 1
            await worker_r1._queue.join()
            await worker_r2._queue.join()

            # Zero repeated calls for STT, split, subsplit, or already-checkpointed section:0!
            assert transcriber2.calls == 0
            called_pairs = [(st, wu) for st, wu, _ in llm2.calls]
            assert ("split_topics", "lecture") not in called_pairs
            assert not any(st == "subsplit" for st, _ in called_pairs)
            assert ("render", "section:0") not in called_pairs
            assert ("render", "section:1") in called_pairs
            assert ("render", "section:2") in called_pairs

            done_a = await repo.get(task_a)
            assert done_a is not None
            assert done_a.status == TaskStatus.DONE
            assert done_a.result_path is not None
            assert done_a.result_path.startswith(f"results/{task_a}/attempts/")
            assert done_a.result_path.endswith("/")
            assert done_a.defer_reason is None
            assert done_a.deferred_quota_scope is None
            assert done_a.next_retry_at is None

            # Result objects exist in MinIO and exactly ONE signed webhook ("status": "done").
            exported = await storage.list_keys(f"results/{task_a}/")
            assert any(k.endswith("structure.json") for k in exported)
            a_hooks = [d[0] for d in webhook_srv.deliveries if d[0]["task_id"] == task_a]
            assert len(a_hooks) == 1
            assert a_hooks[0] == {
                "task_id": task_a,
                "status": "done",
                "error": None,
                "error_code": None,
            }
        finally:
            await worker_r1.stop()
            await worker_r2.stop()
            await llm2.aclose()
            await pacer2.aclose()
            await client.aclose()
    finally:
        await llm1.aclose()
        await pacer1.aclose()
        await webhook_srv.aclose()


async def test_video_and_deck_modes_resume_after_rpd_and_work_dir_wipe_without_rework(
    pg_minio_env, tmp_path
):
    repo, storage, session_factory, work_dir = pg_minio_env
    clock = _MutableClock(datetime(2026, 12, 15, 22, 0, tzinfo=UTC))
    reset_at = next_pacific_midnight_utc(clock())
    webhook_srv = _RecordingWebhookServer()

    # --- 1) Video mode ---
    video_path = tmp_path / "lecture.mp4"
    frames = speaker_frames(1) + slides_frames(1, secs_per_slide=2) + board_frames(1)
    write_video(frames, video_path, fps=1)

    pacer_v1 = _make_pacer(session_factory, clock)
    llm_v1 = _QuotaBackedScriptedLlm(
        pacer=pacer_v1,
        clock=clock,
        rpd_fail_on={("render", "section:1")},
        allow_after=reset_at,
    )
    transcriber_v1 = _FakeTranscriber()

    def frames_factory_v1(vp: Path, sp: Path):
        return VideoFrameProvider(
            video_path=vp,
            srt_path=sp,
            llm=llm_v1,
            models=["google/gemini-2.5-flash"],
            effort="low",
            classify_models=["google/gemini-2.5-flash"],
            classify_effort="low",
            tuning=FramesTuning(analysis_fps=1.0),
        )

    service_v1 = PipelineService(
        repository=repo,
        transcriber=transcriber_v1,
        structurizer=_make_structurizer(llm_v1),
        audio_cutter=_FakeCutter(),
        video_cutter=_FakeCutter(),
        ingestor=_FakeIngestor(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook_srv.notifier,
        storage=storage,
        clock=clock,
        quota_pacer=pacer_v1,
    )
    worker_v1 = PipelineWorker(
        service=service_v1,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        frames_provider_factory=frames_factory_v1,
        webhook_notifier=webhook_srv.notifier,
    )
    await worker_v1.start()
    try:
        app = create_app()
        app.dependency_overrides[deps.get_repository] = lambda: repo
        app.dependency_overrides[deps.get_storage] = lambda: storage
        app.dependency_overrides[deps.get_worker] = lambda: worker_v1
        app.dependency_overrides[deps.get_work_dir] = lambda: work_dir
        app.state.frames_provider_factory = frames_factory_v1
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/tasks",
                files={"video": ("lecture.mp4", video_path.read_bytes(), "video/mp4")},
            )
            assert resp.status_code == 200, resp.text
            video_task_id = resp.json()["task_id"]
        await worker_v1._queue.join()
        assert (await repo.get(video_task_id)).status == TaskStatus.WAITING_QUOTA
    finally:
        await worker_v1.stop()
        await llm_v1.aclose()
        await pacer_v1.aclose()

    # Wipe work_dir and restart for video resume!
    shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    clock.now = reset_at + timedelta(seconds=1)

    pacer_v2 = _make_pacer(session_factory, clock)
    llm_v2 = _QuotaBackedScriptedLlm(pacer=pacer_v2, clock=clock, allow_after=reset_at)
    transcriber_v2 = _FakeTranscriber()

    def frames_factory_v2(vp: Path, sp: Path):
        return VideoFrameProvider(
            video_path=vp,
            srt_path=sp,
            llm=llm_v2,
            models=["google/gemini-2.5-flash"],
            effort="low",
            classify_models=["google/gemini-2.5-flash"],
            classify_effort="low",
            tuning=FramesTuning(analysis_fps=1.0),
        )

    service_v2 = PipelineService(
        repository=repo,
        transcriber=transcriber_v2,
        structurizer=_make_structurizer(llm_v2),
        audio_cutter=_FakeCutter(),
        video_cutter=_FakeCutter(),
        ingestor=_FakeIngestor(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook_srv.notifier,
        storage=storage,
        clock=clock,
        quota_pacer=pacer_v2,
    )
    worker_v2 = PipelineWorker(
        service=service_v2,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        frames_provider_factory=frames_factory_v2,
        webhook_notifier=webhook_srv.notifier,
    )
    await worker_v2.start()
    try:
        assert await worker_v2.recover_once() == 1
        await worker_v2._queue.join()
        assert (await repo.get(video_task_id)).status == TaskStatus.DONE
        assert transcriber_v2.calls == 0
        v1_stages = {st for st, _, _ in llm_v1.calls}
        assert "frames_classify" in v1_stages
        v2_stages = {st for st, _, _ in llm_v2.calls}
        assert "frames_classify" not in v2_stages
        assert "frames_qc" not in v2_stages
        assert "split_topics" not in v2_stages
        assert ("render", "section:0") not in [(st, wu) for st, wu, _ in llm_v2.calls]
        assert ("render", "section:1") in [(st, wu) for st, wu, _ in llm_v2.calls]
    finally:
        await worker_v2.stop()
        await llm_v2.aclose()
        await pacer_v2.aclose()

    # --- 2) Deck (document) mode ---
    clock.now = datetime(2026, 12, 16, 22, 0, tzinfo=UTC)
    reset_deck = next_pacific_midnight_utc(clock())
    deck_pdf = _make_pdf(
        tmp_path / "deck.pdf",
        ["Распределённые системы и архитектура", "Алгоритмы консенсуса и журнал репликации"],
    )

    pacer_d1 = _make_pacer(session_factory, clock)
    llm_d1 = _QuotaBackedScriptedLlm(
        pacer=pacer_d1,
        clock=clock,
        rpd_fail_on={("render", "section:1")},
        allow_after=reset_deck,
    )
    transcriber_d1 = _FakeTranscriber()
    service_d1 = PipelineService(
        repository=repo,
        transcriber=transcriber_d1,
        structurizer=_make_structurizer(llm_d1),
        audio_cutter=_FakeCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook_srv.notifier,
        storage=storage,
        clock=clock,
        quota_pacer=pacer_d1,
    )
    worker_d1 = PipelineWorker(
        service=service_d1,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        webhook_notifier=webhook_srv.notifier,
    )
    await worker_d1.start()
    try:
        deck_task_id, client_d, _ = await _submit_via_api(
            repo=repo,
            storage=storage,
            work_dir=work_dir,
            worker=worker_d1,
            files={
                "audio": ("deck_lec.mp3", b"deck-audio", "audio/mpeg"),
                "slides": ("deck.pdf", deck_pdf.read_bytes(), "application/pdf"),
            },
        )
        await client_d.aclose()
        await worker_d1._queue.join()
        assert (await repo.get(deck_task_id)).status == TaskStatus.WAITING_QUOTA
    finally:
        await worker_d1.stop()
        await llm_d1.aclose()
        await pacer_d1.aclose()

    shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    clock.now = reset_deck + timedelta(seconds=1)

    pacer_d2 = _make_pacer(session_factory, clock)
    llm_d2 = _QuotaBackedScriptedLlm(pacer=pacer_d2, clock=clock, allow_after=reset_deck)
    transcriber_d2 = _FakeTranscriber()
    service_d2 = PipelineService(
        repository=repo,
        transcriber=transcriber_d2,
        structurizer=_make_structurizer(llm_d2),
        audio_cutter=_FakeCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook_srv.notifier,
        storage=storage,
        clock=clock,
        quota_pacer=pacer_d2,
    )
    worker_d2 = PipelineWorker(
        service=service_d2,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        webhook_notifier=webhook_srv.notifier,
    )
    await worker_d2.start()
    try:
        assert await worker_d2.recover_once() == 1
        await worker_d2._queue.join()
        assert (await repo.get(deck_task_id)).status == TaskStatus.DONE
        assert transcriber_d2.calls == 0
        d2_stages = {st for st, _, _ in llm_d2.calls}
        assert "slide_catalog" not in d2_stages
        assert "split_topics" not in d2_stages
        assert ("render", "section:0") not in [(st, wu) for st, wu, _ in llm_d2.calls]
        assert ("render", "section:1") in [(st, wu) for st, wu, _ in llm_d2.calls]
    finally:
        await worker_d2.stop()
        await llm_d2.aclose()
        await pacer_d2.aclose()
        await webhook_srv.aclose()


async def test_simultaneous_wakeup_stagger_brief_pause_wait_deadline_48h_and_zero_limit(
    pg_minio_env,
):
    repo, storage, session_factory, work_dir = pg_minio_env
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    reset_at = t0 + timedelta(hours=6)

    def _manifest(tid: str) -> dict:
        return {
            "schema_version": 1,
            "source_kind": "audio",
            "media_kind": "audio",
            "slides_mode": "none",
            "no_slides": False,
            "media_artifact": {
                "key": f"tasks/{tid}/inputs/media/a.mp3",
                "filename": "a.mp3",
                "sha256": hashlib.sha256(b"audio").hexdigest(),
                "size_bytes": 5,
            },
        }

    # 1) Simultaneous wakeup stagger across 3 concurrent PG connections (pg_advisory_xact_lock).
    ids = [f"{i:032x}" for i in range(1, 4)]
    for idx, tid in enumerate(ids):
        await repo.create(
            Task(
                task_id=tid,
                source_kind="audio",
                status=TaskStatus.WAITING_QUOTA,
                input_manifest=_manifest(tid),
                defer_reason="rpd_exhausted",
                deferred_quota_scope="default:gemini-2.5-pro",
                next_retry_at=reset_at,
                defer_count=1,
                first_deferred_at=t0,
                wait_deadline_at=t0 + timedelta(hours=48),
                created_at=t0 + timedelta(seconds=idx),
            )
        )

    stagger = timedelta(seconds=5)
    c1, c2, c3 = await asyncio.gather(
        repo.claim_next_recoverable(
            "w1", timedelta(seconds=60), now=reset_at, wakeup_stagger=stagger
        ),
        repo.claim_next_recoverable(
            "w2", timedelta(seconds=60), now=reset_at, wakeup_stagger=stagger
        ),
        repo.claim_next_recoverable(
            "w3", timedelta(seconds=60), now=reset_at, wakeup_stagger=stagger
        ),
    )
    claimed_at_reset = [c for c in (c1, c2, c3) if c is not None]
    assert len(claimed_at_reset) == 1
    assert claimed_at_reset[0].task_id == ids[0]
    assert (await repo.get(ids[1])).next_retry_at == reset_at + stagger
    assert (await repo.get(ids[2])).next_retry_at == reset_at + stagger

    # 2) Brief pause / repeated deferral does NOT reset first_deferred_at or wait_deadline_at;
    #    reaching 48h wait_deadline_at -> single FAILED (RATE_LIMIT) with preserved usage.
    clock = _MutableClock(t0)
    webhook_srv = _RecordingWebhookServer()
    tid_dl = "d" * 32
    audio_tmp = work_dir / "dl.mp3"
    audio_tmp.write_bytes(b"audio")
    await storage.upload_file(audio_tmp, f"tasks/{tid_dl}/inputs/media/a.mp3")
    await repo.create(
        Task(
            task_id=tid_dl,
            source_kind="audio",
            input_manifest=_manifest(tid_dl),
            usage={"transcribe": {"audio_seconds": 180, "provider": "groq", "model": None}},
        )
    )
    first_claim = await repo.try_claim(
        tid_dl, "w-dl", timedelta(seconds=60), now=t0, default_deadline=timedelta(hours=48)
    )
    assert first_claim is not None
    d1 = await repo.defer_for_quota_fenced(
        first_claim,
        owner_id="w-dl",
        lease_token=first_claim.lease_token,
        reason="rpd_exhausted",
        quota_scope="default:gemini-2.5-pro",
        next_retry_at=t0 + timedelta(hours=24),
        wait_deadline_duration=timedelta(hours=48),
        now=t0,
    )
    assert d1 is not None and d1.wait_deadline_at == t0 + timedelta(hours=48)

    # Brief pause & second defer at t0 + 24h -> wait_deadline_at unchanged!
    second_claim = await repo.claim_next_recoverable(
        "w-dl", timedelta(seconds=60), now=t0 + timedelta(hours=24)
    )
    assert second_claim is not None
    d2 = await repo.defer_for_quota_fenced(
        second_claim,
        owner_id="w-dl",
        lease_token=second_claim.lease_token,
        reason="rpd_exhausted",
        quota_scope="default:gemini-2.5-pro",
        next_retry_at=t0 + timedelta(hours=60),
        wait_deadline_duration=timedelta(hours=48),
        now=t0 + timedelta(hours=24),
    )
    assert d2 is not None
    assert d2.defer_count == 2
    assert d2.first_deferred_at == t0
    assert d2.wait_deadline_at == t0 + timedelta(hours=48)

    # Advance to t0 + 48h -> worker wakes expired task and fails it once with RATE_LIMIT + usage.
    clock.now = t0 + timedelta(hours=48)
    pacer = _make_pacer(session_factory, clock)
    llm_zero = _QuotaBackedScriptedLlm(
        pacer=pacer,
        clock=clock,
        zero_limit_on={("split_topics", "lecture")},
    )
    service = PipelineService(
        repository=repo,
        transcriber=_FakeTranscriber(),
        structurizer=_make_structurizer(llm_zero),
        audio_cutter=_FakeCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook_srv.notifier,
        storage=storage,
        clock=clock,
        quota_pacer=pacer,
    )
    worker = PipelineWorker(
        service=service,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        webhook_notifier=webhook_srv.notifier,
    )
    await worker.start()
    client_z: httpx.AsyncClient | None = None
    try:
        # Проверяем ветку PostgresQuotaStore при effective_rpd == 0 (try_acquire + reserve).
        pg_store = PostgresQuotaStore(session_factory, clock=clock)
        zero_policy = QuotaPacingPolicy(
            limits={
                QuotaScope("default", "google/gemini-2.5-flash"): QuotaGroupLimit(
                    rpm=5, tpm=250_000, rpd=0, max_inflight=1
                )
            }
        )
        zero_scope = zero_policy.resolve_scope("google/gemini-2.5-flash")
        pg_acq = await pg_store.try_acquire(
            scope=zero_scope,
            model="google/gemini-2.5-flash",
            holder_id="w-zero",
            policy=zero_policy,
            permit_ttl_s=60.0,
            now=clock(),
        )
        assert pg_acq.granted is False
        assert pg_acq.reason == "rpd_zero_limit"
        pg_res = await pg_store.reserve_task_budget(
            scope=zero_scope,
            task_id="pg-zero-task",
            required_requests=1,
            policy=zero_policy,
            now=clock(),
        )
        assert pg_res.granted is False
        assert pg_res.reason == "rpd_zero_limit"

        # Clean up earlier stagger tasks so recover_once targets tid_dl directly.
        for tid in ids:
            await repo.delete(tid)
        await worker.recover_once()
        failed_dl = await repo.get(tid_dl)
        assert failed_dl is not None
        assert failed_dl.status == TaskStatus.FAILED
        assert failed_dl.error_code == ErrorCode.RATE_LIMIT
        assert failed_dl.usage["transcribe"]["audio_seconds"] == 180
        dl_hooks = [d[0] for d in webhook_srv.deliveries if d[0]["task_id"] == tid_dl]
        assert len(dl_hooks) == 1
        assert dl_hooks[0]["status"] == "failed"
        assert dl_hooks[0]["error_code"] == "rate_limit"

        # 3) Zero-limit fails immediately (INTERNAL, never WAITING_QUOTA).
        zero_tid, client_z, _ = await _submit_via_api(
            repo=repo,
            storage=storage,
            work_dir=work_dir,
            worker=worker,
            files={"audio": ("zero.mp3", b"zero-audio", "audio/mpeg")},
        )
        await worker._queue.join()
        zero_row = await repo.get(zero_tid)
        assert zero_row.status == TaskStatus.FAILED
        assert zero_row.error_code == ErrorCode.INTERNAL
        assert zero_row.defer_count == 0

        # 4) Invalid key (auth_error) fails immediately (INTERNAL, never WAITING_QUOTA).
        llm_zero._zero_limit_on.clear()
        llm_zero._auth_fail_on.add(("split_topics", "lecture"))
        resp_auth = await client_z.post(
            "/api/v1/tasks",
            files={"audio": ("auth.mp3", b"auth-audio", "audio/mpeg")},
        )
        assert resp_auth.status_code == 200
        auth_tid = resp_auth.json()["task_id"]
        await worker._queue.join()
        auth_row = await repo.get(auth_tid)
        assert auth_row.status == TaskStatus.FAILED
        assert auth_row.error_code == ErrorCode.INTERNAL
        assert auth_row.defer_count == 0
    finally:
        if client_z is not None:
            await client_z.aclose()
        await worker.stop()
        await llm_zero.aclose()
        await pacer.aclose()
        await webhook_srv.aclose()


async def test_delete_during_waiting_quota_and_rollback_with_queued_waiting_tasks(pg_minio_env):
    repo, storage, session_factory, work_dir = pg_minio_env
    clock = _MutableClock(datetime(2026, 12, 15, 22, 0, tzinfo=UTC))
    reset_at = next_pacific_midnight_utc(clock())
    webhook_srv = _RecordingWebhookServer()

    # Step A: Defer two tasks via real RPD.
    pacer1 = _make_pacer(session_factory, clock)
    llm1 = _QuotaBackedScriptedLlm(
        pacer=pacer1,
        clock=clock,
        rpd_fail_on={("render", "section:1")},
        allow_after=reset_at,
    )
    service1 = PipelineService(
        repository=repo,
        transcriber=_FakeTranscriber(),
        structurizer=_make_structurizer(llm1),
        audio_cutter=_FakeCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook_srv.notifier,
        storage=storage,
        clock=clock,
        quota_pacer=pacer1,
    )
    worker1 = PipelineWorker(
        service=service1,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        webhook_notifier=webhook_srv.notifier,
    )
    await worker1.start()
    try:
        del_tid, client, _ = await _submit_via_api(
            repo=repo,
            storage=storage,
            work_dir=work_dir,
            worker=worker1,
            files={"audio": ("to_delete.mp3", b"del-audio", "audio/mpeg")},
        )
        keep_resp = await client.post(
            "/api/v1/tasks",
            files={"audio": ("to_keep.mp3", b"keep-audio", "audio/mpeg")},
        )
        assert keep_resp.status_code == 200
        keep_tid = keep_resp.json()["task_id"]
        await worker1._queue.join()

        assert (await repo.get(del_tid)).status == TaskStatus.WAITING_QUOTA
        assert (await repo.get(keep_tid)).status == TaskStatus.WAITING_QUOTA

        # DELETE during WAITING_QUOTA -> 204, removes DB row, local scratch, and MinIO prefixes.
        del_resp = await client.delete(f"/api/v1/tasks/{del_tid}")
        assert del_resp.status_code == 204
        assert await repo.get(del_tid) is None
        assert not (work_dir / del_tid).exists()
        assert await storage.list_keys(f"tasks/{del_tid}/") == []
        assert await storage.list_keys(f"results/{del_tid}/") == []
        await client.aclose()
    finally:
        await worker1.stop()
        await llm1.aclose()
        await pacer1.aclose()

    # Step B: Rollback mode (TASK_QUOTA_DEFER_ENABLED=False) after reset!
    # - Deleted task never wakes up or reappears.
    # - Already-deferred keep_tid completes cleanly to DONE.
    # - New task hitting RPD fails immediately with RATE_LIMIT (new deferrals disabled).
    clock.now = reset_at + timedelta(seconds=1)
    pacer2 = _make_pacer(session_factory, clock)
    llm2 = _QuotaBackedScriptedLlm(pacer=pacer2, clock=clock, allow_after=reset_at)
    service2 = PipelineService(
        repository=repo,
        transcriber=_FakeTranscriber(),
        structurizer=_make_structurizer(llm2),
        audio_cutter=_FakeCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook_srv.notifier,
        storage=storage,
        clock=clock,
        quota_defer_enabled=False,
        quota_pacer=pacer2,
    )
    worker2 = PipelineWorker(
        service=service2,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        webhook_notifier=webhook_srv.notifier,
    )
    await worker2.start()
    try:
        recovered = await worker2.recover_once()
        assert recovered == 1
        await worker2._queue.join()

        # Deleted task stays gone!
        assert await repo.get(del_tid) is None
        assert await storage.list_keys(f"tasks/{del_tid}/") == []
        assert await storage.list_keys(f"results/{del_tid}/") == []

        # Existing waiting task finished to DONE under rollback worker!
        done_keep = await repo.get(keep_tid)
        assert done_keep is not None
        assert done_keep.status == TaskStatus.DONE
        keep_hooks = [d[0] for d in webhook_srv.deliveries if d[0]["task_id"] == keep_tid]
        assert len(keep_hooks) == 1
        assert keep_hooks[0]["status"] == "done"

        # New task hitting RPD under quota_defer_enabled=False fails immediately with RATE_LIMIT.
        llm2._allow_after = clock() + timedelta(hours=12)
        llm2._rpd_fail_on.add(("split_topics", "lecture"))
        new_tid, client2, _ = await _submit_via_api(
            repo=repo,
            storage=storage,
            work_dir=work_dir,
            worker=worker2,
            files={"audio": ("rollback_new.mp3", b"new-audio", "audio/mpeg")},
        )
        await client2.aclose()
        await worker2._queue.join()
        failed_new = await repo.get(new_tid)
        assert failed_new is not None
        assert failed_new.status == TaskStatus.FAILED
        assert failed_new.error_code == ErrorCode.RATE_LIMIT
        assert failed_new.defer_count == 0
    finally:
        await worker2.stop()
        await llm2.aclose()
        await pacer2.aclose()
        await webhook_srv.aclose()
