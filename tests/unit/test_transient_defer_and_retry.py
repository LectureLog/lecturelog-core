from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import openai
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.worker import (
    TERMINAL_MARKER,
    PipelineWorker,
    WorkDirSweeper,
    write_terminal_marker,
)
from lecturelog.domain.enums import ErrorCode, PipelineStage, TaskStatus
from lecturelog.domain.exceptions import (
    LlmCallError,
    LlmOutputError,
    TaskDeferredForQuota,
    TaskOwnershipLost,
)
from lecturelog.domain.media_source import AudioSource
from lecturelog.domain.models import Section, Task, TaskLease
from lecturelog.domain.ports import (
    Exporter,
    ExportResult,
    MediaCutter,
    Storage,
    Structurizer,
    TaskRepository,
    Transcriber,
)
from lecturelog.domain.slides import StructurizeContext, StructurizeResult
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.llm.llm_client import ByokPolicyViolationError
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory
from lecturelog.infrastructure.persistence.orm import Base
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer


class _InMemoryStorage(Storage):
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    async def upload_file(self, local_path: Path, key: str) -> None:
        self.objects[key] = local_path.read_bytes()

    async def download_file(self, key: str, local_path: Path) -> None:
        if key not in self.objects:
            raise FileNotFoundError(key)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(self.objects[key])

    async def presigned_put(self, key: str, expires_in: int | None = None) -> str | None:
        return None

    async def presigned_get(
        self,
        key: str,
        expires_in: int | None = None,
        download_filename: str | None = None,
        content_type: str | None = None,
    ) -> str | None:
        return None

    async def delete_prefix(self, prefix: str) -> None:
        for key in [k for k in self.objects if k.startswith(prefix)]:
            self.objects.pop(key, None)

    async def list_keys(self, prefix: str) -> list[str]:
        return sorted(k for k in self.objects if k.startswith(prefix))


class _MutableClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 16, 10, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


def _make_manifest(task_id: str, media_bytes: bytes = b"audio-bytes") -> dict:
    return {
        "schema_version": 1,
        "source_kind": "audio",
        "media_kind": "audio",
        "slides_mode": "none",
        "no_slides": False,
        "media_artifact": {
            "key": f"tasks/{task_id}/inputs/media/lecture.mp3",
            "filename": "lecture.mp3",
            "sha256": hashlib.sha256(media_bytes).hexdigest(),
            "size_bytes": len(media_bytes),
        },
    }


def _make_16_section_srt() -> tuple[str, list[dict[str, str]], list[dict[str, str]]]:
    cues: list[str] = []
    sections: list[dict[str, str]] = []
    for idx in range(16):
        start_s = idx * 10
        end_s = (idx + 1) * 10
        s_str = f"00:{start_s // 60:02d}:{start_s % 60:02d}"
        e_str = f"00:{end_s // 60:02d}:{end_s % 60:02d}"
        cues.append(
            f"{idx + 1}\n{s_str},000 --> {e_str},000\n"
            f"Раздел {idx + 1}: подробный материал лекции про тему номер {idx + 1}.\n"
        )
        sections.append({"title": f"Раздел {idx + 1}", "start": s_str, "end": e_str})
    topics = [{"title": "Полная лекция", "start": "00:00:00", "end": "00:02:40"}]
    return "\n".join(cues), topics, sections


class _StubTranscriber(Transcriber):
    def __init__(self, srt_text: str | None = None) -> None:
        self._settings = {"provider": "groq", "model": "whisper-large-v3"}
        self._srt_text = srt_text or "1\n00:00:00,000 --> 00:00:10,000\nПривет\n"
        self.calls = 0

    async def transcribe(self, audio_path, output_dir, on_progress=None, on_usage=None) -> Path:
        self.calls += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        srt = output_dir / "transcript.srt"
        srt.write_text(self._srt_text, encoding="utf-8")
        if on_usage:
            await on_usage({"audio_seconds": 160, "provider": "groq", "model": "whisper-large-v3"})
        return srt


class _StubStructurizer(Structurizer):
    def __init__(self, handler) -> None:
        self._handler = handler

    async def structurize(
        self,
        srt_path,
        slide_assets,
        context: StructurizeContext,
        output_dir,
        on_progress=None,
        on_usage=None,
    ) -> StructurizeResult:
        return await self._handler(srt_path, output_dir, on_progress, on_usage)


class _StubCutter(MediaCutter):
    async def cut(self, source_path, sections: list[Section], output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        out = []
        for idx, _sec in enumerate(sections, start=1):
            p = output_dir / f"s{idx:02d}.mp3"
            p.write_bytes(f"clip-{idx}".encode())
            out.append(p)
        return out


class _StubExporter(Exporter):
    async def export(
        self, topics, media_fragments, slide_assets, slide_placements, output_dir, media_kind
    ) -> ExportResult:
        root = output_dir / "output"
        root.mkdir(parents=True, exist_ok=True)
        (root / "notes.md").write_text("# Notes\n", encoding="utf-8")
        media_targets = []
        for idx, frag in enumerate(media_fragments, start=1):
            dst = root / f"s{idx:02d}.mp3"
            dst.write_bytes(frag.read_bytes())
            media_targets.append(dst)
        return ExportResult(output_root=root, media_targets=media_targets, slide_targets={})


class _Scripted16SectionLlm:
    """Симулятор LLM для сценария 15/16 разделов с падением на 16-м (section:15)."""

    def __init__(
        self,
        *,
        topics: list[dict[str, str]],
        sections: list[dict[str, str]],
        fail_section_15_times: int,
        error_factory,
    ) -> None:
        self._topics = topics
        self._sections = sections
        self._remaining_failures = fail_section_15_times
        self._error_factory = error_factory
        self.calls: list[tuple[str, str]] = []

    async def call(
        self,
        prompt: str,
        models: list[str],
        images=None,
        *,
        on_usage=None,
        stage=None,
        work_unit=None,
        **kwargs,
    ) -> str:
        from lecturelog.infrastructure.llm.telemetry import current_operation

        op = current_operation()
        st = (op.stage if op is not None else stage) or "unknown"
        wu = (op.work_unit if op is not None else work_unit) or "unknown"
        self.calls.append((st, wu))

        if st == "render" and wu == "section:15" and self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise self._error_factory()

        if on_usage is not None:
            res = on_usage({"model": models[0], "prompt": 50, "output": 25})
            if res is not None:
                await res

        if st == "split_topics":
            return json.dumps(self._topics, ensure_ascii=False)
        if st == "subsplit":
            return json.dumps(self._sections, ensure_ascii=False)
        if st == "render":
            return f"Конспект {wu}: подробное содержание раздела."
        return "{}"


@pytest.fixture
async def repo(tmp_path: Path):
    pg_url = os.environ.get("TEST_PG_URL")
    if pg_url:
        engine = make_engine(pg_url)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = make_session_factory(engine)
        async with factory() as session:
            await session.execute(text("DELETE FROM task_checkpoints"))
            await session.execute(text("DELETE FROM tasks"))
            await session.commit()
        yield PostgresTaskRepository(session_factory=factory)
        await engine.dispose()
        return

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'tasks.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield PostgresTaskRepository(session_factory=factory)
    await engine.dispose()


def _make_api_app(repo, storage, worker, work_dir: Path):
    app = create_app()
    app.dependency_overrides[deps.get_repository] = lambda: repo
    app.dependency_overrides[deps.get_storage] = lambda: storage
    app.dependency_overrides[deps.get_worker] = lambda: worker
    app.dependency_overrides[deps.get_work_dir] = lambda: work_dir
    app.state.frames_provider_factory = None
    return app


def test_task_repository_port_requires_retry_failed_task():
    class IncompleteRepo(TaskRepository):
        async def create(self, task): ...
        async def get(self, task_id): ...
        async def update(self, task): ...
        async def try_claim(self, *a, **kw): ...
        async def claim_next_recoverable(self, *a, **kw): ...
        async def renew_lease(self, *a, **kw): ...
        async def is_lease_active(self, *a, **kw): ...
        async def update_fenced(self, *a, **kw): ...
        async def defer_for_quota_fenced(self, *a, **kw): ...
        async def release_lease(self, *a, **kw): ...
        async def mark_deleting(self, *a, **kw): ...
        async def mark_stale_as_interrupted(self, *a, **kw): ...
        async def delete(self, task_id): ...

    with pytest.raises(TypeError):
        IncompleteRepo()


# ── Part A: Transient LlmCallError auto-defer ─────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc_to_raise,expected_reason",
    [
        (
            LlmCallError(
                "503 overloaded", outcome="upstream_unavailable", quota_kind="upstream_5xx"
            ),
            "transient_upstream_unavailable",
        ),
        (
            LlmCallError("504 gateway timeout", outcome="gateway_timeout", indeterminate=True),
            "transient_gateway_timeout",
        ),
        (
            LlmCallError("request timeout", outcome="timeout", indeterminate=True),
            "transient_timeout",
        ),
        (
            LlmCallError("network drop", outcome="network_error", indeterminate=True),
            "transient_network_error",
        ),
        (
            LlmCallError("deadline on 503", outcome="deadline_expired", quota_kind="upstream_5xx"),
            "transient_upstream_unavailable",
        ),
        (
            LlmCallError("deadline on timeout", outcome="deadline_expired", indeterminate=True),
            "transient_timeout",
        ),
        (
            BaseExceptionGroup(
                "render group",
                [LlmCallError("503", outcome="upstream_unavailable", quota_kind="upstream_5xx")],
            ),
            "transient_upstream_unavailable",
        ),
    ],
)
async def test_transient_llm_error_defers_with_pause_and_no_failed_webhook(
    repo, tmp_path: Path, exc_to_raise, expected_reason: str
):
    clock = _MutableClock()
    task_id = "1" * 32
    manifest = _make_manifest(task_id)
    audio_file = tmp_path / "lecture.mp3"
    audio_file.write_bytes(b"audio-bytes")
    await repo.create(Task(task_id=task_id, source_kind="audio", input_manifest=manifest))
    claimed = await repo.try_claim(
        task_id,
        "worker-1",
        timedelta(seconds=60),
        now=clock(),
        default_deadline=timedelta(hours=48),
    )
    assert claimed is not None

    webhook = AsyncMock()
    pacer = AsyncMock()
    pacer.release_task_reservation = AsyncMock(return_value=1)
    heartbeat_stopped = False

    async def stop_hb():
        nonlocal heartbeat_stopped
        heartbeat_stopped = True

    async def fail_structurize(srt_path, output_dir, on_progress, on_usage):
        if on_progress:
            await on_progress(75)
        if on_usage:
            await on_usage(
                {
                    "provider": "gemini",
                    "model": "google/gemini-2.5-flash",
                    "prompt": 80,
                    "output": 20,
                }
            )
        raise exc_to_raise

    service = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_StubStructurizer(fail_structurize),
        audio_cutter=_StubCutter(),
        exporter=_StubExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        clock=clock,
        quota_pacer=pacer,
        transient_defer_max_attempts=2,
        transient_defer_base_delay=timedelta(seconds=60),
    )
    lease = TaskLease(
        task_id=task_id,
        owner_id="worker-1",
        lease_token=claimed.lease_token,
        lease_expires_at=claimed.lease_expires_at,
        attempt_count=claimed.attempt_count,
        deadline_at=claimed.deadline_at,
    )

    with pytest.raises(TaskDeferredForQuota) as exc_info:
        await service.run(
            claimed,
            AudioSource(path=audio_file),
            None,
            tmp_path / task_id,
            lease=lease,
            on_terminal_persisted=stop_hb,
        )

    assert exc_info.value.reason == expected_reason
    assert exc_info.value.defer_count == 1
    assert heartbeat_stopped is True
    webhook.notify.assert_not_awaited()
    pacer.release_task_reservation.assert_awaited_with(task_id=task_id)

    stored = await repo.get(task_id)
    assert stored is not None
    assert stored.status == TaskStatus.WAITING_QUOTA
    assert stored.defer_reason == expected_reason
    assert stored.defer_count == 1
    assert stored.next_retry_at == clock() + timedelta(seconds=60)
    assert stored.error is None
    assert stored.error_code is None
    assert stored.owner_id is None
    assert stored.progress_pct > 0
    assert stored.usage.get("transcribe", {}).get("audio_seconds") == 160


@pytest.mark.asyncio
async def test_transient_defer_is_bounded_and_fails_with_single_webhook_when_exhausted(
    repo, tmp_path: Path
):
    clock = _MutableClock()
    task_id = "2" * 32
    manifest = _make_manifest(task_id)
    audio_file = tmp_path / "lecture.mp3"
    audio_file.write_bytes(b"audio-bytes")
    await repo.create(Task(task_id=task_id, source_kind="audio", input_manifest=manifest))

    webhook = AsyncMock()

    async def always_503(srt_path, output_dir, on_progress, on_usage):
        raise LlmCallError(
            "503 overloaded", outcome="upstream_unavailable", quota_kind="upstream_5xx"
        )

    service = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_StubStructurizer(always_503),
        audio_cutter=_StubCutter(),
        exporter=_StubExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        clock=clock,
        transient_defer_max_attempts=2,
        transient_defer_base_delay=timedelta(seconds=60),
    )

    # Attempt 1 -> defer #1 (+60s)
    c1 = await repo.try_claim(
        task_id, "w1", timedelta(seconds=60), now=clock(), default_deadline=timedelta(hours=48)
    )
    assert c1 is not None
    with pytest.raises(TaskDeferredForQuota) as d1:
        await service.run(
            c1,
            AudioSource(path=audio_file),
            None,
            tmp_path / task_id,
            lease=TaskLease(
                task_id, "w1", c1.lease_token, c1.lease_expires_at, c1.attempt_count, c1.deadline_at
            ),
        )
    assert d1.value.defer_count == 1
    assert d1.value.next_retry_at == clock() + timedelta(seconds=60)
    webhook.notify.assert_not_awaited()

    # Attempt 2 (after +60s) -> defer #2 (+120s)
    clock.advance(seconds=60)
    c2 = await repo.claim_next_recoverable("w1", timedelta(seconds=60), now=clock())
    assert c2 is not None
    with pytest.raises(TaskDeferredForQuota) as d2:
        await service.run(
            c2,
            AudioSource(path=audio_file),
            None,
            tmp_path / task_id,
            lease=TaskLease(
                task_id, "w1", c2.lease_token, c2.lease_expires_at, c2.attempt_count, c2.deadline_at
            ),
        )
    assert d2.value.defer_count == 2
    assert d2.value.next_retry_at == clock() + timedelta(seconds=120)
    webhook.notify.assert_not_awaited()

    # Attempt 3 (after +120s) -> exhausted -> FAILED + exactly 1 webhook!
    clock.advance(seconds=120)
    c3 = await repo.claim_next_recoverable("w1", timedelta(seconds=60), now=clock())
    assert c3 is not None
    with pytest.raises(LlmCallError):
        await service.run(
            c3,
            AudioSource(path=audio_file),
            None,
            tmp_path / task_id,
            lease=TaskLease(
                task_id, "w1", c3.lease_token, c3.lease_expires_at, c3.attempt_count, c3.deadline_at
            ),
        )

    final_row = await repo.get(task_id)
    assert final_row is not None
    assert final_row.status == TaskStatus.FAILED
    assert final_row.error_code == ErrorCode.RATE_LIMIT
    assert final_row.defer_count == 2
    webhook.notify.assert_awaited_once()
    assert webhook.notify.await_args.args[1] == TaskStatus.FAILED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc_to_raise",
    [
        LlmCallError("bad key", outcome="auth_error", quota_kind="byok_auth"),
        LlmCallError("zero rpd", outcome="rpd_zero_limit", quota_kind="rpd_zero_limit"),
        ByokPolicyViolationError("shared capacity"),
        LlmOutputError("bad schema"),
        ValueError("validation error"),
        LlmCallError("oversized", outcome="tpm_oversized"),
        LlmCallError("bad json", outcome="invalid_json"),
        LlmCallError("length", outcome="length_limit"),
        LlmCallError("deadline before send", outcome="deadline_expired", indeterminate=False),
        openai.PermissionDeniedError(
            "forbidden",
            response=httpx.Response(
                403, request=httpx.Request("POST", "https://openrouter.ai/api/v1")
            ),
            body=None,
        ),
        BaseExceptionGroup(
            "mixed",
            [
                LlmCallError("503", outcome="upstream_unavailable", quota_kind="upstream_5xx"),
                LlmCallError("bad key", outcome="auth_error", quota_kind="byok_auth"),
            ],
        ),
    ],
)
async def test_non_transient_errors_never_defer(repo, tmp_path: Path, exc_to_raise):
    clock = _MutableClock()
    task_id = "3" * 32
    manifest = _make_manifest(task_id)
    audio_file = tmp_path / "lecture.mp3"
    audio_file.write_bytes(b"audio-bytes")
    await repo.create(Task(task_id=task_id, source_kind="audio", input_manifest=manifest))
    claimed = await repo.try_claim(task_id, "w1", timedelta(seconds=60), now=clock())
    assert claimed is not None

    webhook = AsyncMock()

    async def fail_fn(*_a):
        raise exc_to_raise

    service = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_StubStructurizer(fail_fn),
        audio_cutter=_StubCutter(),
        exporter=_StubExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        clock=clock,
    )

    expected_errors = (
        LlmCallError,
        ByokPolicyViolationError,
        LlmOutputError,
        ValueError,
        openai.PermissionDeniedError,
    )
    with pytest.raises(expected_errors):
        await service.run(
            claimed,
            AudioSource(path=audio_file),
            None,
            tmp_path / task_id,
            lease=TaskLease(
                task_id,
                "w1",
                claimed.lease_token,
                claimed.lease_expires_at,
                claimed.attempt_count,
                claimed.deadline_at,
            ),
        )

    stored = await repo.get(task_id)
    assert stored is not None
    assert stored.status == TaskStatus.FAILED
    assert stored.defer_count == 0
    webhook.notify.assert_awaited_once()


@pytest.mark.asyncio
async def test_transient_error_without_manifest_does_not_defer(repo, tmp_path: Path):
    clock = _MutableClock()
    task_id = "4" * 32
    audio_file = tmp_path / "lecture.mp3"
    audio_file.write_bytes(b"audio-bytes")
    await repo.create(Task(task_id=task_id, source_kind="audio", input_manifest=None))
    claimed = await repo.try_claim(task_id, "w1", timedelta(seconds=60), now=clock())
    assert claimed is not None

    async def fail_503(*_a):
        raise LlmCallError("503", outcome="upstream_unavailable", quota_kind="upstream_5xx")

    service = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_StubStructurizer(fail_503),
        audio_cutter=_StubCutter(),
        exporter=_StubExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        clock=clock,
    )
    with pytest.raises(LlmCallError):
        await service.run(
            claimed,
            AudioSource(path=audio_file),
            None,
            tmp_path / task_id,
            lease=TaskLease(
                task_id,
                "w1",
                claimed.lease_token,
                claimed.lease_expires_at,
                claimed.attempt_count,
                claimed.deadline_at,
            ),
        )

    stored = await repo.get(task_id)
    assert stored is not None
    assert stored.status == TaskStatus.FAILED


@pytest.mark.asyncio
async def test_transient_defer_respects_fencing_on_ownership_loss(repo, tmp_path: Path):
    clock = _MutableClock()
    task_id = "5" * 32
    manifest = _make_manifest(task_id)
    audio_file = tmp_path / "lecture.mp3"
    audio_file.write_bytes(b"audio-bytes")
    await repo.create(Task(task_id=task_id, source_kind="audio", input_manifest=manifest))
    claimed = await repo.try_claim(task_id, "w1", timedelta(seconds=60), now=clock())
    assert claimed is not None

    # Another worker steals after lease expiry before w1 tries to defer.
    stolen = await repo.claim_next_recoverable(
        "w2", timedelta(seconds=60), now=clock() + timedelta(seconds=120)
    )
    assert stolen is not None and stolen.owner_id == "w2"

    async def fail_503(*_a):
        raise LlmCallError("503", outcome="upstream_unavailable", quota_kind="upstream_5xx")

    service = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_StubStructurizer(fail_503),
        audio_cutter=_StubCutter(),
        exporter=_StubExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        clock=clock,
    )
    with pytest.raises(TaskOwnershipLost):
        await service.run(
            claimed,
            AudioSource(path=audio_file),
            None,
            tmp_path / task_id,
            lease=TaskLease(
                task_id,
                "w1",
                claimed.lease_token,
                claimed.lease_expires_at,
                claimed.attempt_count,
                claimed.deadline_at,
            ),
        )

    stored = await repo.get(task_id)
    assert stored is not None
    assert stored.owner_id == "w2"
    assert stored.status == TaskStatus.PROCESSING


@pytest.mark.asyncio
async def test_section_15_of_16_timeout_auto_defers_and_resumes_generating_only_16(
    repo, tmp_path: Path
):
    """Регрессия 15/16: таймаут (indeterminate=True) на последнем разделе 16 -> WAITING_QUOTA ->
    после паузы и потери work_dir генерируется ТОЛЬКО 16-й раздел (0 повторов STT/плана/1..15)."""
    clock = _MutableClock()
    srt_text, topics, sections = _make_16_section_srt()
    storage = _InMemoryStorage()
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    task_id = "a" * 32
    manifest = _make_manifest(task_id, b"audio-16")
    storage.objects[manifest["media_artifact"]["key"]] = b"audio-16"
    await repo.create(Task(task_id=task_id, source_kind="audio", input_manifest=manifest))

    webhook = AsyncMock()
    transcriber = _StubTranscriber(srt_text)
    llm = _Scripted16SectionLlm(
        topics=topics,
        sections=sections,
        fail_section_15_times=1,
        error_factory=lambda: LlmCallError(
            "request timeout on section 16",
            outcome="timeout",
            attempts_used=3,
            indeterminate=True,
        ),
    )
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=["google/gemini-2.5-flash"],
        subsplit_models=["google/gemini-2.5-flash"],
        render_models=["google/gemini-2.5-flash"],
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
    )
    service = PipelineService(
        repository=repo,
        transcriber=transcriber,
        structurizer=structurizer,
        audio_cutter=_StubCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        storage=storage,
        clock=clock,
        transient_defer_max_attempts=2,
        transient_defer_base_delay=timedelta(seconds=60),
    )
    worker = PipelineWorker(
        service=service,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        webhook_notifier=webhook,
        owner_id="worker-a",
    )
    await worker.start()
    try:
        assert await worker.recover_once() == 1
        await worker._queue.join()

        deferred = await repo.get(task_id)
        assert deferred is not None
        assert deferred.status == TaskStatus.WAITING_QUOTA
        assert deferred.defer_reason == "transient_timeout"
        assert deferred.defer_count == 1
        assert deferred.checkpoints is not None
        assert len(deferred.checkpoints.get("rendered_sections", {})) == 15
        assert deferred.checkpoints.get("indeterminate_units", {}) == {}
        assert not (work_dir / task_id / TERMINAL_MARKER).exists()
        webhook.notify.assert_not_awaited()

        # Wipe local scratch completely, reset call log, advance past pause.
        shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        llm.calls.clear()
        transcriber.calls = 0

        # Before pause -> 0 claims.
        clock.advance(seconds=30)
        assert await worker.recover_once() == 0

        # After pause -> wakes up and generates ONLY section:15!
        clock.advance(seconds=35)
        assert await worker.recover_once() == 1
        await worker._queue.join()

        assert transcriber.calls == 0
        assert llm.calls == [("render", "section:15")]

        done = await repo.get(task_id)
        assert done is not None
        assert done.status == TaskStatus.DONE
        assert done.result_path is not None
        webhook.notify.assert_awaited_once()
        assert webhook.notify.await_args.args[1] == TaskStatus.DONE
    finally:
        await worker.stop()


# ── Part B: POST /api/v1/tasks/{task_id}/retry ────────────────────────────────


@pytest.mark.asyncio
async def test_retry_api_status_codes_404_409_410_and_200(repo, tmp_path: Path):
    storage = _InMemoryStorage()
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    triggered = 0

    class _WorkerStub:
        def trigger_recovery(self):
            nonlocal triggered
            triggered += 1

    app = _make_api_app(repo, storage, _WorkerStub(), work_dir)
    now = datetime.now(UTC)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # 404: missing
        r_missing = await client.post("/api/v1/tasks/missing-id/retry")
        assert r_missing.status_code == 404

        # 404: soft-deleted
        del_id = "d" * 32
        await repo.create(
            Task(
                task_id=del_id,
                source_kind="audio",
                status=TaskStatus.FAILED,
                input_manifest=_make_manifest(del_id),
            )
        )
        await repo.mark_deleting(del_id, now=now)
        assert (await client.post(f"/api/v1/tasks/{del_id}/retry")).status_code == 404

        # 409: PENDING, PROCESSING, WAITING_QUOTA, DONE
        for idx, st in enumerate(
            (TaskStatus.PENDING, TaskStatus.PROCESSING, TaskStatus.WAITING_QUOTA, TaskStatus.DONE)
        ):
            tid = f"{idx}" * 32
            await repo.create(Task(task_id=tid, source_kind="audio", status=st))
            resp = await client.post(f"/api/v1/tasks/{tid}/retry")
            assert resp.status_code == 409, (st, resp.status_code, resp.text)

        # 409: FAILED with active lease
        leased_id = "e" * 32
        m_leased = _make_manifest(leased_id)
        storage.objects[m_leased["media_artifact"]["key"]] = b"audio-bytes"
        await repo.create(
            Task(
                task_id=leased_id,
                source_kind="audio",
                status=TaskStatus.FAILED,
                input_manifest=m_leased,
                owner_id="active-worker",
                lease_token=5,
                lease_expires_at=now + timedelta(minutes=5),
            )
        )
        assert (await client.post(f"/api/v1/tasks/{leased_id}/retry")).status_code == 409

        # 410: legacy FAILED (no manifest)
        leg_id = "f" * 32
        await repo.create(
            Task(task_id=leg_id, source_kind="audio", status=TaskStatus.FAILED, input_manifest=None)
        )
        assert (await client.post(f"/api/v1/tasks/{leg_id}/retry")).status_code == 410

        # 410: legacy INTERRUPTED (no manifest)
        int_id = "9" * 32
        await repo.create(
            Task(
                task_id=int_id,
                source_kind="audio",
                status=TaskStatus.INTERRUPTED,
                input_manifest=None,
            )
        )
        assert (await client.post(f"/api/v1/tasks/{int_id}/retry")).status_code == 410

        # 410: invalid manifest
        bad_id = "8" * 32
        await repo.create(
            Task(
                task_id=bad_id,
                source_kind="audio",
                status=TaskStatus.FAILED,
                input_manifest={"schema_version": 999},
            )
        )
        assert (await client.post(f"/api/v1/tasks/{bad_id}/retry")).status_code == 410

        # 410: valid manifest in DB, but durable input object already swept from storage!
        swept_id = "7" * 32
        await repo.create(
            Task(
                task_id=swept_id,
                source_kind="audio",
                status=TaskStatus.FAILED,
                input_manifest=_make_manifest(swept_id),
            )
        )
        assert (await client.post(f"/api/v1/tasks/{swept_id}/retry")).status_code == 410

        # 200: valid FAILED task with expired timers, usage, checkpoints, marker
        ok_id = "c" * 32
        ok_manifest = _make_manifest(ok_id)
        storage.objects[ok_manifest["media_artifact"]["key"]] = b"audio-bytes"
        ok_work = work_dir / ok_id
        ok_work.mkdir(parents=True, exist_ok=True)
        write_terminal_marker(ok_work, TaskStatus.FAILED)
        await repo.create(
            Task(
                task_id=ok_id,
                source_kind="audio",
                status=TaskStatus.FAILED,
                stage=PipelineStage.STRUCTURIZE,
                progress_pct=88,
                error="503 boom",
                error_code=ErrorCode.RATE_LIMIT,
                usage={"transcribe": {"audio_seconds": 600, "provider": "groq"}},
                input_manifest=ok_manifest,
                checkpoints={
                    "schema_version": 1,
                    "rendered_sections": {"0": {"section_index": 0}},
                    "indeterminate_units": {"render:section:15": {"attempts": 3}},
                },
                lease_token=4,
                attempt_count=3,
                deadline_at=now - timedelta(hours=1),
                defer_reason="transient_upstream_unavailable",
                deferred_quota_scope="default:flash",
                next_retry_at=now - timedelta(minutes=10),
                defer_count=2,
                first_deferred_at=now - timedelta(hours=50),
                wait_deadline_at=now - timedelta(hours=2),
            )
        )
        r_ok = await client.post(f"/api/v1/tasks/{ok_id}/retry")
        assert r_ok.status_code == 200
        assert r_ok.json() == {"task_id": ok_id}
        assert triggered == 1
        assert not (ok_work / TERMINAL_MARKER).exists()

        row = await repo.get(ok_id)
        assert row is not None
        assert row.status == TaskStatus.PENDING
        assert row.stage == PipelineStage.STRUCTURIZE
        assert row.progress_pct == 88
        assert row.usage == {"transcribe": {"audio_seconds": 600, "provider": "groq"}}
        assert row.checkpoints == {
            "schema_version": 1,
            "rendered_sections": {"0": {"section_index": 0}},
            "indeterminate_units": {},
        }
        assert row.error is None
        assert row.error_code is None
        assert row.result_path is None
        assert row.owner_id is None
        assert row.lease_expires_at is None
        assert row.lease_token == 5
        assert row.attempt_count == 3
        assert row.deadline_at is None
        assert row.defer_reason is None
        assert row.deferred_quota_scope is None
        assert row.next_retry_at is None
        assert row.defer_count == 0
        assert row.first_deferred_at is None
        assert row.wait_deadline_at is None

        # Sweeper sweeps expired FAILED leased_id, but must NOT touch retried PENDING ok_id!
        sweeper = WorkDirSweeper(
            repository=repo,
            work_root=work_dir,
            failed_retention=timedelta(seconds=0),
            clock=lambda: now + timedelta(hours=5),
            storage=storage,
        )
        sweep_res = await sweeper.sweep()
        assert sweep_res.deleted == 0
        assert ok_work.exists()
        assert sweep_res.artifacts_deleted == 1
        assert m_leased["media_artifact"]["key"] not in storage.objects
        assert ok_manifest["media_artifact"]["key"] in storage.objects

        # Second retry while PENDING -> 409!
        assert (await client.post(f"/api/v1/tasks/{ok_id}/retry")).status_code == 409


@pytest.mark.asyncio
async def test_retry_concurrent_race_allows_exactly_one_200_and_rest_409(repo, tmp_path: Path):
    storage = _InMemoryStorage()
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    task_id = "b" * 32
    manifest = _make_manifest(task_id)
    storage.objects[manifest["media_artifact"]["key"]] = b"audio-bytes"
    await repo.create(
        Task(
            task_id=task_id,
            source_kind="audio",
            status=TaskStatus.FAILED,
            error="503",
            error_code=ErrorCode.RATE_LIMIT,
            input_manifest=manifest,
        )
    )

    app = _make_api_app(repo, storage, object(), work_dir)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        responses = await asyncio.gather(
            *[client.post(f"/api/v1/tasks/{task_id}/retry") for _ in range(8)]
        )

    codes = sorted(r.status_code for r in responses)
    assert codes == [200] + [409] * 7
    ok_resp = next(r for r in responses if r.status_code == 200)
    assert ok_resp.json() == {"task_id": task_id}


@pytest.mark.asyncio
async def test_manual_retry_after_15_of_16_failure_generates_only_16_and_refreshes_deadlines(
    repo, tmp_path: Path
):
    """Регрессия 15/16 через POST /retry: исчерпание transient -> FAILED (с просроченными
    дедлайнами), ручной POST /retry -> один claim воркером, генерируется ТОЛЬКО 16-й раздел."""
    clock = _MutableClock()
    srt_text, topics, sections = _make_16_section_srt()
    storage = _InMemoryStorage()
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    task_id = "6" * 32
    manifest = _make_manifest(task_id, b"audio-retry-16")
    storage.objects[manifest["media_artifact"]["key"]] = b"audio-retry-16"
    await repo.create(Task(task_id=task_id, source_kind="audio", input_manifest=manifest))

    webhook = AsyncMock()
    transcriber = _StubTranscriber(srt_text)
    llm = _Scripted16SectionLlm(
        topics=topics,
        sections=sections,
        fail_section_15_times=2,  # Fails initial + 1st auto-defer -> FAILED (max_attempts=1)
        error_factory=lambda: LlmCallError(
            "503 unavailable on section 16",
            outcome="upstream_unavailable",
            attempts_used=3,
            indeterminate=True,
            quota_kind="upstream_5xx",
        ),
    )
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=["google/gemini-2.5-flash"],
        subsplit_models=["google/gemini-2.5-flash"],
        render_models=["google/gemini-2.5-flash"],
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
    )
    service = PipelineService(
        repository=repo,
        transcriber=transcriber,
        structurizer=structurizer,
        audio_cutter=_StubCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        storage=storage,
        clock=clock,
        transient_defer_max_attempts=1,
        transient_defer_base_delay=timedelta(seconds=60),
    )
    worker1 = PipelineWorker(
        service=service,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        webhook_notifier=webhook,
        owner_id="worker-1",
    )
    worker2 = PipelineWorker(
        service=service,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        webhook_notifier=webhook,
        owner_id="worker-2",
    )
    await worker1.start()
    await worker2.start()
    try:
        # Initial run -> 15/16 checkpointed, section 15 fails -> WAITING_QUOTA
        assert await worker1.recover_once() == 1
        await worker1._queue.join()
        assert (await repo.get(task_id)).status == TaskStatus.WAITING_QUOTA

        # Wakeup 1 -> section 15 fails again -> exhausted -> FAILED + 1 webhook
        clock.advance(seconds=65)
        assert await worker1.recover_once() == 1
        await worker1._queue.join()
        failed_row = await repo.get(task_id)
        assert failed_row is not None
        assert failed_row.status == TaskStatus.FAILED
        assert len(failed_row.checkpoints["rendered_sections"]) == 15
        assert webhook.notify.await_count == 1
        assert webhook.notify.await_args.args[1] == TaskStatus.FAILED

        # Advance clock past the original 48h deadlines to prove retry clears expired deadlines!
        clock.advance(hours=72)
        shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        llm.calls.clear()
        transcriber.calls = 0

        app = _make_api_app(repo, storage, worker1, work_dir)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            r_retry = await client.post(f"/api/v1/tasks/{task_id}/retry")
            assert r_retry.status_code == 200
            assert r_retry.json() == {"task_id": task_id}

        # Two workers race to claim -> exactly ONE wins, generates ONLY section:15!
        c1, c2 = await asyncio.gather(worker1.recover_once(), worker2.recover_once())
        assert c1 + c2 == 1
        await worker1._queue.join()
        await worker2._queue.join()

        assert transcriber.calls == 0
        assert llm.calls == [("render", "section:15")]

        done = await repo.get(task_id)
        assert done is not None
        assert done.status == TaskStatus.DONE
        assert done.error is None
        assert done.error_code is None
        assert done.result_path is not None
        assert done.usage.get("transcribe", {}).get("audio_seconds") == 160
        assert webhook.notify.await_count == 2
        assert webhook.notify.await_args.args[1] == TaskStatus.DONE
    finally:
        await worker1.stop()
        await worker2.stop()
