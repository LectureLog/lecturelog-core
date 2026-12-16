from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from lecturelog.api.routes import router
from lecturelog.api.schemas import TaskStatusResponse
from lecturelog.application.durable_inputs import sha256_file
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.use_cases.delete_task import DeleteTaskUseCase
from lecturelog.application.worker import (
    TERMINAL_MARKER,
    PipelineJob,
    PipelineWorker,
    WorkDirSweeper,
)
from lecturelog.config.settings import WorkerConfig
from lecturelog.domain.checkpoints import TaskCheckpoints, TranscriptCheckpointRef
from lecturelog.domain.durable_inputs import StoredArtifactRef
from lecturelog.domain.enums import ErrorCode, PipelineStage, TaskStatus
from lecturelog.domain.exceptions import LlmCallError, TaskDeferredForQuota, TaskOwnershipLost
from lecturelog.domain.media_source import AudioSource
from lecturelog.domain.models import Section, Task, Topic
from lecturelog.domain.ports import (
    Exporter,
    ExportResult,
    MediaCutter,
    Storage,
    Structurizer,
    Transcriber,
)
from lecturelog.domain.slides import StructurizeContext, StructurizeResult
from lecturelog.infrastructure.persistence.orm import Base
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.webhook.http_notifier import SIGNATURE_HEADER, HttpWebhookNotifier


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


class _StubTranscriber(Transcriber):
    async def transcribe(self, audio_path, output_dir, on_progress=None, on_usage=None) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        srt = output_dir / "transcript.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:05,000\nПривет\n", encoding="utf-8")
        if on_usage:
            await on_usage({"audio_seconds": 120, "provider": "groq", "model": "whisper-large-v3"})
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
    async def cut(self, source_path, sections, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        out = []
        for idx, _sec in enumerate(sections, start=1):
            p = output_dir / f"s{idx}.mp3"
            p.write_bytes(b"cut")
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
            dst = root / f"s{idx}.mp3"
            dst.write_bytes(frag.read_bytes())
            media_targets.append(dst)
        return ExportResult(output_root=root, media_targets=media_targets, slide_targets={})


def _make_manifest(task_id: str, media_bytes: bytes = b"audio") -> tuple[dict, str, int]:
    digest = hashlib.sha256(media_bytes).hexdigest()
    manifest = {
        "schema_version": 1,
        "source_kind": "audio",
        "media_kind": "audio",
        "slides_mode": "none",
        "no_slides": False,
        "media_artifact": {
            "key": f"tasks/{task_id}/inputs/media/lecture.mp3",
            "filename": "lecture.mp3",
            "sha256": digest,
            "size_bytes": len(media_bytes),
        },
    }
    return manifest, digest, len(media_bytes)


@pytest.fixture
async def repo(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'tasks.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield PostgresTaskRepository(session_factory=factory)
    await engine.dispose()


def test_worker_config_quota_resume_defaults_and_env(monkeypatch):
    monkeypatch.delenv("TASK_QUOTA_DEFER_ENABLED", raising=False)
    monkeypatch.delenv("TASK_QUOTA_WAIT_DEADLINE_HOURS", raising=False)
    monkeypatch.delenv("TASK_QUOTA_WAKEUP_STAGGER_SECONDS", raising=False)
    cfg = WorkerConfig()
    assert cfg.quota_defer_enabled is True
    assert cfg.quota_wait_deadline_hours == 48.0
    assert cfg.quota_wakeup_stagger_seconds == 5.0

    monkeypatch.setenv("TASK_QUOTA_DEFER_ENABLED", "false")
    monkeypatch.setenv("TASK_QUOTA_WAIT_DEADLINE_HOURS", "24")
    monkeypatch.setenv("TASK_QUOTA_WAKEUP_STAGGER_SECONDS", "2.5")
    cfg2 = WorkerConfig()
    assert cfg2.quota_defer_enabled is False
    assert cfg2.quota_wait_deadline_hours == 24.0
    assert cfg2.quota_wakeup_stagger_seconds == 2.5


@pytest.mark.asyncio
async def test_pipeline_defers_on_rpd_and_exception_group_without_webhook(repo, tmp_path):
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    reset_at = t0 + timedelta(hours=6)
    task_id = "a" * 32
    manifest, _, _ = _make_manifest(task_id)
    storage = _InMemoryStorage()
    audio_file = tmp_path / "lecture.mp3"
    audio_file.write_bytes(b"audio")
    await storage.upload_file(audio_file, manifest["media_artifact"]["key"])

    task = Task(task_id=task_id, source_kind="audio", input_manifest=manifest)
    await repo.create(task)
    claimed = await repo.try_claim(
        task_id, "worker-1", timedelta(seconds=60), now=t0, default_deadline=timedelta(hours=48)
    )
    assert claimed is not None

    webhook = AsyncMock()
    pacer = AsyncMock()
    pacer.release_task_reservation = AsyncMock(return_value=1)
    heartbeat_stopped = False

    async def on_terminal_persisted():
        nonlocal heartbeat_stopped
        heartbeat_stopped = True

    async def structurize_rpd_group(srt_path, output_dir, on_progress, on_usage):
        if on_progress:
            await on_progress(50)
        if on_usage:
            await on_usage(
                {"provider": "gemini", "model": "gemini-2.5-pro", "prompt": 100, "output": 50}
            )
        raise BaseExceptionGroup(
            "render failed",
            [
                LlmCallError(
                    "RPD exhausted",
                    outcome="quota_blocked",
                    quota_kind="rpd_exhausted",
                    quota_scope="default:gemini-2.5-pro",
                    next_available_at=reset_at.timestamp(),
                    rpd_deferrable=True,
                )
            ],
        )

    service = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_StubStructurizer(structurize_rpd_group),
        audio_cutter=_StubCutter(),
        exporter=_StubExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        storage=storage,
        clock=lambda: t0,
        quota_defer_enabled=True,
        quota_wait_deadline=timedelta(hours=48),
        quota_pacer=pacer,
    )

    from lecturelog.domain.models import TaskLease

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
            on_terminal_persisted=on_terminal_persisted,
        )

    assert exc_info.value.task_id == task_id
    assert exc_info.value.reason == "rpd_exhausted"
    assert exc_info.value.quota_scope == "default:gemini-2.5-pro"
    assert exc_info.value.defer_count == 1
    assert heartbeat_stopped is True
    webhook.notify.assert_not_awaited()
    pacer.release_task_reservation.assert_awaited_with(task_id=task_id)

    stored = await repo.get(task_id)
    assert stored is not None
    assert stored.status == TaskStatus.WAITING_QUOTA
    assert stored.stage == PipelineStage.STRUCTURIZE
    assert stored.progress_pct > 0
    assert stored.error is None
    assert stored.error_code is None
    assert stored.result_path is None
    assert stored.owner_id is None
    assert stored.defer_count == 1
    assert stored.next_retry_at == reset_at
    assert stored.first_deferred_at == t0
    assert stored.wait_deadline_at == t0 + timedelta(hours=48)
    assert stored.usage.get("transcribe", {}).get("audio_seconds") == 120


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc_to_raise,expected_code,defer_enabled",
    [
        (
            LlmCallError(
                "Zero daily quota",
                outcome="rpd_zero_limit",
                quota_kind="rpd_zero_limit",
                quota_scope="default:gemini-2.5-pro",
                rpd_deferrable=False,
            ),
            ErrorCode.INTERNAL,
            True,
        ),
        (
            LlmCallError(
                "Invalid BYOK key",
                outcome="auth_error",
                quota_kind="byok_auth",
                rpd_deferrable=False,
            ),
            ErrorCode.INTERNAL,
            True,
        ),
        (
            BaseExceptionGroup(
                "mixed",
                [
                    LlmCallError(
                        "RPD",
                        outcome="quota_blocked",
                        quota_kind="rpd_exhausted",
                        rpd_deferrable=True,
                    ),
                    LlmCallError(
                        "Invalid key",
                        outcome="auth_error",
                        quota_kind="byok_auth",
                        rpd_deferrable=False,
                    ),
                ],
            ),
            ErrorCode.INTERNAL,
            True,
        ),
        (
            LlmCallError(
                "RPD while rollback disabled",
                outcome="quota_blocked",
                quota_kind="rpd_exhausted",
                rpd_deferrable=True,
            ),
            ErrorCode.RATE_LIMIT,
            False,
        ),
    ],
)
async def test_pipeline_fails_immediately_on_zero_limit_auth_or_disabled_defer(
    repo, tmp_path, exc_to_raise, expected_code, defer_enabled
):
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    task_id = "b" * 32
    manifest, _, _ = _make_manifest(task_id)
    audio_file = tmp_path / "lecture.mp3"
    audio_file.write_bytes(b"audio")
    await repo.create(Task(task_id=task_id, source_kind="audio", input_manifest=manifest))
    claimed = await repo.try_claim(task_id, "worker-1", timedelta(seconds=60), now=t0)
    assert claimed is not None

    webhook = AsyncMock()

    async def fail_structurize(srt_path, output_dir, on_progress, on_usage):
        raise exc_to_raise

    service = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_StubStructurizer(fail_structurize),
        audio_cutter=_StubCutter(),
        exporter=_StubExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        clock=lambda: t0,
        quota_defer_enabled=defer_enabled,
    )

    from lecturelog.domain.models import TaskLease

    lease = TaskLease(
        task_id=task_id,
        owner_id="worker-1",
        lease_token=claimed.lease_token,
        lease_expires_at=claimed.lease_expires_at,
        attempt_count=claimed.attempt_count,
        deadline_at=claimed.deadline_at,
    )
    with pytest.raises(LlmCallError):
        await service.run(
            claimed, AudioSource(path=audio_file), None, tmp_path / task_id, lease=lease
        )

    stored = await repo.get(task_id)
    assert stored is not None
    assert stored.status == TaskStatus.FAILED
    assert stored.error_code == expected_code
    assert stored.defer_count == 0
    webhook.notify.assert_awaited_once()
    assert webhook.notify.await_args.args[1] == TaskStatus.FAILED
    assert webhook.notify.await_args.kwargs["error_code"] == expected_code.value


@pytest.mark.asyncio
async def test_pipeline_does_not_defer_when_ownership_lost_in_exception_group(repo, tmp_path):
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    task_id = "c" * 32
    manifest, _, _ = _make_manifest(task_id)
    audio_file = tmp_path / "lecture.mp3"
    audio_file.write_bytes(b"audio")
    await repo.create(Task(task_id=task_id, source_kind="audio", input_manifest=manifest))
    claimed = await repo.try_claim(task_id, "worker-1", timedelta(seconds=60), now=t0)
    assert claimed is not None
    webhook = AsyncMock()

    async def group_with_ownership_loss(srt_path, output_dir, on_progress, on_usage):
        raise BaseExceptionGroup(
            "mixed",
            [
                LlmCallError(
                    "RPD", outcome="quota_blocked", quota_kind="rpd_exhausted", rpd_deferrable=True
                ),
                TaskOwnershipLost(task_id, "worker-1", 1),
            ],
        )

    service = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_StubStructurizer(group_with_ownership_loss),
        audio_cutter=_StubCutter(),
        exporter=_StubExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        clock=lambda: t0,
    )
    from lecturelog.domain.models import TaskLease

    lease = TaskLease(
        task_id=task_id,
        owner_id="worker-1",
        lease_token=claimed.lease_token,
        lease_expires_at=claimed.lease_expires_at,
        attempt_count=claimed.attempt_count,
        deadline_at=claimed.deadline_at,
    )
    with pytest.raises(TaskOwnershipLost):
        await service.run(
            claimed, AudioSource(path=audio_file), None, tmp_path / task_id, lease=lease
        )

    webhook.notify.assert_not_awaited()
    assert (await repo.get(task_id)).status == TaskStatus.PROCESSING


@pytest.mark.asyncio
async def test_worker_frees_slot_on_defer_no_failed_marker_and_fails_expired_wait_deadline(
    repo, tmp_path
):
    now = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    clock_box = [now]

    t1_id = "1" * 32
    t2_id = "2" * 32
    m1, _, _ = _make_manifest(t1_id, b"audio1")
    m2, _, _ = _make_manifest(t2_id, b"audio2")
    storage = _InMemoryStorage()
    f1 = tmp_path / "a1.mp3"
    f2 = tmp_path / "a2.mp3"
    f1.write_bytes(b"audio1")
    f2.write_bytes(b"audio2")
    await storage.upload_file(f1, m1["media_artifact"]["key"])
    await storage.upload_file(f2, m2["media_artifact"]["key"])

    await repo.create(Task(task_id=t1_id, source_kind="audio", input_manifest=m1))
    await repo.create(Task(task_id=t2_id, source_kind="audio", input_manifest=m2))

    webhook = AsyncMock()
    t2_done = asyncio.Event()

    async def structurize_handler(srt_path, output_dir, on_progress, on_usage):
        tid = output_dir.parent.name
        if tid == t1_id:
            raise LlmCallError(
                "RPD exhausted",
                outcome="quota_blocked",
                quota_kind="rpd_exhausted",
                quota_scope="default:gemini-2.5-pro",
                next_available_at=(clock_box[0] + timedelta(hours=10)).timestamp(),
                rpd_deferrable=True,
            )
        return StructurizeResult(
            topics=[
                Topic(
                    title="T",
                    start="00:00:00",
                    end="00:00:05",
                    sections=[Section(title="S", start="00:00:00", end="00:00:05", content="ok")],
                )
            ]
        )

    service = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_StubStructurizer(structurize_handler),
        audio_cutter=_StubCutter(),
        exporter=_StubExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        storage=storage,
        clock=lambda: clock_box[0],
    )
    orig_run = service.run

    async def wrapped_run(*args, **kwargs):
        res = await orig_run(*args, **kwargs)
        if kwargs.get("task", args[0] if args else None).task_id == t2_id:
            t2_done.set()
        return res

    service.run = wrapped_run  # type: ignore[method-assign]

    worker = PipelineWorker(
        service=service,
        concurrency=1,
        clock=lambda: clock_box[0],
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "work",
        webhook_notifier=webhook,
        wakeup_stagger=timedelta(seconds=5),
    )
    await worker.start()
    try:
        (tmp_path / "work" / t1_id).mkdir(parents=True, exist_ok=True)
        (tmp_path / "work" / t2_id).mkdir(parents=True, exist_ok=True)
        await worker.enqueue(
            PipelineJob(
                task_id=t1_id,
                task=await repo.get(t1_id),
                source=AudioSource(path=f1),
                slide_provider=None,
                work_dir=tmp_path / "work" / t1_id,
            )
        )
        await worker.enqueue(
            PipelineJob(
                task_id=t2_id,
                task=await repo.get(t2_id),
                source=AudioSource(path=f2),
                slide_provider=None,
                work_dir=tmp_path / "work" / t2_id,
            )
        )
        await asyncio.wait_for(t2_done.wait(), timeout=5.0)
        await worker._queue.join()

        # t1 deferred cleanly without .terminal.json FAILED marker; t2 finished on the single slot!
        t1_row = await repo.get(t1_id)
        t2_row = await repo.get(t2_id)
        assert t1_row.status == TaskStatus.WAITING_QUOTA
        assert not (tmp_path / "work" / t1_id / TERMINAL_MARKER).exists()
        assert t2_row.status == TaskStatus.DONE
        assert webhook.notify.await_count == 1
        assert webhook.notify.await_args.args[:2] == (t2_id, TaskStatus.DONE)

        # Advance clock past t1's 48h wait_deadline_at -> recover_once fails t1 once.
        clock_box[0] = now + timedelta(hours=49)
        recovered = await worker.recover_once()
        assert recovered == 0
        t1_failed = await repo.get(t1_id)
        assert t1_failed.status == TaskStatus.FAILED
        assert t1_failed.error_code == ErrorCode.RATE_LIMIT
        assert t1_failed.usage.get("transcribe", {}).get("audio_seconds") == 120
        assert webhook.notify.await_count == 2
        assert webhook.notify.await_args.args[:2] == (t1_id, TaskStatus.FAILED)
        assert webhook.notify.await_args.kwargs["error_code"] == ErrorCode.RATE_LIMIT.value
    finally:
        await worker.stop()


@pytest.mark.asyncio
async def test_sweeper_skips_waiting_quota_local_and_storage(repo, tmp_path):
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    task_id = "d" * 32
    work_root = tmp_path / "work"
    task_dir = work_root / task_id
    task_dir.mkdir(parents=True)
    (task_dir / "keep.txt").write_text("alive", encoding="utf-8")

    storage = _InMemoryStorage()
    storage.objects[f"tasks/{task_id}/inputs/media/lec.mp3"] = b"media"
    storage.objects[f"tasks/{task_id}/checkpoints/transcript/abc.srt"] = b"srt"

    await repo.create(
        Task(
            task_id=task_id,
            source_kind="audio",
            status=TaskStatus.WAITING_QUOTA,
            next_retry_at=now + timedelta(hours=4),
            updated_at=now - timedelta(days=5),
        )
    )

    sweeper = WorkDirSweeper(
        repository=repo,
        work_root=work_root,
        failed_retention=timedelta(hours=1),
        clock=lambda: now,
        storage=storage,
    )
    res = await sweeper.sweep()
    assert res.deleted == 0
    assert res.artifacts_deleted == 0
    assert task_dir.exists()
    assert await storage.list_keys(f"tasks/{task_id}/")


@pytest.mark.asyncio
async def test_delete_during_waiting_quota_prevents_wakeup_and_cleans_data(repo, tmp_path):
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    task_id = "e" * 32
    manifest, _, _ = _make_manifest(task_id)
    work_root = tmp_path / "work"
    (work_root / task_id).mkdir(parents=True)
    (work_root / task_id / "temp.bin").write_bytes(b"123")

    storage = _InMemoryStorage()
    storage.objects[f"tasks/{task_id}/inputs/media/lecture.mp3"] = b"audio"
    storage.objects["uploads/u1/lecture.mp3"] = b"audio"

    await repo.create(
        Task(
            task_id=task_id,
            source_kind="s3_object",
            source_key="uploads/u1/lecture.mp3",
            status=TaskStatus.WAITING_QUOTA,
            input_manifest=manifest,
            defer_reason="rpd_exhausted",
            next_retry_at=t0 + timedelta(hours=1),
            wait_deadline_at=t0 + timedelta(hours=48),
        )
    )

    use_case = DeleteTaskUseCase(repository=repo, storage=storage, work_dir=work_root)
    await use_case.execute(task_id)

    assert await repo.get(task_id) is None
    assert not (work_root / task_id).exists()
    assert await storage.list_keys(f"tasks/{task_id}/") == []
    assert await storage.list_keys("uploads/u1/") == []
    assert (
        await repo.claim_next_recoverable(
            "worker-1", timedelta(seconds=60), now=t0 + timedelta(hours=2)
        )
        is None
    )


@pytest.mark.asyncio
async def test_api_status_and_transcript_during_waiting_quota_and_webhook_done_signature(
    repo, tmp_path
):
    task_id = "f" * 32
    storage = _InMemoryStorage()
    srt_file = tmp_path / "t.srt"
    srt_file.write_text("1\n00:00:00,000 --> 00:00:02,000\nТекст лекции\n", encoding="utf-8")
    srt_sha, srt_size = sha256_file(srt_file)
    cp_key = f"tasks/{task_id}/checkpoints/transcript/{srt_sha}.srt"
    await storage.upload_file(srt_file, cp_key)

    checkpoints = TaskCheckpoints(
        transcript=TranscriptCheckpointRef(
            fingerprint="fp1",
            srt_sha256=srt_sha,
            cue_count=1,
            artifact=StoredArtifactRef(
                key=cp_key, filename="transcript.srt", sha256=srt_sha, size_bytes=srt_size
            ),
            created_at="2026-12-15T10:00:00+00:00",
        )
    ).model_dump(mode="json")

    await repo.create(
        Task(
            task_id=task_id,
            source_kind="audio",
            status=TaskStatus.WAITING_QUOTA,
            stage=PipelineStage.STRUCTURIZE,
            progress_pct=55,
            usage={"transcribe": {"audio_seconds": 120, "provider": "groq", "model": None}},
            checkpoints=checkpoints,
            defer_reason="rpd_exhausted",
            deferred_quota_scope="default:gemini-2.5-pro",
            next_retry_at=datetime(2026, 12, 16, 8, 0, tzinfo=UTC),
        )
    )
    # Second waiting task without transcript checkpoint -> 202 in_progress.
    task_id_no_cp = "9" * 32
    await repo.create(
        Task(
            task_id=task_id_no_cp,
            source_kind="audio",
            status=TaskStatus.WAITING_QUOTA,
            stage=PipelineStage.SLIDES,
            progress_pct=25,
            defer_reason="rpd_exhausted",
            next_retry_at=datetime(2026, 12, 16, 8, 0, tzinfo=UTC),
        )
    )

    app = FastAPI()
    app.include_router(router)
    app.state.repository = repo
    app.state.storage = storage
    app.state.work_dir = tmp_path / "work"
    app.state.work_dir.mkdir(parents=True)

    client = TestClient(app)

    # /tasks/{id}: existing public schema preserved, stage/progress kept, error/result empty.
    resp = client.get(f"/api/v1/tasks/{task_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == set(TaskStatusResponse.model_fields.keys())
    assert body["stage"] == "structurize"
    assert body["progress_pct"] == 55
    assert body["error"] is None
    assert body["error_code"] is None
    assert body["result_path"] is None
    assert body["usage"]["transcribe"]["audio_seconds"] == 120

    # /transcript with checkpoint -> 200.
    tr_ok = client.get(f"/api/v1/tasks/{task_id}/transcript?format=txt")
    assert tr_ok.status_code == 200
    assert "Текст лекции" in tr_ok.text

    # /transcript without checkpoint -> 202 in_progress.
    tr_wait = client.get(f"/api/v1/tasks/{task_id_no_cp}/transcript")
    assert tr_wait.status_code == 202
    assert tr_wait.json()["status"] == "in_progress"
    assert tr_wait.json()["stage"] == "slides"
    assert tr_wait.json()["progress"] == 25

    # Webhook contract: status is still "done" with HMAC-SHA256 X-Webhook-Signature.
    captured: list[tuple[bytes, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request.content, request.headers[SIGNATURE_HEADER]))
        return httpx.Response(200)

    secret = "test-webhook-secret"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        notifier = HttpWebhookNotifier("https://platform.local/hook", secret, client=http_client)
        await notifier.notify(task_id, TaskStatus.DONE)

    assert len(captured) == 1
    raw_body, sig = captured[0]
    expected_sig = hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    assert sig == expected_sig
    assert json.loads(raw_body.decode("utf-8")) == {
        "task_id": task_id,
        "status": "done",
        "error": None,
        "error_code": None,
    }


@pytest.mark.asyncio
async def test_pipeline_does_not_defer_when_wait_deadline_already_expired(repo, tmp_path):
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    now = t0 + timedelta(hours=48, seconds=1)
    task_id = "7" * 32
    manifest, _, _ = _make_manifest(task_id)
    audio_file = tmp_path / "lecture.mp3"
    audio_file.write_bytes(b"audio")
    await repo.create(
        Task(
            task_id=task_id,
            source_kind="audio",
            input_manifest=manifest,
            defer_count=1,
            first_deferred_at=t0,
            wait_deadline_at=t0 + timedelta(hours=48),
            usage={"transcribe": {"audio_seconds": 90, "provider": "groq"}},
        )
    )
    claimed = await repo.try_claim(task_id, "worker-1", timedelta(seconds=60), now=now)
    assert claimed is not None
    webhook = AsyncMock()

    async def fail_rpd(srt_path, output_dir, on_progress, on_usage):
        raise LlmCallError(
            "RPD exhausted again",
            outcome="quota_blocked",
            quota_kind="rpd_exhausted",
            quota_scope="default:gemini-2.5-pro",
            next_available_at=(now + timedelta(hours=10)).timestamp(),
            rpd_deferrable=True,
        )

    service = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_StubStructurizer(fail_rpd),
        audio_cutter=_StubCutter(),
        exporter=_StubExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        clock=lambda: now,
        quota_defer_enabled=True,
    )
    from lecturelog.domain.models import TaskLease

    lease = TaskLease(
        task_id=task_id,
        owner_id="worker-1",
        lease_token=claimed.lease_token,
        lease_expires_at=claimed.lease_expires_at,
        attempt_count=claimed.attempt_count,
        deadline_at=claimed.deadline_at,
    )
    with pytest.raises(LlmCallError):
        await service.run(
            claimed, AudioSource(path=audio_file), None, tmp_path / task_id, lease=lease
        )

    stored = await repo.get(task_id)
    assert stored is not None
    assert stored.status == TaskStatus.FAILED
    assert stored.error_code == ErrorCode.RATE_LIMIT
    assert stored.usage.get("transcribe", {}).get("audio_seconds") >= 90
    webhook.notify.assert_awaited_once()
    assert webhook.notify.await_args.kwargs["error_code"] == ErrorCode.RATE_LIMIT.value


@pytest.mark.asyncio
async def test_rollback_disables_new_deferrals_while_completing_existing_waiting_task(
    repo, tmp_path
):
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    reset_at = t0 + timedelta(hours=6)
    task_id = "8" * 32
    manifest, _, _ = _make_manifest(task_id)
    storage = _InMemoryStorage()
    audio_file = tmp_path / "lecture.mp3"
    audio_file.write_bytes(b"audio")
    await storage.upload_file(audio_file, manifest["media_artifact"]["key"])

    await repo.create(
        Task(
            task_id=task_id,
            source_kind="audio",
            status=TaskStatus.WAITING_QUOTA,
            stage=PipelineStage.STRUCTURIZE,
            progress_pct=50,
            input_manifest=manifest,
            defer_reason="rpd_exhausted",
            deferred_quota_scope="default:gemini-2.5-pro",
            next_retry_at=reset_at,
            defer_count=1,
            first_deferred_at=t0,
            wait_deadline_at=t0 + timedelta(hours=48),
        )
    )
    webhook = AsyncMock()

    async def succeed_structurize(srt_path, output_dir, on_progress, on_usage):
        return StructurizeResult(
            topics=[
                Topic(
                    title="T",
                    start="00:00:00",
                    end="00:00:05",
                    sections=[Section(title="S", start="00:00:00", end="00:00:05", content="ok")],
                )
            ]
        )

    service = PipelineService(
        repository=repo,
        transcriber=_StubTranscriber(),
        structurizer=_StubStructurizer(succeed_structurize),
        audio_cutter=_StubCutter(),
        exporter=_StubExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook,
        storage=storage,
        clock=lambda: reset_at,
        quota_defer_enabled=False,
    )
    worker = PipelineWorker(
        service=service,
        concurrency=1,
        clock=lambda: reset_at,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "work",
        webhook_notifier=webhook,
    )
    await worker.start()
    try:
        recovered = await worker.recover_once()
        assert recovered == 1
        await worker._queue.join()
    finally:
        await worker.stop()

    done = await repo.get(task_id)
    assert done is not None
    assert done.status == TaskStatus.DONE
    assert done.defer_reason is None
    assert done.deferred_quota_scope is None
    assert done.next_retry_at is None
    assert done.result_path is not None
    assert done.result_path.startswith(f"results/{task_id}/attempts/")
    assert done.result_path.endswith("/")
    webhook.notify.assert_awaited_once_with(task_id, TaskStatus.DONE, error=None, error_code=None)
