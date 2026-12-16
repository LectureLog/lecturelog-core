from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.checkpoints import TaskCheckpointSession
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.usage_accumulator import UsageAccumulator
from lecturelog.domain.checkpoints import (
    CHECKPOINTS_SCHEMA_VERSION,
    compute_plan_id,
    compute_section_plan_fingerprint,
    compute_topic_subsplit_fingerprint,
    compute_topics_plan_fingerprint,
    compute_transcript_fingerprint,
    is_model_allowed,
    is_valid_checkpoint_key,
    parse_task_checkpoints,
    sha256_text,
    task_checkpoints_prefix,
    validate_plan_boundaries,
    validate_topic_sections,
    validate_topics_data,
)
from lecturelog.domain.enums import PipelineStage, TaskStatus
from lecturelog.domain.exceptions import TaskOwnershipLost
from lecturelog.domain.media_source import AudioSource
from lecturelog.domain.models import Task, TaskLease
from lecturelog.domain.ports import ExportResult
from lecturelog.infrastructure.llm.telemetry import RouterTelemetryRegistry
from lecturelog.infrastructure.persistence.orm import Base
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from tests.support.fake_storage import FakeStorage

_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"

_SAMPLE_SRT = (
    "1\n"
    "00:00:00,000 --> 00:00:10,000\n"
    "Введение в распределённые системы и постановка задачи.\n\n"
    "2\n"
    "00:00:10,000 --> 00:00:20,000\n"
    "Определение консенсуса и базовые свойства протоколов.\n\n"
    "3\n"
    "00:00:20,000 --> 00:00:30,000\n"
    "Алгоритм Raft: выбор лидера и репликация журнала.\n\n"
    "4\n"
    "00:00:30,000 --> 00:00:40,000\n"
    "Практические компромиссы и отказоустойчивость.\n"
)


class _MutableClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 15, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: Any) -> None:
        self.now += timedelta(**kwargs)


async def _make_sqlite_repo() -> tuple[PostgresTaskRepository, Any]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    return PostgresTaskRepository(session_factory), engine


class _TrackingStorage(FakeStorage):
    def __init__(self) -> None:
        super().__init__()
        self.upload_calls: list[str] = []
        self.download_calls: list[str] = []
        self.fail_download_exc: Exception | None = None

    async def upload_file(self, local_path: Path, key: str) -> None:
        self.upload_calls.append(key)
        await super().upload_file(local_path, key)

    async def download_file(self, key: str, local_path: Path) -> None:
        self.download_calls.append(key)
        if self.fail_download_exc is not None:
            raise self.fail_download_exc
        await super().download_file(key, local_path)


class _FlakyRepoProxy:
    """Обёртка над PostgresTaskRepository для инъекции сбоев БД при фиксации чекпоинтов."""

    def __init__(
        self,
        delegate: PostgresTaskRepository,
        *,
        fail_update_errors: list[Exception] | None = None,
        fail_lease_errors: list[Exception] | None = None,
        on_update_hook: Any = None,
    ) -> None:
        self._delegate = delegate
        self._fail_update_errors = list(fail_update_errors or [])
        self._fail_lease_errors = list(fail_lease_errors or [])
        self._on_update_hook = on_update_hook
        self.update_fenced_calls = 0
        self.is_lease_active_calls = 0

    async def is_lease_active(self, *args: Any, **kwargs: Any) -> bool:
        self.is_lease_active_calls += 1
        if self._fail_lease_errors:
            raise self._fail_lease_errors.pop(0)
        return await self._delegate.is_lease_active(*args, **kwargs)

    async def update_fenced(self, *args: Any, **kwargs: Any) -> bool:
        self.update_fenced_calls += 1
        if self._on_update_hook is not None:
            self._on_update_hook()
        if self._fail_update_errors:
            raise self._fail_update_errors.pop(0)
        return await self._delegate.update_fenced(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


class _ScriptedLlmClient:
    """Детерминированный LLM-клиент для проверки этапов split_topics / subsplit / render."""

    def __init__(
        self,
        *,
        topics_response: list[dict[str, str]],
        subsplit_responses: list[list[dict[str, str]]],
        render_text: str = "Готовый конспект раздела.",
        split_model_used: str | None = None,
        subsplit_model_used: str | None = None,
    ) -> None:
        self._topics_response = topics_response
        self._subsplit_responses = subsplit_responses
        self._render_text = render_text
        self._split_model_used = split_model_used
        self._subsplit_model_used = subsplit_model_used
        self.calls: list[dict[str, Any]] = []
        self._subsplit_idx_calls: list[int] = []

    async def call(
        self,
        prompt: str,
        models: list[str],
        images: list[bytes] | None = None,
        on_usage: Any = None,
        effort: str = "medium",
    ) -> str:
        from lecturelog.infrastructure.llm.telemetry import _current_operation

        op = _current_operation.get()
        stage = op.stage if op is not None else "unknown"
        work_unit = op.work_unit if op is not None else "unknown"
        self.calls.append(
            {
                "stage": stage,
                "work_unit": work_unit,
                "models": list(models),
                "effort": effort,
            }
        )
        if stage == "split_topics":
            used_model = self._split_model_used or models[0]
            if on_usage is not None:
                res = on_usage({"model": used_model, "prompt": 100, "output": 40})
                if res is not None:
                    await res
            return json.dumps(self._topics_response, ensure_ascii=False)
        if stage == "subsplit":
            topic_idx = int(work_unit.split(":", 1)[1])
            self._subsplit_idx_calls.append(topic_idx)
            used_model = self._subsplit_model_used or models[0]
            if on_usage is not None:
                res = on_usage({"model": used_model, "prompt": 60, "output": 30})
                if res is not None:
                    await res
            return json.dumps(self._subsplit_responses[topic_idx], ensure_ascii=False)
        if stage == "render":
            used_model = models[0]
            if on_usage is not None:
                res = on_usage({"model": used_model, "prompt": 80, "output": 50})
                if res is not None:
                    await res
            return self._render_text
        raise AssertionError(f"Unexpected stage: {stage}")


class _FakeTranscriber:
    def __init__(self, srt_text: str = _SAMPLE_SRT) -> None:
        self._srt_text = srt_text
        self._settings = {"provider": "groq", "model": "whisper-large-v3"}
        self.calls = 0

    async def transcribe(self, audio_path: Path, output_dir: Path, on_progress=None, on_usage=None):
        self.calls += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        srt = output_dir / "transcript.srt"
        srt.write_text(self._srt_text, encoding="utf-8")
        if on_usage is not None:
            res = on_usage({"audio_seconds": 40, "provider": "groq", "model": "whisper-large-v3"})
            if res is not None:
                await res
        if on_progress is not None:
            res = on_progress(100)
            if res is not None:
                await res
        return srt


class _FakeCutter:
    async def cut(self, source_path: Path, sections, output_dir: Path) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for idx, _ in enumerate(sections):
            p = output_dir / f"s{idx}.mp3"
            p.write_bytes(b"mp3-fragment")
            paths.append(p)
        return paths


class _FakeExporter:
    async def export(
        self, topics, media_fragments, slide_assets, slide_placements, output_dir: Path, media_kind
    ) -> ExportResult:
        out = output_dir / "output"
        out.mkdir(parents=True, exist_ok=True)
        (out / "конспект.md").write_text("# Конспект", encoding="utf-8")
        return ExportResult(output_root=out, media_targets=[], slide_targets={})


# ── 1. Отпечатки и перестановка равноценных резервов ─────────────────────────


def test_fingerprints_cover_inputs_params_schema_prompt_and_quality_policy():
    tr_base = compute_transcript_fingerprint(
        media_sha256="aaa",
        transcribe_settings={"provider": "groq", "model": "whisper-large-v3"},
    )
    assert tr_base == compute_transcript_fingerprint(
        media_sha256="aaa",
        transcribe_settings={"model": "whisper-large-v3", "provider": "groq"},
    )
    assert tr_base != compute_transcript_fingerprint(
        media_sha256="bbb",
        transcribe_settings={"provider": "groq", "model": "whisper-large-v3"},
    )
    assert tr_base != compute_transcript_fingerprint(
        media_sha256="aaa",
        transcribe_settings={"provider": "deepgram", "model": "nova-3"},
    )
    assert tr_base != compute_transcript_fingerprint(
        media_sha256="aaa",
        processing_version="transcribe_v2",
        transcribe_settings={"provider": "groq", "model": "whisper-large-v3"},
    )
    assert tr_base != compute_transcript_fingerprint(
        media_sha256="aaa",
        schema_version=CHECKPOINTS_SCHEMA_VERSION + 1,
        transcribe_settings={"provider": "groq", "model": "whisper-large-v3"},
    )

    plan_kwargs: dict[str, Any] = {
        "srt_sha256": "srt1",
        "cue_count": 4,
        "compact_transcript": False,
        "representation_version": "raw_v1",
        "prompt_file": "split_topics_v1.md",
        "prompt_sha256": "p1",
        "effort": "medium",
        "models": ["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
        "quality_policy_version": "v1",
    }
    plan_base = compute_topics_plan_fingerprint(**plan_kwargs)

    # Перестановка равноценных резервов, регистр и дубли не меняют отпечаток.
    assert plan_base == compute_topics_plan_fingerprint(
        **{
            **plan_kwargs,
            "models": [
                "GOOGLE/GEMINI-3.5-FLASH",
                "google/gemini-3.6-flash",
                "google/gemini-3.6-flash",
            ],
        }
    )

    for field, new_val in [
        ("srt_sha256", "srt2"),
        ("cue_count", 5),
        ("compact_transcript", True),
        ("representation_version", "compact_v1"),
        ("prompt_file", "split_topics_v2.md"),
        ("prompt_sha256", "p2"),
        ("effort", "high"),
        ("models", ["google/gemini-3.6-flash"]),
        ("schema_version", CHECKPOINTS_SCHEMA_VERSION + 1),
        ("processing_version", "plan_v2"),
        ("quality_policy_version", "v2"),
    ]:
        mutated = {**plan_kwargs, field: new_val}
        assert compute_topics_plan_fingerprint(**mutated) != plan_base, f"field={field}"

    sub_kwargs: dict[str, Any] = {
        "plan_id": "plan-123",
        "plan_fingerprint": plan_base,
        "topic_index": 0,
        "topic_title": "Тема 1",
        "topic_start": "00:00:00,000",
        "topic_end": "00:00:20,000",
        "fragment_sha256": "frag1",
        "srt_sha256": "srt1",
        "compact_transcript": False,
        "representation_version": "raw_v1",
        "prompt_file": "split_v1.md",
        "prompt_sha256": "sp1",
        "effort": "medium",
        "models": ["model-a", "model-b"],
        "quality_policy_version": "v1",
    }
    sub_base = compute_topic_subsplit_fingerprint(**sub_kwargs)
    assert sub_base == compute_topic_subsplit_fingerprint(
        **{**sub_kwargs, "models": ["model-b", "model-a"]}
    )
    for field, new_val in [
        ("plan_id", "plan-999"),
        ("topic_index", 1),
        ("topic_title", "Другая тема"),
        ("fragment_sha256", "frag2"),
        ("prompt_sha256", "sp2"),
        ("effort", "low"),
        ("quality_policy_version", "v2"),
        ("schema_version", CHECKPOINTS_SCHEMA_VERSION + 1),
    ]:
        assert compute_topic_subsplit_fingerprint(**{**sub_kwargs, field: new_val}) != sub_base

    sec_base = compute_section_plan_fingerprint(
        plan_id="plan-123",
        plan_fingerprint=plan_base,
        srt_sha256="srt1",
        cue_count=4,
        subsplit_deps=[(0, "fp0", "sha0"), (1, "fp1", "sha1")],
    )
    # Порядок зависимостей нормализуется по topic_index.
    assert sec_base == compute_section_plan_fingerprint(
        plan_id="plan-123",
        plan_fingerprint=plan_base,
        srt_sha256="srt1",
        cue_count=4,
        subsplit_deps=[(1, "fp1", "sha1"), (0, "fp0", "sha0")],
    )
    assert sec_base != compute_section_plan_fingerprint(
        plan_id="plan-123",
        plan_fingerprint=plan_base,
        srt_sha256="srt1",
        cue_count=4,
        subsplit_deps=[(0, "fp0", "sha0-new"), (1, "fp1", "sha1")],
    )


def test_is_model_allowed_and_key_validation():
    assert is_model_allowed(
        "google/gemini-3.5-flash", ["google/gemini-3.6-flash", "google/gemini-3.5-flash"]
    )
    assert not is_model_allowed("google/gemini-2.0-flash", ["google/gemini-3.6-flash"])
    assert is_valid_checkpoint_key("task-1", "tasks/task-1/checkpoints/transcript/abc.srt")
    assert not is_valid_checkpoint_key("task-1", "tasks/task-2/checkpoints/transcript/abc.srt")
    assert not is_valid_checkpoint_key("task-1", "tasks/task-1/checkpoints/../task-2/abc.srt")
    assert not is_valid_checkpoint_key("task-1", "results/task-1/transcript.srt")


# ── 2. Валидация границ реплик ───────────────────────────────────────────────


def test_validate_plan_boundaries_enforces_exact_cue_coverage_and_no_empty_sections():
    topics_sections = [
        [
            {"title": "Введение", "start": "00:00:00,000", "end": "00:00:10,000"},
            {"title": "Консенсус", "start": "00:00:10,000", "end": "00:00:20,000"},
        ],
        [
            {"title": "Raft", "start": "00:00:20,000", "end": "00:00:40,000"},
        ],
    ]
    validated = validate_plan_boundaries(topics_sections, [(1, 1), (2, 2), (3, 4)], cue_count=4)
    assert len(validated) == 2
    assert len(validated[0]) == 2
    assert len(validated[1]) == 1

    # Пустой план.
    with pytest.raises(ValueError, match="ни одного раздела"):
        validate_plan_boundaries([[]], [], cue_count=4)

    # Отсутствуют cue_ranges при cue_count > 0.
    with pytest.raises(ValueError, match="отсутствуют cue_ranges"):
        validate_plan_boundaries(topics_sections, None, cue_count=4)

    # Пустой раздел (first > last).
    with pytest.raises(ValueError, match="пустой раздел"):
        validate_plan_boundaries(topics_sections, [(1, 1), (3, 2), (3, 4)], cue_count=4)

    # Дыра в покрытии (пропущена реплика 2).
    with pytest.raises(ValueError, match="нарушено покрытие"):
        validate_plan_boundaries(topics_sections, [(1, 1), (3, 3), (4, 4)], cue_count=4)

    # Перекрытие реплик (реплика 2 дважды).
    with pytest.raises(ValueError, match="нарушено покрытие"):
        validate_plan_boundaries(topics_sections, [(1, 2), (2, 3), (4, 4)], cue_count=4)

    # Неполное покрытие (не дошло до N=4).
    with pytest.raises(ValueError, match="не все реплики покрыты"):
        validate_plan_boundaries(topics_sections, [(1, 1), (2, 2), (3, 3)], cue_count=4)

    # Выход за N=4.
    with pytest.raises(ValueError, match="выходит за число реплик"):
        validate_plan_boundaries(topics_sections, [(1, 1), (2, 2), (3, 5)], cue_count=4)

    # Некорректные таймкоды (end <= start).
    bad_time = [[{"title": "Битая", "start": "00:00:20,000", "end": "00:00:10,000"}]]
    with pytest.raises(ValueError, match="end .* <= start"):
        validate_plan_boundaries(bad_time, [(1, 4)], cue_count=4)

    with pytest.raises(ValueError):
        validate_topics_data([])
    with pytest.raises(ValueError):
        validate_topic_sections([])


# ── 3. Обрыв между Storage и PG, временная недоступность БД, TaskOwnershipLost ─


@pytest.mark.asyncio
async def test_storage_write_then_db_crash_rolls_back_and_transient_db_retries_without_reupload(
    tmp_path: Path,
):
    repo, engine = await _make_sqlite_repo()
    try:
        clock = _MutableClock()
        task = Task(task_id="t-retry", source_kind="audio", status=TaskStatus.PENDING)
        await repo.create(task)
        claimed = await repo.try_claim("t-retry", "w-1", timedelta(minutes=5), now=clock())
        assert claimed is not None
        lease = TaskLease(
            task_id="t-retry",
            owner_id="w-1",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at,
            attempt_count=claimed.attempt_count,
            deadline_at=claimed.deadline_at,
        )

        storage = _TrackingStorage()
        srt_path = tmp_path / "transcript.srt"
        srt_path.write_text(_SAMPLE_SRT, encoding="utf-8")

        # Случай А: фатальный сбой БД сразу после записи в Storage (обрыв между Storage и PG).
        storage_keys_seen_at_db_write: list[list[str]] = []

        def _capture_storage_before_db() -> None:
            storage_keys_seen_at_db_write.append(sorted(storage.objects.keys()))

        crash_repo = _FlakyRepoProxy(
            repo,
            fail_update_errors=[RuntimeError("db crashed after storage upload")],
            on_update_hook=_capture_storage_before_db,
        )
        acc = UsageAccumulator()
        acc.record_transcribe(
            {"audio_seconds": 40, "provider": "groq", "model": "whisper-large-v3"}
        )
        session = TaskCheckpointSession(
            task=claimed,
            repository=crash_repo,
            storage=storage,
            work_dir=tmp_path / "w1",
            usage_accumulator=acc,
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
            db_retry_attempts=3,
            db_retry_base_delay_s=0.0,
        )
        tr_fp = compute_transcript_fingerprint(media_sha256="m1")
        with pytest.raises(RuntimeError, match="db crashed"):
            await session.save_transcript(srt_path=srt_path, fingerprint=tr_fp)

        # Объект уже был записан в Storage до попытки коммита в БД.
        assert len(storage_keys_seen_at_db_write) == 1
        assert len(storage_keys_seen_at_db_write[0]) == 1
        # Состояние в памяти и в БД не зафиксировано (откат).
        assert session.state.transcript is None
        assert claimed.checkpoints is None
        db_after_crash = await repo.get("t-retry")
        assert db_after_crash is not None and db_after_crash.checkpoints is None

        # Случай Б: временная недоступность БД (OperationalError + TimeoutError) ->
        # повторная фиксация без повторной заливки в Storage и без перегенерации.
        storage.upload_calls.clear()
        sleep_delays: list[float] = []

        async def _fake_sleep(delay: float) -> None:
            sleep_delays.append(delay)

        flaky_repo = _FlakyRepoProxy(
            repo,
            fail_update_errors=[
                OperationalError("UPDATE tasks", {}, Exception("connection lost")),
                TimeoutError("db timeout"),
            ],
        )
        session2 = TaskCheckpointSession(
            task=claimed,
            repository=flaky_repo,
            storage=storage,
            work_dir=tmp_path / "w2",
            usage_accumulator=acc,
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
            db_retry_attempts=4,
            db_retry_base_delay_s=0.01,
            sleep=_fake_sleep,
        )
        ref = await session2.save_transcript(
            srt_path=srt_path,
            fingerprint=tr_fp,
            transcribe_provider="groq",
            transcribe_model="whisper-large-v3",
        )
        assert ref.srt_sha256 == sha256_text(_SAMPLE_SRT)
        # Ровно одна заливка объекта в Storage и 3 попытки коммита в БД.
        assert len(storage.upload_calls) == 1
        assert flaky_repo.update_fenced_calls == 3
        assert len(sleep_delays) == 2

        persisted = await repo.get("t-retry")
        assert persisted is not None
        assert persisted.checkpoints is not None
        assert persisted.progress_pct == ProgressPlan.for_audio().scale(
            PipelineStage.TRANSCRIBE, 100
        )
        assert persisted.usage["transcribe"]["audio_seconds"] == 40
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_ownership_lost_rolls_back_and_cleans_stray_only_if_deleted(tmp_path: Path):
    repo, engine = await _make_sqlite_repo()
    try:
        clock = _MutableClock()
        task = Task(task_id="t-del", source_kind="audio", status=TaskStatus.PENDING)
        await repo.create(task)
        claimed = await repo.try_claim("t-del", "w-old", timedelta(minutes=5), now=clock())
        assert claimed is not None
        lease = TaskLease(
            task_id="t-del",
            owner_id="w-old",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at,
            attempt_count=claimed.attempt_count,
            deadline_at=claimed.deadline_at,
        )
        storage = _TrackingStorage()
        srt_path = tmp_path / "transcript.srt"
        srt_path.write_text(_SAMPLE_SRT, encoding="utf-8")

        # Удаляем задачу в окне между is_lease_active и update_fenced.
        deleted_once = False

        class _DeleteOnUpdateRepo(_FlakyRepoProxy):
            async def update_fenced(self, *args: Any, **kwargs: Any) -> bool:
                nonlocal deleted_once
                if not deleted_once:
                    deleted_once = True
                    await self._delegate.delete("t-del")
                return await super().update_fenced(*args, **kwargs)

        race_repo = _DeleteOnUpdateRepo(repo)
        session = TaskCheckpointSession(
            task=claimed,
            repository=race_repo,
            storage=storage,
            work_dir=tmp_path / "wd",
            usage_accumulator=UsageAccumulator(),
            lease=lease,
            clock=clock,
        )
        with pytest.raises(TaskOwnershipLost):
            await session.save_transcript(srt_path=srt_path, fingerprint="fp-1")

        # Stray-объекты удалённой задачи подчищены, повторов БД при TaskOwnershipLost не было.
        assert race_repo.update_fenced_calls == 1
        assert await storage.list_keys(task_checkpoints_prefix("t-del")) == []
        assert session.state.transcript is None
    finally:
        await engine.dispose()


# ── 4. Повреждённое разбиение, соседние темы, несовместимые plan_id, резервы ─


@pytest.mark.asyncio
async def test_corrupted_subsplit_rebuilds_only_affected_topic_and_section_plan(tmp_path: Path):
    repo, engine = await _make_sqlite_repo()
    try:
        clock = _MutableClock()
        task = Task(task_id="t-corrupt", source_kind="audio", status=TaskStatus.PENDING)
        await repo.create(task)
        claimed = await repo.try_claim("t-corrupt", "w-1", timedelta(minutes=5), now=clock())
        assert claimed is not None
        lease = TaskLease(
            task_id="t-corrupt",
            owner_id="w-1",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at,
            attempt_count=claimed.attempt_count,
            deadline_at=claimed.deadline_at,
        )

        storage = _TrackingStorage()
        srt_path = tmp_path / "transcript.srt"
        srt_path.write_text(_SAMPLE_SRT, encoding="utf-8")

        topics_resp = [
            {"title": "Тема 1", "start": "00:00:00,000", "end": "00:00:20,000"},
            {"title": "Тема 2", "start": "00:00:20,000", "end": "00:00:40,000"},
        ]
        subsplits_resp = [
            [{"title": "Подтема 1.1", "start": "00:00:00,000", "end": "00:00:20,000"}],
            [{"title": "Подтема 2.1", "start": "00:00:20,000", "end": "00:00:40,000"}],
        ]

        # Прогон 1: генерируем всё с нуля, при этом split_topics сработал на резервной модели!
        llm1 = _ScriptedLlmClient(
            topics_response=topics_resp,
            subsplit_responses=subsplits_resp,
            split_model_used="google/gemini-3.5-flash",
            subsplit_model_used="google/gemini-3.6-flash",
        )
        struct1 = GeminiStructurizer(
            gemini_client=llm1,
            split_models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
            subsplit_models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=2,
            concurrency_render=2,
            prompts_dir=_PROMPTS_DIR,
            effort_split="high",
            effort_subsplit="medium",
            effort_render="low",
        )
        acc1 = UsageAccumulator()
        session1 = TaskCheckpointSession(
            task=claimed,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "run1",
            usage_accumulator=acc1,
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )

        async def _usage1(payload: dict) -> None:
            acc1.record_llm("structurize", payload)

        await struct1.structurize(
            srt_path=srt_path,
            output_dir=tmp_path / "run1" / "struct",
            on_usage=_usage1,
            checkpoints=session1,
        )
        # Диагностика фиксирует фактическую модель (резервную) и effort без хешей и ключей.
        diag = session1.diagnostic_dict()
        assert diag["topics_plan"]["model"] == "google/gemini-3.5-flash"
        assert diag["topics_plan"]["effort"] == "high"
        assert diag["topic_subsplits"]["0"]["model"] == "google/gemini-3.6-flash"
        assert diag["topic_subsplits"]["0"]["effort"] == "medium"
        assert "sha256" not in json.dumps(diag)
        assert "tasks/" not in json.dumps(diag)

        # Повреждаем байты subsplit темы #1 в Storage (несовпадение SHA-256).
        saved_task = await repo.get("t-corrupt")
        assert saved_task is not None
        cp_state = parse_task_checkpoints(saved_task.checkpoints)
        assert cp_state.section_plan is not None
        old_section_plan_fp = cp_state.section_plan.fingerprint
        topic1_key = cp_state.topic_subsplits["1"].artifact.key
        storage.objects[topic1_key] = b"corrupted-json-bytes"

        # Прогон 2: переставляем порядок равноценных резервов в split_models и subsplit_models!
        # Тема #0 и общий план должны взяться из чекпоинта, тема #1 и section_plan пересобраться.
        llm2 = _ScriptedLlmClient(
            topics_response=topics_resp,
            subsplit_responses=[
                subsplits_resp[0],
                [
                    {"title": "Подтема 2.1", "start": "00:00:20,000", "end": "00:00:30,000"},
                    {"title": "Подтема 2.2", "start": "00:00:30,000", "end": "00:00:40,000"},
                ],
            ],
        )
        struct2 = GeminiStructurizer(
            gemini_client=llm2,
            split_models=["google/gemini-3.5-flash", "google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.5-flash", "google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=2,
            concurrency_render=2,
            prompts_dir=_PROMPTS_DIR,
            effort_split="high",
            effort_subsplit="medium",
            effort_render="low",
        )
        acc2 = UsageAccumulator.from_existing(saved_task.usage)
        session2 = TaskCheckpointSession(
            task=saved_task,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "run2",
            usage_accumulator=acc2,
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        telemetry = RouterTelemetryRegistry()
        from lecturelog.infrastructure.llm.telemetry import bind_task_telemetry

        with bind_task_telemetry("t-corrupt", telemetry):
            res2 = await struct2.structurize(
                srt_path=srt_path,
                output_dir=tmp_path / "run2" / "struct",
                checkpoints=session2,
            )

        stages_called = [(c["stage"], c["work_unit"]) for c in llm2.calls]
        # split_topics не вызывался; subsplit вызван ТОЛЬКО для повреждённой темы #1.
        assert ("split_topics", "lecture") not in stages_called
        assert ("subsplit", "topic:0") not in stages_called
        assert ("subsplit", "topic:1") in stages_called
        assert len(res2.topics) == 2
        assert len(res2.topics[1].sections) == 2

        # Затронутая зависимость section_plan пересобрана с новым отпечатком.
        reloaded = await repo.get("t-corrupt")
        assert reloaded is not None
        cp_after = parse_task_checkpoints(reloaded.checkpoints)
        assert cp_after.section_plan is not None
        assert cp_after.section_plan.fingerprint != old_section_plan_fp
        assert cp_after.section_plan.section_count == 3

        # Телеметрия зафиксировала checkpoint_hit для split_topics и topic:0.
        summary = telemetry.summary_for("t-corrupt")
        assert summary.checkpoint_hits == 2
        assert summary.by_stage["split_topics"].checkpoint_hits == 1
        assert summary.by_stage["subsplit"].checkpoint_hits == 1
        series_metrics = {s["metric"] for s in telemetry.metrics_snapshot().series()}
        assert "router_checkpoint_hits_total" in series_metrics
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_incompatible_plan_ids_never_mix(tmp_path: Path):
    repo, engine = await _make_sqlite_repo()
    try:
        task = Task(task_id="t-planid", source_kind="audio", status=TaskStatus.PROCESSING)
        await repo.create(task)
        storage = _TrackingStorage()
        session = TaskCheckpointSession(
            task=task,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "wd",
            usage_accumulator=UsageAccumulator(),
        )
        srt_sha = sha256_text(_SAMPLE_SRT)
        topics_a = [{"title": "Тема A", "start": "00:00:00,000", "end": "00:00:40,000"}]
        fp_a = compute_topics_plan_fingerprint(
            srt_sha256=srt_sha,
            cue_count=4,
            compact_transcript=False,
            representation_version="raw_v1",
            prompt_file="split_topics_v1.md",
            prompt_sha256="pa",
            effort="medium",
            models=["m1"],
        )
        plan_a = compute_plan_id(fp_a, topics_a)
        await session.save_topics_plan(
            plan_id=plan_a, fingerprint=fp_a, srt_sha256=srt_sha, topics_data=topics_a, model="m1"
        )
        await session.save_topic_subsplit(
            plan_id=plan_a,
            topic_index=0,
            fingerprint="sub-fp-a",
            srt_sha256=srt_sha,
            sections=[{"title": "S1", "start": "00:00:00,000", "end": "00:00:40,000"}],
            model="m1",
        )

        # Нельзя сохранить subsplit от другого plan_id поверх текущего плана.
        with pytest.raises(ValueError, match="несовместимый plan_id"):
            await session.save_topic_subsplit(
                plan_id="plan-other",
                topic_index=0,
                fingerprint="sub-fp-b",
                srt_sha256=srt_sha,
                sections=[{"title": "S2", "start": "00:00:00,000", "end": "00:00:40,000"}],
                model="m1",
            )

        # Загрузка subsplit с другим plan_id возвращает None.
        assert (
            await session.load_topic_subsplit(
                plan_id="plan-other",
                topic_index=0,
                fingerprint="sub-fp-a",
                srt_sha256=srt_sha,
                allowed_models=["m1"],
            )
            is None
        )

        # Сохранение нового плана B очищает subsplits от старого плана A.
        topics_b = [
            {"title": "Тема B1", "start": "00:00:00,000", "end": "00:00:20,000"},
            {"title": "Тема B2", "start": "00:00:20,000", "end": "00:00:40,000"},
        ]
        fp_b = compute_topics_plan_fingerprint(
            srt_sha256=srt_sha,
            cue_count=4,
            compact_transcript=False,
            representation_version="raw_v1",
            prompt_file="split_topics_v1.md",
            prompt_sha256="pb",
            effort="medium",
            models=["m1"],
        )
        plan_b = compute_plan_id(fp_b, topics_b)
        await session.save_topics_plan(
            plan_id=plan_b, fingerprint=fp_b, srt_sha256=srt_sha, topics_data=topics_b, model="m1"
        )
        assert session.state.topic_subsplits == {}
        assert session.state.section_plan is None
    finally:
        await engine.dispose()


# ── 5. Без удвоения usage, без отката progress_pct, изоляция другой задачи ───


@pytest.mark.asyncio
async def test_checkpoint_hit_does_not_double_usage_or_rollback_progress_and_isolates_tasks(
    tmp_path: Path,
):
    repo, engine = await _make_sqlite_repo()
    try:
        clock = _MutableClock()
        storage = _TrackingStorage()
        audio_bytes = b"audio-bytes-for-checkpoint-isolation"
        audio_path = tmp_path / "lec.mp3"
        audio_path.write_bytes(audio_bytes)
        media_sha = hashlib.sha256(audio_bytes).hexdigest()
        media_key = "tasks/task-a/inputs/media/lec.mp3"
        storage.objects[media_key] = audio_bytes

        task_a = Task(
            task_id="task-a",
            source_kind="audio",
            status=TaskStatus.PENDING,
            input_manifest={
                "schema_version": 1,
                "source_kind": "audio",
                "media_kind": "audio",
                "slides_mode": "none",
                "media_artifact": {
                    "key": media_key,
                    "filename": "lec.mp3",
                    "sha256": media_sha,
                    "size_bytes": len(audio_bytes),
                },
            },
        )
        await repo.create(task_a)
        claimed_a = await repo.try_claim("task-a", "w-1", timedelta(minutes=5), now=clock())
        assert claimed_a is not None
        lease_a = TaskLease(
            task_id="task-a",
            owner_id="w-1",
            lease_token=claimed_a.lease_token,
            lease_expires_at=claimed_a.lease_expires_at,
            attempt_count=claimed_a.attempt_count,
            deadline_at=claimed_a.deadline_at,
        )

        topics_resp = [{"title": "Тема 1", "start": "00:00:00,000", "end": "00:00:40,000"}]
        subsplits_resp = [[{"title": "Раздел 1", "start": "00:00:00,000", "end": "00:00:40,000"}]]

        render_entered = asyncio.Event()
        render_gate = asyncio.Event()

        class _PauseOnRenderLlm(_ScriptedLlmClient):
            async def call(self, prompt, models, images=None, on_usage=None, effort="medium"):
                from lecturelog.infrastructure.llm.telemetry import _current_operation

                op = _current_operation.get()
                if op is not None and op.stage == "render":
                    render_entered.set()
                    await render_gate.wait()
                return await super().call(
                    prompt=prompt, models=models, images=images, on_usage=on_usage, effort=effort
                )

        transcriber1 = _FakeTranscriber()
        llm1 = _PauseOnRenderLlm(topics_response=topics_resp, subsplit_responses=subsplits_resp)
        struct1 = GeminiStructurizer(
            gemini_client=llm1,
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="low",
        )
        svc1 = PipelineService(
            repository=repo,
            transcriber=transcriber1,
            structurizer=struct1,
            audio_cutter=_FakeCutter(),
            exporter=_FakeExporter(),
            progress_plan_factory=ProgressPlan.for_audio,
            storage=storage,
            clock=clock,
        )
        run_task = asyncio.create_task(
            svc1.run(
                task=claimed_a,
                source=AudioSource(path=audio_path),
                slide_provider=None,
                work_dir=tmp_path / "run_a1",
                lease=lease_a,
            )
        )
        await asyncio.wait_for(render_entered.wait(), timeout=5.0)
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task
        after_first = await repo.get("task-a")
        assert after_first is not None
        assert after_first.status == TaskStatus.PROCESSING
        first_transcribe_seconds = after_first.usage["transcribe"]["audio_seconds"]
        first_struct_calls = after_first.usage["structurize"]["by_model"][
            "google/gemini-3.6-flash"
        ]["calls"]
        assert transcriber1.calls == 1
        assert first_transcribe_seconds == 40
        assert first_struct_calls == 2  # split_topics + subsplit

        # Имитируем повторный запуск задачи новым владельцем с пустым work_dir при progress_pct=77.
        after_first.progress_pct = 77
        await repo.update(after_first)
        clock.advance(minutes=10)
        claimed_a2 = await repo.try_claim("task-a", "w-2", timedelta(minutes=5), now=clock())
        assert claimed_a2 is not None
        lease_a2 = TaskLease(
            task_id="task-a",
            owner_id="w-2",
            lease_token=claimed_a2.lease_token,
            lease_expires_at=claimed_a2.lease_expires_at,
            attempt_count=claimed_a2.attempt_count,
            deadline_at=claimed_a2.deadline_at,
        )

        progress_history: list[int] = []
        orig_update_fenced = repo.update_fenced

        async def _spy_update_fenced(t: Task, **kwargs: Any) -> bool:
            progress_history.append(t.progress_pct)
            return await orig_update_fenced(t, **kwargs)

        repo.update_fenced = _spy_update_fenced  # type: ignore[method-assign]
        try:
            transcriber2 = _FakeTranscriber()
            llm2 = _ScriptedLlmClient(
                topics_response=topics_resp, subsplit_responses=subsplits_resp
            )
            struct2 = GeminiStructurizer(
                gemini_client=llm2,
                split_models=["google/gemini-3.6-flash"],
                subsplit_models=["google/gemini-3.6-flash"],
                render_models=["google/gemini-3.6-flash"],
                concurrency_subsplit=1,
                concurrency_render=1,
                prompts_dir=_PROMPTS_DIR,
                effort_split="medium",
                effort_subsplit="medium",
                effort_render="low",
            )
            telemetry2 = RouterTelemetryRegistry()
            svc2 = PipelineService(
                repository=repo,
                transcriber=transcriber2,
                structurizer=struct2,
                audio_cutter=_FakeCutter(),
                exporter=_FakeExporter(),
                progress_plan_factory=ProgressPlan.for_audio,
                storage=storage,
                telemetry=telemetry2,
                clock=clock,
            )
            await svc2.run(
                task=claimed_a2,
                source=AudioSource(path=audio_path),
                slide_provider=None,
                work_dir=tmp_path / "run_a2_empty",
                lease=lease_a2,
            )
        finally:
            repo.update_fenced = orig_update_fenced  # type: ignore[method-assign]

        # STT, split_topics, subsplit не вызывались (только render).
        assert transcriber2.calls == 0
        assert [c["stage"] for c in llm2.calls] == ["render"]
        # Прогресс ни разу не откатился ниже 77.
        assert progress_history
        assert min(progress_history) >= 77

        # Расход transcribe не удвоился, а в structurize добавился только 1 render-вызов.
        after_second = await repo.get("task-a")
        assert after_second is not None
        assert after_second.usage["transcribe"]["audio_seconds"] == first_transcribe_seconds
        second_struct_calls = after_second.usage["structurize"]["by_model"][
            "google/gemini-3.6-flash"
        ]["calls"]
        assert second_struct_calls == first_struct_calls + 1

        # Телеметрия: 4 попадания в чекпоинт (transcribe, split_topics, subsplit, section_plan).
        summary2 = telemetry2.summary_for("task-a")
        assert summary2.checkpoint_hits == 4

        # Изоляция: другая задача task-b не может прочитать чекпоинты task-a даже при подмене ссылки
        # или копировании объекта под свой префикс.
        task_b = Task(
            task_id="task-b",
            source_kind="audio",
            status=TaskStatus.PROCESSING,
            checkpoints=copy.deepcopy(after_second.checkpoints),
        )
        await repo.create(task_b)
        session_b = TaskCheckpointSession(
            task=task_b,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "run_b",
            usage_accumulator=UsageAccumulator(),
        )
        cp_a = parse_task_checkpoints(after_second.checkpoints)
        assert cp_a.transcript is not None and cp_a.topics_plan is not None
        assert (
            await session_b.load_transcript(
                fingerprint=cp_a.transcript.fingerprint,
                target_path=tmp_path / "run_b" / "transcript.srt",
            )
            is None
        )
        assert (
            await session_b.load_topics_plan(
                fingerprint=cp_a.topics_plan.fingerprint,
                srt_sha256=cp_a.topics_plan.srt_sha256,
                allowed_models=["google/gemini-3.6-flash"],
            )
            is None
        )

        # Даже при копировании объекта в префикс task-b внутренний task_id отклонит его.
        stolen_key = cp_a.topics_plan.artifact.key.replace("tasks/task-a/", "tasks/task-b/")
        storage.objects[stolen_key] = storage.objects[cp_a.topics_plan.artifact.key]
        tampered = copy.deepcopy(after_second.checkpoints)
        tampered["topics_plan"]["artifact"]["key"] = stolen_key
        task_b.checkpoints = tampered
        session_b2 = TaskCheckpointSession(
            task=task_b,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "run_b2",
            usage_accumulator=UsageAccumulator(),
        )
        assert (
            await session_b2.load_topics_plan(
                fingerprint=cp_a.topics_plan.fingerprint,
                srt_sha256=cp_a.topics_plan.srt_sha256,
                allowed_models=["google/gemini-3.6-flash"],
            )
            is None
        )
    finally:
        await engine.dispose()


# ── 6. Ошибка хранилища (не 404) не ведёт к тихой перегенерации ──────────────


@pytest.mark.asyncio
async def test_storage_non_404_error_propagates_instead_of_silent_regeneration(tmp_path: Path):
    repo, engine = await _make_sqlite_repo()
    try:
        task = Task(task_id="t-s3err", source_kind="audio", status=TaskStatus.PROCESSING)
        await repo.create(task)
        storage = _TrackingStorage()
        srt_path = tmp_path / "transcript.srt"
        srt_path.write_text(_SAMPLE_SRT, encoding="utf-8")

        session = TaskCheckpointSession(
            task=task,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "wd",
            usage_accumulator=UsageAccumulator(),
        )
        await session.save_transcript(srt_path=srt_path, fingerprint="fp-s3")

        storage.fail_download_exc = ConnectionError("s3 unavailable")
        with pytest.raises(ConnectionError, match="s3 unavailable"):
            await session.load_transcript(
                fingerprint="fp-s3",
                target_path=tmp_path / "wd2" / "transcript.srt",
            )
    finally:
        await engine.dispose()


# ── 7. /transcript fallback при отсутствии локального work_dir ───────────────


@pytest.mark.asyncio
async def test_transcript_endpoint_falls_back_to_checkpoint_when_work_dir_missing(tmp_path: Path):
    repo, engine = await _make_sqlite_repo()
    try:
        storage = _TrackingStorage()
        work_dir = tmp_path / "work"
        work_dir.mkdir(parents=True, exist_ok=True)

        task = Task(
            task_id="t-tr-fallback",
            source_kind="audio",
            status=TaskStatus.PROCESSING,
            stage=PipelineStage.STRUCTURIZE,
            progress_pct=45,
        )
        await repo.create(task)

        srt_file = tmp_path / "seed.srt"
        srt_file.write_text(_SAMPLE_SRT, encoding="utf-8")
        session = TaskCheckpointSession(
            task=task,
            repository=repo,
            storage=storage,
            work_dir=work_dir / task.task_id,
            usage_accumulator=UsageAccumulator(),
        )
        ref = await session.save_transcript(
            srt_path=srt_file,
            fingerprint="fp-tr",
            stage=PipelineStage.STRUCTURIZE,
            progress_pct=45,
        )

        # Удаляем локальный work_dir — как после рестарта контейнера.
        shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        app = create_app()
        app.dependency_overrides[deps.get_repository] = lambda: repo
        app.dependency_overrides[deps.get_work_dir] = lambda: work_dir
        app.dependency_overrides[deps.get_storage] = lambda: storage

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_srt = await client.get(f"/api/v1/tasks/{task.task_id}/transcript?format=srt")
            assert r_srt.status_code == 200
            assert "Алгоритм Raft" in r_srt.text

            r_txt = await client.get(f"/api/v1/tasks/{task.task_id}/transcript?format=txt")
            assert r_txt.status_code == 200
            assert "Алгоритм Raft" in r_txt.text
            assert "-->" not in r_txt.text

            # Повреждённый чекпоинт (несовпадение SHA-256) не отдаётся.
            storage.objects[ref.artifact.key] = b"corrupted-srt"
            r_bad = await client.get(f"/api/v1/tasks/{task.task_id}/transcript?format=srt")
            assert r_bad.status_code == 202

            # Подмена ключа на чужую задачу отклоняется.
            other_key = "tasks/other-task/checkpoints/transcript/fake.srt"
            storage.objects[other_key] = _SAMPLE_SRT.encode("utf-8")
            corrupted_cp = copy.deepcopy(task.checkpoints)
            corrupted_cp["transcript"]["artifact"]["key"] = other_key
            corrupted_cp["transcript"]["artifact"]["sha256"] = hashlib.sha256(
                storage.objects[other_key]
            ).hexdigest()
            corrupted_cp["transcript"]["artifact"]["size_bytes"] = len(storage.objects[other_key])
            task.checkpoints = corrupted_cp
            await repo.update(task)

            r_foreign = await client.get(f"/api/v1/tasks/{task.task_id}/transcript?format=srt")
            assert r_foreign.status_code == 202
    finally:
        await engine.dispose()
