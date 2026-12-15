from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from lecturelog.application.checkpoints import TaskCheckpointSession
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.usage_accumulator import UsageAccumulator
from lecturelog.domain.checkpoints import (
    CHECKPOINTS_SCHEMA_VERSION,
    FINAL_STRUCTURE_PROCESSING_VERSION,
    SECTION_RENDER_PROCESSING_VERSION,
    FinalStructureCheckpointRef,
    IndeterminateUnitRef,
    RenderedSectionCheckpointRef,
    TaskCheckpoints,
    compute_final_structure_fingerprint,
    compute_rendered_section_fingerprint,
    final_structure_checkpoint_key,
    is_valid_checkpoint_key,
    parse_task_checkpoints,
    rendered_section_checkpoint_key,
    sha256_text,
    validate_rendered_section_content,
)
from lecturelog.domain.durable_inputs import StoredArtifactRef
from lecturelog.domain.enums import PipelineStage, TaskStatus
from lecturelog.domain.exceptions import LlmCallError, LlmOutputError
from lecturelog.domain.media_source import AudioSource, VideoFileSource
from lecturelog.domain.models import Section, Task, TaskLease, Topic
from lecturelog.domain.ports import ExportResult, SlideImage
from lecturelog.domain.slides import (
    SlideAsset,
    SlideAssignment,
    SlideCatalogEntry,
    SlidePlacement,
    TranscriptRepresentationInfo,
)
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    current_operation,
)
from lecturelog.infrastructure.persistence.orm import Base
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.slides.alignment.service import AlignmentResult
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from tests.support.fake_storage import FakeStorage


def test_rendered_section_fingerprint_tracks_all_dependencies_and_ignores_model_order() -> None:
    base_kwargs = {
        "plan_id": "plan-abc123",
        "section_plan_fingerprint": "sp-fp-1",
        "srt_sha256": "srt-sha-1",
        "section_index": 0,
        "title": "Алгоритм Raft",
        "start": "00:00:00,000",
        "end": "00:03:00,000",
        "cue_range": (1, 12),
        "fragment_sha256": sha256_text("речь раздела"),
        "compact_transcript": False,
        "representation_version": "raw_v1",
        "slide_context_sha256": sha256_text("ENIAC, Raft"),
        "images_sha256": ["img-sha-1", "img-sha-2"],
        "prompt_file": "section_v1.md",
        "prompt_sha256": "prompt-sha-1",
        "effort": "medium",
        "models": ["google/gemini-3.6-flash", "google/gemini-3.8-flash"],
    }
    fp_base = compute_rendered_section_fingerprint(**base_kwargs)

    # Перестановка равноценных резервов не сбрасывает проверенный текст.
    fp_reordered = compute_rendered_section_fingerprint(
        **{**base_kwargs, "models": ["google/gemini-3.8-flash", "google/gemini-3.6-flash"]}
    )
    assert fp_reordered == fp_base

    # Каждая зависимость меняет отпечаток.
    mutations = [
        {"cue_range": (1, 13)},
        {"start": "00:00:01,000"},
        {"end": "00:03:05,000"},
        {"title": "Другой заголовок"},
        {"fragment_sha256": sha256_text("изменённая речь")},
        {"slide_context_sha256": sha256_text("ENIAC, Raft, Paxos")},
        {"images_sha256": ["img-sha-1", "img-sha-3"]},
        {"prompt_sha256": "prompt-sha-2"},
        {"effort": "high"},
        {"models": ["google/gemini-3.5-flash-lite"]},
        {"quality_policy_version": "v2"},
        {"schema_version": CHECKPOINTS_SCHEMA_VERSION + 1},
    ]
    for patch in mutations:
        assert compute_rendered_section_fingerprint(**{**base_kwargs, **patch}) != fp_base


def test_validate_rendered_section_content_rejects_empty_and_truncated_fragments() -> None:
    assert validate_rendered_section_content("  Нормальный текст раздела.\n") == (
        "Нормальный текст раздела."
    )
    valid_with_code = "Описание:\n\n```python\nx = 1\n```\n\nФормула:\n\n$$\na + b = c\n$$\n"
    assert validate_rendered_section_content(valid_with_code) == valid_with_code.strip()

    for bad in [
        "",
        "   \n\t  ",
        None,
        123,
        "<!-- slide:1 -->\n<!-- slide:2 -->",
        "Начало текста\n```python\ndef broken():\n    return 1",
        "Начало текста\n~~~\nunclosed tilde fence",
        "Формула оборвана:\n$$\nE = mc^2",
    ]:
        with pytest.raises(ValueError):
            validate_rendered_section_content(bad)


def test_checkpoint_keys_and_task_checkpoints_diagnostic_omit_hashes_and_keys() -> None:
    sec_key = rendered_section_checkpoint_key("task-1", "plan-1", 2, "a" * 64)
    fin_key = final_structure_checkpoint_key("task-1", "b" * 64)
    assert is_valid_checkpoint_key("task-1", sec_key)
    assert is_valid_checkpoint_key("task-1", fin_key)
    assert not is_valid_checkpoint_key("task-2", sec_key)

    fp_fin = compute_final_structure_fingerprint(
        srt_sha256="srt-1",
        media_kind="audio",
        slides_origin="none",
        slides_signature="slides-0",
        structurize_config={"mode": "legacy"},
        plan_id="plan-1",
    )
    assert fp_fin != compute_final_structure_fingerprint(
        srt_sha256="srt-1",
        media_kind="video",
        slides_origin="none",
        slides_signature="slides-0",
        structurize_config={"mode": "legacy"},
        plan_id="plan-1",
    )

    state = TaskCheckpoints(
        rendered_sections={
            "0": RenderedSectionCheckpointRef(
                plan_id="plan-1",
                section_index=0,
                fingerprint="fp-sec-0",
                srt_sha256="srt-1",
                content_sha256="c" * 64,
                model="google/gemini-3.6-flash",
                effort="medium",
                artifact=StoredArtifactRef(
                    key=sec_key,
                    filename="section_0.json",
                    sha256="a" * 64,
                    size_bytes=120,
                ),
                created_at="2026-12-15T12:00:00+00:00",
            )
        },
        final_structure=FinalStructureCheckpointRef(
            plan_id="plan-1",
            fingerprint=fp_fin,
            srt_sha256="srt-1",
            media_kind="audio",
            slides_origin="none",
            topic_count=1,
            section_count=1,
            artifact=StoredArtifactRef(
                key=fin_key,
                filename="final.json",
                sha256="b" * 64,
                size_bytes=300,
            ),
            created_at="2026-12-15T12:01:00+00:00",
        ),
        indeterminate_units={
            "render:section:1": IndeterminateUnitRef(
                stage="render",
                work_unit="section:1",
                attempts=1,
                reason="checkpoint_save_failed",
                model="google/gemini-3.6-flash",
                effort="medium",
                updated_at="2026-12-15T12:02:00+00:00",
            )
        },
    )
    reparsed = parse_task_checkpoints(state.model_dump(mode="json"))
    assert "0" in reparsed.rendered_sections
    assert reparsed.final_structure is not None
    assert reparsed.indeterminate_units["render:section:1"].attempts == 1
    assert reparsed.rendered_sections["0"].processing_version == SECTION_RENDER_PROCESSING_VERSION
    assert reparsed.final_structure.processing_version == FINAL_STRUCTURE_PROCESSING_VERSION

    diag = reparsed.diagnostic_dict()
    diag_str = str(diag)
    assert "a" * 64 not in diag_str
    assert "b" * 64 not in diag_str
    assert "c" * 64 not in diag_str
    assert sec_key not in diag_str
    assert fin_key not in diag_str
    assert diag["rendered_sections"]["0"]["model"] == "google/gemini-3.6-flash"
    assert diag["final_structure"]["present"] is True
    assert diag["indeterminate_units"]["render:section:1"]["attempts"] == 1


class _MutableClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 15, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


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
        self.fail_download_exc: Exception | None = None

    async def upload_file(self, local_path: Path, key: str) -> None:
        self.upload_calls.append(key)
        await super().upload_file(local_path, key)

    async def download_file(self, key: str, local_path: Path) -> None:
        if self.fail_download_exc is not None:
            raise self.fail_download_exc
        await super().download_file(key, local_path)


class _FlakyRepoProxy:
    def __init__(
        self,
        delegate: PostgresTaskRepository,
        *,
        fail_update_errors: list[Exception] | None = None,
    ) -> None:
        self._delegate = delegate
        self._fail_update_errors = list(fail_update_errors or [])
        self.update_fenced_calls = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)

    async def update_fenced(
        self, task: Task, *, owner_id: str, lease_token: int, now: datetime
    ) -> bool:
        self.update_fenced_calls += 1
        if self._fail_update_errors:
            raise self._fail_update_errors.pop(0)
        return await self._delegate.update_fenced(
            task, owner_id=owner_id, lease_token=lease_token, now=now
        )


@pytest.mark.asyncio
async def test_session_rendered_section_roundtrip_sha_corruption_and_db_retry(
    tmp_path: Path,
) -> None:
    repo, engine = await _make_sqlite_repo()
    try:
        clock = _MutableClock()
        task = Task(task_id="a" * 32, source_kind="audio")
        await repo.create(task)
        claimed = await repo.try_claim(
            task.task_id,
            "worker-1",
            timedelta(minutes=5),
            now=clock(),
        )
        assert claimed is not None and claimed.lease_expires_at is not None
        lease = TaskLease(
            task_id=claimed.task_id,
            owner_id="worker-1",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at,
            attempt_count=claimed.attempt_count,
            deadline_at=claimed.deadline_at,
        )

        storage = _TrackingStorage()
        flaky_repo = _FlakyRepoProxy(
            repo,
            fail_update_errors=[
                OperationalError("UPDATE tasks", {}, Exception("db down")),
                TimeoutError("db timeout"),
            ],
        )
        session = TaskCheckpointSession(
            task=claimed,
            repository=flaky_repo,  # type: ignore[arg-type]
            storage=storage,
            work_dir=tmp_path / "w1",
            usage_accumulator=UsageAccumulator(),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
            db_retry_attempts=4,
            db_retry_base_delay_s=0.0,
        )

        # Пустой или оборванный раздел нельзя сохранить.
        with pytest.raises(ValueError):
            await session.save_rendered_section(
                plan_id="plan-1",
                section_index=0,
                fingerprint="fp-0",
                srt_sha256="srt-1",
                title="Раздел 1",
                start="00:00:00",
                end="00:00:20",
                content="```python\nx = 1",
                model="google/gemini-3.6-flash",
                effort="medium",
            )

        # Записываем неопределённый исход, затем успешное сохранение его очищает.
        await session.record_indeterminate_unit(
            stage="render",
            work_unit="section:0",
            reason="checkpoint_save_failed",
            model="google/gemini-3.6-flash",
            effort="medium",
        )
        assert session.get_indeterminate_attempts(stage="render", work_unit="section:0") == 1

        # Временный сбой БД повторяет только коммит в БД, без повторной заливки в Storage.
        ref = await session.save_rendered_section(
            plan_id="plan-1",
            section_index=0,
            fingerprint="fp-0",
            srt_sha256="srt-1",
            title="Раздел 1",
            start="00:00:00",
            end="00:00:20",
            content="Полный конспект первого раздела.",
            model="google/gemini-3.6-flash",
            effort="medium",
            stage_progress_pct=70,
        )
        assert len(storage.upload_calls) == 1
        assert flaky_repo.update_fenced_calls == 4  # 1 indeterminate + 2 fails + 1 ok
        assert session.get_indeterminate_attempts(stage="render", work_unit="section:0") == 0

        # Загрузка с нового экземпляра (без локального work_dir) проходит.
        reloaded_task = await repo.get(task.task_id)
        assert reloaded_task is not None
        session2 = TaskCheckpointSession(
            task=reloaded_task,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "w2",
            usage_accumulator=UsageAccumulator.from_existing(reloaded_task.usage),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        loaded = await session2.load_rendered_section(
            plan_id="plan-1",
            section_index=0,
            fingerprint="fp-0",
            srt_sha256="srt-1",
            allowed_models=["google/gemini-3.6-flash"],
        )
        assert loaded is not None
        assert loaded.content == "Полный конспект первого раздела."

        # Повреждение SHA-256 в хранилище отклоняет чекпоинт.
        storage.objects[ref.artifact.key] = b"corrupted-bytes"
        assert (
            await session2.load_rendered_section(
                plan_id="plan-1",
                section_index=0,
                fingerprint="fp-0",
                srt_sha256="srt-1",
                allowed_models=["google/gemini-3.6-flash"],
            )
            is None
        )

        # Сетевой сбой хранилища (не 404) пробрасывается, не маскируясь под miss.
        storage.fail_download_exc = RuntimeError("storage unavailable")
        with pytest.raises(RuntimeError, match="storage unavailable"):
            await session2.load_rendered_section(
                plan_id="plan-1",
                section_index=0,
                fingerprint="fp-0",
                srt_sha256="srt-1",
                allowed_models=["google/gemini-3.6-flash"],
            )
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_session_final_structure_roundtrip_and_corruption_guard(tmp_path: Path) -> None:
    repo, engine = await _make_sqlite_repo()
    try:
        clock = _MutableClock()
        task = Task(task_id="b" * 32, source_kind="audio")
        await repo.create(task)
        claimed = await repo.try_claim(
            task.task_id,
            "worker-1",
            timedelta(minutes=5),
            now=clock(),
        )
        assert claimed is not None and claimed.lease_expires_at is not None
        lease = TaskLease(
            task_id=claimed.task_id,
            owner_id="worker-1",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at,
            attempt_count=claimed.attempt_count,
            deadline_at=claimed.deadline_at,
        )

        storage = _TrackingStorage()
        session = TaskCheckpointSession(
            task=claimed,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "w1",
            usage_accumulator=UsageAccumulator(),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        topics = [
            Topic(
                title="Тема 1",
                start="00:00:00",
                end="00:00:40",
                sections=[
                    Section(
                        title="Раздел 1.1",
                        start="00:00:00",
                        end="00:00:20",
                        content="Абзац 1.\n\n<!-- slide:1 -->\n\nАбзац 2.",
                        slide_indices=[1],
                    )
                ],
                slide_indices=[1],
            )
        ]
        placements = (
            SlidePlacement(
                slide_num=1,
                output_kind="inline",
                global_section_id=0,
                block_index=0,
                side="after",
                anchor_confidence="verified",
            ),
        )
        rep = TranscriptRepresentationInfo(
            version="raw_v1",
            fingerprint="rep-fp-1",
            compact_enabled=False,
            prompt_versions={"render": "section_v1.md"},
            source_srt_sha256="srt-1",
            cue_count=4,
        )
        ref = await session.save_final_structure(
            plan_id="plan-1",
            fingerprint="fin-fp-1",
            srt_sha256="srt-1",
            media_kind="audio",
            slides_origin="document",
            topics=topics,
            slide_placements=placements,
            representation=rep,
            alignment_diagnostic={"mode": "v2", "slides": 1},
            stage=PipelineStage.STRUCTURIZE,
            stage_progress_pct=100,
        )
        assert ref.topic_count == 1
        assert ref.section_count == 1

        reloaded_task = await repo.get(task.task_id)
        assert reloaded_task is not None
        session2 = TaskCheckpointSession(
            task=reloaded_task,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "w2",
            usage_accumulator=UsageAccumulator.from_existing(reloaded_task.usage),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        loaded = await session2.load_final_structure(
            fingerprint="fin-fp-1",
            srt_sha256="srt-1",
            media_kind="audio",
            slides_origin="document",
            plan_id="plan-1",
        )
        assert loaded is not None
        assert len(loaded.topics) == 1
        assert loaded.topics[0].sections[0].content == "Абзац 1.\n\n<!-- slide:1 -->\n\nАбзац 2."
        assert loaded.slide_placements == placements
        assert loaded.representation == rep
        assert loaded.alignment_diagnostic == {"mode": "v2", "slides": 1}

        # Повреждение SHA-256 отклоняет final_structure.
        storage.objects[ref.artifact.key] = b"{broken"
        assert (
            await session2.load_final_structure(
                fingerprint="fin-fp-1",
                srt_sha256="srt-1",
                media_kind="audio",
                slides_origin="document",
                plan_id="plan-1",
            )
            is None
        )
    finally:
        await engine.dispose()


_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"

_THREE_SECTION_SRT = (
    "1\n00:00:00,000 --> 00:00:10,000\nВведение в распределённые системы.\n\n"
    "2\n00:00:10,000 --> 00:00:20,000\nПротокол Raft и выборы лидера.\n\n"
    "3\n00:00:20,000 --> 00:00:30,000\nРепликация журнала и кворум.\n"
)

_TOPICS_1 = [{"title": "Тема 1", "start": "00:00:00,000", "end": "00:00:30,000"}]
_SECTIONS_3 = [
    {"title": "Раздел 1", "start": "00:00:00,000", "end": "00:00:10,000"},
    {"title": "Раздел 2", "start": "00:00:10,000", "end": "00:00:20,000"},
    {"title": "Раздел 3", "start": "00:00:20,000", "end": "00:00:30,000"},
]


class _ScriptedStructurizeLlm:
    def __init__(
        self,
        *,
        render_responses: dict[str, Any] | None = None,
        delays: dict[str, float] | None = None,
        max_attempts_required: int = 3,
    ) -> None:
        self.calls: list[tuple[str, str]] = []
        self._render_responses = dict(render_responses or {})
        self._delays = dict(delays or {})
        self._max_attempts_required = max_attempts_required

    async def call(
        self,
        prompt: str,
        models: list[str],
        images: list[bytes] | None = None,
        on_usage: Any = None,
        effort: str | None = None,
        **kwargs: Any,
    ) -> str:
        op = current_operation()
        stage = op.stage if op else "unknown"
        unit = op.work_unit if op else "unknown"
        self.calls.append((stage, unit))

        if unit in self._delays:
            await asyncio.sleep(self._delays[unit])

        if on_usage is not None:
            res = on_usage({"model": models[0], "prompt": 100, "output": 50})
            if asyncio.iscoroutine(res):
                await res

        if stage == "split_topics":
            return json.dumps(_TOPICS_1, ensure_ascii=False)
        if stage == "subsplit":
            return json.dumps(_SECTIONS_3, ensure_ascii=False)
        if stage == "render":
            resp = self._render_responses.get(unit, f"Конспект для {unit}.")
            if isinstance(resp, Exception):
                raise resp
            if callable(resp):
                return resp(prompt, images)
            return str(resp)
        raise AssertionError(f"Неожиданная стадия LLM: {stage}/{unit}")


@pytest.mark.asyncio
async def test_structurizer_resumes_after_mid_render_crash_and_rejects_truncated_section(
    tmp_path: Path,
) -> None:
    repo, engine = await _make_sqlite_repo()
    try:
        clock = _MutableClock()
        task = Task(task_id="c" * 32, source_kind="audio")
        await repo.create(task)
        claimed = await repo.try_claim(task.task_id, "w-1", timedelta(minutes=5), now=clock())
        assert claimed is not None and claimed.lease_expires_at is not None
        lease = TaskLease(
            task_id=claimed.task_id,
            owner_id="w-1",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at,
        )
        storage = _TrackingStorage()
        telemetry = RouterTelemetryRegistry()

        # Запуск 1: разделы 0 и 1 успешны, раздел 2 возвращает обрывок (незакрытый code fence).
        llm1 = _ScriptedStructurizeLlm(
            render_responses={
                "section:0": "Конспект первого раздела.",
                "section:1": "Конспект второго раздела.",
                "section:2": "Начало третьего раздела\n```python\ndef cut_off():",
            }
        )
        srt1 = tmp_path / "run1" / "transcript.srt"
        srt1.parent.mkdir(parents=True, exist_ok=True)
        srt1.write_text(_THREE_SECTION_SRT, encoding="utf-8")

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
        structurizer1 = GeminiStructurizer(
            gemini_client=llm1,  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
        )
        with (
            bind_task_telemetry(task.task_id, telemetry),
            pytest.raises((LlmOutputError, BaseExceptionGroup)),
        ):
            await structurizer1.structurize(
                srt_path=srt1,
                output_dir=tmp_path / "run1" / "out",
                on_usage=lambda p: acc1.record_llm("structurize", p),
                checkpoints=session1,
            )

        # Разделы 0 и 1 сохранены в PG + MinIO, раздел 2 (обрывок) — НЕ сохранён.
        reloaded = await repo.get(task.task_id)
        assert reloaded is not None
        cp_state = parse_task_checkpoints(reloaded.checkpoints)
        assert set(cp_state.rendered_sections.keys()) == {"0", "1"}

        # Запуск 2 без локального run1: вызывается LLM ТОЛЬКО для section:2.
        llm2 = _ScriptedStructurizeLlm(
            render_responses={"section:2": "Полный конспект третьего раздела."}
        )
        srt2 = tmp_path / "run2" / "transcript.srt"
        srt2.parent.mkdir(parents=True, exist_ok=True)
        srt2.write_text(_THREE_SECTION_SRT, encoding="utf-8")
        acc2 = UsageAccumulator.from_existing(reloaded.usage)
        session2 = TaskCheckpointSession(
            task=reloaded,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "run2",
            usage_accumulator=acc2,
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        structurizer2 = GeminiStructurizer(
            gemini_client=llm2,  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=2,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
        )
        with bind_task_telemetry(task.task_id, telemetry):
            res = await structurizer2.structurize(
                srt_path=srt2,
                output_dir=tmp_path / "run2" / "out",
                on_usage=lambda p: acc2.record_llm("structurize", p),
                checkpoints=session2,
            )

        assert llm2.calls == [("render", "section:2")]
        assert [s.content for s in res.topics[0].sections] == [
            "Конспект первого раздела.",
            "Конспект второго раздела.",
            "Полный конспект третьего раздела.",
        ]
        summary = telemetry.summary_for(task.task_id)
        assert summary.by_stage["render"].checkpoint_hits == 2
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_structurizer_parallel_out_of_order_preserves_canonical_order(tmp_path: Path) -> None:
    repo, engine = await _make_sqlite_repo()
    try:
        clock = _MutableClock()
        task = Task(task_id="d" * 32, source_kind="audio")
        await repo.create(task)
        claimed = await repo.try_claim(task.task_id, "w-1", timedelta(minutes=5), now=clock())
        assert claimed is not None and claimed.lease_expires_at is not None
        lease = TaskLease(
            task_id=claimed.task_id,
            owner_id="w-1",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at,
        )
        storage = _TrackingStorage()
        # section:2 завершается быстрее всех, section:0 — медленнее всех.
        llm = _ScriptedStructurizeLlm(
            render_responses={
                "section:0": "Текст A",
                "section:1": "Текст B",
                "section:2": "Текст C",
            },
            delays={"section:0": 0.06, "section:1": 0.03, "section:2": 0.0},
        )
        srt = tmp_path / "transcript.srt"
        srt.write_text(_THREE_SECTION_SRT, encoding="utf-8")
        session = TaskCheckpointSession(
            task=claimed,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "w1",
            usage_accumulator=UsageAccumulator(),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        structurizer = GeminiStructurizer(
            gemini_client=llm,  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=3,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
        )
        res = await structurizer.structurize(
            srt_path=srt,
            output_dir=tmp_path / "out",
            checkpoints=session,
        )
        assert [s.title for s in res.topics[0].sections] == ["Раздел 1", "Раздел 2", "Раздел 3"]
        assert [s.content for s in res.topics[0].sections] == ["Текст A", "Текст B", "Текст C"]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_structurizer_glossary_change_invalidates_only_dependent_section(
    tmp_path: Path,
) -> None:
    repo, engine = await _make_sqlite_repo()
    try:
        clock = _MutableClock()
        task = Task(task_id="e" * 32, source_kind="audio")
        await repo.create(task)
        claimed = await repo.try_claim(task.task_id, "w-1", timedelta(minutes=5), now=clock())
        assert claimed is not None and claimed.lease_expires_at is not None
        lease = TaskLease(
            task_id=claimed.task_id,
            owner_id="w-1",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at,
        )
        storage = _TrackingStorage()
        slide_img = tmp_path / "slide1.png"
        slide_img.write_bytes(b"fake-png-slide-1")
        slide_assets = [
            SlideAsset(
                slide_num=1,
                path=slide_img,
                origin="document",
                extracted_text="Raft consensus",
                native_text_quality="good",
            )
        ]

        class _FakeAlignment:
            def __init__(self, proper_nouns: tuple[str, ...]) -> None:
                self._proper_nouns = proper_nouns

            async def align(self, **kwargs: Any) -> AlignmentResult:
                return AlignmentResult(
                    assignments=(
                        SlideAssignment(
                            slide_num=1,
                            match_status="discussed",
                            global_section_id=1,
                            evidence_block_ids=(2,),
                            anchor_s=12.0,
                            assignment_confidence="verified",
                            score=1.0,
                            reason_code="verified",
                        ),
                    ),
                    catalog={
                        1: SlideCatalogEntry(
                            slide_num=1,
                            role="content",
                            title="Raft",
                            visible_text="Raft consensus",
                            proper_nouns=self._proper_nouns,
                        )
                    },
                )

        srt = tmp_path / "transcript.srt"
        srt.write_text(_THREE_SECTION_SRT, encoding="utf-8")

        llm1 = _ScriptedStructurizeLlm(
            render_responses={
                "section:0": "Раздел 0 без слайдов.",
                "section:1": "Раздел 1 про Raft consensus.",
                "section:2": "Раздел 2 без слайдов.",
            }
        )
        session1 = TaskCheckpointSession(
            task=claimed,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "r1",
            usage_accumulator=UsageAccumulator(),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        s1 = GeminiStructurizer(
            gemini_client=llm1,  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
            document_alignment_mode="v2",
        )
        s1._document_alignment = _FakeAlignment(("Raft",))  # type: ignore[assignment]
        res1 = await s1.structurize(
            srt_path=srt,
            output_dir=tmp_path / "r1" / "out",
            slide_assets=slide_assets,
            checkpoints=session1,
        )
        # Чекпоинт раздела 1 сохранён ДО вставки маркеров слайдов (без <!-- slide:1 -->).
        reloaded = await repo.get(task.task_id)
        assert reloaded is not None
        cp = parse_task_checkpoints(reloaded.checkpoints)
        sec1_blob = json.loads(storage.objects[cp.rendered_sections["1"].artifact.key].decode())
        assert "<!-- slide:" not in sec1_blob["content"]
        assert "<!-- slide:1 -->" in res1.topics[0].sections[1].content

        # Запуск 2: меняем справочник (proper_nouns) слайда 1 (привязан к section:1).
        # Должен пересчитаться ТОЛЬКО section:1; section:0 и section:2 берутся из чекпоинтов.
        llm2 = _ScriptedStructurizeLlm(
            render_responses={"section:1": "Обновлённый раздел 1 про Raft consensus и Paxos."}
        )
        session2 = TaskCheckpointSession(
            task=reloaded,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "r2",
            usage_accumulator=UsageAccumulator.from_existing(reloaded.usage),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        s2 = GeminiStructurizer(
            gemini_client=llm2,  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
            document_alignment_mode="v2",
        )
        s2._document_alignment = _FakeAlignment(("Raft", "Paxos"))  # type: ignore[assignment]
        res2 = await s2.structurize(
            srt_path=srt,
            output_dir=tmp_path / "r2" / "out",
            slide_assets=slide_assets,
            checkpoints=session2,
        )
        assert llm2.calls == [("render", "section:1")]
        assert res2.topics[0].sections[0].content == "Раздел 0 без слайдов."
        assert (
            "Обновлённый раздел 1 про Raft consensus и Paxos." in res2.topics[0].sections[1].content
        )
        assert res2.topics[0].sections[1].content.count("<!-- slide:1 -->") == 1
        assert res2.topics[0].sections[2].content == "Раздел 2 без слайдов."
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_structurizer_save_failure_marks_indeterminate_and_enforces_attempt_budget(
    tmp_path: Path,
) -> None:
    repo, engine = await _make_sqlite_repo()
    try:
        clock = _MutableClock()
        task = Task(task_id="f" * 32, source_kind="audio")
        await repo.create(task)
        claimed = await repo.try_claim(task.task_id, "w-1", timedelta(minutes=5), now=clock())
        assert claimed is not None and claimed.lease_expires_at is not None
        lease = TaskLease(
            task_id=claimed.task_id,
            owner_id="w-1",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at,
        )

        class _FailingSectionUploadStorage(_TrackingStorage):
            def __init__(self) -> None:
                super().__init__()
                self.fail_sections = True

            async def upload_file(self, local_path: Path, key: str) -> None:
                if self.fail_sections and "/sections/" in key:
                    raise RuntimeError("minio write failed")
                await super().upload_file(local_path, key)

        storage = _FailingSectionUploadStorage()
        telemetry = RouterTelemetryRegistry()
        srt = tmp_path / "transcript.srt"
        srt.write_text(_THREE_SECTION_SRT, encoding="utf-8")

        # Бюджет попыток = 1: один потерянный ответ при сбое сохранения исчерпывает бюджет.
        llm1 = _ScriptedStructurizeLlm(max_attempts_required=1)
        session1 = TaskCheckpointSession(
            task=claimed,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "r1",
            usage_accumulator=UsageAccumulator(),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        s1 = GeminiStructurizer(
            gemini_client=llm1,  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
        )
        with (
            bind_task_telemetry(task.task_id, telemetry),
            pytest.raises((RuntimeError, BaseExceptionGroup)),
        ):
            await s1.structurize(srt_path=srt, output_dir=tmp_path / "out1", checkpoints=session1)

        # Зафиксирован неопределённый исход и в телеметрии, и в БД.
        assert telemetry.summary_for(task.task_id).by_stage["render"].indeterminate_attempts == 1
        reloaded = await repo.get(task.task_id)
        assert reloaded is not None
        cp = parse_task_checkpoints(reloaded.checkpoints)
        assert cp.indeterminate_units["render:section:0"].attempts == 1

        # Повтор с исчерпанным бюджетом (max_attempts_required=1) не вызывает LLM повторно.
        storage.fail_sections = False
        llm2 = _ScriptedStructurizeLlm(max_attempts_required=1)
        session2 = TaskCheckpointSession(
            task=reloaded,
            repository=repo,
            storage=storage,
            work_dir=tmp_path / "r2",
            usage_accumulator=UsageAccumulator.from_existing(reloaded.usage),
            progress_plan=ProgressPlan.for_audio(),
            lease=lease,
            clock=clock,
        )
        s2 = GeminiStructurizer(
            gemini_client=llm2,  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
        )
        with (
            bind_task_telemetry(task.task_id, telemetry),
            pytest.raises((LlmCallError, BaseExceptionGroup)),
        ):
            await s2.structurize(srt_path=srt, output_dir=tmp_path / "out2", checkpoints=session2)
        assert llm2.calls == []
    finally:
        await engine.dispose()


class _StubTranscriber:
    def __init__(self, srt_text: str) -> None:
        self.calls = 0
        self._srt = srt_text

    async def transcribe(
        self, audio_path: Path, output_dir: Path, on_progress: Any = None, on_usage: Any = None
    ) -> Path:
        self.calls += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / "transcript.srt"
        out.write_text(self._srt, encoding="utf-8")
        if on_usage is not None:
            res = on_usage({"audio_seconds": 30, "provider": "groq", "model": "whisper-large-v3"})
            if asyncio.iscoroutine(res):
                await res
        return out


class _StubCutter:
    def __init__(self, *, fail_once: bool = False) -> None:
        self.calls = 0
        self._fail_once = fail_once
        self.seen_timecodes: list[list[tuple[str, str]]] = []

    async def cut(self, source_path: Path, sections: list[Section], output_dir: Path) -> list[Path]:
        self.calls += 1
        self.seen_timecodes.append([(s.start, s.end) for s in sections])
        if self._fail_once:
            self._fail_once = False
            raise RuntimeError("ffmpeg cut failed")
        output_dir.mkdir(parents=True, exist_ok=True)
        clips: list[Path] = []
        for idx, _sec in enumerate(sections, start=1):
            clip = output_dir / f"clip_{idx:02d}.mp3"
            clip.write_bytes(f"clip-{idx}".encode())
            clips.append(clip)
        return clips


class _StubExporter:
    def __init__(self, *, fail_once: bool = False) -> None:
        self.calls = 0
        self._fail_once = fail_once

    async def export(
        self,
        topics: list[Topic],
        media_fragments: list[Path],
        output_dir: Path,
        media_kind: str = "audio",
        slide_assets: list[SlideAsset] | None = None,
        slide_placements: Any = None,
    ) -> ExportResult:
        self.calls += 1
        if self._fail_once:
            self._fail_once = False
            raise RuntimeError("markdown export failed")
        root = output_dir / "output"
        root.mkdir(parents=True, exist_ok=True)
        md_parts = [f"## {s.title}\n\n{s.content}" for t in topics for s in t.sections]
        (root / "конспект.md").write_text("\n\n".join(md_parts), encoding="utf-8")
        media_targets: list[Path] = []
        media_dir = root / media_kind
        media_dir.mkdir(parents=True, exist_ok=True)
        for frag in media_fragments:
            dst = media_dir / frag.name
            dst.write_bytes(frag.read_bytes())
            media_targets.append(dst)
        slide_targets: dict[int, Path] = {}
        if slide_assets:
            slides_dir = root / "slides"
            slides_dir.mkdir(parents=True, exist_ok=True)
            for asset in slide_assets:
                dst = slides_dir / f"slide_{asset.slide_num}.png"
                dst.write_bytes(asset.path.read_bytes())
                slide_targets[asset.slide_num] = dst
        return ExportResult(
            output_root=root, media_targets=media_targets, slide_targets=slide_targets
        )


class _RecordingWebhook:
    def __init__(self) -> None:
        self.events: list[tuple[str, TaskStatus]] = []

    async def notify(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        error: str | None = None,
        error_code: str | None = None,
    ) -> None:
        self.events.append((task_id, status))


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_stage", ["cut", "export", "upload"])
async def test_pipeline_resumes_from_final_structure_after_cut_export_upload_failure(
    tmp_path: Path, fail_stage: str
) -> None:
    repo, engine = await _make_sqlite_repo()
    try:
        clock = _MutableClock()
        task = Task(
            task_id=("1" if fail_stage == "cut" else "2" if fail_stage == "export" else "3") * 32,
            source_kind="audio",
        )
        await repo.create(task)
        claimed = await repo.try_claim(task.task_id, "w-1", timedelta(minutes=5), now=clock())
        assert claimed is not None and claimed.lease_expires_at is not None
        lease = TaskLease(
            task_id=claimed.task_id,
            owner_id="w-1",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at,
        )

        class _FailPartialUploadStorage(_TrackingStorage):
            def __init__(self, fail_on_structure: bool) -> None:
                super().__init__()
                self.fail_on_structure = fail_on_structure

            async def upload_file(self, local_path: Path, key: str) -> None:
                if self.fail_on_structure and key.endswith("structure.json"):
                    self.fail_on_structure = False
                    raise RuntimeError("partial upload failed on structure.json")
                await super().upload_file(local_path, key)

        storage = _FailPartialUploadStorage(fail_on_structure=(fail_stage == "upload"))
        webhook = _RecordingWebhook()
        telemetry = RouterTelemetryRegistry()

        audio_file = tmp_path / "lecture.mp3"
        audio_file.write_bytes(b"fake-audio-bytes")

        # Запуск 1: падаем на cut / export / upload ПОСЛЕ сохранения final_structure.
        llm1 = _ScriptedStructurizeLlm()
        tr1 = _StubTranscriber(_THREE_SECTION_SRT)
        cutter1 = _StubCutter(fail_once=(fail_stage == "cut"))
        exporter1 = _StubExporter(fail_once=(fail_stage == "export"))
        struct1 = GeminiStructurizer(
            gemini_client=llm1,  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=2,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
        )
        svc1 = PipelineService(
            repository=repo,
            transcriber=tr1,  # type: ignore[arg-type]
            structurizer=struct1,
            audio_cutter=cutter1,  # type: ignore[arg-type]
            exporter=exporter1,  # type: ignore[arg-type]
            progress_plan_factory=ProgressPlan.for_audio,
            webhook_notifier=webhook,  # type: ignore[arg-type]
            storage=storage,
            telemetry=telemetry,
            clock=clock,
        )
        with pytest.raises(RuntimeError):
            await svc1.run(
                task=claimed,
                source=AudioSource(path=audio_file),
                slide_provider=None,
                work_dir=tmp_path / "run1_lost",
                lease=lease,
            )

        # До полной выдачи статус НЕ DONE и result_path пуст.
        failed_row = await repo.get(task.task_id)
        assert failed_row is not None
        assert failed_row.status == TaskStatus.FAILED
        assert failed_row.result_path is None
        progress_after_fail = failed_row.progress_pct
        usage_calls_after_run1 = failed_row.usage["structurize"]["by_model"][
            "google/gemini-3.6-flash"
        ]["calls"]
        assert usage_calls_after_run1 == 5  # 1 split + 1 subsplit + 3 renders
        assert webhook.events == [(task.task_id, TaskStatus.FAILED)]

        # Возвращаем задачу в PENDING и берём новую аренду для повтора без work_dir.
        failed_row.status = TaskStatus.PENDING
        failed_row.error = None
        failed_row.error_code = None
        await repo.update(failed_row)
        resumed = await repo.try_claim(task.task_id, "w-2", timedelta(minutes=5), now=clock())
        assert resumed is not None and resumed.lease_expires_at is not None
        lease2 = TaskLease(
            task_id=resumed.task_id,
            owner_id="w-2",
            lease_token=resumed.lease_token,
            lease_expires_at=resumed.lease_expires_at,
        )

        llm2 = _ScriptedStructurizeLlm()
        tr2 = _StubTranscriber(_THREE_SECTION_SRT)
        cutter2 = _StubCutter()
        exporter2 = _StubExporter()
        struct2 = GeminiStructurizer(
            gemini_client=llm2,  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=2,
            prompts_dir=_PROMPTS_DIR,
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
        )
        svc2 = PipelineService(
            repository=repo,
            transcriber=tr2,  # type: ignore[arg-type]
            structurizer=struct2,
            audio_cutter=cutter2,  # type: ignore[arg-type]
            exporter=exporter2,  # type: ignore[arg-type]
            progress_plan_factory=ProgressPlan.for_audio,
            webhook_notifier=webhook,  # type: ignore[arg-type]
            storage=storage,
            telemetry=telemetry,
            clock=clock,
        )
        result_path = await svc2.run(
            task=resumed,
            source=AudioSource(path=audio_file),
            slide_provider=None,
            work_dir=tmp_path / "run2_fresh",
            lease=lease2,
        )

        # 0 повторных STT, 0 повторных LLM-вызовов, прежние таймкоды.
        assert tr2.calls == 0
        assert llm2.calls == []
        assert cutter2.seen_timecodes[0] == [
            ("00:00:00", "00:00:10"),
            ("00:00:10", "00:00:20"),
            ("00:00:20", "00:00:30"),
        ]
        assert result_path is not None
        assert result_path.startswith(f"results/{task.task_id}/attempts/")
        assert result_path.endswith("/")

        done_row = await repo.get(task.task_id)
        assert done_row is not None
        assert done_row.status == TaskStatus.DONE
        assert done_row.result_path == result_path
        assert done_row.progress_pct == 100
        assert done_row.progress_pct >= progress_after_fail
        # Usage не удвоился.
        assert (
            done_row.usage["structurize"]["by_model"]["google/gemini-3.6-flash"]["calls"]
            == usage_calls_after_run1
        )
        # Полный комплект артефактов в изолированном префиксе попытки + канонический structure.json.
        result_keys = set(await storage.list_keys(result_path))
        assert f"{result_path}output/structure.json" in result_keys
        assert f"results/{task.task_id}/output/structure.json" in storage.objects
        assert f"{result_path}output/transcript.srt" in result_keys
        assert f"{result_path}output/конспект.md" in result_keys
        assert f"{result_path}output/audio/clip_01.mp3" in result_keys
        assert f"{result_path}output/audio/clip_03.mp3" in result_keys
        assert webhook.events[-1] == (task.task_id, TaskStatus.DONE)
        assert telemetry.summary_for(task.task_id).by_stage["final_structure"].checkpoint_hits == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_video_mode_export_retry_does_not_duplicate_slide_markers(tmp_path: Path) -> None:
    repo, engine = await _make_sqlite_repo()
    try:
        clock = _MutableClock()
        task = Task(task_id="9" * 32, source_kind="video")
        await repo.create(task)
        claimed = await repo.try_claim(task.task_id, "w-1", timedelta(minutes=5), now=clock())
        assert claimed is not None and claimed.lease_expires_at is not None
        lease = TaskLease(
            task_id=claimed.task_id,
            owner_id="w-1",
            lease_token=claimed.lease_token,
            lease_expires_at=claimed.lease_expires_at,
        )
        storage = _TrackingStorage()
        video_file = tmp_path / "lecture.mp4"
        video_file.write_bytes(b"fake-video-bytes")

        class _StubIngestor:
            async def ingest(self, source: Any, output_dir: Path) -> Path:
                return video_file

            async def extract_audio(self, video_path: Path, output_dir: Path) -> Path:
                output_dir.mkdir(parents=True, exist_ok=True)
                out = output_dir / "audio.mp3"
                out.write_bytes(b"extracted-audio")
                return out

        class _StubVideoFramesProvider:
            async def get_slides(self, output_dir: Path, on_usage: Any = None) -> list[SlideImage]:
                output_dir.mkdir(parents=True, exist_ok=True)
                img = output_dir / "frame_001.png"
                img.write_bytes(b"frame-png-bytes")
                return [SlideImage(path=img, timestamp=5.0, caption="Слайд 1")]

        llm1 = _ScriptedStructurizeLlm()
        svc1 = PipelineService(
            repository=repo,
            transcriber=_StubTranscriber(_THREE_SECTION_SRT),  # type: ignore[arg-type]
            structurizer=GeminiStructurizer(
                gemini_client=llm1,  # type: ignore[arg-type]
                split_models=["google/gemini-3.6-flash"],
                subsplit_models=["google/gemini-3.6-flash"],
                render_models=["google/gemini-3.6-flash"],
                concurrency_subsplit=1,
                concurrency_render=2,
                prompts_dir=_PROMPTS_DIR,
                effort_split="medium",
                effort_subsplit="medium",
                effort_render="medium",
            ),
            audio_cutter=_StubCutter(),  # type: ignore[arg-type]
            video_cutter=_StubCutter(),  # type: ignore[arg-type]
            ingestor=_StubIngestor(),  # type: ignore[arg-type]
            exporter=_StubExporter(fail_once=True),  # type: ignore[arg-type]
            progress_plan_factory=ProgressPlan.for_audio,
            storage=storage,
            clock=clock,
        )
        with pytest.raises(RuntimeError, match="markdown export failed"):
            await svc1.run(
                task=claimed,
                source=VideoFileSource(path=video_file),
                slide_provider=None,
                work_dir=tmp_path / "v_run1",
                video_slide_provider_factory=lambda _v, _s: _StubVideoFramesProvider(),  # type: ignore[return-value]
                lease=lease,
            )

        failed_video = await repo.get(task.task_id)
        assert failed_video is not None
        failed_video.status = TaskStatus.PENDING
        failed_video.error = None
        failed_video.error_code = None
        await repo.update(failed_video)
        resumed = await repo.try_claim(task.task_id, "w-2", timedelta(minutes=5), now=clock())
        assert resumed is not None and resumed.lease_expires_at is not None
        lease2 = TaskLease(
            task_id=resumed.task_id,
            owner_id="w-2",
            lease_token=resumed.lease_token,
            lease_expires_at=resumed.lease_expires_at,
        )

        llm2 = _ScriptedStructurizeLlm()
        svc2 = PipelineService(
            repository=repo,
            transcriber=_StubTranscriber(_THREE_SECTION_SRT),  # type: ignore[arg-type]
            structurizer=GeminiStructurizer(
                gemini_client=llm2,  # type: ignore[arg-type]
                split_models=["google/gemini-3.6-flash"],
                subsplit_models=["google/gemini-3.6-flash"],
                render_models=["google/gemini-3.6-flash"],
                concurrency_subsplit=1,
                concurrency_render=2,
                prompts_dir=_PROMPTS_DIR,
                effort_split="medium",
                effort_subsplit="medium",
                effort_render="medium",
            ),
            audio_cutter=_StubCutter(),  # type: ignore[arg-type]
            video_cutter=_StubCutter(),  # type: ignore[arg-type]
            ingestor=_StubIngestor(),  # type: ignore[arg-type]
            exporter=_StubExporter(),  # type: ignore[arg-type]
            progress_plan_factory=ProgressPlan.for_audio,
            storage=storage,
            clock=clock,
        )
        await svc2.run(
            task=resumed,
            source=VideoFileSource(path=video_file),
            slide_provider=None,
            work_dir=tmp_path / "v_run2",
            video_slide_provider_factory=lambda _v, _s: _StubVideoFramesProvider(),  # type: ignore[return-value]
            lease=lease2,
        )
        assert llm2.calls == []
        done_video = await repo.get(task.task_id)
        assert done_video is not None and done_video.result_path is not None
        md = storage.objects[f"{done_video.result_path}output/конспект.md"].decode("utf-8")
        assert md.count("<!-- slide:1 -->") == 1
    finally:
        await engine.dispose()
