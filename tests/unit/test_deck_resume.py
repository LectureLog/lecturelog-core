from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from lecturelog.application.checkpoints import TaskCheckpointSession
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.usage_accumulator import UsageAccumulator
from lecturelog.domain.checkpoints import (
    compute_deck_pages_fingerprint,
    compute_legacy_slide_match_section_fingerprint,
    compute_legacy_slide_match_topics_fingerprint,
    compute_slide_catalog_batch_fingerprint,
    compute_slide_semantic_recheck_fingerprint,
    compute_slide_semantic_verify_fingerprint,
    deck_pages_checkpoint_key,
    is_valid_checkpoint_key,
    legacy_slide_match_section_checkpoint_key,
    legacy_slide_match_topics_checkpoint_key,
    parse_task_checkpoints,
    slide_catalog_batch_checkpoint_key,
    slide_semantic_recheck_checkpoint_key,
    slide_semantic_verify_checkpoint_key,
)
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.exceptions import TaskOwnershipLost
from lecturelog.domain.media_source import AudioSource
from lecturelog.domain.models import Task, TaskLease
from lecturelog.domain.ports import ExportResult
from lecturelog.domain.slides import SlideAsset, StructurizeContext
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    current_operation,
)
from lecturelog.infrastructure.persistence.orm import Base
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.slides import document_provider as doc_provider_mod
from lecturelog.infrastructure.slides.alignment.service import (
    AlignmentTuning,
    DocumentAlignmentService,
)
from lecturelog.infrastructure.slides.document_provider import DocumentSlideProvider
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from tests.support.fake_storage import FakeStorage

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"

SAMPLE_SRT = (
    "1\n"
    "00:00:00,000 --> 00:00:10,000\n"
    "Сегодня разберём протокол консенсуса Raft и выборы лидера в кластере.\n\n"
    "2\n"
    "00:00:10,000 --> 00:00:20,000\n"
    "Узлы Raft обмениваются сообщениями AppendEntries и RequestVote.\n\n"
    "3\n"
    "00:00:20,000 --> 00:00:30,000\n"
    "Во второй части рассмотрим структуру B-tree индексов в базах данных.\n\n"
    "4\n"
    "00:00:30,000 --> 00:00:40,000\n"
    "B-tree поддерживает сбалансированные листья и быстрый поиск по диапазону.\n\n"
    "5\n"
    "00:00:40,000 --> 00:00:50,000\n"
    "В третьей части изучим алгоритм Дейкстры для кратчайших путей в графе.\n\n"
    "6\n"
    "00:00:50,000 --> 00:01:00,000\n"
    "Алгоритм Дейкстры использует приоритетную очередь для релаксации рёбер.\n"
)


def _make_pdf(path: Path, texts: list[str]) -> Path:
    doc = pymupdf.open()
    for text in texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


async def _make_repo_and_task(
    task_id: str = "task-deck-1",
    *,
    worker_id: str = "worker-1",
) -> tuple[PostgresTaskRepository, FakeStorage, Task, TaskLease, Any]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    repo = PostgresTaskRepository(session_factory)
    storage = FakeStorage()
    now = datetime.now(UTC)
    task = Task(task_id=task_id, source_kind="audio")
    await repo.create(task)
    claimed = await repo.try_claim(
        task.task_id,
        worker_id,
        timedelta(minutes=5),
        now=now,
    )
    assert claimed is not None and claimed.lease_expires_at is not None
    lease = TaskLease(
        task_id=claimed.task_id,
        owner_id=worker_id,
        lease_token=claimed.lease_token,
        lease_expires_at=claimed.lease_expires_at,
        attempt_count=claimed.attempt_count,
        deadline_at=claimed.deadline_at,
    )
    return repo, storage, claimed, lease, engine


async def _make_session(
    repo: PostgresTaskRepository,
    storage: FakeStorage,
    task: Task,
    lease: TaskLease,
    work_dir: Path | None = None,
) -> TaskCheckpointSession:
    fresh = await repo.get(task.task_id)
    assert fresh is not None
    return TaskCheckpointSession(
        task=fresh,
        repository=repo,
        storage=storage,
        work_dir=work_dir or Path("/tmp"),
        usage_accumulator=UsageAccumulator(),
        lease=lease,
        progress_plan=ProgressPlan.for_audio(),
        clock=lambda: datetime.now(UTC),
    )


class _ScriptedDeckLlm:
    """Скриптовый LLM для проверки каталога, verify, recheck, legacy и render."""

    def __init__(
        self,
        *,
        catalog_entries: dict[int, dict[str, Any]],
        verify_responses: dict[int, list[str]],
        legacy_rough: dict[str, list[int]] | None = None,
        legacy_fine: dict[int, dict[str, list[int]]] | None = None,
        fail_on: dict[tuple[str, str], int] | None = None,
        model_name: str = "gemini-3-flash",
    ) -> None:
        self._catalog_entries = catalog_entries
        self._verify_responses = {k: list(v) for k, v in verify_responses.items()}
        self._legacy_rough = legacy_rough or {"0": [1, 2], "1": [3]}
        self._legacy_fine = legacy_fine or {0: {"0": [1], "1": [2]}, 1: {"0": [1]}}
        self._fail_on = dict(fail_on or {})
        self._model_name = model_name
        self.calls: list[tuple[str, str]] = []
        self.render_prompts: dict[str, str] = {}

    async def call(
        self,
        *,
        prompt: str,
        models: list[str],
        images: list[bytes] | None = None,
        on_usage=None,
        **kwargs: Any,
    ) -> str:
        op = current_operation()
        stage = op.stage if op is not None else "unknown"
        work_unit = op.work_unit if op is not None else ""
        self.calls.append((stage, work_unit))

        key = (stage, work_unit)
        if self._fail_on.get(key, 0) > 0:
            self._fail_on[key] -= 1
            raise RuntimeError(f"Injected crash at {stage}:{work_unit}")

        if on_usage is not None:
            res = on_usage(
                {
                    "model": self._model_name,
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                }
            )
            if hasattr(res, "__await__"):
                await res

        if stage == "split_topics":
            return json.dumps(
                [
                    {
                        "title": "Тема 1: Консенсус и индексы",
                        "start": "00:00:00,000",
                        "end": "00:00:40,000",
                    },
                    {
                        "title": "Тема 2: Графы",
                        "start": "00:00:40,000",
                        "end": "00:01:00,000",
                    },
                ],
                ensure_ascii=False,
            )
        if stage == "subsplit":
            if work_unit == "topic:0":
                return json.dumps(
                    [
                        {
                            "title": "Протокол Raft",
                            "start": "00:00:00,000",
                            "end": "00:00:20,000",
                        },
                        {
                            "title": "Индексы B-tree",
                            "start": "00:00:20,000",
                            "end": "00:00:40,000",
                        },
                    ],
                    ensure_ascii=False,
                )
            return json.dumps(
                [
                    {
                        "title": "Алгоритм Дейкстры",
                        "start": "00:00:40,000",
                        "end": "00:01:00,000",
                    }
                ],
                ensure_ascii=False,
            )
        if stage == "slide_catalog":
            # work_unit вида "slides:1,2" или "slides:3"
            nums_part = work_unit.split(":")[1]
            nums = [int(x) for x in nums_part.split(",")]
            items = [self._catalog_entries[n] for n in nums]
            return json.dumps({"slides": items}, ensure_ascii=False)
        if stage in {"slide_semantic_verify", "slide_semantic_recheck"}:
            slide_num = int(work_unit.split(":")[1])
            queue = self._verify_responses[slide_num]
            return queue.pop(0) if len(queue) > 1 else queue[0]
        if stage == "slide_match_topics":
            return json.dumps(self._legacy_rough, ensure_ascii=False)
        if stage == "slide_match_sections":
            topic_idx = int(work_unit.split(":")[1])
            return json.dumps(self._legacy_fine.get(topic_idx, {}), ensure_ascii=False)
        if stage == "render":
            self.render_prompts[work_unit] = prompt
            if work_unit == "section:0":
                return (
                    "В этом разделе рассматривается протокол консенсуса Raft и выборы лидера "
                    "через AppendEntries и RequestVote."
                )
            if work_unit == "section:1":
                return (
                    "Структура B-tree индексов обеспечивает сбалансированные листья и "
                    "быстрый поиск по диапазону."
                )
            return (
                "Алгоритм Дейкстры находит кратчайшие пути в графе с помощью приоритетной очереди."
            )
        raise AssertionError(f"Unexpected stage: {stage} ({work_unit})")


def _default_catalog_entries() -> dict[int, dict[str, Any]]:
    return {
        1: {
            "slide_num": 1,
            "role": "content",
            "title": "Протокол Raft",
            "visible_text": "Raft AppendEntries RequestVote выборы лидера",
            "source_concepts": ["Raft", "AppendEntries", "RequestVote"],
            "transcript_language_terms": ["Raft", "выборы лидера", "AppendEntries"],
            "visual_summary": "Схема кластера Raft с узлами и сообщениями AppendEntries",
            "formulas": [],
            "proper_nouns": ["Raft", "AppendEntries"],
        },
        2: {
            "slide_num": 2,
            "role": "content",
            "title": "Индексы B-tree",
            "visible_text": "B-tree сбалансированные листья поиск по диапазону",
            "source_concepts": ["B-tree", "индексы"],
            "transcript_language_terms": ["B-tree", "сбалансированные листья"],
            "visual_summary": "Дерево B-tree со сбалансированными листьями",
            "formulas": [],
            "proper_nouns": ["B-tree"],
        },
        3: {
            "slide_num": 3,
            "role": "content",
            "title": "Алгоритм Дейкстры",
            "visible_text": "Алгоритм Дейкстры кратчайшие пути приоритетная очередь",
            "source_concepts": ["Дейкстра", "кратчайшие пути"],
            "transcript_language_terms": ["алгоритм Дейкстры", "приоритетная очередь"],
            "visual_summary": "Граф с весами рёбер и приоритетной очередью",
            "formulas": [],
            "proper_nouns": ["Dijkstra"],
        },
    }


def _default_verify_responses() -> dict[int, list[str]]:
    return {
        1: [
            json.dumps(
                {
                    "slide_num": 1,
                    "global_section_id": 0,
                    "semantic_tier": "explicit",
                    "evidence_block_ids": [1, 2],
                    "evidence_quote": "Узлы Raft обмениваются сообщениями AppendEntries",
                },
                ensure_ascii=False,
            )
        ],
        2: [
            json.dumps(
                {
                    "slide_num": 2,
                    "global_section_id": 1,
                    "semantic_tier": "explicit",
                    "evidence_block_ids": [3, 4],
                    "evidence_quote": "B-tree поддерживает сбалансированные листья",
                },
                ensure_ascii=False,
            )
        ],
        3: [
            json.dumps(
                {
                    "slide_num": 3,
                    "global_section_id": 2,
                    "semantic_tier": "explicit",
                    "evidence_block_ids": [5, 6],
                    "evidence_quote": "Алгоритм Дейкстры использует приоритетную очередь",
                },
                ensure_ascii=False,
            )
        ],
    }


def _make_structurizer(
    llm: Any,
    *,
    mode: str = "v2",
    model: str = "gemini-3-flash",
) -> GeminiStructurizer:
    return GeminiStructurizer(
        gemini_client=llm,
        split_models=[model],
        subsplit_models=[model],
        render_models=[model],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=PROMPTS_DIR,
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
        effort_slide_match="low",
        slide_match_models=[model],
        slide_match_legacy_pass1_models=[model],
        slide_match_legacy_pass2_models=[model],
        slide_catalog_models=[model],
        slide_verify_models=[model],
        document_alignment_mode=mode,
    )


def test_deck_fingerprints_and_checkpoint_key_isolation() -> None:
    fp_pages = compute_deck_pages_fingerprint(deck_sha256="a" * 64, deck_suffix=".pdf")
    assert fp_pages != compute_deck_pages_fingerprint(deck_sha256="b" * 64, deck_suffix=".pdf")
    assert fp_pages != compute_deck_pages_fingerprint(deck_sha256="a" * 64, deck_suffix=".pptx")

    cat_base = compute_slide_catalog_batch_fingerprint(
        work_unit="slides:1,2",
        pages=[{"slide_num": 1, "image_sha256": "img1"}],
        prompt_file="document_slide_catalog_v3.md",
        prompt_sha256="p1",
        effort="low",
        models=["m1", "m2"],
    )
    assert cat_base == compute_slide_catalog_batch_fingerprint(
        work_unit="slides:1,2",
        pages=[{"slide_num": 1, "image_sha256": "img1"}],
        prompt_file="document_slide_catalog_v3.md",
        prompt_sha256="p1",
        effort="low",
        models=["m2", "m1"],
    )
    assert cat_base != compute_slide_catalog_batch_fingerprint(
        work_unit="slides:1,2",
        pages=[{"slide_num": 1, "image_sha256": "img2"}],
        prompt_file="document_slide_catalog_v3.md",
        prompt_sha256="p1",
        effort="low",
        models=["m1", "m2"],
    )

    ver_base = compute_slide_semantic_verify_fingerprint(
        plan_id="plan-1",
        section_layout_sha256="lay1",
        srt_sha256="srt1",
        slide_num=1,
        catalog_entry_sha256="cat1",
        candidates_payload_sha256="cand1",
        slide_window=None,
        prompt_file="document_slide_semantic_match_v1.md",
        prompt_sha256="pv1",
        effort="low",
        models=["m1"],
    )
    assert ver_base != compute_slide_semantic_verify_fingerprint(
        plan_id="plan-1",
        section_layout_sha256="lay1",
        srt_sha256="srt1",
        slide_num=1,
        catalog_entry_sha256="cat1",
        candidates_payload_sha256="cand1",
        slide_window=(0.0, 20.0),
        prompt_file="document_slide_semantic_match_v1.md",
        prompt_sha256="pv1",
        effort="low",
        models=["m1"],
    )

    rec_base = compute_slide_semantic_recheck_fingerprint(
        verify_fingerprint=ver_base,
        first_verdict_section_id=0,
        first_verdict_tier="strong",
        effort="low",
        models=["m1"],
    )
    assert rec_base != compute_slide_semantic_recheck_fingerprint(
        verify_fingerprint=ver_base,
        first_verdict_section_id=1,
        first_verdict_tier="strong",
        effort="low",
        models=["m1"],
    )

    leg_topics = compute_legacy_slide_match_topics_fingerprint(
        plan_id="plan-1",
        plan_fingerprint="pf1",
        srt_sha256="srt1",
        topics_data=[{"title": "T1", "start": "00:00:00,000", "end": "00:00:10,000"}],
        slide_images_sha256=["s1"],
        prompt_file="slide_match_topics_v1.md",
        prompt_sha256="pt1",
        effort="low",
        models=["m1"],
    )
    leg_sec = compute_legacy_slide_match_section_fingerprint(
        plan_id="plan-1",
        section_plan_fingerprint="spf1",
        srt_sha256="srt1",
        topic_index=0,
        sections_data=[{"title": "S1", "start": "00:00:00,000", "end": "00:00:10,000"}],
        slide_indices=[1],
        slide_images_sha256=["s1"],
        prompt_file="slide_match_v1.md",
        prompt_sha256="ps1",
        effort="low",
        models=["m1"],
    )
    assert leg_topics != leg_sec

    for key in [
        deck_pages_checkpoint_key("task-a", "a" * 64),
        slide_catalog_batch_checkpoint_key("task-a", "slides:1,2", "a" * 64),
        slide_semantic_verify_checkpoint_key("task-a", "plan-1", 1, "a" * 64),
        slide_semantic_recheck_checkpoint_key("task-a", "plan-1", 1, "a" * 64),
        legacy_slide_match_topics_checkpoint_key("task-a", "plan-1", "a" * 64),
        legacy_slide_match_section_checkpoint_key("task-a", "plan-1", 0, "a" * 64),
    ]:
        assert is_valid_checkpoint_key("task-a", key)
        assert not is_valid_checkpoint_key("task-b", key)


@pytest.mark.asyncio
@pytest.mark.parametrize("deck_ext", [".pdf", ".pptx"])
async def test_pipeline_deck_pages_checkpoint_pdf_and_pptx_skip_rerender_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deck_ext: str,
) -> None:
    repo, storage, task, lease, engine = await _make_repo_and_task(
        f"task-deck-{deck_ext.lstrip('.')}"
    )
    try:
        audio_path = tmp_path / "lecture.mp3"
        audio_path.write_bytes(b"fake-audio-bytes")
        deck_texts = ["Raft consensus protocol", "B-tree index structure"]

        soffice_calls = 0
        if deck_ext == ".pdf":
            deck_path = _make_pdf(tmp_path / "deck.pdf", deck_texts)
        else:
            deck_path = tmp_path / "deck.pptx"
            deck_path.write_bytes(b"fake-pptx-binary-content")

            async def _fake_soffice(pptx_path: Path, out_dir: Path) -> Path:
                nonlocal soffice_calls
                soffice_calls += 1
                return _make_pdf(out_dir / f"{pptx_path.stem}.pdf", deck_texts)

            monkeypatch.setattr(doc_provider_mod, "_run_soffice_convert", _fake_soffice)

        class _StubTranscriber:
            calls = 0

            async def transcribe(self, audio_path: Path, output_dir: Path, **kw: Any) -> Path:
                self.calls += 1
                output_dir.mkdir(parents=True, exist_ok=True)
                srt = output_dir / "transcript.srt"
                srt.write_text(SAMPLE_SRT, encoding="utf-8")
                return srt

        class _CrashThenSucceedStructurizer:
            def __init__(self, should_fail: bool) -> None:
                self._should_fail = should_fail
                self.seen_slides: list[SlideAsset] = []

            async def structurize(
                self,
                srt_path: Path,
                output_dir: Path,
                slide_assets: list[SlideAsset] | None = None,
                **kw: Any,
            ) -> Any:
                self.seen_slides = list(slide_assets or [])
                if self._should_fail:
                    raise RuntimeError("crash right after SLIDES")
                from lecturelog.domain.models import Section, Topic
                from lecturelog.domain.slides import StructurizeResult

                return StructurizeResult(
                    topics=[
                        Topic(
                            title="T1",
                            start="00:00:00",
                            end="00:01:00",
                            sections=[
                                Section(
                                    title="S1",
                                    start="00:00:00",
                                    end="00:01:00",
                                    content="Текст конспекта.",
                                    slide_indices=[1, 2],
                                )
                            ],
                            slide_indices=[1, 2],
                        )
                    ]
                )

        class _StubCutter:
            async def cut(self, *args: Any, **kwargs: Any) -> list[Path]:
                return []

        class _StubExporter:
            async def export(self, topics: Any, output_dir: Path, **kwargs: Any) -> ExportResult:
                out_root = output_dir / "output"
                out_root.mkdir(parents=True, exist_ok=True)
                (out_root / "конспект.md").write_text("# Конспект\n", encoding="utf-8")
                return ExportResult(output_root=out_root, media_targets=[], slide_targets={})

        transcriber = _StubTranscriber()
        provider1 = DocumentSlideProvider(slides_path=deck_path)
        get_slides_calls = 0
        orig_get_slides = DocumentSlideProvider.get_slides

        async def _counted_get_slides(self: DocumentSlideProvider, *args: Any, **kw: Any):
            nonlocal get_slides_calls
            get_slides_calls += 1
            return await orig_get_slides(self, *args, **kw)

        monkeypatch.setattr(DocumentSlideProvider, "get_slides", _counted_get_slides)

        # Прогон 1: падаем в structurize после сохранения deck_pages.
        svc1 = PipelineService(
            repository=repo,
            transcriber=transcriber,
            structurizer=_CrashThenSucceedStructurizer(should_fail=True),
            audio_cutter=_StubCutter(),
            exporter=_StubExporter(),
            progress_plan_factory=ProgressPlan.for_audio,
            storage=storage,
        )
        with pytest.raises(RuntimeError, match="crash right after SLIDES"):
            await svc1.run(
                task,
                AudioSource(path=audio_path),
                work_dir=tmp_path / "run1",
                slide_provider=provider1,
                lease=lease,
            )
        assert get_slides_calls == 1
        if deck_ext == ".pptx":
            assert soffice_calls == 1

        saved_task = await repo.get(task.task_id)
        assert saved_task is not None
        cp = parse_task_checkpoints(saved_task.checkpoints)
        assert cp.deck_pages is not None
        assert cp.deck_pages.page_count == 2

        # Повторно ставим задачу в очередь и забираем новым lease (как при возобновлении воркером).
        saved_task.status = TaskStatus.PENDING
        await repo.update(saved_task)
        claimed2 = await repo.try_claim(
            saved_task.task_id,
            "worker-2",
            timedelta(minutes=5),
            now=datetime.now(UTC),
        )
        assert claimed2 is not None and claimed2.lease_expires_at is not None
        lease2 = TaskLease(
            task_id=claimed2.task_id,
            owner_id="worker-2",
            lease_token=claimed2.lease_token,
            lease_expires_at=claimed2.lease_expires_at,
            attempt_count=claimed2.attempt_count,
            deadline_at=claimed2.deadline_at,
        )

        # Прогон 2 в чистом work_dir: deck_pages восстанавливается из MinIO без перерендера.
        struct2 = _CrashThenSucceedStructurizer(should_fail=False)
        svc2 = PipelineService(
            repository=repo,
            transcriber=transcriber,
            structurizer=struct2,
            audio_cutter=_StubCutter(),
            exporter=_StubExporter(),
            progress_plan_factory=ProgressPlan.for_audio,
            storage=storage,
        )
        await svc2.run(
            claimed2,
            AudioSource(path=audio_path),
            work_dir=tmp_path / "run2",
            slide_provider=DocumentSlideProvider(slides_path=deck_path),
            lease=lease2,
        )
        assert get_slides_calls == 1
        assert transcriber.calls == 1
        if deck_ext == ".pptx":
            assert soffice_calls == 1
        assert len(struct2.seen_slides) == 2
        assert all(s.path.is_file() and s.origin == "document" for s in struct2.seen_slides)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["v2", "legacy", "shadow"])
async def test_structurize_resume_matches_continuous_run_across_modes(
    tmp_path: Path,
    mode: str,
) -> None:
    pdf_path = _make_pdf(
        tmp_path / "deck.pdf",
        [
            "Raft AppendEntries RequestVote выборы лидера",
            "B-tree сбалансированные листья поиск по диапазону",
            "Алгоритм Дейкстры кратчайшие пути приоритетная очередь",
        ],
    )
    provider = DocumentSlideProvider(slides_path=pdf_path)
    assets = await provider.get_slides(output_dir=tmp_path / "slides")
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(SAMPLE_SRT, encoding="utf-8")

    # 1. Непрерывный прогон (эталон).
    llm_cont = _ScriptedDeckLlm(
        catalog_entries=_default_catalog_entries(),
        verify_responses=_default_verify_responses(),
    )
    s_cont = _make_structurizer(llm_cont, mode=mode)
    res_cont = await s_cont.structurize(
        srt_path=srt_path,
        output_dir=tmp_path / f"cont_{mode}",
        slide_assets=assets,
    )

    # 2. Прерванный прогон + возобновление.
    repo, storage, task, lease, engine = await _make_repo_and_task(f"task-mode-{mode}")
    try:
        # В v2/shadow ломаем вторую группу каталога (slides:3) на 1-м прогоне;
        # в legacy ломаем stage 3b topic:1.
        fail_map: dict[tuple[str, str], int]
        if mode == "legacy":
            fail_map = {("slide_match_sections", "topic:1"): 1}
        elif mode == "v2":
            # Падаем на render section:1 после завершения каталога и verify,
            # плюс отдельно проверяем обрыв каталога через прямой fail на verify.
            fail_map = {("render", "section:1"): 1}
        else:  # shadow
            fail_map = {("slide_match_sections", "topic:1"): 1}

        llm_res = _ScriptedDeckLlm(
            catalog_entries=_default_catalog_entries(),
            verify_responses=_default_verify_responses(),
            fail_on=fail_map,
        )
        s_res = _make_structurizer(llm_res, mode=mode)
        registry = RouterTelemetryRegistry()

        session1 = await _make_session(repo, storage, task, lease, tmp_path / "cp1")
        with (
            bind_task_telemetry(task.task_id, registry),
            pytest.raises(RuntimeError, match="Injected crash"),
        ):
            await s_res.structurize(
                srt_path=srt_path,
                output_dir=tmp_path / f"res1_{mode}",
                slide_assets=assets,
                checkpoints=session1,
            )

        calls_after_run1 = list(llm_res.calls)
        llm_res.calls.clear()

        # Возобновляем задачу: завершённые операции не должны повторяться.
        session2 = await _make_session(repo, storage, task, lease, tmp_path / "cp2")
        with bind_task_telemetry(task.task_id, registry):
            res_resumed = await s_res.structurize(
                srt_path=srt_path,
                output_dir=tmp_path / f"res2_{mode}",
                slide_assets=assets,
                checkpoints=session2,
            )

        calls_run2 = list(llm_res.calls)
        assert ("split_topics", "lecture") not in calls_run2
        assert ("subsplit", "topic:0") not in calls_run2
        assert ("subsplit", "topic:1") not in calls_run2

        if mode in {"v2", "shadow"}:
            # Группы каталога сохранены с MAX_CATALOG_BATCH=2 (slides:1,2 и slides:3)
            # и при возобновлении НЕ повторяются.
            assert ("slide_catalog", "slides:1,2") in calls_after_run1
            assert ("slide_catalog", "slides:3") in calls_after_run1
            assert ("slide_catalog", "slides:1,2") not in calls_run2
            assert ("slide_catalog", "slides:3") not in calls_run2
            assert ("slide_semantic_verify", "slide:1") not in calls_run2
            assert ("slide_semantic_verify", "slide:2") not in calls_run2
            assert ("slide_semantic_verify", "slide:3") not in calls_run2

        if mode in {"legacy", "shadow"}:
            assert ("slide_match_topics", "lecture") not in calls_run2
            assert ("slide_match_sections", "topic:0") not in calls_run2
            assert ("slide_match_sections", "topic:1") in calls_run2

        if mode == "v2":
            assert ("render", "section:0") not in calls_run2
            assert ("render", "section:1") in calls_run2

        # Результат возобновлённого прогона идентичен непрерывному.
        assert [t.model_dump() for t in res_resumed.topics] == [
            t.model_dump() for t in res_cont.topics
        ]
        assert res_resumed.slide_assignments == res_cont.slide_assignments
        assert res_resumed.slide_placements == res_cont.slide_placements
        if mode in {"v2", "shadow"}:
            diag_path = tmp_path / f"res2_{mode}" / "document-slide-alignment.json"
            assert diag_path.is_file()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_interrupted_strong_recheck_never_confirmed_without_second_pass(
    tmp_path: Path,
) -> None:
    pdf_path = _make_pdf(
        tmp_path / "deck.pdf",
        ["Raft AppendEntries RequestVote выборы лидера"],
    )
    assets = await DocumentSlideProvider(slides_path=pdf_path).get_slides(
        output_dir=tmp_path / "slides"
    )
    section_layout = [
        [
            {"title": "Протокол Raft", "start": "00:00:00,000", "end": "00:00:20,000"},
            {"title": "Индексы B-tree", "start": "00:00:20,000", "end": "00:00:40,000"},
        ]
    ]
    strong_verdict = json.dumps(
        {
            "slide_num": 1,
            "global_section_id": 0,
            "semantic_tier": "strong",
            "evidence_block_ids": [1, 2],
            "evidence_quote": "Узлы Raft обмениваются сообщениями AppendEntries",
        },
        ensure_ascii=False,
    )
    weak_recheck = json.dumps(
        {
            "slide_num": 1,
            "global_section_id": 0,
            "semantic_tier": "weak",
            "evidence_block_ids": [2],
            "evidence_quote": "Узлы Raft",
        },
        ensure_ascii=False,
    )

    # Случай A: обрыв во время recheck (ошибка LLM), затем при рестарте recheck подтверждает.
    repo, storage, task, lease, engine = await _make_repo_and_task("task-recheck-ok")
    try:
        llm1 = _ScriptedDeckLlm(
            catalog_entries={1: _default_catalog_entries()[1]},
            verify_responses={1: [strong_verdict, strong_verdict]},
            fail_on={("slide_semantic_recheck", "slide:1"): 1},
        )
        svc1 = DocumentAlignmentService(
            llm=llm1,
            models=["gemini-3-flash"],
            effort="low",
            prompts_dir=PROMPTS_DIR,
        )
        session1 = await _make_session(repo, storage, task, lease, tmp_path / "cp1")
        res1 = await svc1.align(
            assets=assets,
            section_layout=section_layout,
            srt_content=SAMPLE_SRT,
            checkpoints=session1,
            plan_id="plan-recheck",
        )
        # При обрыве recheck сильный вердикт НЕ стал подтверждённым (упал в _global_recovery,
        # model_confirmed=False -> не выше probable или unbound).
        assert res1.assignments[0].assignment_confidence != "verified"
        saved_task = await repo.get(task.task_id)
        assert saved_task is not None
        cp1 = parse_task_checkpoints(saved_task.checkpoints)
        assert cp1.slide_semantic_verifications["1"].decision == "strong_pending_recheck"
        assert "1" not in cp1.slide_semantic_rechecks

        # Рестарт: Pass 1 не повторяется, выполняется только Pass 2 (recheck) и подтверждает.
        llm2 = _ScriptedDeckLlm(
            catalog_entries={1: _default_catalog_entries()[1]},
            verify_responses={1: [strong_verdict]},
        )
        svc2 = DocumentAlignmentService(
            llm=llm2,
            models=["gemini-3-flash"],
            effort="low",
            prompts_dir=PROMPTS_DIR,
        )
        session2 = await _make_session(repo, storage, task, lease, tmp_path / "cp2")
        res2 = await svc2.align(
            assets=assets,
            section_layout=section_layout,
            srt_content=SAMPLE_SRT,
            checkpoints=session2,
            plan_id="plan-recheck",
        )
        assert ("slide_catalog", "slides:1") not in llm2.calls
        assert ("slide_semantic_verify", "slide:1") not in llm2.calls
        assert ("slide_semantic_recheck", "slide:1") in llm2.calls
        assert res2.assignments[0].match_status == "discussed"
        assert res2.assignments[0].global_section_id == 0

        saved_task2 = await repo.get(task.task_id)
        assert saved_task2 is not None
        cp2 = parse_task_checkpoints(saved_task2.checkpoints)
        assert cp2.slide_semantic_rechecks["1"].confirmed is True

        # Повторный прогон: 0 LLM-вызовов вообще.
        llm3 = _ScriptedDeckLlm(
            catalog_entries={1: _default_catalog_entries()[1]},
            verify_responses={1: []},
        )
        svc3 = DocumentAlignmentService(
            llm=llm3,
            models=["gemini-3-flash"],
            effort="low",
            prompts_dir=PROMPTS_DIR,
        )
        session3 = await _make_session(repo, storage, task, lease)
        res3 = await svc3.align(
            assets=assets,
            section_layout=section_layout,
            srt_content=SAMPLE_SRT,
            checkpoints=session3,
            plan_id="plan-recheck",
        )
        assert llm3.calls == []
        assert res3.assignments == res2.assignments
    finally:
        await engine.dispose()

    # Случай B: recheck отклоняет сильный вердикт -> confirmed=False, откат в recovery.
    repo_b, storage_b, task_b, lease_b, engine_b = await _make_repo_and_task("task-recheck-reject")
    try:
        llm_b = _ScriptedDeckLlm(
            catalog_entries={1: _default_catalog_entries()[1]},
            verify_responses={1: [strong_verdict, weak_recheck]},
        )
        svc_b = DocumentAlignmentService(
            llm=llm_b,
            models=["gemini-3-flash"],
            effort="low",
            prompts_dir=PROMPTS_DIR,
        )
        session_b = await _make_session(repo_b, storage_b, task_b, lease_b)
        res_b = await svc_b.align(
            assets=assets,
            section_layout=section_layout,
            srt_content=SAMPLE_SRT,
            checkpoints=session_b,
            plan_id="plan-recheck-b",
        )
        saved_b = await repo_b.get(task_b.task_id)
        assert saved_b is not None
        cp_b = parse_task_checkpoints(saved_b.checkpoints)
        assert cp_b.slide_semantic_verifications["1"].decision == "strong_pending_recheck"
        assert cp_b.slide_semantic_rechecks["1"].confirmed is False
        assert res_b.assignments[0].assignment_confidence != "verified"
    finally:
        await engine_b.dispose()


@pytest.mark.asyncio
async def test_catalog_independent_of_plan_and_corruption_isolated_per_unit(
    tmp_path: Path,
) -> None:
    pdf_path = _make_pdf(
        tmp_path / "deck.pdf",
        [
            "Raft AppendEntries RequestVote",
            "B-tree сбалансированные листья",
            "Алгоритм Дейкстры приоритетная очередь",
        ],
    )
    assets = await DocumentSlideProvider(slides_path=pdf_path).get_slides(
        output_dir=tmp_path / "slides"
    )
    layout_v1 = [
        [
            {"title": "S1", "start": "00:00:00,000", "end": "00:00:20,000"},
            {"title": "S2", "start": "00:00:20,000", "end": "00:00:40,000"},
            {"title": "S3", "start": "00:00:40,000", "end": "00:01:00,000"},
        ]
    ]
    layout_v2 = [
        [
            {"title": "S1 renamed", "start": "00:00:00,000", "end": "00:00:22,000"},
            {"title": "S2 renamed", "start": "00:00:22,000", "end": "00:00:42,000"},
            {"title": "S3 renamed", "start": "00:00:42,000", "end": "00:01:00,000"},
        ]
    ]
    repo, storage, task, lease, engine = await _make_repo_and_task("task-indep")
    try:
        llm1 = _ScriptedDeckLlm(
            catalog_entries=_default_catalog_entries(),
            verify_responses=_default_verify_responses(),
        )
        svc1 = DocumentAlignmentService(
            llm=llm1, models=["gemini-3-flash"], effort="low", prompts_dir=PROMPTS_DIR
        )
        session1 = await _make_session(repo, storage, task, lease, tmp_path / "cp1")
        await svc1.align(
            assets=assets,
            section_layout=layout_v1,
            srt_content=SAMPLE_SRT,
            checkpoints=session1,
            plan_id="plan-v1",
        )
        assert ("slide_catalog", "slides:1,2") in llm1.calls
        assert ("slide_catalog", "slides:3") in llm1.calls

        # Меняем границы плана и plan_id: привязка пересчитывается, но каталог НЕ пересчитывается!
        llm2 = _ScriptedDeckLlm(
            catalog_entries=_default_catalog_entries(),
            verify_responses=_default_verify_responses(),
        )
        svc2 = DocumentAlignmentService(
            llm=llm2, models=["gemini-3-flash"], effort="low", prompts_dir=PROMPTS_DIR
        )
        session2 = await _make_session(repo, storage, task, lease, tmp_path / "cp2")
        await svc2.align(
            assets=assets,
            section_layout=layout_v2,
            srt_content=SAMPLE_SRT,
            checkpoints=session2,
            plan_id="plan-v2",
        )
        assert ("slide_catalog", "slides:1,2") not in llm2.calls
        assert ("slide_catalog", "slides:3") not in llm2.calls
        assert ("slide_semantic_verify", "slide:1") in llm2.calls

        # Повреждаем один артефакт verify (slide 2): каталог и слайды 1,3 не пересчитываются!
        saved_task = await repo.get(task.task_id)
        assert saved_task is not None
        cp = parse_task_checkpoints(saved_task.checkpoints)
        corrupt_key = cp.slide_semantic_verifications["2"].artifact.key
        storage.objects[corrupt_key] = b"{corrupted-json"

        llm3 = _ScriptedDeckLlm(
            catalog_entries=_default_catalog_entries(),
            verify_responses=_default_verify_responses(),
        )
        svc3 = DocumentAlignmentService(
            llm=llm3, models=["gemini-3-flash"], effort="low", prompts_dir=PROMPTS_DIR
        )
        session3 = await _make_session(repo, storage, task, lease)
        await svc3.align(
            assets=assets,
            section_layout=layout_v2,
            srt_content=SAMPLE_SRT,
            checkpoints=session3,
            plan_id="plan-v2",
        )
        assert llm3.calls == [("slide_semantic_verify", "slide:2")]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_slide_windows_adr0001_restricts_binding_to_established_window(
    tmp_path: Path,
) -> None:
    # Слайд 1 содержит текст про B-tree (который обсуждается в секции 1: 20..40с),
    # но установленное окно кадра для слайда 1 — (0.0, 20.0) (секция 0).
    # По ADR-0001 окно — факт и не оспаривается речью: слайд не должен уехать в секцию 1.
    pdf_path = _make_pdf(
        tmp_path / "deck.pdf",
        ["B-tree сбалансированные листья поиск по диапазону"],
    )
    assets = await DocumentSlideProvider(slides_path=pdf_path).get_slides(
        output_dir=tmp_path / "slides"
    )
    section_layout = [
        [
            {"title": "Протокол Raft", "start": "00:00:00,000", "end": "00:00:20,000"},
            {"title": "Индексы B-tree", "start": "00:00:20,000", "end": "00:00:40,000"},
        ]
    ]
    svc = DocumentAlignmentService(llm=None, tuning=AlignmentTuning(deck_min_supported_slides=0))
    res_no_win = await svc.align(
        assets=assets,
        section_layout=section_layout,
        srt_content=SAMPLE_SRT,
        slide_windows=None,
    )
    assert res_no_win.assignments[0].global_section_id == 1

    res_with_win = await svc.align(
        assets=assets,
        section_layout=section_layout,
        srt_content=SAMPLE_SRT,
        slide_windows={1: (0.0, 20.0)},
    )
    assert res_with_win.assignments[0].global_section_id != 1


@pytest.mark.asyncio
async def test_foreign_deck_mismatch_clears_catalog_and_unmentioned_blank_role(
    tmp_path: Path,
) -> None:
    pdf_path = _make_pdf(
        tmp_path / "foreign.pdf",
        ["Квантовая хромодинамика глюоны кварки", ""],
    )
    assets = await DocumentSlideProvider(slides_path=pdf_path).get_slides(
        output_dir=tmp_path / "slides"
    )
    section_layout = [[{"title": "Протокол Raft", "start": "00:00:00,000", "end": "00:00:20,000"}]]
    svc = DocumentAlignmentService(llm=None)
    res = await svc.align(
        assets=assets,
        section_layout=section_layout,
        srt_content=SAMPLE_SRT,
    )
    assert res.catalog == {}
    assert all(a.match_status == "deck_mismatch" for a in res.assignments)
    assert all(a.status_reason == "deck_mismatch" for a in res.assignments)

    # Проверяем, что пустой слайд без каталога даёт unmentioned + no_candidates,
    # а слайд с ролью blank из каталога даёт unmentioned + service_role.
    pdf_valid = _make_pdf(
        tmp_path / "valid.pdf",
        ["Raft AppendEntries RequestVote выборы лидера", ""],
    )
    assets_valid = await DocumentSlideProvider(slides_path=pdf_valid).get_slides(
        output_dir=tmp_path / "slides_valid"
    )
    res_valid = await svc.align(
        assets=assets_valid,
        section_layout=section_layout,
        srt_content=SAMPLE_SRT,
    )
    assert res_valid.assignments[0].match_status == "discussed"
    assert res_valid.assignments[1].match_status == "unmentioned"
    assert res_valid.assignments[1].status_reason == "no_candidates"

    llm_blank = _ScriptedDeckLlm(
        catalog_entries={
            1: _default_catalog_entries()[1],
            2: {
                "slide_num": 2,
                "role": "blank",
                "title": None,
                "visible_text": "",
                "source_concepts": [],
                "transcript_language_terms": [],
                "visual_summary": "",
                "formulas": [],
                "proper_nouns": [],
            },
        },
        verify_responses={1: _default_verify_responses()[1]},
    )
    svc_blank = DocumentAlignmentService(
        llm=llm_blank,
        models=["gemini-3-flash"],
        effort="low",
        prompts_dir=PROMPTS_DIR,
    )
    res_blank = await svc_blank.align(
        assets=assets_valid,
        section_layout=section_layout,
        srt_content=SAMPLE_SRT,
    )
    assert res_blank.assignments[0].match_status == "discussed"
    assert res_blank.assignments[1].match_status == "unmentioned"
    assert res_blank.assignments[1].status_reason == "service_role"


@pytest.mark.asyncio
async def test_no_slides_mode_and_task_ownership_lost_propagation(
    tmp_path: Path,
) -> None:
    # 1. Режим без слайдов проходит без ошибок и не создаёт deck-чекпоинтов.
    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(SAMPLE_SRT, encoding="utf-8")
    repo, storage, task, lease, engine = await _make_repo_and_task("task-no-slides")
    try:
        llm = _ScriptedDeckLlm(catalog_entries={}, verify_responses={})
        s = _make_structurizer(llm, mode="v2")
        session = await _make_session(repo, storage, task, lease)
        res = await s.structurize(
            srt_path=srt_path,
            output_dir=tmp_path / "out_noslides",
            slide_assets=[],
            checkpoints=session,
        )
        assert len(res.topics) == 2
        saved = await repo.get(task.task_id)
        assert saved is not None
        cp = parse_task_checkpoints(saved.checkpoints)
        assert cp.deck_pages is None
        assert cp.slide_catalog_batches == {}
        assert cp.slide_semantic_verifications == {}
    finally:
        await engine.dispose()

    # 2. Потеря lease (TaskOwnershipLost) при сохранении каталога пробрасывается, а не глотается.
    pdf_path = _make_pdf(tmp_path / "deck_own.pdf", ["Raft AppendEntries"])
    assets = await DocumentSlideProvider(slides_path=pdf_path).get_slides(
        output_dir=tmp_path / "slides_own"
    )
    repo2, storage2, task2, lease2, engine2 = await _make_repo_and_task("task-own-lost")
    try:
        llm2 = _ScriptedDeckLlm(
            catalog_entries={1: _default_catalog_entries()[1]},
            verify_responses=_default_verify_responses(),
        )
        s2 = _make_structurizer(llm2, mode="v2")
        session2 = await _make_session(repo2, storage2, task2, lease2)

        async def _lost_save(*args: Any, **kwargs: Any) -> Any:
            raise TaskOwnershipLost("lease stolen")

        session2.save_slide_catalog_batch = _lost_save  # type: ignore[method-assign]
        with pytest.raises(TaskOwnershipLost):
            await s2.structurize(
                srt_path=srt_path,
                output_dir=tmp_path / "out_own",
                slide_assets=assets,
                checkpoints=session2,
                context=StructurizeContext(source_kind="audio"),
            )
    finally:
        await engine2.dispose()
