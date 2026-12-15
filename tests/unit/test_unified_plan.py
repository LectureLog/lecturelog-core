"""Unit-тесты единого плана (тикет 20): конфиг, валидация, реконструкция шкалы, дефекты."""

from __future__ import annotations

import pytest

from lecturelog.config.settings import LlmConfig
from lecturelog.domain.slides import TranscriptBlock
from lecturelog.infrastructure.structurize.unified_plan import (
    DEFAULT_MAX_SECTION_DURATION_S,
    UnifiedPlanFatalError,
    build_section_timeline_from_cue_ranges,
    infer_topic_cue_bounds,
    parse_and_validate_unified_plan,
    snap_repaired_topic_sections_to_cues,
)


def _make_cues(durations_s: list[float], *, start_at: float = 0.0) -> tuple[TranscriptBlock, ...]:
    cues: list[TranscriptBlock] = []
    cursor = start_at
    for idx, dur in enumerate(durations_s, start=1):
        cues.append(
            TranscriptBlock(
                block_id=idx,
                start_s=cursor,
                end_s=cursor + dur,
                text=f"Реплика {idx}",
            )
        )
        cursor += dur
    return tuple(cues)


def test_unified_plan_config_defaults_off_and_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("LLM_UNIFIED_PLAN", raising=False)
    monkeypatch.delenv("LLM_COMPACT_TRANSCRIPT", raising=False)
    monkeypatch.delenv("LLM_RENDER_PROFILE", raising=False)

    cfg = LlmConfig()
    assert cfg.unified_plan is False
    assert cfg.compact_transcript is False
    assert cfg.unified_plan_max_input_tokens == 120_000

    # Включается независимо от compact_transcript и render_profile
    monkeypatch.setenv("LLM_UNIFIED_PLAN", "true")
    monkeypatch.setenv("LLM_COMPACT_TRANSCRIPT", "false")
    cfg_unified_raw = LlmConfig()
    assert cfg_unified_raw.unified_plan is True
    assert cfg_unified_raw.compact_transcript is False

    monkeypatch.setenv("LLM_COMPACT_TRANSCRIPT", "true")
    cfg_unified_compact = LlmConfig()
    assert cfg_unified_compact.unified_plan is True
    assert cfg_unified_compact.compact_transcript is True


def test_valid_unified_plan_reconstructs_times_and_full_coverage() -> None:
    # 6 реплик по 90 секунд = 9 минут, 2 темы, 3 раздела по 3 минуты
    cues = _make_cues([90.0, 90.0, 90.0, 90.0, 90.0, 90.0])
    raw = [
        {
            "title": "Основы распределённых систем",
            "sections": [
                {"title": "Постановка задачи", "start_cue": 1},
                {"title": "Модели сбоев", "start_cue": 3},
            ],
        },
        {
            "title": "Алгоритмы консенсуса",
            "sections": [
                {"title": "Протокол Raft", "start_cue": 5},
            ],
        },
    ]

    result = parse_and_validate_unified_plan(raw, cues)

    assert result.defective_topics == {}
    assert len(result.topics_data) == 2
    assert result.topics_data[0]["title"] == "Основы распределённых систем"
    assert result.topics_data[0]["start"] == "00:00:00,000"
    assert result.topics_data[0]["end"] == "00:06:00,000"
    assert result.topics_data[1]["start"] == "00:06:00,000"
    assert result.topics_data[1]["end"] == "00:09:00,000"

    assert len(result.topics_sections) == 2
    assert [s["title"] for s in result.topics_sections[0]] == [
        "Постановка задачи",
        "Модели сбоев",
    ]
    assert result.topics_sections[0][0]["start"] == "00:00:00,000"
    assert result.topics_sections[0][0]["end"] == "00:03:00,000"
    assert result.topics_sections[0][1]["start"] == "00:03:00,000"
    assert result.topics_sections[0][1]["end"] == "00:06:00,000"
    assert result.topics_sections[1][0]["start"] == "00:06:00,000"
    assert result.topics_sections[1][0]["end"] == "00:09:00,000"
    assert result.cue_ranges == [(1, 2), (3, 4), (5, 6)]


def test_indivisible_long_cue_is_preserved_intact() -> None:
    # Одна длинная неделимая реплика на 9 минут (540с > 360с) — валидна и не режется
    cues = _make_cues([540.0, 120.0])
    raw = [
        {
            "title": "Длинное объяснение",
            "sections": [
                {"title": "Неделимая реплика", "start_cue": 1},
                {"title": "Короткий итог", "start_cue": 2},
            ],
        }
    ]

    result = parse_and_validate_unified_plan(raw, cues)
    assert result.defective_topics == {}
    assert result.cue_ranges == [(1, 1), (2, 2)]
    assert result.topics_sections[0][0]["start"] == "00:00:00,000"
    assert result.topics_sections[0][0]["end"] == "00:09:00,000"


def test_missing_boundary_in_multi_cue_long_section_marks_only_that_topic() -> None:
    # Тема 0: 2 реплики по 100с = 200с (норма, ~3.3 мин)
    # Тема 1: 8 реплик по 60с = 480с (8 мин > 6 мин, пропущена граница)
    cues = _make_cues([100.0, 100.0] + [60.0] * 8)
    raw = [
        {
            "title": "Введение",
            "sections": [{"title": "Обзор курса", "start_cue": 1}],
        },
        {
            "title": "Основная часть",
            "sections": [{"title": "Вся основная часть без разбиения", "start_cue": 3}],
        },
    ]

    result = parse_and_validate_unified_plan(
        raw, cues, max_section_duration_s=DEFAULT_MAX_SECTION_DURATION_S
    )
    assert set(result.defective_topics.keys()) == {1}
    assert result.defective_topics[1] == "missing_boundary"
    # Тема 0 остаётся валидной и готовой к сохранению
    assert result.topics_sections[0] is not None
    assert len(result.topics_sections[0]) == 1
    assert result.topic_cue_bounds[1] == (3, 10)


@pytest.mark.parametrize(
    ("bad_sections", "expected_reason"),
    [
        ([{"title": "English Section Title", "start_cue": 3}], "non_russian_title"),
        ([{"title": "Неизвестная реплика", "start_cue": 99}], "unknown_cue_id"),
        ([{"title": "Нулевая реплика", "start_cue": 0}], "unknown_cue_id"),
        ([{"title": "Булево значение", "start_cue": True}], "invalid_cue_id"),
        (
            [
                {"title": "Повтор границы один", "start_cue": 3},
                {"title": "Повтор границы два", "start_cue": 3},
            ],
            "duplicate_cue_id",
        ),
        (
            [
                {"title": "Вторая раньше", "start_cue": 4},
                {"title": "Первая позже", "start_cue": 3},
            ],
            "non_monotonic_sequence",
        ),
    ],
)
def test_local_topic_defects_isolate_affected_topic(
    bad_sections: list[dict], expected_reason: str
) -> None:
    cues = _make_cues([60.0] * 6)
    raw = [
        {
            "title": "Корректная тема",
            "sections": [{"title": "Корректный раздел", "start_cue": 1}],
        },
        {
            "title": "Проблемная тема",
            "start_cue": 3,
            "sections": bad_sections,
        },
    ]

    result = parse_and_validate_unified_plan(raw, cues)
    assert set(result.defective_topics.keys()) == {1}
    assert result.defective_topics[1] == expected_reason
    assert result.topics_sections[0] is not None
    assert result.topic_cue_bounds[0] == (1, 2)
    assert result.topic_cue_bounds[1] == (3, 6)


def test_uncovered_first_cue_marks_topic_zero_for_repair() -> None:
    cues = _make_cues([60.0] * 6)
    raw = [
        {
            "title": "Первая тема",
            "sections": [{"title": "Пропустили начало", "start_cue": 2}],
        },
        {
            "title": "Вторая тема",
            "sections": [{"title": "Продолжение", "start_cue": 4}],
        },
    ]

    result = parse_and_validate_unified_plan(raw, cues)
    assert set(result.defective_topics.keys()) == {0}
    assert result.defective_topics[0] == "uncovered_first_cue"
    # Границы темы 0 расширены до первой реплики для точечного восстановления
    assert result.topic_cue_bounds[0] == (1, 3)
    assert result.topic_cue_bounds[1] == (4, 6)
    assert result.topics_sections[1] is not None


@pytest.mark.parametrize(
    ("raw_plan", "expected_reason"),
    [
        ({}, "schema_error"),
        ([], "schema_error"),
        (
            [{"title": "English Topic", "sections": [{"title": "Раздел", "start_cue": 1}]}],
            "non_russian_topic_title",
        ),
        (
            [
                {"title": "Первая тема", "sections": [{"title": "Раздел 1", "start_cue": 4}]},
                {"title": "Вторая тема", "sections": [{"title": "Раздел 2", "start_cue": 2}]},
            ],
            "non_monotonic_topics",
        ),
        (
            [
                {
                    "title": "Тема без валидных реплик",
                    "sections": [{"title": "Раздел", "start_cue": 999}],
                },
            ],
            "invalid_topic_boundary",
        ),
        (
            [
                {"title": "Тема один", "sections": [{"title": "English 1", "start_cue": 1}]},
                {"title": "Тема два", "sections": [{"title": "English 2", "start_cue": 4}]},
            ],
            "all_topics_defective",
        ),
    ],
)
def test_fatal_whole_plan_defects_raise_for_two_stage_fallback(
    raw_plan: object, expected_reason: str
) -> None:
    cues = _make_cues([60.0] * 6)
    with pytest.raises(UnifiedPlanFatalError) as exc_info:
        parse_and_validate_unified_plan(raw_plan, cues)
    assert exc_info.value.reason == expected_reason


def test_build_section_timeline_from_cue_ranges_keeps_adjacent_monotonic_clips() -> None:
    # Реплики с длинной паузой между репликой 2 и 3
    cues = (
        TranscriptBlock(1, 0.0, 5.0, "Один"),
        TranscriptBlock(2, 5.0, 10.0, "Два"),
        TranscriptBlock(3, 300.0, 310.0, "Три"),
        TranscriptBlock(4, 310.0, 320.0, "Четыре"),
    )
    sections_by_topic = [
        [{"title": "Начало"}],
        [{"title": "После паузы"}],
    ]
    ranges_by_topic = [[(1, 2)], [(3, 4)]]
    built_sections, flat_ranges = build_section_timeline_from_cue_ranges(
        sections_by_topic, ranges_by_topic, cues
    )
    assert flat_ranges == [(1, 2), (3, 4)]
    assert built_sections[0][0]["start"] == "00:00:00,000"
    assert built_sections[0][0]["end"] == "00:05:00,000"
    assert built_sections[1][0]["start"] == "00:05:00,000"
    assert built_sections[1][0]["end"] == "00:05:20,000"


@pytest.mark.asyncio
async def test_unified_plan_resume_from_topics_plan_preserves_neighbor_bounds_on_repair(tmp_path):
    from pathlib import Path
    from types import SimpleNamespace

    from lecturelog.application.checkpoints import TaskCheckpointSession
    from lecturelog.domain.checkpoints import (
        UNIFIED_PLAN_PROCESSING_VERSION,
        compute_plan_id,
        compute_topic_subsplit_fingerprint,
        compute_unified_plan_fingerprint,
        sha256_text,
    )
    from lecturelog.domain.enums import TaskStatus
    from lecturelog.domain.models import Task
    from lecturelog.domain.slides import TranscriptRepresentationInfo
    from lecturelog.infrastructure.srt import extract_srt_fragment, parse_ordered_cues
    from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
    from tests.support.fake_storage import FakeStorage

    srt = (
        "1\n00:00:00,000 --> 00:00:10,000\nТема один, реплика один.\n\n"
        "2\n00:00:10,000 --> 00:00:20,000\nТема один, реплика два.\n\n"
        "3\n00:00:20,000 --> 00:00:30,000\nТема два, реплика три.\n\n"
        "4\n00:00:30,000 --> 00:00:40,000\nТема два, реплика четыре.\n\n"
        "5\n00:00:40,000 --> 00:00:50,000\nТема три, реплика пять.\n\n"
        "6\n00:00:50,000 --> 00:01:00,000\nТема три, реплика шесть.\n"
    )
    ordered_cues = parse_ordered_cues(srt)
    srt_sha = sha256_text(srt)

    class _FakeRepo:
        def __init__(self, task: Task) -> None:
            self.task = task

        async def get(self, task_id: str) -> Task | None:
            return self.task if task_id == self.task.task_id else None

        async def update(self, task: Task) -> None:
            self.task = task

        async def update_fenced(self, task: Task, **kwargs) -> bool:
            self.task = task
            return True

    class _RepairOnlyLlm:
        _max_tokens = 65536
        _max_attempts_required = 3

        async def call(self, *, prompt, models, effort=None, **kwargs):
            # Ремонт темы 1 возвращает намеренно вылезающие за границы соседних тем таймкоды!
            return '[{"title": "Ремонт темы 2", "start": "00:00:05,000", "end": "00:00:55,000"}]'

    prompts_dir = Path(__file__).resolve().parents[2] / "prompts"
    structurizer = GeminiStructurizer(
        gemini_client=_RepairOnlyLlm(),
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=prompts_dir,
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
    )
    task = Task(task_id="c" * 32, source_kind="audio", status=TaskStatus.PROCESSING)
    repo = _FakeRepo(task)
    storage = FakeStorage()
    checkpoints = TaskCheckpointSession(
        task=task,
        repository=repo,
        storage=storage,
        work_dir=tmp_path / "cp",
        lease=None,
        usage_accumulator=SimpleNamespace(usage={"total": {}}, compute_total=lambda: None),
    )
    representation = TranscriptRepresentationInfo(
        version="raw_srt_v1",
        compact_enabled=False,
        fingerprint="fp-unified",
        cue_count=len(ordered_cues),
        prompt_versions={},
        source_srt_sha256=srt_sha,
    )

    unified_prompt_file = structurizer._resolve_prompt_filename(
        "unified_plan_v1.md", "unified_plan_compact_v1.md"
    )
    unified_prompt_sha = sha256_text(structurizer._read_prompt(unified_prompt_file))
    unified_plan_fp = compute_unified_plan_fingerprint(
        srt_sha256=srt_sha,
        cue_count=len(ordered_cues),
        compact_transcript=False,
        representation_version=representation.version,
        prompt_file=unified_prompt_file,
        prompt_sha256=unified_prompt_sha,
        effort=structurizer._effort_split,
        models=structurizer._split_models,
        quality_policy_version=structurizer._quality_policy_version,
    )
    topics_data = [
        {"title": "Тема 1", "start": "00:00:00,000", "end": "00:00:20,000"},
        {"title": "Тема 2", "start": "00:00:20,000", "end": "00:00:40,000"},
        {"title": "Тема 3", "start": "00:00:40,000", "end": "00:01:00,000"},
    ]
    plan_id = compute_plan_id(unified_plan_fp, topics_data)
    await checkpoints.save_topics_plan(
        plan_id=plan_id,
        fingerprint=unified_plan_fp,
        srt_sha256=srt_sha,
        topics_data=topics_data,
        model="google/gemini-3.6-flash",
        effort=structurizer._effort_split,
        quality_policy_version=structurizer._quality_policy_version,
        processing_version=UNIFIED_PLAN_PROCESSING_VERSION,
        stage_progress_pct=10,
    )

    # Сохраняем чекпоинты для валидных тем 0 и 2; тему 1 оставляем на ремонт.
    for tidx, sec_title in ((0, "Секция темы 1"), (2, "Секция темы 3")):
        topic = topics_data[tidx]
        frag = extract_srt_fragment(srt, topic["start"], topic["end"])
        topic_fp = compute_topic_subsplit_fingerprint(
            plan_id=plan_id,
            plan_fingerprint=unified_plan_fp,
            topic_index=tidx,
            topic_title=topic["title"],
            topic_start=topic["start"],
            topic_end=topic["end"],
            fragment_sha256=sha256_text(frag),
            srt_sha256=srt_sha,
            compact_transcript=False,
            representation_version=representation.version,
            prompt_file=unified_prompt_file,
            prompt_sha256=unified_prompt_sha,
            effort=structurizer._effort_split,
            models=structurizer._split_models,
            processing_version=UNIFIED_PLAN_PROCESSING_VERSION,
            quality_policy_version=structurizer._quality_policy_version,
        )
        await checkpoints.save_topic_subsplit(
            plan_id=plan_id,
            topic_index=tidx,
            fingerprint=topic_fp,
            srt_sha256=srt_sha,
            sections=[{"title": sec_title, "start": topic["start"], "end": topic["end"]}],
            model="google/gemini-3.6-flash",
            effort=structurizer._effort_split,
            quality_policy_version=structurizer._quality_policy_version,
            processing_version=UNIFIED_PLAN_PROCESSING_VERSION,
            stage_progress_pct=20,
        )

    res_topics, res_sections, res_cue_ranges, *_rest = await structurizer._plan_unified_or_fallback(
        srt_content=srt,
        ordered_cues=ordered_cues,
        cue_count=len(ordered_cues),
        srt_sha256=srt_sha,
        representation=representation,
        split_topics_prompt_file="split_topics_v1.md",
        subsplit_prompt_file="split_v1.md",
        on_progress=None,
        on_usage=None,
        checkpoints=checkpoints,
        budget_task_id=None,
    )

    assert len(res_topics) == 3
    assert len(res_sections) == 3
    # Соседние валидные темы сохраняют свои точные диапазоны реплик (1..2) и (5..6),
    # а отремонтированная тема 1 прижата строго к (3..4)!
    assert res_cue_ranges == [(1, 2), (3, 4), (5, 6)]
    assert res_sections[0][0]["start"] == "00:00:00,000"
    assert res_sections[0][0]["end"] == "00:00:20,000"
    assert res_sections[1][0]["start"] == "00:00:20,000"
    assert res_sections[1][0]["end"] == "00:00:40,000"
    assert res_sections[2][0]["start"] == "00:00:40,000"
    assert res_sections[2][0]["end"] == "00:01:00,000"


def test_overlapping_cues_preserve_tail_in_topics_sections_and_partial_sections() -> None:
    # Реплика 1 перекрывается с репликой 2 (12с > 10с), реплика 2 с репликой 3 (24с > 20с)
    cues = (
        TranscriptBlock(1, 0.0, 12.0, "Реплика 1 с длинным хвостом"),
        TranscriptBlock(2, 10.0, 24.0, "Реплика 2 с хвостом"),
        TranscriptBlock(3, 20.0, 35.0, "Реплика 3"),
        TranscriptBlock(4, 35.0, 45.0, "Реплика 4"),
    )
    raw_valid = [
        {
            "title": "Первая тема",
            "sections": [
                {"title": "Первый раздел", "start_cue": 1},
                {"title": "Второй раздел", "start_cue": 2},
            ],
        },
        {
            "title": "Вторая тема",
            "sections": [
                {"title": "Третий раздел", "start_cue": 3},
            ],
        },
    ]

    result = parse_and_validate_unified_plan(raw_valid, cues)
    assert result.defective_topics == {}
    # Конец темы 0 и её разделов не обрезан по start_s следующей реплики (10с / 20с)
    assert result.topics_data[0]["end"] == "00:00:24,000"
    assert result.topics_sections[0][0]["end"] == "00:00:12,000"
    assert result.topics_sections[0][1]["end"] == "00:00:24,000"
    assert result.topics_sections[1][0]["start"] == "00:00:20,000"
    assert result.topics_sections[1][0]["end"] == "00:00:45,000"

    # Проверка build_section_timeline_from_cue_ranges напрямую
    built_sections, _ = build_section_timeline_from_cue_ranges(
        [[{"title": "А"}, {"title": "Б"}], [{"title": "В"}]],
        [[(1, 1), (2, 2)], [(3, 4)]],
        cues,
    )
    assert built_sections[0][0]["end"] == "00:00:12,000"
    assert built_sections[0][1]["end"] == "00:00:24,000"

    # Проверка ветки partial_sections (тема 1 дефектна, тема 0 валидна)
    raw_partial = [
        {
            "title": "Первая тема",
            "sections": [
                {"title": "Первый раздел", "start_cue": 1},
                {"title": "Второй раздел", "start_cue": 2},
            ],
        },
        {
            "title": "Вторая тема",
            "start_cue": 3,
            "sections": [{"title": "English Title", "start_cue": 3}],
        },
    ]
    partial_result = parse_and_validate_unified_plan(raw_partial, cues)
    assert set(partial_result.defective_topics.keys()) == {1}
    assert partial_result.topics_sections[0] is not None
    assert partial_result.topics_sections[0][0]["end"] == "00:00:12,000"
    assert partial_result.topics_sections[0][1]["end"] == "00:00:24,000"


def test_overlapping_cues_infer_and_snap_without_drift_and_same_start_s() -> None:
    # Реплики 1..4 с перекрытиями, реплики 4 и 5 с одинаковым start_s=30.0
    cues = (
        TranscriptBlock(1, 0.0, 15.0, "Реплика 1"),
        TranscriptBlock(2, 10.0, 25.0, "Реплика 2"),
        TranscriptBlock(3, 20.0, 35.0, "Реплика 3"),
        TranscriptBlock(4, 30.0, 34.0, "Реплика 4"),
        TranscriptBlock(5, 30.0, 40.0, "Реплика 5"),
        TranscriptBlock(6, 40.0, 50.0, "Реплика 6"),
    )
    topics_data = [
        {"title": "Тема 1", "start": "00:00:00,000", "end": "00:00:15,000"},
        {"title": "Тема 2", "start": "00:00:10,000", "end": "00:00:25,000"},
        {"title": "Тема 3", "start": "00:00:20,000", "end": "00:00:50,000"},
    ]
    # Точное попадание в start_s=10.0 и 20.0 не должно дрейфовать в предыдущую реплику
    bounds = infer_topic_cue_bounds(topics_data, cues)
    assert bounds == [(1, 1), (2, 2), (3, 6)]

    # snap_repaired_topic_sections_to_cues:
    # - точное попадание в 30.0 для двух секций на репликах 4 и 5 с одинаковым start_s=30.0
    repaired = [
        {"title": "Раздел А", "start": "00:00:20,000", "end": "00:00:35,000"},
        {"title": "Раздел Б", "start": "00:00:30,000", "end": "00:00:34,000"},
        {"title": "Раздел В", "start": "00:00:30,000", "end": "00:00:50,000"},
    ]
    kept, ranges = snap_repaired_topic_sections_to_cues(
        repaired,
        topic_first_cue=3,
        topic_last_cue=6,
        ordered_cues=cues,
        fallback_title="Тема 3",
    )
    assert [s["title"] for s in kept] == ["Раздел А", "Раздел Б", "Раздел В"]
    assert ranges == [(3, 3), (4, 4), (5, 6)]


def test_infer_topic_cue_bounds_legacy_mid_cue_checkpoint_compatibility() -> None:
    # Старый чекпоинт с границей, попавшей не в точный start_s, а в середину предыдущей реплики
    cues = (
        TranscriptBlock(1, 0.0, 10.0, "Реплика 1"),
        TranscriptBlock(2, 10.0, 20.0, "Реплика 2"),
        TranscriptBlock(3, 20.0, 30.0, "Реплика 3"),
    )
    topics_data = [
        {"title": "Тема 1", "start": "00:00:00,000", "end": "00:00:12,000"},
        {"title": "Тема 2", "start": "00:00:12,000", "end": "00:00:30,000"},
    ]
    bounds = infer_topic_cue_bounds(topics_data, cues)
    assert bounds == [(1, 1), (2, 3)]
