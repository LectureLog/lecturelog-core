"""Unit-тесты единого плана (тикет 20): конфиг, валидация, реконструкция шкалы, дефекты."""

from __future__ import annotations

import pytest

from lecturelog.config.settings import LlmConfig
from lecturelog.domain.slides import TranscriptBlock
from lecturelog.infrastructure.structurize.unified_plan import (
    DEFAULT_MAX_SECTION_DURATION_S,
    UnifiedPlanFatalError,
    build_section_timeline_from_cue_ranges,
    parse_and_validate_unified_plan,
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
