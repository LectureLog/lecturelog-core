from __future__ import annotations

from lecturelog.infrastructure.srt import (
    TRANSCRIPT_REPRESENTATION_COMPACT,
    TRANSCRIPT_REPRESENTATION_RAW_SRT,
    build_transcript_representation_info,
    extract_compact_planning_fragment,
    extract_compact_render_fragment,
    format_compact_planning_transcript,
    format_compact_render_transcript,
    format_short_time,
    format_time,
    parse_ordered_cues,
)

COMPLEX_SRT = (
    "10\n"
    "00:00:00,000 --> 00:00:06,000\n"
    "Алгоритм Дейкстры НЕ является жадным для отрицательных весов...\n"
    "сложность O((V + E) log V), константа 3.14159.\n\n"
    "11\n"
    "00:00:04,500 --> 00:00:09,250\n"
    "Перекрывающаяся реплика: P(A|B) = P(B|A) * P(A) / P(B),\n"
    "никогда не отбрасывайте нормировку на 100%.\n\n"
    "12\n"
    "00:05:12,000 --> 00:05:18,000\n"
    "После длинной паузы: кстати, дедлайн сдвигается на пятницу, 18:00.\n\n"
    "13\n"
    "01:02:03,400 --> 01:02:09,900\n"
    "Последняя реплика за часовой отметкой... и имя ENIAC.\n"
)


def test_format_short_time_and_format_time_normalization() -> None:
    assert format_short_time(0.0) == "00:00"
    assert format_short_time(5.9) == "00:05"
    assert format_short_time(312.0) == "05:12"
    assert format_short_time(3723.4) == "1:02:03"

    assert format_time("00:05:12,000") == "00:05:12"
    assert format_time("05:12") == "00:05:12"
    assert format_time("1:02:03") == "01:02:03"
    assert format_time("01:02:03.400") == "01:02:03"


def test_parse_ordered_cues_assigns_stable_ids_sorted_by_start() -> None:
    unsorted_srt = (
        "2\n00:00:10,000 --> 00:00:15,000\nВторая по времени\n\n"
        "1\n00:00:02,000 --> 00:00:05,000\nПервая А\n\n"
        "3\n00:00:02,000 --> 00:00:06,000\nПервая Б (та же секунда)\n"
    )
    cues = parse_ordered_cues(unsorted_srt)
    assert [(c.block_id, c.start_s, c.text) for c in cues] == [
        (1, 2.0, "Первая А"),
        (2, 2.0, "Первая Б (та же секунда)"),
        (3, 10.0, "Вторая по времени"),
    ]


def test_compact_planning_shows_stable_ids_and_short_time_anchors_without_srt_markup() -> None:
    cues = parse_ordered_cues(COMPLEX_SRT)
    planning = format_compact_planning_transcript(cues)

    assert "-->" not in planning
    assert ",000" not in planning
    lines = planning.splitlines()
    assert len(lines) == 4
    assert lines[0].startswith("[1 00:00] ")
    assert lines[1].startswith("[2 00:04] ")
    assert lines[2].startswith("[3 05:12] ")
    assert lines[3].startswith("[4 1:02:03] ")

    # Фрагмент для subsplit сохраняет те же глобальные стабильные номера реплик.
    fragment = extract_compact_planning_fragment(cues, "00:05:00", "01:03:00")
    frag_lines = fragment.splitlines()
    assert len(frag_lines) == 2
    assert frag_lines[0].startswith("[3 05:12] ")
    assert frag_lines[1].startswith("[4 1:02:03] ")


def test_compact_render_preserves_all_speech_without_srt_markup_or_filtering() -> None:
    cues = parse_ordered_cues(COMPLEX_SRT)
    rendered = format_compact_render_transcript(cues, cue_range=(1, 4))

    assert "-->" not in rendered
    assert "00:00:00,000" not in rendered
    assert "[1 00:00]" not in rendered

    lines = rendered.splitlines()
    assert len(lines) == 4
    # Имена, числа, формулы, отрицания, многоточия, отступления, многострочные реплики сохранены.
    assert "Дейкстры" in lines[0]
    assert "НЕ является" in lines[0]
    assert "..." in lines[0]
    assert "O((V + E) log V)" in lines[0]
    assert "3.14159" in lines[0]
    assert "P(A|B) = P(B|A) * P(A) / P(B)" in lines[1]
    assert "никогда не отбрасывайте нормировку на 100%" in lines[1]
    assert "дедлайн сдвигается на пятницу, 18:00" in lines[2]
    assert "ENIAC" in lines[3]

    # Соседние диапазоны реплик не теряют и не дублируют речь на границе.
    part1 = format_compact_render_transcript(cues, cue_range=(1, 2))
    part2 = format_compact_render_transcript(cues, cue_range=(3, 4))
    assert f"{part1}\n{part2}" == rendered

    # Fallback по таймкодам без cue_range тоже не теряет перекрывающиеся реплики.
    by_time = extract_compact_render_fragment(cues, "00:00:00", "00:00:09,250")
    assert by_time == part1


def test_representation_info_distinguishes_versions_and_rollback() -> None:
    raw_info = build_transcript_representation_info(
        compact_enabled=False,
        prompt_versions={"split_topics": "split_topics_v1.md", "render": "section_v1.md"},
        srt_content=COMPLEX_SRT,
        cue_count=4,
    )
    compact_info = build_transcript_representation_info(
        compact_enabled=True,
        prompt_versions={
            "split_topics": "split_topics_compact_v1.md",
            "render": "section_compact_v1.md",
        },
        srt_content=COMPLEX_SRT,
        cue_count=4,
    )
    rollback_info = build_transcript_representation_info(
        compact_enabled=False,
        prompt_versions={"split_topics": "split_topics_v1.md", "render": "section_v1.md"},
        srt_content=COMPLEX_SRT,
        cue_count=4,
    )

    assert raw_info.version == TRANSCRIPT_REPRESENTATION_RAW_SRT
    assert compact_info.version == TRANSCRIPT_REPRESENTATION_COMPACT
    assert raw_info.fingerprint != compact_info.fingerprint
    assert rollback_info == raw_info
    assert raw_info.source_srt_sha256 == compact_info.source_srt_sha256
    assert raw_info.cue_count == 4


def test_compact_fragment_includes_boundary_cue_with_subsecond_start() -> None:
    srt = (
        "1\n00:05:10,200 --> 00:05:11,900\nПервая реплика.\n\n"
        "2\n00:05:12,400 --> 00:05:14,100\nПоследняя реплика на границе.\n"
    )
    cues = parse_ordered_cues(srt)

    planning = extract_compact_planning_fragment(cues, "05:10", "05:12")
    render = extract_compact_render_fragment(cues, "05:10", "05:12")

    assert "[2 05:12] Последняя реплика на границе." in planning
    assert "Последняя реплика на границе." in render
