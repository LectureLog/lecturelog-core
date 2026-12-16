"""Валидация, восстановление таймкодов и изоляция локальных дефектов единого плана (C2)."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from lecturelog.domain.slides import TranscriptBlock
from lecturelog.infrastructure.srt import format_srt_seconds, parse_srt_time

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")

# Ориентир раздела — 3–5 минут; 6 минут (360с) дают мягкий запас без ложных
# срабатываний, но ловят пропущенную границу в многорепликовом разделе.
DEFAULT_MAX_SECTION_DURATION_S = 360.0


class UnifiedPlanFatalError(ValueError):
    """Неисправимый дефект всего единого плана (требует одного перехода на двухэтапный путь)."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class UnifiedPlanValidationResult:
    """Результат разбора единого плана: валидные темы и список тем для точечного ремонта."""

    topics_data: list[dict[str, str]]
    # None на позиции дефектной темы: её разделы будут пересчитаны точечно через subsplit.
    topics_sections: list[list[dict[str, str]] | None]
    # Точные 1-based диапазоны реплик по темам (None для дефектной темы).
    topic_section_cue_ranges: list[list[tuple[int, int]] | None]
    # 1-based границы [first_cue, last_cue] каждой темы на исходной шкале.
    topic_cue_bounds: list[tuple[int, int]]
    # Плоский список cue_ranges (заполнен, только если defective_topics пуст).
    cue_ranges: list[tuple[int, int]] | None
    # topic_index -> причина локального дефекта.
    defective_topics: dict[int, str]


def _parse_cue_id(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw


def _topic_anchor_cue(topic_item: dict[str, Any], cue_count: int) -> int | None:
    """Найти начальную реплику темы (явный start_cue темы или минимальный валидный в разделах)."""
    topic_cid = _parse_cue_id(topic_item.get("start_cue"))
    if topic_cid is not None and 1 <= topic_cid <= cue_count:
        return topic_cid
    raw_sections = topic_item.get("sections")
    if isinstance(raw_sections, list):
        valid_cids = [
            cid
            for sec in raw_sections
            if isinstance(sec, dict)
            and (cid := _parse_cue_id(sec.get("start_cue"))) is not None
            and 1 <= cid <= cue_count
        ]
        if valid_cids:
            return min(valid_cids)
    return None


def build_section_timeline_from_cue_ranges(
    sections_by_topic: Sequence[Sequence[dict[str, Any]]],
    ranges_by_topic: Sequence[Sequence[tuple[int, int]]],
    ordered_cues: Sequence[TranscriptBlock],
) -> tuple[list[list[dict[str, str]]], list[tuple[int, int]]]:
    """Восстановить смежные монотонные таймкоды разделов по их точным 1-based диапазонам реплик."""
    if len(sections_by_topic) != len(ranges_by_topic):
        raise ValueError("число тем и наборов cue_ranges должно совпадать")

    flat_entries: list[tuple[int, dict[str, Any], tuple[int, int]]] = []
    for topic_idx, (sections, ranges) in enumerate(
        zip(sections_by_topic, ranges_by_topic, strict=True)
    ):
        if len(sections) != len(ranges):
            raise ValueError(f"тема #{topic_idx}: число разделов и cue_ranges не совпадает")
        for sec, cue_range in zip(sections, ranges, strict=True):
            flat_entries.append((topic_idx, sec, cue_range))

    built_by_topic: list[list[dict[str, str]]] = [[] for _ in sections_by_topic]
    flat_ranges: list[tuple[int, int]] = []
    previous_end = 0.0

    for pos, (topic_idx, sec, (first_cue, last_cue)) in enumerate(flat_entries):
        covered = ordered_cues[first_cue - 1 : last_cue]
        start_s = covered[0].start_s
        covered_end_s = max(cue.end_s for cue in covered)
        if pos + 1 < len(flat_entries):
            next_first_cue = flat_entries[pos + 1][2][0]
            end_s = max(covered_end_s, ordered_cues[next_first_cue - 1].start_s)
        else:
            end_s = covered_end_s
        # Инвариант нарезки медиа и v2: конец строго позже начала после усечения до секунд
        # и концы строго возрастают.
        end_s = max(end_s, float(int(start_s) + 1), previous_end + 0.001)
        previous_end = end_s
        built_by_topic[topic_idx].append(
            {
                "title": str(sec["title"]).strip(),
                "start": format_srt_seconds(start_s),
                "end": format_srt_seconds(end_s),
            }
        )
        flat_ranges.append((first_cue, last_cue))

    return built_by_topic, flat_ranges


def infer_topic_cue_bounds(
    topics_data: Sequence[dict[str, Any]],
    ordered_cues: Sequence[TranscriptBlock],
) -> list[tuple[int, int]] | None:
    """Восстановить 1-based границы реплик [first_cue, last_cue] тем из topics_plan."""
    if not topics_data or not ordered_cues:
        return None
    n_cues = len(ordered_cues)
    n_topics = len(topics_data)
    if n_topics > n_cues:
        return None

    starts = [cue.start_s for cue in ordered_cues]

    def _global_boundary(seconds: float) -> int:
        k = bisect_left(starts, seconds)
        if k < n_cues and abs(starts[k] - seconds) <= 0.001:
            if k > 0 and abs(starts[k - 1] - seconds) < abs(starts[k] - seconds):
                return k - 1
            return k
        if k > 0 and abs(starts[k - 1] - seconds) <= 0.001:
            return k - 1
        if (
            k > 0
            and ordered_cues[k - 1].end_s > seconds
            and seconds - starts[k - 1] < ordered_cues[k - 1].end_s - seconds
        ):
            return k - 1
        return min(k, n_cues - 1)

    topic_firsts: list[int] = []
    for idx, topic in enumerate(topics_data):
        if idx == 0:
            topic_firsts.append(1)
            continue
        try:
            start_s = parse_srt_time(str(topic["start"]))
        except (KeyError, TypeError, ValueError):
            return None
        candidate = _global_boundary(start_s) + 1
        min_allowed = topic_firsts[-1] + 1
        max_allowed = n_cues - (n_topics - 1 - idx)
        if min_allowed > max_allowed:
            return None
        topic_firsts.append(min(max(candidate, min_allowed), max_allowed))

    bounds: list[tuple[int, int]] = []
    for idx, first_cue in enumerate(topic_firsts):
        last_cue = topic_firsts[idx + 1] - 1 if idx + 1 < n_topics else n_cues
        if first_cue > last_cue:
            return None
        bounds.append((first_cue, last_cue))
    return bounds


def snap_repaired_topic_sections_to_cues(
    repaired_sections: Sequence[dict[str, Any]],
    *,
    topic_first_cue: int,
    topic_last_cue: int,
    ordered_cues: Sequence[TranscriptBlock],
    fallback_title: str,
) -> tuple[list[dict[str, str]], list[tuple[int, int]]]:
    """Привязать разделы локально пересчитанной темы строго в пределах её реплик."""
    topic_cues = ordered_cues[topic_first_cue - 1 : topic_last_cue]
    if not topic_cues:
        raise ValueError(f"пустой диапазон реплик темы ({topic_first_cue}..{topic_last_cue})")

    if not repaired_sections:
        return (
            [{"title": fallback_title}],
            [(topic_first_cue, topic_last_cue)],
        )

    ordered = sorted(repaired_sections, key=lambda sec: parse_srt_time(str(sec["start"])))
    starts = [cue.start_s for cue in topic_cues]

    def _local_boundary(seconds: float) -> int:
        k = bisect_left(starts, seconds)
        if k < len(starts) and abs(starts[k] - seconds) <= 0.001:
            if k > 0 and abs(starts[k - 1] - seconds) < abs(starts[k] - seconds):
                return k - 1
            return k
        if k > 0 and abs(starts[k - 1] - seconds) <= 0.001:
            return k - 1
        if (
            k > 0
            and topic_cues[k - 1].end_s > seconds
            and seconds - starts[k - 1] < topic_cues[k - 1].end_s - seconds
        ):
            return k - 1
        return min(k, len(topic_cues))

    firsts: list[int] = []
    for sec in ordered:
        start_s = parse_srt_time(str(sec["start"]))
        idx = _local_boundary(start_s)
        if not firsts:
            firsts.append(0)
        elif (
            idx <= firsts[-1]
            and firsts[-1] + 1 < len(starts)
            and abs(starts[firsts[-1] + 1] - start_s) <= 0.001
        ):
            firsts.append(firsts[-1] + 1)
        else:
            firsts.append(max(idx, firsts[-1]))

    edges = [*firsts[1:], len(topic_cues)]
    kept_sections: list[dict[str, str]] = []
    kept_ranges: list[tuple[int, int]] = []
    for sec, local_first, local_edge in zip(ordered, firsts, edges, strict=True):
        if local_first >= local_edge:
            continue
        kept_sections.append({"title": str(sec["title"]).strip()})
        kept_ranges.append((topic_first_cue + local_first, topic_first_cue + local_edge - 1))

    if not kept_sections:
        return (
            [{"title": fallback_title}],
            [(topic_first_cue, topic_last_cue)],
        )
    return kept_sections, kept_ranges


def _validate_topic_sections(
    raw_sections: Any,
    *,
    topic_idx: int,
    topic_first_cue: int,
    topic_last_cue: int,
    ordered_cues: Sequence[TranscriptBlock],
    max_section_duration_s: float,
    seen_global_cues: set[int],
) -> tuple[list[dict[str, str]], list[tuple[int, int]]] | str:
    """Проверить разделы одной темы; вернуть (sections, ranges) либо код локального дефекта."""
    cue_count = len(ordered_cues)
    if not isinstance(raw_sections, list) or not raw_sections:
        return "empty_topic_sections"

    titles: list[str] = []
    start_cues: list[int] = []
    local_seen: set[int] = set()

    for sec in raw_sections:
        if not isinstance(sec, dict):
            return "schema_error"
        raw_title = sec.get("title")
        if not isinstance(raw_title, str) or not raw_title.strip():
            return "schema_error"
        title = raw_title.strip()
        if not _CYRILLIC_RE.search(title):
            return "non_russian_title"

        raw_cue = sec.get("start_cue")
        cue_id = _parse_cue_id(raw_cue)
        if cue_id is None:
            return "invalid_cue_id"
        if cue_id < 1 or cue_id > cue_count:
            return "unknown_cue_id"
        if cue_id in local_seen or cue_id in seen_global_cues:
            return "duplicate_cue_id"
        if start_cues and cue_id <= start_cues[-1]:
            return "non_monotonic_sequence"
        if cue_id < topic_first_cue or cue_id > topic_last_cue:
            return "out_of_topic_bounds"

        local_seen.add(cue_id)
        titles.append(title)
        start_cues.append(cue_id)

    if start_cues[0] != topic_first_cue:
        return "uncovered_first_cue" if topic_idx == 0 else "missing_topic_start"

    ranges: list[tuple[int, int]] = []
    for idx, sec_first in enumerate(start_cues):
        sec_last = start_cues[idx + 1] - 1 if idx + 1 < len(start_cues) else topic_last_cue
        if sec_first > sec_last:
            return "empty_section"
        covered = ordered_cues[sec_first - 1 : sec_last]
        # Неделимая длинная реплика (1 реплика в разделе) всегда сохраняется целиком.
        if len(covered) > 1:
            duration_s = max(cue.end_s for cue in covered) - covered[0].start_s
            if duration_s > max_section_duration_s:
                return "missing_boundary"
        ranges.append((sec_first, sec_last))

    sections = [{"title": title} for title in titles]
    return sections, ranges


def parse_and_validate_unified_plan(
    raw_plan: Any,
    ordered_cues: Sequence[TranscriptBlock],
    *,
    max_section_duration_s: float = DEFAULT_MAX_SECTION_DURATION_S,
) -> UnifiedPlanValidationResult:
    """Проверить ответ единого плана и восстановить границы/таймкоды по исходным репликам.

    - Фатальные дефекты всего плана поднимают `UnifiedPlanFatalError` (для одного
      перехода на двухэтапный путь).
    - Локальные дефекты отдельных тем записываются в `defective_topics`, а валидные
      темы сохраняются нетронутыми.
    """
    cue_count = len(ordered_cues)
    if cue_count == 0:
        raise UnifiedPlanFatalError("empty_transcript", "Транскрипт не содержит реплик")
    if not isinstance(raw_plan, list) or not raw_plan:
        raise UnifiedPlanFatalError(
            "schema_error", "Ответ unified_plan должен быть непустым JSON-массивом"
        )

    topic_titles: list[str] = []
    raw_anchors: list[int] = []
    for idx, item in enumerate(raw_plan):
        if not isinstance(item, dict):
            raise UnifiedPlanFatalError("schema_error", f"topic[{idx}] должен быть объектом JSON")
        raw_title = item.get("title")
        if not isinstance(raw_title, str) or not raw_title.strip():
            raise UnifiedPlanFatalError("schema_error", f"topic[{idx}] не содержит заголовка")
        title = raw_title.strip()
        if not _CYRILLIC_RE.search(title):
            raise UnifiedPlanFatalError(
                "non_russian_topic_title",
                f"topic[{idx}] имеет нерусский заголовок: {title!r}",
            )
        anchor = _topic_anchor_cue(item, cue_count)
        if anchor is None:
            raise UnifiedPlanFatalError(
                "invalid_topic_boundary",
                f"topic[{idx}] не содержит ни одного валидного start_cue в 1..{cue_count}",
            )
        if raw_anchors and anchor <= raw_anchors[-1]:
            raise UnifiedPlanFatalError(
                "non_monotonic_topics",
                f"topic[{idx}] нарушает порядок тем (start_cue={anchor} <= {raw_anchors[-1]})",
            )
        topic_titles.append(title)
        raw_anchors.append(anchor)

    topic_count = len(raw_plan)
    topic_cue_bounds: list[tuple[int, int]] = []
    for idx in range(topic_count):
        first_cue = 1 if idx == 0 else raw_anchors[idx]
        last_cue = raw_anchors[idx + 1] - 1 if idx + 1 < topic_count else cue_count
        if first_cue > last_cue:
            raise UnifiedPlanFatalError(
                "empty_topic", f"topic[{idx}] получил пустой диапазон реплик"
            )
        topic_cue_bounds.append((first_cue, last_cue))

    # Строим таймкоды самих тем по их точным диапазонам реплик.
    topics_data: list[dict[str, str]] = []
    prev_topic_end = 0.0
    for idx, (title, (first_cue, last_cue)) in enumerate(
        zip(topic_titles, topic_cue_bounds, strict=True)
    ):
        covered = ordered_cues[first_cue - 1 : last_cue]
        start_s = covered[0].start_s
        covered_end_s = max(cue.end_s for cue in covered)
        if idx + 1 < topic_count:
            next_first_cue = topic_cue_bounds[idx + 1][0]
            end_s = max(covered_end_s, ordered_cues[next_first_cue - 1].start_s)
        else:
            end_s = covered_end_s
        end_s = max(end_s, float(int(start_s) + 1), prev_topic_end + 0.001)
        prev_topic_end = end_s
        topics_data.append(
            {
                "title": title,
                "start": format_srt_seconds(start_s),
                "end": format_srt_seconds(end_s),
            }
        )

    valid_sections_raw: list[list[dict[str, str]] | None] = []
    valid_ranges: list[list[tuple[int, int]] | None] = []
    defective_topics: dict[int, str] = {}
    seen_global_cues: set[int] = set()

    for idx, item in enumerate(raw_plan):
        first_cue, last_cue = topic_cue_bounds[idx]
        checked = _validate_topic_sections(
            item.get("sections"),
            topic_idx=idx,
            topic_first_cue=first_cue,
            topic_last_cue=last_cue,
            ordered_cues=ordered_cues,
            max_section_duration_s=max_section_duration_s,
            seen_global_cues=seen_global_cues,
        )
        if isinstance(checked, str):
            defective_topics[idx] = checked
            valid_sections_raw.append(None)
            valid_ranges.append(None)
        else:
            secs, ranges = checked
            for sec_first, _ in ranges:
                seen_global_cues.add(sec_first)
            valid_sections_raw.append(secs)
            valid_ranges.append(ranges)

    if topic_count >= 2 and len(defective_topics) == topic_count:
        raise UnifiedPlanFatalError(
            "all_topics_defective",
            f"Все {topic_count} тем единого плана содержат дефекты: {defective_topics}",
        )

    if not defective_topics:
        all_secs = [secs for secs in valid_sections_raw if secs is not None]
        all_ranges = [rng for rng in valid_ranges if rng is not None]
        built_sections, flat_ranges = build_section_timeline_from_cue_ranges(
            all_secs, all_ranges, ordered_cues
        )
        return UnifiedPlanValidationResult(
            topics_data=topics_data,
            topics_sections=built_sections,
            topic_section_cue_ranges=all_ranges,
            topic_cue_bounds=topic_cue_bounds,
            cue_ranges=flat_ranges,
            defective_topics={},
        )

    # Для валидных тем сразу восстанавливаем таймкоды в рамках их границ,
    # чтобы их можно было сохранить как независимые чекпоинты до ремонта дефектных тем.
    partial_sections: list[list[dict[str, str]] | None] = []
    for idx in range(topic_count):
        secs = valid_sections_raw[idx]
        ranges = valid_ranges[idx]
        if secs is None or ranges is None:
            partial_sections.append(None)
            continue
        topic_end_next_cue = topic_cue_bounds[idx + 1][0] if idx + 1 < topic_count else None
        built_topic_secs: list[dict[str, str]] = []
        prev_end = 0.0
        for s_pos, (sec, (first_cue, last_cue)) in enumerate(zip(secs, ranges, strict=True)):
            covered = ordered_cues[first_cue - 1 : last_cue]
            start_s = covered[0].start_s
            covered_end_s = max(cue.end_s for cue in covered)
            if s_pos + 1 < len(ranges):
                end_s = max(covered_end_s, ordered_cues[ranges[s_pos + 1][0] - 1].start_s)
            elif topic_end_next_cue is not None:
                end_s = max(covered_end_s, ordered_cues[topic_end_next_cue - 1].start_s)
            else:
                end_s = covered_end_s
            end_s = max(end_s, float(int(start_s) + 1), prev_end + 0.001)
            prev_end = end_s
            built_topic_secs.append(
                {
                    "title": sec["title"],
                    "start": format_srt_seconds(start_s),
                    "end": format_srt_seconds(end_s),
                }
            )
        partial_sections.append(built_topic_secs)

    return UnifiedPlanValidationResult(
        topics_data=topics_data,
        topics_sections=partial_sections,
        topic_section_cue_ranges=valid_ranges,
        topic_cue_bounds=topic_cue_bounds,
        cue_ranges=None,
        defective_topics=defective_topics,
    )
