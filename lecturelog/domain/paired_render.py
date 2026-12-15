"""Чистый доменный модуль планирования и валидации парного оформления разделов (C3).

Не выполняет сетевых вызовов и не зависит от слоя infrastructure.
Гарантирует:
- группировку максимум двух соседних подходящих разделов одной темы с совместимым
  маршрутом и запасом контекста под полный ввод, вывод и рассуждение;
- одиночную обработку нечётного остатка, длинных, сложных и legacy-визуальных разделов;
- сохранение инварианта соседства и темы при частичном попадании в чекпоинты.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from lecturelog.domain.checkpoints import validate_rendered_section_content
from lecturelog.domain.render_routing import (
    RenderQualityReport,
    SectionRenderRoute,
    evaluate_rendered_section_quality,
    extract_glossary_entries,
    extract_plain_speech_text,
)

DEFAULT_PAIRED_MAX_INPUT_TOKENS = 16_000
DEFAULT_PAIRED_MAX_SECTION_INPUT_TOKENS = 6_000
DEFAULT_PAIRED_MAX_OUTPUT_TOKENS = 32_768
DEFAULT_PAIRED_MAX_TOTAL_TOKENS = 48_000
DEFAULT_PAIRED_PROMPT_OVERHEAD_TOKENS = 2_200
DEFAULT_PAIRED_OUTPUT_MULTIPLIER = 1.5
DEFAULT_PAIRED_OUTPUT_JSON_OVERHEAD_TOKENS = 256
DEFAULT_PAIRED_REASONING_RESERVE_LOW = 2_048
DEFAULT_PAIRED_REASONING_RESERVE_MEDIUM = 8_192
DEFAULT_PAIRED_REASONING_RESERVE_HIGH = 16_384


@dataclass(frozen=True)
class PairedRenderBudget:
    """Бюджет контекста для пары разделов с запасом на ввод, полный вывод и рассуждение."""

    max_input_tokens: int = DEFAULT_PAIRED_MAX_INPUT_TOKENS
    max_section_input_tokens: int = DEFAULT_PAIRED_MAX_SECTION_INPUT_TOKENS
    max_output_tokens: int = DEFAULT_PAIRED_MAX_OUTPUT_TOKENS
    max_total_tokens: int = DEFAULT_PAIRED_MAX_TOTAL_TOKENS
    prompt_overhead_tokens: int = DEFAULT_PAIRED_PROMPT_OVERHEAD_TOKENS
    output_multiplier: float = DEFAULT_PAIRED_OUTPUT_MULTIPLIER
    output_json_overhead_tokens: int = DEFAULT_PAIRED_OUTPUT_JSON_OVERHEAD_TOKENS
    reasoning_reserve_low: int = DEFAULT_PAIRED_REASONING_RESERVE_LOW
    reasoning_reserve_medium: int = DEFAULT_PAIRED_REASONING_RESERVE_MEDIUM
    reasoning_reserve_high: int = DEFAULT_PAIRED_REASONING_RESERVE_HIGH

    def reasoning_reserve_for_effort(self, effort: str) -> int:
        normalized = effort.strip().lower()
        if normalized in ("none", "minimal", "low"):
            return self.reasoning_reserve_low
        if normalized == "high":
            return self.reasoning_reserve_high
        return self.reasoning_reserve_medium


@dataclass(frozen=True)
class PairedSectionCandidate:
    """Метаданные одного некешированного раздела для планирования пар."""

    global_index: int
    topic_index: int
    section_index: int
    input_tokens: int
    speech_tokens: int
    route: SectionRenderRoute
    has_legacy_images: bool = False


@dataclass(frozen=True)
class PairedRenderUnit:
    """Единица оформления: либо пара из 2 соседних разделов, либо одиночный раздел."""

    items: tuple[PairedSectionCandidate, ...]
    standalone_reason: str | None = None

    @property
    def is_pair(self) -> bool:
        return len(self.items) == 2

    @property
    def global_indices(self) -> tuple[int, ...]:
        return tuple(item.global_index for item in self.items)

    @property
    def route(self) -> SectionRenderRoute:
        return self.items[0].route


def _standalone_reason_for_candidate(
    cand: PairedSectionCandidate,
    budget: PairedRenderBudget,
) -> str | None:
    if cand.has_legacy_images:
        return "legacy_images"
    if cand.route.complexity.complexity == "complex":
        return "complex_section"
    if cand.input_tokens > budget.max_section_input_tokens:
        return "long_section"
    return None


def _routes_compatible(a: SectionRenderRoute, b: SectionRenderRoute) -> bool:
    return (
        a.models == b.models
        and a.effort.strip().lower() == b.effort.strip().lower()
        and a.uses_lite == b.uses_lite
        and a.repair_models == b.repair_models
        and a.repair_effort.strip().lower() == b.repair_effort.strip().lower()
    )


def _pair_fits_budget(
    a: PairedSectionCandidate,
    b: PairedSectionCandidate,
    budget: PairedRenderBudget,
) -> bool:
    combined_input = budget.prompt_overhead_tokens + a.input_tokens + b.input_tokens
    if combined_input > budget.max_input_tokens:
        return False
    expected_output = (
        math.ceil((a.speech_tokens + b.speech_tokens) * budget.output_multiplier)
        + budget.output_json_overhead_tokens
    )
    reasoning_reserve = budget.reasoning_reserve_for_effort(a.route.effort)
    if expected_output + reasoning_reserve > budget.max_output_tokens:
        return False
    return (combined_input + expected_output + reasoning_reserve) <= budget.max_total_tokens


def plan_paired_render_units(
    candidates: Sequence[PairedSectionCandidate],
    *,
    enabled: bool,
    budget: PairedRenderBudget | None = None,
) -> list[PairedRenderUnit]:
    """Сгруппировать некешированные разделы в пары (максимум 2 соседних одной темы) или одиночки."""
    if not candidates:
        return []
    if not enabled:
        return [PairedRenderUnit(items=(c,), standalone_reason="disabled") for c in candidates]

    eff_budget = budget or PairedRenderBudget()
    units: list[PairedRenderUnit] = []
    idx = 0
    total = len(candidates)

    while idx < total:
        cur = candidates[idx]
        cur_block = _standalone_reason_for_candidate(cur, eff_budget)
        if cur_block is not None:
            units.append(PairedRenderUnit(items=(cur,), standalone_reason=cur_block))
            idx += 1
            continue

        if idx + 1 >= total:
            units.append(PairedRenderUnit(items=(cur,), standalone_reason="odd_remainder"))
            idx += 1
            continue

        nxt = candidates[idx + 1]
        if nxt.topic_index != cur.topic_index:
            units.append(PairedRenderUnit(items=(cur,), standalone_reason="topic_boundary"))
            idx += 1
            continue

        if nxt.section_index != cur.section_index + 1:
            units.append(PairedRenderUnit(items=(cur,), standalone_reason="non_adjacent"))
            idx += 1
            continue

        nxt_block = _standalone_reason_for_candidate(nxt, eff_budget)
        if nxt_block is not None:
            units.append(PairedRenderUnit(items=(cur,), standalone_reason=f"neighbor_{nxt_block}"))
            idx += 1
            continue

        if not _routes_compatible(cur.route, nxt.route):
            units.append(PairedRenderUnit(items=(cur,), standalone_reason="incompatible_route"))
            idx += 1
            continue

        if not _pair_fits_budget(cur, nxt, eff_budget):
            units.append(PairedRenderUnit(items=(cur,), standalone_reason="context_budget"))
            idx += 1
            continue

        units.append(PairedRenderUnit(items=(cur, nxt)))
        idx += 2

    return units


PAIRED_RENDER_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sections": {
            "type": "array",
            "minItems": 2,
            "maxItems": 2,
            "items": {
                "type": "object",
                "properties": {
                    "section_id": {"type": "string"},
                    "markdown": {"type": "string"},
                },
                "required": ["section_id", "markdown"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["sections"],
    "additionalProperties": False,
}

_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")
_CONTENT_WORD_RE = re.compile(r"[a-zа-я]{4,}")
_SWAP_STOPWORDS = frozenset(
    {
        "этом",
        "этой",
        "этих",
        "было",
        "были",
        "будет",
        "будут",
        "очень",
        "также",
        "через",
        "после",
        "перед",
        "между",
        "более",
        "менее",
        "когда",
        "чтобы",
        "таким",
        "образом",
        "может",
        "могут",
        "нужно",
        "можно",
        "раздел",
        "раздела",
        "разделе",
        "разделу",
        "лектор",
        "лекции",
        "тема",
        "темы",
        "теме",
        "пример",
        "примере",
        "примером",
        "первом",
        "втором",
        "первый",
        "второй",
        "далее",
        "затем",
        "здесь",
        "который",
        "которая",
        "которые",
        "которого",
        "которой",
        "которых",
        "this",
        "that",
        "with",
        "from",
        "have",
        "been",
        "were",
        "will",
        "into",
        "about",
        "section",
        "lecture",
        "first",
        "second",
    }
)


@dataclass(frozen=True)
class PairedSectionInput:
    """Изолированный вход одного раздела внутри парного запроса."""

    section_id: str
    title: str
    start: str
    end: str
    fragment: str
    slide_context: str = ""


@dataclass(frozen=True)
class PairedRenderValidationResult:
    """Итог строгой проверки ответа пары разделов."""

    status: Literal["both_valid", "partial_valid", "both_invalid"]
    valid_contents: dict[str, str] = field(default_factory=dict)
    failed_ids: tuple[str, ...] = ()
    pair_error: str | None = None
    section_errors: dict[str, tuple[str, ...]] = field(default_factory=dict)
    quality_reports: dict[str, RenderQualityReport] = field(default_factory=dict)


def build_paired_render_prompt(
    template: str,
    first: PairedSectionInput,
    second: PairedSectionInput,
    *,
    compact_transcript: bool = False,
) -> str:
    """Собрать парный промпт с изолированными ID, речью и справочниками для обоих разделов."""
    speech_label = "Фрагмент речи" if compact_transcript else "Фрагмент транскрипта (SRT)"

    def _format_block(idx: int, item: PairedSectionInput) -> str:
        header = (
            f"=== РАЗДЕЛ {idx} (section_id: {item.section_id}) ===\n"
            f"Заголовок: {item.title}\n"
            f"Интервал: [{item.start} - {item.end}]\n"
            f"### {speech_label} ({item.section_id}):\n"
            f"{item.fragment.strip()}"
        )
        if item.slide_context.strip():
            header = (
                f"{header}\n"
                f"### Локальный справочник написаний ТОЛЬКО для {item.section_id}:\n"
                f"{item.slide_context.strip()}"
            )
        return f"{header}\n=== КОНЕЦ РАЗДЕЛА {idx} ({item.section_id}) ==="

    rendered_template = template.format(
        first_id=first.section_id,
        second_id=second.section_id,
        first_title=first.title,
        second_title=second.title,
    )
    return (
        f"{rendered_template.rstrip()}\n\n{_format_block(1, first)}\n\n{_format_block(2, second)}\n"
    )


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.startswith("```")]
        text = "\n".join(lines).strip()
    return text


def _extract_glossary_terms(slide_context: str) -> list[str]:
    return extract_glossary_entries(slide_context)


def _is_short_glossary_acronym(term: str) -> bool:
    """Короткая уникальная аббревиатура (2–3 символа в верхнем регистре с буквой: KKT, SQL)."""
    if not (2 <= len(term) <= 3):
        return False
    if any(ch.isspace() for ch in term):
        return False
    has_alpha = any(ch.isalpha() for ch in term)
    return has_alpha and all(not ch.isalpha() or ch.isupper() for ch in term)


def _tokenize_words(text: str) -> list[str]:
    return [tok.lower() for tok in _WORD_RE.findall(text)]


def _content_stems(text: str) -> set[str]:
    normalized = text.lower().replace("ё", "е")
    return {tok[:4] for tok in _CONTENT_WORD_RE.findall(normalized) if tok not in _SWAP_STOPWORDS}


def _word_ngrams(words: Sequence[str], n: int) -> set[tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _contains_whole_term(text: str, term: str, *, case_sensitive: bool = False) -> bool:
    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", flags)
    return pattern.search(text) is not None


def _detect_cross_contamination(
    first: PairedSectionInput,
    second: PairedSectionInput,
    md_first: str,
    md_second: str,
) -> str | None:
    # 1. Утечка служебных section_id в текст конспекта.
    for sid in (first.section_id, second.section_id):
        if _contains_whole_term(md_first, sid) or _contains_whole_term(md_second, sid):
            return "section_id_leak"

    # 2. Утечка уникального термина локального справочника из соседнего раздела.
    plain_first = extract_plain_speech_text(first.fragment)
    plain_second = extract_plain_speech_text(second.fragment)
    terms_first = _extract_glossary_terms(first.slide_context)
    terms_second = _extract_glossary_terms(second.slide_context)
    terms_first_lower = {t.lower() for t in terms_first}
    terms_second_lower = {t.lower() for t in terms_second}

    for term in terms_second:
        is_short_acronym = _is_short_glossary_acronym(term)
        if (len(term) < 4 and not is_short_acronym) or term.lower() in terms_first_lower:
            continue
        if _contains_whole_term(plain_first, term) or _contains_whole_term(first.title, term):
            continue
        if _contains_whole_term(md_first, term, case_sensitive=is_short_acronym):
            return "glossary_cross_contamination"

    for term in terms_first:
        is_short_acronym = _is_short_glossary_acronym(term)
        if (len(term) < 4 and not is_short_acronym) or term.lower() in terms_second_lower:
            continue
        if _contains_whole_term(plain_second, term) or _contains_whole_term(second.title, term):
            continue
        if _contains_whole_term(md_second, term, case_sensitive=is_short_acronym):
            return "glossary_cross_contamination"

    # 3. Дублирование текста одного раздела в другом.
    words_md_first = _tokenize_words(md_first)
    words_md_second = _tokenize_words(md_second)
    words_src_first = _tokenize_words(plain_first)
    words_src_second = _tokenize_words(plain_second)

    if len(words_md_first) >= 8 and len(words_md_second) >= 8:
        if words_md_first == words_md_second and words_src_first != words_src_second:
            return "duplicate_section_content"
        ng_md_a = _word_ngrams(words_md_first, 4)
        ng_md_b = _word_ngrams(words_md_second, 4)
        if ng_md_a and ng_md_b:
            md_overlap = len(ng_md_a & ng_md_b) / min(len(ng_md_a), len(ng_md_b))
            ng_src_a = _word_ngrams(words_src_first, 4)
            ng_src_b = _word_ngrams(words_src_second, 4)
            src_overlap = (
                len(ng_src_a & ng_src_b) / min(len(ng_src_a), len(ng_src_b))
                if ng_src_a and ng_src_b
                else 0.0
            )
            if md_overlap >= 0.65 and src_overlap < 0.3:
                return "duplicate_section_content"

    # 4. Утечка дословной 5-словной фразы из речи соседнего раздела.
    src_ng_a = _word_ngrams(words_src_first, 5)
    src_ng_b = _word_ngrams(words_src_second, 5)
    exclusive_src_b = src_ng_b - src_ng_a
    exclusive_src_a = src_ng_a - src_ng_b
    md_ng_a = _word_ngrams(words_md_first, 5)
    md_ng_b = _word_ngrams(words_md_second, 5)
    if (exclusive_src_b & md_ng_a) or (exclusive_src_a & md_ng_b):
        return "speech_cross_contamination"

    # 5. Перефразированный обмен темами между двумя разделами пары.
    stems_src_a = _content_stems(f"{first.title} {plain_first}")
    stems_src_b = _content_stems(f"{second.title} {plain_second}")
    excl_a = stems_src_a - stems_src_b
    excl_b = stems_src_b - stems_src_a
    if len(excl_a) >= 3 and len(excl_b) >= 3:
        stems_md_a = _content_stems(md_first)
        stems_md_b = _content_stems(md_second)
        a_own = len(stems_md_a & excl_a)
        a_cross = len(stems_md_a & excl_b)
        b_own = len(stems_md_b & excl_b)
        b_cross = len(stems_md_b & excl_a)
        if (
            a_cross >= 2
            and b_cross >= 2
            and a_cross > a_own
            and b_cross > b_own
            and (a_cross + b_cross) >= (a_own + b_own) + 3
        ):
            return "swapped_section_content"

    return None


def validate_paired_render_response(
    raw_text: str,
    first: PairedSectionInput,
    second: PairedSectionInput,
    *,
    uses_lite: bool,
    validate_checkpoint_content: bool = True,
) -> PairedRenderValidationResult:
    """Строго проверить ответ пары: схема, уникальные ID, порядок, кросс-контаминация, качество."""
    expected_ids = (first.section_id, second.section_id)
    if not isinstance(raw_text, str) or not raw_text.strip():
        return PairedRenderValidationResult(
            status="both_invalid",
            failed_ids=expected_ids,
            pair_error="empty_output",
        )

    try:
        parsed = json.loads(_strip_json_fences(raw_text))
    except (json.JSONDecodeError, ValueError):
        return PairedRenderValidationResult(
            status="both_invalid",
            failed_ids=expected_ids,
            pair_error="invalid_json",
        )

    if isinstance(parsed, dict):
        items = parsed.get("sections")
    elif isinstance(parsed, list):
        items = parsed
    else:
        items = None

    if not isinstance(items, list) or len(items) != 2:
        return PairedRenderValidationResult(
            status="both_invalid",
            failed_ids=expected_ids,
            pair_error="schema_error",
        )

    parsed_ids: list[str] = []
    parsed_markdowns: list[str] = []
    for entry in items:
        if not isinstance(entry, dict):
            return PairedRenderValidationResult(
                status="both_invalid",
                failed_ids=expected_ids,
                pair_error="schema_error",
            )
        sid = entry.get("section_id")
        md = entry.get("markdown")
        if not isinstance(sid, str) or not sid.strip() or not isinstance(md, str):
            return PairedRenderValidationResult(
                status="both_invalid",
                failed_ids=expected_ids,
                pair_error="schema_error",
            )
        parsed_ids.append(sid.strip())
        parsed_markdowns.append(md)

    if len(set(parsed_ids)) != 2:
        return PairedRenderValidationResult(
            status="both_invalid",
            failed_ids=expected_ids,
            pair_error="duplicate_section_id",
        )

    if set(parsed_ids) != set(expected_ids):
        return PairedRenderValidationResult(
            status="both_invalid",
            failed_ids=expected_ids,
            pair_error="unexpected_section_id",
        )

    if tuple(parsed_ids) != expected_ids:
        return PairedRenderValidationResult(
            status="both_invalid",
            failed_ids=expected_ids,
            pair_error="order_mismatch",
        )

    contamination = _detect_cross_contamination(
        first, second, parsed_markdowns[0], parsed_markdowns[1]
    )
    if contamination is not None:
        return PairedRenderValidationResult(
            status="both_invalid",
            failed_ids=expected_ids,
            pair_error=contamination,
        )

    valid_contents: dict[str, str] = {}
    failed_list: list[str] = []
    section_errors: dict[str, tuple[str, ...]] = {}
    quality_reports: dict[str, RenderQualityReport] = {}

    for sec_input, raw_md in zip((first, second), parsed_markdowns, strict=True):
        report = evaluate_rendered_section_quality(raw_md, source_fragment=sec_input.fragment)
        quality_reports[sec_input.section_id] = report
        errors: list[str] = list(report.hard_defects)
        if uses_lite and report.needs_escalation:
            errors.extend(report.signals)
        cleaned = report.cleaned_content
        if not errors and validate_checkpoint_content:
            try:
                cleaned = validate_rendered_section_content(raw_md)
            except ValueError:
                errors.append("incomplete_section")
        if errors:
            failed_list.append(sec_input.section_id)
            section_errors[sec_input.section_id] = tuple(dict.fromkeys(errors))
        else:
            valid_contents[sec_input.section_id] = cleaned

    if len(valid_contents) == 2:
        return PairedRenderValidationResult(
            status="both_valid",
            valid_contents=valid_contents,
            failed_ids=(),
            quality_reports=quality_reports,
        )
    if len(valid_contents) == 1:
        return PairedRenderValidationResult(
            status="partial_valid",
            valid_contents=valid_contents,
            failed_ids=tuple(failed_list),
            section_errors=section_errors,
            quality_reports=quality_reports,
        )
    return PairedRenderValidationResult(
        status="both_invalid",
        valid_contents={},
        failed_ids=expected_ids,
        pair_error="both_sections_defective",
        section_errors=section_errors,
        quality_reports=quality_reports,
    )
