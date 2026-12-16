"""Локальная оценка сложности раздела, выбор маршрута и проверка качества рендера (C1).

Модуль не делает сетевых вызовов и не порождает дополнительной генерации LLM.
Сигналы сложности и дефекты качества используют низкокардинальный словарь токенов,
безопасный для диагностики и телеметрии (без текста лекции и секретов).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

RenderProfile = Literal["flash", "lite", "complexity"]
SectionComplexity = Literal["ordinary", "complex"]
RenderRouteKind = Literal[
    "flash_control",
    "lite_standalone",
    "lite_ordinary",
    "flash_complex",
]

_SRT_INDEX_RE = re.compile(r"^\s*\d+\s*$")
_SRT_TIMESTAMP_LINE_RE = re.compile(
    r"^\s*\d{1,2}:\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,.]\d{3}.*$"
)
_COMPACT_TIME_MARKER_RE = re.compile(r"\[(?:\d+\s+)?(?:\d{1,2}:)?\d{2}:\d{2}\]")
_SLIDE_MARKER_RE = re.compile(r"<!--\s*slide:\d+\s*-->")

# Сигналы формул и математических выражений
_FORMULA_PATTERNS = (
    re.compile(r"\$\$"),
    re.compile(r"\$[^$\n]{1,120}\$"),
    re.compile(
        r"\\(?:frac|sum|int|prod|sqrt|alpha|beta|gamma|delta|lambda|theta|sigma|omega|leq|geq|neq|approx|infty)\b"
    ),
    re.compile(r"\bO\s*\([^()\n]{1,40}\)"),
    re.compile(r"\b[A-Za-z]\s*\([A-Za-z0-9,\s+\-*/]+\)\s*="),
    re.compile(r"\b[A-Za-zА-Яа-я]\s*=\s*[A-Za-z0-9\\(][A-Za-z0-9\s^_*/+\-()]{1,40}"),
    re.compile(r"[∑∫√≈≠≤≥∞±×÷∂∇αβγδεζηθλμνπρστφχψω]"),
    re.compile(r"\b[A-Za-z0-9]+\s*\^\s*(?:\{[^{}]+\}|[A-Za-z0-9]+)"),
)

# Числа (исключая одиночные тривиальные 0/1 при проверке пропавших чисел)
_NUMBER_UNIT_SUFFIX_RE = re.compile(r"(?:%|ms|мс|kb|кб|mb|мб|gb|гб|hz|гц)$", re.IGNORECASE)
_NUMBER_TOKEN_RE = re.compile(
    r"(?<!\w)\d+(?:[.,]\d+)?(?:%|ms|мс|kb|кб|mb|мб|gb|гб|hz|гц)?(?!\w)",
    re.IGNORECASE,
)
_SIGNIFICANT_NUMBER_RE = re.compile(
    r"(?<!\w)(?:\d+[.,]\d+|\d{2,}|[2-9]\d*)(?:%|ms|мс|kb|кб|mb|мб|gb|гб|hz|гц)?(?!\w)",
    re.IGNORECASE,
)

# Термины, аббревиатуры и идентификаторы
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?:[0-9/+-][A-Za-z0-9]*)?\b")
_IDENT_RE = re.compile(r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[a-zA-Z]+_[a-zA-Z0-9_]+)\b")
_TECH_PUNCT_RE = re.compile(r"(?:->|=>|::|!=|<=|>=|\[\]|\{\})")

# Слова по алфавитам
_CYRILLIC_WORD_RE = re.compile(r"\b[А-Яа-яЁё]{2,}\b")
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")
_ALL_WORDS_RE = re.compile(r"\b[A-Za-zА-Яа-яЁё0-9]{1,}\b")

# Повреждённый ASR
_ASR_MARKER_PATTERNS = (
    re.compile(
        r"\[(?:неясн\w*|неразборчив\w*|inaudible|unintelligible|music|шум)[^\]]*\]",
        re.IGNORECASE,
    ),
    re.compile(r"\ufffd"),
    re.compile(r"\b([А-Яа-яЁёA-Za-z]{3,})(?:\s+\1){2,}\b", re.IGNORECASE),
)

# Служебные инструкции и утечки промпта
_INSTRUCTION_LEAK_PATTERNS = (
    re.compile(r"ты\s*[—–-]\s*ассистент\s+для\s+создания\s+конспект", re.IGNORECASE),
    re.compile(r"критически\s+важно\s*:\s*не\s+сокращай", re.IGNORECASE),
    re.compile(r"это\s+справочник\s+написаний\s*,\s*а\s+не\s+источник\s+содержания", re.IGNORECASE),
    re.compile(r"написания\s+имён\s+и\s+терминов\s+из\s+презентации", re.IGNORECASE),
    re.compile(
        r"(?:каждая\s+строка\s+начинается\s+с|закрывается\s+callout|конец\s+отступления)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:вот\s+оформленный\s+конспект|ниже\s+представлен\s+конспект|"
        r"конечно,\s*вот\s+конспект|here\s+is\s+the\s+formatted|as\s+an\s+ai\b)",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(r"\d{1,2}:\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,.]\d{3}"),
)

_TRAILING_UNCLOSED_LINK_RE = re.compile(r"\[[^\]]+\]\([^)\n]*$")


def extract_plain_speech_text(fragment: str) -> str:
    """Извлечь чистую речь из SRT или компактного фрагмента без таймкодов и номеров реплик."""
    lines: list[str] = []
    for raw_line in fragment.splitlines():
        if _SRT_TIMESTAMP_LINE_RE.match(raw_line):
            continue
        if _SRT_INDEX_RE.match(raw_line):
            continue
        cleaned = _COMPACT_TIME_MARKER_RE.sub(" ", raw_line).strip()
        if cleaned:
            lines.append(cleaned)
    return " ".join(lines)


_GLOSSARY_INSTRUCTION_MARKERS = (
    "справочник написаний",
    "написания имён и терминов",
    "ниже — имена",
    "транскрипт получен распознаванием",
    "не добавляй в конспект",
)


def extract_glossary_entries(slide_context: str) -> list[str]:
    """Извлечь имена и термины из локального справочника написаний раздела."""
    if not slide_context.strip():
        return []
    non_empty = [line.strip() for line in slide_context.splitlines() if line.strip()]
    if not non_empty:
        return []
    # Последняя строка _slide_context_block содержит список терминов через запятую.
    candidates_line = non_empty[-1]
    if candidates_line.startswith("#"):
        return []
    lowered = candidates_line.lower()
    if lowered == "справочник." or any(
        marker in lowered for marker in _GLOSSARY_INSTRUCTION_MARKERS
    ):
        return []
    # Полное пояснительное предложение с двоеточием и точкой в конце — инструкция, не термины.
    if (
        ":" in candidates_line
        and candidates_line.endswith(".")
        and len(candidates_line.split()) >= 8
    ):
        return []
    return [item.strip() for item in candidates_line.split(",") if item.strip()]


_extract_glossary_entries = extract_glossary_entries


def _count_unescaped_display_math_delimiters(line: str) -> int:
    """Подсчитать число неэкранированных маркеров `$$` вне инлайн-кода в одной строке."""
    count = 0
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "`":
            run = 1
            while i + run < n and line[i + run] == "`":
                run += 1
            # Ищем закрывающую последовательность ровно той же длины.
            j = i + run
            closed_at: int | None = None
            while j < n:
                if line[j] == "`":
                    end_run = 1
                    while j + end_run < n and line[j + end_run] == "`":
                        end_run += 1
                    if end_run == run:
                        closed_at = j + end_run
                        break
                    j += end_run
                else:
                    j += 1
            if closed_at is not None:
                i = closed_at
            else:
                i += run
            continue
        if ch == "$" and i + 1 < n and line[i + 1] == "$":
            count += 1
            i += 2
            continue
        i += 1
    return count


def detect_unclosed_markdown_blocks(cleaned: str) -> tuple[bool, bool]:
    """Проверить незакрытые fenced-блоки кода и блоки формул `$$` (многострочные и однострочные)."""
    fence_char: str | None = None
    fence_len = 0
    in_display_math = False
    for raw_line in cleaned.splitlines():
        stripped = raw_line.lstrip()
        if fence_char is None:
            if stripped.startswith("```") or stripped.startswith("~~~"):
                ch = stripped[0]
                run_len = len(stripped) - len(stripped.lstrip(ch))
                fence_char = ch
                fence_len = run_len
                continue
            if _count_unescaped_display_math_delimiters(raw_line) % 2 == 1:
                in_display_math = not in_display_math
        else:
            if (
                stripped.startswith(fence_char * fence_len)
                and stripped.strip(fence_char).strip() == ""
            ):
                fence_char = None
                fence_len = 0
    return fence_char is not None, in_display_math


@dataclass(frozen=True)
class SectionComplexityAssessment:
    """Результат локальной оценки сложности раздела без обращения к LLM."""

    complexity: SectionComplexity
    signals: tuple[str, ...]
    route_reason: str
    metrics: dict[str, int | float] = field(default_factory=dict)


def assess_section_complexity(
    fragment: str,
    *,
    title: str = "",
    slide_context: str = "",
) -> SectionComplexityAssessment:
    """Локально оценить сложность раздела по речи и локальному справочнику."""
    plain = extract_plain_speech_text(fragment)
    combined = f"{title} {plain}".strip() if title else plain
    words = _ALL_WORDS_RE.findall(plain)
    word_count = len(words)

    signals: list[str] = []

    # 1. Формулы
    formula_hits = sum(1 for pat in _FORMULA_PATTERNS if pat.search(combined))
    if formula_hits >= 1:
        signals.append("formulas")

    # 2. Плотность чисел
    number_tokens = _NUMBER_TOKEN_RE.findall(plain)
    distinct_numbers = len(set(number_tokens))
    number_ratio = (len(number_tokens) / word_count) if word_count > 0 else 0.0
    if distinct_numbers >= 5 or (distinct_numbers >= 3 and number_ratio >= 0.08):
        signals.append("dense_numbers")

    # 3. Плотность терминов / аббревиатур / идентификаторов
    acronyms = _ACRONYM_RE.findall(plain)
    identifiers = _IDENT_RE.findall(plain)
    tech_punct = _TECH_PUNCT_RE.findall(plain)
    term_hits = len(set(acronyms)) + len(set(identifiers)) + len(tech_punct)
    if term_hits >= 4 or (term_hits >= 3 and word_count <= 80):
        signals.append("dense_terms")

    # 4. Смешение языков (кириллица + латиница в одном разделе)
    cyr_words = _CYRILLIC_WORD_RE.findall(plain)
    lat_words = _LATIN_WORD_RE.findall(plain)
    distinct_lat = len({w.lower() for w in lat_words})
    if cyr_words and distinct_lat >= 4:
        minority_ratio = len(lat_words) / max(len(cyr_words) + len(lat_words), 1)
        if minority_ratio >= 0.08 or distinct_lat >= 6:
            signals.append("mixed_languages")

    # 5. Неоднозначные имена (расхождение локального справочника со звучащей речью)
    glossary_entries = _extract_glossary_entries(slide_context)
    plain_lower = plain.lower()
    missing_glossary_names = [
        entry for entry in glossary_entries if entry.lower() not in plain_lower
    ]
    if missing_glossary_names:
        signals.append("ambiguous_names")

    # 6. Повреждённый ASR
    asr_hits = sum(len(pat.findall(plain)) for pat in _ASR_MARKER_PATTERNS)
    ellipsis_hits = plain.count("...")
    if asr_hits >= 1 or ellipsis_hits >= 3:
        signals.append("damaged_asr")

    ordered_signals = tuple(dict.fromkeys(signals))
    is_complex = bool(ordered_signals)
    return SectionComplexityAssessment(
        complexity="complex" if is_complex else "ordinary",
        signals=ordered_signals,
        route_reason="complex_section" if is_complex else "ordinary_speech",
        metrics={
            "word_count": word_count,
            "formula_hits": formula_hits,
            "distinct_numbers": distinct_numbers,
            "term_hits": term_hits,
            "cyrillic_words": len(cyr_words),
            "latin_words": len(lat_words),
            "missing_glossary_names": len(missing_glossary_names),
            "asr_hits": asr_hits,
        },
    )


@dataclass(frozen=True)
class SectionRenderRoute:
    """Выбранный маршрут оформления одного раздела."""

    route: RenderRouteKind
    models: tuple[str, ...]
    effort: str
    uses_lite: bool
    complexity: SectionComplexityAssessment
    repair_models: tuple[str, ...]
    repair_effort: str


def select_section_render_route(
    *,
    profile: RenderProfile,
    fragment: str,
    flash_models: Sequence[str],
    lite_models: Sequence[str],
    flash_effort: str,
    lite_effort: str,
    title: str = "",
    slide_context: str = "",
) -> SectionRenderRoute:
    """Выбрать маршрут оформления раздела по профилю и локальной оценке сложности.

    Для сложного раздела в режиме `complexity` автоматическое понижение до Lite
    запрещено — раздел всегда идёт на проверенный `flash_models`.
    """
    flash_tuple = tuple(flash_models)
    lite_tuple = tuple(lite_models)
    assessment = assess_section_complexity(
        fragment,
        title=title,
        slide_context=slide_context,
    )

    if profile == "flash":
        return SectionRenderRoute(
            route="flash_control",
            models=flash_tuple,
            effort=flash_effort,
            uses_lite=False,
            complexity=assessment,
            repair_models=(),
            repair_effort=flash_effort,
        )

    if profile == "lite":
        return SectionRenderRoute(
            route="lite_standalone",
            models=lite_tuple,
            effort=lite_effort,
            uses_lite=True,
            complexity=assessment,
            repair_models=flash_tuple,
            repair_effort=flash_effort,
        )

    if profile != "complexity":
        raise ValueError(f"Unsupported render_profile: {profile!r}")
    if assessment.complexity == "complex":
        return SectionRenderRoute(
            route="flash_complex",
            models=flash_tuple,
            effort=flash_effort,
            uses_lite=False,
            complexity=assessment,
            repair_models=(),
            repair_effort=flash_effort,
        )

    return SectionRenderRoute(
        route="lite_ordinary",
        models=lite_tuple,
        effort=lite_effort,
        uses_lite=True,
        complexity=assessment,
        repair_models=flash_tuple,
        repair_effort=flash_effort,
    )


@dataclass(frozen=True)
class RenderQualityReport:
    """Результат проверки качества оформленного раздела.

    - `hard_defects`: структурные дефекты и утечки инструкций (нельзя отдавать пользователю).
    - `signals`: сигналы возможной потери полноты (исчезнувшие числа, подозрительное сокращение).
    - `needs_escalation`: True, если ответ Lite неудовлетворителен и требует точечного
      исправления на Flash.
    Длина текста сама по себе никогда не считается доказательством полноты.
    """

    passed: bool
    cleaned_content: str
    hard_defects: tuple[str, ...]
    signals: tuple[str, ...]
    needs_escalation: bool
    missing_number_count: int = 0
    compression_ratio: float | None = None


def _normalize_number(token: str) -> str:
    return _NUMBER_UNIT_SUFFIX_RE.sub("", token.lower()).replace(",", ".")


def evaluate_rendered_section_quality(
    content: object,
    *,
    source_fragment: str = "",
) -> RenderQualityReport:
    """Проверить завершённый Markdown, утечки инструкций и сигналы потери полноты."""
    if not isinstance(content, str):
        return RenderQualityReport(
            passed=False,
            cleaned_content="",
            hard_defects=("empty_output",),
            signals=(),
            needs_escalation=True,
        )

    cleaned = content.strip()
    hard_defects: list[str] = []
    signals: list[str] = []

    if not cleaned or not _SLIDE_MARKER_RE.sub("", cleaned).strip():
        hard_defects.append("empty_output")
        return RenderQualityReport(
            passed=False,
            cleaned_content=cleaned,
            hard_defects=tuple(hard_defects),
            signals=(),
            needs_escalation=True,
        )

    # Проверка незакрытых блоков кода и формул
    unclosed_code_fence, unclosed_math_block = detect_unclosed_markdown_blocks(cleaned)
    if unclosed_code_fence:
        hard_defects.append("unclosed_code_fence")
    if unclosed_math_block:
        hard_defects.append("unclosed_math_block")
    if _TRAILING_UNCLOSED_LINK_RE.search(cleaned):
        hard_defects.append("incomplete_markdown")

    # Проверка утечек служебных инструкций и сырых SRT-таймкодов
    if any(pat.search(cleaned) for pat in _INSTRUCTION_LEAK_PATTERNS):
        hard_defects.append("instruction_leak")

    # Сигналы полноты относительно исходной речи (длина не доказывает полноту!)
    missing_number_count = 0
    compression_ratio: float | None = None
    plain_source = extract_plain_speech_text(source_fragment) if source_fragment else ""

    if plain_source:
        source_nums = {
            _normalize_number(m)
            for m in _SIGNIFICANT_NUMBER_RE.findall(plain_source)
            if _normalize_number(m) not in {"0", "1"}
        }
        if source_nums:
            rendered_nums = {_normalize_number(m) for m in _NUMBER_TOKEN_RE.findall(cleaned)}
            missing = [num for num in source_nums if num not in rendered_nums]
            missing_number_count = len(missing)
            if (len(source_nums) >= 2 and missing_number_count / len(source_nums) >= 0.5) or (
                len(source_nums) == 1
                and missing_number_count == 1
                and len(next(iter(source_nums))) >= 3
            ):
                signals.append("missing_numbers")

        rendered_plain_len = len(_SLIDE_MARKER_RE.sub("", cleaned).strip())
        source_len = len(plain_source)
        if source_len >= 280:
            compression_ratio = round(rendered_plain_len / source_len, 3)
            if compression_ratio < 0.28:
                signals.append("suspicious_compression")

    hard_tuple = tuple(dict.fromkeys(hard_defects))
    sig_tuple = tuple(dict.fromkeys(signals))
    passed = not hard_tuple
    needs_escalation = bool(hard_tuple or sig_tuple)

    return RenderQualityReport(
        passed=passed,
        cleaned_content=cleaned,
        hard_defects=hard_tuple,
        signals=sig_tuple,
        needs_escalation=needs_escalation,
        missing_number_count=missing_number_count,
        compression_ratio=compression_ratio,
    )
