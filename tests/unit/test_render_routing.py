"""Unit-тесты локальной оценки сложности раздела, маршрутизации и проверки качества рендера."""

from __future__ import annotations

import pytest

from lecturelog.domain.checkpoints import validate_rendered_section_content
from lecturelog.domain.render_routing import (
    assess_section_complexity,
    detect_unclosed_markdown_blocks,
    evaluate_rendered_section_quality,
    extract_glossary_entries,
    extract_plain_speech_text,
    select_section_render_route,
)


def test_extract_plain_speech_strips_srt_indices_and_timestamps():
    raw_srt = (
        "1\n"
        "00:00:01,000 --> 00:00:05,500\n"
        "Сегодня мы спокойно обсудим историю развития библиотек.\n\n"
        "2\n"
        "00:00:05,500 --> 00:00:10,000\n"
        "Читатели приходили в зал и брали книги по карточкам.\n"
    )
    plain = extract_plain_speech_text(raw_srt)
    assert "00:00:01" not in plain
    assert "-->" not in plain
    assert "историю развития библиотек" in plain
    assert "брали книги по карточкам" in plain


def test_ordinary_russian_speech_classified_as_ordinary_even_from_raw_srt():
    raw_srt = (
        "1\n"
        "00:00:00,000 --> 00:00:06,000\n"
        "Сегодня поговорим про организацию учебного процесса на курсе.\n\n"
        "2\n"
        "00:00:06,000 --> 00:00:12,000\n"
        "Каждую неделю у нас будет лекция и практическое занятие в аудитории.\n"
    )
    assessment = assess_section_complexity(raw_srt, title="Организация курса")
    assert assessment.complexity == "ordinary"
    assert assessment.signals == ()
    assert assessment.route_reason == "ordinary_speech"


@pytest.mark.parametrize(
    ("speech", "slide_context", "expected_signal"),
    [
        (
            "Выведем формулу энергии E = mc^2 и оценим сложность алгоритма O(V * E).",
            "",
            "formulas",
        ),
        (
            "Кластер из 128 узлов держит 99.95% доступности при задержке 14.5 мс, "
            "буфере 4096 байт и пороге 2048 запросов в 2026 году.",
            "",
            "dense_numbers",
        ),
        (
            "Протокол HTTP/2 поверх TLS взаимодействует с gRPC, PostgreSQL, SIMD и LLVM "
            "через бинарный RPC-конвейер.",
            "",
            "dense_terms",
        ),
        (
            "В распределённых системах consensus protocol использует write-ahead log и "
            "leader election с heartbeat timeout для failover.",
            "",
            "mixed_languages",
        ),
        (
            "В своей работе Мониак и Диэкстра описали подход к планированию задач.",
            "## Написания имён и терминов из презентации\n\nENIAC, Dijkstra\n",
            "ambiguous_names",
        ),
        (
            "Когда система получает запрос [неясный фрагмент] и потом потом потом "
            "данные пропадают [неразборчиво] без ответа.",
            "",
            "damaged_asr",
        ),
    ],
)
def test_complexity_signals_detected_locally(speech, slide_context, expected_signal):
    assessment = assess_section_complexity(speech, slide_context=slide_context)
    assert assessment.complexity == "complex"
    assert expected_signal in assessment.signals


def test_select_route_respects_profiles_and_never_downgrades_complex_section():
    flash_models = ["google/gemini-3.6-flash", "google/gemini-3.8-flash"]
    lite_models = ["google/gemini-3.5-flash-lite"]
    ordinary_speech = "Сегодня спокойно обсудим план занятий и расписание консультаций."
    complex_speech = "Формула $E = mc^2$ и алгоритм со сложностью O(V * E)."

    # Control Flash: always Flash
    r_ctrl = select_section_render_route(
        profile="flash",
        fragment=ordinary_speech,
        flash_models=flash_models,
        lite_models=lite_models,
        flash_effort="medium",
        lite_effort="low",
    )
    assert r_ctrl.route == "flash_control"
    assert r_ctrl.models == tuple(flash_models)
    assert r_ctrl.effort == "medium"
    assert r_ctrl.uses_lite is False

    # Standalone Lite: always Lite with independent lite_effort
    r_lite = select_section_render_route(
        profile="lite",
        fragment=complex_speech,
        flash_models=flash_models,
        lite_models=lite_models,
        flash_effort="medium",
        lite_effort="low",
    )
    assert r_lite.route == "lite_standalone"
    assert r_lite.models == tuple(lite_models)
    assert r_lite.effort == "low"
    assert r_lite.uses_lite is True

    # Complexity routing: ordinary -> Lite, complex -> verified Flash (no downgrade!)
    r_ord = select_section_render_route(
        profile="complexity",
        fragment=ordinary_speech,
        flash_models=flash_models,
        lite_models=lite_models,
        flash_effort="medium",
        lite_effort="low",
    )
    assert r_ord.route == "lite_ordinary"
    assert r_ord.models == tuple(lite_models)
    assert r_ord.effort == "low"
    assert r_ord.uses_lite is True

    r_cmp = select_section_render_route(
        profile="complexity",
        fragment=complex_speech,
        flash_models=flash_models,
        lite_models=lite_models,
        flash_effort="medium",
        lite_effort="low",
    )
    assert r_cmp.route == "flash_complex"
    assert r_cmp.models == tuple(flash_models)
    assert r_cmp.effort == "medium"
    assert r_cmp.uses_lite is False
    assert "formulas" in r_cmp.complexity.signals


def test_quality_validation_accepts_complete_markdown():
    source = (
        "1\n00:00:00,000 --> 00:00:10,000\n"
        "Кластер из 5 узлов выдерживает потерю 2 узлов при задержке 150 мс.\n"
    )
    rendered = (
        "Кластер из 5 узлов выдерживает потерю 2 узлов, сохраняя кворум "
        "при сетевой задержке около 150 мс."
    )
    report = evaluate_rendered_section_quality(rendered, source_fragment=source)
    assert report.passed is True
    assert report.hard_defects == ()
    assert report.signals == ()
    assert report.needs_escalation is False


@pytest.mark.parametrize(
    ("bad_output", "expected_defect"),
    [
        ("   \n  ", "empty_output"),
        ("<!-- slide:1 -->\n<!-- slide:2 -->", "empty_output"),
        ("Пример кода:\n```python\ndef foo():\n    return 1", "unclosed_code_fence"),
        ("Формула:\n$$\nE = mc^2", "unclosed_math_block"),
        (
            "КРИТИЧЕСКИ ВАЖНО: НЕ СОКРАЩАЙ.\nВот оформленный конспект раздела:\nТекст.",
            "instruction_leak",
        ),
        (
            "1\n00:00:01,000 --> 00:00:05,000\nТекст с утёкшим SRT-таймкодом.",
            "instruction_leak",
        ),
    ],
)
def test_quality_validation_rejects_broken_or_leaked_markdown(bad_output, expected_defect):
    report = evaluate_rendered_section_quality(bad_output, source_fragment="Исходная речь.")
    assert report.passed is False
    assert expected_defect in report.hard_defects
    assert report.needs_escalation is True


def test_quality_validation_registers_missing_numbers_even_when_output_is_long():
    """Длина текста не считается доказательством полноты: пропавшие числа всё равно ловятся."""
    source = (
        "В эксперименте 2026 года кластер из 128 узлов показал задержку 14.5 мс "
        "при пропускной способности 4096 запросов и доступности 99.95%."
    )
    # Длинный, гладкий текст, но все ключевые числа исчезли!
    long_but_incomplete = (
        "В недавнем масштабном эксперименте распределённый кластер продемонстрировал "
        "высокую стабильность и предсказуемую задержку обработки запросов под нагрузкой. "
        "Система сохраняла высокую доступность и успешно справлялась с потоком входящих "
        "операций без заметной деградации производительности на всём интервале наблюдений."
    )
    report = evaluate_rendered_section_quality(long_but_incomplete, source_fragment=source)
    assert "missing_numbers" in report.signals
    assert report.needs_escalation is True


def test_quality_validation_registers_suspicious_compression():
    source = (
        "Лектор подробно разбирает устройство журнала предзаписи. "
        "Сначала транзакция записывает изменения в последовательный лог на диске. "
        "Затем выполняется сброс буфера операционной системы на энергонезависимый носитель. "
        "Только после подтверждения записи клиенту возвращается успешный ответ. "
        "Если происходит внезапное отключение питания, при перезапуске система читает журнал "
        "с последней контрольной точки и накатывает подтверждённые изменения, "
        "а незавершённые откатывает."
    )
    tiny_summary = "Журнал предзаписи восстанавливает данные после сбоя."
    report = evaluate_rendered_section_quality(tiny_summary, source_fragment=source)
    assert "suspicious_compression" in report.signals
    assert report.needs_escalation is True


def test_extract_glossary_entries_keeps_trailing_dot_terms_and_ignores_instructions():
    block_with_dots = (
        "\n## Написания имён и терминов из презентации\n\n"
        "Это справочник написаний, а не источник содержания.\n\n"
        "Acme Inc., Codd et al., OpenAI\n"
    )
    assert extract_glossary_entries(block_with_dots) == ["Acme Inc.", "Codd et al.", "OpenAI"]

    block_single_dot = "## Написания имён и терминов из презентации\n\nCodd et al.\n"
    assert extract_glossary_entries(block_single_dot) == ["Codd et al."]

    # Заголовок, «Справочник.», маркер инструкции или длинная инструкция с двоеточием -> []
    assert extract_glossary_entries("## Написания имён и терминов из презентации\n") == []
    assert extract_glossary_entries("## Написания\n\nСправочник.\n") == []
    assert (
        extract_glossary_entries("Это справочник написаний, а не источник содержания конспекта.")
        == []
    )
    assert (
        extract_glossary_entries(
            "Важно: используй эти термины только если лектор явно произносит их в речи раздела."
        )
        == []
    )


def test_unclosed_single_line_display_math_rejected_in_quality_and_checkpoints():
    broken = "Выводим соотношение энергии:\n$$ E = mc^2 + p^2"
    unclosed_code, unclosed_math = detect_unclosed_markdown_blocks(broken)
    assert unclosed_code is False
    assert unclosed_math is True

    report = evaluate_rendered_section_quality(broken, source_fragment="Энергия и импульс.")
    assert report.passed is False
    assert "unclosed_math_block" in report.hard_defects

    with pytest.raises(ValueError, match="незакрытый блок формул"):
        validate_rendered_section_content(broken)


@pytest.mark.parametrize(
    "valid_markdown",
    [
        "Однострочная формула: $$ E = mc^2 $$ — закон эквивалентности.",
        "Многострочная формула:\n$$\nE = mc^2\n$$\nПояснение.",
        "Блок кода с двойными долларами:\n```bash\necho $$\n```\nПосле блока.",
        "Инлайн-код с маркером `$$` не считается формулой.",
        r"Экранированные маркеры \$$ и \$\$ в обычном тексте.",
        "Стоимость составляет $5, а переменная $x$ положительна.",
    ],
)
def test_valid_markdown_with_math_and_dollars_passes_quality_and_checkpoints(valid_markdown):
    unclosed_code, unclosed_math = detect_unclosed_markdown_blocks(valid_markdown)
    assert unclosed_code is False
    assert unclosed_math is False

    report = evaluate_rendered_section_quality(valid_markdown, source_fragment="Текст раздела.")
    assert "unclosed_math_block" not in report.hard_defects
    assert "unclosed_code_fence" not in report.hard_defects
    assert validate_rendered_section_content(valid_markdown) == valid_markdown
