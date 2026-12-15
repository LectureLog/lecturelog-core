"""Unit-тесты планирования пар и валидации ответа для парного оформления разделов (тикет 21)."""

from __future__ import annotations

import pytest

from lecturelog.domain.paired_render import (
    PairedRenderBudget,
    PairedSectionCandidate,
    plan_paired_render_units,
)
from lecturelog.domain.render_routing import (
    SectionComplexityAssessment,
    SectionRenderRoute,
)


def _route(
    *,
    models: tuple[str, ...] = ("google/gemini-3.6-flash",),
    effort: str = "medium",
    uses_lite: bool = False,
    complexity: str = "ordinary",
    repair_models: tuple[str, ...] = (),
    repair_effort: str = "medium",
) -> SectionRenderRoute:
    return SectionRenderRoute(
        route=(
            "lite_ordinary"
            if uses_lite
            else ("flash_complex" if complexity == "complex" else "flash_control")
        ),
        models=models,
        effort=effort,
        uses_lite=uses_lite,
        complexity=SectionComplexityAssessment(
            complexity="complex" if complexity == "complex" else "ordinary",
            signals=("formulas",) if complexity == "complex" else (),
            route_reason="complex_section" if complexity == "complex" else "ordinary_speech",
        ),
        repair_models=repair_models,
        repair_effort=repair_effort,
    )


def _cand(
    global_index: int,
    *,
    topic_index: int = 0,
    section_index: int | None = None,
    input_tokens: int = 400,
    speech_tokens: int = 300,
    route: SectionRenderRoute | None = None,
    has_legacy_images: bool = False,
) -> PairedSectionCandidate:
    return PairedSectionCandidate(
        global_index=global_index,
        topic_index=topic_index,
        section_index=global_index if section_index is None else section_index,
        input_tokens=input_tokens,
        speech_tokens=speech_tokens,
        route=route or _route(),
        has_legacy_images=has_legacy_images,
    )


def test_plan_disabled_returns_all_singletons() -> None:
    cands = [_cand(i) for i in range(4)]
    units = plan_paired_render_units(cands, enabled=False)
    assert [u.global_indices for u in units] == [(0,), (1,), (2,), (3,)]
    assert all(not u.is_pair for u in units)


@pytest.mark.parametrize(("count", "expected_pairs"), [(12, 6), (18, 9)])
def test_plan_even_eligible_sections_groups_into_exact_half(
    count: int, expected_pairs: int
) -> None:
    cands = [_cand(i, topic_index=0, section_index=i) for i in range(count)]
    units = plan_paired_render_units(cands, enabled=True)
    assert len(units) == expected_pairs
    assert all(u.is_pair for u in units)
    assert [u.global_indices for u in units] == [(i, i + 1) for i in range(0, count, 2)]


def test_plan_odd_remainder_goes_standalone() -> None:
    cands = [_cand(i, topic_index=0, section_index=i) for i in range(5)]
    units = plan_paired_render_units(cands, enabled=True)
    assert [u.global_indices for u in units] == [(0, 1), (2, 3), (4,)]
    assert [u.is_pair for u in units] == [True, True, False]


def test_plan_never_crosses_topic_boundary() -> None:
    cands = [
        _cand(0, topic_index=0, section_index=0),
        _cand(1, topic_index=0, section_index=1),
        _cand(2, topic_index=0, section_index=2),
        _cand(3, topic_index=1, section_index=0),
        _cand(4, topic_index=1, section_index=1),
    ]
    units = plan_paired_render_units(cands, enabled=True)
    assert [u.global_indices for u in units] == [(0, 1), (2,), (3, 4)]


def test_plan_incompatible_route_splits_pair_without_blocking_next_pair() -> None:
    lite_route = _route(
        models=("google/gemini-3.5-flash-lite",),
        effort="low",
        uses_lite=True,
        repair_models=("google/gemini-3.6-flash",),
    )
    flash_route = _route(models=("google/gemini-3.6-flash",), effort="medium")
    cands = [
        _cand(0, route=flash_route),
        _cand(1, route=lite_route),
        _cand(2, route=lite_route),
    ]
    units = plan_paired_render_units(cands, enabled=True)
    assert [u.global_indices for u in units] == [(0,), (1, 2)]


def test_plan_complex_section_goes_standalone() -> None:
    cands = [
        _cand(0),
        _cand(1, route=_route(complexity="complex")),
        _cand(2),
        _cand(3),
    ]
    units = plan_paired_render_units(cands, enabled=True)
    assert [u.global_indices for u in units] == [(0,), (1,), (2, 3)]


def test_plan_long_section_and_budget_overflow_go_standalone() -> None:
    budget = PairedRenderBudget(
        max_input_tokens=2000,
        max_section_input_tokens=900,
        max_output_tokens=4000,
        max_total_tokens=6000,
        prompt_overhead_tokens=500,
        reasoning_reserve_low=500,
        reasoning_reserve_medium=1000,
        reasoning_reserve_high=2000,
    )
    cands = [
        _cand(0, input_tokens=950, speech_tokens=500),  # exceeds max_section_input_tokens
        _cand(1, input_tokens=800, speech_tokens=500),  # 500 + 800 + 800 = 2100 > 2000
        _cand(
            2, input_tokens=800, speech_tokens=500
        ),  # 500 + 800 + 600 = 1900 <= 2000 -> pairs with 3
        _cand(3, input_tokens=600, speech_tokens=400),
    ]
    units = plan_paired_render_units(cands, enabled=True, budget=budget)
    assert [u.global_indices for u in units] == [(0,), (1,), (2, 3)]


def test_plan_reasoning_and_output_headroom_prevents_oversized_pair() -> None:
    budget = PairedRenderBudget(
        max_input_tokens=16_000,
        max_section_input_tokens=6_000,
        max_output_tokens=3_000,
        max_total_tokens=20_000,
        prompt_overhead_tokens=400,
        reasoning_reserve_medium=2_000,
    )
    # speech_tokens 500 + 500 = 1000 * 1.5 = 1500 + 256 overhead + 2000 reasoning = 3756 > 3000
    cands = [
        _cand(0, input_tokens=600, speech_tokens=500),
        _cand(1, input_tokens=600, speech_tokens=500),
    ]
    units = plan_paired_render_units(cands, enabled=True, budget=budget)
    assert [u.global_indices for u in units] == [(0,), (1,)]


def test_plan_legacy_images_section_goes_standalone() -> None:
    cands = [
        _cand(0, has_legacy_images=True),
        _cand(1, has_legacy_images=False),
        _cand(2, has_legacy_images=False),
    ]
    units = plan_paired_render_units(cands, enabled=True)
    assert [u.global_indices for u in units] == [(0,), (1, 2)]


def test_plan_partial_cache_respects_adjacency() -> None:
    # Раздел 1 закеширован и пропущен до группировки -> 0 и 2 не соседние, 2 и 3 соседние.
    cands = [
        _cand(0, topic_index=0, section_index=0),
        _cand(2, topic_index=0, section_index=2),
        _cand(3, topic_index=0, section_index=3),
    ]
    units = plan_paired_render_units(cands, enabled=True)
    assert [u.global_indices for u in units] == [(0,), (2, 3)]

    # Раздел 0 закеширован -> 1 и 2 соседние, 3 остаётся одиночным.
    cands_cached_first = [
        _cand(1, topic_index=0, section_index=1),
        _cand(2, topic_index=0, section_index=2),
        _cand(3, topic_index=0, section_index=3),
    ]
    units_first = plan_paired_render_units(cands_cached_first, enabled=True)
    assert [u.global_indices for u in units_first] == [(1, 2), (3,)]


def test_validate_paired_response_both_valid_and_prompt_separates_glossaries() -> None:
    import json

    from lecturelog.domain.paired_render import (
        PairedSectionInput,
        build_paired_render_prompt,
        validate_paired_render_response,
    )

    sec_a = PairedSectionInput(
        section_id="sec_0",
        title="Модель памяти",
        start="00:00:00",
        end="00:03:00",
        fragment="1\n00:00:00,000 --> 00:00:10,000\nМы разбираем иерархию кэшей процессора.\n",
        slide_context="\n## Написания имён и терминов из презентации\n\nСправочник.\n\nCacheLine\n",
    )
    sec_b = PairedSectionInput(
        section_id="sec_1",
        title="Виртуальная память",
        start="00:03:00",
        end="00:06:00",
        fragment="2\n00:03:00,000 --> 00:03:10,000\nТаблица страниц переводит виртуальный адрес.\n",
        slide_context="\n## Написания имён и терминов из презентации\n\nСправочник.\n\nPageTable\n",
    )
    prompt = build_paired_render_prompt("BASE TEMPLATE", sec_a, sec_b)
    assert "sec_0" in prompt and "sec_1" in prompt
    assert prompt.index("CacheLine") < prompt.index("sec_1")
    assert prompt.index("sec_1") < prompt.index("PageTable")

    raw = json.dumps(
        {
            "sections": [
                {
                    "section_id": "sec_0",
                    "markdown": "Мы разбираем иерархию кэшей процессора и работу **CacheLine**.",
                },
                {
                    "section_id": "sec_1",
                    "markdown": (
                        "Таблица страниц **PageTable** переводит виртуальный адрес.\n\n"
                        "> [!tangent]- Отступление от темы\n"
                        "> Лектор напомнил про дедлайн лабораторной."
                    ),
                },
            ]
        },
        ensure_ascii=False,
    )
    res = validate_paired_render_response(raw, sec_a, sec_b, uses_lite=False)
    assert res.status == "both_valid"
    assert res.valid_contents == {
        "sec_0": "Мы разбираем иерархию кэшей процессора и работу **CacheLine**.",
        "sec_1": (
            "Таблица страниц **PageTable** переводит виртуальный адрес.\n\n"
            "> [!tangent]- Отступление от темы\n"
            "> Лектор напомнил про дедлайн лабораторной."
        ),
    }
    assert res.failed_ids == ()
    assert res.pair_error is None


@pytest.mark.parametrize(
    ("raw_payload", "expected_error"),
    [
        ("{truncated json", "invalid_json"),
        ('{"sections": [{"section_id": "sec_0", "markdown": "Только один"}]}', "schema_error"),
        (
            '{"sections": ['
            '{"section_id": "sec_0", "markdown": "Текст А."}, '
            '{"section_id": "sec_0", "markdown": "Текст Б."}'
            "]}",
            "duplicate_section_id",
        ),
        (
            '{"sections": ['
            '{"section_id": "sec_1", "markdown": "Текст Б."}, '
            '{"section_id": "sec_0", "markdown": "Текст А."}'
            "]}",
            "order_mismatch",
        ),
        (
            '{"sections": ['
            '{"section_id": "sec_0", "markdown": "Текст А."}, '
            '{"section_id": "sec_99", "markdown": "Текст Б."}'
            "]}",
            "unexpected_section_id",
        ),
    ],
)
def test_validate_paired_response_rejects_ambiguous_or_corrupt_mapping(
    raw_payload: str, expected_error: str
) -> None:
    from lecturelog.domain.paired_render import (
        PairedSectionInput,
        validate_paired_render_response,
    )

    sec_a = PairedSectionInput(
        section_id="sec_0",
        title="Раздел А",
        start="00:00:00",
        end="00:02:00",
        fragment="Речь раздела А про алгоритмы сортировки.",
    )
    sec_b = PairedSectionInput(
        section_id="sec_1",
        title="Раздел Б",
        start="00:02:00",
        end="00:04:00",
        fragment="Речь раздела Б про хеш-таблицы.",
    )
    res = validate_paired_render_response(raw_payload, sec_a, sec_b, uses_lite=False)
    assert res.status == "both_invalid"
    assert res.valid_contents == {}
    assert res.failed_ids == ("sec_0", "sec_1")
    assert res.pair_error == expected_error


def test_validate_paired_response_rejects_glossary_and_speech_cross_contamination() -> None:
    import json

    from lecturelog.domain.paired_render import (
        PairedSectionInput,
        validate_paired_render_response,
    )

    sec_a = PairedSectionInput(
        section_id="sec_0",
        title="Сетевые протоколы",
        start="00:00:00",
        end="00:02:00",
        fragment="Лектор подробно объясняет маршрутизацию пакетов в локальной сети.",
        slide_context="\n## Написания имён и терминов из презентации\n\nСправочник.\n\nOpenFlow\n",
    )
    sec_b = PairedSectionInput(
        section_id="sec_1",
        title="Базы данных",
        start="00:02:00",
        end="00:04:00",
        fragment="Журнал предзаписи обеспечивает атомарность транзакций при внезапном сбое диска.",
        slide_context=(
            "\n## Написания имён и терминов из презентации\n\nСправочник.\n\nPostgresWAL\n"
        ),
    )

    # Утечка термина справочника раздела Б (PostgresWAL) в раздел А
    glossary_leak_raw = json.dumps(
        {
            "sections": [
                {
                    "section_id": "sec_0",
                    "markdown": "Маршрутизация пакетов использует **OpenFlow** и PostgresWAL.",
                },
                {
                    "section_id": "sec_1",
                    "markdown": "Журнал предзаписи PostgresWAL обеспечивает атомарность.",
                },
            ]
        },
        ensure_ascii=False,
    )
    res_glossary = validate_paired_render_response(glossary_leak_raw, sec_a, sec_b, uses_lite=False)
    assert res_glossary.status == "both_invalid"
    assert res_glossary.pair_error == "glossary_cross_contamination"

    # Утечка дословной фразы речи раздела Б в раздел А
    speech_leak_raw = json.dumps(
        {
            "sections": [
                {
                    "section_id": "sec_0",
                    "markdown": (
                        "Маршрутизация пакетов в локальной сети. "
                        "Журнал предзаписи обеспечивает атомарность транзакций "
                        "при внезапном сбое диска."
                    ),
                },
                {
                    "section_id": "sec_1",
                    "markdown": "Транзакции сохраняются надёжно.",
                },
            ]
        },
        ensure_ascii=False,
    )
    res_speech = validate_paired_render_response(speech_leak_raw, sec_a, sec_b, uses_lite=False)
    assert res_speech.status == "both_invalid"
    assert res_speech.pair_error == "speech_cross_contamination"


def test_validate_paired_response_isolates_single_section_defect() -> None:
    import json

    from lecturelog.domain.paired_render import (
        PairedSectionInput,
        validate_paired_render_response,
    )

    sec_a = PairedSectionInput(
        section_id="sec_0",
        title="Раздел А",
        start="00:00:00",
        end="00:02:00",
        fragment="Лектор объясняет принципы композиции функций.",
    )
    sec_b = PairedSectionInput(
        section_id="sec_1",
        title="Раздел Б",
        start="00:02:00",
        end="00:04:00",
        fragment="Лектор разбирает пример кода сортировки.",
    )
    # Раздел А полностью валиден, у раздела Б незакрытый блок кода
    raw = json.dumps(
        {
            "sections": [
                {
                    "section_id": "sec_0",
                    "markdown": "Лектор подробно объясняет принципы **композиции функций**.",
                },
                {
                    "section_id": "sec_1",
                    "markdown": (
                        "Пример кода:\n```python\ndef sort_items(xs):\n    return sorted(xs)"
                    ),
                },
            ]
        },
        ensure_ascii=False,
    )
    res = validate_paired_render_response(raw, sec_a, sec_b, uses_lite=False)
    assert res.status == "partial_valid"
    assert list(res.valid_contents.keys()) == ["sec_0"]
    assert res.failed_ids == ("sec_1",)
    assert res.section_errors["sec_1"] == ("unclosed_code_fence",)


@pytest.mark.asyncio
async def test_paired_render_both_invalid_lite_escalates_to_flash_and_records_telemetry(tmp_path):
    from pathlib import Path

    from lecturelog.domain.slides import TranscriptRepresentationInfo
    from lecturelog.infrastructure.llm.telemetry import bind_task_telemetry
    from lecturelog.infrastructure.srt import parse_ordered_cues
    from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer

    srt = (
        "1\n00:00:00,000 --> 00:00:30,000\n"
        "В первом разделе разберём базовые определения архитектуры и модульности.\n\n"
        "2\n00:00:30,000 --> 00:01:00,000\n"
        "Во втором разделе рассмотрим границы слоёв и контракты взаимодействия.\n"
    )
    ordered_cues = parse_ordered_cues(srt)
    calls: list[dict] = []

    class _FakePairedLlm:
        _max_tokens = 65536
        _max_attempts_required = 3

        async def call(self, *, prompt, models, effort=None, response_schema_name=None, **kwargs):
            calls.append(
                {
                    "models": list(models),
                    "effort": effort,
                    "response_schema_name": response_schema_name,
                }
            )
            if response_schema_name == "paired_section_render":
                # Обе секции дефектны (пустой контент) -> both_invalid на Lite.
                return (
                    '{"sections": [{"section_id": "sec_0", "content_markdown": "   "}, '
                    '{"section_id": "sec_1", "content_markdown": "   "}]}'
                )
            return (
                "### Конспект раздела\n\n"
                "- Подробно разобраны ключевые определения, границы слоёв и контракты "
                "взаимодействия компонентов в лекции.\n"
            )

    prompts_dir = Path(__file__).resolve().parents[2] / "prompts"
    structurizer = GeminiStructurizer(
        gemini_client=_FakePairedLlm(),
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=prompts_dir,
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        render_lite_models=["google/gemini-3.5-flash-lite"],
        render_profile="lite",
        paired_render=True,
    )
    render_file = structurizer._resolve_prompt_filename("section_v1.md", "section_compact_v1.md")
    section_prompt_template = structurizer._read_prompt(render_file)
    representation = TranscriptRepresentationInfo(
        version="raw_srt_v1",
        compact_enabled=False,
        fingerprint="fp-test",
        cue_count=len(ordered_cues),
        prompt_versions={},
        source_srt_sha256="srt-sha",
    )

    class _CollectingSink:
        def __init__(self) -> None:
            self.events: list = []

        def record(self, event) -> None:
            self.events.append(event)

    sink = _CollectingSink()
    with bind_task_telemetry(task_id="t-paired-both-invalid", sink=sink):
        rendered = await structurizer.render_planned_sections(
            topics_sections=[
                [
                    {"title": "Раздел 1", "start": "00:00:00,000", "end": "00:00:30,000"},
                    {"title": "Раздел 2", "start": "00:00:30,000", "end": "00:01:00,000"},
                ]
            ],
            srt_content=srt,
            ordered_cues=ordered_cues,
            representation=representation,
            section_prompt_template=section_prompt_template,
        )

    assert len(rendered) == 2
    assert len(calls) == 3
    # Первый вызов — парный на Lite; оба восстановительных одиночных — на Flash!
    assert calls[0]["response_schema_name"] == "paired_section_render"
    assert calls[0]["models"] == ["google/gemini-3.5-flash-lite"]
    assert calls[1]["response_schema_name"] is None
    assert calls[1]["models"] == ["google/gemini-3.6-flash"]
    assert calls[2]["response_schema_name"] is None
    assert calls[2]["models"] == ["google/gemini-3.6-flash"]

    route_events = [e for e in sink.events if e.event_type == "render_route_selected"]
    assert len(route_events) == 2
    quality_events = [e for e in sink.events if e.event_type == "render_quality_signal"]
    assert len(quality_events) >= 2
    assert all(e.outcome == "escalated_to_flash" for e in quality_events)


@pytest.mark.parametrize("acronym", ["KKT", "SQL", "ANF", "AST", "CFG", "SSA"])
def test_validate_paired_response_catches_short_glossary_acronym_leak(acronym: str) -> None:
    import json

    from lecturelog.domain.paired_render import (
        PairedSectionInput,
        validate_paired_render_response,
    )

    sec_a = PairedSectionInput(
        section_id="sec_0",
        title="Архитектура компиляторов",
        start="00:00:00",
        end="00:02:00",
        fragment="Лектор описывает лексический анализ исходного кода программы.",
        slide_context="\n## Написания имён и терминов из презентации\n\nСправочник.\n\nLexer\n",
    )
    sec_b = PairedSectionInput(
        section_id="sec_1",
        title="Оптимизация и проверка",
        start="00:02:00",
        end="00:04:00",
        fragment=f"Разбирается специальный метод {acronym} для анализа ограничений.",
        slide_context=(
            f"\n## Написания имён и терминов из презентации\n\nСправочник.\n\n{acronym}\n"
        ),
    )
    raw = json.dumps(
        {
            "sections": [
                {
                    "section_id": "sec_0",
                    "markdown": f"Лексический анализ строит токены и затем применяет {acronym}.",
                },
                {
                    "section_id": "sec_1",
                    "markdown": f"Метод {acronym} проверяет необходимые условия оптимальности.",
                },
            ]
        },
        ensure_ascii=False,
    )
    res = validate_paired_render_response(raw, sec_a, sec_b, uses_lite=False)
    assert res.status == "both_invalid"
    assert res.pair_error == "glossary_cross_contamination"


def test_validate_paired_response_short_acronym_no_false_positive_on_lowercase_or_own_speech() -> (
    None
):
    import json

    from lecturelog.domain.paired_render import (
        PairedSectionInput,
        validate_paired_render_response,
    )

    # Строчное слово 'sql'/'in' в тексте раздела А не должно срабатывать на 'SQL'/'IN'
    sec_a = PairedSectionInput(
        section_id="sec_0",
        title="Веб-сервисы",
        start="00:00:00",
        end="00:02:00",
        fragment="Лектор объясняет запросы и работу контроллера в приложении.",
        slide_context="\n## Написания имён и терминов из презентации\n\nСправочник.\n\nFastAPI\n",
    )
    sec_b = PairedSectionInput(
        section_id="sec_1",
        title="Реляционные базы",
        start="00:02:00",
        end="00:04:00",
        fragment="Запросы к реляционной базе пишутся на языке SQL.",
        slide_context="\n## Написания имён и терминов из презентации\n\nСправочник.\n\nSQL, IN\n",
    )
    raw_lowercase = json.dumps(
        {
            "sections": [
                {
                    "section_id": "sec_0",
                    "markdown": "Контроллер FastAPI принимает запросы in memory и пишет sql-лог.",
                },
                {
                    "section_id": "sec_1",
                    "markdown": "Запросы к таблицам выполняются на языке SQL.",
                },
            ]
        },
        ensure_ascii=False,
    )
    res_lower = validate_paired_render_response(raw_lowercase, sec_a, sec_b, uses_lite=False)
    assert res_lower.status == "both_valid"

    # Если аббревиатура упомянута в собственной речи раздела А, это не утечка
    sec_a_with_sql = PairedSectionInput(
        section_id="sec_0",
        title="Веб-сервисы",
        start="00:00:00",
        end="00:02:00",
        fragment="Контроллер FastAPI обращается к базе данных через SQL запросы.",
        slide_context="\n## Написания имён и терминов из презентации\n\nСправочник.\n\nFastAPI\n",
    )
    raw_own_speech = json.dumps(
        {
            "sections": [
                {
                    "section_id": "sec_0",
                    "markdown": "Контроллер FastAPI выполняет SQL запросы к базе.",
                },
                {
                    "section_id": "sec_1",
                    "markdown": "Реляционная модель опирается на язык SQL.",
                },
            ]
        },
        ensure_ascii=False,
    )
    res_own = validate_paired_render_response(
        raw_own_speech, sec_a_with_sql, sec_b, uses_lite=False
    )
    assert res_own.status == "both_valid"


def test_validate_paired_response_glossary_entries_ending_with_dot_are_extracted() -> None:
    import json

    from lecturelog.domain.paired_render import (
        PairedSectionInput,
        validate_paired_render_response,
    )

    sec_a = PairedSectionInput(
        section_id="sec_0",
        title="Сетевые сокеты",
        start="00:00:00",
        end="00:02:00",
        fragment="Лектор описывает работу неблокирующих сокетов и цикла событий.",
        slide_context=(
            "\n## Написания имён и терминов из презентации\n\nСправочник.\n\nNginx, Acme Inc.\n"
        ),
    )
    sec_b = PairedSectionInput(
        section_id="sec_1",
        title="Реляционная алгебра",
        start="00:02:00",
        end="00:04:00",
        fragment="Нормальные формы были предложены в классической статье Кодда.",
        slide_context=(
            "\n## Написания имён и терминов из презентации\n\nСправочник.\n\nCodd et al.\n"
        ),
    )
    # Утечка 'Codd et al.' (с точкой на конце строки справочника!) в раздел А должна ловиться
    raw_leak = json.dumps(
        {
            "sections": [
                {
                    "section_id": "sec_0",
                    "markdown": "Неблокирующие сокеты Nginx описаны у Codd et al.",
                },
                {
                    "section_id": "sec_1",
                    "markdown": "Нормальные формы введены в работе Codd et al.",
                },
            ]
        },
        ensure_ascii=False,
    )
    res_leak = validate_paired_render_response(raw_leak, sec_a, sec_b, uses_lite=False)
    assert res_leak.status == "both_invalid"
    assert res_leak.pair_error == "glossary_cross_contamination"


def test_validate_paired_response_catches_paraphrased_swap_and_allows_related_siblings() -> None:
    import json

    from lecturelog.domain.paired_render import (
        PairedSectionInput,
        validate_paired_render_response,
    )

    sec_a = PairedSectionInput(
        section_id="sec_0",
        title="Балансировка красно-чёрных деревьев",
        start="00:00:00",
        end="00:02:00",
        fragment=(
            "Красно-чёрные деревья поддерживают логарифмическую высоту с помощью "
            "перекрашивания вершин и поворотов поддеревьев при вставке узлов."
        ),
    )
    sec_b = PairedSectionInput(
        section_id="sec_1",
        title="Криптографические хеш-функции и подписи",
        start="00:02:00",
        end="00:04:00",
        fragment=(
            "Электронные подписи опираются на стойкость хеширования к коллизиям, "
            "приватные ключи и проверку сертификатов удостоверяющим центром."
        ),
    )
    # Перефразированный обмен темами (без дословных 5-грамм)
    swapped_raw = json.dumps(
        {
            "sections": [
                {
                    "section_id": "sec_0",
                    "markdown": (
                        "Криптографические подписи используют приватные ключи, стойкость к "
                        "коллизиям при хешировании и валидацию сертификатов."
                    ),
                },
                {
                    "section_id": "sec_1",
                    "markdown": (
                        "При вставке узлов красно-чёрное дерево сохраняет баланс за счёт "
                        "поворотов поддеревьев и перекрашивания вершин."
                    ),
                },
            ]
        },
        ensure_ascii=False,
    )
    res_swapped = validate_paired_render_response(swapped_raw, sec_a, sec_b, uses_lite=False)
    assert res_swapped.status == "both_invalid"
    assert res_swapped.pair_error == "swapped_section_content"

    # Смежные родственные разделы одной темы НЕ должны давать ложное срабатывание
    rel_a = PairedSectionInput(
        section_id="sec_0",
        title="Механизм транзакций и уровни изоляции",
        start="00:00:00",
        end="00:02:00",
        fragment=(
            "Транзакции обеспечивают атомарность и изоляцию. "
            "Уровень изоляции предотвращает грязное чтение данных."
        ),
    )
    rel_b = PairedSectionInput(
        section_id="sec_1",
        title="Блокировки и журнал предзаписи транзакций",
        start="00:02:00",
        end="00:04:00",
        fragment=(
            "Для изоляции транзакций применяются блокировки строк и журнал предзаписи, "
            "который фиксирует изменения на диске."
        ),
    )
    related_ok = json.dumps(
        {
            "sections": [
                {
                    "section_id": "sec_0",
                    "markdown": (
                        "Транзакции гарантируют атомарность; уровни изоляции защищают "
                        "от грязного чтения и аномалий."
                    ),
                },
                {
                    "section_id": "sec_1",
                    "markdown": (
                        "Изоляция транзакций реализуется через блокировки строк, а журнал "
                        "предзаписи фиксирует изменения на диске."
                    ),
                },
            ]
        },
        ensure_ascii=False,
    )
    res_related = validate_paired_render_response(related_ok, rel_a, rel_b, uses_lite=False)
    assert res_related.status == "both_valid"
