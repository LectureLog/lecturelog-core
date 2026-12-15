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
