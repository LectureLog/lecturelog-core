"""Unit-тесты для тикета 18: валидация subsplit, телеметрия дефектов/сравнения,
фактическая модель ответа и reject-события семантической проверки колоды."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import openai
import pytest

from lecturelog.domain.slides import (
    SectionRef,
    SlideCandidate,
    SlideCatalogEntry,
    TranscriptBlock,
)
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    build_openrouter_http_client,
    compare_auxiliary_operation_runs,
    llm_operation,
    record_skipped_operation,
)
from lecturelog.infrastructure.slides.alignment.service import DocumentAlignmentService
from lecturelog.infrastructure.structurize.gemini_structurizer import (
    GeminiStructurizer,
    SubsplitDefectError,
    validate_subsplit_sections,
)


def _sample_cues() -> list[TranscriptBlock]:
    return [
        TranscriptBlock(1, 0.0, 20.0, "Введение в бинарные деревья поиска."),
        TranscriptBlock(2, 20.0, 40.0, "Операции вставки и удаления узлов."),
        TranscriptBlock(3, 40.0, 60.0, "Балансировка АВЛ-деревьев."),
    ]


class TestValidateSubsplitSections:
    def test_valid_russian_sections_pass(self) -> None:
        sections = validate_subsplit_sections(
            [
                {
                    "title": "Бинарные деревья поиска",
                    "start": "00:00:00,000",
                    "end": "00:00:30,000",
                },
                {"title": "Балансировка АВЛ", "start": "00:00:30,000", "end": "00:01:00,000"},
            ],
            topic_start="00:00:00,000",
            topic_end="00:01:00,000",
            ordered_cues=_sample_cues(),
        )
        assert len(sections) == 2
        assert sections[0]["title"] == "Бинарные деревья поиска"
        assert sections[1]["title"] == "Балансировка АВЛ"

    def test_non_russian_title_rejected(self) -> None:
        with pytest.raises(SubsplitDefectError) as exc_info:
            validate_subsplit_sections(
                [{"title": "Binary Search Trees", "start": "00:00:00,000", "end": "00:01:00,000"}],
                topic_start="00:00:00,000",
                topic_end="00:01:00,000",
                ordered_cues=_sample_cues(),
            )
        assert exc_info.value.reason == "non_russian_title"

    def test_non_monotonic_sequence_rejected(self) -> None:
        with pytest.raises(SubsplitDefectError) as exc_info:
            validate_subsplit_sections(
                [
                    {"title": "Вторая часть", "start": "00:00:30,000", "end": "00:01:00,000"},
                    {"title": "Первая часть", "start": "00:00:10,000", "end": "00:00:30,000"},
                ],
                topic_start="00:00:00,000",
                topic_end="00:01:00,000",
                ordered_cues=_sample_cues(),
            )
        assert exc_info.value.reason == "non_monotonic_sequence"

    @pytest.mark.parametrize(
        "bad_sections",
        [
            [{"title": "Пустой интервал", "start": "00:00:30,000", "end": "00:00:20,000"}],
            [{"title": "Плохой формат", "start": "not-a-time", "end": "00:01:00,000"}],
            [{"title": "Выход за границы", "start": "00:00:00,000", "end": "00:05:00,000"}],
        ],
    )
    def test_invalid_boundaries_rejected(self, bad_sections: list[dict[str, str]]) -> None:
        with pytest.raises(SubsplitDefectError) as exc_info:
            validate_subsplit_sections(
                bad_sections,
                topic_start="00:00:00,000",
                topic_end="00:01:00,000",
                ordered_cues=_sample_cues(),
            )
        assert exc_info.value.reason == "invalid_boundaries"

    def test_incomplete_coverage_rejected(self) -> None:
        with pytest.raises(SubsplitDefectError) as exc_info:
            validate_subsplit_sections(
                [{"title": "Только начало", "start": "00:00:00,000", "end": "00:00:10,000"}],
                topic_start="00:00:00,000",
                topic_end="00:01:00,000",
                ordered_cues=_sample_cues(),
            )
        assert exc_info.value.reason == "incomplete_coverage"

    def test_empty_or_invalid_schema_rejected(self) -> None:
        with pytest.raises(SubsplitDefectError) as exc_info:
            validate_subsplit_sections(
                [],
                topic_start="00:00:00,000",
                topic_end="00:01:00,000",
            )
        assert exc_info.value.reason == "schema_error"


class TestAuxiliaryTelemetryComparison:
    def test_rejected_reasons_effort_and_comparison_helper(self) -> None:
        registry = RouterTelemetryRegistry()

        with (
            bind_task_telemetry("task-flash", registry),
            llm_operation(stage="subsplit", work_unit="topic:0") as op,
        ):
            op.set_request_metadata(prompt_chars=500, prompt_bytes=900, effort="medium")
            op.begin_attempt(1, "google/gemini-3.6-flash")
            op.record_http_attempt(
                model="google/gemini-3.6-flash",
                http_status=200,
                outcome="ok",
                duration_ms=120.0,
            )
            op.record_response_with_usage(
                model="google/gemini-3.6-flash",
                prompt_tokens=300,
                output_tokens=80,
            )
            op.accept()

        with bind_task_telemetry("task-lite", registry):
            with llm_operation(stage="subsplit", work_unit="topic:0") as op:
                op.set_request_metadata(prompt_chars=500, prompt_bytes=900, effort="low")
                op.begin_attempt(1, "google/gemini-3.5-flash-lite")
                op.record_http_attempt(
                    model="google/gemini-3.5-flash-lite",
                    http_status=200,
                    outcome="ok",
                    duration_ms=90.0,
                )
                op.record_response_with_usage(
                    model="google/gemini-3.5-flash-lite",
                    prompt_tokens=220,
                    output_tokens=60,
                )
                op.reject("non_russian_title")
            record_skipped_operation(
                stage="subsplit", work_unit="topic:1", reason="llm_unavailable"
            )

        base_summary = registry.summary_for("task-flash")
        cand_summary = registry.summary_for("task-lite")
        assert base_summary.rejected_reasons == ()
        assert cand_summary.rejected_reasons == (("topic:0", "non_russian_title"),)

        accepted_ev = [
            e for e in registry.events_for("task-flash") if e.event_type == "result_accepted"
        ]
        rejected_ev = [
            e for e in registry.events_for("task-lite") if e.event_type == "result_rejected"
        ]
        assert accepted_ev and accepted_ev[0].effort == "medium"
        assert rejected_ev and rejected_ev[0].effort == "low"

        comp = compare_auxiliary_operation_runs(base_summary, cand_summary, stage="subsplit")
        assert comp.stage == "subsplit"
        assert comp.baseline_models_and_efforts == (("google/gemini-3.6-flash", "medium"),)
        assert comp.candidate_models_and_efforts == (("google/gemini-3.5-flash-lite", "low"),)
        assert comp.baseline_rejected_results == 0
        assert comp.candidate_rejected_results == 1
        assert comp.candidate_rejected_reasons == (("topic:0", "non_russian_title"),)
        assert comp.candidate_skipped_operations == 1
        assert comp.candidate_skipped_reasons == (("topic:1", "llm_unavailable"),)
        assert comp.saved_prompt_tokens == 80
        assert comp.saved_output_tokens == 20

    @pytest.mark.asyncio
    async def test_llm_client_records_actual_response_model(self) -> None:
        registry = RouterTelemetryRegistry()

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "gen-actual-model",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "google/gemini-3.5-flash-lite-preview",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 111,
                        "completion_tokens": 22,
                        "total_tokens": 133,
                    },
                },
            )

        http_client = build_openrouter_http_client(
            transport=httpx.MockTransport(handler),
            telemetry=registry,
        )
        sdk = openai.AsyncOpenAI(
            api_key="sk-or-test",
            base_url="https://openrouter.ai/api/v1",
            http_client=http_client,
            max_retries=0,
        )
        llm = LlmClient(sdk, ModelCooldown(), telemetry=registry)
        usage_events: list[dict] = []
        try:
            with bind_task_telemetry("task-actual-model", registry):
                await llm.call(
                    "Привет",
                    ["google/gemini-3.5-flash-lite"],
                    effort="low",
                    stage="subsplit",
                    work_unit="topic:0",
                    on_usage=usage_events.append,
                )
        finally:
            await sdk.close()

        assert usage_events == [
            {"model": "google/gemini-3.5-flash-lite-preview", "prompt": 111, "output": 22}
        ]
        summary = registry.summary_for("task-actual-model")
        assert ("google/gemini-3.5-flash-lite-preview", "low") in (
            summary.by_stage["subsplit"].models_and_efforts
        )

    @pytest.mark.asyncio
    async def test_semantic_verify_records_reject_on_ungrounded_and_recheck_defect(self) -> None:
        registry = RouterTelemetryRegistry()
        responses = iter(
            [
                # Первый вызов: неподтверждённая цитата в explicit
                json.dumps(
                    {
                        "slide_num": 1,
                        "global_section_id": 0,
                        "semantic_tier": "explicit",
                        "evidence_block_ids": [1],
                        "evidence_quote": "выдуманная цитата которой нет в транскрипте",
                    },
                    ensure_ascii=False,
                ),
                # Второй кейс: strong -> перепроверка возвращает битый JSON
                json.dumps(
                    {
                        "slide_num": 1,
                        "global_section_id": 0,
                        "semantic_tier": "strong",
                        "evidence_block_ids": [1],
                        "evidence_quote": "бинарное дерево поиска",
                    },
                    ensure_ascii=False,
                ),
                "{broken-json",
            ]
        )

        class _StubLlm:
            async def call(self, **_kwargs) -> str:
                return next(responses)

        service = DocumentAlignmentService(
            llm=_StubLlm(),  # type: ignore[arg-type]
            verify_models=["google/gemini-3.5-flash-lite"],
            effort="low",
            prompts_dir=Path("prompts"),
        )
        entry = SlideCatalogEntry(
            slide_num=1,
            role="content",
            title="Бинарное дерево поиска",
            visible_text="Бинарное дерево поиска",
            source_concepts=("бинарное дерево поиска",),
            transcript_language_terms=("бинарное дерево поиска",),
            visual_summary="",
            formulas=(),
        )
        blocks = [TranscriptBlock(1, 0.0, 10.0, "Сегодня обсудим бинарное дерево поиска.")]
        sections = (SectionRef(0, 0, 0, 0.0, 10.0),)
        candidates = (
            SlideCandidate(
                slide_num=1,
                global_section_id=0,
                evidence_block_ids=(1,),
                evidence_quote=None,
                anchor_start_s=0.0,
                anchor_end_s=10.0,
                lexical_score=2.0,
                semantic_tier="weak",
                visual_score=0.0,
            ),
        )

        with bind_task_telemetry("task-verify-defects", registry):
            await service._verify(
                entry, candidates, blocks, sections, on_usage=None, catalog_verified=True
            )
            await service._verify(
                entry, candidates, blocks, sections, on_usage=None, catalog_verified=True
            )

        summary = registry.summary_for("task-verify-defects")
        assert summary.by_stage["slide_semantic_verify"].rejected_reasons == (
            ("slide:1", "ungrounded_evidence"),
        )
        assert summary.by_stage["slide_semantic_recheck"].rejected_reasons == (
            ("slide:1", "invalid_json"),
        )
        assert summary.rejected_reasons == (
            ("slide:1", "ungrounded_evidence"),
            ("slide:1", "invalid_json"),
        )

    @pytest.mark.asyncio
    async def test_subsplit_repair_excludes_config_alias_when_resp_model_differs(self) -> None:
        registry = RouterTelemetryRegistry()
        requested_models: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            requested_models.append(body["model"])
            if len(requested_models) == 1:
                # OpenRouter возвращает preview-имя, отличное от алиаса в конфиге,
                # и дефектный нерусский заголовок -> ремонт обязан пойти на Flash.
                return httpx.Response(
                    200,
                    json={
                        "id": "gen-subsplit-1",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": "google/gemini-3.5-flash-lite-preview",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        [
                                            {
                                                "title": "Binary Search Trees",
                                                "start": "00:00:00,000",
                                                "end": "00:01:00,000",
                                            }
                                        ]
                                    ),
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 80,
                            "completion_tokens": 20,
                            "total_tokens": 100,
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": "gen-subsplit-2",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "google/gemini-3.6-flash",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    [
                                        {
                                            "title": "Бинарные деревья поиска",
                                            "start": "00:00:00,000",
                                            "end": "00:01:00,000",
                                        }
                                    ],
                                    ensure_ascii=False,
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 25, "total_tokens": 115},
                },
            )

        http_client = build_openrouter_http_client(
            transport=httpx.MockTransport(handler),
            telemetry=registry,
        )
        sdk = openai.AsyncOpenAI(
            api_key="sk-or-test",
            base_url="https://openrouter.ai/api/v1",
            http_client=http_client,
            max_retries=0,
        )
        llm = LlmClient(sdk, ModelCooldown(), telemetry=registry)
        structurizer = GeminiStructurizer(
            gemini_client=llm,
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.5-flash-lite", "google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=Path("prompts"),
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
        )
        srt = (
            "1\n00:00:00,000 --> 00:00:30,000\nВведение в бинарные деревья поиска.\n\n"
            "2\n00:00:30,000 --> 00:01:00,000\nОперации вставки и балансировки.\n"
        )
        try:
            with bind_task_telemetry("task-subsplit-alias", registry):
                (
                    _idx,
                    sections,
                    model,
                    _effort,
                    degraded,
                ) = await structurizer._split_topic_into_sections_with_meta(
                    0,
                    {
                        "title": "Бинарные деревья",
                        "start": "00:00:00,000",
                        "end": "00:01:00,000",
                    },
                    srt,
                    "Разбей на подтемы",
                    ordered_cues=_sample_cues(),
                    capture_model_from_usage=True,
                )
        finally:
            await sdk.close()

        assert requested_models == ["google/gemini-3.5-flash-lite", "google/gemini-3.6-flash"]
        assert degraded is False
        assert model == "google/gemini-3.6-flash"
        assert sections[0]["title"] == "Бинарные деревья поиска"
        summary = registry.summary_for("task-subsplit-alias")
        assert summary.rejected_reasons == (("topic:0", "non_russian_title"),)
        assert summary.by_stage["subsplit"].accepted_results == 1

    @pytest.mark.asyncio
    async def test_match_slides_for_topic_records_reject_on_parse_and_schema_errors(self) -> None:
        registry = RouterTelemetryRegistry()
        responses = iter(["{not-valid-json", json.dumps({"not_an_int": [1]})])

        class _StubLlm:
            async def call(self, **_kwargs) -> str:
                return next(responses)

        structurizer = GeminiStructurizer(
            gemini_client=_StubLlm(),  # type: ignore[arg-type]
            split_models=["google/gemini-3.6-flash"],
            subsplit_models=["google/gemini-3.6-flash"],
            render_models=["google/gemini-3.6-flash"],
            slide_match_legacy_pass2_models=["google/gemini-3.5-flash-lite"],
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=Path("prompts"),
            effort_split="medium",
            effort_subsplit="medium",
            effort_render="medium",
        )
        sections_data = [{"title": "Раздел 1", "start": "00:00:00,000", "end": "00:00:30,000"}]
        slide_bytes = [b"fake-img"]

        with bind_task_telemetry("task-slide-match-reject", registry):
            idx0, mapping0 = await structurizer._match_slides_for_topic(
                0, sections_data, slide_bytes, [1]
            )
            idx1, mapping1 = await structurizer._match_slides_for_topic(
                1, sections_data, slide_bytes, [1]
            )

        assert (idx0, mapping0) == (0, {})
        assert (idx1, mapping1) == (1, {})
        summary = registry.summary_for("task-slide-match-reject")
        assert summary.by_stage["slide_match_sections"].accepted_results == 0
        assert summary.by_stage["slide_match_sections"].rejected_results == 2
        assert summary.by_stage["slide_match_sections"].rejected_reasons == (
            ("topic:0", "invalid_json"),
            ("topic:1", "schema_error"),
        )
        assert summary.rejected_reasons == (
            ("topic:0", "invalid_json"),
            ("topic:1", "schema_error"),
        )
