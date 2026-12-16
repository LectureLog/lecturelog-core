from __future__ import annotations

import asyncio
import json

import httpx
import openai
import pytest

from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    build_openrouter_http_client,
    llm_operation,
)


def _ok_json_body(
    content: str,
    *,
    model: str = "google/gemini-3.5-flash",
    prompt_tokens: int = 120,
    completion_tokens: int = 45,
) -> dict:
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _rate_limit_body() -> dict:
    raw = json.dumps(
        {
            "error": {
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": "GenerateContentPerMinutePerProjectPerModel"}],
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "1s",
                    },
                ]
            }
        }
    )
    return {
        "error": {
            "message": "RAW_SECRET_ERROR_BODY_SHOULD_NOT_LEAK",
            "metadata": {"raw": raw},
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("sdk_max_retries", [0, 2])
async def test_http_attempts_match_real_wire_sends_regardless_of_sdk_retries(sdk_max_retries: int):
    wire_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_requests.append(body)
        if len(wire_requests) == 1:
            return httpx.Response(
                429,
                json=_rate_limit_body(),
                headers={"retry-after": "0"},
            )
        return httpx.Response(200, json=_ok_json_body('{"ok": true}'))

    registry = RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=registry,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-secret-key-must-not-leak",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=sdk_max_retries,
    )
    llm = LlmClient(sdk_client, ModelCooldown(), telemetry=registry)

    try:
        with (
            bind_task_telemetry("task-1", registry),
            llm_operation(stage="split_topics", work_unit="lecture") as op,
        ):
            raw = await llm.call(
                "секретный текст лекции",
                models=["google/gemini-3.6-flash", "google/gemini-3.8-flash"],
            )
            assert json.loads(raw) == {"ok": True}
            op.accept()
    finally:
        await sdk_client.close()

    summary = registry.summary_for("task-1")
    assert len(wire_requests) == 2
    assert summary.router_http_attempts == len(wire_requests)
    assert summary.logical_operations == 1
    assert summary.responses_with_usage == 1
    assert summary.accepted_results == 1
    assert summary.rejected_results == 0
    assert summary.indeterminate_attempts == 0

    http_events = [
        e for e in registry.events_for("task-1") if e.event_type == "router_http_attempt"
    ]
    assert [e.http_attempt for e in http_events] == [1, 2]
    assert [e.http_status for e in http_events] == [429, 200]
    assert http_events[0].route_change_reason is None
    if sdk_max_retries == 0:
        assert http_events[1].route_change_reason == "rate_limit_429"
        assert [e.model for e in http_events] == [
            "google/gemini-3.6-flash",
            "google/gemini-3.8-flash",
        ]
    else:
        assert http_events[1].route_change_reason == "sdk_retry"
        assert [e.model for e in http_events] == [
            "google/gemini-3.6-flash",
            "google/gemini-3.6-flash",
        ]


@pytest.mark.asyncio
async def test_invalid_json_records_usage_without_accepted_result():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ok_json_body(
                "{not valid json",
                model="google/gemini-3.6-flash",
                prompt_tokens=80,
                completion_tokens=20,
            ),
        )

    registry = RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=registry,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm = LlmClient(sdk_client, ModelCooldown(), telemetry=registry)
    usages: list[dict] = []

    try:
        with (
            pytest.raises(json.JSONDecodeError),
            bind_task_telemetry("task-bad-json", registry),
            llm_operation(stage="subsplit", work_unit="topic:0") as op,
        ):
            raw = await llm.call(
                "prompt", models=["google/gemini-3.6-flash"], on_usage=usages.append
            )
            json.loads(raw)
            op.accept()
    finally:
        await sdk_client.close()

    assert usages == [{"model": "google/gemini-3.6-flash", "prompt": 80, "output": 20}]
    summary = registry.summary_for("task-bad-json")
    assert summary.logical_operations == 1
    assert summary.router_http_attempts == 1
    assert summary.responses_with_usage == 1
    assert summary.accepted_results == 0
    assert summary.rejected_results == 1

    rejected = [
        e for e in registry.events_for("task-bad-json") if e.event_type == "result_rejected"
    ]
    assert len(rejected) == 1
    assert rejected[0].outcome == "invalid_json"
    assert rejected[0].result_accepted is False


@pytest.mark.asyncio
async def test_timeout_after_send_marks_indeterminate_outcome(monkeypatch):
    import lecturelog.infrastructure.llm.llm_client as mod

    monkeypatch.setattr(mod, "_NETWORK_BACKOFF_S", 0.0)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("read timed out", request=request)
        return httpx.Response(200, json=_ok_json_body("ok"))

    registry = RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=registry,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm = LlmClient(sdk_client, ModelCooldown(), telemetry=registry)

    try:
        with (
            bind_task_telemetry("task-timeout", registry),
            llm_operation(stage="render", work_unit="section:0") as op,
        ):
            out = await llm.call("prompt", models=["google/gemini-3.6-flash"])
            assert out == "ok"
            op.accept()
    finally:
        await sdk_client.close()

    summary = registry.summary_for("task-timeout")
    assert summary.router_http_attempts == 2
    assert summary.indeterminate_attempts == 1
    assert summary.responses_with_usage == 1
    assert summary.accepted_results == 1
    indeterminate = [
        e for e in registry.events_for("task-timeout") if e.event_type == "attempt_indeterminate"
    ]
    assert len(indeterminate) == 1
    assert indeterminate[0].indeterminate is True
    assert indeterminate[0].http_status is None


@pytest.mark.asyncio
async def test_metrics_exclude_task_id_and_events_are_sanitized():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_json_body("secret answer body"))

    registry = RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=registry,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-super-secret-api-key-12345",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm = LlmClient(sdk_client, ModelCooldown(), telemetry=registry)
    secret_prompt = (
        "Текст лекции про квантовую физику https://minio.local/uploads/x?X-Amz-Signature=deadbeef"
    )
    fake_image = b"\x89PNG\r\n\x1a\nFAKE_IMAGE_PAYLOAD"

    try:
        with (
            bind_task_telemetry("task-sanitized-99", registry),
            llm_operation(stage="slide_catalog", work_unit="slides:1") as op,
        ):
            await llm.call(secret_prompt, models=["google/gemini-3.6-flash"], images=[fake_image])
            op.accept()
    finally:
        await sdk_client.close()

    events = registry.events_for("task-sanitized-99")
    assert events
    assert all(e.task_id == "task-sanitized-99" for e in events)
    serialized_events = json.dumps([e.to_dict() for e in events], ensure_ascii=False)
    for forbidden in (
        "sk-or-super-secret-api-key-12345",
        "X-Amz-Signature",
        "квантовую физику",
        "FAKE_IMAGE_PAYLOAD",
        "secret answer body",
    ):
        assert forbidden not in serialized_events

    metrics = registry.metrics_snapshot()
    serialized_metrics = json.dumps(metrics.to_dict(), ensure_ascii=False)
    assert "task-sanitized-99" not in serialized_metrics
    assert "task_id" not in serialized_metrics
    assert "google_quota" not in serialized_metrics
    assert any(item["metric"] == "router_http_attempts_total" for item in metrics.series())
    for item in metrics.series():
        assert "task_id" not in item["labels"]


@pytest.mark.asyncio
async def test_parallel_runs_isolate_events_by_task_id():
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.01)
        return httpx.Response(200, json=_ok_json_body("ok"))

    registry = RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=registry,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm = LlmClient(sdk_client, ModelCooldown(), telemetry=registry)

    async def run_one(task_id: str, stage: str, work_unit: str) -> None:
        with (
            bind_task_telemetry(task_id, registry),
            llm_operation(stage=stage, work_unit=work_unit) as op,
        ):
            await llm.call("p", models=["google/gemini-3.6-flash"])
            op.accept()

    try:
        await asyncio.gather(
            run_one("task-A", "split_topics", "lecture"),
            run_one("task-B", "render", "section:3"),
        )
    finally:
        await sdk_client.close()

    events_a = registry.events_for("task-A")
    events_b = registry.events_for("task-B")
    assert events_a and events_b
    assert {e.task_id for e in events_a} == {"task-A"}
    assert {e.stage for e in events_a} == {"split_topics"}
    assert {e.work_unit for e in events_a} == {"lecture"}
    assert {e.task_id for e in events_b} == {"task-B"}
    assert {e.stage for e in events_b} == {"render"}
    assert {e.work_unit for e in events_b} == {"section:3"}


@pytest.mark.asyncio
async def test_visual_branches_and_structurizer_stages_restore_full_attribution(tmp_path):
    """Проверка атрибуции для разбиения, оформления и обеих визуальных веток (кадры, legacy, v2)."""
    import cv2
    import numpy as np

    from lecturelog.domain.ports import SlideImage
    from lecturelog.domain.slides import SlideAsset
    from lecturelog.infrastructure.frames.types import FramesTuning, Regime
    from lecturelog.infrastructure.frames.vlm import classify_regimes, qc_frames
    from lecturelog.infrastructure.slides.alignment.service import DocumentAlignmentService
    from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    for name in (
        "split_topics_v1.md",
        "split_v1.md",
        "section_v1.md",
        "slide_match_topics_v1.md",
        "slide_match_v1.md",
        "frames_classify_v1.md",
        "frames_qc_v1.md",
        "document_slide_catalog_v3.md",
        "document_slide_semantic_match_v1.md",
    ):
        (prompts_dir / name).write_text(
            "prompt {title} {start} {end}" if name == "section_v1.md" else "prompt",
            encoding="utf-8",
        )

    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(
        "1\n00:00:00,000 --> 00:00:10,000\nВведение в квантовые алгоритмы Шора.\n\n"
        "2\n00:00:10,000 --> 00:00:20,000\nРазбор схемы квантового преобразования Фурье.\n",
        encoding="utf-8",
    )

    img = np.zeros((32, 32, 3), dtype=np.uint8)
    slide_path = tmp_path / "slide1.png"
    assert cv2.imwrite(str(slide_path), img)

    responses: list[httpx.Response] = [
        # 1. split_topics
        httpx.Response(
            200,
            json=_ok_json_body(
                json.dumps(
                    [
                        {
                            "title": "Квантовые алгоритмы",
                            "start": "00:00:00,000",
                            "end": "00:00:20,000",
                        }
                    ]
                )
            ),
        ),
        # 2. subsplit
        httpx.Response(
            200,
            json=_ok_json_body(
                json.dumps(
                    [{"title": "Алгоритм Шора", "start": "00:00:00,000", "end": "00:00:20,000"}]
                )
            ),
        ),
        # 3. legacy slide_match_topics
        httpx.Response(200, json=_ok_json_body(json.dumps({"0": [1]}))),
        # 4. legacy slide_match_sections
        httpx.Response(200, json=_ok_json_body(json.dumps({"0": [1]}))),
        # 5. render
        httpx.Response(200, json=_ok_json_body("Подробный конспект про алгоритм Шора.")),
        # 6. frames_classify
        httpx.Response(
            200,
            json=_ok_json_body(
                json.dumps({"results": [{"idx": 1, "type": "slides", "board_kind": "none"}]})
            ),
        ),
        # 7. frames_qc
        httpx.Response(
            200,
            json=_ok_json_body(
                json.dumps({"results": [{"idx": 1, "keep": True, "caption": "Слайд 1"}]})
            ),
        ),
        # 8. v2 slide_catalog pass 1 -> invalid schema -> triggers schema_repair
        httpx.Response(200, json=_ok_json_body('{"slides": []}')),
        # 9. v2 slide_catalog pass 2 -> valid
        httpx.Response(
            200,
            json=_ok_json_body(
                json.dumps(
                    {
                        "slides": [
                            {
                                "slide_num": 1,
                                "role": "content",
                                "title": "Алгоритм Шора",
                                "visible_text": "Квантовые алгоритмы Шора",
                                "source_concepts": ["Шора"],
                                "transcript_language_terms": ["квантовые алгоритмы"],
                                "visual_summary": "",
                                "formulas": [],
                                "proper_nouns": ["Шора"],
                            }
                        ]
                    }
                )
            ),
        ),
        # 10. v2 slide_semantic_verify -> strong (triggers recheck)
        httpx.Response(
            200,
            json=_ok_json_body(
                json.dumps(
                    {
                        "slide_num": 1,
                        "global_section_id": 0,
                        "semantic_tier": "strong",
                        "evidence_block_ids": [1],
                        "evidence_quote": "Введение в квантовые алгоритмы Шора.",
                    }
                )
            ),
        ),
        # 11. v2 slide_semantic_recheck -> strong confirmed
        httpx.Response(
            200,
            json=_ok_json_body(
                json.dumps(
                    {
                        "slide_num": 1,
                        "global_section_id": 0,
                        "semantic_tier": "strong",
                        "evidence_block_ids": [1],
                        "evidence_quote": "Введение в квантовые алгоритмы Шора.",
                    }
                )
            ),
        ),
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        resp = responses[idx]
        idx += 1
        return resp

    registry = RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=registry,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm = LlmClient(sdk_client, ModelCooldown(), telemetry=registry)

    try:
        with bind_task_telemetry("task-all-stages", registry):
            structurizer = GeminiStructurizer(
                gemini_client=llm,
                split_models=["google/gemini-3.6-flash"],
                subsplit_models=["google/gemini-3.6-flash"],
                render_models=["google/gemini-3.8-flash"],
                concurrency_subsplit=1,
                concurrency_render=1,
                prompts_dir=prompts_dir,
                effort_split="low",
                effort_subsplit="low",
                effort_render="low",
                document_alignment_mode="legacy",
            )
            await structurizer.structurize(
                srt_path=srt_path,
                output_dir=tmp_path / "struct",
                slide_assets=[
                    SlideAsset(
                        slide_num=1,
                        path=slide_path,
                        origin="document",
                        extracted_text="Алгоритм Шора",
                        native_text_quality="good",
                    )
                ],
            )
            await classify_regimes(
                llm,
                ["google/gemini-3.6-flash"],
                "low",
                [Regime(start_s=0.0, end_s=10.0, kind="slides")],
                [img],
                [0.0],
                FramesTuning(),
                prompts_dir=prompts_dir,
            )
            await qc_frames(
                llm,
                ["google/gemini-3.5-flash-lite"],
                "low",
                [SlideImage(path=slide_path, timestamp=5.0)],
                srt_text_at=lambda _ts: "реплика",
                tuning=FramesTuning(),
                prompts_dir=prompts_dir,
            )
            aligner = DocumentAlignmentService(
                llm=llm,
                models=["google/gemini-3.6-flash"],
                effort="low",
                prompts_dir=prompts_dir,
            )
            await aligner.align(
                assets=[
                    SlideAsset(
                        slide_num=1,
                        path=slide_path,
                        origin="document",
                        extracted_text="Алгоритм Шора",
                        native_text_quality="good",
                    )
                ],
                section_layout=[
                    [{"title": "Алгоритм Шора", "start": "00:00:00,000", "end": "00:00:20,000"}]
                ],
                srt_content=srt_path.read_text(encoding="utf-8"),
            )
    finally:
        await sdk_client.close()

    http_events = [
        e for e in registry.events_for("task-all-stages") if e.event_type == "router_http_attempt"
    ]
    assert len(http_events) == 11
    stages_seen = {e.stage for e in http_events}
    assert stages_seen == {
        "split_topics",
        "subsplit",
        "slide_match_topics",
        "slide_match_sections",
        "render",
        "frames_classify",
        "frames_qc",
        "slide_catalog",
        "slide_semantic_verify",
        "slide_semantic_recheck",
    }
    for ev in http_events:
        assert ev.task_id == "task-all-stages"
        assert ev.work_unit
        assert ev.model
        assert ev.timestamp > 0
        assert ev.attempt >= 1
        assert ev.http_attempt >= 1

    catalog_attempts = [e for e in http_events if e.stage == "slide_catalog"]
    assert len(catalog_attempts) == 2
    assert catalog_attempts[0].operation_id == catalog_attempts[1].operation_id
    assert [e.attempt for e in catalog_attempts] == [1, 2]
    assert [e.http_attempt for e in catalog_attempts] == [1, 2]
    assert catalog_attempts[1].route_change_reason == "schema_repair"


def test_record_skipped_operation_updates_summary_and_metrics_without_task_id():
    from lecturelog.infrastructure.llm.telemetry import record_skipped_operation

    registry = RouterTelemetryRegistry()
    with bind_task_telemetry("task-skip-1", registry):
        record_skipped_operation(
            stage="slide_catalog",
            work_unit="slides:3,4",
            reason="budget_exhausted",
        )
        record_skipped_operation(
            stage="frames_qc",
            work_unit="batch:1:2",
            reason="rate_limit",
        )

    events = registry.events_for("task-skip-1")
    assert [e.event_type for e in events] == ["operation_skipped", "operation_skipped"]
    assert [(e.stage, e.work_unit, e.outcome) for e in events] == [
        ("slide_catalog", "slides:3,4", "budget_exhausted"),
        ("frames_qc", "batch:1:2", "rate_limit"),
    ]

    summary = registry.summary_for("task-skip-1")
    assert summary.skipped_operations == 2
    assert summary.by_stage["slide_catalog"].skipped_operations == 1
    assert summary.by_stage["slide_catalog"].skipped_reasons == (
        ("slides:3,4", "budget_exhausted"),
    )
    assert summary.by_stage["frames_qc"].skipped_operations == 1
    assert summary.by_stage["frames_qc"].skipped_reasons == (("batch:1:2", "rate_limit"),)

    metrics = registry.metrics_snapshot()
    skipped_series = [
        item for item in metrics.series() if item["metric"] == "router_skipped_operations_total"
    ]
    assert skipped_series == [
        {
            "metric": "router_skipped_operations_total",
            "labels": {"stage": "frames_qc", "reason": "rate_limit"},
            "value": 1,
        },
        {
            "metric": "router_skipped_operations_total",
            "labels": {"stage": "slide_catalog", "reason": "budget_exhausted"},
            "value": 1,
        },
    ]
    assert "task-skip-1" not in json.dumps(metrics.to_dict(), ensure_ascii=False)


@pytest.mark.asyncio
async def test_transport_mid_body_read_error_records_indeterminate_not_ok() -> None:
    from lecturelog.infrastructure.llm.telemetry import AttemptTrackingTransport

    class _FailingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"choices": ['
            raise httpx.RemoteProtocolError("peer closed connection mid-body")

        async def aclose(self) -> None:
            return None

    class _InnerTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                stream=_FailingStream(),
                request=request,
            )

    registry = RouterTelemetryRegistry()
    transport = AttemptTrackingTransport(_InnerTransport(), telemetry=registry)

    with (
        bind_task_telemetry("task-mid-body", registry),
        llm_operation("structurize", "chunk-1", sink=registry) as op,
    ):
        op.begin_attempt(1, "google/gemini-3.6-flash")
        req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        with pytest.raises(httpx.RemoteProtocolError):
            await transport.handle_async_request(req)

    events = registry.events_for("task-mid-body")
    http_events = [e for e in events if e.event_type == "router_http_attempt"]
    assert len(http_events) == 1
    assert http_events[0].http_status == 200
    assert http_events[0].outcome == "network_error"
    assert http_events[0].indeterminate is True
    assert any(
        e.event_type == "attempt_indeterminate" and e.outcome == "network_error" for e in events
    )


def test_llm_operation_finished_outcome_ok_after_rejected_first_attempt_and_failover() -> None:
    registry = RouterTelemetryRegistry()
    with (
        bind_task_telemetry("task-failover-ok", registry),
        llm_operation("structurize", "sec-1", sink=registry) as op,
    ):
        op.begin_attempt(1, "google/gemini-3.6-flash")
        op.record_http_attempt(
            model="google/gemini-3.6-flash",
            http_status=200,
            outcome="ok",
            duration_ms=10.0,
        )
        op.reject("empty_choices")

        op.begin_attempt(2, "google/gemini-3.5-flash")
        op.record_http_attempt(
            model="google/gemini-3.5-flash",
            http_status=200,
            outcome="ok",
            duration_ms=12.0,
        )
        op.record_response_with_usage(
            model="google/gemini-3.5-flash",
            prompt_tokens=100,
            output_tokens=20,
        )

    events = registry.events_for("task-failover-ok")
    rejected_events = [e for e in events if e.event_type == "result_rejected"]
    finished_events = [e for e in events if e.event_type == "operation_finished"]
    assert len(rejected_events) == 1
    assert rejected_events[0].outcome == "empty_choices"
    assert len(finished_events) == 1
    assert finished_events[0].outcome == "ok"
    assert finished_events[0].result_accepted is None
