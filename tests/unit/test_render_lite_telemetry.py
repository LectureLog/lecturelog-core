"""Unit-тесты телеметрии маршрутизации Lite/Flash, дефектов качества и сравнения прогонов."""

from __future__ import annotations

from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    compare_render_profile_runs,
    llm_operation,
)


def test_telemetry_tracks_render_routes_quality_signals_and_overload_separately():
    registry = RouterTelemetryRegistry()

    with bind_task_telemetry("task-lite", registry):
        # Раздел 0: обычный -> Lite -> 503 overload -> повтор Lite OK
        with llm_operation(stage="render", work_unit="section:0") as op0:
            op0.record_render_route(
                route="lite_ordinary",
                model="google/gemini-3.5-flash-lite",
                effort="medium",
                complexity="ordinary",
                complexity_signals=(),
            )
            op0.begin_attempt(1, "google/gemini-3.5-flash-lite")
            op0.record_http_attempt(
                model="google/gemini-3.5-flash-lite",
                http_status=503,
                outcome="upstream_error",
                duration_ms=120.0,
            )
            op0.begin_attempt(2, "google/gemini-3.5-flash-lite")
            op0.record_http_attempt(
                model="google/gemini-3.5-flash-lite",
                http_status=200,
                outcome="ok",
                duration_ms=200.0,
            )
            op0.record_response_with_usage(
                model="google/gemini-3.5-flash-lite",
                prompt_tokens=400,
                output_tokens=150,
            )
            op0.accept()

        # Раздел 1: обычный -> Lite -> дефект качества -> эскалация на Flash
        with llm_operation(stage="render", work_unit="section:1") as op1:
            op1.record_render_route(
                route="lite_ordinary",
                model="google/gemini-3.5-flash-lite",
                effort="medium",
                complexity="ordinary",
                complexity_signals=(),
            )
            op1.begin_attempt(1, "google/gemini-3.5-flash-lite")
            op1.record_http_attempt(
                model="google/gemini-3.5-flash-lite",
                http_status=200,
                outcome="ok",
                duration_ms=150.0,
            )
            op1.record_response_with_usage(
                model="google/gemini-3.5-flash-lite",
                prompt_tokens=380,
                output_tokens=40,
            )
            op1.record_render_quality_signal(
                model="google/gemini-3.5-flash-lite",
                outcome="escalated_to_flash",
                quality_signals=("missing_numbers", "suspicious_compression"),
            )
            op1.set_next_route_change_reason("quality_escalation")
            op1.begin_attempt(2, "google/gemini-3.6-flash")
            op1.record_http_attempt(
                model="google/gemini-3.6-flash",
                http_status=200,
                outcome="ok",
                duration_ms=300.0,
            )
            op1.record_response_with_usage(
                model="google/gemini-3.6-flash",
                prompt_tokens=380,
                output_tokens=180,
            )
            op1.accept()

        # Раздел 2: сложный -> сразу Flash
        with llm_operation(stage="render", work_unit="section:2") as op2:
            op2.record_render_route(
                route="flash_complex",
                model="google/gemini-3.6-flash",
                effort="medium",
                complexity="complex",
                complexity_signals=("formulas", "dense_numbers"),
            )
            op2.begin_attempt(1, "google/gemini-3.6-flash")
            op2.record_http_attempt(
                model="google/gemini-3.6-flash",
                http_status=200,
                outcome="ok",
                duration_ms=280.0,
            )
            op2.record_response_with_usage(
                model="google/gemini-3.6-flash",
                prompt_tokens=500,
                output_tokens=210,
            )
            op2.accept()

    summary = registry.summary_for("task-lite")
    render_st = summary.by_stage["render"]

    assert render_st.render_sections_total == 3
    assert render_st.render_lite_routed == 2
    assert render_st.render_complex_routed == 1
    assert render_st.render_quality_escalations == 1
    assert render_st.render_escalation_rate == round(1 / 3, 4)
    assert render_st.render_lite_escalation_rate == 0.5
    assert render_st.quality_errors == 1
    assert render_st.overload_errors == 1
    assert summary.render_quality_escalations == 1
    assert summary.quality_errors == 1
    assert summary.overload_errors == 1

    # Низкокардинальные метрики без task_id
    metrics = registry.metrics_snapshot().series()
    assert all("task_id" not in item["labels"] for item in metrics)
    metric_names = {item["metric"] for item in metrics}
    assert "render_route_selected_total" in metric_names
    assert "render_quality_signals_total" in metric_names
    assert "render_quality_escalations_total" in metric_names


def test_compare_render_profile_runs_reports_escalation_time_and_usage():
    registry = RouterTelemetryRegistry()

    with (
        bind_task_telemetry("ctrl-flash", registry),
        llm_operation(stage="render", work_unit="section:0") as op,
    ):
        op.record_render_route(
            route="flash_control",
            model="google/gemini-3.6-flash",
            effort="medium",
            complexity="ordinary",
            complexity_signals=(),
        )
        op.begin_attempt(1, "google/gemini-3.6-flash")
        op.record_http_attempt(
            model="google/gemini-3.6-flash",
            http_status=200,
            outcome="ok",
            duration_ms=500.0,
        )
        op.record_response_with_usage(
            model="google/gemini-3.6-flash",
            prompt_tokens=1000,
            output_tokens=400,
        )
        op.accept()

    with (
        bind_task_telemetry("cand-lite", registry),
        llm_operation(stage="render", work_unit="section:0") as op,
    ):
        op.record_render_route(
            route="lite_ordinary",
            model="google/gemini-3.5-flash-lite",
            effort="medium",
            complexity="ordinary",
            complexity_signals=(),
        )
        op.begin_attempt(1, "google/gemini-3.5-flash-lite")
        op.record_http_attempt(
            model="google/gemini-3.5-flash-lite",
            http_status=200,
            outcome="ok",
            duration_ms=200.0,
        )
        op.record_response_with_usage(
            model="google/gemini-3.5-flash-lite",
            prompt_tokens=1000,
            output_tokens=380,
        )
        op.accept()

    cmp = compare_render_profile_runs(
        registry.summary_for("ctrl-flash"),
        registry.summary_for("cand-lite"),
    )
    assert cmp.baseline_task_id == "ctrl-flash"
    assert cmp.candidate_task_id == "cand-lite"
    assert cmp.candidate_render_sections == 1
    assert cmp.candidate_lite_routed == 1
    assert cmp.candidate_quality_escalations == 0
    assert cmp.candidate_escalation_rate == 0.0
    assert cmp.baseline_prompt_tokens == 1000
    assert cmp.candidate_prompt_tokens == 1000
    assert cmp.is_live_measurement is False
