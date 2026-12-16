from __future__ import annotations

from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    compare_representation_runs,
    llm_operation,
)


def _record_run(
    registry: RouterTelemetryRegistry,
    *,
    task_id: str,
    representation: str,
    fingerprint: str,
    model: str,
    effort: str,
    prompt_chars: int,
    prompt_bytes: int,
    prompt_tokens: int | None,
) -> None:
    with (
        bind_task_telemetry(task_id, registry),
        llm_operation(
            stage="split_topics",
            work_unit="lecture",
            transcript_representation=representation,
            representation_fingerprint=fingerprint,
        ) as op,
    ):
        op.set_request_metadata(
            prompt_chars=prompt_chars,
            prompt_bytes=prompt_bytes,
            effort=effort,
        )
        op.begin_attempt(1, model)
        op.record_http_attempt(
            model=model,
            http_status=200,
            outcome="ok",
            duration_ms=12.0,
        )
        if prompt_tokens is not None:
            op.record_response_with_usage(
                model=model,
                prompt_tokens=prompt_tokens,
                output_tokens=20,
            )
        op.accept()


def test_telemetry_tracks_sent_text_volume_separately_from_measured_tokens() -> None:
    registry = RouterTelemetryRegistry()
    _record_run(
        registry,
        task_id="t-no-usage",
        representation="compact_v1",
        fingerprint="fp-compact",
        model="google/gemini-3.5-flash",
        effort="medium",
        prompt_chars=420,
        prompt_bytes=780,
        prompt_tokens=None,
    )
    summary = registry.summary_for("t-no-usage")
    assert summary.sent_prompt_chars == 420
    assert summary.sent_prompt_bytes == 780
    assert summary.responses_with_usage == 0
    assert summary.prompt_tokens == 0
    assert summary.transcript_representations == ("compact_v1",)
    assert summary.representation_fingerprints == ("fp-compact",)
    assert summary.models_and_efforts == (("google/gemini-3.5-flash", "medium"),)

    stage = summary.by_stage["split_topics"]
    assert stage.sent_prompt_chars == 420
    assert stage.sent_prompt_bytes == 780
    assert stage.prompt_tokens == 0


def test_compare_representation_runs_distinguishes_synthetic_vs_live_and_checks_model_effort() -> (
    None
):
    registry = RouterTelemetryRegistry()
    _record_run(
        registry,
        task_id="base",
        representation="raw_srt_v1",
        fingerprint="fp-raw",
        model="google/gemini-3.5-flash",
        effort="medium",
        prompt_chars=1000,
        prompt_bytes=1800,
        prompt_tokens=400,
    )
    _record_run(
        registry,
        task_id="compact",
        representation="compact_v1",
        fingerprint="fp-compact",
        model="google/gemini-3.5-flash",
        effort="medium",
        prompt_chars=650,
        prompt_bytes=1170,
        prompt_tokens=260,
    )
    _record_run(
        registry,
        task_id="compact-other-effort",
        representation="compact_v1",
        fingerprint="fp-compact",
        model="google/gemini-3.5-flash",
        effort="low",
        prompt_chars=650,
        prompt_bytes=1170,
        prompt_tokens=260,
    )
    _record_run(
        registry,
        task_id="compact-no-usage",
        representation="compact_v1",
        fingerprint="fp-compact",
        model="google/gemini-3.5-flash",
        effort="medium",
        prompt_chars=650,
        prompt_bytes=1170,
        prompt_tokens=None,
    )

    # По умолчанию тестовые/синтетические ответы НЕ выдаются за реальную экономию токенов.
    synthetic_cmp = compare_representation_runs(
        registry.summary_for("base"),
        registry.summary_for("compact"),
    )
    assert synthetic_cmp.same_model_and_effort is True
    assert synthetic_cmp.sent_text.baseline_chars == 1000
    assert synthetic_cmp.sent_text.candidate_chars == 650
    assert synthetic_cmp.sent_text.saved_chars == 350
    assert synthetic_cmp.sent_text.baseline_bytes == 1800
    assert synthetic_cmp.sent_text.candidate_bytes == 1170
    assert synthetic_cmp.measured_prompt_tokens is not None
    assert synthetic_cmp.measured_prompt_tokens.is_live_measurement is False
    assert synthetic_cmp.real_token_savings_verified is False

    # При явном флаге живого прогона и совпадении модели/effort экономия подтверждается.
    live_cmp = compare_representation_runs(
        registry.summary_for("base"),
        registry.summary_for("compact"),
        is_live_measurement=True,
    )
    assert live_cmp.measured_prompt_tokens is not None
    assert live_cmp.measured_prompt_tokens.saved_tokens == 140
    assert live_cmp.real_token_savings_verified is True

    # Несовпадение effort помечается и не даёт подтверждения реальной экономии.
    mismatch_cmp = compare_representation_runs(
        registry.summary_for("base"),
        registry.summary_for("compact-other-effort"),
        is_live_measurement=True,
    )
    assert mismatch_cmp.same_model_and_effort is False
    assert mismatch_cmp.real_token_savings_verified is False

    # Без usage отправленный объём текста виден, а измеренные токены — None.
    no_usage_cmp = compare_representation_runs(
        registry.summary_for("base"),
        registry.summary_for("compact-no-usage"),
        is_live_measurement=True,
    )
    assert no_usage_cmp.sent_text.saved_chars == 350
    assert no_usage_cmp.measured_prompt_tokens is None
    assert no_usage_cmp.real_token_savings_verified is False
