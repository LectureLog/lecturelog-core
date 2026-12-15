"""Диагностика и учёт HTTP-попыток к OpenRouter без утечки секретов и данных лекции.

Модуль разделяет:
- логическую операцию (`operation_id`, `stage`, `work_unit`),
- фактические HTTP-отправки к маршрутизатору OpenRouter (`router_http_attempt`,
  включая внутренние повторы SDK при `max_retries > 0`),
- ответ с `usage` (`response_with_usage`),
- принятый/отклонённый результат (`result_accepted` / `result_rejected`),
- неопределённый исход после отправки (`attempt_indeterminate`).

Счётчики попыток намеренно названы `router_http_attempts*`: они отражают
отправки к OpenRouter и не выдаются за фактические списания квоты Google.
`task_id` хранится только в защищённых диагностических событиях и никогда не
попадает в метки метрик.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol
from uuid import uuid4

import httpx
import openai

from lecturelog.domain.exceptions import LlmCallError, LlmOutputError

EventType = Literal[
    "operation_started",
    "router_http_attempt",
    "response_with_usage",
    "result_accepted",
    "result_rejected",
    "attempt_indeterminate",
    "quota_cooldown",
    "quota_pacing",
    "quota_limit_unconfigured",
    "operation_skipped",
    "checkpoint_hit",
    "render_route_selected",
    "render_quality_signal",
    "operation_finished",
]

# Безопасные короткие идентификаторы: не допускаем попадание произвольных текстов.
_MAX_ID_LEN = 128


def _safe_token(value: str | None, *, default: str = "unknown") -> str:
    if not value:
        return default
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_.:/,") else "_" for ch in value.strip())
    return (cleaned or default)[:_MAX_ID_LEN]


def _classify_http_status(status_code: int) -> str:
    if 200 <= status_code < 300:
        return "ok"
    if status_code == 429:
        return "rate_limited"
    if status_code in (401, 403):
        return "auth_error"
    if 500 <= status_code < 600:
        return "upstream_error"
    return "http_error"


@dataclass(frozen=True)
class RouterAttemptEvent:
    """Санитизированное диагностическое событие маршрутизатора OpenRouter."""

    event_type: EventType
    operation_id: str
    task_id: str | None
    stage: str
    work_unit: str
    timestamp: float
    model: str | None = None
    attempt: int = 0
    http_attempt: int = 0
    http_status: int | None = None
    duration_ms: float | None = None
    outcome: str = "in_progress"
    route_change_reason: str | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    prompt_chars: int | None = None
    prompt_bytes: int | None = None
    effort: str | None = None
    transcript_representation: str | None = None
    representation_fingerprint: str | None = None
    has_usage: bool = False
    result_accepted: bool | None = None
    indeterminate: bool = False
    quota_kind: str | None = None
    retry_after_s: float | None = None
    next_available_at: float | None = None
    quota_scope: str | None = None
    wait_ms: float | None = None
    queue_depth: int | None = None
    active_inflight: int | None = None
    estimated_input_tokens: int | None = None
    priority: str | None = None
    quota_source: str | None = None
    tpm_window_used: int | None = None
    effective_tpm: int | None = None
    daily_requests_used: int | None = None
    daily_requests_limit: int | None = None
    unconfigured_dimensions: tuple[str, ...] = ()
    complexity_signals: tuple[str, ...] = ()
    quality_signals: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "operation_id": self.operation_id,
            "task_id": self.task_id,
            "stage": self.stage,
            "work_unit": self.work_unit,
            "timestamp": self.timestamp,
            "model": self.model,
            "attempt": self.attempt,
            "http_attempt": self.http_attempt,
            "http_status": self.http_status,
            "duration_ms": self.duration_ms,
            "outcome": self.outcome,
            "route_change_reason": self.route_change_reason,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "prompt_chars": self.prompt_chars,
            "prompt_bytes": self.prompt_bytes,
            "effort": self.effort,
            "transcript_representation": self.transcript_representation,
            "representation_fingerprint": self.representation_fingerprint,
            "has_usage": self.has_usage,
            "result_accepted": self.result_accepted,
            "indeterminate": self.indeterminate,
            "quota_kind": self.quota_kind,
            "retry_after_s": self.retry_after_s,
            "next_available_at": self.next_available_at,
            "quota_scope": self.quota_scope,
            "wait_ms": self.wait_ms,
            "queue_depth": self.queue_depth,
            "active_inflight": self.active_inflight,
            "estimated_input_tokens": self.estimated_input_tokens,
            "priority": self.priority,
            "quota_source": self.quota_source,
            "tpm_window_used": self.tpm_window_used,
            "effective_tpm": self.effective_tpm,
            "daily_requests_used": self.daily_requests_used,
            "daily_requests_limit": self.daily_requests_limit,
            "unconfigured_dimensions": list(self.unconfigured_dimensions),
            "complexity_signals": list(self.complexity_signals),
            "quality_signals": list(self.quality_signals),
        }


@dataclass(frozen=True)
class StageAttemptSummary:
    logical_operations: int = 0
    router_http_attempts: int = 0
    responses_with_usage: int = 0
    accepted_results: int = 0
    rejected_results: int = 0
    rejected_reasons: tuple[tuple[str, str], ...] = ()
    indeterminate_attempts: int = 0
    skipped_operations: int = 0
    skipped_reasons: tuple[tuple[str, str], ...] = ()
    checkpoint_hits: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    sent_prompt_chars: int = 0
    sent_prompt_bytes: int = 0
    transcript_representations: tuple[str, ...] = ()
    representation_fingerprints: tuple[str, ...] = ()
    models_and_efforts: tuple[tuple[str, str | None], ...] = ()
    pacing_wait_ms: float = 0.0
    max_queue_depth: int = 0
    max_active_inflight: int = 0
    unconfigured_quota_scopes: tuple[str, ...] = ()
    estimated_input_tokens: int = 0
    provider_quota_events: int = 0
    local_budget_blocks: int = 0
    total_duration_ms: float = 0.0
    render_sections_total: int = 0
    render_lite_routed: int = 0
    render_complex_routed: int = 0
    render_quality_escalations: int = 0
    render_escalation_rate: float = 0.0
    render_lite_escalation_rate: float = 0.0
    quality_errors: int = 0
    overload_errors: int = 0


@dataclass(frozen=True)
class TaskAttemptSummary:
    task_id: str
    logical_operations: int = 0
    router_http_attempts: int = 0
    responses_with_usage: int = 0
    accepted_results: int = 0
    rejected_results: int = 0
    rejected_reasons: tuple[tuple[str, str], ...] = ()
    indeterminate_attempts: int = 0
    skipped_operations: int = 0
    checkpoint_hits: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    sent_prompt_chars: int = 0
    sent_prompt_bytes: int = 0
    transcript_representations: tuple[str, ...] = ()
    representation_fingerprints: tuple[str, ...] = ()
    models_and_efforts: tuple[tuple[str, str | None], ...] = ()
    pacing_wait_ms: float = 0.0
    max_queue_depth: int = 0
    max_active_inflight: int = 0
    unconfigured_quota_scopes: tuple[str, ...] = ()
    estimated_input_tokens: int = 0
    provider_quota_events: int = 0
    local_budget_blocks: int = 0
    total_duration_ms: float = 0.0
    render_sections_total: int = 0
    render_lite_routed: int = 0
    render_complex_routed: int = 0
    render_quality_escalations: int = 0
    render_escalation_rate: float = 0.0
    render_lite_escalation_rate: float = 0.0
    quality_errors: int = 0
    overload_errors: int = 0
    by_stage: dict[str, StageAttemptSummary] = field(default_factory=dict)


@dataclass(frozen=True)
class RouterMetricsSnapshot:
    """Низкокардинальные счётчики OpenRouter (без `task_id` в метках)."""

    _series: tuple[dict[str, Any], ...]

    def series(self) -> list[dict[str, Any]]:
        return [
            {
                "metric": item["metric"],
                "labels": dict(item["labels"]),
                "value": item["value"],
            }
            for item in self._series
        ]

    def to_dict(self) -> dict[str, Any]:
        return {"series": self.series()}


class RouterTelemetrySink(Protocol):
    def record(self, event: RouterAttemptEvent) -> None: ...


class RouterTelemetryRegistry:
    """Хранилище защищённых событий по `task_id` и агрегированных метрик без `task_id`."""

    def __init__(self, *, max_tasks: int = 1000) -> None:
        self._max_tasks = max_tasks
        self._events_by_task: dict[str | None, list[RouterAttemptEvent]] = {}
        self._http_attempts: Counter[tuple[str, str, str, str]] = Counter()
        self._logical_ops: Counter[tuple[str, str]] = Counter()
        self._responses_with_usage: Counter[tuple[str, str]] = Counter()
        self._accepted_results: Counter[tuple[str, str]] = Counter()
        self._rejected_results: Counter[tuple[str, str, str]] = Counter()
        self._indeterminate_attempts: Counter[tuple[str, str, str]] = Counter()
        self._skipped_operations: Counter[tuple[str, str]] = Counter()
        self._checkpoint_hits: Counter[tuple[str, str]] = Counter()
        self._prompt_tokens: Counter[tuple[str, str]] = Counter()
        self._output_tokens: Counter[tuple[str, str]] = Counter()
        self._pacing_acquires: Counter[tuple[str, str, str]] = Counter()
        self._pacing_wait_ms_sum: dict[tuple[str, str, str], float] = {}
        self._pacing_queue_depth_max: dict[str, int] = {}
        self._pacing_active_inflight_max: dict[str, int] = {}
        self._unconfigured_scopes: Counter[str] = Counter()
        self._estimated_input_tokens: Counter[tuple[str, str]] = Counter()
        self._provider_quota_signals: Counter[tuple[str, str, str]] = Counter()
        self._local_budget_blocks: Counter[tuple[str, str, str]] = Counter()
        self._render_routes: Counter[tuple[str, str]] = Counter()
        self._render_quality_signals: Counter[tuple[str, str, str]] = Counter()
        self._render_quality_escalations: Counter[tuple[str, str]] = Counter()

    def record(self, event: RouterAttemptEvent) -> None:
        bucket = self._events_by_task.get(event.task_id)
        if bucket is None:
            if len(self._events_by_task) >= self._max_tasks:
                oldest_key = next(iter(self._events_by_task))
                self._events_by_task.pop(oldest_key, None)
            bucket = []
            self._events_by_task[event.task_id] = bucket
        bucket.append(event)

        model = event.model or "unknown"
        if event.event_type == "router_http_attempt":
            reason = event.route_change_reason or "initial"
            self._http_attempts[(event.stage, model, event.outcome, reason)] += 1
        elif event.event_type == "operation_finished":
            self._logical_ops[(event.stage, event.outcome)] += 1
        elif event.event_type == "response_with_usage":
            self._responses_with_usage[(event.stage, model)] += 1
            self._prompt_tokens[(event.stage, model)] += int(event.prompt_tokens or 0)
            self._output_tokens[(event.stage, model)] += int(event.output_tokens or 0)
        elif event.event_type == "result_accepted":
            self._accepted_results[(event.stage, model)] += 1
        elif event.event_type == "result_rejected":
            self._rejected_results[(event.stage, model, event.outcome)] += 1
        elif event.event_type == "attempt_indeterminate":
            self._indeterminate_attempts[(event.stage, model, event.outcome)] += 1
        elif event.event_type == "operation_skipped":
            self._skipped_operations[(event.stage, event.outcome)] += 1
        elif event.event_type == "quota_cooldown":
            quota_kind = event.quota_kind or "unknown"
            if event.quota_source == "local_forecast":
                scope = event.quota_scope or "unknown"
                self._local_budget_blocks[(event.stage, scope, quota_kind)] += 1
            else:
                self._provider_quota_signals[(event.stage, model, quota_kind)] += 1
        elif event.event_type == "quota_pacing":
            scope = event.quota_scope or "unknown"
            key = (event.stage, scope, event.outcome)
            self._pacing_acquires[key] += 1
            self._pacing_wait_ms_sum[key] = round(
                self._pacing_wait_ms_sum.get(key, 0.0) + float(event.wait_ms or 0.0),
                3,
            )
            if event.outcome == "granted" and event.estimated_input_tokens:
                self._estimated_input_tokens[(event.stage, scope)] += int(
                    event.estimated_input_tokens
                )
            elif event.quota_source == "local_forecast" and event.outcome != "granted":
                self._local_budget_blocks[(event.stage, scope, event.outcome)] += 1
            if event.queue_depth is not None:
                self._pacing_queue_depth_max[scope] = max(
                    self._pacing_queue_depth_max.get(scope, 0), int(event.queue_depth)
                )
            if event.active_inflight is not None:
                self._pacing_active_inflight_max[scope] = max(
                    self._pacing_active_inflight_max.get(scope, 0), int(event.active_inflight)
                )
        elif event.event_type == "quota_limit_unconfigured":
            scope = event.quota_scope or "unknown"
            self._unconfigured_scopes[scope] += 1
        elif event.event_type == "checkpoint_hit":
            self._checkpoint_hits[(event.stage, model)] += 1
        elif event.event_type == "render_route_selected":
            complexity = event.route_change_reason or "unknown"
            self._render_routes[(event.outcome, complexity)] += 1
        elif event.event_type == "render_quality_signal":
            for sig in event.quality_signals or ("unspecified",):
                self._render_quality_signals[(model, sig, event.outcome)] += 1
            if event.outcome == "escalated_to_flash":
                primary_sig = event.quality_signals[0] if event.quality_signals else "quality"
                self._render_quality_escalations[(model, primary_sig)] += 1

    def events_for(self, task_id: str) -> tuple[RouterAttemptEvent, ...]:
        return tuple(self._events_by_task.get(task_id, ()))

    def all_events(self) -> tuple[RouterAttemptEvent, ...]:
        return tuple(ev for bucket in self._events_by_task.values() for ev in bucket)

    def summary_for(self, task_id: str) -> TaskAttemptSummary:
        events = self._events_by_task.get(task_id, ())
        stage_acc: dict[str, dict[str, Any]] = {}

        def _stage(stage_name: str) -> dict[str, Any]:
            return stage_acc.setdefault(
                stage_name,
                {
                    "logical_operations": 0,
                    "router_http_attempts": 0,
                    "responses_with_usage": 0,
                    "accepted_results": 0,
                    "rejected_results": 0,
                    "rejected_reasons": [],
                    "indeterminate_attempts": 0,
                    "skipped_operations": 0,
                    "skipped_reasons": [],
                    "checkpoint_hits": 0,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "sent_prompt_chars": 0,
                    "sent_prompt_bytes": 0,
                    "transcript_representations": set(),
                    "representation_fingerprints": set(),
                    "models_and_efforts": set(),
                    "pacing_wait_ms": 0.0,
                    "max_queue_depth": 0,
                    "max_active_inflight": 0,
                    "unconfigured_quota_scopes": set(),
                    "estimated_input_tokens": 0,
                    "provider_quota_events": 0,
                    "local_budget_blocks": 0,
                    "total_duration_ms": 0.0,
                    "render_sections_total": 0,
                    "render_lite_routed": 0,
                    "render_complex_routed": 0,
                    "render_quality_escalations": 0,
                    "quality_errors": 0,
                    "overload_errors": 0,
                },
            )

        for ev in events:
            st = _stage(ev.stage)
            if ev.transcript_representation:
                st["transcript_representations"].add(ev.transcript_representation)
            if ev.representation_fingerprint:
                st["representation_fingerprints"].add(ev.representation_fingerprint)
            if ev.event_type == "operation_started":
                st["logical_operations"] += 1
            elif ev.event_type == "router_http_attempt":
                st["router_http_attempts"] += 1
                st["sent_prompt_chars"] += int(ev.prompt_chars or 0)
                st["sent_prompt_bytes"] += int(ev.prompt_bytes or 0)
                if ev.model:
                    st["models_and_efforts"].add((ev.model, ev.effort))
                if ev.http_status in (429, 503) or ev.outcome in (
                    "rate_limited",
                    "upstream_error",
                ):
                    st["overload_errors"] += 1
            elif ev.event_type == "response_with_usage":
                st["responses_with_usage"] += 1
                st["prompt_tokens"] += int(ev.prompt_tokens or 0)
                st["output_tokens"] += int(ev.output_tokens or 0)
                if ev.model:
                    st["models_and_efforts"].add((ev.model, ev.effort))
            elif ev.event_type == "result_accepted":
                st["accepted_results"] += 1
            elif ev.event_type == "result_rejected":
                st["rejected_results"] += 1
                st["rejected_reasons"].append((ev.work_unit, ev.outcome))
            elif ev.event_type == "attempt_indeterminate":
                st["indeterminate_attempts"] += 1
            elif ev.event_type == "operation_skipped":
                st["skipped_operations"] += 1
                st["skipped_reasons"].append((ev.work_unit, ev.outcome))
            elif ev.event_type == "quota_cooldown":
                if ev.quota_source == "local_forecast":
                    st["local_budget_blocks"] += 1
                else:
                    st["provider_quota_events"] += 1
            elif ev.event_type == "quota_pacing":
                st["pacing_wait_ms"] = round(st["pacing_wait_ms"] + float(ev.wait_ms or 0.0), 3)
                if ev.outcome == "granted" and ev.estimated_input_tokens:
                    st["estimated_input_tokens"] += int(ev.estimated_input_tokens)
                elif ev.quota_source == "local_forecast" and ev.outcome != "granted":
                    st["local_budget_blocks"] += 1
                if ev.queue_depth is not None:
                    st["max_queue_depth"] = max(st["max_queue_depth"], int(ev.queue_depth))
                if ev.active_inflight is not None:
                    st["max_active_inflight"] = max(
                        st["max_active_inflight"], int(ev.active_inflight)
                    )
            elif ev.event_type == "quota_limit_unconfigured" and ev.quota_scope:
                st["unconfigured_quota_scopes"].add(ev.quota_scope)
            elif ev.event_type == "checkpoint_hit":
                st["checkpoint_hits"] += 1
                if ev.model:
                    st["models_and_efforts"].add((ev.model, ev.effort))
            elif ev.event_type == "render_route_selected":
                st["render_sections_total"] += 1
                if ev.outcome in ("lite_standalone", "lite_ordinary"):
                    st["render_lite_routed"] += 1
                elif ev.outcome == "flash_complex":
                    st["render_complex_routed"] += 1
            elif ev.event_type == "render_quality_signal":
                if ev.outcome == "escalated_to_flash":
                    st["render_quality_escalations"] += 1
                    st["quality_errors"] += 1
                elif ev.outcome == "rejected":
                    st["quality_errors"] += 1
            elif ev.event_type == "operation_finished":
                st["total_duration_ms"] = round(
                    st["total_duration_ms"] + float(ev.duration_ms or 0.0), 3
                )

        by_stage = {
            name: StageAttemptSummary(
                logical_operations=vals["logical_operations"],
                router_http_attempts=vals["router_http_attempts"],
                responses_with_usage=vals["responses_with_usage"],
                accepted_results=vals["accepted_results"],
                rejected_results=vals["rejected_results"],
                rejected_reasons=tuple(vals["rejected_reasons"]),
                indeterminate_attempts=vals["indeterminate_attempts"],
                skipped_operations=vals["skipped_operations"],
                skipped_reasons=tuple(vals["skipped_reasons"]),
                checkpoint_hits=vals["checkpoint_hits"],
                prompt_tokens=vals["prompt_tokens"],
                output_tokens=vals["output_tokens"],
                sent_prompt_chars=vals["sent_prompt_chars"],
                sent_prompt_bytes=vals["sent_prompt_bytes"],
                transcript_representations=tuple(sorted(vals["transcript_representations"])),
                representation_fingerprints=tuple(sorted(vals["representation_fingerprints"])),
                models_and_efforts=tuple(
                    sorted(vals["models_and_efforts"], key=lambda item: (item[0], item[1] or ""))
                ),
                pacing_wait_ms=vals["pacing_wait_ms"],
                max_queue_depth=vals["max_queue_depth"],
                max_active_inflight=vals["max_active_inflight"],
                unconfigured_quota_scopes=tuple(sorted(vals["unconfigured_quota_scopes"])),
                estimated_input_tokens=vals["estimated_input_tokens"],
                provider_quota_events=vals["provider_quota_events"],
                local_budget_blocks=vals["local_budget_blocks"],
                total_duration_ms=vals["total_duration_ms"],
                render_sections_total=vals["render_sections_total"],
                render_lite_routed=vals["render_lite_routed"],
                render_complex_routed=vals["render_complex_routed"],
                render_quality_escalations=vals["render_quality_escalations"],
                render_escalation_rate=(
                    round(vals["render_quality_escalations"] / vals["render_sections_total"], 4)
                    if vals["render_sections_total"] > 0
                    else 0.0
                ),
                render_lite_escalation_rate=(
                    round(vals["render_quality_escalations"] / vals["render_lite_routed"], 4)
                    if vals["render_lite_routed"] > 0
                    else 0.0
                ),
                quality_errors=vals["quality_errors"],
                overload_errors=vals["overload_errors"],
            )
            for name, vals in stage_acc.items()
        }
        all_reps = sorted({rep for s in by_stage.values() for rep in s.transcript_representations})
        all_fps = sorted({fp for s in by_stage.values() for fp in s.representation_fingerprints})
        all_me = sorted(
            {pair for s in by_stage.values() for pair in s.models_and_efforts},
            key=lambda item: (item[0], item[1] or ""),
        )
        all_unconf = sorted({sc for s in by_stage.values() for sc in s.unconfigured_quota_scopes})
        total_render_sections = sum(s.render_sections_total for s in by_stage.values())
        total_render_lite = sum(s.render_lite_routed for s in by_stage.values())
        total_render_escalations = sum(s.render_quality_escalations for s in by_stage.values())
        all_rejected_reasons = tuple(
            reason for s in by_stage.values() for reason in s.rejected_reasons
        )
        return TaskAttemptSummary(
            task_id=task_id,
            logical_operations=sum(s.logical_operations for s in by_stage.values()),
            router_http_attempts=sum(s.router_http_attempts for s in by_stage.values()),
            responses_with_usage=sum(s.responses_with_usage for s in by_stage.values()),
            accepted_results=sum(s.accepted_results for s in by_stage.values()),
            rejected_results=sum(s.rejected_results for s in by_stage.values()),
            rejected_reasons=all_rejected_reasons,
            indeterminate_attempts=sum(s.indeterminate_attempts for s in by_stage.values()),
            skipped_operations=sum(s.skipped_operations for s in by_stage.values()),
            checkpoint_hits=sum(s.checkpoint_hits for s in by_stage.values()),
            prompt_tokens=sum(s.prompt_tokens for s in by_stage.values()),
            output_tokens=sum(s.output_tokens for s in by_stage.values()),
            sent_prompt_chars=sum(s.sent_prompt_chars for s in by_stage.values()),
            sent_prompt_bytes=sum(s.sent_prompt_bytes for s in by_stage.values()),
            transcript_representations=tuple(all_reps),
            representation_fingerprints=tuple(all_fps),
            models_and_efforts=tuple(all_me),
            pacing_wait_ms=round(sum(s.pacing_wait_ms for s in by_stage.values()), 3),
            max_queue_depth=max((s.max_queue_depth for s in by_stage.values()), default=0),
            max_active_inflight=max((s.max_active_inflight for s in by_stage.values()), default=0),
            unconfigured_quota_scopes=tuple(all_unconf),
            estimated_input_tokens=sum(s.estimated_input_tokens for s in by_stage.values()),
            provider_quota_events=sum(s.provider_quota_events for s in by_stage.values()),
            local_budget_blocks=sum(s.local_budget_blocks for s in by_stage.values()),
            total_duration_ms=round(sum(s.total_duration_ms for s in by_stage.values()), 3),
            render_sections_total=total_render_sections,
            render_lite_routed=total_render_lite,
            render_complex_routed=sum(s.render_complex_routed for s in by_stage.values()),
            render_quality_escalations=total_render_escalations,
            render_escalation_rate=(
                round(total_render_escalations / total_render_sections, 4)
                if total_render_sections > 0
                else 0.0
            ),
            render_lite_escalation_rate=(
                round(total_render_escalations / total_render_lite, 4)
                if total_render_lite > 0
                else 0.0
            ),
            quality_errors=sum(s.quality_errors for s in by_stage.values()),
            overload_errors=sum(s.overload_errors for s in by_stage.values()),
            by_stage=by_stage,
        )

    def metrics_snapshot(self) -> RouterMetricsSnapshot:
        series: list[dict[str, Any]] = []
        for (stage, model, outcome, reason), value in sorted(self._http_attempts.items()):
            series.append(
                {
                    "metric": "router_http_attempts_total",
                    "labels": {
                        "stage": stage,
                        "model": model,
                        "outcome": outcome,
                        "route_change_reason": reason,
                    },
                    "value": value,
                }
            )
        for (stage, outcome), value in sorted(self._logical_ops.items()):
            series.append(
                {
                    "metric": "router_logical_operations_total",
                    "labels": {"stage": stage, "outcome": outcome},
                    "value": value,
                }
            )
        for (stage, model), value in sorted(self._responses_with_usage.items()):
            series.append(
                {
                    "metric": "router_responses_with_usage_total",
                    "labels": {"stage": stage, "model": model},
                    "value": value,
                }
            )
        for (stage, model), value in sorted(self._accepted_results.items()):
            series.append(
                {
                    "metric": "router_accepted_results_total",
                    "labels": {"stage": stage, "model": model},
                    "value": value,
                }
            )
        for (stage, model, outcome), value in sorted(self._rejected_results.items()):
            series.append(
                {
                    "metric": "router_rejected_results_total",
                    "labels": {"stage": stage, "model": model, "outcome": outcome},
                    "value": value,
                }
            )
        for (stage, model, outcome), value in sorted(self._indeterminate_attempts.items()):
            series.append(
                {
                    "metric": "router_indeterminate_attempts_total",
                    "labels": {"stage": stage, "model": model, "outcome": outcome},
                    "value": value,
                }
            )
        for (stage, reason), value in sorted(self._skipped_operations.items()):
            series.append(
                {
                    "metric": "router_skipped_operations_total",
                    "labels": {"stage": stage, "reason": reason},
                    "value": value,
                }
            )
        for (stage, model), value in sorted(self._checkpoint_hits.items()):
            series.append(
                {
                    "metric": "router_checkpoint_hits_total",
                    "labels": {"stage": stage, "model": model},
                    "value": value,
                }
            )
        for (stage, model), value in sorted(self._prompt_tokens.items()):
            series.append(
                {
                    "metric": "router_prompt_tokens_total",
                    "labels": {"stage": stage, "model": model},
                    "value": value,
                }
            )
        for (stage, model), value in sorted(self._output_tokens.items()):
            series.append(
                {
                    "metric": "router_output_tokens_total",
                    "labels": {"stage": stage, "model": model},
                    "value": value,
                }
            )
        for (stage, scope, outcome), value in sorted(self._pacing_acquires.items()):
            series.append(
                {
                    "metric": "quota_pacing_acquires_total",
                    "labels": {"stage": stage, "scope": scope, "outcome": outcome},
                    "value": value,
                }
            )
        for (stage, scope, outcome), value in sorted(self._pacing_wait_ms_sum.items()):
            series.append(
                {
                    "metric": "quota_pacing_wait_ms_total",
                    "labels": {"stage": stage, "scope": scope, "outcome": outcome},
                    "value": value,
                }
            )
        for scope, value in sorted(self._pacing_queue_depth_max.items()):
            series.append(
                {
                    "metric": "quota_pacing_queue_depth_max",
                    "labels": {"scope": scope},
                    "value": value,
                }
            )
        for scope, value in sorted(self._pacing_active_inflight_max.items()):
            series.append(
                {
                    "metric": "quota_pacing_active_inflight_max",
                    "labels": {"scope": scope},
                    "value": value,
                }
            )
        for scope, value in sorted(self._unconfigured_scopes.items()):
            series.append(
                {
                    "metric": "quota_limit_unconfigured_total",
                    "labels": {"scope": scope},
                    "value": value,
                }
            )
        for (stage, scope), value in sorted(self._estimated_input_tokens.items()):
            series.append(
                {
                    "metric": "quota_local_estimated_input_tokens_total",
                    "labels": {"stage": stage, "scope": scope},
                    "value": value,
                }
            )
        for (stage, model, quota_kind), value in sorted(self._provider_quota_signals.items()):
            series.append(
                {
                    "metric": "quota_provider_signals_total",
                    "labels": {"stage": stage, "model": model, "quota_kind": quota_kind},
                    "value": value,
                }
            )
        for (stage, scope, reason), value in sorted(self._local_budget_blocks.items()):
            series.append(
                {
                    "metric": "quota_local_budget_blocks_total",
                    "labels": {"stage": stage, "scope": scope, "reason": reason},
                    "value": value,
                }
            )
        for (route, complexity), value in sorted(self._render_routes.items()):
            series.append(
                {
                    "metric": "render_route_selected_total",
                    "labels": {"route": route, "complexity": complexity},
                    "value": value,
                }
            )
        for (model, signal, outcome), value in sorted(self._render_quality_signals.items()):
            series.append(
                {
                    "metric": "render_quality_signals_total",
                    "labels": {"model": model, "signal": signal, "outcome": outcome},
                    "value": value,
                }
            )
        for (from_model, reason), value in sorted(self._render_quality_escalations.items()):
            series.append(
                {
                    "metric": "render_quality_escalations_total",
                    "labels": {"from_model": from_model, "reason": reason},
                    "value": value,
                }
            )
        return RouterMetricsSnapshot(_series=tuple(series))


_current_task_id: ContextVar[str | None] = ContextVar("llm_telemetry_task_id", default=None)
_current_sink: ContextVar[RouterTelemetrySink | None] = ContextVar(
    "llm_telemetry_sink", default=None
)
_current_operation: ContextVar[ActiveOperation | None] = ContextVar(
    "llm_telemetry_operation", default=None
)


def current_task_id() -> str | None:
    return _current_task_id.get()


def current_telemetry_sink() -> RouterTelemetrySink | None:
    return _current_sink.get()


def current_operation() -> ActiveOperation | None:
    return _current_operation.get()


class ActiveOperation:
    """Состояние одной логической LLM-операции (может включать повторы и schema repair)."""

    def __init__(
        self,
        *,
        stage: str,
        work_unit: str,
        task_id: str | None = None,
        sink: RouterTelemetrySink | None = None,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
        operation_id: str | None = None,
        optional: bool = False,
        transcript_representation: str | None = None,
        representation_fingerprint: str | None = None,
    ) -> None:
        self.operation_id = operation_id or uuid4().hex[:16]
        self.task_id = task_id if task_id is not None else _current_task_id.get()
        self.stage = _safe_token(stage)
        self.work_unit = _safe_token(work_unit)
        self.optional = optional
        self.transcript_representation = (
            _safe_token(transcript_representation) if transcript_representation else None
        )
        self.representation_fingerprint = (
            _safe_token(representation_fingerprint) if representation_fingerprint else None
        )
        self.prompt_chars: int | None = None
        self.prompt_bytes: int | None = None
        self.effort: str | None = None
        self._sink = sink
        self._clock = clock or time.monotonic
        self._wall_clock = wall_clock or time.time
        self.started_monotonic = self._clock()
        self.max_attempts: int | None = None
        self.attempts_used: int = 0
        self.deadline_monotonic: float | None = None
        self.schema_repairs_used: int = 0
        self.attempt: int = 0
        self.http_attempt: int = 0
        self.attempt_http_sends: int = 0
        self.current_model: str | None = None
        self.requested_model: str | None = None
        self.next_route_change_reason: str | None = None
        self.transport_recorded_current: bool = False
        self.indeterminate_recorded_current: bool = False
        self.has_response_with_usage: bool = False
        self.has_response_for_current_attempt: bool = False
        self.accepted: bool = False
        self.rejected: bool = False
        self._rejected_current: bool = False
        self.last_outcome: str = "in_progress"

    def ensure_budget(
        self,
        *,
        max_attempts: int,
        deadline_s: float,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """Зафиксировать бюджет попыток и срок операции ровно один раз.

        Смена модели, ошибка внутри HTTP 200 и schema repair в рамках той же
        операции не обнуляют счётчик попыток и не продлевают срок.
        """
        if clock is not None:
            self._clock = clock
        if self.max_attempts is None:
            self.max_attempts = max(1, int(max_attempts))
        if self.deadline_monotonic is None:
            self.deadline_monotonic = self._clock() + float(deadline_s)

    @property
    def remaining_attempts(self) -> int | None:
        if self.max_attempts is None:
            return None
        return max(0, self.max_attempts - self.attempts_used)

    def remaining_seconds(self, now: float | None = None) -> float | None:
        if self.deadline_monotonic is None:
            return None
        current = self._clock() if now is None else now
        return self.deadline_monotonic - current

    def consume_attempt(self) -> int:
        """Списать одну попытку непосредственно перед реальной отправкой."""
        self.attempts_used += 1
        return self.attempts_used

    def can_repair_schema(self) -> bool:
        """Единственное исправление схемы разрешено при остатке бюджета и срока."""
        if self.schema_repairs_used >= 1:
            return False
        if self.remaining_attempts is not None and self.remaining_attempts <= 0:
            return False
        remaining = self.remaining_seconds()
        return not (remaining is not None and remaining <= 0)

    def consume_schema_repair(self) -> None:
        self.schema_repairs_used += 1

    def set_request_metadata(
        self,
        *,
        prompt_chars: int | None = None,
        prompt_bytes: int | None = None,
        effort: str | None = None,
    ) -> None:
        if prompt_chars is not None:
            self.prompt_chars = int(prompt_chars)
        if prompt_bytes is not None:
            self.prompt_bytes = int(prompt_bytes)
        if effort is not None:
            self.effort = _safe_token(effort)

    def resolve_sink(
        self, fallback: RouterTelemetrySink | None = None
    ) -> RouterTelemetrySink | None:
        return self._sink or _current_sink.get() or fallback

    def attach_sink(self, sink: RouterTelemetrySink | None) -> None:
        if self._sink is None and sink is not None:
            self._sink = sink

    def emit(
        self,
        event: RouterAttemptEvent,
        *,
        fallback_sink: RouterTelemetrySink | None = None,
    ) -> None:
        sink = self.resolve_sink(fallback_sink)
        if sink is not None:
            sink.record(event)

    def begin_attempt(self, attempt: int, model: str) -> None:
        self.attempt += 1
        token = _safe_token(model)
        self.current_model = token
        self.requested_model = token
        self.attempt_http_sends = 0
        self.transport_recorded_current = False
        self.indeterminate_recorded_current = False
        self.has_response_for_current_attempt = False
        self._rejected_current = False

    def set_next_route_change_reason(self, reason: str | None) -> None:
        self.next_route_change_reason = _safe_token(reason) if reason else None

    def record_http_attempt(
        self,
        *,
        model: str | None,
        http_status: int | None,
        outcome: str,
        duration_ms: float | None,
        indeterminate: bool = False,
        from_transport: bool = False,
        fallback_sink: RouterTelemetrySink | None = None,
    ) -> None:
        self.http_attempt += 1
        self.attempt_http_sends += 1
        if from_transport:
            self.transport_recorded_current = True
        if self.attempt_http_sends > 1:
            reason = "sdk_retry"
        else:
            reason = self.next_route_change_reason
            self.next_route_change_reason = None
        resolved_model = _safe_token(model or self.current_model)
        self.current_model = resolved_model
        self.last_outcome = _safe_token(outcome)
        ts = self._wall_clock()
        self.emit(
            RouterAttemptEvent(
                event_type="router_http_attempt",
                operation_id=self.operation_id,
                task_id=self.task_id,
                stage=self.stage,
                work_unit=self.work_unit,
                timestamp=ts,
                model=resolved_model,
                attempt=max(self.attempt, 1),
                http_attempt=self.http_attempt,
                http_status=http_status,
                duration_ms=duration_ms,
                outcome=self.last_outcome,
                route_change_reason=reason,
                prompt_chars=self.prompt_chars,
                prompt_bytes=self.prompt_bytes,
                effort=self.effort,
                transcript_representation=self.transcript_representation,
                representation_fingerprint=self.representation_fingerprint,
                indeterminate=indeterminate,
            ),
            fallback_sink=fallback_sink,
        )
        if indeterminate:
            self.indeterminate_recorded_current = True
            self.emit(
                RouterAttemptEvent(
                    event_type="attempt_indeterminate",
                    operation_id=self.operation_id,
                    task_id=self.task_id,
                    stage=self.stage,
                    work_unit=self.work_unit,
                    timestamp=ts,
                    model=resolved_model,
                    attempt=max(self.attempt, 1),
                    http_attempt=self.http_attempt,
                    http_status=http_status,
                    duration_ms=duration_ms,
                    outcome=self.last_outcome,
                    route_change_reason=reason,
                    prompt_chars=self.prompt_chars,
                    prompt_bytes=self.prompt_bytes,
                    effort=self.effort,
                    transcript_representation=self.transcript_representation,
                    representation_fingerprint=self.representation_fingerprint,
                    indeterminate=True,
                ),
                fallback_sink=fallback_sink,
            )

    def mark_indeterminate(
        self,
        reason: str,
        *,
        model: str | None = None,
        duration_ms: float | None = None,
        fallback_sink: RouterTelemetrySink | None = None,
    ) -> None:
        """Зафиксировать неопределённый исход, если обрыв случился после получения заголовков."""
        if self.indeterminate_recorded_current:
            return
        self.indeterminate_recorded_current = True
        resolved_model = _safe_token(model or self.current_model)
        self.last_outcome = _safe_token(reason)
        self.emit(
            RouterAttemptEvent(
                event_type="attempt_indeterminate",
                operation_id=self.operation_id,
                task_id=self.task_id,
                stage=self.stage,
                work_unit=self.work_unit,
                timestamp=self._wall_clock(),
                model=resolved_model,
                attempt=max(self.attempt, 1),
                http_attempt=self.http_attempt,
                duration_ms=duration_ms,
                outcome=self.last_outcome,
                indeterminate=True,
            ),
            fallback_sink=fallback_sink,
        )

    def record_response_with_usage(
        self,
        *,
        model: str,
        prompt_tokens: int,
        output_tokens: int,
        fallback_sink: RouterTelemetrySink | None = None,
    ) -> None:
        self.has_response_with_usage = True
        self.has_response_for_current_attempt = True
        self.last_outcome = "ok"
        resolved_model = _safe_token(model)
        self.current_model = resolved_model
        self.emit(
            RouterAttemptEvent(
                event_type="response_with_usage",
                operation_id=self.operation_id,
                task_id=self.task_id,
                stage=self.stage,
                work_unit=self.work_unit,
                timestamp=self._wall_clock(),
                model=resolved_model,
                attempt=max(self.attempt, 1),
                http_attempt=self.http_attempt,
                http_status=200,
                outcome="ok",
                prompt_tokens=int(prompt_tokens),
                output_tokens=int(output_tokens),
                effort=self.effort,
                transcript_representation=self.transcript_representation,
                representation_fingerprint=self.representation_fingerprint,
                has_usage=True,
            ),
            fallback_sink=fallback_sink,
        )

    def accept(self, *, fallback_sink: RouterTelemetrySink | None = None) -> None:
        if self.accepted:
            return
        self.accepted = True
        self.last_outcome = "accepted"
        self.emit(
            RouterAttemptEvent(
                event_type="result_accepted",
                operation_id=self.operation_id,
                task_id=self.task_id,
                stage=self.stage,
                work_unit=self.work_unit,
                timestamp=self._wall_clock(),
                model=self.current_model,
                attempt=max(self.attempt, 1),
                http_attempt=self.http_attempt,
                outcome="accepted",
                effort=self.effort,
                result_accepted=True,
            ),
            fallback_sink=fallback_sink,
        )

    def record_quota_cooldown(
        self,
        *,
        model: str | None,
        quota_kind: str,
        retry_after_s: float,
        next_available_at: float | None = None,
        outcome: str = "cooldown_applied",
        quota_source: str = "provider",
        quota_scope: str | None = None,
        estimated_input_tokens: int | None = None,
        effective_tpm: int | None = None,
        daily_requests_used: int | None = None,
        daily_requests_limit: int | None = None,
        fallback_sink: RouterTelemetrySink | None = None,
    ) -> None:
        resolved_model = (
            _safe_token(model or self.current_model) if (model or self.current_model) else None
        )
        self.emit(
            RouterAttemptEvent(
                event_type="quota_cooldown",
                operation_id=self.operation_id,
                task_id=self.task_id,
                stage=self.stage,
                work_unit=self.work_unit,
                timestamp=self._wall_clock(),
                model=resolved_model,
                attempt=self.attempt,
                http_attempt=self.http_attempt,
                outcome=_safe_token(outcome),
                quota_kind=_safe_token(quota_kind),
                retry_after_s=round(max(0.0, float(retry_after_s)), 3),
                next_available_at=next_available_at,
                quota_scope=_safe_token(quota_scope) if quota_scope else None,
                estimated_input_tokens=estimated_input_tokens,
                quota_source=_safe_token(quota_source),
                effective_tpm=effective_tpm,
                daily_requests_used=daily_requests_used,
                daily_requests_limit=daily_requests_limit,
            ),
            fallback_sink=fallback_sink,
        )

    def record_quota_pacing(
        self,
        *,
        model: str | None,
        quota_scope: str,
        wait_ms: float,
        queue_depth: int,
        active_inflight: int,
        outcome: str = "granted",
        estimated_input_tokens: int | None = None,
        priority: str | None = None,
        quota_source: str = "local_forecast",
        tpm_window_used: int | None = None,
        effective_tpm: int | None = None,
        daily_requests_used: int | None = None,
        daily_requests_limit: int | None = None,
        fallback_sink: RouterTelemetrySink | None = None,
    ) -> None:
        resolved_model = (
            _safe_token(model or self.current_model) if (model or self.current_model) else None
        )
        self.emit(
            RouterAttemptEvent(
                event_type="quota_pacing",
                operation_id=self.operation_id,
                task_id=self.task_id,
                stage=self.stage,
                work_unit=self.work_unit,
                timestamp=self._wall_clock(),
                model=resolved_model,
                attempt=self.attempt,
                http_attempt=self.http_attempt,
                outcome=_safe_token(outcome),
                quota_scope=_safe_token(quota_scope),
                wait_ms=round(max(0.0, float(wait_ms)), 3),
                queue_depth=max(0, int(queue_depth)),
                active_inflight=max(0, int(active_inflight)),
                estimated_input_tokens=estimated_input_tokens,
                priority=_safe_token(priority) if priority else None,
                quota_source=_safe_token(quota_source),
                tpm_window_used=tpm_window_used,
                effective_tpm=effective_tpm,
                daily_requests_used=daily_requests_used,
                daily_requests_limit=daily_requests_limit,
            ),
            fallback_sink=fallback_sink,
        )

    def record_unconfigured_quota_scope(
        self,
        *,
        model: str | None,
        quota_scope: str,
        unconfigured_dimensions: tuple[str, ...] = (),
        fallback_sink: RouterTelemetrySink | None = None,
    ) -> None:
        resolved_model = (
            _safe_token(model or self.current_model) if (model or self.current_model) else None
        )
        self.emit(
            RouterAttemptEvent(
                event_type="quota_limit_unconfigured",
                operation_id=self.operation_id,
                task_id=self.task_id,
                stage=self.stage,
                work_unit=self.work_unit,
                timestamp=self._wall_clock(),
                model=resolved_model,
                attempt=self.attempt,
                http_attempt=self.http_attempt,
                outcome="unconfigured",
                quota_scope=_safe_token(quota_scope),
                quota_source="local_forecast",
                unconfigured_dimensions=tuple(_safe_token(d) for d in unconfigured_dimensions),
            ),
            fallback_sink=fallback_sink,
        )

    def record_render_route(
        self,
        *,
        route: str,
        model: str | None,
        effort: str | None,
        complexity: str,
        complexity_signals: tuple[str, ...] = (),
        fallback_sink: RouterTelemetrySink | None = None,
    ) -> None:
        self.emit(
            RouterAttemptEvent(
                event_type="render_route_selected",
                operation_id=self.operation_id,
                task_id=self.task_id,
                stage=self.stage,
                work_unit=self.work_unit,
                timestamp=self._wall_clock(),
                model=_safe_token(model) if model else None,
                effort=_safe_token(effort) if effort else None,
                outcome=_safe_token(route),
                route_change_reason=_safe_token(complexity),
                complexity_signals=tuple(_safe_token(s) for s in complexity_signals),
            ),
            fallback_sink=fallback_sink,
        )

    def record_render_quality_signal(
        self,
        *,
        model: str | None,
        outcome: str,
        quality_signals: tuple[str, ...] = (),
        fallback_sink: RouterTelemetrySink | None = None,
    ) -> None:
        self.emit(
            RouterAttemptEvent(
                event_type="render_quality_signal",
                operation_id=self.operation_id,
                task_id=self.task_id,
                stage=self.stage,
                work_unit=self.work_unit,
                timestamp=self._wall_clock(),
                model=_safe_token(model or self.current_model),
                attempt=max(self.attempt, 1),
                http_attempt=self.http_attempt,
                outcome=_safe_token(outcome),
                quality_signals=tuple(_safe_token(s) for s in quality_signals),
            ),
            fallback_sink=fallback_sink,
        )

    def reject(
        self,
        outcome: str = "schema_error",
        *,
        fallback_sink: RouterTelemetrySink | None = None,
    ) -> None:
        self.rejected = True
        self._rejected_current = True
        self.last_outcome = _safe_token(outcome)
        self.emit(
            RouterAttemptEvent(
                event_type="result_rejected",
                operation_id=self.operation_id,
                task_id=self.task_id,
                stage=self.stage,
                work_unit=self.work_unit,
                timestamp=self._wall_clock(),
                model=self.current_model,
                attempt=max(self.attempt, 1),
                http_attempt=self.http_attempt,
                outcome=self.last_outcome,
                effort=self.effort,
                result_accepted=False,
            ),
            fallback_sink=fallback_sink,
        )


def record_skipped_operation(
    *,
    stage: str,
    work_unit: str,
    reason: str,
    task_id: str | None = None,
    sink: RouterTelemetrySink | None = None,
    wall_clock: Callable[[], float] | None = None,
) -> None:
    """Зафиксировать пропуск опциональной LLM-операции и его причину в диагностике."""
    resolved_sink = sink or _current_sink.get()
    if resolved_sink is None:
        return
    resolved_task_id = task_id if task_id is not None else _current_task_id.get()
    ts = (wall_clock or time.time)()
    resolved_sink.record(
        RouterAttemptEvent(
            event_type="operation_skipped",
            operation_id=uuid4().hex[:16],
            task_id=resolved_task_id,
            stage=_safe_token(stage),
            work_unit=_safe_token(work_unit),
            timestamp=ts,
            outcome=_safe_token(reason),
        )
    )


def record_checkpoint_hit(
    *,
    stage: str,
    work_unit: str,
    model: str | None = None,
    effort: str | None = None,
    outcome: str = "checkpoint_hit",
    transcript_representation: str | None = None,
    representation_fingerprint: str | None = None,
    task_id: str | None = None,
    sink: RouterTelemetrySink | None = None,
    wall_clock: Callable[[], float] | None = None,
) -> None:
    """Зафиксировать попадание в чекпоинт без HTTP-отправки к маршрутизатору."""
    resolved_sink = sink or _current_sink.get()
    if resolved_sink is None:
        return
    resolved_task_id = task_id if task_id is not None else _current_task_id.get()
    ts = (wall_clock or time.time)()
    resolved_sink.record(
        RouterAttemptEvent(
            event_type="checkpoint_hit",
            operation_id=uuid4().hex[:16],
            task_id=resolved_task_id,
            stage=_safe_token(stage),
            work_unit=_safe_token(work_unit),
            timestamp=ts,
            model=_safe_token(model) if model else None,
            effort=_safe_token(effort) if effort else None,
            outcome=_safe_token(outcome),
            transcript_representation=(
                _safe_token(transcript_representation) if transcript_representation else None
            ),
            representation_fingerprint=(
                _safe_token(representation_fingerprint) if representation_fingerprint else None
            ),
            result_accepted=True,
        )
    )


def record_indeterminate_outcome(
    *,
    stage: str,
    work_unit: str,
    outcome: str,
    model: str | None = None,
    effort: str | None = None,
    transcript_representation: str | None = None,
    representation_fingerprint: str | None = None,
    task_id: str | None = None,
    sink: RouterTelemetrySink | None = None,
    wall_clock: Callable[[], float] | None = None,
) -> None:
    """Зафиксировать неопределённый исход единицы (ответ потерян до долговечной фиксации)."""
    resolved_sink = sink or _current_sink.get()
    if resolved_sink is None:
        return
    resolved_task_id = task_id if task_id is not None else _current_task_id.get()
    ts = (wall_clock or time.time)()
    resolved_sink.record(
        RouterAttemptEvent(
            event_type="attempt_indeterminate",
            operation_id=uuid4().hex[:16],
            task_id=resolved_task_id,
            stage=_safe_token(stage),
            work_unit=_safe_token(work_unit),
            timestamp=ts,
            model=_safe_token(model) if model else None,
            effort=_safe_token(effort) if effort else None,
            outcome=_safe_token(outcome),
            transcript_representation=(
                _safe_token(transcript_representation) if transcript_representation else None
            ),
            representation_fingerprint=(
                _safe_token(representation_fingerprint) if representation_fingerprint else None
            ),
            indeterminate=True,
        )
    )


def skip_reason_for(error: Exception) -> str:
    """Единая классификация причины пропуска опциональных операций по ошибке LLM."""
    if isinstance(error, LlmCallError) and error.outcome:
        return error.outcome
    if (
        isinstance(error, (openai.AuthenticationError, openai.PermissionDeniedError))
        or type(error).__name__ == "ByokPolicyViolationError"
    ):
        return "auth_error"
    return "llm_unavailable"


@contextmanager
def bind_task_telemetry(
    task_id: str | None,
    sink: RouterTelemetrySink | None = None,
) -> Iterator[None]:
    """Привязать `task_id` и приёмник телеметрии к текущему asyncio-контексту."""
    task_token = _current_task_id.set(task_id)
    sink_token = _current_sink.set(sink) if sink is not None else None
    try:
        yield
    finally:
        if sink_token is not None:
            _current_sink.reset(sink_token)
        _current_task_id.reset(task_token)


@contextmanager
def llm_operation(
    stage: str,
    work_unit: str,
    *,
    sink: RouterTelemetrySink | None = None,
    clock: Callable[[], float] | None = None,
    wall_clock: Callable[[], float] | None = None,
    optional: bool = False,
    transcript_representation: str | None = None,
    representation_fingerprint: str | None = None,
) -> Iterator[ActiveOperation]:
    """Контекст одной логической LLM-операции (собирает попытки, usage и исход)."""
    op = ActiveOperation(
        stage=stage,
        work_unit=work_unit,
        sink=sink,
        clock=clock,
        wall_clock=wall_clock,
        optional=optional,
        transcript_representation=transcript_representation,
        representation_fingerprint=representation_fingerprint,
    )
    token = _current_operation.set(op)
    op.emit(
        RouterAttemptEvent(
            event_type="operation_started",
            operation_id=op.operation_id,
            task_id=op.task_id,
            stage=op.stage,
            work_unit=op.work_unit,
            timestamp=op._wall_clock(),
            outcome="started",
            transcript_representation=op.transcript_representation,
            representation_fingerprint=op.representation_fingerprint,
        )
    )
    failed = False
    cancelled = False
    try:
        yield op
    except asyncio.CancelledError:
        cancelled = True
        raise
    except BaseException as exc:
        failed = True
        if not op.accepted and not op._rejected_current:
            if isinstance(exc, json.JSONDecodeError):
                op.reject("invalid_json")
            elif op.has_response_with_usage and isinstance(
                exc, (ValueError, KeyError, TypeError, LlmOutputError)
            ):
                op.reject("schema_error")
        raise
    finally:
        duration_ms = round((op._clock() - op.started_monotonic) * 1000.0, 3)
        if op.accepted:
            final_outcome = "accepted"
        elif op._rejected_current:
            final_outcome = "rejected"
        elif cancelled:
            final_outcome = "cancelled"
        elif failed:
            final_outcome = "failed"
        else:
            final_outcome = op.last_outcome
        op.emit(
            RouterAttemptEvent(
                event_type="operation_finished",
                operation_id=op.operation_id,
                task_id=op.task_id,
                stage=op.stage,
                work_unit=op.work_unit,
                timestamp=op._wall_clock(),
                model=op.current_model,
                attempt=op.attempt,
                http_attempt=op.http_attempt,
                duration_ms=duration_ms,
                outcome=final_outcome,
                prompt_chars=op.prompt_chars,
                prompt_bytes=op.prompt_bytes,
                effort=op.effort,
                transcript_representation=op.transcript_representation,
                representation_fingerprint=op.representation_fingerprint,
                has_usage=op.has_response_with_usage,
                result_accepted=(
                    True if op.accepted else (False if op._rejected_current else None)
                ),
            )
        )
        _current_operation.reset(token)


def _extract_model_from_request(request: httpx.Request) -> str | None:
    """Безопасно извлечь только строковое поле `model` из JSON-тела запроса."""
    try:
        raw_content = request.content
        if not raw_content:
            return None
        parsed = json.loads(raw_content.decode("utf-8"))
        if isinstance(parsed, dict):
            model = parsed.get("model")
            if isinstance(model, str):
                return model
    except Exception:
        return None
    return None


try:
    import httpx2 as _httpx2  # type: ignore[import-not-found]
except ImportError:
    _httpx2 = None

_USES_HTTPX2 = bool(
    _httpx2 is not None
    and hasattr(openai, "DefaultAsyncHttpxClient")
    and issubclass(openai.DefaultAsyncHttpxClient, _httpx2.AsyncClient)
)
_ASYNC_BASE_TRANSPORT: type[Any] = (
    _httpx2.AsyncBaseTransport if _USES_HTTPX2 else httpx.AsyncBaseTransport
)
_TIMEOUT_ERRORS: tuple[type[BaseException], ...] = (
    (httpx.TimeoutException, _httpx2.TimeoutException)
    if _httpx2 is not None
    else (httpx.TimeoutException,)
)
_HTTP_ERRORS: tuple[type[BaseException], ...] = (
    (httpx.HTTPError, _httpx2.HTTPError) if _httpx2 is not None else (httpx.HTTPError,)
)


class AttemptTrackingTransport(_ASYNC_BASE_TRANSPORT):  # type: ignore[misc]
    """Обёртка над httpx-транспортом: фиксирует каждую реальную HTTP-отправку к OpenRouter.

    Срабатывает ниже уровня `openai.AsyncOpenAI`, поэтому учитывает в том числе
    внутренние повторы SDK (`max_retries > 0`). Совместима с `openai` 2.x (`httpx`)
    и `openai` 3.x (`httpx2`).
    """

    def __init__(
        self,
        inner: Any,
        *,
        telemetry: RouterTelemetrySink | None = None,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
    ) -> None:
        self._inner = inner
        self._telemetry = telemetry
        self._clock = clock or time.monotonic
        self._wall_clock = wall_clock or time.time

    async def handle_async_request(self, request: Any) -> Any:
        op = _current_operation.get()
        started = self._clock()
        model = (op.current_model if op is not None else None) or _extract_model_from_request(
            request
        )
        adapt_httpx_to_httpx2 = bool(
            _httpx2 is not None
            and isinstance(request, _httpx2.Request)
            and isinstance(self._inner, httpx.AsyncBaseTransport)
        )
        inner_request = request
        if adapt_httpx_to_httpx2:
            raw_body = await request.aread()
            inner_request = httpx.Request(
                method=request.method,
                url=str(request.url),
                headers=list(request.headers.raw),
                content=raw_body,
            )
        response: Any = None
        try:
            response = await self._inner.handle_async_request(inner_request)
            headers = getattr(response, "headers", None)
            content_type = ""
            if headers is not None and hasattr(headers, "get"):
                content_type = str(
                    headers.get("content-type") or headers.get("Content-Type") or ""
                ).lower()
            if "text/event-stream" not in content_type and hasattr(response, "aread"):
                await response.aread()
        except _TIMEOUT_ERRORS as exc:
            status_code = getattr(response, "status_code", None)
            if response is not None and hasattr(response, "aclose"):
                with suppress(Exception):
                    await response.aclose()
            duration_ms = round((self._clock() - started) * 1000.0, 3)
            self._record_attempt(
                op=op,
                model=model,
                http_status=status_code,
                outcome="timeout",
                duration_ms=duration_ms,
                indeterminate=True,
            )
            if adapt_httpx_to_httpx2 and isinstance(exc, httpx.TimeoutException):
                raise _httpx2.ReadTimeout(str(exc), request=request) from exc
            raise
        except _HTTP_ERRORS as exc:
            status_code = getattr(response, "status_code", None)
            if response is not None and hasattr(response, "aclose"):
                with suppress(Exception):
                    await response.aclose()
            duration_ms = round((self._clock() - started) * 1000.0, 3)
            self._record_attempt(
                op=op,
                model=model,
                http_status=status_code,
                outcome="network_error",
                duration_ms=duration_ms,
                indeterminate=True,
            )
            if adapt_httpx_to_httpx2 and isinstance(exc, httpx.HTTPError):
                raise _httpx2.ConnectError(str(exc), request=request) from exc
            raise
        except asyncio.CancelledError:
            status_code = getattr(response, "status_code", None)
            if response is not None and hasattr(response, "aclose"):
                with suppress(Exception):
                    await response.aclose()
            duration_ms = round((self._clock() - started) * 1000.0, 3)
            self._record_attempt(
                op=op,
                model=model,
                http_status=status_code,
                outcome="cancelled",
                duration_ms=duration_ms,
                indeterminate=True,
            )
            raise

        if (
            adapt_httpx_to_httpx2
            and isinstance(response, httpx.Response)
            and not isinstance(response, _httpx2.Response)
        ):
            resp_body = await response.aread()
            response = _httpx2.Response(
                status_code=response.status_code,
                headers=list(response.headers.raw),
                content=resp_body,
                request=request,
            )

        duration_ms = round((self._clock() - started) * 1000.0, 3)
        self._record_attempt(
            op=op,
            model=model,
            http_status=response.status_code,
            outcome=_classify_http_status(response.status_code),
            duration_ms=duration_ms,
            indeterminate=(response.status_code == 504),
        )
        return response

    def _record_attempt(
        self,
        *,
        op: ActiveOperation | None,
        model: str | None,
        http_status: int | None,
        outcome: str,
        duration_ms: float,
        indeterminate: bool,
    ) -> None:
        if op is not None:
            op.attach_sink(self._telemetry)
            op.record_http_attempt(
                model=model,
                http_status=http_status,
                outcome=outcome,
                duration_ms=duration_ms,
                indeterminate=indeterminate,
                from_transport=True,
                fallback_sink=self._telemetry,
            )
            return

        sink = _current_sink.get() or self._telemetry
        if sink is None:
            return
        task_id = _current_task_id.get()
        op_id = uuid4().hex[:16]
        ts = self._wall_clock()
        resolved_model = _safe_token(model)
        sink.record(
            RouterAttemptEvent(
                event_type="router_http_attempt",
                operation_id=op_id,
                task_id=task_id,
                stage="unknown",
                work_unit="direct",
                timestamp=ts,
                model=resolved_model,
                attempt=1,
                http_attempt=1,
                http_status=http_status,
                duration_ms=duration_ms,
                outcome=_safe_token(outcome),
                indeterminate=indeterminate,
            )
        )
        if indeterminate:
            sink.record(
                RouterAttemptEvent(
                    event_type="attempt_indeterminate",
                    operation_id=op_id,
                    task_id=task_id,
                    stage="unknown",
                    work_unit="direct",
                    timestamp=ts,
                    model=resolved_model,
                    attempt=1,
                    http_attempt=1,
                    http_status=http_status,
                    duration_ms=duration_ms,
                    outcome=_safe_token(outcome),
                    indeterminate=True,
                )
            )

    async def aclose(self) -> None:
        await self._inner.aclose()


def build_openrouter_http_client(
    transport: httpx.AsyncBaseTransport | None = None,
    *,
    telemetry: RouterTelemetrySink | None = None,
    clock: Callable[[], float] | None = None,
    wall_clock: Callable[[], float] | None = None,
    **client_kwargs: Any,
) -> httpx.AsyncClient:
    """Собрать `DefaultAsyncHttpxClient` для `AsyncOpenAI` с учётом всех HTTP-попыток.

    Сохраняет дефолты SDK (`follow_redirects=True`, `DEFAULT_CONNECTION_LIMITS` и
    системные прокси из окружения при `transport=None`).
    """
    if transport is not None:
        tracked = AttemptTrackingTransport(
            transport,
            telemetry=telemetry,
            clock=clock,
            wall_clock=wall_clock,
        )
        return openai.DefaultAsyncHttpxClient(transport=tracked, **client_kwargs)

    client = openai.DefaultAsyncHttpxClient(**client_kwargs)
    client._transport = AttemptTrackingTransport(
        client._transport,
        telemetry=telemetry,
        clock=clock,
        wall_clock=wall_clock,
    )
    for pattern, mounted in list(client._mounts.items()):
        if mounted is not None:
            client._mounts[pattern] = AttemptTrackingTransport(
                mounted,
                telemetry=telemetry,
                clock=clock,
                wall_clock=wall_clock,
            )
    return client


@dataclass(frozen=True)
class SentTextComparison:
    """Сравнение фактически отправленного объёма текста (символы и UTF-8 байты)."""

    baseline_chars: int
    candidate_chars: int
    saved_chars: int
    saved_chars_pct: float
    baseline_bytes: int
    candidate_bytes: int
    saved_bytes: int
    saved_bytes_pct: float


@dataclass(frozen=True)
class TokenUsageComparison:
    """Сравнение измеренных входных токенов из usage (отдельно от объёма текста)."""

    baseline_tokens: int
    candidate_tokens: int
    saved_tokens: int
    saved_tokens_pct: float
    is_live_measurement: bool


@dataclass(frozen=True)
class StageRepresentationComparison:
    stage: str
    same_model_and_effort: bool
    sent_text: SentTextComparison
    measured_prompt_tokens: TokenUsageComparison | None


@dataclass(frozen=True)
class RepresentationComparison:
    """Сравнение исходного и компактного прогона при одной модели и effort."""

    baseline_task_id: str
    candidate_task_id: str
    baseline_representations: tuple[str, ...]
    candidate_representations: tuple[str, ...]
    baseline_fingerprints: tuple[str, ...]
    candidate_fingerprints: tuple[str, ...]
    same_model_and_effort: bool
    sent_text: SentTextComparison
    measured_prompt_tokens: TokenUsageComparison | None
    real_token_savings_verified: bool
    by_stage: dict[str, StageRepresentationComparison]


def _pct_saved(baseline: int, candidate: int) -> float:
    if baseline <= 0:
        return 0.0
    return round(((baseline - candidate) / baseline) * 100.0, 2)


def _compare_sent_text(
    base_chars: int,
    cand_chars: int,
    base_bytes: int,
    cand_bytes: int,
) -> SentTextComparison:
    return SentTextComparison(
        baseline_chars=base_chars,
        candidate_chars=cand_chars,
        saved_chars=base_chars - cand_chars,
        saved_chars_pct=_pct_saved(base_chars, cand_chars),
        baseline_bytes=base_bytes,
        candidate_bytes=cand_bytes,
        saved_bytes=base_bytes - cand_bytes,
        saved_bytes_pct=_pct_saved(base_bytes, cand_bytes),
    )


def _compare_tokens(
    base_responses: int,
    cand_responses: int,
    base_tokens: int,
    cand_tokens: int,
    *,
    is_live_measurement: bool,
) -> TokenUsageComparison | None:
    if base_responses <= 0 or cand_responses <= 0:
        return None
    return TokenUsageComparison(
        baseline_tokens=base_tokens,
        candidate_tokens=cand_tokens,
        saved_tokens=base_tokens - cand_tokens,
        saved_tokens_pct=_pct_saved(base_tokens, cand_tokens),
        is_live_measurement=is_live_measurement,
    )


def compare_representation_runs(
    baseline: TaskAttemptSummary,
    candidate: TaskAttemptSummary,
    *,
    is_live_measurement: bool = False,
) -> RepresentationComparison:
    """Сравнить исходный и компактный прогон раздельно по тексту и измеренным токенам.

    По умолчанию `is_live_measurement=False`: синтетические/тестовые ответы с mock-usage
    никогда не засчитываются как подтверждённая реальная экономия токенов.
    """
    same_model_and_effort = bool(baseline.models_and_efforts) and (
        baseline.models_and_efforts == candidate.models_and_efforts
    )
    sent_text = _compare_sent_text(
        baseline.sent_prompt_chars,
        candidate.sent_prompt_chars,
        baseline.sent_prompt_bytes,
        candidate.sent_prompt_bytes,
    )
    measured_tokens = _compare_tokens(
        baseline.responses_with_usage,
        candidate.responses_with_usage,
        baseline.prompt_tokens,
        candidate.prompt_tokens,
        is_live_measurement=is_live_measurement,
    )
    all_stages = sorted(set(baseline.by_stage) | set(candidate.by_stage))
    by_stage: dict[str, StageRepresentationComparison] = {}
    for stage_name in all_stages:
        base_st = baseline.by_stage.get(stage_name, StageAttemptSummary())
        cand_st = candidate.by_stage.get(stage_name, StageAttemptSummary())
        by_stage[stage_name] = StageRepresentationComparison(
            stage=stage_name,
            same_model_and_effort=bool(base_st.models_and_efforts)
            and (base_st.models_and_efforts == cand_st.models_and_efforts),
            sent_text=_compare_sent_text(
                base_st.sent_prompt_chars,
                cand_st.sent_prompt_chars,
                base_st.sent_prompt_bytes,
                cand_st.sent_prompt_bytes,
            ),
            measured_prompt_tokens=_compare_tokens(
                base_st.responses_with_usage,
                cand_st.responses_with_usage,
                base_st.prompt_tokens,
                cand_st.prompt_tokens,
                is_live_measurement=is_live_measurement,
            ),
        )
    real_verified = (
        measured_tokens is not None
        and measured_tokens.is_live_measurement
        and same_model_and_effort
    )
    return RepresentationComparison(
        baseline_task_id=baseline.task_id,
        candidate_task_id=candidate.task_id,
        baseline_representations=baseline.transcript_representations,
        candidate_representations=candidate.transcript_representations,
        baseline_fingerprints=baseline.representation_fingerprints,
        candidate_fingerprints=candidate.representation_fingerprints,
        same_model_and_effort=same_model_and_effort,
        sent_text=sent_text,
        measured_prompt_tokens=measured_tokens,
        real_token_savings_verified=real_verified,
        by_stage=by_stage,
    )


@dataclass(frozen=True)
class RenderProfileComparison:
    """Сравнение контрольного Flash-прогона и опытного Lite/Complexity прогона."""

    baseline_task_id: str
    candidate_task_id: str
    baseline_models_and_efforts: tuple[tuple[str, str | None], ...]
    candidate_models_and_efforts: tuple[tuple[str, str | None], ...]
    baseline_render_sections: int
    candidate_render_sections: int
    candidate_lite_routed: int
    candidate_complex_routed: int
    candidate_quality_escalations: int
    candidate_escalation_rate: float
    candidate_lite_escalation_rate: float
    baseline_duration_ms: float
    candidate_duration_ms: float
    duration_delta_ms: float
    baseline_http_attempts: int
    candidate_http_attempts: int
    baseline_prompt_tokens: int
    candidate_prompt_tokens: int
    baseline_output_tokens: int
    candidate_output_tokens: int
    candidate_quality_errors: int
    candidate_overload_errors: int
    is_live_measurement: bool = False


def compare_render_profile_runs(
    baseline: TaskAttemptSummary,
    candidate: TaskAttemptSummary,
    *,
    is_live_measurement: bool = False,
) -> RenderProfileComparison:
    """Сравнить прогоны оформления по доле эскалаций, времени, расходу и причинам ошибок."""
    base_render = baseline.by_stage.get("render", StageAttemptSummary())
    cand_render = candidate.by_stage.get("render", StageAttemptSummary())
    return RenderProfileComparison(
        baseline_task_id=baseline.task_id,
        candidate_task_id=candidate.task_id,
        baseline_models_and_efforts=base_render.models_and_efforts,
        candidate_models_and_efforts=cand_render.models_and_efforts,
        baseline_render_sections=base_render.render_sections_total,
        candidate_render_sections=cand_render.render_sections_total,
        candidate_lite_routed=cand_render.render_lite_routed,
        candidate_complex_routed=cand_render.render_complex_routed,
        candidate_quality_escalations=cand_render.render_quality_escalations,
        candidate_escalation_rate=cand_render.render_escalation_rate,
        candidate_lite_escalation_rate=cand_render.render_lite_escalation_rate,
        baseline_duration_ms=base_render.total_duration_ms,
        candidate_duration_ms=cand_render.total_duration_ms,
        duration_delta_ms=round(cand_render.total_duration_ms - base_render.total_duration_ms, 3),
        baseline_http_attempts=base_render.router_http_attempts,
        candidate_http_attempts=cand_render.router_http_attempts,
        baseline_prompt_tokens=base_render.prompt_tokens,
        candidate_prompt_tokens=cand_render.prompt_tokens,
        baseline_output_tokens=base_render.output_tokens,
        candidate_output_tokens=cand_render.output_tokens,
        candidate_quality_errors=cand_render.quality_errors,
        candidate_overload_errors=cand_render.overload_errors,
        is_live_measurement=is_live_measurement,
    )


@dataclass(frozen=True)
class AuxiliaryOperationComparison:
    """Сравнение контрольного (Flash) и кандидатского (Lite) прогона одной операции."""

    stage: str
    baseline_task_id: str
    candidate_task_id: str
    baseline_models_and_efforts: tuple[tuple[str, str | None], ...]
    candidate_models_and_efforts: tuple[tuple[str, str | None], ...]
    baseline_http_attempts: int
    candidate_http_attempts: int
    baseline_accepted_results: int
    candidate_accepted_results: int
    baseline_rejected_results: int
    candidate_rejected_results: int
    baseline_rejected_reasons: tuple[tuple[str, str], ...]
    candidate_rejected_reasons: tuple[tuple[str, str], ...]
    baseline_skipped_operations: int
    candidate_skipped_operations: int
    baseline_skipped_reasons: tuple[tuple[str, str], ...]
    candidate_skipped_reasons: tuple[tuple[str, str], ...]
    baseline_prompt_tokens: int
    candidate_prompt_tokens: int
    baseline_output_tokens: int
    candidate_output_tokens: int
    saved_prompt_tokens: int
    saved_output_tokens: int


def compare_auxiliary_operation_runs(
    baseline: TaskAttemptSummary,
    candidate: TaskAttemptSummary,
    *,
    stage: str,
) -> AuxiliaryOperationComparison:
    """Сравнить контрольный и кандидатский прогон для выбранной вспомогательной операции."""
    base_st = baseline.by_stage.get(stage, StageAttemptSummary())
    cand_st = candidate.by_stage.get(stage, StageAttemptSummary())
    return AuxiliaryOperationComparison(
        stage=stage,
        baseline_task_id=baseline.task_id,
        candidate_task_id=candidate.task_id,
        baseline_models_and_efforts=base_st.models_and_efforts,
        candidate_models_and_efforts=cand_st.models_and_efforts,
        baseline_http_attempts=base_st.router_http_attempts,
        candidate_http_attempts=cand_st.router_http_attempts,
        baseline_accepted_results=base_st.accepted_results,
        candidate_accepted_results=cand_st.accepted_results,
        baseline_rejected_results=base_st.rejected_results,
        candidate_rejected_results=cand_st.rejected_results,
        baseline_rejected_reasons=base_st.rejected_reasons,
        candidate_rejected_reasons=cand_st.rejected_reasons,
        baseline_skipped_operations=base_st.skipped_operations,
        candidate_skipped_operations=cand_st.skipped_operations,
        baseline_skipped_reasons=base_st.skipped_reasons,
        candidate_skipped_reasons=cand_st.skipped_reasons,
        baseline_prompt_tokens=base_st.prompt_tokens,
        candidate_prompt_tokens=cand_st.prompt_tokens,
        baseline_output_tokens=base_st.output_tokens,
        candidate_output_tokens=cand_st.output_tokens,
        saved_prompt_tokens=base_st.prompt_tokens - cand_st.prompt_tokens,
        saved_output_tokens=base_st.output_tokens - cand_st.output_tokens,
    )


_PLANNING_STAGES: tuple[str, ...] = ("unified_plan", "split_topics", "subsplit")


@dataclass(frozen=True)
class PlanningComparison:
    """Отдельное сравнение стадии планирования (двухэтапное vs единый план)."""

    baseline_task_id: str
    candidate_task_id: str
    baseline_planning_http_attempts: int
    candidate_planning_http_attempts: int
    saved_planning_http_attempts: int
    candidate_unified_plan_attempts: int
    candidate_local_repair_attempts: int
    candidate_fallback_split_topics_attempts: int
    baseline_planning_prompt_tokens: int
    candidate_planning_prompt_tokens: int
    saved_planning_prompt_tokens: int
    saved_planning_prompt_tokens_pct: float
    baseline_planning_output_tokens: int
    candidate_planning_output_tokens: int
    saved_planning_output_tokens: int
    baseline_planning_duration_ms: float
    candidate_planning_duration_ms: float
    planning_duration_delta_ms: float
    candidate_unified_rejected_reasons: tuple[tuple[str, str], ...]
    baseline_models_and_efforts: tuple[tuple[str, str | None], ...]
    candidate_models_and_efforts: tuple[tuple[str, str | None], ...]


def _aggregate_planning_stages(summary: TaskAttemptSummary) -> dict[str, Any]:
    http_attempts = 0
    prompt_tokens = 0
    output_tokens = 0
    duration_ms = 0.0
    models: set[tuple[str, str | None]] = set()
    for stage_name in _PLANNING_STAGES:
        st = summary.by_stage.get(stage_name)
        if st is None:
            continue
        http_attempts += st.router_http_attempts
        prompt_tokens += st.prompt_tokens
        output_tokens += st.output_tokens
        duration_ms += st.total_duration_ms
        models.update(st.models_and_efforts)
    return {
        "http_attempts": http_attempts,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "duration_ms": round(duration_ms, 3),
        "models": tuple(sorted(models, key=lambda pair: (pair[0], pair[1] or ""))),
    }


def compare_planning_runs(
    baseline: TaskAttemptSummary,
    candidate: TaskAttemptSummary,
) -> PlanningComparison:
    """Сравнить планирование контрольного (двухэтапного) и кандидатского (единого) прогонов."""
    base = _aggregate_planning_stages(baseline)
    cand = _aggregate_planning_stages(candidate)
    cand_unified = candidate.by_stage.get("unified_plan", StageAttemptSummary())
    cand_subsplit = candidate.by_stage.get("subsplit", StageAttemptSummary())
    cand_split_topics = candidate.by_stage.get("split_topics", StageAttemptSummary())
    return PlanningComparison(
        baseline_task_id=baseline.task_id,
        candidate_task_id=candidate.task_id,
        baseline_planning_http_attempts=base["http_attempts"],
        candidate_planning_http_attempts=cand["http_attempts"],
        saved_planning_http_attempts=base["http_attempts"] - cand["http_attempts"],
        candidate_unified_plan_attempts=cand_unified.router_http_attempts,
        candidate_local_repair_attempts=cand_subsplit.router_http_attempts,
        candidate_fallback_split_topics_attempts=cand_split_topics.router_http_attempts,
        baseline_planning_prompt_tokens=base["prompt_tokens"],
        candidate_planning_prompt_tokens=cand["prompt_tokens"],
        saved_planning_prompt_tokens=base["prompt_tokens"] - cand["prompt_tokens"],
        saved_planning_prompt_tokens_pct=_pct_saved(base["prompt_tokens"], cand["prompt_tokens"]),
        baseline_planning_output_tokens=base["output_tokens"],
        candidate_planning_output_tokens=cand["output_tokens"],
        saved_planning_output_tokens=base["output_tokens"] - cand["output_tokens"],
        baseline_planning_duration_ms=base["duration_ms"],
        candidate_planning_duration_ms=cand["duration_ms"],
        planning_duration_delta_ms=round(cand["duration_ms"] - base["duration_ms"], 3),
        candidate_unified_rejected_reasons=cand_unified.rejected_reasons,
        baseline_models_and_efforts=base["models"],
        candidate_models_and_efforts=cand["models"],
    )
