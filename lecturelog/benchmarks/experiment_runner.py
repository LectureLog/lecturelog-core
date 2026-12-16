"""Воспроизводимый стенд сравнительных прогонов (тикет 24).

Позволяет воспроизводить отдельную стадию (`plan`, `subsplit`, `render`) или полный
путь (`full`) на зафиксированных входах (SRT, планы, кадры/колоды), сравнивать контроль
и опыт на реальных компонентах ядра (`LlmClient`, `GlobalQuotaPacer`, `GeminiStructurizer`,
`ObsidianExporter`), контролировать бюджет серии с учётом всех повторов, безопасно
продолжать после обрыва и формировать отчёт сравнения + анонимизированный комплект
для слепого судьи.

По умолчанию внешние сетевые запросы ВЫКЛЮЧЕНЫ (`execution_mode="mock"`).
Живые прогоны (`execution_mode="live"`, `allow_live=True`) обязаны проверять
подтверждённые условия BYOK (тикет 23) и идти строго через `GlobalQuotaPacer` (тикет 09).
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import re
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
import openai
from pydantic import BaseModel, Field, model_validator

from lecturelog.benchmarks.quality_baseline import (
    FORBIDDEN_HOLDOUT_MARKERS,
    BaselineManifest,
    _contains_holdout_marker,
    _contains_secret,
    prepare_blind_pair,
    sha256_file,
    validate_manifest,
)
from lecturelog.config.model_policy import (
    DEFAULT_FLASH_MODELS,
    DEFAULT_RENDER_LITE_MODELS,
    apply_lite_toggle,
    sanitize_stage_models,
)
from lecturelog.config.quota_policy import QuotaPacingPolicy, QuotaScope
from lecturelog.domain.exceptions import InvalidSlidesDocument
from lecturelog.domain.models import Section, Topic
from lecturelog.domain.slides import SlideAsset
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.export.structure import build_structure
from lecturelog.infrastructure.llm.byok_preflight import (
    ModelPreflightResult,
    OpenRouterKeyStatus,
    PreflightReport,
    run_byok_preflight,
)
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.quota_pacer import GlobalQuotaPacer
from lecturelog.infrastructure.llm.quota_store import (
    InMemoryQuotaStore,
    PostgresQuotaStore,
    QuotaBlockState,
    QuotaDecision,
    QuotaPacingStore,
    QuotaStoreSnapshot,
    ScopeBudgetSnapshot,
    TaskReservationDecision,
)
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    TaskAttemptSummary,
    bind_task_telemetry,
    build_openrouter_http_client,
    llm_operation,
    record_checkpoint_hit,
)
from lecturelog.infrastructure.slides.document_provider import DocumentSlideProvider
from lecturelog.infrastructure.srt import (
    build_transcript_representation_info,
    format_compact_planning_transcript,
    format_srt_seconds,
    parse_ordered_cues,
    snap_sections_to_cues,
)
from lecturelog.infrastructure.structurize.gemini_structurizer import (
    GeminiStructurizer,
    _parse_json,
    _repair_section_timeline,
)

ExecutionMode = Literal["mock", "replay", "live"]
ExperimentStage = Literal["full", "plan", "subsplit", "render"]
CacheMode = Literal["cold", "warm_resume"]
MeasurementKind = Literal["measured", "mock", "replayed", "estimated"]
RunStatus = Literal["completed", "paused_budget", "failed", "skipped"]
SeriesStatus = Literal["in_progress", "completed", "incomplete_budget", "incomplete_failed"]
InputStatus = Literal["ready", "missing_input", "blocked"]


def _default_prompts_dir() -> Path:
    local = Path("prompts")
    if local.is_dir():
        return local
    repo_prompts = Path(__file__).resolve().parents[2] / "prompts"
    if repo_prompts.is_dir():
        return repo_prompts
    return local


class LiveRunBlockedError(RuntimeError):
    """Живой запуск запрещён: не включён явный флаг, не пройден BYOK preflight или нет pacer."""


class BudgetLimits(BaseModel):
    """Ограничения серии прогонов с защитным резервом."""

    max_requests: int | None = Field(default=None, ge=0)
    reserve_requests: int = Field(default=0, ge=0)
    max_input_tokens: int | None = Field(default=None, ge=0)
    reserve_input_tokens: int = Field(default=0, ge=0)

    @property
    def effective_max_requests(self) -> int | None:
        if self.max_requests is None:
            return None
        return max(0, self.max_requests - self.reserve_requests)

    @property
    def effective_max_input_tokens(self) -> int | None:
        if self.max_input_tokens is None:
            return None
        return max(0, self.max_input_tokens - self.reserve_input_tokens)


class LectureInputSpec(BaseModel):
    """Зафиксированный вход одной лекции для сравнительного прогона."""

    lecture_id: str
    split: Literal["development", "validation"] = "development"
    modality: str = "audio_only"
    srt_path: Path | None = None
    plan_path: Path | None = None
    topics_path: Path | None = None
    slide_paths: list[Path] = Field(default_factory=list)
    deck_path: Path | None = None
    duration_s: float | None = None
    input_status: InputStatus = "ready"
    blocked_reason: str | None = None

    @model_validator(mode="after")
    def _validate_safety(self) -> LectureInputSpec:
        fields_to_check = [
            self.lecture_id,
            str(self.srt_path or ""),
            str(self.plan_path or ""),
            str(self.topics_path or ""),
            str(self.deck_path or ""),
            *(str(p) for p in self.slide_paths),
        ]
        for text in fields_to_check:
            marker = _contains_holdout_marker(text)
            if marker is not None:
                raise ValueError(
                    f"Вход лекции {self.lecture_id!r} содержит запрещённый маркер holdout "
                    f"({marker!r}); закрытый holdout запрещён для экспериментов."
                )
            if _contains_secret(text):
                raise ValueError(
                    f"Вход лекции {self.lecture_id!r} содержит паттерн секрета или учётных данных."
                )
        if self.input_status == "ready" and self.srt_path is None:
            raise ValueError(
                f"Вход лекции {self.lecture_id!r} со статусом 'ready' обязан содержать srt_path "
                "(для неподготовленных входов используйте "
                "input_status='missing_input' или 'blocked')."
            )
        if self.input_status != "ready" and not self.blocked_reason:
            self.blocked_reason = self.input_status
        return self


class VariantConfig(BaseModel):
    """Описание одного варианта (контроль или опыт) с явными параметрами."""

    name: str
    role: Literal["control", "experiment"]
    split_models: list[str] = Field(default_factory=lambda: list(DEFAULT_FLASH_MODELS))
    subsplit_models: list[str] = Field(default_factory=lambda: list(DEFAULT_FLASH_MODELS))
    render_models: list[str] = Field(default_factory=lambda: list(DEFAULT_FLASH_MODELS))
    render_lite_models: list[str] = Field(default_factory=lambda: list(DEFAULT_RENDER_LITE_MODELS))
    slide_match_legacy_pass1_models: list[str] | None = None
    slide_match_legacy_pass2_models: list[str] | None = None
    slide_catalog_models: list[str] | None = None
    slide_verify_models: list[str] | None = None
    effort_split: str = "medium"
    effort_subsplit: str = "medium"
    effort_render: str = "medium"
    effort_render_lite: str | None = None
    effort_slide_match: str = "low"
    compact_transcript: bool = False
    unified_plan: bool = False
    paired_render: bool = False
    render_profile: Literal["flash", "lite", "complexity"] = "flash"
    document_alignment_mode: Literal["legacy", "shadow", "v2"] = "legacy"
    lite_subsplit: bool = False
    lite_slide_catalog: bool = False
    lite_slide_verify: bool = False
    max_attempts_required: int = Field(default=3, ge=1)
    max_attempts_optional: int = Field(default=2, ge=1)
    notes: str = ""

    def resolved_stage_models(self) -> dict[str, list[str]]:
        """Разрешить эффективные списки моделей по стадиям с учётом санитизации и Lite-флагов."""
        split = sanitize_stage_models(
            self.split_models, stage="split", fallback_on_empty=DEFAULT_FLASH_MODELS
        )
        subsplit = apply_lite_toggle(
            sanitize_stage_models(
                self.subsplit_models, stage="subsplit", fallback_on_empty=DEFAULT_FLASH_MODELS
            ),
            enabled=self.lite_subsplit,
            stage="subsplit",
        )
        render = sanitize_stage_models(
            self.render_models, stage="render", fallback_on_empty=DEFAULT_FLASH_MODELS
        )
        render_lite = sanitize_stage_models(
            self.render_lite_models,
            stage="render_lite",
            fallback_on_empty=DEFAULT_RENDER_LITE_MODELS,
        )
        pass1 = sanitize_stage_models(
            self.slide_match_legacy_pass1_models or DEFAULT_FLASH_MODELS,
            stage="slide_match_legacy_pass1",
            fallback_on_empty=DEFAULT_FLASH_MODELS,
        )
        pass2 = sanitize_stage_models(
            self.slide_match_legacy_pass2_models or DEFAULT_FLASH_MODELS,
            stage="slide_match_legacy_pass2",
            fallback_on_empty=DEFAULT_FLASH_MODELS,
        )
        catalog = apply_lite_toggle(
            sanitize_stage_models(
                self.slide_catalog_models or DEFAULT_FLASH_MODELS,
                stage="slide_catalog",
                fallback_on_empty=DEFAULT_FLASH_MODELS,
            ),
            enabled=self.lite_slide_catalog,
            stage="slide_catalog",
        )
        verify = apply_lite_toggle(
            sanitize_stage_models(
                self.slide_verify_models or DEFAULT_FLASH_MODELS,
                stage="slide_verify",
                fallback_on_empty=DEFAULT_FLASH_MODELS,
            ),
            enabled=self.lite_slide_verify,
            stage="slide_verify",
        )
        return {
            "split": split,
            "subsplit": subsplit,
            "render": render,
            "render_lite": render_lite,
            "slide_match_legacy_pass1": pass1,
            "slide_match_legacy_pass2": pass2,
            "slide_catalog": catalog,
            "slide_verify": verify,
        }


class ExperimentConfig(BaseModel):
    """Полная конфигурация воспроизводимой серии сравнительных прогонов."""

    experiment_id: str
    stage: ExperimentStage = "full"
    execution_mode: ExecutionMode = "mock"
    allow_live: bool = False
    cache_mode: CacheMode = "cold"
    output_dir: Path
    prompts_dir: Path = Field(default_factory=_default_prompts_dir)
    lectures: list[LectureInputSpec]
    variants: list[VariantConfig]
    budget: BudgetLimits = Field(default_factory=BudgetLimits)
    alternate_order: bool = True
    seed: int = 42
    replay_file: Path | None = None

    @model_validator(mode="after")
    def _validate_config(self) -> ExperimentConfig:
        if not self.lectures:
            raise ValueError("Список лекций эксперимента не может быть пустым.")
        if not self.variants:
            raise ValueError("Список вариантов эксперимента не может быть пустым.")
        if self.cache_mode == "warm_resume" and self.stage != "render":
            raise ValueError(
                "cache_mode='warm_resume' поддерживается только для stage='render' "
                f"(для stage={self.stage!r} чекпоинты стенда не подключены; "
                "используйте cache_mode='cold')."
            )
        seen_variants: set[str] = set()
        for variant in self.variants:
            if variant.name in seen_variants:
                raise ValueError(f"Дублирующееся имя варианта: {variant.name!r}")
            seen_variants.add(variant.name)
        seen_lectures: set[str] = set()
        for lec in self.lectures:
            if lec.lecture_id in seen_lectures:
                raise ValueError(f"Дублирующийся lecture_id: {lec.lecture_id!r}")
            seen_lectures.add(lec.lecture_id)
        for marker in FORBIDDEN_HOLDOUT_MARKERS:
            if marker in self.experiment_id.lower():
                raise ValueError(f"experiment_id содержит запрещённый маркер holdout ({marker!r}).")
        return self


class StageMetricsSnapshot(BaseModel):
    """Срез метрик одной стадии из `RouterTelemetryRegistry`."""

    logical_operations: int = 0
    router_http_attempts: int = 0
    responses_with_usage: int = 0
    accepted_results: int = 0
    rejected_results: int = 0
    indeterminate_attempts: int = 0
    skipped_operations: int = 0
    checkpoint_hits: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    estimated_input_tokens: int = 0
    pacing_wait_ms: float = 0.0
    total_duration_ms: float = 0.0
    skipped_reasons: list[str] = Field(default_factory=list)


class RunMetrics(BaseModel):
    """Агрегированные метрики одного прогона (лекция x вариант x стадия)."""

    logical_operations: int = 0
    router_http_attempts: int = 0
    responses_with_usage: int = 0
    accepted_results: int = 0
    rejected_results: int = 0
    indeterminate_attempts: int = 0
    skipped_operations: int = 0
    checkpoint_hits: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    estimated_input_tokens: int = 0
    generation_duration_ms: float = 0.0
    pacing_wait_ms: float = 0.0
    wall_duration_ms: float = 0.0
    by_stage: dict[str, StageMetricsSnapshot] = Field(default_factory=dict)


class ExperimentRunRecord(BaseModel):
    """Полный паспорт и результат одного прогона в серии."""

    run_id: str
    experiment_id: str
    lecture_id: str
    split: Literal["development", "validation"] = "development"
    modality: str = "audio_only"
    variant_name: str
    role: Literal["control", "experiment"]
    stage: ExperimentStage
    execution_mode: ExecutionMode
    measurement_kind: MeasurementKind
    cache_mode: CacheMode
    cache_namespace: str
    git_revision: str
    input_checksums: dict[str, str] = Field(default_factory=dict)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    models: dict[str, list[str]] = Field(default_factory=dict)
    actual_models: dict[str, list[str]] = Field(default_factory=dict)
    model_fallback_events: list[str] = Field(default_factory=list)
    effective_slide_count: int = 0
    efforts: dict[str, str] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)
    status: RunStatus
    skip_reasons: list[str] = Field(default_factory=list)
    error: str | None = None
    started_at: str
    finished_at: str
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    artifact_paths: dict[str, str] = Field(default_factory=dict)

    @property
    def item_key(self) -> tuple[str, str, str, str]:
        return (self.lecture_id, self.variant_name, self.stage, self.cache_mode)


class ExperimentState(BaseModel):
    """Долговечное состояние серии прогонов (сохраняется в `state.json` после каждого шага)."""

    schema_version: str = "1.0"
    experiment_id: str
    stage: ExperimentStage
    execution_mode: ExecutionMode
    cache_mode: CacheMode
    series_status: SeriesStatus = "in_progress"
    incomplete_reason: str | None = None
    budget_limits: BudgetLimits = Field(default_factory=BudgetLimits)
    budget_used_requests: int = 0
    budget_used_input_tokens: int = 0
    queue_order: list[dict[str, str]] = Field(default_factory=list)
    runs: list[ExperimentRunRecord] = Field(default_factory=list)
    prior_failed_runs: list[ExperimentRunRecord] = Field(default_factory=list)

    def confirmed_keys(self) -> set[tuple[str, str, str, str]]:
        return {r.item_key for r in self.runs if r.status == "completed"}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> ExperimentState:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


@dataclasses.dataclass
class _SharedBudgetState:
    limits: BudgetLimits
    lock: asyncio.Lock = dataclasses.field(default_factory=asyncio.Lock)
    used_requests: int = 0
    used_input_tokens: int = 0
    permit_estimates: dict[str, int] = dataclasses.field(default_factory=dict)
    budget_exhausted: bool = False
    exhausted_reason: str | None = None


class SeriesBudgetQuotaStore:
    """Обёртка над `QuotaPacingStore`, жёстко ограничивающая отправки и входные токены серии.

    Перехватывает каждый `try_acquire` (включая все повторы на той же или резервной модели)
    и останавливает выдачу разрешений ДО превышения доступного резерва (`max - reserve`).
    """

    def __init__(
        self,
        inner: QuotaPacingStore,
        *,
        limits: BudgetLimits,
        initial_used_requests: int = 0,
        initial_used_input_tokens: int = 0,
        _shared_state: _SharedBudgetState | None = None,
    ) -> None:
        self._inner = inner
        self._state = (
            _shared_state
            if _shared_state is not None
            else _SharedBudgetState(
                limits=limits,
                used_requests=max(0, int(initial_used_requests)),
                used_input_tokens=max(0, int(initial_used_input_tokens)),
            )
        )

    def with_inner(self, inner: QuotaPacingStore) -> SeriesBudgetQuotaStore:
        """Создать обёртку с изолированным `inner`, но общими счётчиками бюджета серии."""
        return SeriesBudgetQuotaStore(
            inner,
            limits=self._state.limits,
            _shared_state=self._state,
        )

    @property
    def limits(self) -> BudgetLimits:
        return self._state.limits

    @property
    def used_requests(self) -> int:
        return self._state.used_requests

    @property
    def used_input_tokens(self) -> int:
        return self._state.used_input_tokens

    @property
    def budget_exhausted(self) -> bool:
        return self._state.budget_exhausted

    @property
    def exhausted_reason(self) -> str | None:
        return self._state.exhausted_reason

    def can_start_next(self, *, min_requests: int = 1, min_input_tokens: int = 0) -> bool:
        """Проверить, хватает ли доступного резерва до запуска следующей единицы."""
        req_cap = self._state.limits.effective_max_requests
        if req_cap is not None and self._state.used_requests + min_requests > req_cap:
            self._state.budget_exhausted = True
            self._state.exhausted_reason = (
                f"requests budget reached ({self._state.used_requests}/{req_cap}, "
                f"reserve={self._state.limits.reserve_requests})"
            )
            return False
        tok_cap = self._state.limits.effective_max_input_tokens
        if tok_cap is not None and self._state.used_input_tokens + min_input_tokens > tok_cap:
            self._state.budget_exhausted = True
            self._state.exhausted_reason = (
                f"input_tokens budget reached ({self._state.used_input_tokens}/{tok_cap}, "
                f"reserve={self._state.limits.reserve_input_tokens})"
            )
            return False
        return True

    async def try_acquire(
        self,
        *,
        scope: QuotaScope,
        model: str,
        holder_id: str,
        policy: QuotaPacingPolicy,
        permit_ttl_s: float,
        task_id: str | None = None,
        stage: str | None = None,
        estimated_input_tokens: int = 0,
        priority: str = "required",
        overload_threshold: int = 3,
        now: datetime | None = None,
    ) -> QuotaDecision:
        current = now or datetime.now(tz=UTC)
        est_tokens = max(0, int(estimated_input_tokens))
        async with self._state.lock:
            req_cap = self._state.limits.effective_max_requests
            if req_cap is not None and self._state.used_requests + 1 > req_cap:
                self._state.budget_exhausted = True
                self._state.exhausted_reason = (
                    f"requests budget exhausted ({self._state.used_requests}/{req_cap}, "
                    f"reserve={self._state.limits.reserve_requests})"
                )
                return QuotaDecision(
                    granted=False,
                    wait_seconds=86400.0,
                    reason="rpd_exhausted",
                    blocked_kind="rpd",
                    blocked_until=current + timedelta(hours=24),
                    estimated_input_tokens=est_tokens,
                    daily_requests_used=self._state.used_requests,
                    daily_requests_limit=req_cap,
                )

            tok_cap = self._state.limits.effective_max_input_tokens
            if tok_cap is not None and self._state.used_input_tokens + est_tokens > tok_cap:
                self._state.budget_exhausted = True
                self._state.exhausted_reason = (
                    f"input_tokens budget exhausted ({self._state.used_input_tokens}+{est_tokens}/"
                    f"{tok_cap}, reserve={self._state.limits.reserve_input_tokens})"
                )
                return QuotaDecision(
                    granted=False,
                    wait_seconds=86400.0,
                    reason="rpd_exhausted",
                    blocked_kind="rpd",
                    blocked_until=current + timedelta(hours=24),
                    estimated_input_tokens=est_tokens,
                    daily_requests_used=self._state.used_requests,
                    daily_requests_limit=req_cap,
                )

            decision = await self._inner.try_acquire(
                scope=scope,
                model=model,
                holder_id=holder_id,
                policy=policy,
                permit_ttl_s=permit_ttl_s,
                task_id=task_id,
                stage=stage,
                estimated_input_tokens=est_tokens,
                priority=priority,
                overload_threshold=overload_threshold,
                now=current,
            )
            if decision.granted and decision.permit is not None:
                self._state.used_requests += 1
                self._state.used_input_tokens += est_tokens
                self._state.permit_estimates[decision.permit.permit_id] = est_tokens
            return decision

    async def renew_permit(
        self,
        permit_id: str,
        *,
        holder_id: str,
        ttl_s: float,
        now: datetime | None = None,
    ) -> bool:
        return await self._inner.renew_permit(permit_id, holder_id=holder_id, ttl_s=ttl_s, now=now)

    async def release_permit(
        self,
        permit_id: str,
        *,
        holder_id: str | None = None,
        outcome: str = "released",
        actual_input_tokens: int | None = None,
        now: datetime | None = None,
    ) -> bool:
        async with self._state.lock:
            estimated = self._state.permit_estimates.pop(permit_id, None)
            if estimated is not None and actual_input_tokens is not None:
                delta = max(0, int(actual_input_tokens)) - estimated
                self._state.used_input_tokens = max(0, self._state.used_input_tokens + delta)
        return await self._inner.release_permit(
            permit_id,
            holder_id=holder_id,
            outcome=outcome,
            actual_input_tokens=actual_input_tokens,
            now=now,
        )

    async def record_block(
        self,
        *,
        scope: QuotaScope,
        blocked_until: datetime,
        kind: str,
        now: datetime | None = None,
    ) -> datetime:
        return await self._inner.record_block(
            scope=scope, blocked_until=blocked_until, kind=kind, now=now
        )

    async def record_overload(
        self,
        *,
        scope: QuotaScope,
        threshold: int = 3,
        cooldown_s: float = 60.0,
        now: datetime | None = None,
    ) -> tuple[bool, datetime | None]:
        return await self._inner.record_overload(
            scope=scope, threshold=threshold, cooldown_s=cooldown_s, now=now
        )

    async def record_success(
        self,
        *,
        scope: QuotaScope,
        now: datetime | None = None,
    ) -> None:
        await self._inner.record_success(scope=scope, now=now)

    async def get_block(
        self,
        scope: QuotaScope,
        *,
        now: datetime | None = None,
    ) -> QuotaBlockState | None:
        return await self._inner.get_block(scope, now=now)

    async def reserve_task_budget(
        self,
        *,
        task_id: str,
        scope: QuotaScope,
        required_requests: int,
        estimated_input_tokens: int = 0,
        policy: QuotaPacingPolicy,
        now: datetime | None = None,
    ) -> TaskReservationDecision:
        return await self._inner.reserve_task_budget(
            task_id=task_id,
            scope=scope,
            required_requests=required_requests,
            estimated_input_tokens=estimated_input_tokens,
            policy=policy,
            now=now,
        )

    async def release_task_reservation(
        self,
        *,
        task_id: str,
        scope: QuotaScope | None = None,
        now: datetime | None = None,
    ) -> int:
        return await self._inner.release_task_reservation(task_id=task_id, scope=scope, now=now)

    async def budget_snapshot(
        self,
        scope: QuotaScope,
        *,
        now: datetime | None = None,
    ) -> ScopeBudgetSnapshot:
        return await self._inner.budget_snapshot(scope, now=now)

    async def active_counts(
        self,
        *,
        now: datetime | None = None,
    ) -> QuotaStoreSnapshot:
        return await self._inner.active_counts(now=now)


def _utcnow_iso() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


def detect_git_revision(cwd: Path | None = None) -> str:
    """Определить текущую Git-ревизию (или 'unknown', если недоступна)."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        rev = proc.stdout.strip()
        return rev or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _extract_prompt_text(payload: dict[str, Any]) -> str:
    messages = payload.get("messages") or []
    parts: list[str] = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for chunk in content:
                if isinstance(chunk, dict) and chunk.get("type") == "text":
                    parts.append(str(chunk.get("text", "")))
    return "\n".join(parts)


_SRT_ARROW_TC_RE = re.compile(r"\b(\d{2}:\d{2}:\d{2}),\d{3}\s*-->\s*(\d{2}:\d{2}:\d{2}),\d{3}\b")
_PAIRED_SECTION_ID_RE = re.compile(r"section_id:\s*(sec_\d+)")
_SLIDE_CATALOG_NUMS_RE = re.compile(r"slide_num в порядке изображений:\s*(\[[0-9,\s]+\])")


def _response_schema_name(body: dict[str, Any]) -> str | None:
    rf = body.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        js = rf.get("json_schema")
        if isinstance(js, dict) and js.get("name"):
            return str(js["name"])
    return None


def _is_paired_render_payload(body: dict[str, Any]) -> bool:
    return _response_schema_name(body) == "paired_section_render"


def _timecode_to_seconds(tc: str) -> int:
    parts = tc.split(":")
    if len(parts) != 3:
        return 0
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def _midpoint_timecode(t_start: str, t_end: str) -> str:
    s0 = _timecode_to_seconds(t_start)
    s1 = _timecode_to_seconds(t_end)
    mid = (s0 + s1) // 2 if s1 > s0 else s0 + 60
    h, rem = divmod(mid, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def build_default_mock_transport(
    *,
    srt_start: str = "00:00:00",
    srt_end: str = "00:04:30",
    srt_mid: str | None = None,
    cue_count: int = 1,
    recorded_requests: list[dict[str, Any]] | None = None,
) -> httpx.MockTransport:
    """Построить детерминированный offline-транспорт OpenRouter для mock-прогонов."""
    call_seq = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_seq
        call_seq += 1
        body = json.loads(request.content.decode("utf-8"))
        model = str(body.get("model") or "google/gemini-3.6-flash")
        prompt_text = _extract_prompt_text(body)
        if recorded_requests is not None:
            recorded_requests.append(
                {
                    "seq": call_seq,
                    "model": model,
                    "prompt_chars": len(prompt_text),
                    "provider": (body.get("provider") or {}),
                    "reasoning": body.get("reasoning"),
                }
            )

        # Определяем стадию по содержимому реального промпта ядра.
        lower = prompt_text.lower()
        schema_name = _response_schema_name(body)
        arrow_times = _SRT_ARROW_TC_RE.findall(prompt_text)
        if arrow_times:
            t_start = arrow_times[0][0]
            t_end = arrow_times[-1][1]
        else:
            t_start = srt_start
            t_end = srt_end
        if t_end <= t_start:
            t_end = srt_end if srt_end > t_start else "00:05:00"
        t_mid = (
            srt_mid if srt_mid and t_start < srt_mid < t_end else _midpoint_timecode(t_start, t_end)
        )

        if schema_name == "paired_section_render":
            section_ids = _PAIRED_SECTION_ID_RE.findall(prompt_text)
            templates = (
                "В первом блоке вводятся исходные определения, базовые термины и постановка "
                "задачи с аккуратным сохранением всех условий и ограничений.",
                "Во втором блоке подробно разбирается практический механизм реализации, "
                "приводится пошаговый пример работы алгоритма и ключевые выводы.",
            )
            content = json.dumps(
                {
                    "sections": [
                        {
                            "section_id": sid,
                            "markdown": templates[idx % len(templates)],
                        }
                        for idx, sid in enumerate(section_ids)
                    ]
                },
                ensure_ascii=False,
            )
        elif schema_name == "slide_catalog":
            m_nums = _SLIDE_CATALOG_NUMS_RE.search(prompt_text)
            nums = json.loads(m_nums.group(1)) if m_nums else [1]
            content = json.dumps(
                {
                    "slides": [
                        {
                            "slide_num": int(n),
                            "role": "content",
                            "title": f"Слайд {n}: основные положения",
                            "visible_text": f"основные положения и примеры слайда {n}",
                            "source_concepts": ["основные положения"],
                            "transcript_language_terms": ["основные положения"],
                            "visual_summary": f"Схема к слайду {n}",
                            "formulas": [],
                            "proper_nouns": [],
                        }
                        for n in nums
                    ]
                },
                ensure_ascii=False,
            )
        elif schema_name == "slide_semantic_match":
            snum = 1
            jpos = prompt_text.rfind("\n{")
            if jpos != -1:
                try:
                    parsed = json.loads(prompt_text[jpos:].strip())
                    snum = int((parsed.get("slide") or {}).get("slide_num", 1))
                except Exception:  # noqa: BLE001
                    snum = 1
            content = json.dumps(
                {
                    "slide_num": snum,
                    "global_section_id": 0,
                    "evidence_block_ids": [1],
                    "evidence_quote": "основные положения",
                    "semantic_tier": "strong",
                },
                ensure_ascii=False,
            )
        elif "start_cue" in lower:
            sections_spec: list[dict[str, Any]] = [
                {"title": "Введение и постановка задачи", "start_cue": 1},
            ]
            if cue_count >= 2:
                second_cue = max(2, (cue_count // 2) + 1)
                if second_cue <= cue_count:
                    sections_spec.append(
                        {"title": "Основные механизмы и примеры", "start_cue": second_cue}
                    )
            content = json.dumps(
                [{"title": "Основные положения лекции", "sections": sections_spec}],
                ensure_ascii=False,
            )
        elif (
            "разбей транскрипт лекции на" in lower
            or "крупные темы" in lower
            or "крупные смысловые темы" in lower
        ):
            content = json.dumps(
                [{"title": "Основные положения лекции", "start": t_start, "end": t_end}],
                ensure_ascii=False,
            )
        elif (
            "разбей фрагмент" in lower
            or "логические разделы" in lower
            or "смысловые разделы" in lower
            or "подтемы" in lower
        ):
            if cue_count >= 2:
                sub_sections = [
                    {"title": "Введение и постановка задачи", "start": t_start, "end": t_mid},
                    {"title": "Основные механизмы и примеры", "start": t_mid, "end": t_end},
                ]
            else:
                sub_sections = [
                    {"title": "Введение и постановка задачи", "start": t_start, "end": t_end},
                ]
            content = json.dumps(sub_sections, ensure_ascii=False)
        elif "сопоставь слайды" in lower or "slide_num" in lower:
            content = json.dumps({}, ensure_ascii=False)
        else:
            # Стадия оформления раздела (Markdown).
            content = (
                "В этом разделе рассматриваются ключевые определения, свойства и примеры "
                "из исходной речи лектора. Все формулы, числа и отрицания сохранены точно.\n\n"
                "- Ключевой тезис: алгоритмическая сложность и границы применимости.\n"
                "- Практический пример из лекции разобран пошагово.\n"
            )

        prompt_tokens = max(50, len(prompt_text) // 4)
        completion_tokens = max(20, len(content) // 4)
        return httpx.Response(
            200,
            json={
                "id": f"gen-mock-{call_seq}",
                "object": "chat.completion",
                "created": 1700000000 + call_seq,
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
                    "is_byok": True,
                },
            },
        )

    return httpx.MockTransport(_handler)


def build_replay_transport(replay_path: Path) -> httpx.MockTransport:
    """Построить offline-транспорт воспроизведения ответов из JSON-файла без сети."""
    raw = json.loads(replay_path.read_text(encoding="utf-8"))
    entries = raw.get("responses", raw) if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Файл replay {replay_path} должен содержать непустой список responses.")
    idx = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        if idx >= len(entries):
            raise RuntimeError(
                f"Replay исчерпан на запросе #{idx + 1} (всего записей: {len(entries)})."
            )
        item = entries[idx]
        idx += 1
        status = int(item.get("status_code", 200))
        payload = item.get("json")
        if payload is None:
            body = json.loads(request.content.decode("utf-8"))
            model = str(item.get("model") or body.get("model") or "google/gemini-3.6-flash")
            content = str(item.get("content", ""))
            prompt_tokens = int(item.get("prompt_tokens", 100))
            completion_tokens = int(item.get("completion_tokens", 40))
            payload = {
                "id": f"gen-replay-{idx}",
                "object": "chat.completion",
                "created": 1700000000 + idx,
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
                    "is_byok": True,
                },
            }
        return httpx.Response(status, json=payload)

    return httpx.MockTransport(_handler)


def _natural_slide_sort_key(path: Path) -> tuple[tuple[int, int | str], ...]:
    parts = re.split(r"(\d+)", path.name.lower())
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts if p)


def _compute_input_checksums(lecture: LectureInputSpec) -> dict[str, str]:
    checksums: dict[str, str] = {}
    if lecture.srt_path is not None and lecture.srt_path.is_file():
        checksums["transcript_srt"] = sha256_file(lecture.srt_path)
    if lecture.plan_path is not None and lecture.plan_path.is_file():
        checksums["plan_json"] = sha256_file(lecture.plan_path)
    if lecture.topics_path is not None and lecture.topics_path.is_file():
        checksums["topics_json"] = sha256_file(lecture.topics_path)
    if lecture.deck_path is not None and lecture.deck_path.is_file():
        checksums["deck"] = sha256_file(lecture.deck_path)
    ordered_slides = sorted(lecture.slide_paths, key=_natural_slide_sort_key)
    for idx, slide_path in enumerate(ordered_slides, start=1):
        if slide_path.is_file():
            checksums[f"slide_{idx:02d}"] = sha256_file(slide_path)
    return checksums


def _measurement_kind_for(execution_mode: ExecutionMode) -> MeasurementKind:
    if execution_mode == "live":
        return "measured"
    if execution_mode == "replay":
        return "replayed"
    return "mock"


def _metrics_from_summary(summary: TaskAttemptSummary, *, wall_duration_ms: float) -> RunMetrics:
    by_stage: dict[str, StageMetricsSnapshot] = {}
    for stage_name, st in sorted(summary.by_stage.items()):
        by_stage[stage_name] = StageMetricsSnapshot(
            logical_operations=st.logical_operations,
            router_http_attempts=st.router_http_attempts,
            responses_with_usage=st.responses_with_usage,
            accepted_results=st.accepted_results,
            rejected_results=st.rejected_results,
            indeterminate_attempts=st.indeterminate_attempts,
            skipped_operations=st.skipped_operations,
            checkpoint_hits=st.checkpoint_hits,
            prompt_tokens=st.prompt_tokens,
            output_tokens=st.output_tokens,
            estimated_input_tokens=st.estimated_input_tokens,
            pacing_wait_ms=round(st.pacing_wait_ms, 2),
            total_duration_ms=round(st.total_duration_ms, 2),
            skipped_reasons=[f"{unit}:{reason}" for unit, reason in st.skipped_reasons],
        )
    return RunMetrics(
        logical_operations=summary.logical_operations,
        router_http_attempts=summary.router_http_attempts,
        responses_with_usage=summary.responses_with_usage,
        accepted_results=summary.accepted_results,
        rejected_results=summary.rejected_results,
        indeterminate_attempts=summary.indeterminate_attempts,
        skipped_operations=summary.skipped_operations,
        checkpoint_hits=summary.checkpoint_hits,
        prompt_tokens=summary.prompt_tokens,
        output_tokens=summary.output_tokens,
        estimated_input_tokens=summary.estimated_input_tokens,
        generation_duration_ms=round(summary.total_duration_ms, 2),
        pacing_wait_ms=round(summary.pacing_wait_ms, 2),
        wall_duration_ms=round(wall_duration_ms, 2),
        by_stage=by_stage,
    )


def _build_queue(cfg: ExperimentConfig) -> list[tuple[LectureInputSpec, VariantConfig]]:
    """Построить последовательную очередь (с чередованием порядка контроля/опыта по лекциям)."""
    queue: list[tuple[LectureInputSpec, VariantConfig]] = []
    for lec_idx, lecture in enumerate(cfg.lectures):
        variants_order = list(cfg.variants)
        if cfg.alternate_order and len(variants_order) >= 2 and (lec_idx % 2 == 1):
            variants_order = list(reversed(variants_order))
        for variant in variants_order:
            queue.append((lecture, variant))
    return queue


def _modality_requires_slides(modality: str) -> bool:
    lower = modality.lower()
    return any(token in lower for token in ("document", "deck", "slide"))


def _load_slide_assets(lecture: LectureInputSpec) -> list[SlideAsset]:
    origin: Literal["document", "video"] = "video" if lecture.modality == "video" else "document"
    ordered_paths = sorted(lecture.slide_paths, key=_natural_slide_sort_key)
    for path in ordered_paths:
        if not path.is_file():
            raise InvalidSlidesDocument(
                f"Файл слайда лекции {lecture.lecture_id!r} не найден на диске: {path}"
            )
    return [
        SlideAsset(
            slide_num=idx,
            path=path,
            origin=origin,
            timestamp=None,
            caption=None,
            extracted_text="" if origin == "document" else None,
            native_text_quality="none" if origin == "document" else None,
        )
        for idx, path in enumerate(ordered_paths, start=1)
    ]


async def _prepare_slide_assets(
    lecture: LectureInputSpec,
    run_dir: Path,
    *,
    stage: ExperimentStage,
) -> list[SlideAsset]:
    """Подготовить слайды из PNG или отрендерить колоду PDF/PPTX через DocumentSlideProvider.

    Fail-closed: если передан `deck_path` или модальность требует слайдов, но
    подготовить изображения невозможно (битый PDF, отсутствует `soffice` для PPTX,
    пустой набор слайдов), поднимает `InvalidSlidesDocument`.
    """
    if lecture.slide_paths:
        return _load_slide_assets(lecture)

    if lecture.deck_path is not None:
        if not lecture.deck_path.is_file():
            raise InvalidSlidesDocument(
                f"Файл колоды лекции {lecture.lecture_id!r} не найден: {lecture.deck_path}"
            )
        provider = DocumentSlideProvider(lecture.deck_path)
        rendered = await provider.get_slides(output_dir=run_dir / "deck_slides")
        if not rendered:
            raise InvalidSlidesDocument(
                f"Колода {lecture.deck_path} лекции {lecture.lecture_id!r} "
                "не дала ни одного слайда."
            )
        return rendered

    if stage in {"full", "render"} and _modality_requires_slides(lecture.modality):
        raise InvalidSlidesDocument(
            f"Лекция {lecture.lecture_id!r} имеет модальность {lecture.modality!r}, "
            "но не переданы ни slide_paths, ни deck_path."
        )
    return []


async def _execute_stage_plan(
    structurizer: GeminiStructurizer,
    lecture: LectureInputSpec,
    run_dir: Path,
) -> dict[str, str]:
    if lecture.srt_path is None:
        raise ValueError(f"Для стадии 'plan' лекции {lecture.lecture_id!r} обязателен srt_path.")
    srt_content = lecture.srt_path.read_text(encoding="utf-8")
    ordered_cues = parse_ordered_cues(srt_content)
    fp_prompts = structurizer.structurize_fingerprint_inputs()["prompts"]
    representation = build_transcript_representation_info(
        compact_enabled=structurizer._compact_transcript,
        prompt_versions={k: v[0] for k, v in fp_prompts.items()},
        srt_content=srt_content,
        cue_count=len(ordered_cues),
    )
    split_file = structurizer._resolve_prompt_filename(
        "split_topics_v1.md", "split_topics_compact_v1.md"
    )
    subsplit_file = structurizer._resolve_prompt_filename("split_v1.md", "split_compact_v1.md")

    if structurizer._unified_plan:
        srt_sha256 = hashlib.sha256(srt_content.encode("utf-8")).hexdigest()
        (
            topics_data,
            all_topics_sections,
            _cue_ranges,
            _plan_id,
            _topics_fp,
            _section_fp,
        ) = await structurizer._plan_unified_or_fallback(
            srt_content=srt_content,
            ordered_cues=ordered_cues,
            cue_count=len(ordered_cues),
            srt_sha256=srt_sha256,
            representation=representation,
            split_topics_prompt_file=split_file,
            subsplit_prompt_file=subsplit_file,
            on_progress=None,
            on_usage=None,
            checkpoints=None,
            budget_task_id=None,
        )
    else:
        split_template = structurizer._read_prompt(split_file)
        subsplit_template = structurizer._read_prompt(subsplit_file)

        split_input = (
            format_compact_planning_transcript(ordered_cues)
            if structurizer._compact_transcript
            else srt_content
        )
        with llm_operation(
            stage="split_topics",
            work_unit="lecture",
            transcript_representation=representation.version,
            representation_fingerprint=representation.fingerprint,
        ) as op:
            split_raw = await structurizer._gemini.call(
                prompt=f"{split_template}\n{split_input}",
                models=structurizer._split_models,
                effort=structurizer._effort_split,
            )
            topics_data = _parse_json(split_raw)
            if not isinstance(topics_data, list) or not topics_data:
                op.reject("schema_error")
                raise ValueError("Ответ split_topics должен быть непустым JSON-массивом")
            _repair_section_timeline([topics_data], srt_content)
            op.accept()

        all_topics_sections = []
        for t_idx, topic_data in enumerate(topics_data):
            (
                _,
                sections_raw,
                _m,
                _e,
                _repaired,
            ) = await structurizer._split_topic_into_sections_with_meta(
                topic_index=t_idx,
                topic_data=topic_data,
                srt_content=srt_content,
                split_prompt_template=subsplit_template,
                ordered_cues=ordered_cues,
                representation=representation,
            )
            all_topics_sections.append(sections_raw)
        _repair_section_timeline(all_topics_sections, srt_content)
        snap_sections_to_cues(all_topics_sections, srt_content)

    topics_payload: list[dict[str, Any]] = []
    for topic_data, sections_raw in zip(topics_data, all_topics_sections, strict=True):
        topics_payload.append(
            {
                "title": str(topic_data["title"]),
                "start": str(topic_data["start"]),
                "end": str(topic_data["end"]),
                "sections": [
                    {
                        "title": str(sec["title"]),
                        "start": str(sec["start"]),
                        "end": str(sec["end"]),
                        "slide_indices": [],
                    }
                    for sec in sections_raw
                ],
            }
        )

    plan_path = run_dir / "plan.json"
    plan_path.write_text(
        json.dumps({"topics": topics_payload}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"plan_json": str(plan_path)}


async def _execute_stage_subsplit(
    structurizer: GeminiStructurizer,
    lecture: LectureInputSpec,
    run_dir: Path,
) -> dict[str, str]:
    if lecture.topics_path is None:
        raise ValueError(
            f"Для стадии 'subsplit' лекции {lecture.lecture_id!r} обязателен topics_path."
        )
    if lecture.srt_path is None:
        raise ValueError(
            f"Для стадии 'subsplit' лекции {lecture.lecture_id!r} обязателен srt_path."
        )
    srt_content = lecture.srt_path.read_text(encoding="utf-8")
    ordered_cues = parse_ordered_cues(srt_content)
    fp_prompts = structurizer.structurize_fingerprint_inputs()["prompts"]
    representation = build_transcript_representation_info(
        compact_enabled=structurizer._compact_transcript,
        prompt_versions={k: v[0] for k, v in fp_prompts.items()},
        srt_content=srt_content,
        cue_count=len(ordered_cues),
    )
    raw_topics = json.loads(lecture.topics_path.read_text(encoding="utf-8"))
    topics_list = (
        raw_topics.get("topics", raw_topics) if isinstance(raw_topics, dict) else raw_topics
    )
    subsplit_file = structurizer._resolve_prompt_filename("split_v1.md", "split_compact_v1.md")
    subsplit_template = structurizer._read_prompt(subsplit_file)

    all_topics_sections: list[list[dict[str, Any]]] = []
    for t_idx, topic_data in enumerate(topics_list):
        (
            _,
            sections_raw,
            _m,
            _e,
            _repaired,
        ) = await structurizer._split_topic_into_sections_with_meta(
            topic_index=t_idx,
            topic_data=topic_data,
            srt_content=srt_content,
            split_prompt_template=subsplit_template,
            ordered_cues=ordered_cues,
            representation=representation,
        )
        all_topics_sections.append(sections_raw)
    _repair_section_timeline(all_topics_sections, srt_content)
    snap_sections_to_cues(all_topics_sections, srt_content)

    topics_payload: list[dict[str, Any]] = []
    for topic_data, sections_raw in zip(topics_list, all_topics_sections, strict=True):
        topics_payload.append(
            {
                "title": str(topic_data["title"]),
                "start": str(topic_data["start"]),
                "end": str(topic_data["end"]),
                "sections": [
                    {
                        "title": str(sec["title"]),
                        "start": str(sec["start"]),
                        "end": str(sec["end"]),
                        "slide_indices": [],
                    }
                    for sec in sections_raw
                ],
            }
        )

    plan_path = run_dir / "plan.json"
    plan_path.write_text(
        json.dumps({"topics": topics_payload}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"plan_json": str(plan_path)}


def compute_render_section_cache_key(
    *,
    lecture_id: str,
    input_checksums: dict[str, str],
    section_index: int,
    section_spec: dict[str, Any],
    models: dict[str, list[str]],
    efforts: dict[str, str],
    options: dict[str, Any],
    prompt_versions: dict[str, str],
) -> str:
    """Вычислить детерминированный SHA-256 ключ кеша секции `stage='render'`."""
    payload = {
        "schema": "render_section_cache_v1",
        "lecture_id": lecture_id,
        "input_checksums": dict(sorted(input_checksums.items())),
        "section_index": section_index,
        "section": {
            "title": str(section_spec.get("title", "")),
            "start": str(section_spec.get("start", "")),
            "end": str(section_spec.get("end", "")),
            "slide_indices": [int(i) for i in section_spec.get("slide_indices", [])],
        },
        "models": {
            "render": list(models.get("render", [])),
            "render_lite": list(models.get("render_lite", [])),
        },
        "efforts": {
            "render": str(efforts.get("render", "")),
            "render_lite": str(efforts.get("render_lite", "")),
        },
        "options": {
            "compact_transcript": bool(options.get("compact_transcript", False)),
            "paired_render": bool(options.get("paired_render", False)),
            "render_profile": str(options.get("render_profile", "flash")),
        },
        "prompt_versions": dict(sorted(prompt_versions.items())),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _load_matching_cached_section(
    *,
    section_cache_dir: Path,
    warm_cache_dir: Path | None,
    cache_namespace: str,
    global_idx: int,
    expected_cache_key: str,
) -> Section | None:
    """Загрузить закешированную секцию только при точном совпадении `cache_key`."""
    candidates: list[Path] = [
        section_cache_dir / f"section_{global_idx}_{expected_cache_key[:16]}.json",
        section_cache_dir / f"section_{global_idx}.json",
    ]
    if warm_cache_dir is not None and warm_cache_dir.is_dir():
        key_prefix = expected_cache_key[:16]
        candidates.extend(
            [
                warm_cache_dir / cache_namespace / f"section_{global_idx}_{key_prefix}.json",
                warm_cache_dir / cache_namespace / f"section_{global_idx}.json",
                warm_cache_dir / f"section_{global_idx}_{key_prefix}.json",
                warm_cache_dir / f"section_{global_idx}.json",
            ]
        )
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        try:
            cached = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(cached, dict):
            continue
        if cached.get("cache_key") != expected_cache_key:
            continue
        return Section(
            title=str(cached["title"]),
            start=str(cached["start"]),
            end=str(cached["end"]),
            content=str(cached["content"]),
            slide_indices=[int(n) for n in cached.get("slide_indices", [])],
        )
    return None


async def _execute_stage_render(
    structurizer: GeminiStructurizer,
    lecture: LectureInputSpec,
    run_dir: Path,
    run_id: str,
    *,
    variant: VariantConfig,
    stage_models: dict[str, list[str]],
    efforts: dict[str, str],
    options: dict[str, Any],
    input_checksums: dict[str, str],
    prompt_versions: dict[str, str],
    cache_namespace: str,
    cache_mode: CacheMode = "cold",
    warm_cache_dir: Path | None = None,
) -> tuple[dict[str, str], int]:
    if lecture.plan_path is None:
        raise ValueError(f"Для стадии 'render' лекции {lecture.lecture_id!r} обязателен plan_path.")
    if lecture.srt_path is None:
        raise ValueError(f"Для стадии 'render' лекции {lecture.lecture_id!r} обязателен srt_path.")
    srt_content = lecture.srt_path.read_text(encoding="utf-8")
    ordered_cues = parse_ordered_cues(srt_content)
    fp_prompts = structurizer.structurize_fingerprint_inputs()["prompts"]
    representation = build_transcript_representation_info(
        compact_enabled=structurizer._compact_transcript,
        prompt_versions={k: v[0] for k, v in fp_prompts.items()},
        srt_content=srt_content,
        cue_count=len(ordered_cues),
    )
    plan_data = json.loads(lecture.plan_path.read_text(encoding="utf-8"))
    topics_raw = plan_data.get("topics", plan_data) if isinstance(plan_data, dict) else plan_data

    render_file = structurizer._resolve_prompt_filename("section_v1.md", "section_compact_v1.md")
    section_prompt_template = structurizer._read_prompt(render_file)
    slide_assets = await _prepare_slide_assets(lecture, run_dir, stage="render")
    slide_bytes_by_num = {asset.slide_num: asset.path.read_bytes() for asset in slide_assets}

    section_cache_dir = run_dir / "section_cache"
    section_cache_dir.mkdir(parents=True, exist_ok=True)
    if cache_mode == "cold":
        for existing in section_cache_dir.glob("section_*.json"):
            existing.unlink()

    topics_sections: list[list[dict[str, Any]]] = [
        list(topic_data.get("sections", [])) for topic_data in topics_raw
    ]
    section_cache_keys: dict[int, str] = {}
    pre_rendered: dict[int, Section] = {}
    global_idx = 0
    for topic_secs in topics_sections:
        for sec_data in topic_secs:
            expected_key = compute_render_section_cache_key(
                lecture_id=lecture.lecture_id,
                input_checksums=input_checksums,
                section_index=global_idx,
                section_spec=sec_data,
                models=stage_models,
                efforts=efforts,
                options=options,
                prompt_versions=prompt_versions,
            )
            section_cache_keys[global_idx] = expected_key
            if cache_mode == "warm_resume":
                matched = _load_matching_cached_section(
                    section_cache_dir=section_cache_dir,
                    warm_cache_dir=warm_cache_dir,
                    cache_namespace=cache_namespace,
                    global_idx=global_idx,
                    expected_cache_key=expected_key,
                )
                if matched is not None:
                    pre_rendered[global_idx] = matched
                    record_checkpoint_hit(
                        stage="render",
                        work_unit=f"section:{global_idx}",
                    )
            global_idx += 1

    def _cache_rendered_section(gidx: int, section: Section) -> None:
        cache_key = section_cache_keys[gidx]
        cache_file = section_cache_dir / f"section_{gidx}_{cache_key[:16]}.json"
        cache_file.write_text(
            json.dumps(
                {
                    "cache_key": cache_key,
                    "lecture_id": lecture.lecture_id,
                    "variant_name": variant.name,
                    "title": section.title,
                    "start": section.start,
                    "end": section.end,
                    "content": section.content,
                    "slide_indices": list(section.slide_indices),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    rendered_by_idx = await structurizer.render_planned_sections(
        topics_sections=topics_sections,
        srt_content=srt_content,
        ordered_cues=ordered_cues,
        representation=representation,
        section_prompt_template=section_prompt_template,
        slide_bytes_by_num=slide_bytes_by_num,
        pre_rendered=pre_rendered,
        on_section_rendered=_cache_rendered_section,
    )

    topics: list[Topic] = []
    global_idx = 0
    for topic_data, topic_secs in zip(topics_raw, topics_sections, strict=True):
        rendered_sections = [
            rendered_by_idx[global_idx + offset] for offset in range(len(topic_secs))
        ]
        global_idx += len(topic_secs)
        topic_start = str(
            topic_data.get("start")
            or (rendered_sections[0].start if rendered_sections else "00:00:00")
        )
        topic_end = str(
            topic_data.get("end")
            or (rendered_sections[-1].end if rendered_sections else topic_start)
        )
        topics.append(
            Topic(
                title=str(topic_data["title"]),
                start=topic_start,
                end=topic_end,
                sections=rendered_sections,
            )
        )

    exporter = ObsidianExporter()
    media_kind = "video" if "video" in lecture.modality else "audio"
    export_res = await exporter.export(
        topics=topics,
        media_fragments=[],
        output_dir=run_dir,
        media_kind=media_kind,
        slide_assets=slide_assets,
    )
    structure = build_structure(
        topics=topics,
        media_targets=export_res.media_targets,
        slide_targets=export_res.slide_targets,
        output_root=run_dir / "output",
        task_id=run_id,
        media_kind=media_kind,
    )
    structure_path = run_dir / "output" / "structure.json"
    structure_path.write_text(
        json.dumps(structure, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    note_path = run_dir / "output" / "конспект.md"
    return (
        {
            "note_md": str(note_path),
            "structure_json": str(structure_path),
        },
        len(slide_assets),
    )


async def _execute_stage_full(
    structurizer: GeminiStructurizer,
    lecture: LectureInputSpec,
    run_dir: Path,
    run_id: str,
) -> tuple[dict[str, str], int]:
    if lecture.srt_path is None:
        raise ValueError(f"Для стадии 'full' лекции {lecture.lecture_id!r} обязателен srt_path.")
    slide_assets = await _prepare_slide_assets(lecture, run_dir, stage="full")
    result = await structurizer.structurize(
        srt_path=lecture.srt_path,
        output_dir=run_dir,
        slide_assets=slide_assets,
    )
    exporter = ObsidianExporter()
    media_kind = "video" if "video" in lecture.modality else "audio"
    export_res = await exporter.export(
        topics=result.topics,
        media_fragments=[],
        output_dir=run_dir,
        media_kind=media_kind,
        slide_assets=slide_assets,
        slide_placements=result.slide_placements,
    )
    structure = build_structure(
        topics=result.topics,
        media_targets=export_res.media_targets,
        slide_targets=export_res.slide_targets,
        output_root=run_dir / "output",
        task_id=run_id,
        media_kind=media_kind,
    )
    structure_path = run_dir / "output" / "structure.json"
    structure_path.write_text(
        json.dumps(structure, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    note_path = run_dir / "output" / "конспект.md"
    artifacts: dict[str, str] = {
        "note_md": str(note_path),
        "structure_json": str(structure_path),
    }
    diag_path = run_dir / "document-slide-alignment.json"
    if diag_path.is_file():
        artifacts["alignment_diagnostics_json"] = str(diag_path)
    return artifacts, len(slide_assets)


def _build_cache_namespace(
    experiment_id: str,
    variant_name: str,
    lecture_id: str,
    cache_mode: CacheMode,
) -> str:
    raw = f"{experiment_id}:{variant_name}:{lecture_id}:{cache_mode}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{variant_name}__{lecture_id}__{cache_mode}")
    return f"{safe}_{digest}"


def _required_models_for_experiment(cfg: ExperimentConfig) -> set[str]:
    required: set[str] = set()
    for variant in cfg.variants:
        resolved = variant.resolved_stage_models()
        if cfg.stage == "plan":
            required.update(resolved["split"])
            required.update(resolved["subsplit"])
        elif cfg.stage == "subsplit":
            required.update(resolved["subsplit"])
        elif cfg.stage == "render":
            required.update(resolved["render"])
            if variant.render_profile in {"lite", "complexity"}:
                required.update(resolved["render_lite"])
        else:
            for stage_name, models in resolved.items():
                if stage_name == "render_lite" and variant.render_profile == "flash":
                    continue
                required.update(models)
    return required


def _assert_byok_preflight_confirmed(
    cfg: ExperimentConfig,
    report: PreflightReport,
) -> None:
    if not report.ready_for_live_run:
        raise LiveRunBlockedError(
            "Живой запуск заблокирован: BYOK preflight (тикет 23) не подтвердил готовность "
            f"(mode={report.mode}, route_confirmed={report.route_confirmed}, "
            f"errors={list(report.errors)}). Выполните `scripts/check_byok.py --live-probe`."
        )
    confirmed_models = {
        check.model for check in report.checks if check.ok and check.is_byok is True
    }
    missing = sorted(_required_models_for_experiment(cfg) - confirmed_models)
    if missing:
        raise LiveRunBlockedError(
            "Живой запуск заблокирован: BYOK preflight не подтвердил модели эксперимента: "
            f"{missing}."
        )


def load_preflight_report(path: Path) -> PreflightReport:
    """Загрузить JSON-отчёт `scripts/check_byok.py --live-probe --json` в `PreflightReport`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Отчёт preflight {path} должен быть JSON-объектом.")
    key_raw = raw.get("key_status")
    key_status = (
        OpenRouterKeyStatus(
            ok=bool(key_raw.get("ok", False)),
            is_free_tier=key_raw.get("is_free_tier"),
            limit=key_raw.get("limit"),
            limit_remaining=key_raw.get("limit_remaining"),
            include_byok_in_limit=key_raw.get("include_byok_in_limit"),
            error=key_raw.get("error"),
        )
        if isinstance(key_raw, dict)
        else None
    )
    checks = tuple(
        ModelPreflightResult(
            model=str(item["model"]),
            ok=bool(item.get("ok", False)),
            endpoint_ok=item.get("endpoint_ok"),
            endpoint_tag=item.get("endpoint_tag"),
            endpoint_status=item.get("endpoint_status"),
            structured_outputs=item.get("structured_outputs"),
            is_byok=item.get("is_byok"),
            provider_name=item.get("provider_name"),
            generation_id=item.get("generation_id"),
            cost=item.get("cost"),
            error=item.get("error"),
        )
        for item in raw.get("checks", [])
        if isinstance(item, dict) and "model" in item
    )
    stage_models = {
        str(k): [str(m) for m in v]
        for k, v in (raw.get("stage_models") or {}).items()
        if isinstance(v, list)
    }
    return PreflightReport(
        config_ok=bool(raw.get("config_ok", False)),
        dry_run=bool(raw.get("dry_run", False)),
        live_probe=bool(raw.get("live_probe", False)),
        route_confirmed=bool(raw.get("route_confirmed", False)),
        key_status=key_status,
        stage_models=stage_models,
        checks=checks,
        errors=tuple(str(e) for e in raw.get("errors", [])),
    )


def _sequential_policy(base: QuotaPacingPolicy) -> QuotaPacingPolicy:
    """Сохранить все настроенные лимиты/резервы/алиасы, ограничив параллелизм до 1."""
    return dataclasses.replace(base, global_max_inflight=1, scarce_max_inflight=1)


def _validate_resume_state_compatibility(state: ExperimentState, cfg: ExperimentConfig) -> None:
    mismatches: list[str] = []
    if state.experiment_id != cfg.experiment_id:
        mismatches.append(
            f"experiment_id: state={state.experiment_id!r} != cfg={cfg.experiment_id!r}"
        )
    if state.stage != cfg.stage:
        mismatches.append(f"stage: state={state.stage!r} != cfg={cfg.stage!r}")
    if state.execution_mode != cfg.execution_mode:
        mismatches.append(
            f"execution_mode: state={state.execution_mode!r} != cfg={cfg.execution_mode!r}"
        )
    if state.cache_mode != cfg.cache_mode:
        mismatches.append(f"cache_mode: state={state.cache_mode!r} != cfg={cfg.cache_mode!r}")
    if mismatches:
        raise ValueError(
            "Несовместимый state.json при возобновлении серии (" + "; ".join(mismatches) + ")."
        )


def _expected_primary_models_for_stage(
    stage_name: str,
    stage_models: dict[str, list[str]],
    variant: VariantConfig,
) -> set[str]:
    if stage_name in {"split", "split_topics", "unified_plan"}:
        return {stage_models["split"][0]} if stage_models.get("split") else set()
    if stage_name == "subsplit":
        return {stage_models["subsplit"][0]} if stage_models.get("subsplit") else set()
    if stage_name == "render":
        if variant.render_profile == "lite":
            return {stage_models["render_lite"][0]} if stage_models.get("render_lite") else set()
        if variant.render_profile == "complexity":
            primaries: set[str] = set()
            if stage_models.get("render"):
                primaries.add(stage_models["render"][0])
            if stage_models.get("render_lite"):
                primaries.add(stage_models["render_lite"][0])
            return primaries
        return {stage_models["render"][0]} if stage_models.get("render") else set()
    if stage_name in stage_models and stage_models[stage_name]:
        return {stage_models[stage_name][0]}
    return set()


def _extract_actual_models_and_fallbacks(
    summary: TaskAttemptSummary,
    stage_models: dict[str, list[str]],
    variant: VariantConfig,
) -> tuple[dict[str, list[str]], list[str]]:
    actual_models: dict[str, list[str]] = {}
    fallback_events: list[str] = []
    for stage_name, st in sorted(summary.by_stage.items()):
        seen_ordered: list[str] = []
        for model_name, _effort in st.models_and_efforts:
            if model_name and model_name not in seen_ordered:
                seen_ordered.append(model_name)
        if seen_ordered:
            actual_models[stage_name] = seen_ordered
            expected_primaries = _expected_primary_models_for_stage(
                stage_name, stage_models, variant
            )
            if expected_primaries:
                for used_model in seen_ordered:
                    if used_model not in expected_primaries:
                        expected_str = ",".join(sorted(expected_primaries))
                        fallback_events.append(f"{stage_name}:{used_model}!=primary:{expected_str}")
    return actual_models, fallback_events


async def run_experiment(
    cfg: ExperimentConfig,
    *,
    transport_factory: Callable[[LectureInputSpec, VariantConfig], httpx.AsyncBaseTransport]
    | None = None,
    pacer_policy: QuotaPacingPolicy | None = None,
    quota_store: QuotaPacingStore | None = None,
    git_revision: str | None = None,
    preflight_report: PreflightReport | None = None,
    preflight_http_client: httpx.AsyncClient | None = None,
    live_api_key: str | None = None,
    live_base_url: str = "https://openrouter.ai/api/v1",
    warm_cache_seed_dir: Path | None = None,
) -> ExperimentState:
    """Выполнить серию сравнительных прогонов последовательно с учётом бюджета и резюме."""
    resolved_api_key = "sk-or-offline-test"
    resolved_base_url = "https://openrouter.ai/api/v1"
    live_llm_cfg: Any = None

    if cfg.cache_mode == "warm_resume" and cfg.stage != "render":
        raise ValueError(
            "cache_mode='warm_resume' поддерживается только для stage='render' "
            f"(для stage={cfg.stage!r} чекпоинты стенда не подключены; "
            "используйте cache_mode='cold')."
        )

    if cfg.execution_mode == "live":
        if not cfg.allow_live:
            raise LiveRunBlockedError(
                "Живые прогоны выключены по умолчанию: передайте allow_live=True (флаг --live) "
                "и пройдите подтверждение BYOK (тикет 23)."
            )
        from lecturelog.config.settings import FramesConfig, LlmConfig

        if preflight_report is not None:
            _assert_byok_preflight_confirmed(cfg, preflight_report)
            if not live_api_key:
                live_llm_cfg = LlmConfig()
                resolved_api_key = live_llm_cfg.openrouter_key
                resolved_base_url = live_llm_cfg.base_url
            else:
                resolved_api_key = live_api_key
                resolved_base_url = live_base_url
                try:
                    live_llm_cfg = LlmConfig(OPENROUTER_API_KEY=live_api_key)
                except Exception:  # noqa: BLE001
                    live_llm_cfg = None
        else:
            live_llm_cfg = (
                LlmConfig(OPENROUTER_API_KEY=live_api_key) if live_api_key else LlmConfig()
            )
            required_csv = ",".join(sorted(_required_models_for_experiment(cfg)))
            frames_cfg = FramesConfig(
                LLM_MODELS_VIDEO_SLIDES=required_csv,
                LLM_MODELS_FRAMES_CLASSIFY=required_csv,
                LLM_LITE_VIDEO_SLIDES=False,
            )
            probe_llm_cfg = LlmConfig(
                OPENROUTER_API_KEY=live_llm_cfg.openrouter_key,
                OPENROUTER_BASE_URL=live_base_url if live_api_key else live_llm_cfg.base_url,
                LLM_MODELS_SPLIT=required_csv,
                LLM_MODELS_SUBSPLIT=required_csv,
                LLM_MODELS_RENDER=required_csv,
                LLM_MODELS_SLIDE_MATCH=required_csv,
                LLM_MODELS_SLIDE_MATCH_LEGACY_PASS1=required_csv,
                LLM_MODELS_SLIDE_MATCH_LEGACY_PASS2=required_csv,
                LLM_MODELS_SLIDE_CATALOG=required_csv,
                LLM_MODELS_SLIDE_VERIFY=required_csv,
                LLM_LITE_SUBSPLIT=False,
                LLM_LITE_SLIDE_MATCH_LEGACY=False,
                LLM_LITE_SLIDE_MATCH_LEGACY_PASS1=False,
                LLM_LITE_SLIDE_MATCH_LEGACY_PASS2=False,
                LLM_LITE_SLIDE_CATALOG=False,
                LLM_LITE_SLIDE_VERIFY=False,
            )
            preflight_report = await run_byok_preflight(
                probe_llm_cfg,
                frames_cfg,
                dry_run=False,
                live_probe=True,
                http_client=preflight_http_client,
            )
            _assert_byok_preflight_confirmed(cfg, preflight_report)
            resolved_api_key = live_api_key or live_llm_cfg.openrouter_key
            resolved_base_url = live_base_url if live_api_key else live_llm_cfg.base_url

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = cfg.output_dir / "state.json"

    if state_path.is_file():
        state = ExperimentState.load(state_path)
        _validate_resume_state_compatibility(state, cfg)
        state.budget_limits = cfg.budget
    else:
        state = ExperimentState(
            experiment_id=cfg.experiment_id,
            stage=cfg.stage,
            execution_mode=cfg.execution_mode,
            cache_mode=cfg.cache_mode,
            budget_limits=cfg.budget,
        )

    queue = _build_queue(cfg)
    state.queue_order = [
        {"lecture_id": lec.lecture_id, "variant_name": var.name, "role": var.role}
        for lec, var in queue
    ]

    confirmed = state.confirmed_keys()
    owned_pg_engine: Any = None
    inner_store: QuotaPacingStore
    if quota_store is not None:
        inner_store = quota_store
    elif cfg.execution_mode == "live":
        try:
            from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

            from lecturelog.config.settings import DatabaseConfig

            db_cfg = DatabaseConfig()
            if db_cfg.url.lower().startswith("postgresql"):
                owned_pg_engine = create_async_engine(db_cfg.url, pool_pre_ping=True)
                session_factory = async_sessionmaker(owned_pg_engine, expire_on_commit=False)
                inner_store = PostgresQuotaStore(session_factory=session_factory)
            else:
                inner_store = InMemoryQuotaStore()
        except Exception:  # noqa: BLE001
            inner_store = InMemoryQuotaStore()
    else:
        inner_store = InMemoryQuotaStore()

    budget_store = SeriesBudgetQuotaStore(
        inner_store,
        limits=cfg.budget,
        initial_used_requests=state.budget_used_requests,
        initial_used_input_tokens=state.budget_used_input_tokens,
    )
    if pacer_policy is not None:
        resolved_policy = _sequential_policy(pacer_policy)
    elif cfg.execution_mode == "live" and live_llm_cfg is not None:
        resolved_policy = _sequential_policy(live_llm_cfg.pacing_policy)
    else:
        resolved_policy = QuotaPacingPolicy(
            global_max_inflight=1,
            scarce_max_inflight=1,
        )
    revision = git_revision or detect_git_revision()
    measurement_kind = _measurement_kind_for(cfg.execution_mode)

    async def _fast_sleep(_: float) -> None:
        return None

    # Единые на всю серию телеметрия, cooldown и диспетчер квот (тикет 09).
    series_telemetry = RouterTelemetryRegistry()
    series_cooldown = ModelCooldown()
    series_pacer = GlobalQuotaPacer(
        store=budget_store,
        policy=resolved_policy,
        cooldown=series_cooldown,
        telemetry=series_telemetry,
        holder_id=f"exp:{cfg.experiment_id}",
        heartbeat_interval_s=(
            live_llm_cfg.quota_permit_heartbeat_s
            if cfg.execution_mode == "live" and live_llm_cfg is not None
            else None
        ),
        permit_ttl_s=(
            live_llm_cfg.quota_permit_ttl_s
            if cfg.execution_mode == "live" and live_llm_cfg is not None
            else 30.0
        ),
        sleep=_fast_sleep if cfg.execution_mode != "live" else None,
    )

    had_failure = False
    paused_by_budget = False

    try:
        for lec, variant in queue:
            item_key = (lec.lecture_id, variant.name, cfg.stage, cfg.cache_mode)
            if item_key in confirmed:
                continue

            if not budget_store.can_start_next(min_requests=1):
                paused_by_budget = True
                state.series_status = "incomplete_budget"
                state.incomplete_reason = budget_store.exhausted_reason or "budget_exhausted"
                state.save(state_path)
                break

            run_id = (
                f"{cfg.experiment_id}__{lec.lecture_id}__{variant.name}__"
                f"{cfg.stage}__{cfg.cache_mode}"
            )
            cache_namespace = _build_cache_namespace(
                cfg.experiment_id, variant.name, lec.lecture_id, cfg.cache_mode
            )
            run_dir = cfg.output_dir / "runs" / cache_namespace
            run_dir.mkdir(parents=True, exist_ok=True)
            stage_models = variant.resolved_stage_models()
            efforts_dict = {
                "split": variant.effort_split,
                "subsplit": variant.effort_subsplit,
                "render": variant.effort_render,
                "render_lite": variant.effort_render_lite or variant.effort_render,
                "slide_match": variant.effort_slide_match,
            }
            options_dict = {
                "compact_transcript": variant.compact_transcript,
                "unified_plan": variant.unified_plan,
                "paired_render": variant.paired_render,
                "render_profile": variant.render_profile,
                "document_alignment_mode": variant.document_alignment_mode,
                "lite_subsplit": variant.lite_subsplit,
                "lite_slide_catalog": variant.lite_slide_catalog,
                "lite_slide_verify": variant.lite_slide_verify,
            }
            input_checksums = _compute_input_checksums(lec)

            # Неподготовленные входы (например, отсутствие SRT в манифесте) не пропускаются молча:
            # фиксируем явный статус skipped с причиной без HTTP-отправок.
            if lec.input_status != "ready" or lec.srt_path is None:
                now_iso = _utcnow_iso()
                reason_text = lec.blocked_reason or lec.input_status
                record = ExperimentRunRecord(
                    run_id=run_id,
                    experiment_id=cfg.experiment_id,
                    lecture_id=lec.lecture_id,
                    split=lec.split,
                    modality=lec.modality,
                    variant_name=variant.name,
                    role=variant.role,
                    stage=cfg.stage,
                    execution_mode=cfg.execution_mode,
                    measurement_kind=measurement_kind,
                    cache_mode=cfg.cache_mode,
                    cache_namespace=cache_namespace,
                    git_revision=revision,
                    input_checksums=input_checksums,
                    prompt_versions={},
                    models=stage_models,
                    actual_models={},
                    model_fallback_events=[],
                    effective_slide_count=len(lec.slide_paths),
                    efforts=efforts_dict,
                    options=options_dict,
                    status="skipped",
                    skip_reasons=[f"{lec.input_status}:{reason_text}"],
                    error=reason_text,
                    started_at=now_iso,
                    finished_at=now_iso,
                    metrics=RunMetrics(),
                    artifact_paths={},
                )
                state.runs = [r for r in state.runs if r.item_key != item_key]
                state.runs.append(record)
                state.save(state_path)
                continue

            # Определяем транспорт: offline mock/replay по умолчанию, live — только через pacer.
            transport: httpx.AsyncBaseTransport | None
            if transport_factory is not None:
                transport = transport_factory(lec, variant)
            elif cfg.execution_mode == "live":
                transport = None
            elif cfg.execution_mode == "replay":
                if cfg.replay_file is None:
                    raise ValueError("Для execution_mode='replay' необходимо указать replay_file.")
                transport = build_replay_transport(cfg.replay_file)
            else:
                cues = parse_ordered_cues(lec.srt_path.read_text(encoding="utf-8"))
                srt_start = (
                    format_srt_seconds(cues[0].start_s).split(",")[0] if cues else "00:00:00"
                )
                srt_end = format_srt_seconds(cues[-1].end_s).split(",")[0] if cues else "00:04:30"
                srt_mid: str | None = None
                if len(cues) >= 2:
                    second_idx = max(1, len(cues) // 2)
                    srt_mid = format_srt_seconds(cues[second_idx].start_s).split(",")[0]
                transport = build_default_mock_transport(
                    srt_start=srt_start,
                    srt_end=srt_end,
                    srt_mid=srt_mid,
                    cue_count=len(cues),
                )

            # В mock/replay изолируем cooldown и локальные блокировки квот между прогонами,
            # сохраняя общий счётчик бюджета серии; в live сохраняем общую защиту квоты.
            if cfg.execution_mode == "live":
                run_cooldown = series_cooldown
                run_pacer = series_pacer
            else:
                run_cooldown = ModelCooldown()
                run_pacer = GlobalQuotaPacer(
                    store=budget_store.with_inner(InMemoryQuotaStore()),
                    policy=resolved_policy,
                    cooldown=run_cooldown,
                    telemetry=series_telemetry,
                    holder_id=f"exp:{cfg.experiment_id}:{run_id}",
                    heartbeat_interval_s=None,
                    permit_ttl_s=30.0,
                    sleep=_fast_sleep,
                )

            http_client = build_openrouter_http_client(
                transport=transport,
                telemetry=series_telemetry,
            )
            sdk_client = openai.AsyncOpenAI(
                api_key=resolved_api_key,
                base_url=resolved_base_url,
                http_client=http_client,
                max_retries=0,
            )
            llm_client = LlmClient(
                sdk_client,
                run_cooldown,
                max_attempts_required=variant.max_attempts_required,
                max_attempts_optional=variant.max_attempts_optional,
                sleep=_fast_sleep if cfg.execution_mode != "live" else None,
                telemetry=series_telemetry,
                pacer=run_pacer,
            )

            structurizer = GeminiStructurizer(
                gemini_client=llm_client,
                split_models=stage_models["split"],
                subsplit_models=stage_models["subsplit"],
                render_models=stage_models["render"],
                render_profile=variant.render_profile,
                render_lite_models=stage_models["render_lite"],
                slide_match_legacy_pass1_models=stage_models["slide_match_legacy_pass1"],
                slide_match_legacy_pass2_models=stage_models["slide_match_legacy_pass2"],
                slide_catalog_models=stage_models["slide_catalog"],
                slide_verify_models=stage_models["slide_verify"],
                document_alignment_mode=variant.document_alignment_mode,
                compact_transcript=variant.compact_transcript,
                unified_plan=variant.unified_plan,
                paired_render=variant.paired_render,
                concurrency_subsplit=1,
                concurrency_render=1,
                prompts_dir=cfg.prompts_dir,
                effort_split=variant.effort_split,
                effort_subsplit=variant.effort_subsplit,
                effort_render=variant.effort_render,
                effort_render_lite=variant.effort_render_lite,
                effort_slide_match=variant.effort_slide_match,
            )

            fp_inputs = structurizer.structurize_fingerprint_inputs()
            prompt_versions = {
                stage_k: f"{fname}:{digest}"
                for stage_k, (fname, digest) in fp_inputs["prompts"].items()
            }
            started_at = _utcnow_iso()
            t0 = time.monotonic()

            status: RunStatus = "completed"
            error_msg: str | None = None
            artifacts: dict[str, str] = {}
            skip_reasons: list[str] = []
            effective_slide_count = 0

            try:
                with bind_task_telemetry(run_id, series_telemetry):
                    if cfg.stage == "plan":
                        artifacts = await _execute_stage_plan(structurizer, lec, run_dir)
                    elif cfg.stage == "subsplit":
                        artifacts = await _execute_stage_subsplit(structurizer, lec, run_dir)
                    elif cfg.stage == "render":
                        artifacts, effective_slide_count = await _execute_stage_render(
                            structurizer,
                            lec,
                            run_dir,
                            run_id,
                            variant=variant,
                            stage_models=stage_models,
                            efforts=efforts_dict,
                            options=options_dict,
                            input_checksums=input_checksums,
                            prompt_versions=prompt_versions,
                            cache_namespace=cache_namespace,
                            cache_mode=cfg.cache_mode,
                            warm_cache_dir=warm_cache_seed_dir,
                        )
                    else:
                        artifacts, effective_slide_count = await _execute_stage_full(
                            structurizer, lec, run_dir, run_id
                        )
                # Если опциональная операция перехватила исчерпание бюджета и пропустила шаг,
                # прогон всё равно нельзя считать завершённым.
                if budget_store.budget_exhausted:
                    status = "paused_budget"
                    paused_by_budget = True
                    error_msg = budget_store.exhausted_reason or "budget_exhausted"
                    skip_reasons.append(f"budget_exhausted:{error_msg}")
            except Exception as exc:  # noqa: BLE001
                if budget_store.budget_exhausted:
                    status = "paused_budget"
                    paused_by_budget = True
                    error_msg = budget_store.exhausted_reason or str(exc)
                    skip_reasons.append(f"budget_exhausted:{error_msg}")
                else:
                    status = "failed"
                    had_failure = True
                    error_msg = f"{type(exc).__name__}: {exc}"
            finally:
                await http_client.aclose()

            wall_ms = (time.monotonic() - t0) * 1000.0
            finished_at = _utcnow_iso()
            summary = series_telemetry.summary_for(run_id)
            run_metrics = _metrics_from_summary(summary, wall_duration_ms=wall_ms)
            actual_models, model_fallback_events = _extract_actual_models_and_fallbacks(
                summary, stage_models, variant
            )
            for st_snap in run_metrics.by_stage.values():
                skip_reasons.extend(st_snap.skipped_reasons)

            record = ExperimentRunRecord(
                run_id=run_id,
                experiment_id=cfg.experiment_id,
                lecture_id=lec.lecture_id,
                split=lec.split,
                modality=lec.modality,
                variant_name=variant.name,
                role=variant.role,
                stage=cfg.stage,
                execution_mode=cfg.execution_mode,
                measurement_kind=measurement_kind,
                cache_mode=cfg.cache_mode,
                cache_namespace=cache_namespace,
                git_revision=revision,
                input_checksums=input_checksums,
                prompt_versions=prompt_versions,
                models=stage_models,
                actual_models=actual_models,
                model_fallback_events=model_fallback_events,
                effective_slide_count=effective_slide_count,
                efforts=efforts_dict,
                options=options_dict,
                status=status,
                skip_reasons=skip_reasons,
                error=error_msg,
                started_at=started_at,
                finished_at=finished_at,
                metrics=run_metrics,
                artifact_paths=artifacts,
            )

            # Сохраняем историю прежних прерванных/упавших попыток для полного учёта расхода,
            # не дублируя подтверждённые записи в state.runs.
            replaced = [r for r in state.runs if r.item_key == item_key]
            for prev in replaced:
                if prev.status != "completed":
                    state.prior_failed_runs.append(prev)
            state.runs = [r for r in state.runs if r.item_key != item_key]
            state.runs.append(record)
            state.budget_used_requests = budget_store.used_requests
            state.budget_used_input_tokens = budget_store.used_input_tokens
            if paused_by_budget:
                state.series_status = "incomplete_budget"
                state.incomplete_reason = budget_store.exhausted_reason or "budget_exhausted"
            state.save(state_path)

            if paused_by_budget:
                break
    finally:
        if owned_pg_engine is not None:
            await owned_pg_engine.dispose()

    if not paused_by_budget:
        all_keys = {(lec.lecture_id, var.name, cfg.stage, cfg.cache_mode) for lec, var in queue}
        if all_keys.issubset(state.confirmed_keys()) and not had_failure:
            state.series_status = "completed"
            state.incomplete_reason = None
        else:
            state.series_status = "incomplete_failed"
            state.incomplete_reason = "one_or_more_runs_failed"
        state.save(state_path)

    return state


class VariantSummary(BaseModel):
    """Сводные метрики варианта в пределах одного `cache_mode`."""

    variant_name: str
    role: Literal["control", "experiment"]
    cache_mode: CacheMode
    measurement_kind: MeasurementKind
    total_runs: int
    completed_runs: int
    failed_runs: int
    paused_budget_runs: int
    skipped_runs: int
    degraded_runs: int = 0
    total_skipped_operations: int = 0
    skip_reasons: list[str] = Field(default_factory=list)
    completion_rate: float
    total_router_http_attempts: int
    total_responses_with_usage: int
    total_accepted_results: int
    total_rejected_results: int
    total_indeterminate_attempts: int
    total_checkpoint_hits: int
    total_prompt_tokens: int
    total_output_tokens: int
    total_estimated_input_tokens: int
    total_generation_ms: float
    median_generation_ms: float | None
    total_pacing_wait_ms: float
    total_wall_ms: float
    median_wall_ms: float | None
    requests_per_completed_run: float | None
    input_tokens_per_completed_run: float | None
    output_tokens_per_completed_run: float | None


class PairComparisonRow(BaseModel):
    """Исходные измерения конкретной пары (контроль vs опыт) на одной лекции."""

    lecture_id: str
    split: str
    modality: str
    stage: ExperimentStage
    cache_mode: CacheMode
    measurement_kind: MeasurementKind
    is_comparable: bool = False
    incomparable_reasons: list[str] = Field(default_factory=list)
    control_variant: str | None = None
    control_status: str = "missing"
    control_attempts: int | None = None
    control_last_attempt_attempts: int | None = None
    control_prior_failed_runs: int = 0
    control_prior_failed_attempts: int = 0
    control_prompt_tokens: int | None = None
    control_last_attempt_prompt_tokens: int | None = None
    control_output_tokens: int | None = None
    control_generation_ms: float | None = None
    control_last_attempt_generation_ms: float | None = None
    control_wait_ms: float | None = None
    control_wall_ms: float | None = None
    control_skipped_operations: int = 0
    control_skip_reasons: list[str] = Field(default_factory=list)
    control_model_fallback: bool = False
    control_actual_models: dict[str, list[str]] = Field(default_factory=dict)
    experiment_variant: str | None = None
    experiment_status: str = "missing"
    experiment_attempts: int | None = None
    experiment_last_attempt_attempts: int | None = None
    experiment_prior_failed_runs: int = 0
    experiment_prior_failed_attempts: int = 0
    experiment_prompt_tokens: int | None = None
    experiment_last_attempt_prompt_tokens: int | None = None
    experiment_output_tokens: int | None = None
    experiment_generation_ms: float | None = None
    experiment_last_attempt_generation_ms: float | None = None
    experiment_wait_ms: float | None = None
    experiment_wall_ms: float | None = None
    experiment_skipped_operations: int = 0
    experiment_skip_reasons: list[str] = Field(default_factory=list)
    experiment_model_fallback: bool = False
    experiment_actual_models: dict[str, list[str]] = Field(default_factory=dict)
    delta_attempts: int | None = None
    delta_prompt_tokens: int | None = None
    delta_generation_ms: float | None = None


class ComparisonReport(BaseModel):
    """Итоговый отчёт сравнения прогонов с явным разделением типа данных и полноты."""

    experiment_id: str
    stage: ExperimentStage
    execution_mode: ExecutionMode
    measurement_kind: MeasurementKind
    is_live_measured: bool
    series_status: SeriesStatus
    verification_passed: bool
    incomplete_reason: str | None = None
    comparable_pairs_count: int = 0
    total_pairs_count: int = 0
    budget_limits: BudgetLimits
    budget_used_requests: int
    budget_used_input_tokens: int
    variant_summaries: list[VariantSummary] = Field(default_factory=list)
    pairs: list[PairComparisonRow] = Field(default_factory=list)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return round(ordered[mid], 2)
    return round((ordered[mid - 1] + ordered[mid]) / 2.0, 2)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _aggregate_item_history(
    current: ExperimentRunRecord | None,
    prior_runs: list[ExperimentRunRecord],
) -> dict[str, Any]:
    if current is None:
        return {
            "total_attempts": None,
            "last_attempts": None,
            "prior_failed_runs": 0,
            "prior_failed_attempts": 0,
            "total_prompt_tokens": None,
            "last_prompt_tokens": None,
            "total_output_tokens": None,
            "total_generation_ms": None,
            "last_generation_ms": None,
            "total_wait_ms": None,
            "total_wall_ms": None,
            "skipped_operations": 0,
            "skip_reasons": [],
            "model_fallback": False,
            "actual_models": {},
        }
    all_runs = [*prior_runs, current]
    return {
        "total_attempts": sum(r.metrics.router_http_attempts for r in all_runs),
        "last_attempts": current.metrics.router_http_attempts,
        "prior_failed_runs": len(prior_runs),
        "prior_failed_attempts": sum(r.metrics.router_http_attempts for r in prior_runs),
        "total_prompt_tokens": sum(r.metrics.prompt_tokens for r in all_runs),
        "last_prompt_tokens": current.metrics.prompt_tokens,
        "total_output_tokens": sum(r.metrics.output_tokens for r in all_runs),
        "total_generation_ms": round(sum(r.metrics.generation_duration_ms for r in all_runs), 2),
        "last_generation_ms": current.metrics.generation_duration_ms,
        "total_wait_ms": round(sum(r.metrics.pacing_wait_ms for r in all_runs), 2),
        "total_wall_ms": round(sum(r.metrics.wall_duration_ms for r in all_runs), 2),
        "skipped_operations": current.metrics.skipped_operations,
        "skip_reasons": _dedupe_preserve_order(list(current.skip_reasons)),
        "model_fallback": bool(current.model_fallback_events),
        "actual_models": dict(current.actual_models),
    }


def build_comparison_report(state: ExperimentState) -> ComparisonReport:
    """Построить сводный отчёт сравнения по состоянию серии `ExperimentState`."""
    measurement_kind = _measurement_kind_for(state.execution_mode)
    is_live = measurement_kind == "measured"

    grouped: dict[tuple[CacheMode, str], list[ExperimentRunRecord]] = {}
    for run in state.runs:
        grouped.setdefault((run.cache_mode, run.variant_name), []).append(run)
    prior_grouped: dict[tuple[CacheMode, str], list[ExperimentRunRecord]] = {}
    prior_by_item_key: dict[tuple[str, str, str, str], list[ExperimentRunRecord]] = {}
    for prev in state.prior_failed_runs:
        prior_grouped.setdefault((prev.cache_mode, prev.variant_name), []).append(prev)
        prior_by_item_key.setdefault(prev.item_key, []).append(prev)

    summaries: list[VariantSummary] = []
    for (cache_mode, variant_name), runs in sorted(grouped.items()):
        prior_runs = prior_grouped.get((cache_mode, variant_name), [])
        all_attempts_runs = [*runs, *prior_runs]
        total = len(runs)
        completed = [r for r in runs if r.status == "completed"]
        failed = [r for r in all_attempts_runs if r.status == "failed"]
        paused = [r for r in all_attempts_runs if r.status == "paused_budget"]
        skipped = [r for r in runs if r.status == "skipped"]
        degraded = [r for r in completed if r.metrics.skipped_operations > 0]
        total_skipped_ops = sum(r.metrics.skipped_operations for r in runs)
        all_skip_reasons = _dedupe_preserve_order(
            [reason for r in runs for reason in r.skip_reasons]
        )

        total_attempts = sum(r.metrics.router_http_attempts for r in all_attempts_runs)
        total_usage_resp = sum(r.metrics.responses_with_usage for r in all_attempts_runs)
        total_accepted = sum(r.metrics.accepted_results for r in all_attempts_runs)
        total_rejected = sum(r.metrics.rejected_results for r in all_attempts_runs)
        total_indet = sum(r.metrics.indeterminate_attempts for r in all_attempts_runs)
        total_ckpt = sum(r.metrics.checkpoint_hits for r in all_attempts_runs)
        total_prompt = sum(r.metrics.prompt_tokens for r in all_attempts_runs)
        total_output = sum(r.metrics.output_tokens for r in all_attempts_runs)
        total_est = sum(r.metrics.estimated_input_tokens for r in all_attempts_runs)
        total_gen_ms = round(sum(r.metrics.generation_duration_ms for r in all_attempts_runs), 2)
        total_wait_ms = round(sum(r.metrics.pacing_wait_ms for r in all_attempts_runs), 2)
        total_wall_ms = round(sum(r.metrics.wall_duration_ms for r in all_attempts_runs), 2)

        completed_count = len(completed)
        summaries.append(
            VariantSummary(
                variant_name=variant_name,
                role=runs[0].role,
                cache_mode=cache_mode,
                measurement_kind=measurement_kind,
                total_runs=total,
                completed_runs=completed_count,
                failed_runs=len(failed),
                paused_budget_runs=len(paused),
                skipped_runs=len(skipped),
                degraded_runs=len(degraded),
                total_skipped_operations=total_skipped_ops,
                skip_reasons=all_skip_reasons,
                completion_rate=round(completed_count / total, 4) if total else 0.0,
                total_router_http_attempts=total_attempts,
                total_responses_with_usage=total_usage_resp,
                total_accepted_results=total_accepted,
                total_rejected_results=total_rejected,
                total_indeterminate_attempts=total_indet,
                total_checkpoint_hits=total_ckpt,
                total_prompt_tokens=total_prompt,
                total_output_tokens=total_output,
                total_estimated_input_tokens=total_est,
                total_generation_ms=total_gen_ms,
                median_generation_ms=_median([r.metrics.generation_duration_ms for r in completed]),
                total_pacing_wait_ms=total_wait_ms,
                total_wall_ms=total_wall_ms,
                median_wall_ms=_median([r.metrics.wall_duration_ms for r in completed]),
                requests_per_completed_run=(
                    round(total_attempts / completed_count, 2) if completed_count > 0 else None
                ),
                input_tokens_per_completed_run=(
                    round(total_prompt / completed_count, 1) if completed_count > 0 else None
                ),
                output_tokens_per_completed_run=(
                    round(total_output / completed_count, 1) if completed_count > 0 else None
                ),
            )
        )

    # Строим сырые измерения по каждой паре (lecture_id, stage, cache_mode).
    by_pair_key: dict[tuple[str, ExperimentStage, CacheMode], list[ExperimentRunRecord]] = {}
    for run in state.runs:
        by_pair_key.setdefault((run.lecture_id, run.stage, run.cache_mode), []).append(run)

    pairs: list[PairComparisonRow] = []
    for (lec_id, stage, cache_mode), runs in sorted(by_pair_key.items()):
        ctrl = next((r for r in runs if r.role == "control"), None)
        exps: list[ExperimentRunRecord | None] = [r for r in runs if r.role == "experiment"]
        if not exps:
            exps = [None]
        for exp in exps:
            sample = ctrl or exp
            if sample is None:
                continue
            ctrl_prior = prior_by_item_key.get(ctrl.item_key, []) if ctrl is not None else []
            exp_prior = prior_by_item_key.get(exp.item_key, []) if exp is not None else []
            ctrl_agg = _aggregate_item_history(ctrl, ctrl_prior)
            exp_agg = _aggregate_item_history(exp, exp_prior)

            incomparable_reasons: list[str] = []
            if ctrl is None:
                incomparable_reasons.append("control_missing")
            elif ctrl.status != "completed":
                incomparable_reasons.append(f"control_status:{ctrl.status}")
            if exp is None:
                incomparable_reasons.append("experiment_missing")
            elif exp.status != "completed":
                incomparable_reasons.append(f"experiment_status:{exp.status}")
            if ctrl_agg["skipped_operations"] > 0:
                incomparable_reasons.append(
                    f"control_skipped_operations:{ctrl_agg['skipped_operations']}"
                )
            if exp_agg["skipped_operations"] > 0:
                incomparable_reasons.append(
                    f"experiment_skipped_operations:{exp_agg['skipped_operations']}"
                )
            if ctrl_agg["model_fallback"]:
                incomparable_reasons.append("control_model_fallback_drift")
            if exp_agg["model_fallback"]:
                incomparable_reasons.append("experiment_model_fallback_drift")

            is_comparable = len(incomparable_reasons) == 0
            delta_att = (
                (exp_agg["total_attempts"] - ctrl_agg["total_attempts"]) if is_comparable else None
            )
            delta_tok = (
                (exp_agg["total_prompt_tokens"] - ctrl_agg["total_prompt_tokens"])
                if is_comparable
                else None
            )
            delta_gen = (
                round(exp_agg["total_generation_ms"] - ctrl_agg["total_generation_ms"], 2)
                if is_comparable
                else None
            )
            pairs.append(
                PairComparisonRow(
                    lecture_id=lec_id,
                    split=sample.split,
                    modality=sample.modality,
                    stage=stage,
                    cache_mode=cache_mode,
                    measurement_kind=measurement_kind,
                    is_comparable=is_comparable,
                    incomparable_reasons=incomparable_reasons,
                    control_variant=ctrl.variant_name if ctrl else None,
                    control_status=ctrl.status if ctrl else "missing",
                    control_attempts=ctrl_agg["total_attempts"],
                    control_last_attempt_attempts=ctrl_agg["last_attempts"],
                    control_prior_failed_runs=ctrl_agg["prior_failed_runs"],
                    control_prior_failed_attempts=ctrl_agg["prior_failed_attempts"],
                    control_prompt_tokens=ctrl_agg["total_prompt_tokens"],
                    control_last_attempt_prompt_tokens=ctrl_agg["last_prompt_tokens"],
                    control_output_tokens=ctrl_agg["total_output_tokens"],
                    control_generation_ms=ctrl_agg["total_generation_ms"],
                    control_last_attempt_generation_ms=ctrl_agg["last_generation_ms"],
                    control_wait_ms=ctrl_agg["total_wait_ms"],
                    control_wall_ms=ctrl_agg["total_wall_ms"],
                    control_skipped_operations=ctrl_agg["skipped_operations"],
                    control_skip_reasons=ctrl_agg["skip_reasons"],
                    control_model_fallback=ctrl_agg["model_fallback"],
                    control_actual_models=ctrl_agg["actual_models"],
                    experiment_variant=exp.variant_name if exp else None,
                    experiment_status=exp.status if exp else "missing",
                    experiment_attempts=exp_agg["total_attempts"],
                    experiment_last_attempt_attempts=exp_agg["last_attempts"],
                    experiment_prior_failed_runs=exp_agg["prior_failed_runs"],
                    experiment_prior_failed_attempts=exp_agg["prior_failed_attempts"],
                    experiment_prompt_tokens=exp_agg["total_prompt_tokens"],
                    experiment_last_attempt_prompt_tokens=exp_agg["last_prompt_tokens"],
                    experiment_output_tokens=exp_agg["total_output_tokens"],
                    experiment_generation_ms=exp_agg["total_generation_ms"],
                    experiment_last_attempt_generation_ms=exp_agg["last_generation_ms"],
                    experiment_wait_ms=exp_agg["total_wait_ms"],
                    experiment_wall_ms=exp_agg["total_wall_ms"],
                    experiment_skipped_operations=exp_agg["skipped_operations"],
                    experiment_skip_reasons=exp_agg["skip_reasons"],
                    experiment_model_fallback=exp_agg["model_fallback"],
                    experiment_actual_models=exp_agg["actual_models"],
                    delta_attempts=delta_att,
                    delta_prompt_tokens=delta_tok,
                    delta_generation_ms=delta_gen,
                )
            )

    comparable_count = sum(1 for p in pairs if p.is_comparable)
    verification_passed = (
        state.series_status == "completed"
        and is_live
        and not any(s.degraded_runs > 0 for s in summaries)
        and all(p.is_comparable for p in pairs)
    )
    return ComparisonReport(
        experiment_id=state.experiment_id,
        stage=state.stage,
        execution_mode=state.execution_mode,
        measurement_kind=measurement_kind,
        is_live_measured=is_live,
        series_status=state.series_status,
        verification_passed=verification_passed,
        incomplete_reason=state.incomplete_reason,
        comparable_pairs_count=comparable_count,
        total_pairs_count=len(pairs),
        budget_limits=state.budget_limits,
        budget_used_requests=state.budget_used_requests,
        budget_used_input_tokens=state.budget_used_input_tokens,
        variant_summaries=summaries,
        pairs=pairs,
    )


def render_comparison_report_markdown(report: ComparisonReport) -> str:
    """Сформировать Markdown-отчёт сравнения с разделением измеренного, оценок и mock/replay."""
    lines: list[str] = [
        f"# Отчёт сравнительных прогонов: `{report.experiment_id}`",
        "",
    ]
    if not report.is_live_measured:
        lines.extend(
            [
                f"> **ВНИМАНИЕ (тестовый/offline режим `{report.measurement_kind}`):** "
                "Приведённые значения являются тестовыми (`mock`/`replayed`) и оценочными, "
                "а НЕ живыми измерениями Gemini. Они НЕ подтверждают качество или скорость модели.",
                "",
            ]
        )
    if report.series_status != "completed":
        lines.extend(
            [
                f"> **ПРОВЕРКА НЕ ПРОЙДЕНА (неполная серия: `{report.series_status}`):** "
                f"причина — `{report.incomplete_reason or 'unknown'}`. "
                "Прогресс сохранён в `state.json` для последующего возобновления.",
                "",
            ]
        )

    degraded_variants = [
        s for s in report.variant_summaries if s.total_skipped_operations > 0 or s.degraded_runs > 0
    ]
    if degraded_variants:
        reasons_summary = "; ".join(
            f"`{s.variant_name}`: пропущено опц. операций={s.total_skipped_operations} "
            f"({', '.join(s.skip_reasons) or 'без причины'})"
            for s in degraded_variants
        )
        lines.extend(
            [
                "> **ПРЕДУПРЕЖДЕНИЕ (пропущенные/деградировавшие опциональные операции):** "
                f"{reasons_summary}. Сокращение запросов из-за пропусков/ошибок НЕ засчитывается "
                "как экономия при сопоставимом качестве.",
                "",
            ]
        )

    fallback_pairs = [
        p for p in report.pairs if p.control_model_fallback or p.experiment_model_fallback
    ]
    if fallback_pairs:
        lines.extend(
            [
                "> **ПРЕДУПРЕЖДЕНИЕ (смена фактической модели / fallback):** "
                f"зафиксирован переход на резервную модель в {len(fallback_pairs)} парах; "
                "такие пары помечены как несопоставимые.",
                "",
            ]
        )

    lines.extend(
        [
            "## 1. Паспорт серии",
            "",
            f"- Стадия: `{report.stage}`",
            f"- Режим выполнения: `{report.execution_mode}` "
            f"(тип данных: `{report.measurement_kind}`)",
            f"- Статус серии: `{report.series_status}` "
            f"(проверка пройдена: `{'да' if report.verification_passed else 'нет'}`)",
            f"- Сопоставимых полных пар: "
            f"`{report.comparable_pairs_count}/{report.total_pairs_count}`",
            f"- Израсходовано бюджета серии: `{report.budget_used_requests}` отправок "
            f"(лимит={report.budget_limits.max_requests}, "
            f"резерв={report.budget_limits.reserve_requests}), "
            f"`{report.budget_used_input_tokens}` входных токенов "
            f"(лимит={report.budget_limits.max_input_tokens}, "
            f"резерв={report.budget_limits.reserve_input_tokens})",
            "",
            "## 2. Сводка по вариантам (холодная генерация и возобновление разделены)",
            "",
            "| Режим кеша | Вариант | Роль | Завершено | Доля | Пропущено опц. | "
            "Попытки (HTTP) | Вход (ток.) | "
            "Выход (ток.) | Оценка входа (est.) | Генерация мед. (мс) | Ожидание (мс) | "
            "Запросов / завершение | Вход. ток. / завершение |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for s in report.variant_summaries:
        req_per = (
            f"{s.requests_per_completed_run:.2f}"
            if s.requests_per_completed_run is not None
            else f"n/a (0 заверш., всего {s.total_router_http_attempts})"
        )
        tok_per = (
            f"{s.input_tokens_per_completed_run:.1f}"
            if s.input_tokens_per_completed_run is not None
            else f"n/a (0 заверш., всего {s.total_prompt_tokens})"
        )
        med_gen = f"{s.median_generation_ms:.1f}" if s.median_generation_ms is not None else "n/a"
        skip_col = (
            f"{s.total_skipped_operations} (дегр. {s.degraded_runs})"
            if s.total_skipped_operations > 0
            else "0"
        )
        lines.append(
            f"| `{s.cache_mode}` | `{s.variant_name}` | `{s.role}` | "
            f"{s.completed_runs}/{s.total_runs} | {s.completion_rate * 100:.1f}% | "
            f"{skip_col} | {s.total_router_http_attempts} | {s.total_prompt_tokens} | "
            f"{s.total_output_tokens} | {s.total_estimated_input_tokens} | {med_gen} | "
            f"{s.total_pacing_wait_ms:.1f} | {req_per} | {tok_per} |"
        )

    lines.extend(
        [
            "",
            "## 3. Исходные измерения каждой пары",
            "",
            "| Лекция | Сплит | Режим | Кеш | "
            "Контроль (статус / попытки / вход / ген. мс / ожид. мс) | "
            "Опыт (статус / попытки / вход / ген. мс / ожид. мс) | "
            "Сопоставимость | Δ попытки | Δ вход | Δ ген. мс |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for p in report.pairs:
        ctrl_extra = ""
        if p.control_prior_failed_attempts > 0:
            ctrl_extra += (
                f" [посл.: {p.control_last_attempt_attempts}, "
                f"пред. сбои: {p.control_prior_failed_attempts}]"
            )
        if p.control_skipped_operations > 0:
            ctrl_extra += f" [пропущено: {p.control_skipped_operations}]"
        ctrl_str = (
            f"`{p.control_variant}`: {p.control_status} / {p.control_attempts}{ctrl_extra} / "
            f"{p.control_prompt_tokens} / {p.control_generation_ms} / {p.control_wait_ms}"
            if p.control_variant
            else "—"
        )
        exp_extra = ""
        if p.experiment_prior_failed_attempts > 0:
            exp_extra += (
                f" [посл.: {p.experiment_last_attempt_attempts}, "
                f"пред. сбои: {p.experiment_prior_failed_attempts}]"
            )
        if p.experiment_skipped_operations > 0:
            exp_extra += f" [пропущено: {p.experiment_skipped_operations}]"
        exp_str = (
            f"`{p.experiment_variant}`: {p.experiment_status} / "
            f"{p.experiment_attempts}{exp_extra} / "
            f"{p.experiment_prompt_tokens} / {p.experiment_generation_ms} / {p.experiment_wait_ms}"
            if p.experiment_variant
            else "—"
        )
        comp_str = "да" if p.is_comparable else f"нет ({', '.join(p.incomparable_reasons)})"
        d_att = p.delta_attempts if p.delta_attempts is not None else "—"
        d_tok = p.delta_prompt_tokens if p.delta_prompt_tokens is not None else "—"
        d_gen = p.delta_generation_ms if p.delta_generation_ms is not None else "—"
        lines.append(
            f"| `{p.lecture_id}` | `{p.split}` | `{p.modality}` | `{p.cache_mode}` | "
            f"{ctrl_str} | {exp_str} | {comp_str} | {d_att} | {d_tok} | {d_gen} |"
        )

    lines.append("")
    return "\n".join(lines)


_MODEL_LEAK_RE = re.compile(
    r"(?:google/)?gemini-[0-9a-zA-Z._-]+",
    re.IGNORECASE,
)


def _strip_identifying_tokens(text: str, extra_tokens: tuple[str, ...]) -> str:
    cleaned = _MODEL_LEAK_RE.sub("[redacted-model]", text)
    for tok in extra_tokens:
        if tok:
            cleaned = re.sub(
                rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])",
                "[redacted-profile]",
                cleaned,
                flags=re.IGNORECASE,
            )
    return cleaned


def _sanitize_diagnostics_obj(obj: Any, extra_tokens: tuple[str, ...]) -> Any:
    if isinstance(obj, str):
        return _strip_identifying_tokens(obj, extra_tokens)
    if isinstance(obj, list):
        return [_sanitize_diagnostics_obj(v, extra_tokens) for v in obj]
    if isinstance(obj, dict):
        sanitized: dict[str, Any] = {}
        for k, v in obj.items():
            if str(k).lower() in {"model", "models", "variant_name", "profile", "role", "run_id"}:
                continue
            sanitized[str(k)] = _sanitize_diagnostics_obj(v, extra_tokens)
        return sanitized
    return obj


def export_blind_judge_bundles(
    state: ExperimentState,
    lectures: list[LectureInputSpec],
    *,
    output_dir: Path,
    seed: int = 42,
) -> dict[str, dict[str, Path]]:
    """Собрать анонимизированные комплекты для слепого судьи (mapping хранится отдельно)."""
    lectures_by_id = {lec.lecture_id: lec for lec in lectures}
    bundles: dict[str, dict[str, Path]] = {}

    by_group: dict[tuple[str, ExperimentStage, CacheMode], list[ExperimentRunRecord]] = {}
    for run in state.runs:
        if run.status == "completed" and "note_md" in run.artifact_paths:
            by_group.setdefault((run.lecture_id, run.stage, run.cache_mode), []).append(run)

    lecture_group_counts: dict[str, int] = {}
    for lec_id, _stage, _cache in by_group:
        lecture_group_counts[lec_id] = lecture_group_counts.get(lec_id, 0) + 1

    pair_idx = 0
    for (lecture_id, stage, cache_mode), runs in sorted(by_group.items()):
        ctrl = next((r for r in runs if r.role == "control"), None)
        exps = [r for r in runs if r.role == "experiment"]
        if ctrl is None or not exps:
            continue
        lec = lectures_by_id[lecture_id]
        if lec.srt_path is None:
            continue
        srt_text = lec.srt_path.read_text(encoding="utf-8")
        multi_for_lecture = lecture_group_counts.get(lecture_id, 0) > 1 or len(exps) > 1

        for exp in exps:
            extra_tokens = (ctrl.variant_name, exp.variant_name, ctrl.run_id, exp.run_id)
            bundle_key = (
                f"{lecture_id}__{exp.variant_name}__{stage}__{cache_mode}"
                if multi_for_lecture
                else lecture_id
            )

            def _pack(
                rec: ExperimentRunRecord,
                *,
                _srt: str = srt_text,
                _tokens: tuple[str, ...] = extra_tokens,
            ) -> dict[str, Any]:
                note_md = Path(rec.artifact_paths["note_md"]).read_text(encoding="utf-8")
                structure = json.loads(
                    Path(rec.artifact_paths["structure_json"]).read_text(encoding="utf-8")
                )
                diag: dict[str, Any] = {}
                if "alignment_diagnostics_json" in rec.artifact_paths:
                    raw_diag = json.loads(
                        Path(rec.artifact_paths["alignment_diagnostics_json"]).read_text(
                            encoding="utf-8"
                        )
                    )
                    diag = _sanitize_diagnostics_obj(raw_diag, _tokens)
                return {
                    "source_hashes": rec.input_checksums,
                    "transcript_srt": _srt,
                    "note_md": _strip_identifying_tokens(note_md, _tokens),
                    "structure": structure,
                    "alignment_diagnostics": diag,
                    "metadata": {
                        "run_id": rec.run_id,
                        "variant_name": rec.variant_name,
                        "role": rec.role,
                        "stage": rec.stage,
                        "cache_mode": rec.cache_mode,
                        "git_revision": rec.git_revision,
                        "models": rec.models,
                        "efforts": rec.efforts,
                        "options": rec.options,
                    },
                }

            bundles[bundle_key] = prepare_blind_pair(
                lecture_id=lecture_id,
                run_left=_pack(ctrl),
                run_right=_pack(exp),
                output_dir=output_dir / bundle_key,
                seed=seed + pair_idx,
            )
            pair_idx += 1

    return bundles


_SRT_MANIFEST_ROLES = ("transcript_srt", "subtitles_srt")
_DECK_MANIFEST_ROLES = ("deck_pdf", "slides_pdf", "deck_pptx", "slides_pptx")
_SLIDE_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def _is_slide_image_artifact(role: str, relative_path: str) -> bool:
    if role.startswith("slide_png_"):
        return True
    if role.startswith("slide_") and not role.startswith("slides_"):
        return Path(relative_path).suffix.lower() in _SLIDE_IMAGE_SUFFIXES
    return False


def _collect_manifest_slide_paths(
    manifest_slide_paths: list[Path],
) -> list[Path]:
    """Собрать все слайды из каталога(ов) манифеста в естественном числовом порядке."""
    if not manifest_slide_paths:
        return []
    collected: set[Path] = set(manifest_slide_paths)
    parent_dirs = {p.parent for p in manifest_slide_paths if p.parent.is_dir()}
    for parent in parent_dirs:
        dir_manifest_files = [p for p in manifest_slide_paths if p.parent == parent]
        all_start_with_slide = all(p.name.lower().startswith("slide") for p in dir_manifest_files)
        for candidate in parent.iterdir():
            if not candidate.is_file():
                continue
            if candidate.suffix.lower() not in _SLIDE_IMAGE_SUFFIXES:
                continue
            if all_start_with_slide and not candidate.name.lower().startswith("slide"):
                continue
            collected.add(candidate)
    return sorted(collected, key=_natural_slide_sort_key)


def load_lectures_from_manifest(
    manifest_path: Path,
    dataset_root: Path,
    *,
    splits: tuple[str, ...] = ("development",),
    lecture_ids: set[str] | None = None,
) -> list[LectureInputSpec]:
    """Загрузить зафиксированные входы лекций из manifest.json (тикет 02) с валидацией.

    Не пропускает записи открытых сплитов молча: для лекций без SRT возвращает
    `LectureInputSpec` со статусом `input_status='missing_input'` и явной причиной.
    """
    forbidden_splits = [
        sp for sp in splits if sp.lower() == "holdout" or _contains_holdout_marker(sp) is not None
    ]
    if forbidden_splits:
        raise ValueError(
            f"Запрещённый сплит holdout в load_lectures_from_manifest: {forbidden_splits}."
        )

    manifest = BaselineManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    errors = validate_manifest(manifest, dataset_root=dataset_root)
    if errors:
        raise ValueError(f"Манифест {manifest_path} не прошёл валидацию: {errors}")

    result: list[LectureInputSpec] = []
    seen_ids: set[str] = set()
    for entry in manifest.lectures:
        if entry.split not in splits:
            continue
        if lecture_ids is not None and entry.lecture_id not in lecture_ids:
            continue
        seen_ids.add(entry.lecture_id)

        srt_artifact = None
        for role in _SRT_MANIFEST_ROLES:
            srt_artifact = next((a for a in entry.inputs if a.role == role), None)
            if srt_artifact is not None:
                break

        explicit_slides = [
            dataset_root / a.relative_path
            for a in entry.inputs
            if _is_slide_image_artifact(a.role, a.relative_path)
        ]
        slide_paths = _collect_manifest_slide_paths(explicit_slides)

        deck_artifact = None
        for role in _DECK_MANIFEST_ROLES:
            deck_artifact = next((a for a in entry.inputs if a.role == role), None)
            if deck_artifact is not None:
                break

        srt_path = (dataset_root / srt_artifact.relative_path) if srt_artifact is not None else None
        input_status: InputStatus = "ready"
        blocked_reason: str | None = None
        if srt_path is None:
            input_status = "missing_input"
            blocked_reason = (
                f"Отсутствует транскрипт ({'/'.join(_SRT_MANIFEST_ROLES)}) "
                f"в манифесте для {entry.lecture_id}"
            )
        elif not srt_path.is_file():
            input_status = "missing_input"
            blocked_reason = f"Файл транскрипта не найден на диске: {srt_path}"

        result.append(
            LectureInputSpec(
                lecture_id=entry.lecture_id,
                split=entry.split,
                modality=entry.modality,
                srt_path=srt_path,
                slide_paths=slide_paths,
                deck_path=(dataset_root / deck_artifact.relative_path) if deck_artifact else None,
                duration_s=(
                    float(entry.duration_s) if isinstance(entry.duration_s, (int, float)) else None
                ),
                input_status=input_status,
                blocked_reason=blocked_reason,
            )
        )

    if lecture_ids is not None:
        missing_requested = sorted(lecture_ids - seen_ids)
        if missing_requested:
            raise ValueError(
                f"Запрошенные lecture_ids не найдены в сплитах {list(splits)}: {missing_requested}."
            )
    return result
