"""Клиент LLM поверх OpenRouter (openai SDK), форс BYOK на google-ai-studio.

Контракт `call(...)` совместим со старым `GeminiClient.call` — им пользуется
`structurizer` (перенос потребителя — Задача 6). Внутри вместо google-genai
используется `openai.AsyncOpenAI`, указывающий на OpenRouter, с принудительным
провайдером через `extra_body["provider"]` (нестандартное поле, до OpenRouter
доходит только так — обычные kwargs openai SDK не проксируются).
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable, Collection
from contextlib import nullcontext
from datetime import UTC, datetime
from typing import Any, Literal

import openai

from lecturelog.config.model_policy import BYOK_PROVIDER, sanitize_stage_models
from lecturelog.domain.exceptions import LlmCallError
from lecturelog.infrastructure.llm.model_cooldown import CooldownBlock, ModelCooldown
from lecturelog.infrastructure.llm.quota_pacer import (
    AcquiredPermit,
    GlobalQuotaPacer,
    QuotaAcquireBlocked,
)
from lecturelog.infrastructure.llm.quota_store import (
    TaskReservationDecision,
    next_pacific_midnight_utc,
)
from lecturelog.infrastructure.llm.rate_limit import parse_rate_limit_error
from lecturelog.infrastructure.llm.telemetry import (
    ActiveOperation,
    RouterTelemetrySink,
    current_operation,
    llm_operation,
)
from lecturelog.infrastructure.llm.token_estimator import estimate_input_tokens

logger = logging.getLogger(__name__)

UsageCallback = Callable[[dict], Any]

_DEFAULT_MAX_TOKENS = 65536
_DEFAULT_MAX_ATTEMPTS_REQUIRED = 3
_DEFAULT_MAX_ATTEMPTS_OPTIONAL = 2
_DEFAULT_REQUEST_TIMEOUT_S = 120.0
# Бэк-офф между ретраями сетевых ошибок (ConnectTimeout и т.п.): разовый флап
# сети не должен ронять всю задачу — повтор почти всегда проходит.
_NETWORK_BACKOFF_S = 2.0
_BYOK_AUTH_COOLDOWN_S = 300.0
# Короткая пауза для модели, чей ответ оборвался или чей апстрим отдал 5xx:
# следующая попытка должна уйти на другую модель, но выводить эту из ротации
# надолго незачем — отказ транзиентный.
_UPSTREAM_ERROR_COOLDOWN_S = 60.0
# Общий настраиваемый срок одной операции по умолчанию (ожидания + HTTP-запросы).
_UPSTREAM_BUDGET_S = 300.0


async def _emit_usage(on_usage: UsageCallback | None, payload: dict) -> None:
    if on_usage is None:
        return
    maybe_awaitable = on_usage(payload)
    if inspect.isawaitable(maybe_awaitable):
        await maybe_awaitable


def _format_utc_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).isoformat(timespec="seconds")


def _is_google_byok_auth_error(error: Any) -> bool:
    """True только для отказа привязанного Google BYOK-ключа.

    Невалидный ключ самого OpenRouter обязан пробрасываться сразу: это ошибка
    конфигурации, а не отказ конкретного кандидата.
    """
    body: Any = getattr(error, "body", None)
    if body is None:
        response = getattr(error, "response", None)
        if response is not None:
            try:
                body = response.json()
            except Exception:
                body = None
    if body is None:
        if isinstance(error, (dict, str)):
            body = error
        elif callable(getattr(error, "model_dump", None)):
            try:
                body = error.model_dump()
            except Exception:
                body = None
        elif hasattr(error, "metadata"):
            body = {"metadata": getattr(error, "metadata", None)}
    try:
        if isinstance(body, str):
            body = json.loads(body)
        if not isinstance(body, dict):
            return False
        error_body = body.get("error", body)
        if not isinstance(error_body, dict):
            return False
        metadata = error_body.get("metadata", {})
        if callable(getattr(metadata, "model_dump", None)):
            metadata = metadata.model_dump()
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        return (
            isinstance(metadata, dict)
            and metadata.get("is_byok") is True
            and metadata.get("provider_name") == "Google AI Studio"
        )
    except (AttributeError, ValueError, TypeError):
        return False


def _extract_http200_error_fields(
    error_obj: Any,
) -> tuple[Any, str, str, dict[str, Any]]:
    if isinstance(error_obj, str):
        text = error_obj.strip()
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return _extract_http200_error_fields(parsed)
            except ValueError:
                pass
        return None, "", error_obj.lower(), {}
    if callable(getattr(error_obj, "model_dump", None)):
        try:
            dumped = error_obj.model_dump()
            if isinstance(dumped, dict):
                return _extract_http200_error_fields(dumped)
        except Exception:
            pass
    if isinstance(error_obj, dict):
        inner = error_obj.get("error")
        if isinstance(inner, dict):
            error_obj = inner
        code = error_obj.get("code")
        status = str(error_obj.get("status") or "").upper()
        message = str(error_obj.get("message") or "").lower()
        raw_meta = error_obj.get("metadata")
    else:
        code = getattr(error_obj, "code", None)
        status = str(getattr(error_obj, "status", "") or "").upper()
        message = str(getattr(error_obj, "message", "") or "").lower()
        raw_meta = getattr(error_obj, "metadata", None)
    if callable(getattr(raw_meta, "model_dump", None)):
        try:
            raw_meta = raw_meta.model_dump()
        except Exception:
            raw_meta = None
    if isinstance(raw_meta, str):
        try:
            raw_meta = json.loads(raw_meta)
        except ValueError:
            raw_meta = None
    metadata = raw_meta if isinstance(raw_meta, dict) else {}
    return code, status, message, metadata


def _classify_http200_error_payload(
    error_obj: Any,
) -> Literal["auth_401", "rate_limit_429", "overload_503"] | None:
    """Классифицировать error payload внутри HTTP 200 (401/429/503)."""
    if error_obj is None:
        return None
    code, status, message, metadata = _extract_http200_error_fields(error_obj)
    provider_code = str(metadata.get("provider_error_code", ""))
    error_type = str(metadata.get("error_type") or "").lower()

    raw_err_code = ""
    raw_err_status = ""
    raw_payload = metadata.get("raw")
    if isinstance(raw_payload, str):
        try:
            raw_payload = json.loads(raw_payload)
        except ValueError:
            raw_payload = None
    if isinstance(raw_payload, dict):
        raw_err = (
            raw_payload.get("error") if isinstance(raw_payload.get("error"), dict) else raw_payload
        )
        raw_err_code = str(raw_err.get("code") or "")
        raw_err_status = str(raw_err.get("status") or "").upper()

    if (
        str(code) == "401"
        or provider_code == "401"
        or raw_err_code == "401"
        or status in ("UNAUTHENTICATED", "UNAUTHORIZED")
        or raw_err_status in ("UNAUTHENTICATED", "UNAUTHORIZED")
        or any(
            tok in message
            for tok in (
                "unauthorized",
                "unauthenticated",
                "invalid api key",
                "api key not valid",
                "user not found",
            )
        )
    ):
        return "auth_401"

    if (
        str(code) == "429"
        or provider_code == "429"
        or raw_err_code == "429"
        or status == "RESOURCE_EXHAUSTED"
        or raw_err_status == "RESOURCE_EXHAUSTED"
        or error_type in ("rate_limit", "rate_limited", "quota_exceeded", "resource_exhausted")
        or any(
            tok in message
            for tok in (
                "resource_exhausted",
                "rate limit",
                "rate-limit",
                "quota exceeded",
                "too many requests",
            )
        )
    ):
        return "rate_limit_429"

    if _is_overload_error_payload(error_obj):
        return "overload_503"
    return None


def _is_overload_error_payload(error_obj: Any) -> bool:
    """True, если error payload внутри HTTP 200 означает временную перегрузку (503/UNAVAILABLE)."""
    if error_obj is None:
        return False
    if isinstance(error_obj, str):
        lower = error_obj.lower()
        return any(
            tok in lower
            for tok in (
                "503",
                "overloaded",
                "high demand",
                "temporarily unavailable",
                "unavailable",
            )
        )
    if isinstance(error_obj, dict):
        code = error_obj.get("code")
        status = str(error_obj.get("status") or "").upper()
        message = str(error_obj.get("message") or "").lower()
        metadata = error_obj.get("metadata") if isinstance(error_obj.get("metadata"), dict) else {}
    else:
        code = getattr(error_obj, "code", None)
        status = str(getattr(error_obj, "status", "") or "").upper()
        message = str(getattr(error_obj, "message", "") or "").lower()
        raw_meta = getattr(error_obj, "metadata", None)
        metadata = raw_meta if isinstance(raw_meta, dict) else {}

    if str(code) == "503" or status == "UNAVAILABLE":
        return True
    if str(metadata.get("provider_error_code", "")) == "503":
        return True
    error_type = str(metadata.get("error_type") or "").lower()
    if error_type in ("provider_overloaded", "overloaded", "unavailable"):
        return True
    return any(
        tok in message
        for tok in ("overloaded", "high demand", "temporarily unavailable", "provider_overloaded")
    )


class ByokPolicyViolationError(RuntimeError):
    """Ответ OpenRouter нарушил политику Google AI Studio BYOK (утечка в shared capacity)."""


def _get_usage_field(usage: Any, name: str) -> Any:
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage.get(name)
    model_extra = getattr(usage, "model_extra", None)
    if isinstance(model_extra, dict) and name in model_extra:
        return model_extra[name]
    return getattr(usage, name, None)


def _parse_numeric_cost(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw)
        except ValueError:
            return None
    return None


def _assert_byok_usage(resp: Any, *, model: str) -> None:
    """Остановить вызов без ретраев, если OpenRouter обслужил запрос вне BYOK."""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return
    is_byok = _get_usage_field(usage, "is_byok")
    if is_byok is False:
        raise ByokPolicyViolationError(
            f"Нарушение политики Google AI Studio BYOK для модели {model}: "
            "OpenRouter вернул usage.is_byok=False (использована shared capacity / "
            "кредиты OpenRouter). Включите 'Never use shared capacity' в настройках BYOK."
        )
    if is_byok is not True:
        for field_name in ("cost", "total_cost"):
            cost_val = _parse_numeric_cost(_get_usage_field(usage, field_name))
            if cost_val is not None and cost_val > 0:
                raise ByokPolicyViolationError(
                    f"Нарушение политики Google AI Studio BYOK для модели {model}: "
                    f"OpenRouter вернул usage.{field_name}={cost_val} без подтверждения "
                    "is_byok=True. Проверьте настройку 'Never use shared capacity' в OpenRouter."
                )


def _detect_image_mime(image: bytes) -> str:
    """Определяет MIME по магическим байтам. По умолчанию — png (обратная совместимость)."""
    if image.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if image.startswith(b"\x89PNG"):
        return "image/png"
    return "image/png"


def _build_messages(prompt: str, images: list[bytes] | None) -> list[dict]:
    if not images:
        return [{"role": "user", "content": prompt}]
    content: list[dict] = [{"type": "text", "text": prompt}]
    for image in images:
        b64 = base64.b64encode(image).decode()
        mime = _detect_image_mime(image)
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            }
        )
    return [{"role": "user", "content": content}]


class LlmClient:
    """Тонкая обёртка над AsyncOpenAI (OpenRouter) с единым бюджетом попыток и сроком."""

    def __init__(
        self,
        async_openai_client: Any,
        cooldown: ModelCooldown,
        *,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        upstream_budget_s: float = _UPSTREAM_BUDGET_S,
        max_attempts_required: int = _DEFAULT_MAX_ATTEMPTS_REQUIRED,
        max_attempts_optional: int = _DEFAULT_MAX_ATTEMPTS_OPTIONAL,
        operation_deadline_s: float | None = None,
        request_timeout_s: float = _DEFAULT_REQUEST_TIMEOUT_S,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        jitter: Callable[[], float] | None = None,
        telemetry: RouterTelemetrySink | None = None,
        pacer: GlobalQuotaPacer | None = None,
        quota_key_id: str | None = None,
        quota_project_group: str | None = None,
    ) -> None:
        self._client = async_openai_client
        self._cooldown = cooldown
        self._max_tokens = max_tokens
        self._max_attempts_required = max(1, int(max_attempts_required))
        self._max_attempts_optional = max(1, int(max_attempts_optional))
        self._operation_deadline_s = (
            float(operation_deadline_s)
            if operation_deadline_s is not None
            else float(upstream_budget_s)
        )
        self._request_timeout_s = float(request_timeout_s)
        self._clock = clock or time.monotonic
        self._sleep = sleep
        self._jitter = jitter or random.random
        self._jitter_explicit = jitter is not None
        self._telemetry = telemetry
        self._pacer = pacer
        self._quota_key_id = quota_key_id
        self._quota_project_group = quota_project_group

    @property
    def pacer(self) -> GlobalQuotaPacer | None:
        return self._pacer

    def effective_tpm_for(self, models: list[str]) -> int | None:
        """Вернуть эффективный лимит входных токенов в минуту (с 20% запасом) для списка моделей."""
        if self._pacer is None or not models:
            return None
        tpms: list[int] = []
        for model in models:
            scope = self._pacer.policy.resolve_scope(
                model,
                key_id=self._quota_key_id,
                project_group=self._quota_project_group,
            )
            eff = self._pacer.policy.effective_tpm(scope)
            if eff is not None:
                tpms.append(eff)
        return min(tpms) if tpms else None

    async def reserve_task_budget(
        self,
        *,
        task_id: str,
        models: list[str],
        required_requests: int,
        estimated_input_tokens: int = 0,
    ) -> TaskReservationDecision | None:
        """Зарезервировать суточный бюджет RPD для обязательных запросов задачи.

        Проверяет уникальные области квоты по списку `models` в порядке приоритета;
        если ни одна модель не может гарантировать требуемое число запросов,
        поднимает `LlmCallError(outcome="quota_blocked", quota_kind="rpd_exhausted")`
        с ближайшим `next_available_at`.
        """
        if self._pacer is None or not models or required_requests <= 0:
            return None
        safe_models = sanitize_stage_models(models, stage="task_budget")
        if not safe_models:
            return None
        seen_scopes: set[str] = set()
        earliest_next_at: datetime | None = None
        earliest_scope_key: str | None = None
        first_scope_key: str | None = None
        any_deferrable = False
        all_zero_limit = True
        for model in safe_models:
            scope = self._pacer.policy.resolve_scope(
                model,
                key_id=self._quota_key_id,
                project_group=self._quota_project_group,
            )
            if scope.key in seen_scopes:
                continue
            seen_scopes.add(scope.key)
            if first_scope_key is None:
                first_scope_key = scope.key
            decision = await self._pacer.reserve_task_budget(
                task_id=task_id,
                model=model,
                required_requests=required_requests,
                estimated_input_tokens=estimated_input_tokens,
                key_id=self._quota_key_id,
                project_group=self._quota_project_group,
            )
            if decision.granted:
                return decision
            if decision.reason == "rpd_zero_limit":
                continue
            all_zero_limit = False
            any_deferrable = True
            if decision.next_available_at is not None and (
                earliest_next_at is None or decision.next_available_at < earliest_next_at
            ):
                earliest_next_at = decision.next_available_at
                earliest_scope_key = scope.key
        if all_zero_limit and not any_deferrable:
            raise LlmCallError(
                f"Нулевой суточный лимит RPD для задачи {task_id} "
                f"(модели: {', '.join(safe_models)}); откладывание невозможно",
                outcome="rpd_zero_limit",
                attempts_used=0,
                indeterminate=False,
                tried_models=tuple(safe_models),
                quota_kind="rpd_zero_limit",
                quota_scope=first_scope_key,
                next_available_at=None,
                rpd_deferrable=False,
            )
        next_at_ts = earliest_next_at.timestamp() if earliest_next_at is not None else None
        next_iso = _format_utc_iso(next_at_ts) if next_at_ts is not None else "unknown"
        raise LlmCallError(
            f"Недостаточно суточного бюджета RPD для задачи {task_id} "
            f"(требуется {required_requests} обязательных запросов, "
            f"модели: {', '.join(safe_models)}); следующая возможность: {next_iso}",
            outcome="quota_blocked",
            attempts_used=0,
            indeterminate=False,
            tried_models=tuple(safe_models),
            quota_kind="rpd_exhausted",
            quota_scope=earliest_scope_key or first_scope_key,
            next_available_at=next_at_ts,
            rpd_deferrable=True,
        )

    async def release_task_reservation(
        self,
        *,
        task_id: str,
        model: str | None = None,
    ) -> int:
        """Освободить неиспользованный суточный резерв задачи (защищено от отмены)."""
        if self._pacer is None:
            return 0
        return await asyncio.shield(
            self._pacer.release_task_reservation(
                task_id=task_id,
                model=model,
                key_id=self._quota_key_id,
                project_group=self._quota_project_group,
            )
        )

    async def _wait(self, delay: float) -> None:
        sleep_fn = self._sleep or asyncio.sleep
        await sleep_fn(delay)

    def _compute_overload_backoff(self, retry_no: int) -> float:
        base = _NETWORK_BACKOFF_S * (2 ** max(0, retry_no - 1))
        if base <= 0:
            return 0.0
        jitter_val = min(1.0, max(0.0, float(self._jitter())))
        return base * (0.75 + 0.5 * jitter_val)

    async def call(
        self,
        prompt: str,
        models: list[str],
        images: list[bytes] | None = None,
        *,
        on_usage: UsageCallback | Callable[[dict], Awaitable[None]] | None = None,
        response_json: bool = False,
        response_schema: dict | None = None,
        response_schema_name: str = "response",
        effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        retries: int | None = None,
        optional: bool | None = None,
        deadline_s: float | None = None,
        stage: str | None = None,
        work_unit: str | None = None,
        stop_on_outcomes: Collection[str] = (),
    ) -> str:
        outer_op = current_operation()
        if outer_op is not None:
            outer_op.attach_sink(self._telemetry)
            op_cm = nullcontext(outer_op)
        else:
            op_cm = llm_operation(
                stage=stage or "unknown",
                work_unit=work_unit or "direct",
                sink=self._telemetry,
                clock=self._clock,
                optional=bool(optional),
            )

        with op_cm as op:
            return await self._call_with_operation(
                op=op,
                prompt=prompt,
                models=models,
                images=images,
                on_usage=on_usage,
                response_json=response_json,
                response_schema=response_schema,
                response_schema_name=response_schema_name,
                effort=effort,
                temperature=temperature,
                max_tokens=max_tokens,
                retries=retries,
                optional=optional,
                deadline_s=deadline_s,
                stop_on_outcomes=stop_on_outcomes,
            )

    async def _call_with_operation(
        self,
        *,
        op: ActiveOperation,
        prompt: str,
        models: list[str],
        images: list[bytes] | None,
        on_usage: UsageCallback | Callable[[dict], Awaitable[None]] | None,
        response_json: bool,
        response_schema: dict | None,
        response_schema_name: str,
        effort: str | None,
        temperature: float | None,
        max_tokens: int | None,
        retries: int | None,
        optional: bool | None,
        deadline_s: float | None,
        stop_on_outcomes: Collection[str] = (),
    ) -> str:
        stop_outcomes = frozenset(stop_on_outcomes)
        # Защитная проверка на границе клиента: ни одна Hydrogen/неразрешённая
        # модель не должна уйти в HTTP-запрос, даже если список собрали в обход Settings.
        safe_models = sanitize_stage_models(models, stage="LlmClient.call")
        is_optional = op.optional if optional is None else optional
        resolved_max_attempts = (
            retries
            if retries is not None
            else (self._max_attempts_optional if is_optional else self._max_attempts_required)
        )
        resolved_deadline_s = (
            self._operation_deadline_s if deadline_s is None else float(deadline_s)
        )
        op.ensure_budget(
            max_attempts=resolved_max_attempts,
            deadline_s=resolved_deadline_s,
            clock=self._clock,
        )
        op.set_request_metadata(
            prompt_chars=len(prompt),
            prompt_bytes=len(prompt.encode("utf-8")),
            effort=effort,
        )
        messages = _build_messages(prompt, images)
        token_estimate = estimate_input_tokens(
            prompt=prompt,
            response_schema=response_schema,
            response_schema_name=response_schema_name,
            response_json=response_json,
            images=images,
        )
        priority = "optional" if is_optional else "required"
        extra_body: dict[str, Any] = {"provider": dict(BYOK_PROVIDER)}
        if effort is not None:
            extra_body["reasoning"] = {"effort": effort, "exclude": True}

        last_error: Exception | None = None
        # Причина попадает в текст итоговой ошибки, а по нему error_classifier
        # выбирает error_code задачи — поэтому она всегда от последней ошибки.
        last_reason = "ни одной попытки"
        last_outcome = "budget_exhausted"
        last_indeterminate = False
        last_quota_kind: str | None = None
        last_quota_scope: str | None = None
        last_next_available_at: float | None = None
        last_retry_after_s: float | None = None
        blocked_info: CooldownBlock | None = None
        blocked_scope: str | None = None
        blocked_daily_limit: int | None = None
        rpd_blocked_models: dict[str, tuple[str | None, float]] = {}
        zero_limit_models: set[str] = set()
        tried: list[str] = []
        deadline_expired = False
        preferred_model: str | None = None
        local_excluded: set[str] = set()
        overload_retries = 0

        async def _handle_overload(
            failed_model: str,
            err: Exception,
            attempt_num: int,
        ) -> tuple[bool, bool, float | None]:
            """Единая обработка HTTP 503 и overload payload внутри HTTP 200.

            Возвращает (should_continue, expired_deadline, wait_before_retry_s).
            Ожидание выполняется снаружи, уже после освобождения permit в pacer.
            """
            nonlocal preferred_model, overload_retries
            overload_retries += 1
            local_opened = await self._cooldown.record_overload(failed_model)
            store_opened = False
            if self._pacer is not None:
                store_opened, store_until = await self._pacer.record_overload(
                    model=failed_model,
                    key_id=self._quota_key_id,
                    project_group=self._quota_project_group,
                )
                if store_opened and store_until is not None and not local_opened:
                    ttl = max(0.0, store_until.timestamp() - self._cooldown.now())
                    await self._cooldown.mark_rate_limited(failed_model, ttl, kind="upstream_5xx")
            circuit_opened = local_opened or store_opened
            if circuit_opened:
                preferred_model = None
                op.set_next_route_change_reason("upstream_5xx")
                if self._pacer is not None and not store_opened:
                    cd_block = await self._cooldown.next_available([failed_model])
                    if cd_block is not None:
                        await self._pacer.record_block(
                            model=failed_model,
                            blocked_until=cd_block.blocked_until,
                            kind="upstream_5xx",
                            key_id=self._quota_key_id,
                            project_group=self._quota_project_group,
                        )
            else:
                # Одиночный 503: повторяем на той же модели с backoff+jitter,
                # не переключая остальные разделы на резерв.
                preferred_model = failed_model
                op.set_next_route_change_reason("overload_retry_same_model")

            if op.remaining_attempts is not None and op.remaining_attempts <= 0:
                return False, False, None
            remaining_after = op.remaining_seconds(self._clock())
            if remaining_after is not None and remaining_after <= 0:
                return False, True, None

            if circuit_opened:
                wait = await self._cooldown.seconds_until_free(safe_models)
                if wait <= 0:
                    wait = self._compute_overload_backoff(overload_retries)
            else:
                wait = self._compute_overload_backoff(overload_retries)

            if remaining_after is not None and wait >= remaining_after:
                return False, True, None
            logger.warning(
                "Апстрим перегружен (%s), попытка %d/%d, ждём %.2f с: %s",
                failed_model,
                attempt_num,
                op.max_attempts or attempt_num,
                wait,
                err,
            )
            return True, False, wait

        async def _handle_rate_limit_429(
            failed_model: str,
            err_payload: Any,
            err_exc: Exception,
            *,
            from_http200: bool = False,
        ) -> tuple[bool, bool]:
            """Единая обработка 429 (HTTP 429 и error payload внутри HTTP 200).

            Возвращает (should_retry, should_break).
            """
            nonlocal preferred_model, last_error, last_reason, last_outcome, last_indeterminate
            nonlocal last_quota_kind, last_quota_scope, last_retry_after_s, last_next_available_at
            preferred_model = None
            if from_http200:
                op.reject("rate_limited", fallback_sink=self._telemetry)
            op.set_next_route_change_reason("rate_limit_429")
            last_error = err_exc
            last_reason = "429/RESOURCE_EXHAUSTED"
            last_outcome = "rate_limit"
            last_indeterminate = False
            parsed = parse_rate_limit_error(
                err_payload,
                seconds_to_midnight=self._cooldown.seconds_to_midnight(),
                now=self._cooldown.now(),
            )
            scope_key = (
                self._pacer.policy.resolve_scope(
                    failed_model,
                    key_id=self._quota_key_id,
                    project_group=self._quota_project_group,
                ).key
                if self._pacer is not None
                else f"{self._quota_project_group or 'default'}::{failed_model}"
            )
            if parsed.is_zero_limit:
                zero_limit_models.add(failed_model)
                local_excluded.add(failed_model)
                last_quota_kind = "rpd_zero_limit"
                last_quota_scope = scope_key
                last_outcome = "rpd_zero_limit"
                last_reason = "429/RPD_ZERO_LIMIT"
                last_next_available_at = None
                last_retry_after_s = None
                op.record_quota_cooldown(
                    model=failed_model,
                    quota_kind="rpd_zero_limit",
                    retry_after_s=0.0,
                    outcome="rpd_zero_limit",
                    quota_scope=scope_key,
                    quota_source="provider",
                    fallback_sink=self._telemetry,
                )
                if set(safe_models).issubset(zero_limit_models):
                    return False, True
                return True, False

            effective_ttl = await self._cooldown.mark_rate_limited(
                failed_model, parsed.ttl_seconds, kind=parsed.kind
            )
            next_at = self._cooldown.now() + effective_ttl
            if self._pacer is not None:
                await self._pacer.record_block(
                    model=failed_model,
                    blocked_until=next_at,
                    kind=parsed.kind,
                    key_id=self._quota_key_id,
                    project_group=self._quota_project_group,
                )
            last_quota_kind = parsed.kind
            last_quota_scope = scope_key
            last_retry_after_s = effective_ttl
            last_next_available_at = next_at
            if parsed.kind == "rpd":
                rpd_blocked_models[failed_model] = (scope_key, next_at)
            op.record_quota_cooldown(
                model=failed_model,
                quota_kind=parsed.kind,
                retry_after_s=effective_ttl,
                next_available_at=next_at,
                outcome="rate_limited",
                quota_scope=scope_key,
                quota_source="provider",
                fallback_sink=self._telemetry,
            )
            prev_rpd = [
                p for p in parsed.previous_errors if p.kind == "rpd" and not p.is_zero_limit
            ]
            if prev_rpd and parsed.kind != "rpd":
                max_rpd_ttl = max(p.ttl_seconds for p in prev_rpd)
                rpd_ttl = await self._cooldown.mark_rate_limited(
                    failed_model, max_rpd_ttl, kind="rpd"
                )
                rpd_until = self._cooldown.now() + rpd_ttl
                if self._pacer is not None:
                    await self._pacer.record_block(
                        model=failed_model,
                        blocked_until=rpd_until,
                        kind="rpd",
                        key_id=self._quota_key_id,
                        project_group=self._quota_project_group,
                    )
                last_quota_kind = "rpd"
                last_quota_scope = scope_key
                last_retry_after_s = rpd_ttl
                last_next_available_at = rpd_until
                rpd_blocked_models[failed_model] = (scope_key, rpd_until)
                op.record_quota_cooldown(
                    model=failed_model,
                    quota_kind="rpd",
                    retry_after_s=rpd_ttl,
                    next_available_at=rpd_until,
                    outcome="rate_limit_previous_rpd",
                    quota_scope=scope_key,
                    quota_source="provider",
                    fallback_sink=self._telemetry,
                )
            logger.warning(
                "Лимит квоты 429 (%s) для %s: блокировка %.1f с до %s",
                last_quota_kind or parsed.kind,
                failed_model,
                last_retry_after_s if last_retry_after_s is not None else effective_ttl,
                _format_utc_iso(
                    last_next_available_at if last_next_available_at is not None else next_at
                ),
            )
            return True, False

        async def _handle_byok_auth_401(
            failed_model: str,
            err_payload: Any,
            err_exc: Exception,
            *,
            from_http200: bool = False,
        ) -> None:
            """Единая обработка отказа Google BYOK 401 (HTTP 401 или HTTP 200 payload)."""
            nonlocal preferred_model, last_error, last_reason, last_outcome, last_quota_kind
            nonlocal last_indeterminate, last_retry_after_s, last_next_available_at
            preferred_model = None
            if from_http200:
                op.reject("auth_error", fallback_sink=self._telemetry)
            op.set_next_route_change_reason("byok_auth_error")
            last_error = err_exc
            last_reason = "401: BYOK-ключ отклонён"
            last_outcome = "auth_error"
            last_quota_kind = "byok_auth"
            last_indeterminate = False
            logger.warning(
                "Google BYOK credential rejected for %s; trying next model",
                failed_model,
            )
            effective_ttl = await self._cooldown.mark_rate_limited(
                failed_model, _BYOK_AUTH_COOLDOWN_S, kind="byok_auth"
            )
            byok_until = self._cooldown.now() + effective_ttl
            if self._pacer is not None:
                await self._pacer.record_block(
                    model=failed_model,
                    blocked_until=byok_until,
                    kind="byok_auth",
                    key_id=self._quota_key_id,
                    project_group=self._quota_project_group,
                )
            parsed_auth = parse_rate_limit_error(
                err_payload,
                seconds_to_midnight=self._cooldown.seconds_to_midnight(),
                now=self._cooldown.now(),
            )
            prev_rpd = [
                p for p in parsed_auth.previous_errors if p.kind == "rpd" and not p.is_zero_limit
            ]
            if prev_rpd:
                max_rpd_ttl = max(p.ttl_seconds for p in prev_rpd)
                effective_ttl = await self._cooldown.mark_rate_limited(
                    failed_model, max_rpd_ttl, kind="rpd"
                )
                rpd_until = self._cooldown.now() + effective_ttl
                if self._pacer is not None:
                    await self._pacer.record_block(
                        model=failed_model,
                        blocked_until=rpd_until,
                        kind="rpd",
                        key_id=self._quota_key_id,
                        project_group=self._quota_project_group,
                    )
                op.record_quota_cooldown(
                    model=failed_model,
                    quota_kind="rpd",
                    retry_after_s=effective_ttl,
                    next_available_at=rpd_until,
                    outcome="byok_auth_previous_rpd",
                    quota_source="provider",
                    fallback_sink=self._telemetry,
                )
            last_retry_after_s = effective_ttl
            last_next_available_at = self._cooldown.now() + effective_ttl

        while True:
            if op.remaining_attempts is not None and op.remaining_attempts <= 0:
                break
            remaining_s = op.remaining_seconds(self._clock())
            if remaining_s is not None and remaining_s <= 0:
                deadline_expired = True
                if last_error is None:
                    last_reason = "истёк срок операции"
                break

            acquired_permit: AcquiredPermit | None = None
            permit_outcome = "released"
            sent_to_transport = False
            actual_input_tokens: int | None = None
            pending_backoff_wait: float | None = None
            should_retry = False
            should_break = False

            if self._pacer is not None:
                try:
                    pacer_res = await self._pacer.acquire(
                        safe_models,
                        exclude=local_excluded or None,
                        preferred=preferred_model,
                        wait_timeout_s=remaining_s,
                        task_id=op.task_id,
                        stage=op.stage,
                        key_id=self._quota_key_id,
                        project_group=self._quota_project_group,
                        operation=op,
                        estimated_input_tokens=token_estimate.total_tokens,
                        priority=priority,
                    )
                except TimeoutError:
                    deadline_expired = True
                    if last_error is None:
                        last_reason = "истёк срок операции"
                    break
                if isinstance(pacer_res, QuotaAcquireBlocked):
                    block = pacer_res.block
                    blocked_info = block
                    blocked_scope = pacer_res.quota_scope
                    blocked_daily_limit = pacer_res.daily_requests_limit
                    if pacer_res.reason == "rpd_zero_limit":
                        op.record_quota_cooldown(
                            model=block.model,
                            quota_kind="rpd_zero_limit",
                            retry_after_s=0.0,
                            outcome="rpd_zero_limit",
                            quota_scope=pacer_res.quota_scope,
                            quota_source="local_forecast",
                            daily_requests_used=pacer_res.daily_requests_used,
                            daily_requests_limit=0,
                            fallback_sink=self._telemetry,
                        )
                        raise LlmCallError(
                            f"Нулевой суточный лимит RPD для всех допустимых моделей "
                            f"({', '.join(safe_models)}); откладывание невозможно",
                            outcome="rpd_zero_limit",
                            attempts_used=op.attempts_used,
                            indeterminate=False,
                            tried_models=tuple(tried),
                            quota_kind="rpd_zero_limit",
                            quota_scope=pacer_res.quota_scope,
                            rpd_deferrable=False,
                        )
                    if pacer_res.reason == "tpm_oversized":
                        op.record_quota_cooldown(
                            model=block.model,
                            quota_kind="tpm_oversized",
                            retry_after_s=0.0,
                            outcome="tpm_oversized",
                            quota_scope=pacer_res.quota_scope,
                            quota_source="local_forecast",
                            estimated_input_tokens=pacer_res.estimated_input_tokens,
                            effective_tpm=pacer_res.effective_tpm,
                            fallback_sink=self._telemetry,
                        )
                        raise LlmCallError(
                            f"Запрос на {pacer_res.estimated_input_tokens} входных токенов "
                            f"превышает допустимое окно TPM ({pacer_res.effective_tpm}) "
                            f"для всех моделей ({', '.join(safe_models)})",
                            outcome="tpm_oversized",
                            attempts_used=op.attempts_used,
                            indeterminate=False,
                            tried_models=tuple(tried),
                            quota_kind="tpm_oversized",
                        )
                    if pacer_res.unknown_probes_exhausted:
                        op.record_quota_cooldown(
                            model=block.model,
                            quota_kind=block.kind,
                            retry_after_s=block.remaining_seconds,
                            next_available_at=block.blocked_until,
                            outcome="unknown_probes_exhausted",
                            quota_scope=pacer_res.quota_scope,
                            quota_source=pacer_res.quota_source,
                            daily_requests_used=pacer_res.daily_requests_used,
                            daily_requests_limit=pacer_res.daily_requests_limit,
                            fallback_sink=self._telemetry,
                        )
                        logger.warning(
                            "Исчерпаны пробы 429 unknown для всех моделей (%s); "
                            "следующая попытка не ранее %s (через %.1f с)",
                            ", ".join(safe_models),
                            _format_utc_iso(block.blocked_until),
                            block.remaining_seconds,
                        )
                        break
                    op.record_quota_cooldown(
                        model=block.model,
                        quota_kind=block.kind,
                        retry_after_s=block.remaining_seconds,
                        next_available_at=block.blocked_until,
                        outcome=(
                            pacer_res.reason
                            if pacer_res.reason in ("rpd_exhausted", "rpd_reserved_for_required")
                            else "all_models_blocked"
                        ),
                        quota_scope=pacer_res.quota_scope,
                        quota_source=pacer_res.quota_source,
                        daily_requests_used=pacer_res.daily_requests_used,
                        daily_requests_limit=pacer_res.daily_requests_limit,
                        fallback_sink=self._telemetry,
                    )
                    deadline_expired = True
                    logger.warning(
                        "Все модели заблокированы (%s, следующая попытка %s через %.1f с), "
                        "что превышает остаток срока операции (%.1f с)",
                        block.kind,
                        _format_utc_iso(block.blocked_until),
                        block.remaining_seconds,
                        remaining_s if remaining_s is not None else 0.0,
                    )
                    break
                acquired_permit = pacer_res
                model = acquired_permit.model
                is_probe = acquired_permit.is_probe
            elif type(self._cooldown).acquire is not ModelCooldown.acquire:
                candidates = [m for m in safe_models if m not in local_excluded] or safe_models
                model, is_probe = await self._cooldown.acquire(candidates), False
            elif hasattr(self._cooldown, "try_acquire_with_probe"):
                picked, block, wait_events = await self._cooldown.try_acquire_with_probe(
                    safe_models,
                    exclude=local_excluded or None,
                    preferred=preferred_model,
                )
                if block is not None:
                    if block.kind == "unknown":
                        candidates = [
                            m for m in safe_models if m not in local_excluded
                        ] or safe_models
                        all_unknown_exhausted = True
                        for candidate in candidates:
                            if not await self._cooldown.unknown_probes_exhausted(candidate):
                                all_unknown_exhausted = False
                                break
                        if all_unknown_exhausted:
                            blocked_info = block
                            op.record_quota_cooldown(
                                model=block.model,
                                quota_kind=block.kind,
                                retry_after_s=block.remaining_seconds,
                                next_available_at=block.blocked_until,
                                outcome="unknown_probes_exhausted",
                                fallback_sink=self._telemetry,
                            )
                            logger.warning(
                                "Исчерпаны пробы 429 unknown для всех моделей (%s); "
                                "следующая попытка не ранее %s (через %.1f с)",
                                ", ".join(candidates),
                                _format_utc_iso(block.blocked_until),
                                block.remaining_seconds,
                            )
                            break

                    op.record_quota_cooldown(
                        model=block.model,
                        quota_kind=block.kind,
                        retry_after_s=block.remaining_seconds,
                        next_available_at=block.blocked_until,
                        outcome="all_models_blocked",
                        fallback_sink=self._telemetry,
                    )
                    if remaining_s is not None and block.remaining_seconds >= remaining_s:
                        deadline_expired = True
                        blocked_info = block
                        logger.warning(
                            "Все модели заблокированы (%s, следующая попытка %s через %.1f с), "
                            "что превышает остаток срока операции (%.1f с)",
                            block.kind,
                            _format_utc_iso(block.blocked_until),
                            block.remaining_seconds,
                            remaining_s,
                        )
                        break
                    logger.warning(
                        "Все модели заблокированы (%s); ждём %.1f с до %s",
                        block.kind,
                        block.remaining_seconds,
                        _format_utc_iso(block.blocked_until),
                    )
                    wait_s = block.remaining_seconds
                    if (
                        block.kind in ("rpm", "tpm")
                        and wait_s > 0
                        and (self._sleep is None or self._jitter_explicit)
                    ):
                        jitter_val = max(0.0, min(1.0, float(self._jitter())))
                        wait_s += min(0.5, wait_s * 0.15) * jitter_val
                        if remaining_s is not None:
                            wait_s = min(wait_s, max(0.0, remaining_s))
                    await self._wait(wait_s)
                    continue
                if picked is None:
                    try:
                        await self._cooldown.wait_for_probe(wait_events, timeout_s=remaining_s)
                    except TimeoutError:
                        deadline_expired = True
                        if last_error is None:
                            last_reason = "истёк срок операции"
                        break
                    continue
                model, is_probe = picked
            else:
                try:
                    model, is_probe = await self._cooldown.acquire_with_probe(
                        safe_models,
                        exclude=local_excluded or None,
                        preferred=preferred_model,
                        wait_timeout_s=remaining_s,
                    )
                except TimeoutError:
                    deadline_expired = True
                    if last_error is None:
                        last_reason = "истёк срок операции"
                    break
            probe_settled = not is_probe
            try:
                # Повторная проверка срока после acquire: ожидание или отмена до
                # отправки не расходуют попытку.
                remaining_s = op.remaining_seconds(self._clock())
                if remaining_s is not None and remaining_s <= 0:
                    deadline_expired = True
                    if last_error is None:
                        last_reason = "истёк срок операции"
                    break

                if model not in tried:
                    tried.append(model)
                attempt_timeout = (
                    min(self._request_timeout_s, remaining_s)
                    if remaining_s is not None
                    else self._request_timeout_s
                )
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens or self._max_tokens,
                    "extra_body": extra_body,
                    "timeout": attempt_timeout,
                }
                if response_schema is not None:
                    # strict-режим: провайдер обязан вернуть все поля схемы, тогда как
                    # json_object гарантирует лишь синтаксически валидный JSON.
                    kwargs["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": response_schema_name,
                            "strict": True,
                            "schema": response_schema,
                        },
                    }
                elif response_json:
                    kwargs["response_format"] = {"type": "json_object"}
                if temperature is not None:
                    kwargs["temperature"] = temperature

                attempt_no = op.consume_attempt()
                op.begin_attempt(attempt_no, model)
                attempt_started = self._clock()
                sent_to_transport = True
                try:
                    resp = await asyncio.wait_for(
                        self._client.chat.completions.create(**kwargs),
                        timeout=attempt_timeout,
                    )
                except asyncio.CancelledError:
                    permit_outcome = "cancelled"
                    elapsed_ms = round((self._clock() - attempt_started) * 1000.0, 3)
                    if not op.transport_recorded_current:
                        op.record_http_attempt(
                            model=model,
                            http_status=None,
                            outcome="cancelled",
                            duration_ms=elapsed_ms,
                            indeterminate=True,
                            fallback_sink=self._telemetry,
                        )
                    else:
                        op.mark_indeterminate(
                            "cancelled",
                            model=model,
                            duration_ms=elapsed_ms,
                            fallback_sink=self._telemetry,
                        )
                    raise
                except openai.RateLimitError as error:
                    permit_outcome = "rate_limited"
                    if not op.transport_recorded_current:
                        op.record_http_attempt(
                            model=model,
                            http_status=429,
                            outcome="rate_limited",
                            duration_ms=round((self._clock() - attempt_started) * 1000.0, 3),
                            fallback_sink=self._telemetry,
                        )
                    retry_429, break_429 = await _handle_rate_limit_429(
                        model, error, error, from_http200=False
                    )
                    probe_settled = True
                    if break_429:
                        should_break = True
                    elif retry_429:
                        should_retry = True
                except openai.AuthenticationError as error:
                    permit_outcome = "auth_error"
                    preferred_model = None
                    if not op.transport_recorded_current:
                        op.record_http_attempt(
                            model=model,
                            http_status=getattr(error, "status_code", 401),
                            outcome="auth_error",
                            duration_ms=round((self._clock() - attempt_started) * 1000.0, 3),
                            fallback_sink=self._telemetry,
                        )
                    # Невалидный общий ключ OpenRouter немедленно прекращает перебор.
                    if not _is_google_byok_auth_error(error):
                        raise
                    await _handle_byok_auth_401(model, error, error, from_http200=False)
                    probe_settled = True
                    should_retry = True
                except openai.PermissionDeniedError as error:
                    permit_outcome = "auth_error"
                    if not op.transport_recorded_current:
                        op.record_http_attempt(
                            model=model,
                            http_status=getattr(error, "status_code", 403),
                            outcome="auth_error",
                            duration_ms=round((self._clock() - attempt_started) * 1000.0, 3),
                            fallback_sink=self._telemetry,
                        )
                    raise
                except openai.InternalServerError as error:
                    status_code = getattr(error, "status_code", 503)
                    is_gateway_timeout = status_code == 504
                    permit_outcome = "gateway_timeout" if is_gateway_timeout else "upstream_error"
                    if not op.transport_recorded_current:
                        op.record_http_attempt(
                            model=model,
                            http_status=status_code,
                            outcome="upstream_error",
                            duration_ms=round((self._clock() - attempt_started) * 1000.0, 3),
                            indeterminate=is_gateway_timeout,
                            fallback_sink=self._telemetry,
                        )
                    last_error = error
                    last_reason = f"HTTP {status_code} апстрима"
                    last_outcome = (
                        "gateway_timeout" if is_gateway_timeout else "upstream_unavailable"
                    )
                    last_quota_kind = None if is_gateway_timeout else "upstream_5xx"
                    last_next_available_at = None
                    last_retry_after_s = None
                    last_indeterminate = is_gateway_timeout
                    if is_gateway_timeout:
                        preferred_model = None
                        op.set_next_route_change_reason("gateway_timeout_504")
                        if op.remaining_attempts is not None and op.remaining_attempts <= 0:
                            break
                        remaining_after = op.remaining_seconds(self._clock())
                        if remaining_after is not None and remaining_after <= 0:
                            deadline_expired = True
                            break
                        wait = self._compute_overload_backoff(attempt_no)
                        if remaining_after is not None and wait >= remaining_after:
                            deadline_expired = True
                            break
                        pending_backoff_wait = wait
                        should_retry = True
                    else:
                        should_continue, expired, wait = await _handle_overload(
                            model, error, attempt_no
                        )
                        probe_settled = True
                        if expired:
                            deadline_expired = True
                        if should_continue:
                            pending_backoff_wait = wait
                            should_retry = True
                        else:
                            should_break = True
                except (openai.APITimeoutError, openai.APIConnectionError, TimeoutError) as error:
                    preferred_model = None
                    is_timeout = isinstance(error, (openai.APITimeoutError, TimeoutError))
                    outcome_name = "timeout" if is_timeout else "network_error"
                    permit_outcome = outcome_name
                    elapsed_ms = round((self._clock() - attempt_started) * 1000.0, 3)
                    if not op.transport_recorded_current:
                        op.record_http_attempt(
                            model=model,
                            http_status=None,
                            outcome=outcome_name,
                            duration_ms=elapsed_ms,
                            indeterminate=True,
                            fallback_sink=self._telemetry,
                        )
                    else:
                        op.mark_indeterminate(
                            outcome_name,
                            model=model,
                            duration_ms=elapsed_ms,
                            fallback_sink=self._telemetry,
                        )
                    op.set_next_route_change_reason(outcome_name)
                    # Таймаут/сетевой флап конкретного входа не закрывает здоровый маршрут.
                    last_error = error
                    last_reason = "таймаут запроса" if is_timeout else "сетевые ошибки"
                    last_outcome = outcome_name
                    last_quota_kind = None
                    last_next_available_at = None
                    last_retry_after_s = None
                    last_indeterminate = True
                    if op.remaining_attempts is not None and op.remaining_attempts <= 0:
                        break
                    remaining_after = op.remaining_seconds(self._clock())
                    if remaining_after is not None and remaining_after <= 0:
                        deadline_expired = True
                        break
                    wait = _NETWORK_BACKOFF_S * attempt_no
                    if remaining_after is not None and wait >= remaining_after:
                        deadline_expired = True
                        break
                    logger.warning(
                        "Сетевая ошибка OpenRouter (%s), попытка %d/%d: %s",
                        model,
                        attempt_no,
                        op.max_attempts or attempt_no,
                        error,
                    )
                    pending_backoff_wait = wait
                    should_retry = True
                except json.JSONDecodeError as error:
                    permit_outcome = "invalid_json"
                    preferred_model = None
                    if not op.transport_recorded_current:
                        op.record_http_attempt(
                            model=model,
                            http_status=200,
                            outcome="invalid_json",
                            duration_ms=round((self._clock() - attempt_started) * 1000.0, 3),
                            fallback_sink=self._telemetry,
                        )
                    op.reject("invalid_json", fallback_sink=self._telemetry)
                    op.set_next_route_change_reason("invalid_json")
                    last_error = error
                    last_reason = "невалидный JSON в ответе апстрима"
                    last_outcome = "invalid_json"
                    last_quota_kind = None
                    last_next_available_at = None
                    last_retry_after_s = None
                    last_indeterminate = False
                    logger.warning(
                        "Невалидный JSON в ответе OpenRouter (%s), попытка %d/%d: %s",
                        model,
                        attempt_no,
                        op.max_attempts or attempt_no,
                        error,
                    )
                    await self._cooldown.mark_rate_limited(
                        model, _UPSTREAM_ERROR_COOLDOWN_S, kind="invalid_json"
                    )
                    probe_settled = True
                    should_retry = True
                if not should_retry and not should_break:
                    if not op.transport_recorded_current:
                        op.record_http_attempt(
                            model=model,
                            http_status=200,
                            outcome="ok",
                            duration_ms=round((self._clock() - attempt_started) * 1000.0, 3),
                            fallback_sink=self._telemetry,
                        )
                    _assert_byok_usage(resp, model=model)
                    resp_usage = getattr(resp, "usage", None)
                    raw_prompt_tokens = getattr(resp_usage, "prompt_tokens", None)
                    if raw_prompt_tokens is not None:
                        actual_input_tokens = max(0, int(raw_prompt_tokens))

                    # Провайдер может отвалиться до начала генерации: тогда OpenRouter
                    # отдаёт 200 с телом из одной ошибки, а `choices` приходит пустым или
                    # отсутствует вовсе. Перегрузка в теле HTTP 200 обрабатывается так же,
                    # как сетевой HTTP 503.
                    choices = getattr(resp, "choices", None)
                    if not isinstance(choices, list) or not choices:
                        resp_error = getattr(resp, "error", None)
                        err_class = _classify_http200_error_payload(resp_error)
                        if err_class == "auth_401":
                            permit_outcome = "auth_error"
                            if _is_google_byok_auth_error(resp_error):
                                auth_exc = RuntimeError(
                                    f"ответ модели {model} пришёл без choices (error={resp_error})"
                                )
                                await _handle_byok_auth_401(
                                    model, resp_error, auth_exc, from_http200=True
                                )
                                probe_settled = True
                                should_retry = True
                            else:
                                op.reject("auth_error", fallback_sink=self._telemetry)
                                raise LlmCallError(
                                    f"Ошибка авторизации OpenRouter в HTTP 200 ({model}): "
                                    f"{resp_error}",
                                    outcome="auth_error",
                                    attempts_used=op.attempts_used,
                                    indeterminate=False,
                                    tried_models=tuple(tried),
                                )
                        elif err_class == "rate_limit_429":
                            permit_outcome = "rate_limited"
                            rl_exc = RuntimeError(
                                f"ответ модели {model} пришёл без choices (error={resp_error})"
                            )
                            retry_429, break_429 = await _handle_rate_limit_429(
                                model, resp_error, rl_exc, from_http200=True
                            )
                            probe_settled = True
                            if break_429:
                                should_break = True
                            elif retry_429:
                                should_retry = True
                        elif err_class == "overload_503":
                            permit_outcome = "upstream_unavailable"
                            op.reject("upstream_unavailable", fallback_sink=self._telemetry)
                            last_error = RuntimeError(
                                f"ответ модели {model} пришёл без choices (error={resp_error})"
                            )
                            last_reason = "HTTP 503 (перегрузка апстрима / без choices)"
                            last_outcome = "upstream_unavailable"
                            last_indeterminate = False
                            should_continue, expired, wait = await _handle_overload(
                                model, last_error, attempt_no
                            )
                            probe_settled = True
                            if expired:
                                deadline_expired = True
                            if should_continue:
                                pending_backoff_wait = wait
                                should_retry = True
                            else:
                                should_break = True
                        else:
                            permit_outcome = "empty_choices"
                            preferred_model = None
                            op.reject("empty_choices", fallback_sink=self._telemetry)
                            op.set_next_route_change_reason("empty_choices")
                            last_error = RuntimeError(
                                f"ответ модели {model} пришёл без choices (error={resp_error})"
                            )
                            last_reason = "ответы апстрима без choices"
                            last_outcome = "empty_choices"
                            last_quota_kind = None
                            last_next_available_at = None
                            last_retry_after_s = None
                            last_indeterminate = False
                            logger.warning("%s; пробуем следующую модель", last_error)
                            await self._cooldown.mark_rate_limited(
                                model, _UPSTREAM_ERROR_COOLDOWN_S, kind="empty_choices"
                            )
                            probe_settled = True
                            should_retry = True
                    else:
                        choice = choices[0]
                        # Апстрим может оборвать генерацию посреди потока: HTTP-ошибки нет,
                        # приходит 200 с частичным контентом и признаком отказа (RECITATION,
                        # 503 provider_overloaded, 429/401 payload, ограничение длины max_tokens).
                        choice_error = getattr(choice, "error", None)
                        resp_error = getattr(resp, "error", None)
                        inline_error = choice_error if choice_error is not None else resp_error
                        raw_finish = getattr(choice, "finish_reason", None)
                        raw_native_finish = getattr(choice, "native_finish_reason", None)
                        finish_lower = str(raw_finish or "").lower()
                        native_upper = str(raw_native_finish or "").upper()
                        if (
                            finish_lower in ("error", "recitation")
                            or native_upper == "RECITATION"
                            or choice_error
                            or resp_error
                        ):
                            is_recitation = (
                                finish_lower == "recitation" or native_upper == "RECITATION"
                            )
                            err_class = (
                                None
                                if is_recitation
                                else _classify_http200_error_payload(inline_error)
                            )
                            if err_class == "auth_401":
                                permit_outcome = "auth_error"
                                if _is_google_byok_auth_error(inline_error):
                                    auth_exc = RuntimeError(
                                        f"ответ модели {model} оборван ошибкой авторизации "
                                        f"(error={inline_error})"
                                    )
                                    await _handle_byok_auth_401(
                                        model, inline_error, auth_exc, from_http200=True
                                    )
                                    probe_settled = True
                                    should_retry = True
                                else:
                                    op.reject("auth_error", fallback_sink=self._telemetry)
                                    raise LlmCallError(
                                        f"Ошибка авторизации OpenRouter в HTTP 200 ({model}): "
                                        f"{inline_error}",
                                        outcome="auth_error",
                                        attempts_used=op.attempts_used,
                                        indeterminate=False,
                                        tried_models=tuple(tried),
                                    )
                            elif err_class == "rate_limit_429":
                                permit_outcome = "rate_limited"
                                rl_exc = RuntimeError(
                                    f"ответ модели {model} оборван лимитом квоты 429 "
                                    f"(error={inline_error})"
                                )
                                retry_429, break_429 = await _handle_rate_limit_429(
                                    model, inline_error, rl_exc, from_http200=True
                                )
                                probe_settled = True
                                if break_429:
                                    should_break = True
                                elif retry_429:
                                    should_retry = True
                            elif err_class == "overload_503":
                                permit_outcome = "upstream_unavailable"
                                op.reject("upstream_unavailable", fallback_sink=self._telemetry)
                                last_error = RuntimeError(
                                    f"ответ модели {model} оборван перегрузкой апстрима "
                                    f"(error={inline_error})"
                                )
                                last_reason = "HTTP 503 (перегрузка апстрима)"
                                last_outcome = "upstream_unavailable"
                                last_quota_kind = "upstream_5xx"
                                last_next_available_at = None
                                last_retry_after_s = None
                                last_indeterminate = False
                                should_continue, expired, wait = await _handle_overload(
                                    model, last_error, attempt_no
                                )
                                probe_settled = True
                                if expired:
                                    deadline_expired = True
                                if should_continue:
                                    pending_backoff_wait = wait
                                    should_retry = True
                                else:
                                    should_break = True
                            else:
                                reject_reason = (
                                    "recitation" if is_recitation else "truncated_response"
                                )
                                permit_outcome = reject_reason
                                op.reject(reject_reason, fallback_sink=self._telemetry)
                                op.set_next_route_change_reason(reject_reason)
                                last_error = RuntimeError(
                                    f"ответ модели {model} оборван апстримом "
                                    f"(native_finish_reason={raw_native_finish}, "
                                    f"error={choice_error})"
                                )
                                last_reason = "оборванные ответы апстрима"
                                last_outcome = reject_reason
                                last_quota_kind = None
                                last_next_available_at = None
                                last_retry_after_s = None
                                last_indeterminate = False
                                preferred_model = None
                                if is_recitation:
                                    # RECITATION — проблема конкретного входа, а не маршрута:
                                    # исключаем модель только в текущей операции, не закрывая её.
                                    local_excluded.add(model)
                                    logger.warning(
                                        "%s; пропускаем модель только для текущего запроса",
                                        last_error,
                                    )
                                else:
                                    logger.warning("%s; пробуем следующую модель", last_error)
                                    await self._cooldown.mark_rate_limited(
                                        model, _UPSTREAM_ERROR_COOLDOWN_S, kind=reject_reason
                                    )
                                    probe_settled = True
                                should_retry = True
                        elif finish_lower == "length" or native_upper in ("MAX_TOKENS", "LENGTH"):
                            permit_outcome = "length_limit"
                            preferred_model = None
                            op.reject("length_limit", fallback_sink=self._telemetry)
                            op.set_next_route_change_reason("length_limit")
                            last_error = RuntimeError(
                                f"ответ модели {model} обрезан по лимиту длины "
                                f"(finish_reason={raw_finish}, "
                                f"native_finish_reason={raw_native_finish})"
                            )
                            last_reason = "ограничение длины ответа (max_tokens/length)"
                            last_outcome = "length_limit"
                            last_quota_kind = None
                            last_next_available_at = None
                            last_retry_after_s = None
                            last_indeterminate = False
                            local_excluded.add(model)
                            logger.warning("%s; пробуем следующую модель", last_error)
                            should_retry = True
                        else:
                            message = getattr(choice, "message", None)
                            text = getattr(message, "content", None)
                            if not isinstance(text, str) or not text.strip():
                                permit_outcome = "empty_content"
                                preferred_model = None
                                op.reject("empty_content", fallback_sink=self._telemetry)
                                op.set_next_route_change_reason("empty_content")
                                last_error = RuntimeError(f"Пустой ответ от модели {model}")
                                last_reason = "пустой ответ модели"
                                last_outcome = "empty_content"
                                last_quota_kind = None
                                last_next_available_at = None
                                last_retry_after_s = None
                                last_indeterminate = False
                                logger.warning("%s; пробуем следующую модель", last_error)
                                await self._cooldown.mark_rate_limited(
                                    model, _UPSTREAM_ERROR_COOLDOWN_S, kind="empty_content"
                                )
                                probe_settled = True
                                should_retry = True
                            else:
                                permit_outcome = "ok"
                                await self._cooldown.record_success(model)
                                if self._pacer is not None:
                                    await self._pacer.record_success(
                                        model=model,
                                        key_id=self._quota_key_id,
                                        project_group=self._quota_project_group,
                                    )
                                probe_settled = True
            finally:
                if acquired_permit is not None and self._pacer is not None:
                    release_outcome = (
                        "cancelled_before_send" if not sent_to_transport else permit_outcome
                    )
                    await self._pacer.release(
                        acquired_permit,
                        outcome=release_outcome,
                        actual_input_tokens=actual_input_tokens,
                    )
                if not probe_settled:
                    self._cooldown.release_probe_nowait(model)
            if should_break:
                break
            if should_retry:
                if stop_outcomes and last_outcome in stop_outcomes:
                    break
                if pending_backoff_wait is not None:
                    await self._wait(pending_backoff_wait)
                continue
            usage = getattr(resp, "usage", None)
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            raw_resp_model = getattr(resp, "model", None)
            actual_model = (
                raw_resp_model.strip()
                if isinstance(raw_resp_model, str) and raw_resp_model.strip()
                else model
            )
            if usage is not None:
                op.record_response_with_usage(
                    model=actual_model,
                    prompt_tokens=prompt_tokens,
                    output_tokens=completion_tokens,
                    fallback_sink=self._telemetry,
                )
            await _emit_usage(
                on_usage,
                {"model": actual_model, "prompt": prompt_tokens, "output": completion_tokens},
            )
            return text

        _rpd_kinds = ("rpd", "rpd_exhausted", "rpd_reserved_for_required")

        if last_error is None and (deadline_expired or blocked_info is not None):
            if blocked_info is not None:
                next_iso = _format_utc_iso(blocked_info.blocked_until)
                is_quota = blocked_info.kind in (
                    "rpd",
                    "rpm",
                    "tpm",
                    "unknown",
                    "rpd_exhausted",
                    "rpd_reserved_for_required",
                )
                resolved_scope = blocked_scope or (
                    self._pacer.policy.resolve_scope(
                        blocked_info.model,
                        key_id=self._quota_key_id,
                        project_group=self._quota_project_group,
                    ).key
                    if self._pacer is not None
                    else f"{self._quota_project_group or 'default'}::{blocked_info.model}"
                )
                is_deferrable = (
                    priority == "required"
                    and blocked_info.kind in _rpd_kinds
                    and blocked_daily_limit != 0
                )
                marker = ", 429/RESOURCE_EXHAUSTED" if is_quota else ""
                raise LlmCallError(
                    f"Все модели заблокированы ({blocked_info.kind}{marker}); "
                    f"следующая попытка не ранее {next_iso} "
                    f"(через {blocked_info.remaining_seconds:.1f} с)",
                    outcome="quota_blocked" if is_quota else "deadline_expired",
                    attempts_used=op.attempts_used,
                    indeterminate=False,
                    tried_models=tuple(tried),
                    quota_kind=blocked_info.kind,
                    quota_scope=resolved_scope,
                    next_available_at=blocked_info.blocked_until,
                    retry_after_s=blocked_info.remaining_seconds,
                    rpd_deferrable=is_deferrable,
                )
            raise LlmCallError(
                f"Истёк срок операции LLM до отправки (использовано попыток: {op.attempts_used})",
                outcome="deadline_expired",
                attempts_used=op.attempts_used,
                indeterminate=False,
                tried_models=tuple(tried),
            )
        # Если цикл завершился до следующей итерации acquire (например, исчерпаны попытки
        # на последней незаблокированной модели), добираем актуальное состояние остальных
        # маршрутов из cooldown/pacer, чтобы не потерять rpd_deferrable или all_zero_limit.
        if (
            blocked_info is None
            and last_outcome != "auth_error"
            and safe_models
            and (rpd_blocked_models or zero_limit_models)
        ):
            now_dt = datetime.fromtimestamp(self._cooldown.now(), tz=UTC)
            for candidate in safe_models:
                if (
                    candidate in rpd_blocked_models
                    or candidate in zero_limit_models
                    or candidate in tried
                ):
                    continue
                cand_scope_key = (
                    self._pacer.policy.resolve_scope(
                        candidate,
                        key_id=self._quota_key_id,
                        project_group=self._quota_project_group,
                    ).key
                    if self._pacer is not None
                    else f"{self._quota_project_group or 'default'}::{candidate}"
                )
                cd_block = await self._cooldown.next_available([candidate])
                if cd_block is not None and cd_block.kind in _rpd_kinds:
                    rpd_blocked_models[candidate] = (cand_scope_key, cd_block.blocked_until)
                    continue
                if self._pacer is not None:
                    cand_scope = self._pacer.policy.resolve_scope(
                        candidate,
                        key_id=self._quota_key_id,
                        project_group=self._quota_project_group,
                    )
                    cand_rpd = self._pacer.policy.effective_rpd(cand_scope)
                    if cand_rpd == 0:
                        zero_limit_models.add(candidate)
                        continue
                    try:
                        snap = await self._pacer.budget_snapshot(
                            model=candidate,
                            key_id=self._quota_key_id,
                            project_group=self._quota_project_group,
                        )
                    except Exception:  # noqa: BLE001 — диагностический добор не должен маскировать исходную ошибку
                        snap = None
                    if snap is not None:
                        if (
                            snap.daily_provider_exhausted_until is not None
                            and snap.daily_provider_exhausted_until > now_dt
                        ):
                            rpd_blocked_models[candidate] = (
                                cand_scope.key,
                                snap.daily_provider_exhausted_until.timestamp(),
                            )
                        elif (
                            snap.blocked_until is not None
                            and snap.blocked_until > now_dt
                            and snap.blocked_kind in _rpd_kinds
                        ):
                            rpd_blocked_models[candidate] = (
                                cand_scope.key,
                                snap.blocked_until.timestamp(),
                            )
                        elif (
                            cand_rpd is not None
                            and cand_rpd > 0
                            and snap.daily_requests_used >= cand_rpd
                        ):
                            rpd_blocked_models[candidate] = (
                                cand_scope.key,
                                next_pacific_midnight_utc(now_dt).timestamp(),
                            )

        all_zero_limit = bool(safe_models) and set(safe_models).issubset(zero_limit_models)

        final_quota_kind = last_quota_kind
        final_quota_scope = last_quota_scope
        final_next_available_at = last_next_available_at
        final_retry_after_s = last_retry_after_s
        if blocked_info is not None and last_outcome != "auth_error" and not all_zero_limit:
            final_quota_kind = blocked_info.kind
            final_quota_scope = blocked_scope or (
                self._pacer.policy.resolve_scope(
                    blocked_info.model,
                    key_id=self._quota_key_id,
                    project_group=self._quota_project_group,
                ).key
                if self._pacer is not None
                else f"{self._quota_project_group or 'default'}::{blocked_info.model}"
            )
            final_next_available_at = blocked_info.blocked_until
            final_retry_after_s = blocked_info.remaining_seconds

        all_routes_rpd_blocked = (
            not all_zero_limit
            and last_outcome != "auth_error"
            and (
                (blocked_info is not None and blocked_info.kind in _rpd_kinds)
                or (
                    bool(safe_models)
                    and bool(rpd_blocked_models)
                    and set(safe_models).issubset(
                        set(rpd_blocked_models.keys()) | zero_limit_models
                    )
                )
            )
        )
        if blocked_info is None and all_routes_rpd_blocked and rpd_blocked_models:
            soonest_scope, soonest_ts = min(rpd_blocked_models.values(), key=lambda pair: pair[1])
            final_quota_kind = final_quota_kind if final_quota_kind in _rpd_kinds else "rpd"
            final_quota_scope = soonest_scope or final_quota_scope
            final_next_available_at = soonest_ts

        if last_outcome == "auth_error":
            final_outcome = "auth_error"
        elif all_zero_limit:
            final_outcome = "rpd_zero_limit"
        elif (deadline_expired or all_routes_rpd_blocked) and final_quota_kind in (
            "rpd",
            "rpm",
            "tpm",
            "unknown",
            "rpd_exhausted",
            "rpd_reserved_for_required",
        ):
            final_outcome = "quota_blocked"
        elif deadline_expired:
            final_outcome = "deadline_expired"
        else:
            final_outcome = last_outcome

        is_deferrable = (
            priority == "required"
            and all_routes_rpd_blocked
            and not all_zero_limit
            and final_outcome not in ("auth_error", "rpd_zero_limit")
            and final_quota_kind in _rpd_kinds
            and blocked_daily_limit != 0
        )

        quota_suffix = ""
        if final_quota_kind is not None and final_next_available_at is not None:
            next_iso = _format_utc_iso(final_next_available_at)
            retry_text = (
                f", через {final_retry_after_s:.1f} с" if final_retry_after_s is not None else ""
            )
            quota_suffix = f" [квота: {final_quota_kind}, доступно после {next_iso}{retry_text}]"

        raise LlmCallError(
            f"OpenRouter не дал ответ за {op.attempts_used} попыток ({last_reason}), "
            f"модели: {', '.join(tried)}{quota_suffix}: {last_error}",
            outcome=final_outcome,
            attempts_used=op.attempts_used,
            indeterminate=last_indeterminate,
            tried_models=tuple(tried),
            quota_kind=final_quota_kind,
            quota_scope=final_quota_scope,
            next_available_at=final_next_available_at,
            retry_after_s=final_retry_after_s,
            rpd_deferrable=is_deferrable,
        )
