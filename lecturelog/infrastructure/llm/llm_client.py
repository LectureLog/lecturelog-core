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
import time
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from typing import Any

import openai

from lecturelog.config.model_policy import BYOK_PROVIDER, sanitize_stage_models
from lecturelog.domain.exceptions import LlmCallError
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.rate_limit import parse_cooldown_ttl
from lecturelog.infrastructure.llm.telemetry import (
    ActiveOperation,
    RouterTelemetrySink,
    current_operation,
    llm_operation,
)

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


def _extract_rate_limit_raw(error: openai.RateLimitError) -> str:
    """Достать error.metadata.raw (JSON-строка Google) из тела 429-ответа.

    Тело может быть уже распарсенным dict (`err.body`) либо доступно только
    через `err.response` (httpx.Response). Пробуем оба пути защитно —
    любой сбой возвращает "", что даёт parse_cooldown_ttl фолбэк 60с.
    """
    body: Any = getattr(error, "body", None)
    if body is None:
        response = getattr(error, "response", None)
        if response is not None:
            try:
                body = response.json()
            except Exception:
                body = None
    try:
        if isinstance(body, str):
            body = json.loads(body)
        raw = body.get("error", {}).get("metadata", {}).get("raw", "")
        return raw if isinstance(raw, str) else ""
    except Exception:
        return ""


def _is_google_byok_auth_error(error: openai.AuthenticationError) -> bool:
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
    try:
        if isinstance(body, str):
            body = json.loads(body)
        error_body = body.get("error", body)
        metadata = error_body.get("metadata", {})
        return (
            metadata.get("is_byok") is True and metadata.get("provider_name") == "Google AI Studio"
        )
    except (AttributeError, ValueError, TypeError):
        return False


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
        telemetry: RouterTelemetrySink | None = None,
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
        self._sleep = sleep or asyncio.sleep
        self._telemetry = telemetry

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
    ) -> str:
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
        extra_body: dict[str, Any] = {"provider": dict(BYOK_PROVIDER)}
        if effort is not None:
            extra_body["reasoning"] = {"effort": effort, "exclude": True}

        last_error: Exception | None = None
        # Причина попадает в текст итоговой ошибки, а по нему error_classifier
        # выбирает error_code задачи — поэтому она всегда от последней ошибки.
        last_reason = "ни одной попытки"
        last_outcome = "budget_exhausted"
        last_indeterminate = False
        tried: list[str] = []
        deadline_expired = False

        while True:
            if op.remaining_attempts is not None and op.remaining_attempts <= 0:
                break
            remaining_s = op.remaining_seconds(self._clock())
            if remaining_s is not None and remaining_s <= 0:
                deadline_expired = True
                if last_error is None:
                    last_reason = "истёк срок операции"
                break

            model = await self._cooldown.acquire(safe_models)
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
            try:
                resp = await asyncio.wait_for(
                    self._client.chat.completions.create(**kwargs),
                    timeout=attempt_timeout,
                )
            except asyncio.CancelledError:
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
                if not op.transport_recorded_current:
                    op.record_http_attempt(
                        model=model,
                        http_status=429,
                        outcome="rate_limited",
                        duration_ms=round((self._clock() - attempt_started) * 1000.0, 3),
                        fallback_sink=self._telemetry,
                    )
                op.set_next_route_change_reason("rate_limit_429")
                last_error = error
                last_reason = "429/RESOURCE_EXHAUSTED"
                last_outcome = "rate_limit"
                last_indeterminate = False
                raw = _extract_rate_limit_raw(error)
                ttl, _kind = parse_cooldown_ttl(
                    raw, seconds_to_midnight=self._cooldown.seconds_to_midnight()
                )
                await self._cooldown.mark_rate_limited(model, ttl)
                continue
            except openai.AuthenticationError as error:
                if not op.transport_recorded_current:
                    op.record_http_attempt(
                        model=model,
                        http_status=getattr(error, "status_code", 401),
                        outcome="auth_error",
                        duration_ms=round((self._clock() - attempt_started) * 1000.0, 3),
                        fallback_sink=self._telemetry,
                    )
                # Мёртвый BYOK-ключ (удалённый service account) — отказ конкретной
                # модели, а не всего ключа: пробуем следующую вместо падения задачи.
                if not _is_google_byok_auth_error(error):
                    raise
                op.set_next_route_change_reason("byok_auth_error")
                last_error = error
                last_reason = "401: BYOK-ключ отклонён"
                last_outcome = "auth_error"
                last_indeterminate = False
                logger.warning(
                    "Google BYOK credential rejected for %s; trying next model",
                    model,
                )
                await self._cooldown.mark_rate_limited(model, _BYOK_AUTH_COOLDOWN_S)
                continue
            except openai.PermissionDeniedError as error:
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
                if not op.transport_recorded_current:
                    op.record_http_attempt(
                        model=model,
                        http_status=status_code,
                        outcome="upstream_error",
                        duration_ms=round((self._clock() - attempt_started) * 1000.0, 3),
                        indeterminate=is_gateway_timeout,
                        fallback_sink=self._telemetry,
                    )
                op.set_next_route_change_reason(
                    "gateway_timeout_504" if is_gateway_timeout else "upstream_5xx"
                )
                last_error = error
                last_reason = f"HTTP {status_code} апстрима"
                last_outcome = "gateway_timeout" if is_gateway_timeout else "upstream_unavailable"
                last_indeterminate = is_gateway_timeout
                await self._cooldown.mark_rate_limited(model, _UPSTREAM_ERROR_COOLDOWN_S)
                if op.remaining_attempts is not None and op.remaining_attempts <= 0:
                    break
                remaining_after = op.remaining_seconds(self._clock())
                if remaining_after is not None and remaining_after <= 0:
                    deadline_expired = True
                    break
                wait = await self._cooldown.seconds_until_free(safe_models)
                if wait <= 0:
                    wait = _NETWORK_BACKOFF_S * attempt_no
                if remaining_after is not None and wait >= remaining_after:
                    deadline_expired = True
                    break
                logger.warning(
                    "Апстрим недоступен (%s), попытка %d/%d, ждём %.0f с: %s",
                    model,
                    attempt_no,
                    op.max_attempts or attempt_no,
                    wait,
                    error,
                )
                await self._sleep(wait)
                continue
            except (openai.APITimeoutError, openai.APIConnectionError, TimeoutError) as error:
                is_timeout = isinstance(error, (openai.APITimeoutError, TimeoutError))
                outcome_name = "timeout" if is_timeout else "network_error"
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
                # Сетевой флап (не 429): модель не виновата, cooldown не трогаем —
                # ждём с нарастающим бэк-оффом в пределах срока и бюджета.
                last_error = error
                last_reason = "таймаут запроса" if is_timeout else "сетевые ошибки"
                last_outcome = outcome_name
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
                await self._sleep(wait)
                continue

            if not op.transport_recorded_current:
                op.record_http_attempt(
                    model=model,
                    http_status=200,
                    outcome="ok",
                    duration_ms=round((self._clock() - attempt_started) * 1000.0, 3),
                    fallback_sink=self._telemetry,
                )
            _assert_byok_usage(resp, model=model)

            # Провайдер может отвалиться до начала генерации: тогда OpenRouter
            # отдаёт 200 с телом из одной ошибки, а `choices` приходит пустым или
            # отсутствует вовсе. Это отказ, а не ответ, и обращение к choices[0]
            # роняло всю задачу с TypeError.
            choices = getattr(resp, "choices", None)
            if not choices:
                op.reject("empty_choices", fallback_sink=self._telemetry)
                op.set_next_route_change_reason("empty_choices")
                resp_error = getattr(resp, "error", None)
                last_error = RuntimeError(
                    f"ответ модели {model} пришёл без choices (error={resp_error})"
                )
                last_reason = "ответы апстрима без choices"
                last_outcome = "empty_choices"
                last_indeterminate = False
                logger.warning("%s; пробуем следующую модель", last_error)
                await self._cooldown.mark_rate_limited(model, _UPSTREAM_ERROR_COOLDOWN_S)
                continue

            choice = choices[0]
            # Апстрим может оборвать генерацию посреди потока: HTTP-ошибки нет,
            # приходит 200 с частичным контентом и признаком отказа (RECITATION,
            # 503 provider_overloaded, ограничение длины max_tokens/length).
            choice_error = getattr(choice, "error", None)
            raw_finish = getattr(choice, "finish_reason", None)
            raw_native_finish = getattr(choice, "native_finish_reason", None)
            finish_lower = str(raw_finish or "").lower()
            native_upper = str(raw_native_finish or "").upper()
            if (
                finish_lower in ("error", "recitation")
                or native_upper == "RECITATION"
                or choice_error
            ):
                is_recitation = finish_lower == "recitation" or native_upper == "RECITATION"
                reject_reason = "recitation" if is_recitation else "truncated_response"
                op.reject(reject_reason, fallback_sink=self._telemetry)
                op.set_next_route_change_reason(reject_reason)
                last_error = RuntimeError(
                    f"ответ модели {model} оборван апстримом "
                    f"(native_finish_reason={raw_native_finish}, error={choice_error})"
                )
                last_reason = "оборванные ответы апстрима"
                last_outcome = reject_reason
                last_indeterminate = False
                logger.warning("%s; пробуем следующую модель", last_error)
                await self._cooldown.mark_rate_limited(model, _UPSTREAM_ERROR_COOLDOWN_S)
                continue

            if finish_lower == "length" or native_upper in ("MAX_TOKENS", "LENGTH"):
                op.reject("length_limit", fallback_sink=self._telemetry)
                op.set_next_route_change_reason("length_limit")
                last_error = RuntimeError(
                    f"ответ модели {model} обрезан по лимиту длины "
                    f"(finish_reason={raw_finish}, native_finish_reason={raw_native_finish})"
                )
                last_reason = "ограничение длины ответа (max_tokens/length)"
                last_outcome = "length_limit"
                last_indeterminate = False
                logger.warning("%s; пробуем следующую модель", last_error)
                await self._cooldown.mark_rate_limited(model, _UPSTREAM_ERROR_COOLDOWN_S)
                continue

            message = getattr(choice, "message", None)
            text = getattr(message, "content", None)
            if not isinstance(text, str) or not text.strip():
                op.reject("empty_content", fallback_sink=self._telemetry)
                op.set_next_route_change_reason("empty_content")
                last_error = RuntimeError(f"Пустой ответ от модели {model}")
                last_reason = "пустой ответ модели"
                last_outcome = "empty_content"
                last_indeterminate = False
                logger.warning("%s; пробуем следующую модель", last_error)
                await self._cooldown.mark_rate_limited(model, _UPSTREAM_ERROR_COOLDOWN_S)
                continue

            usage = getattr(resp, "usage", None)
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            if usage is not None:
                op.record_response_with_usage(
                    model=model,
                    prompt_tokens=prompt_tokens,
                    output_tokens=completion_tokens,
                    fallback_sink=self._telemetry,
                )
            await _emit_usage(
                on_usage,
                {"model": model, "prompt": prompt_tokens, "output": completion_tokens},
            )
            return text

        if deadline_expired and last_error is None:
            raise LlmCallError(
                f"Истёк срок операции LLM до отправки (использовано попыток: {op.attempts_used})",
                outcome="deadline_expired",
                attempts_used=op.attempts_used,
                indeterminate=False,
                tried_models=tuple(tried),
            )
        final_outcome = "deadline_expired" if deadline_expired else last_outcome
        raise LlmCallError(
            f"OpenRouter не дал ответ за {op.attempts_used} попыток ({last_reason}), "
            f"модели: {', '.join(tried)}: {last_error}",
            outcome=final_outcome,
            attempts_used=op.attempts_used,
            indeterminate=last_indeterminate,
            tried_models=tuple(tried),
        )
