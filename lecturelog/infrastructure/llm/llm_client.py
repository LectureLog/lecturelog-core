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
# Бэк-офф между ретраями сетевых ошибок (ConnectTimeout и т.п.): разовый флап
# сети не должен ронять всю задачу — повтор почти всегда проходит.
_NETWORK_BACKOFF_S = 2.0
_BYOK_AUTH_COOLDOWN_S = 300.0
# Короткая пауза для модели, чей ответ оборвался или чей апстрим отдал 5xx:
# следующая попытка должна уйти на другую модель, но выводить эту из ротации
# надолго незачем — отказ транзиентный.
_UPSTREAM_ERROR_COOLDOWN_S = 60.0
# Сколько один вызов готов пережидать 5xx апстрима. Перегрузка Gemini на проде
# длилась минутами, а пять попыток с бэк-оффом укладывались в ~30 с. Пока бюджет
# не исчерпан, попытки на 5xx не расходуют retries.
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
    """Тонкая обёртка над AsyncOpenAI (OpenRouter) с cooldown-ретраями на 429."""

    def __init__(
        self,
        async_openai_client: Any,
        cooldown: ModelCooldown,
        *,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        upstream_budget_s: float = _UPSTREAM_BUDGET_S,
        clock: Callable[[], float] | None = None,
        telemetry: RouterTelemetrySink | None = None,
    ) -> None:
        self._client = async_openai_client
        self._cooldown = cooldown
        self._max_tokens = max_tokens
        self._upstream_budget_s = upstream_budget_s
        self._clock = clock or time.monotonic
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
        retries: int = 5,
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
        retries: int,
    ) -> str:
        # Защитная проверка на границе клиента: ни одна Hydrogen/неразрешённая
        # модель не должна уйти в HTTP-запрос, даже если список собрали в обход Settings.
        safe_models = sanitize_stage_models(models, stage="LlmClient.call")
        messages = _build_messages(prompt, images)
        extra_body: dict[str, Any] = {"provider": dict(BYOK_PROVIDER)}
        if effort is not None:
            extra_body["reasoning"] = {"effort": effort, "exclude": True}

        last_error: Exception | None = None
        # Причина попадает в текст итоговой ошибки, а по нему error_classifier
        # выбирает error_code задачи — поэтому она всегда от последней ошибки.
        last_reason = "ни одной попытки"
        tried: list[str] = []
        upstream_deadline: float | None = None
        upstream_retry = False
        attempt = 0
        while True:
            if upstream_retry:
                if self._clock() >= upstream_deadline:
                    break
            elif attempt >= retries:
                break
            upstream_retry = False
            attempt += 1
            model = await self._cooldown.acquire(safe_models)
            if model not in tried:
                tried.append(model)
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens or self._max_tokens,
                "extra_body": extra_body,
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
            op.begin_attempt(attempt, model)
            attempt_started = self._clock()
            try:
                resp = await self._client.chat.completions.create(**kwargs)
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
                logger.warning(
                    "Google BYOK credential rejected for %s; trying next model",
                    model,
                )
                await self._cooldown.mark_rate_limited(model, _BYOK_AUTH_COOLDOWN_S)
                continue
            except openai.InternalServerError as error:
                if not op.transport_recorded_current:
                    op.record_http_attempt(
                        model=model,
                        http_status=getattr(error, "status_code", 503),
                        outcome="upstream_error",
                        duration_ms=round((self._clock() - attempt_started) * 1000.0, 3),
                        fallback_sink=self._telemetry,
                    )
                op.set_next_route_change_reason("upstream_5xx")
                # 5xx апстрима («high demand», UNAVAILABLE) транзиентен и не связан
                # с запросом: пока есть другие модели, задача падать не должна.
                last_error = error
                last_reason = f"HTTP {getattr(error, 'status_code', '5xx')} апстрима"
                if upstream_deadline is None:
                    upstream_deadline = self._clock() + self._upstream_budget_s
                upstream_retry = True
                await self._cooldown.mark_rate_limited(model, _UPSTREAM_ERROR_COOLDOWN_S)
                # Апстрим сам просит подождать. Если остывают все модели, ждём ту,
                # что освободится раньше, а не бьём в горячую; иначе — короткий
                # нарастающий бэк-офф перед следующей моделью. Пауза не выходит
                # за бюджет.
                wait = await self._cooldown.seconds_until_free(safe_models)
                if wait <= 0:
                    wait = _NETWORK_BACKOFF_S * attempt
                wait = max(0.0, min(wait, upstream_deadline - self._clock()))
                logger.warning(
                    "Апстрим недоступен (%s), попытка %d, ждём %.0f с (бюджет до %.0f с): %s",
                    model,
                    attempt,
                    wait,
                    upstream_deadline - self._clock(),
                    error,
                )
                await asyncio.sleep(wait)
                continue
            except (openai.APITimeoutError, openai.APIConnectionError) as error:
                is_timeout = isinstance(error, openai.APITimeoutError)
                if not op.transport_recorded_current:
                    op.record_http_attempt(
                        model=model,
                        http_status=None,
                        outcome="timeout" if is_timeout else "network_error",
                        duration_ms=round((self._clock() - attempt_started) * 1000.0, 3),
                        indeterminate=True,
                        fallback_sink=self._telemetry,
                    )
                op.set_next_route_change_reason("timeout" if is_timeout else "network_error")
                # Сетевой флап (не 429): модель не виновата, cooldown не трогаем —
                # ждём с нарастающим бэк-оффом и пробуем снова.
                last_error = error
                last_reason = "сетевые ошибки"
                logger.warning(
                    "Сетевая ошибка OpenRouter (%s), попытка %d/%d: %s",
                    model,
                    attempt,
                    retries,
                    error,
                )
                await asyncio.sleep(_NETWORK_BACKOFF_S * attempt)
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
                op.set_next_route_change_reason("empty_choices")
                resp_error = getattr(resp, "error", None)
                last_error = RuntimeError(
                    f"ответ модели {model} пришёл без choices (error={resp_error})"
                )
                last_reason = "ответы апстрима без choices"
                logger.warning("%s; пробуем следующую модель", last_error)
                await self._cooldown.mark_rate_limited(model, _UPSTREAM_ERROR_COOLDOWN_S)
                continue

            choice = choices[0]
            # Апстрим может оборвать генерацию посреди потока: HTTP-ошибки нет,
            # приходит 200 с частичным контентом, нулевым usage и признаком отказа.
            # Так выглядят RECITATION-фильтр Gemini и 503 provider_overloaded.
            # Без этой проверки обрывок уходил наверх как валидный ответ и ронял
            # разбор схемы, что выглядело как «модель не соблюдает схему».
            choice_error = getattr(choice, "error", None)
            if getattr(choice, "finish_reason", None) == "error" or choice_error:
                op.set_next_route_change_reason("truncated_response")
                native = getattr(choice, "native_finish_reason", None)
                last_error = RuntimeError(
                    f"ответ модели {model} оборван апстримом "
                    f"(native_finish_reason={native}, error={choice_error})"
                )
                last_reason = "оборванные ответы апстрима"
                logger.warning("%s; пробуем следующую модель", last_error)
                # Повтор той же модели бесполезен: RECITATION детерминирован для
                # данного промпта, а перегрузка провайдера не проходит мгновенно.
                await self._cooldown.mark_rate_limited(model, _UPSTREAM_ERROR_COOLDOWN_S)
                continue

            text = getattr(choice.message, "content", None)
            if not text:
                op.reject("empty_content", fallback_sink=self._telemetry)
                raise RuntimeError(f"Пустой ответ от модели {model}")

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

        raise RuntimeError(
            f"OpenRouter не дал ответ за {attempt} попыток ({last_reason}), "
            f"модели: {', '.join(tried)}: {last_error}"
        )
