"""Preflight-проверка маршрута Google AI Studio BYOK в OpenRouter до живого запуска.

Поддерживает три режима:
1. `--dry-run`: локальная валидация конфигурации всех стадий (split, subsplit,
   render, legacy pass1/pass2, v2 catalog/verify, frames classify/qc) без
   сетевых запросов (`route_confirmed=False`, `ready_for_live_run=False`).
2. Read-only режим по умолчанию (`dry_run=False`, `live_probe=False`): 0 вызовов
   `/chat/completions` и 0 расхода квот/денег. Выполняет `GET /api/v1/key`
   (обезличенный статус ключа OpenRouter) и `GET /api/v1/models/{author}/{slug}/endpoints`
   (проверка активного эндпоинта `google-ai-studio`, `status == 0` и поддержки
   `structured_outputs`). Поскольку UI-тумблер `Never use shared capacity` и живой
   BYOK-маршрут не проверялись пробой, `route_confirmed=False` и
   `ready_for_live_run=False`.
3. `--live-probe` (`live_probe=True`): после прохождения read-only проверок
   отправляет минимальный пробный запрос `/chat/completions` с
   `provider={"only": ["google-ai-studio"], "allow_fallbacks": False}` и проверяет
   через `/generation?id=...` (с короткими повторами при eventual-consistency `404`
   и строгим fallback на метаданные `provider`/`usage` ответа `/chat/completions`),
   что OpenRouter подтвердил `is_byok=true`, провайдера `Google AI Studio` и нулевую
   стоимость OpenRouter (`cost == 0` / `total_cost == 0`, если поле присутствует).

Неподтверждённый маршрут (включая dry-run и read-only) не считается разрешением
на живой прогон.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx

from lecturelog.config.model_policy import BYOK_PROVIDER, is_allowed_gemini_model
from lecturelog.config.settings import FramesConfig, LlmConfig

_ALLOWED_PROVIDER_NAMES = frozenset({"google ai studio", "google-ai-studio"})
_BYOK_ENDPOINT_TAG = "google-ai-studio"


@dataclass(frozen=True)
class OpenRouterKeyStatus:
    ok: bool
    is_free_tier: bool | None = None
    limit: float | None = None
    limit_remaining: float | None = None
    include_byok_in_limit: bool | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "is_free_tier": self.is_free_tier,
            "limit": self.limit,
            "limit_remaining": self.limit_remaining,
            "include_byok_in_limit": self.include_byok_in_limit,
            "error": self.error,
        }


@dataclass(frozen=True)
class ModelPreflightResult:
    model: str
    ok: bool
    endpoint_ok: bool | None = None
    endpoint_tag: str | None = None
    endpoint_status: int | None = None
    structured_outputs: bool | None = None
    is_byok: bool | None = None
    provider_name: str | None = None
    generation_id: str | None = None
    cost: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "ok": self.ok,
            "endpoint_ok": self.endpoint_ok,
            "endpoint_tag": self.endpoint_tag,
            "endpoint_status": self.endpoint_status,
            "structured_outputs": self.structured_outputs,
            "is_byok": self.is_byok,
            "provider_name": self.provider_name,
            "generation_id": self.generation_id,
            "cost": self.cost,
            "error": self.error,
        }


@dataclass(frozen=True)
class PreflightReport:
    config_ok: bool
    dry_run: bool
    route_confirmed: bool
    stage_models: dict[str, list[str]]
    checks: tuple[ModelPreflightResult, ...]
    errors: tuple[str, ...]
    live_probe: bool = False
    key_status: OpenRouterKeyStatus | None = None

    @property
    def mode(self) -> str:
        if self.dry_run:
            return "dry_run"
        if self.live_probe:
            return "live_probe"
        return "read_only"

    @property
    def read_only_ok(self) -> bool:
        return (
            self.config_ok
            and not self.dry_run
            and self.key_status is not None
            and self.key_status.ok
            and bool(self.checks)
            and all(item.endpoint_ok is True for item in self.checks)
            and not self.errors
        )

    @property
    def ready_for_live_run(self) -> bool:
        return (
            self.config_ok
            and self.live_probe
            and self.route_confirmed
            and not self.dry_run
            and not self.errors
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "config_ok": self.config_ok,
            "dry_run": self.dry_run,
            "live_probe": self.live_probe,
            "read_only_ok": self.read_only_ok,
            "route_confirmed": self.route_confirmed,
            "ready_for_live_run": self.ready_for_live_run,
            "key_status": self.key_status.to_dict() if self.key_status is not None else None,
            "stage_models": self.stage_models,
            "checks": [item.to_dict() for item in self.checks],
            "errors": list(self.errors),
        }


def collect_stage_models(llm_cfg: LlmConfig, frames_cfg: FramesConfig) -> dict[str, list[str]]:
    """Собрать явную карту разрешённых моделей по всем стадиям ядра."""
    return {
        "split": list(llm_cfg.split_models),
        "subsplit": list(llm_cfg.subsplit_models),
        "render": list(llm_cfg.render_models),
        "slide_match_legacy_pass1": list(llm_cfg.slide_match_legacy_pass1_models),
        "slide_match_legacy_pass2": list(llm_cfg.slide_match_legacy_pass2_models),
        "slide_catalog": list(llm_cfg.slide_catalog_models),
        "slide_verify": list(llm_cfg.slide_verify_models),
        "frames_classify": list(frames_cfg.classify_models),
        "frames_qc": list(frames_cfg.models),
    }


def _extract_error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
        err = payload.get("error", payload)
        if isinstance(err, dict):
            msg = err.get("message") or str(err)
            return f"HTTP {response.status_code}: {msg}"
    except Exception:
        pass
    return f"HTTP {response.status_code}"


def _as_optional_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _as_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _supports_structured_outputs(endpoint: dict[str, Any]) -> bool:
    direct = endpoint.get("structured_outputs")
    if isinstance(direct, bool):
        return direct
    params = endpoint.get("supported_parameters")
    if isinstance(params, list):
        return any(
            isinstance(param, str) and param.strip().lower() == "structured_outputs"
            for param in params
        )
    return False


def _is_active_status(status: Any) -> bool:
    return isinstance(status, int) and not isinstance(status, bool) and status == 0


def _extract_generation_cost(data: dict[str, Any]) -> tuple[float | None, bool]:
    """Вернуть (cost_value, has_nonzero_or_invalid_cost) по полям cost / total_cost."""
    first_seen: float | None = None
    for field_name in ("total_cost", "cost"):
        raw = data.get(field_name)
        if raw is None:
            continue
        if isinstance(raw, bool):
            return None, True
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None, True
        if first_seen is None:
            first_seen = value
        if value > 0:
            return value, True
    return first_seen, False


async def _check_openrouter_key(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    api_key: str,
) -> OpenRouterKeyStatus:
    url = f"{base_url.rstrip('/')}/key"
    try:
        response = await client.get(url, headers={"Authorization": f"Bearer {api_key}"})
    except httpx.HTTPError as error:
        return OpenRouterKeyStatus(
            ok=False,
            error=f"сетевая ошибка при проверке /key: {error}",
        )

    if response.status_code != 200:
        return OpenRouterKeyStatus(
            ok=False,
            error=f"проверка ключа OpenRouter /key не прошла ({_extract_error_message(response)})",
        )

    try:
        payload = response.json()
    except ValueError:
        return OpenRouterKeyStatus(
            ok=False,
            error="ответ /key не является валидным JSON",
        )

    data = payload.get("data", payload)
    if not isinstance(data, dict):
        return OpenRouterKeyStatus(
            ok=False,
            error="неожиданный формат метаданных /key",
        )

    return OpenRouterKeyStatus(
        ok=True,
        is_free_tier=_as_optional_bool(data.get("is_free_tier")),
        limit=_as_optional_float(data.get("limit")),
        limit_remaining=_as_optional_float(data.get("limit_remaining")),
        include_byok_in_limit=_as_optional_bool(data.get("include_byok_in_limit")),
    )


async def _check_model_endpoint(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    api_key: str,
    model: str,
) -> ModelPreflightResult:
    if "/" not in model:
        return ModelPreflightResult(
            model=model,
            ok=False,
            endpoint_ok=False,
            error=f"некорректный идентификатор модели {model!r} (ожидался author/slug)",
        )
    author, slug = model.split("/", 1)
    url = f"{base_url.rstrip('/')}/models/{author}/{slug}/endpoints"
    try:
        response = await client.get(url, headers={"Authorization": f"Bearer {api_key}"})
    except httpx.HTTPError as error:
        return ModelPreflightResult(
            model=model,
            ok=False,
            endpoint_ok=False,
            error=f"сетевая ошибка при проверке эндпоинтов модели: {error}",
        )

    if response.status_code != 200:
        return ModelPreflightResult(
            model=model,
            ok=False,
            endpoint_ok=False,
            error=(f"не удалось получить эндпоинты модели ({_extract_error_message(response)})"),
        )

    try:
        payload = response.json()
    except ValueError:
        return ModelPreflightResult(
            model=model,
            ok=False,
            endpoint_ok=False,
            error="ответ /models/.../endpoints не является валидным JSON",
        )

    data = payload.get("data", payload)
    if isinstance(data, dict):
        endpoints = data.get("endpoints")
    elif isinstance(data, list):
        endpoints = data
    else:
        endpoints = None

    if not isinstance(endpoints, list):
        return ModelPreflightResult(
            model=model,
            ok=False,
            endpoint_ok=False,
            error="неожиданный формат списка эндпоинтов OpenRouter",
        )

    matched = [
        ep
        for ep in endpoints
        if isinstance(ep, dict)
        and isinstance(ep.get("tag"), str)
        and ep["tag"].strip().lower() == _BYOK_ENDPOINT_TAG
    ]
    if not matched:
        return ModelPreflightResult(
            model=model,
            ok=False,
            endpoint_ok=False,
            error=f"эндпоинт с тегом {_BYOK_ENDPOINT_TAG!r} отсутствует в каталоге OpenRouter",
        )

    # Если у модели несколько записей с тегом google-ai-studio,
    # выбираем активную с поддержкой structured_outputs.
    chosen = matched[0]
    for ep in matched:
        if _is_active_status(ep.get("status")) and _supports_structured_outputs(ep):
            chosen = ep
            break

    raw_status = chosen.get("status")
    status_val = (
        raw_status if isinstance(raw_status, int) and not isinstance(raw_status, bool) else None
    )
    structured = _supports_structured_outputs(chosen)
    provider_name = (
        chosen.get("provider_name") if isinstance(chosen.get("provider_name"), str) else None
    )

    if not _is_active_status(raw_status):
        return ModelPreflightResult(
            model=model,
            ok=False,
            endpoint_ok=False,
            endpoint_tag=_BYOK_ENDPOINT_TAG,
            endpoint_status=status_val,
            structured_outputs=structured,
            provider_name=provider_name,
            error=(f"эндпоинт {_BYOK_ENDPOINT_TAG} не активен (status={raw_status!r}, ожидался 0)"),
        )

    if not structured:
        return ModelPreflightResult(
            model=model,
            ok=False,
            endpoint_ok=False,
            endpoint_tag=_BYOK_ENDPOINT_TAG,
            endpoint_status=status_val,
            structured_outputs=False,
            provider_name=provider_name,
            error=f"эндпоинт {_BYOK_ENDPOINT_TAG} не поддерживает structured_outputs",
        )

    return ModelPreflightResult(
        model=model,
        ok=True,
        endpoint_ok=True,
        endpoint_tag=_BYOK_ENDPOINT_TAG,
        endpoint_status=0,
        structured_outputs=True,
        provider_name=provider_name,
    )


async def _probe_model(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    api_key: str,
    model: str,
    endpoint_check: ModelPreflightResult,
    generation_retry_delays: tuple[float, ...] = (0.5, 1.0),
) -> ModelPreflightResult:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    completions_url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK"}],
        "max_tokens": 8,
        "provider": dict(BYOK_PROVIDER),
    }

    def _fail(
        error: str,
        *,
        is_byok: bool | None = None,
        provider_name: str | None = endpoint_check.provider_name,
        generation_id: str | None = None,
        cost: float | None = None,
    ) -> ModelPreflightResult:
        return ModelPreflightResult(
            model=model,
            ok=False,
            endpoint_ok=endpoint_check.endpoint_ok,
            endpoint_tag=endpoint_check.endpoint_tag,
            endpoint_status=endpoint_check.endpoint_status,
            structured_outputs=endpoint_check.structured_outputs,
            is_byok=is_byok,
            provider_name=provider_name,
            generation_id=generation_id,
            cost=cost,
            error=error,
        )

    try:
        response = await client.post(completions_url, headers=headers, json=payload)
    except httpx.HTTPError as error:
        return _fail(f"сетевая ошибка при проверке маршрута: {error}")

    if response.status_code != 200:
        return _fail(_extract_error_message(response))

    try:
        body = response.json()
    except ValueError:
        return _fail("ответ /chat/completions не является валидным JSON")

    choices = body.get("choices")
    if not choices:
        return _fail(f"ответ /chat/completions без choices (error={body.get('error')})")

    generation_id = body.get("id")
    if not isinstance(generation_id, str) or not generation_id.strip():
        return _fail("в ответе отсутствует generation id — невозможно подтвердить BYOK")

    def _validate_byok_fields(
        *,
        is_byok: Any,
        provider_name: Any,
        cost_source: dict[str, Any],
        source_label: str,
        generation_id: str,
    ) -> ModelPreflightResult:
        provider_str = provider_name if isinstance(provider_name, str) else None
        provider_normalized = provider_str.strip().lower() if provider_str is not None else ""
        cost_val, has_positive_cost = _extract_generation_cost(cost_source)

        if is_byok is not True:
            return _fail(
                (
                    f"маршрут не подтвердил is_byok=true ({source_label}) — включите Never use "
                    "shared capacity (отключите fallback на кредиты OpenRouter) в настройках BYOK"
                ),
                is_byok=is_byok if isinstance(is_byok, bool) else None,
                provider_name=provider_str,
                generation_id=generation_id,
                cost=cost_val,
            )

        if provider_normalized not in _ALLOWED_PROVIDER_NAMES:
            return _fail(
                f"неожиданный провайдер {provider_name!r} ({source_label}); "
                "ожидался Google AI Studio",
                is_byok=True,
                provider_name=provider_str,
                generation_id=generation_id,
                cost=cost_val,
            )

        if has_positive_cost:
            return _fail(
                (
                    f"маршрут списал стоимость OpenRouter (cost={cost_val}) вместо нулевого BYOK "
                    f"({source_label}) — проверьте настройку Never use shared capacity в OpenRouter"
                ),
                is_byok=True,
                provider_name=provider_str,
                generation_id=generation_id,
                cost=cost_val,
            )

        return ModelPreflightResult(
            model=model,
            ok=True,
            endpoint_ok=endpoint_check.endpoint_ok,
            endpoint_tag=endpoint_check.endpoint_tag,
            endpoint_status=endpoint_check.endpoint_status,
            structured_outputs=endpoint_check.structured_outputs,
            is_byok=True,
            provider_name=provider_str,
            generation_id=generation_id,
            cost=cost_val,
        )

    generation_url = f"{base_url.rstrip('/')}/generation"
    gen_resp: httpx.Response | None = None
    for attempt in range(len(generation_retry_delays) + 1):
        if attempt > 0:
            delay = generation_retry_delays[attempt - 1]
            if delay > 0:
                await asyncio.sleep(delay)
        try:
            gen_resp = await client.get(
                generation_url,
                headers={"Authorization": f"Bearer {api_key}"},
                params={"id": generation_id},
            )
        except httpx.HTTPError as error:
            return _fail(
                f"не удалось запросить /generation для подтверждения BYOK: {error}",
                generation_id=generation_id,
            )
        if gen_resp.status_code != 404:
            break

    assert gen_resp is not None
    if gen_resp.status_code == 404:
        usage = body.get("usage")
        provider_name = body.get("provider")
        if (
            not isinstance(usage, dict)
            or not isinstance(provider_name, str)
            or not provider_name.strip()
        ):
            return _fail(
                "не удалось подтвердить BYOK через /generation "
                f"({_extract_error_message(gen_resp)}) "
                "и в ответе /chat/completions отсутствуют usage/provider",
                provider_name=provider_name if isinstance(provider_name, str) else None,
                generation_id=generation_id,
            )
        return _validate_byok_fields(
            is_byok=usage.get("is_byok"),
            provider_name=provider_name,
            cost_source=usage,
            source_label="/chat/completions",
            generation_id=generation_id,
        )

    if gen_resp.status_code != 200:
        return _fail(
            f"не удалось подтвердить BYOK через /generation ({_extract_error_message(gen_resp)})",
            generation_id=generation_id,
        )

    try:
        gen_payload = gen_resp.json()
    except ValueError:
        return _fail("ответ /generation не является валидным JSON", generation_id=generation_id)

    data = gen_payload.get("data", gen_payload)
    if not isinstance(data, dict):
        return _fail("неожиданный формат метаданных /generation", generation_id=generation_id)

    return _validate_byok_fields(
        is_byok=data.get("is_byok"),
        provider_name=data.get("provider_name"),
        cost_source=data,
        source_label="/generation",
        generation_id=generation_id,
    )


async def run_byok_preflight(
    llm_cfg: LlmConfig,
    frames_cfg: FramesConfig,
    *,
    dry_run: bool = False,
    live_probe: bool = False,
    http_client: httpx.AsyncClient | None = None,
    timeout_s: float = 30.0,
    generation_retry_delays: tuple[float, ...] = (0.5, 1.0),
) -> PreflightReport:
    """Выполнить preflight: конфиг, read-only каталог OpenRouter и опционально live-пробу BYOK."""
    stage_models = collect_stage_models(llm_cfg, frames_cfg)
    errors: list[str] = []

    unique_models: list[str] = []
    seen: set[str] = set()
    for stage, models in stage_models.items():
        if not models:
            errors.append(f"Стадия {stage}: пустой список моделей")
            continue
        for model in models:
            if not is_allowed_gemini_model(model):
                errors.append(f"Стадия {stage}: модель {model!r} запрещена политикой Google BYOK")
            elif model not in seen:
                seen.add(model)
                unique_models.append(model)

    if errors:
        return PreflightReport(
            config_ok=False,
            dry_run=dry_run,
            live_probe=live_probe and not dry_run,
            route_confirmed=False,
            stage_models=stage_models,
            checks=(),
            errors=tuple(errors),
        )

    if dry_run:
        return PreflightReport(
            config_ok=True,
            dry_run=True,
            live_probe=False,
            route_confirmed=False,
            stage_models=stage_models,
            checks=(),
            errors=(),
        )

    own_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=timeout_s)
    try:
        key_status = await _check_openrouter_key(
            client,
            base_url=llm_cfg.base_url,
            api_key=llm_cfg.openrouter_key,
        )
        if not key_status.ok:
            key_errors = (key_status.error,) if key_status.error else ("ошибка /key",)
            return PreflightReport(
                config_ok=True,
                dry_run=False,
                live_probe=live_probe,
                route_confirmed=False,
                key_status=key_status,
                stage_models=stage_models,
                checks=(),
                errors=key_errors,
            )

        endpoint_checks = [
            await _check_model_endpoint(
                client,
                base_url=llm_cfg.base_url,
                api_key=llm_cfg.openrouter_key,
                model=model,
            )
            for model in unique_models
        ]
        endpoint_errors = tuple(
            f"{item.model}: {item.error}" for item in endpoint_checks if not item.ok and item.error
        )

        if not live_probe or endpoint_errors:
            return PreflightReport(
                config_ok=True,
                dry_run=False,
                live_probe=live_probe,
                route_confirmed=False,
                key_status=key_status,
                stage_models=stage_models,
                checks=tuple(endpoint_checks),
                errors=endpoint_errors,
            )

        live_checks = [
            await _probe_model(
                client,
                base_url=llm_cfg.base_url,
                api_key=llm_cfg.openrouter_key,
                model=endpoint_check.model,
                endpoint_check=endpoint_check,
                generation_retry_delays=generation_retry_delays,
            )
            for endpoint_check in endpoint_checks
        ]
    finally:
        if own_client:
            await client.aclose()

    probe_errors = tuple(
        f"{item.model}: {item.error}" for item in live_checks if not item.ok and item.error
    )
    route_confirmed = bool(live_checks) and all(item.ok for item in live_checks)
    return PreflightReport(
        config_ok=True,
        dry_run=False,
        live_probe=True,
        route_confirmed=route_confirmed,
        key_status=key_status,
        stage_models=stage_models,
        checks=tuple(live_checks),
        errors=probe_errors,
    )
