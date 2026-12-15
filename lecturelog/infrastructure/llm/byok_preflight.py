"""Preflight-проверка маршрута Google AI Studio BYOK в OpenRouter до живого запуска.

Проверяет две вещи:
1. Конфигурация всех стадий (split, subsplit, render, legacy pass1/pass2,
   v2 catalog/verify, frames classify/qc) содержит только разрешённые модели
   `google/gemini-*` без Hydrogen/Pro и сторонних моделей.
2. В живом режиме (не `--dry-run`) отправляет минимальный пробный запрос с
   `provider={"only": ["google-ai-studio"], "allow_fallbacks": False}` и
   проверяет через `/generation?id=...`, что OpenRouter подтвердил `is_byok=true`
   и провайдера `Google AI Studio` (отключена общая ёмкость shared capacity).

Неподтверждённый маршрут (включая dry-run) не считается разрешением на живой прогон.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from lecturelog.config.model_policy import is_allowed_gemini_model
from lecturelog.config.settings import FramesConfig, LlmConfig
from lecturelog.infrastructure.llm.llm_client import _BYOK_PROVIDER

_ALLOWED_PROVIDER_NAMES = frozenset({"google ai studio", "google-ai-studio"})


@dataclass(frozen=True)
class ModelPreflightResult:
    model: str
    ok: bool
    is_byok: bool | None = None
    provider_name: str | None = None
    generation_id: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class PreflightReport:
    config_ok: bool
    dry_run: bool
    route_confirmed: bool
    stage_models: dict[str, list[str]]
    checks: tuple[ModelPreflightResult, ...]
    errors: tuple[str, ...]

    @property
    def ready_for_live_run(self) -> bool:
        return self.config_ok and self.route_confirmed and not self.dry_run and not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_ok": self.config_ok,
            "dry_run": self.dry_run,
            "route_confirmed": self.route_confirmed,
            "ready_for_live_run": self.ready_for_live_run,
            "stage_models": self.stage_models,
            "checks": [
                {
                    "model": item.model,
                    "ok": item.ok,
                    "is_byok": item.is_byok,
                    "provider_name": item.provider_name,
                    "generation_id": item.generation_id,
                    "error": item.error,
                }
                for item in self.checks
            ],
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


async def _probe_model(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    api_key: str,
    model: str,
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
        "provider": dict(_BYOK_PROVIDER),
    }
    try:
        response = await client.post(completions_url, headers=headers, json=payload)
    except httpx.HTTPError as error:
        return ModelPreflightResult(
            model=model,
            ok=False,
            error=f"сетевая ошибка при проверке маршрута: {error}",
        )

    if response.status_code != 200:
        return ModelPreflightResult(
            model=model,
            ok=False,
            error=_extract_error_message(response),
        )

    try:
        body = response.json()
    except ValueError:
        return ModelPreflightResult(
            model=model,
            ok=False,
            error="ответ /chat/completions не является валидным JSON",
        )

    choices = body.get("choices")
    if not choices:
        return ModelPreflightResult(
            model=model,
            ok=False,
            error=f"ответ /chat/completions без choices (error={body.get('error')})",
        )

    generation_id = body.get("id")
    if not isinstance(generation_id, str) or not generation_id.strip():
        return ModelPreflightResult(
            model=model,
            ok=False,
            error="в ответе отсутствует generation id — невозможно подтвердить BYOK",
        )

    generation_url = f"{base_url.rstrip('/')}/generation"
    try:
        gen_resp = await client.get(
            generation_url,
            headers={"Authorization": f"Bearer {api_key}"},
            params={"id": generation_id},
        )
    except httpx.HTTPError as error:
        return ModelPreflightResult(
            model=model,
            ok=False,
            generation_id=generation_id,
            error=f"не удалось запросить /generation для подтверждения BYOK: {error}",
        )

    if gen_resp.status_code != 200:
        return ModelPreflightResult(
            model=model,
            ok=False,
            generation_id=generation_id,
            error=(
                "не удалось подтвердить BYOK через /generation "
                f"({_extract_error_message(gen_resp)})"
            ),
        )

    try:
        gen_payload = gen_resp.json()
    except ValueError:
        return ModelPreflightResult(
            model=model,
            ok=False,
            generation_id=generation_id,
            error="ответ /generation не является валидным JSON",
        )

    data = gen_payload.get("data", gen_payload)
    if not isinstance(data, dict):
        return ModelPreflightResult(
            model=model,
            ok=False,
            generation_id=generation_id,
            error="неожиданный формат метаданных /generation",
        )

    is_byok = data.get("is_byok")
    provider_name = data.get("provider_name")
    provider_normalized = provider_name.strip().lower() if isinstance(provider_name, str) else ""

    if is_byok is not True:
        return ModelPreflightResult(
            model=model,
            ok=False,
            is_byok=is_byok if isinstance(is_byok, bool) else None,
            provider_name=provider_name if isinstance(provider_name, str) else None,
            generation_id=generation_id,
            error=(
                "маршрут не подтвердил is_byok=true — отключите shared capacity / "
                "fallback на кредиты OpenRouter в настройках BYOK"
            ),
        )

    if provider_normalized not in _ALLOWED_PROVIDER_NAMES:
        return ModelPreflightResult(
            model=model,
            ok=False,
            is_byok=True,
            provider_name=provider_name if isinstance(provider_name, str) else None,
            generation_id=generation_id,
            error=f"неожиданный провайдер {provider_name!r}; ожидался Google AI Studio",
        )

    return ModelPreflightResult(
        model=model,
        ok=True,
        is_byok=True,
        provider_name=provider_name,
        generation_id=generation_id,
    )


async def run_byok_preflight(
    llm_cfg: LlmConfig,
    frames_cfg: FramesConfig,
    *,
    dry_run: bool = False,
    http_client: httpx.AsyncClient | None = None,
    timeout_s: float = 30.0,
) -> PreflightReport:
    """Выполнить preflight-проверку конфигурации и (при dry_run=False) живого маршрута BYOK."""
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
            route_confirmed=False,
            stage_models=stage_models,
            checks=(),
            errors=tuple(errors),
        )

    if dry_run:
        return PreflightReport(
            config_ok=True,
            dry_run=True,
            route_confirmed=False,
            stage_models=stage_models,
            checks=(),
            errors=(),
        )

    own_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=timeout_s)
    try:
        checks = [
            await _probe_model(
                client,
                base_url=llm_cfg.base_url,
                api_key=llm_cfg.openrouter_key,
                model=model,
            )
            for model in unique_models
        ]
    finally:
        if own_client:
            await client.aclose()

    probe_errors = tuple(
        f"{item.model}: {item.error}" for item in checks if not item.ok and item.error
    )
    route_confirmed = bool(checks) and all(item.ok for item in checks)
    return PreflightReport(
        config_ok=True,
        dry_run=False,
        route_confirmed=route_confirmed,
        stage_models=stage_models,
        checks=tuple(checks),
        errors=probe_errors,
    )
