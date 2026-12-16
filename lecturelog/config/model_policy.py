"""Политика разрешённых моделей для Google AI Studio BYOK через OpenRouter.

Ядро допускает только модели `google/gemini-*` без Hydrogen/Pro и без
OpenRouter-суффиксов маршрутизации (например, `:free`, `:nitro`).
Прежние конфигурации со смешанными списками (например, с Hydrogen/Pro или
`gemma`) безопасно санитизируются с диагностическим предупреждением; если
после фильтрации не остаётся ни одного разрешённого кандидата, валидация
падает до отправки HTTP-запроса.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Sequence

logger = logging.getLogger(__name__)

BYOK_PROVIDER: dict[str, object] = {
    "only": ["google-ai-studio"],
    "allow_fallbacks": False,
}

DEFAULT_FLASH_MODELS: tuple[str, ...] = (
    "google/gemini-3.6-flash",
    "google/gemini-3.8-flash",
)
DEFAULT_LITE_MODEL: str = "google/gemini-3.5-flash-lite"
DEFAULT_RENDER_LITE_MODELS: tuple[str, ...] = (DEFAULT_LITE_MODEL,)
# Все вспомогательные Lite-профили выключены по умолчанию до живой проверки
# (см. 23-byok-audit.md): контрольный профиль QC кадров также держится на Flash.
DEFAULT_VIDEO_QC_MODELS: tuple[str, ...] = DEFAULT_FLASH_MODELS

_ALLOWED_GEMINI_RE = re.compile(r"^google/gemini-[a-z0-9][a-z0-9._-]*$")
_TOKEN_SPLIT_RE = re.compile(r"[-_./:]+")


def is_hydrogen_model(model: str) -> bool:
    """True для моделей Hydrogen (включая линейку Gemini Pro)."""
    normalized = model.strip().lower()
    if not normalized:
        return False
    if "hydrogen" in normalized:
        return True
    suffix = normalized.removeprefix("google/")
    tokens = [token for token in _TOKEN_SPLIT_RE.split(suffix) if token]
    return "pro" in tokens


def is_allowed_gemini_model(model: str) -> bool:
    """True только для разрешённых моделей Google AI Studio BYOK Gemini."""
    normalized = model.strip().lower()
    if not normalized or ":" in normalized:
        return False
    if not _ALLOWED_GEMINI_RE.match(normalized):
        return False
    return not is_hydrogen_model(normalized)


def _reject_reason(model: str) -> str:
    normalized = model.strip().lower()
    if is_hydrogen_model(normalized):
        return "Hydrogen/Pro запрещена политикой BYOK"
    if ":" in normalized:
        return "суффиксы маршрутизации OpenRouter (например :free) запрещены политикой BYOK"
    return "разрешены только модели google/gemini-* через Google AI Studio BYOK"


def sanitize_stage_models(
    candidates: Iterable[str],
    *,
    stage: str,
    fallback_on_empty: Sequence[str] | None = None,
) -> list[str]:
    """Проверить и отфильтровать список моделей стадии по политике Google BYOK.

    - Если исходный список пуст и задан `fallback_on_empty`, возвращает его
      (после той же проверки).
    - Если среди кандидатов есть Hydrogen или неразрешённые модели, но остаются
      допустимые `google/gemini-*`, запрещённые исключаются с WARNING.
    - Если после фильтрации не осталось ни одного безопасного кандидата,
      поднимает `ValueError` с понятной диагностикой до отправки HTTP-запроса.
    """
    raw_items = [item.strip() for item in candidates if item and item.strip()]
    if not raw_items:
        if fallback_on_empty:
            return sanitize_stage_models(fallback_on_empty, stage=stage)
        raise ValueError(
            f"Стадия {stage}: не задано ни одной разрешённой модели google/gemini-* "
            "для Google AI Studio BYOK"
        )

    allowed: list[str] = []
    rejected: list[tuple[str, str]] = []
    seen: set[str] = set()

    for raw in raw_items:
        canonical = raw.lower()
        if is_allowed_gemini_model(canonical):
            if canonical not in seen:
                seen.add(canonical)
                allowed.append(canonical)
        else:
            rejected.append((raw, _reject_reason(raw)))

    if rejected:
        rejected_desc = ", ".join(f"{name} ({reason})" for name, reason in rejected)
        if allowed:
            logger.warning(
                "Стадия %s: исключены неразрешённые модели [%s]; "
                "используются разрешённые кандидаты: %s",
                stage,
                rejected_desc,
                ", ".join(allowed),
            )
        else:
            raise ValueError(
                f"Стадия {stage}: после применения политики Google AI Studio BYOK "
                f"не осталось ни одного разрешённого кандидата (исключены: {rejected_desc})"
            )

    return allowed


def apply_lite_toggle(
    models: Sequence[str],
    *,
    enabled: bool,
    stage: str,
    lite_model: str = DEFAULT_LITE_MODEL,
) -> list[str]:
    """При включении флага поставить Lite первым кандидатом стадии с сохранением Flash-резерва."""
    base = sanitize_stage_models(models, stage=stage)
    if not enabled:
        return base
    return sanitize_stage_models([lite_model, *base], stage=stage)
