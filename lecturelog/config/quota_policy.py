"""Политика темпа и областей квот (project_group, model_group) для Google AI Studio BYOK.

Лимиты задаются оператором явно для пары `(quota_project_group, quota_model_group)`.
В код не вшиваются публичные усреднённые Free Tier RPM/RPD и кратности по числу ключей.
Псевдонимы моделей и несколько ключей одного GCP-проекта сводятся к одной области квоты.
Отсутствие лимита для области явно диагностируется и не приводит к автоматическому разгону.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field


def canonical_model_group(model: str) -> str:
    """Канонизировать имя модели к имени группы квоты по умолчанию (без префикса google/)."""
    normalized = model.strip().lower()
    if normalized.startswith("google/"):
        normalized = normalized.removeprefix("google/")
    return normalized


@dataclass(frozen=True)
class QuotaScope:
    """Область действия лимитов: пара (проект Google, группа квоты модели)."""

    project_group: str
    model_group: str

    @property
    def key(self) -> str:
        return f"{self.project_group}::{self.model_group}"


@dataclass(frozen=True)
class QuotaGroupLimit:
    """Явно заданные оператором ограничения для одной области квоты."""

    rpm: float | None = None
    tpm: int | None = None
    rpd: int | None = None
    production_rpd_reserve: int = 0
    max_inflight: int | None = None
    scarce: bool = False

    def __post_init__(self) -> None:
        if self.rpm is not None and (not math.isfinite(self.rpm) or self.rpm <= 0):
            raise ValueError("rpm должен быть конечным положительным числом")
        if self.tpm is not None and (isinstance(self.tpm, bool) or self.tpm <= 0):
            raise ValueError("tpm должен быть положительным целым числом")
        if self.rpd is not None and (isinstance(self.rpd, bool) or self.rpd < 0):
            raise ValueError("rpd должен быть целым числом >= 0")
        if isinstance(self.production_rpd_reserve, bool) or self.production_rpd_reserve < 0:
            raise ValueError("production_rpd_reserve должен быть целым числом >= 0")
        if self.max_inflight is not None and self.max_inflight < 1:
            raise ValueError("max_inflight должен быть >= 1")


@dataclass(frozen=True)
class QuotaPacingPolicy:
    """Стартовый профиль темпа и правила разрешения областей квот."""

    default_project_group: str = "default"
    rpm_utilization: float = 0.8
    tpm_utilization: float = 0.8
    global_max_inflight: int = 2
    scarce_max_inflight: int = 1
    unconfigured_max_inflight: int = 1
    limits: Mapping[QuotaScope, QuotaGroupLimit] = field(default_factory=dict)
    model_aliases: Mapping[str, str] = field(default_factory=dict)
    key_project_groups: Mapping[str, str] = field(default_factory=dict)
    scarce_model_groups: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.default_project_group.strip():
            raise ValueError("default_project_group не может быть пустым")
        if not math.isfinite(self.rpm_utilization) or not (0.0 < self.rpm_utilization <= 1.0):
            raise ValueError("rpm_utilization должен быть в диапазоне (0, 1]")
        if not math.isfinite(self.tpm_utilization) or not (0.0 < self.tpm_utilization <= 1.0):
            raise ValueError("tpm_utilization должен быть в диапазоне (0, 1]")
        if self.global_max_inflight < 1:
            raise ValueError("global_max_inflight должен быть >= 1")
        if self.scarce_max_inflight < 1:
            raise ValueError("scarce_max_inflight должен быть >= 1")
        if self.unconfigured_max_inflight < 1:
            raise ValueError("unconfigured_max_inflight должен быть >= 1")

        norm_aliases: dict[str, str] = {}
        for raw_alias, raw_group in self.model_aliases.items():
            alias_norm = raw_alias.strip().lower()
            group_norm = canonical_model_group(raw_group)
            if alias_norm and group_norm:
                norm_aliases[alias_norm] = group_norm
                norm_aliases[canonical_model_group(alias_norm)] = group_norm
        object.__setattr__(self, "model_aliases", norm_aliases)

        norm_keys = {
            k.strip(): v.strip()
            for k, v in self.key_project_groups.items()
            if k.strip() and v.strip()
        }
        object.__setattr__(self, "key_project_groups", norm_keys)

        norm_scarce = frozenset(
            canonical_model_group(m) for m in self.scarce_model_groups if m and m.strip()
        )
        object.__setattr__(self, "scarce_model_groups", norm_scarce)

        norm_limits: dict[QuotaScope, QuotaGroupLimit] = {}
        for scope, lim in self.limits.items():
            norm_scope = QuotaScope(
                project_group=scope.project_group.strip(),
                model_group=canonical_model_group(scope.model_group),
            )
            norm_limits[norm_scope] = lim
        object.__setattr__(self, "limits", norm_limits)

    def resolve_project_group(
        self,
        *,
        key_id: str | None = None,
        project_group: str | None = None,
    ) -> str:
        if project_group and project_group.strip():
            return project_group.strip()
        if key_id and key_id.strip():
            mapped = self.key_project_groups.get(key_id.strip())
            if mapped:
                return mapped
        return self.default_project_group

    def resolve_model_group(self, model: str) -> str:
        raw = model.strip().lower()
        if raw in self.model_aliases:
            return self.model_aliases[raw]
        canon = canonical_model_group(raw)
        if canon in self.model_aliases:
            return self.model_aliases[canon]
        return canon

    def resolve_scope(
        self,
        model: str,
        *,
        key_id: str | None = None,
        project_group: str | None = None,
    ) -> QuotaScope:
        return QuotaScope(
            project_group=self.resolve_project_group(key_id=key_id, project_group=project_group),
            model_group=self.resolve_model_group(model),
        )

    def limit_for(self, scope: QuotaScope) -> QuotaGroupLimit | None:
        return self.limits.get(scope)

    def is_configured(self, scope: QuotaScope) -> bool:
        lim = self.limit_for(scope)
        return lim is not None and (
            lim.rpm is not None or lim.tpm is not None or lim.rpd is not None
        )

    def unconfigured_dimensions(self, scope: QuotaScope) -> tuple[str, ...]:
        """Явно вернуть список не заданных оператором измерений квоты."""
        lim = self.limit_for(scope)
        missing: list[str] = []
        if lim is None or lim.rpm is None:
            missing.append("rpm")
        if lim is None or lim.tpm is None:
            missing.append("tpm")
        if lim is None or lim.rpd is None:
            missing.append("rpd")
        return tuple(missing)

    def is_scarce(self, scope: QuotaScope) -> bool:
        if scope.model_group in self.scarce_model_groups:
            return True
        lim = self.limit_for(scope)
        return bool(lim is not None and lim.scarce)

    def effective_rpm(self, scope: QuotaScope) -> float | None:
        lim = self.limit_for(scope)
        if lim is None or lim.rpm is None:
            return None
        return lim.rpm * self.rpm_utilization

    def effective_tpm(self, scope: QuotaScope) -> int | None:
        """Эффективный предел входного TPM с учётом запаса (по умолчанию 80%, запас 20%)."""
        lim = self.limit_for(scope)
        if lim is None or lim.tpm is None:
            return None
        return max(1, math.floor(lim.tpm * self.tpm_utilization + 1e-9))

    def effective_rpd(self, scope: QuotaScope) -> int | None:
        """Явно настроенный суточный лимит запросов (RPD) без вшитых Free Tier значений."""
        lim = self.limit_for(scope)
        if lim is None or lim.rpd is None:
            return None
        return lim.rpd

    def production_rpd_reserve_for(self, scope: QuotaScope) -> int:
        lim = self.limit_for(scope)
        if lim is None:
            return 0
        return lim.production_rpd_reserve

    def min_spacing_seconds(self, scope: QuotaScope) -> float | None:
        eff = self.effective_rpm(scope)
        if eff is None:
            return None
        return 60.0 / eff

    def window_max_requests(self, scope: QuotaScope) -> int | None:
        eff = self.effective_rpm(scope)
        if eff is None:
            return None
        return max(1, math.floor(eff + 1e-9))

    def max_inflight_for(self, scope: QuotaScope) -> int:
        cap = self.global_max_inflight
        lim = self.limit_for(scope)
        if lim is not None and lim.max_inflight is not None:
            cap = min(cap, lim.max_inflight)
        if self.is_scarce(scope):
            cap = min(cap, self.scarce_max_inflight)
        if not self.is_configured(scope):
            # Без явно подтверждённого лимита не повышаем нагрузку автоматически.
            cap = min(cap, self.unconfigured_max_inflight)
        return max(1, cap)


def _parse_json_object(raw: str, *, env_name: str) -> dict[str, object]:
    text = raw.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{env_name}: некорректный JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{env_name}: ожидается JSON-объект")
    return parsed


def build_pacing_policy_from_env(
    *,
    default_project_group: str = "default",
    rpm_utilization: float = 0.8,
    tpm_utilization: float = 0.8,
    global_max_inflight: int = 2,
    scarce_max_inflight: int = 1,
    limits_json: str = "",
    model_aliases_json: str = "",
    key_projects_json: str = "",
    scarce_models: list[str] | tuple[str, ...] = (),
) -> QuotaPacingPolicy:
    """Собрать и провалидировать QuotaPacingPolicy из строковых настроек окружения."""
    raw_aliases = _parse_json_object(model_aliases_json, env_name="LLM_QUOTA_MODEL_ALIASES_JSON")
    aliases: dict[str, str] = {}
    for k, v in raw_aliases.items():
        if not isinstance(v, str) or not v.strip():
            raise ValueError(
                f"LLM_QUOTA_MODEL_ALIASES_JSON[{k!r}]: значение должно быть непустой строкой"
            )
        canon_k = canonical_model_group(str(k))
        canon_v = canonical_model_group(v)
        if canon_k and canon_v:
            aliases[canon_k] = canon_v

    raw_keys = _parse_json_object(key_projects_json, env_name="LLM_QUOTA_KEY_PROJECTS_JSON")
    key_projects: dict[str, str] = {}
    for k, v in raw_keys.items():
        if not isinstance(v, str) or not v.strip():
            raise ValueError(
                f"LLM_QUOTA_KEY_PROJECTS_JSON[{k!r}]: значение должно быть непустой строкой"
            )
        key_projects[str(k)] = v

    raw_limits = _parse_json_object(limits_json, env_name="LLM_QUOTA_LIMITS_JSON")
    limits: dict[QuotaScope, QuotaGroupLimit] = {}
    for scope_spec, entry in raw_limits.items():
        if not isinstance(entry, dict):
            raise ValueError(
                f"LLM_QUOTA_LIMITS_JSON[{scope_spec!r}]: "
                "ожидается объект {rpm, tpm, rpd, production_rpd_reserve, max_inflight, scarce}"
            )
        if "::" in scope_spec:
            proj, model_part = scope_spec.split("::", 1)
            proj = proj.strip() or default_project_group
        else:
            proj = default_project_group
            model_part = scope_spec
        norm_model = canonical_model_group(model_part)
        model_group = canonical_model_group(aliases.get(norm_model, norm_model))
        if not model_group:
            raise ValueError(f"LLM_QUOTA_LIMITS_JSON[{scope_spec!r}]: пустая группа модели")
        rpm_raw = entry.get("rpm")
        if rpm_raw is not None and (
            isinstance(rpm_raw, bool) or not isinstance(rpm_raw, (int, float))
        ):
            raise ValueError(f"LLM_QUOTA_LIMITS_JSON[{scope_spec!r}].rpm: ожидается число")
        tpm_raw = entry.get("tpm")
        if tpm_raw is not None and (isinstance(tpm_raw, bool) or not isinstance(tpm_raw, int)):
            raise ValueError(f"LLM_QUOTA_LIMITS_JSON[{scope_spec!r}].tpm: ожидается целое число")
        rpd_raw = entry.get("rpd")
        if rpd_raw is not None and (isinstance(rpd_raw, bool) or not isinstance(rpd_raw, int)):
            raise ValueError(f"LLM_QUOTA_LIMITS_JSON[{scope_spec!r}].rpd: ожидается целое число")
        reserve_raw = entry.get("production_rpd_reserve", 0)
        if isinstance(reserve_raw, bool) or not isinstance(reserve_raw, int):
            raise ValueError(
                f"LLM_QUOTA_LIMITS_JSON[{scope_spec!r}].production_rpd_reserve: "
                "ожидается целое число"
            )
        inflight_raw = entry.get("max_inflight")
        if inflight_raw is not None and (
            isinstance(inflight_raw, bool) or not isinstance(inflight_raw, int)
        ):
            raise ValueError(
                f"LLM_QUOTA_LIMITS_JSON[{scope_spec!r}].max_inflight: ожидается целое число"
            )
        scarce_raw = entry.get("scarce", False)
        if not isinstance(scarce_raw, bool):
            raise ValueError(f"LLM_QUOTA_LIMITS_JSON[{scope_spec!r}].scarce: ожидается boolean")
        limits[QuotaScope(project_group=proj, model_group=model_group)] = QuotaGroupLimit(
            rpm=float(rpm_raw) if rpm_raw is not None else None,
            tpm=tpm_raw,
            rpd=rpd_raw,
            production_rpd_reserve=reserve_raw,
            max_inflight=inflight_raw,
            scarce=scarce_raw,
        )

    scarce_groups = frozenset(
        canonical_model_group(aliases.get(canonical_model_group(m), canonical_model_group(m)))
        for m in scarce_models
        if m and m.strip()
    )
    return QuotaPacingPolicy(
        default_project_group=default_project_group,
        rpm_utilization=rpm_utilization,
        tpm_utilization=tpm_utilization,
        global_max_inflight=global_max_inflight,
        scarce_max_inflight=scarce_max_inflight,
        limits=limits,
        model_aliases=aliases,
        key_project_groups=key_projects,
        scarce_model_groups=scarce_groups,
    )
