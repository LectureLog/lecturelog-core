from __future__ import annotations

import contextlib
import json
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC
from email.utils import parsedate_to_datetime
from typing import Any, Literal

QuotaKind = Literal["rpm", "tpm", "rpd", "unknown"]

_FALLBACK_TTL = 60.0
_RETRY_DELAY_RE = re.compile(r"(\d+(?:\.\d+)?)s")


@dataclass(frozen=True)
class QuotaViolation:
    """Одно нарушение квоты из Google QuotaFailure.violations."""

    kind: QuotaKind
    quota_id: str = ""
    quota_metric: str = ""
    model: str | None = None
    location: str | None = None
    quota_value: str | None = None


@dataclass(frozen=True)
class PreviousErrorSignal:
    """Разобранная запись из OpenRouter metadata.previous_errors."""

    status_code: int | None
    provider_name: str | None
    kind: QuotaKind
    ttl_seconds: float
    violations: tuple[QuotaViolation, ...] = ()
    is_zero_limit: bool = False


def _is_zero_limit_rpd(violations: tuple[QuotaViolation, ...]) -> bool:
    rpd_viols = [v for v in violations if v.kind == "rpd"]
    return bool(rpd_viols) and all(
        v.quota_value is not None and v.quota_value.strip() == "0" for v in rpd_viols
    )


@dataclass(frozen=True)
class ParsedRateLimit:
    """Структурированный разбор ответа 429 (или 401 с previous_errors) от OpenRouter/Google."""

    kind: QuotaKind
    ttl_seconds: float
    violations: tuple[QuotaViolation, ...] = ()
    retry_info_seconds: float | None = None
    retry_after_seconds: float | None = None
    provider_name: str | None = None
    is_byok: bool | None = None
    previous_errors: tuple[PreviousErrorSignal, ...] = ()
    is_zero_limit: bool = False


def _maybe_parse_json(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except ValueError:
            return None
    return value


def _classify_violation_kind(quota_id: str, quota_metric: str) -> QuotaKind:
    combined = f"{quota_id} {quota_metric}".lower()
    if "perday" in combined or "per_day" in combined or "daily" in combined:
        return "rpd"
    if (
        "inputtoken" in combined
        or "input_token" in combined
        or "tokensperminute" in combined
        or "tokens_per_minute" in combined
        or "token_count" in combined
    ):
        return "tpm"
    if (
        "perminute" in combined
        or "per_minute" in combined
        or "requestsperminute" in combined
        or "request_count" in combined
    ):
        return "rpm"
    return "unknown"


def _parse_retry_delay(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        val = float(value)
        return val if math.isfinite(val) and val >= 0.0 else None
    if isinstance(value, str):
        m = _RETRY_DELAY_RE.fullmatch(value.strip())
        if m:
            val = float(m.group(1))
            return val if math.isfinite(val) and val >= 0.0 else None
    return None


def _parse_retry_after_header(headers: Any, *, now: float | None = None) -> float | None:
    if not headers:
        return None
    raw_val: Any = None
    if isinstance(headers, Mapping):
        for k, v in headers.items():
            if str(k).lower() == "retry-after":
                raw_val = v
                break
    elif hasattr(headers, "get"):
        raw_val = headers.get("retry-after") or headers.get("Retry-After")
    if raw_val is None:
        return None
    text = str(raw_val).strip()
    if not text:
        return None
    try:
        seconds = float(text)
        if math.isfinite(seconds) and seconds >= 0.0:
            return seconds
        return None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        current = time.time() if now is None else now
        return max(0.0, dt.timestamp() - current)
    except (TypeError, ValueError, OverflowError):
        return None


def _parse_google_payload(
    raw: Any,
    *,
    seconds_to_midnight: float,
    retry_after_seconds: float | None = None,
) -> tuple[QuotaKind, float, tuple[QuotaViolation, ...], float | None]:
    data = _maybe_parse_json(raw)
    violations: list[QuotaViolation] = []
    retry_info_seconds: float | None = None

    if isinstance(data, dict):
        error_obj = data.get("error") if isinstance(data.get("error"), dict) else data
        details = error_obj.get("details")
        if isinstance(details, list):
            for entry in details:
                if not isinstance(entry, dict):
                    continue
                entry_type = str(entry.get("@type", ""))
                if "QuotaFailure" in entry_type:
                    raw_viols = entry.get("violations")
                    if isinstance(raw_viols, list):
                        for viol in raw_viols:
                            if not isinstance(viol, dict):
                                continue
                            qid = str(viol.get("quotaId") or "")
                            qmetric = str(viol.get("quotaMetric") or "")
                            dims = viol.get("quotaDimensions")
                            model = (
                                str(dims["model"])
                                if isinstance(dims, dict) and dims.get("model") is not None
                                else None
                            )
                            location = (
                                str(dims["location"])
                                if isinstance(dims, dict) and dims.get("location") is not None
                                else None
                            )
                            qval = (
                                str(viol["quotaValue"])
                                if viol.get("quotaValue") is not None
                                else None
                            )
                            violations.append(
                                QuotaViolation(
                                    kind=_classify_violation_kind(qid, qmetric),
                                    quota_id=qid,
                                    quota_metric=qmetric,
                                    model=model,
                                    location=location,
                                    quota_value=qval,
                                )
                            )
                elif "RetryInfo" in entry_type:
                    parsed_delay = _parse_retry_delay(entry.get("retryDelay"))
                    if parsed_delay is not None:
                        retry_info_seconds = (
                            parsed_delay
                            if retry_info_seconds is None
                            else max(retry_info_seconds, parsed_delay)
                        )

    kinds = {v.kind for v in violations}
    if not violations and isinstance(data, dict):
        error_obj = data.get("error") if isinstance(data.get("error"), dict) else data
        msg_lower = str(error_obj.get("message") or "").lower()
        if any(
            tok in msg_lower
            for tok in (
                "per_day",
                "perday",
                "requests_per_day",
                "daily quota",
                "daily limit",
            )
        ):
            kinds.add("rpd")
        if any(
            tok in msg_lower
            for tok in (
                "tokens_per_minute",
                "tokensperminute",
                "input_token_count",
            )
        ):
            kinds.add("tpm")
        if any(
            tok in msg_lower
            for tok in (
                "requests_per_minute",
                "requestsperminute",
                "per_minute",
                "perminute",
            )
        ):
            kinds.add("rpm")

    positive_hints = [
        h for h in (retry_info_seconds, retry_after_seconds) if h is not None and h > 0.0
    ]

    if "rpd" in kinds:
        return "rpd", float(seconds_to_midnight), tuple(violations), retry_info_seconds
    if "tpm" in kinds:
        ttl = max(positive_hints) if positive_hints else _FALLBACK_TTL
        return "tpm", ttl, tuple(violations), retry_info_seconds
    if "rpm" in kinds:
        ttl = max(positive_hints) if positive_hints else _FALLBACK_TTL
        return "rpm", ttl, tuple(violations), retry_info_seconds

    unknown_ttl = max([_FALLBACK_TTL, *positive_hints])
    return "unknown", unknown_ttl, tuple(violations), retry_info_seconds


def parse_cooldown_ttl(
    raw: str | dict[str, Any], *, seconds_to_midnight: float
) -> tuple[float, str]:
    """Из metadata.raw (формат ошибки Google) вернуть (ttl_сек, вид).

    вид: 'rpm' | 'tpm' | 'rpd' | 'unknown'. RPM/TPM → retryDelay; RPD → до
    полуночи Pacific (retryDelay для RPD игнорируется); иначе → фикс-60с.
    Парсинг защитный: любой сбой → unknown.
    """
    try:
        kind, ttl, _violations, _retry_info = _parse_google_payload(
            raw,
            seconds_to_midnight=seconds_to_midnight,
        )
        return ttl, kind
    except Exception:
        return _FALLBACK_TTL, "unknown"


def _extract_error_obj(payload: Any) -> dict[str, Any] | None:
    parsed = _maybe_parse_json(payload)
    if not isinstance(parsed, dict):
        return None
    inner = parsed.get("error")
    if isinstance(inner, dict):
        return inner
    return parsed


def _object_to_error_dict(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, (dict, str)):
        return _extract_error_obj(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump()
        except Exception:
            dumped = None
        if dumped is not None:
            return _extract_error_obj(dumped)
    inner_error = getattr(value, "error", None)
    if inner_error is not None and inner_error is not value:
        inner_dict = _object_to_error_dict(inner_error)
        if inner_dict is not None:
            return inner_dict
    extracted: dict[str, Any] = {}
    for attr in ("code", "status", "message", "details", "metadata"):
        attr_val = getattr(value, attr, None)
        if attr_val is not None:
            if attr == "metadata" and callable(getattr(attr_val, "model_dump", None)):
                with contextlib.suppress(Exception):
                    attr_val = attr_val.model_dump()
            extracted[attr] = attr_val
    return extracted or None


def _iter_error_candidates(error: Any) -> list[Any]:
    if isinstance(error, (dict, str)):
        return [error]
    candidates: list[Any] = []
    body = getattr(error, "body", None)
    if body is not None:
        candidates.append(body)
    response = getattr(error, "response", None)
    if response is not None:
        try:
            candidates.append(response.json())
        except Exception:
            text = getattr(response, "text", None)
            if isinstance(text, str):
                candidates.append(text)
    candidates.append(error)
    return candidates


def _extract_primary_error_obj(error: Any) -> dict[str, Any] | None:
    for candidate in _iter_error_candidates(error):
        err_obj = _object_to_error_dict(candidate)
        if isinstance(err_obj, dict):
            return err_obj
    return None


def _extract_metadata(error: Any) -> dict[str, Any]:
    for candidate in _iter_error_candidates(error):
        err_obj = _object_to_error_dict(candidate)
        if not isinstance(err_obj, dict):
            continue
        raw_meta = err_obj.get("metadata")
        if callable(getattr(raw_meta, "model_dump", None)):
            with contextlib.suppress(Exception):
                raw_meta = raw_meta.model_dump()
        meta = _maybe_parse_json(raw_meta)
        if isinstance(meta, dict):
            return meta
    return {}


def parse_rate_limit_error(
    error: Any,
    *,
    seconds_to_midnight: float,
    now: float | None = None,
) -> ParsedRateLimit:
    """Разобрать ошибку OpenRouter/openai SDK (429 или 401 с previous_errors).

    Поддерживает исходное (`{"error": ...}`) и распакованное SDK тело,
    строковое и объектное `metadata` / `metadata.raw`, заголовок `Retry-After`,
    несколько `QuotaFailure.violations` и историю `metadata.previous_errors`.
    История `previous_errors` разбирается отдельно и не искажает классификацию
    текущего ответа.
    """
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    retry_after = _parse_retry_after_header(headers, now=now)

    primary_err_obj = _extract_primary_error_obj(error)
    metadata = _extract_metadata(error)
    provider_name = (
        str(metadata["provider_name"]) if metadata.get("provider_name") is not None else None
    )
    is_byok = metadata.get("is_byok") if isinstance(metadata.get("is_byok"), bool) else None

    raw_current = metadata.get("raw")
    if raw_current is None or (isinstance(raw_current, str) and not raw_current.strip()):
        raw_current = primary_err_obj
    kind, ttl, violations, retry_info = _parse_google_payload(
        raw_current,
        seconds_to_midnight=seconds_to_midnight,
        retry_after_seconds=retry_after,
    )

    previous_signals: list[PreviousErrorSignal] = []
    raw_prev = _maybe_parse_json(metadata.get("previous_errors"))
    if isinstance(raw_prev, list):
        for item in raw_prev:
            item_dict = _maybe_parse_json(item)
            if not isinstance(item_dict, dict):
                continue
            code_raw = item_dict.get("code")
            try:
                status_code = int(code_raw) if code_raw is not None else None
            except (TypeError, ValueError):
                status_code = None
            prev_provider = (
                str(item_dict["provider_name"])
                if item_dict.get("provider_name") is not None
                else None
            )
            prev_kind, prev_ttl, prev_viols, _ = _parse_google_payload(
                item_dict.get("raw"),
                seconds_to_midnight=seconds_to_midnight,
            )
            previous_signals.append(
                PreviousErrorSignal(
                    status_code=status_code,
                    provider_name=prev_provider,
                    kind=prev_kind,
                    ttl_seconds=prev_ttl,
                    violations=prev_viols,
                    is_zero_limit=_is_zero_limit_rpd(prev_viols),
                )
            )

    is_zero_limit = _is_zero_limit_rpd(violations)

    return ParsedRateLimit(
        kind=kind,
        ttl_seconds=ttl,
        violations=violations,
        retry_info_seconds=retry_info,
        retry_after_seconds=retry_after,
        provider_name=provider_name,
        is_byok=is_byok,
        previous_errors=tuple(previous_signals),
        is_zero_limit=is_zero_limit,
    )
