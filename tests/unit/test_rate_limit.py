import json
from datetime import UTC, datetime
from email.utils import format_datetime
from pathlib import Path

import httpx
import openai

from lecturelog.infrastructure.llm.rate_limit import (
    parse_cooldown_ttl,
    parse_rate_limit_error,
)

# Реальные образцы из spike (2026-07-04).
RPD_RAW = (
    '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":['
    '{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":['
    '{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},'
    '{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"58s"}]}}'
)
RPM_RAW = (
    '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":['
    '{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":['
    '{"quotaId":"GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},'
    '{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"38s"}]}}'
)
# retryDelay = null (битый формат) — RPD не должен зависеть от него.
RPD_RAW_NULL_RETRY_DELAY = (
    '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":['
    '{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":['
    '{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},'
    '{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":null}]}}'
)
# retryDelay отсутствует вовсе.
RPD_RAW_NO_RETRY_DELAY = (
    '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":['
    '{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":['
    '{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},'
    '{"@type":"type.googleapis.com/google.rpc.RetryInfo"}]}}'
)
# retryDelay в непривычном формате слов ("38seconds" вместо "38s") при RPM.
RPM_RAW_BAD_RETRY_DELAY = (
    '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":['
    '{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":['
    '{"quotaId":"GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},'
    '{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"38seconds"}]}}'
)


def test_rpm_uses_retry_delay():
    ttl, kind = parse_cooldown_ttl(RPM_RAW, seconds_to_midnight=1000.0)
    assert kind == "rpm"
    assert 30 <= ttl <= 60  # retryDelay 38s


def test_rpd_uses_midnight_not_retry_delay():
    ttl, kind = parse_cooldown_ttl(RPD_RAW, seconds_to_midnight=1000.0)
    assert kind == "rpd"
    assert ttl == 1000.0  # игнорируем врущий retryDelay 58s


def test_unparseable_falls_back_to_60():
    ttl, kind = parse_cooldown_ttl("не json", seconds_to_midnight=1000.0)
    assert kind == "unknown"
    assert ttl == 60.0


def test_rpd_with_null_retry_delay_still_uses_midnight():
    # retryDelay=null не должен ронять весь парсинг и терять уже найденный RPD.
    ttl, kind = parse_cooldown_ttl(RPD_RAW_NULL_RETRY_DELAY, seconds_to_midnight=1000.0)
    assert kind == "rpd"
    assert ttl == 1000.0


def test_rpd_with_missing_retry_delay_still_uses_midnight():
    ttl, kind = parse_cooldown_ttl(RPD_RAW_NO_RETRY_DELAY, seconds_to_midnight=1000.0)
    assert kind == "rpd"
    assert ttl == 1000.0


def test_rpm_with_malformed_retry_delay_falls_back_to_60():
    # "38seconds" не матчится якорным regex — используем фикс-fallback, но kind
    # остаётся "rpm" (квота распознана верно).
    ttl, kind = parse_cooldown_ttl(RPM_RAW_BAD_RETRY_DELAY, seconds_to_midnight=1000.0)
    assert kind == "rpm"
    assert ttl == 60.0


TPM_RAW = json.dumps(
    {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": (
                                "generativelanguage.googleapis.com/"
                                "generate_content_free_tier_input_token_count"
                            ),
                            "quotaId": "GenerateContentInputTokensPerModelPerMinute-FreeTier",
                            "quotaDimensions": {"location": "global", "model": "gemini-3.6-flash"},
                            "quotaValue": "250000",
                        }
                    ],
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "24.5s"},
            ],
        }
    }
)

MULTI_RPM_AND_RPD_RAW = json.dumps(
    {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                            "quotaDimensions": {"model": "gemini-3.6-flash"},
                        },
                        {
                            "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                            "quotaDimensions": {"model": "gemini-3.6-flash"},
                        },
                    ],
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "5s"},
            ],
        }
    }
)


def _make_rate_limit_error(
    body,
    *,
    headers: dict[str, str] | None = None,
    sdk_unwrapped: bool = False,
) -> openai.RateLimitError:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp = httpx.Response(429, request=req, json=body, headers=headers)
    err_body = body.get("error", body) if (sdk_unwrapped and isinstance(body, dict)) else body
    return openai.RateLimitError(message="rate limited", response=resp, body=err_body)


def test_tpm_is_distinguished_from_rpm():
    ttl, kind = parse_cooldown_ttl(TPM_RAW, seconds_to_midnight=1000.0)
    assert kind == "tpm"
    assert ttl == 24.5


def test_multiple_violations_rpd_beats_simultaneous_rpm_and_short_retry_delay():
    ttl, kind = parse_cooldown_ttl(MULTI_RPM_AND_RPD_RAW, seconds_to_midnight=43200.0)
    assert kind == "rpd"
    assert ttl == 43200.0


def test_parse_rate_limit_error_handles_sdk_unwrapped_body_and_object_metadata():
    # Реальный openai SDK часто распаковывает body["error"] в error.body;
    # metadata.raw может быть уже словарём (объектным представлением).
    raw_obj = json.loads(TPM_RAW)
    envelope = {
        "error": {
            "code": 429,
            "message": "Provider returned error",
            "metadata": {
                "provider_name": "Google AI Studio",
                "is_byok": True,
                "raw": raw_obj,
            },
        }
    }
    err = _make_rate_limit_error(envelope, sdk_unwrapped=True)
    parsed = parse_rate_limit_error(err, seconds_to_midnight=5000.0)
    assert parsed.kind == "tpm"
    assert parsed.ttl_seconds == 24.5
    assert parsed.provider_name == "Google AI Studio"
    assert parsed.is_byok is True
    assert len(parsed.violations) == 1
    assert parsed.violations[0].model == "gemini-3.6-flash"


def test_parse_rate_limit_error_handles_stringified_metadata_and_retry_after_header():
    envelope = {
        "error": {
            "code": 429,
            "message": "rate limited",
            "metadata": json.dumps({"raw": RPM_RAW, "provider_name": "Google AI Studio"}),
        }
    }
    # RetryInfo = 38s, Retry-After = 52s -> берём безопасный максимум 52s.
    err = _make_rate_limit_error(envelope, headers={"Retry-After": "52"}, sdk_unwrapped=True)
    parsed = parse_rate_limit_error(err, seconds_to_midnight=5000.0)
    assert parsed.kind == "rpm"
    assert parsed.ttl_seconds == 52.0
    assert parsed.retry_after_seconds == 52.0
    assert parsed.retry_info_seconds == 38.0


def test_parse_rate_limit_error_handles_http_date_retry_after():
    now_dt = datetime(2026, 12, 15, 12, 0, 0, tzinfo=UTC)
    target_dt = datetime(2026, 12, 15, 12, 0, 45, tzinfo=UTC)
    envelope = {"error": {"code": 429, "metadata": {"raw": RPM_RAW}}}
    err = _make_rate_limit_error(
        envelope,
        headers={"Retry-After": format_datetime(target_dt, usegmt=True)},
    )
    parsed = parse_rate_limit_error(err, seconds_to_midnight=5000.0, now=now_dt.timestamp())
    assert parsed.kind == "rpm"
    assert parsed.ttl_seconds == 45.0


def test_parse_rate_limit_error_previous_errors_do_not_distort_current_classification():
    # Текущий ответ — 429 RPM (38s), но в previous_errors лежит 429 RPD.
    # История предыдущих отказов не должна менять классификацию текущего ответа.
    envelope = {
        "error": {
            "code": 429,
            "message": "Provider returned error",
            "metadata": {
                "raw": RPM_RAW,
                "provider_name": "Google AI Studio",
                "previous_errors": [
                    {"code": 429, "provider_name": "Google AI Studio", "raw": RPD_RAW},
                ],
            },
        }
    }
    err = _make_rate_limit_error(envelope, sdk_unwrapped=True)
    parsed = parse_rate_limit_error(err, seconds_to_midnight=9000.0)
    assert parsed.kind == "rpm"
    assert parsed.ttl_seconds == 38.0
    assert len(parsed.previous_errors) == 1
    assert parsed.previous_errors[0].kind == "rpd"
    assert parsed.previous_errors[0].ttl_seconds == 9000.0


def test_parse_rate_limit_error_extracts_previous_rpd_from_prod_401_fixture():
    fixture_path = (
        Path(__file__).parent.parent
        / "fixtures"
        / "provider_errors"
        / "openrouter_401_with_previous_429.txt"
    )
    text = fixture_path.read_text(encoding="utf-8")
    # Извлекаем dict из "Error code: 401 - {...}"
    import ast

    body = ast.literal_eval(text.split(" - ", 1)[1])
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp = httpx.Response(401, request=req, json=body)
    auth_err = openai.AuthenticationError(
        message="Provider returned error", response=resp, body=body["error"]
    )
    parsed = parse_rate_limit_error(auth_err, seconds_to_midnight=7200.0)
    # Текущий ответ — 401, а не 429 (kind текущего ответа unknown, не rpd),
    # но все 3 записи в previous_errors распознаны как rpd до полуночи.
    assert parsed.kind == "unknown"
    assert len(parsed.previous_errors) == 3
    assert all(prev.kind == "rpd" and prev.ttl_seconds == 7200.0 for prev in parsed.previous_errors)


def test_parse_rate_limit_error_handles_http200_dict_payloads_and_explicit_markers() -> None:
    rpd_dict = {
        "code": 429,
        "message": "Quota exceeded: requests_per_day limit reached",
        "metadata": {"provider_name": "Google AI Studio", "is_byok": True},
    }
    parsed_rpd = parse_rate_limit_error(rpd_dict, seconds_to_midnight=5000.0)
    assert parsed_rpd.kind == "rpd"
    assert parsed_rpd.ttl_seconds == 5000.0
    assert parsed_rpd.provider_name == "Google AI Studio"
    assert parsed_rpd.is_byok is True

    tpm_dict = {
        "code": 429,
        "message": "Rate limit exceeded for tokens_per_minute",
    }
    parsed_tpm = parse_rate_limit_error(tpm_dict, seconds_to_midnight=5000.0)
    assert parsed_tpm.kind == "tpm"

    rpm_dict = {
        "code": 429,
        "message": "Too many requests_per_minute",
    }
    parsed_rpm = parse_rate_limit_error(rpm_dict, seconds_to_midnight=5000.0)
    assert parsed_rpm.kind == "rpm"

    # Обычный 429 без явного маркера PerDay НЕ должен ложно классифицироваться как RPD.
    generic_dict = {
        "code": 429,
        "message": "Provider returned rate limit error, try again later",
    }
    parsed_generic = parse_rate_limit_error(generic_dict, seconds_to_midnight=5000.0)
    assert parsed_generic.kind == "unknown"
    assert parsed_generic.ttl_seconds == 60.0
