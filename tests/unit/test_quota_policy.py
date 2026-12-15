from __future__ import annotations

import json

import pytest

from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.config.settings import LlmConfig


@pytest.fixture(autouse=True)
def _ignore_env_file(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


def test_starter_profile_has_no_hardcoded_rpm_and_uses_safe_defaults():
    policy = QuotaPacingPolicy()

    assert policy.rpm_utilization == pytest.approx(0.8)
    assert policy.global_max_inflight == 2
    assert policy.scarce_max_inflight == 1
    assert policy.limits == {}

    scope = policy.resolve_scope("google/gemini-3.6-flash")
    assert scope == QuotaScope(project_group="default", model_group="gemini-3.6-flash")
    assert not policy.is_configured(scope)
    assert policy.effective_rpm(scope) is None
    assert policy.min_spacing_seconds(scope) is None
    assert policy.window_max_requests(scope) is None
    # Неизвестный лимит не разгоняет нагрузку автоматически.
    assert policy.max_inflight_for(scope) == 1


def test_aliases_and_same_project_keys_share_single_quota_scope():
    policy = QuotaPacingPolicy(
        default_project_group="gcp-main",
        limits={
            QuotaScope("gcp-main", "gemini-3.6-flash"): QuotaGroupLimit(rpm=10.0),
            QuotaScope("gcp-main", "gemini-3.5-flash-lite"): QuotaGroupLimit(rpm=15.0),
            QuotaScope("gcp-alt", "gemini-3.6-flash"): QuotaGroupLimit(rpm=5.0),
        },
        model_aliases={
            "google/gemini-3.6-flash": "gemini-3.6-flash",
            "google/gemini-3.6-flash-001": "gemini-3.6-flash",
            "google/gemini-3.6-flash-preview": "gemini-3.6-flash",
        },
        key_project_groups={
            "key-1": "gcp-main",
            "key-2": "gcp-main",
            "key-3": "gcp-main",
            "key-4": "gcp-alt",
        },
    )

    s1 = policy.resolve_scope("google/gemini-3.6-flash", key_id="key-1")
    s2 = policy.resolve_scope("google/gemini-3.6-flash-001", key_id="key-2")
    s3 = policy.resolve_scope("google/gemini-3.6-flash-preview", key_id="key-3")
    assert s1 == s2 == s3 == QuotaScope("gcp-main", "gemini-3.6-flash")

    # 3 ключа одного проекта НЕ дают 3× RPM: 80% от 10 RPM = 8.0 RPM -> шаг 7.5 с.
    assert policy.effective_rpm(s1) == pytest.approx(8.0)
    assert policy.min_spacing_seconds(s1) == pytest.approx(7.5)
    assert policy.window_max_requests(s1) == 8
    assert policy.max_inflight_for(s1) == 2

    # Независимая модельная группа и независимый проект дают отдельные области.
    lite_scope = policy.resolve_scope("google/gemini-3.5-flash-lite", key_id="key-1")
    alt_scope = policy.resolve_scope("google/gemini-3.6-flash", key_id="key-4")
    assert lite_scope != s1
    assert alt_scope != s1
    assert policy.effective_rpm(lite_scope) == pytest.approx(12.0)
    assert policy.effective_rpm(alt_scope) == pytest.approx(4.0)


def test_scarce_model_enforces_single_inflight_request():
    policy = QuotaPacingPolicy(
        global_max_inflight=2,
        scarce_max_inflight=1,
        limits={
            QuotaScope("default", "gemini-3.8-flash"): QuotaGroupLimit(rpm=10.0, scarce=True),
            QuotaScope("default", "gemini-3.6-flash"): QuotaGroupLimit(rpm=10.0),
        },
    )

    scarce_scope = policy.resolve_scope("google/gemini-3.8-flash")
    normal_scope = policy.resolve_scope("google/gemini-3.6-flash")
    assert policy.max_inflight_for(scarce_scope) == 1
    assert policy.max_inflight_for(normal_scope) == 2


def test_llm_config_parses_quota_pacing_env_and_validates(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_QUOTA_PROJECT_GROUP", "proj-a")
    monkeypatch.setenv("LLM_QUOTA_RPM_UTILIZATION", "0.8")
    monkeypatch.setenv("LLM_QUOTA_GLOBAL_MAX_INFLIGHT", "2")
    monkeypatch.setenv("LLM_QUOTA_SCARCE_MAX_INFLIGHT", "1")
    monkeypatch.setenv(
        "LLM_QUOTA_LIMITS_JSON",
        json.dumps(
            {
                "proj-a::gemini-3.6-flash": {"rpm": 10},
                "gemini-3.8-flash": {"rpm": 5, "scarce": True},
            }
        ),
    )
    monkeypatch.setenv(
        "LLM_QUOTA_MODEL_ALIASES_JSON",
        json.dumps({"google/gemini-3.6-flash-001": "gemini-3.6-flash"}),
    )
    monkeypatch.setenv(
        "LLM_QUOTA_KEY_PROJECTS_JSON",
        json.dumps({"k1": "proj-a", "k2": "proj-a"}),
    )
    monkeypatch.setenv("LLM_QUOTA_SCARCE_MODELS", "google/gemini-3.8-flash")

    cfg = LlmConfig()
    policy = cfg.pacing_policy

    s_flash = policy.resolve_scope("google/gemini-3.6-flash-001", key_id="k2")
    assert s_flash == QuotaScope("proj-a", "gemini-3.6-flash")
    assert policy.effective_rpm(s_flash) == pytest.approx(8.0)
    assert policy.max_inflight_for(s_flash) == 2

    s_scarce = policy.resolve_scope("google/gemini-3.8-flash", key_id="k1")
    assert s_scarce == QuotaScope("proj-a", "gemini-3.8-flash")
    assert policy.effective_rpm(s_scarce) == pytest.approx(4.0)
    assert policy.max_inflight_for(s_scarce) == 1


def test_llm_config_rejects_invalid_quota_settings(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_QUOTA_LIMITS_JSON", "{not-json")
    with pytest.raises(ValueError, match="LLM_QUOTA_LIMITS_JSON"):
        LlmConfig()

    monkeypatch.setenv("LLM_QUOTA_LIMITS_JSON", json.dumps({"gemini-3.6-flash": {"rpm": 0}}))
    with pytest.raises(ValueError, match="rpm"):
        LlmConfig()

    monkeypatch.setenv("LLM_QUOTA_LIMITS_JSON", "")
    monkeypatch.setenv("LLM_QUOTA_PERMIT_TTL_S", "10")
    monkeypatch.setenv("LLM_QUOTA_PERMIT_HEARTBEAT_S", "10")
    with pytest.raises(ValueError, match="LLM_QUOTA_PERMIT_HEARTBEAT_S"):
        LlmConfig()
