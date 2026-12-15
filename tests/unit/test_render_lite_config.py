"""Unit-тесты конфигурации профилей оформления (тикет 19: Lite для обычных разделов)."""

from __future__ import annotations

import pytest

from lecturelog.config.model_policy import (
    DEFAULT_FLASH_MODELS,
    DEFAULT_RENDER_LITE_MODELS,
)
from lecturelog.config.settings import LlmConfig


@pytest.fixture(autouse=True)
def _ignore_env_file(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


def test_render_profile_defaults_keep_verified_flash_and_disable_lite(monkeypatch):
    """По умолчанию новые Lite-профили и эвристика сложности выключены."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    for var in (
        "LLM_RENDER_PROFILE",
        "LLM_MODELS_RENDER",
        "LLM_MODELS_RENDER_LITE",
        "LLM_EFFORT_RENDER",
        "LLM_EFFORT_RENDER_LITE",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = LlmConfig()

    assert cfg.render_profile == "flash"
    assert cfg.render_models == list(DEFAULT_FLASH_MODELS)
    assert cfg.render_lite_models == list(DEFAULT_RENDER_LITE_MODELS)
    assert cfg.render_lite_models == ["google/gemini-3.5-flash-lite"]
    assert cfg.effort_render == "medium"
    assert cfg.effort_render_lite_resolved == "medium"


@pytest.mark.parametrize("profile", ["flash", "lite", "complexity"])
def test_render_profile_supports_independent_modes(monkeypatch, profile):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_RENDER_PROFILE", profile)

    cfg = LlmConfig()

    assert cfg.render_profile == profile


def test_render_effort_is_configurable_independently_of_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_EFFORT_RENDER", "low")
    monkeypatch.setenv("LLM_EFFORT_RENDER_LITE", "minimal")

    cfg = LlmConfig()

    assert cfg.render_models == list(DEFAULT_FLASH_MODELS)
    assert cfg.effort_render == "low"
    assert cfg.effort_render_lite_resolved == "minimal"


def test_render_lite_effort_inherits_render_effort_when_unset(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_EFFORT_RENDER", "high")
    monkeypatch.delenv("LLM_EFFORT_RENDER_LITE", raising=False)

    cfg = LlmConfig()

    assert cfg.effort_render_lite_resolved == "high"


@pytest.mark.parametrize(
    "bad_value",
    [
        "google/gemini-2.5-pro",
        "google/hydrogen",
        "openai/gpt-4o",
        "google/gemini-3.5-flash-lite:free",
    ],
)
def test_render_lite_models_reject_hydrogen_and_non_byok(monkeypatch, bad_value):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MODELS_RENDER_LITE", bad_value)

    with pytest.raises(ValueError, match="LLM_MODELS_RENDER_LITE"):
        LlmConfig()
