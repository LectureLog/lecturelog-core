import logging

import pytest

from lecturelog.config.model_policy import (
    DEFAULT_FLASH_MODELS,
    DEFAULT_VIDEO_QC_MODELS,
    is_allowed_gemini_model,
)
from lecturelog.config.settings import FramesConfig, LlmConfig


@pytest.fixture(autouse=True)
def _ignore_env_file(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


def test_llm_config_reads_openrouter_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv(
        "LLM_MODELS_SPLIT",
        "google/gemini-3.6-flash,google/gemini-3.5-flash,google/gemini-3.5-flash-lite",
    )
    cfg = LlmConfig()
    assert cfg.openrouter_key == "sk-or-test"
    assert cfg.base_url == "https://openrouter.ai/api/v1"
    assert cfg.split_models == [
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash",
        "google/gemini-3.5-flash-lite",
    ]


def test_llm_config_effort_per_stage_defaults(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    cfg = LlmConfig()
    assert cfg.effort_split == "medium"
    assert cfg.effort_subsplit == "medium"
    assert cfg.effort_render == "medium"


def test_llm_config_max_tokens_default_matches_model_ceiling(monkeypatch):
    """Потолок ответа по умолчанию — предел моделей Gemini, обрезка ответа нам не нужна."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    assert LlmConfig().max_tokens == 65536


def test_llm_config_max_tokens_is_configurable(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MAX_TOKENS", "8192")
    assert LlmConfig().max_tokens == 8192


def test_default_flash_fallback_uses_active_gemini_3_8_flash_while_3_5_remains_allowed(monkeypatch):
    """Резерв Flash по умолчанию — gemini-3.8-flash; 3.5-flash допустима при явном задании."""
    assert DEFAULT_FLASH_MODELS == ("google/gemini-3.6-flash", "google/gemini-3.8-flash")
    assert DEFAULT_VIDEO_QC_MODELS == (
        "google/gemini-3.5-flash-lite",
        "google/gemini-3.6-flash",
        "google/gemini-3.8-flash",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MODELS_SPLIT", "google/gemini-3.5-flash")
    assert LlmConfig().split_models == ["google/gemini-3.5-flash"]


def test_render_default_keeps_control_flash_profile_without_lite(monkeypatch):
    """Контрольный профиль оформления держится на Flash; Lite здесь не включается по умолчанию."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("LLM_MODELS_RENDER", raising=False)

    cfg = LlmConfig()

    assert cfg.render_models == list(DEFAULT_FLASH_MODELS)
    assert all("lite" not in model for model in cfg.render_models)


def test_slide_match_effort_defaults_to_low(monkeypatch):
    """Структурированные вызовы матчера: reasoning мешает соблюдать схему, держим low."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_EFFORT_SUBSPLIT", "medium")
    cfg = LlmConfig()
    assert cfg.effort_slide_match == "low"
    assert cfg.effort_subsplit == "medium"


def test_changing_subsplit_does_not_switch_slide_routes(monkeypatch):
    """Смена маршрута subsplit не должна неявно переключать привязку, каталог или проверку."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MODELS_SUBSPLIT", "google/gemini-3.5-flash-lite")

    cfg = LlmConfig()

    assert cfg.subsplit_models == ["google/gemini-3.5-flash-lite"]
    assert cfg.split_models == list(DEFAULT_FLASH_MODELS)
    assert cfg.render_models == list(DEFAULT_FLASH_MODELS)
    assert cfg.slide_match_models == list(DEFAULT_FLASH_MODELS)
    assert cfg.slide_match_legacy_pass1_models == list(DEFAULT_FLASH_MODELS)
    assert cfg.slide_match_legacy_pass2_models == list(DEFAULT_FLASH_MODELS)
    assert cfg.slide_catalog_models == list(DEFAULT_FLASH_MODELS)
    assert cfg.slide_verify_models == list(DEFAULT_FLASH_MODELS)


def test_legacy_slide_match_env_sets_fallback_for_empty_slide_stages(monkeypatch):
    """Старая переменная LLM_MODELS_SLIDE_MATCH сохраняет совместимость при пустых новых."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MODELS_SLIDE_MATCH", "google/gemini-3.5-flash")

    cfg = LlmConfig()

    assert cfg.slide_match_models == ["google/gemini-3.5-flash"]
    assert cfg.slide_match_legacy_pass1_models == ["google/gemini-3.5-flash"]
    assert cfg.slide_match_legacy_pass2_models == ["google/gemini-3.5-flash"]
    assert cfg.slide_catalog_models == ["google/gemini-3.5-flash"]
    assert cfg.slide_verify_models == ["google/gemini-3.5-flash"]


def test_each_slide_stage_can_be_configured_independently(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MODELS_SPLIT", "google/gemini-3.8-flash")
    monkeypatch.setenv("LLM_MODELS_SUBSPLIT", "google/gemini-3.5-flash-lite")
    monkeypatch.setenv("LLM_MODELS_RENDER", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_SLIDE_MATCH_LEGACY_PASS1", "google/gemini-3.5-flash")
    monkeypatch.setenv("LLM_MODELS_SLIDE_MATCH_LEGACY_PASS2", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_SLIDE_CATALOG", "google/gemini-3.8-flash")
    monkeypatch.setenv("LLM_MODELS_SLIDE_VERIFY", "google/gemini-3.5-flash")

    cfg = LlmConfig()

    assert cfg.split_models == ["google/gemini-3.8-flash"]
    assert cfg.subsplit_models == ["google/gemini-3.5-flash-lite"]
    assert cfg.render_models == ["google/gemini-3.6-flash"]
    assert cfg.slide_match_legacy_pass1_models == ["google/gemini-3.5-flash"]
    assert cfg.slide_match_legacy_pass2_models == ["google/gemini-3.6-flash"]
    assert cfg.slide_catalog_models == ["google/gemini-3.8-flash"]
    assert cfg.slide_verify_models == ["google/gemini-3.5-flash"]


def test_empty_stage_env_inherits_compatible_allowed_profile(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MODELS_SPLIT", "   ")
    monkeypatch.setenv("LLM_MODELS_SUBSPLIT", "")
    monkeypatch.setenv("LLM_MODELS_RENDER", " , ")
    monkeypatch.setenv("LLM_MODELS_SLIDE_MATCH", "")
    monkeypatch.setenv("LLM_MODELS_VIDEO_SLIDES", "")
    monkeypatch.setenv("LLM_MODELS_FRAMES_CLASSIFY", "")

    llm = LlmConfig()
    frames = FramesConfig()

    assert llm.split_models == list(DEFAULT_FLASH_MODELS)
    assert llm.subsplit_models == list(DEFAULT_FLASH_MODELS)
    assert llm.render_models == list(DEFAULT_FLASH_MODELS)
    assert llm.slide_match_models == list(DEFAULT_FLASH_MODELS)
    assert frames.models[0] == "google/gemini-3.5-flash-lite"
    assert frames.classify_models == list(DEFAULT_FLASH_MODELS)


@pytest.mark.parametrize(
    "legacy_value",
    [
        "google/gemini-2.5-pro,google/gemini-3.6-flash",
        "google/gemini-hydrogen,google/gemini-3.6-flash",
        "google/gemma-4-31b-it:free,google/gemini-3.6-flash",
        "openai/gpt-4o,google/gemini-3.6-flash",
        "google/gemini-3.5-flash:free,google/gemini-3.6-flash",
    ],
)
def test_legacy_mixed_config_sanitizes_disallowed_models_with_warning(
    monkeypatch, caplog, legacy_value
):
    """Прежняя настройка с Hydrogen/gemma/сторонними моделями переходит к разрешённым."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MODELS_SPLIT", legacy_value)
    policy_logger = logging.getLogger("lecturelog.config.model_policy")
    monkeypatch.setattr(policy_logger, "disabled", False)

    with caplog.at_level(logging.WARNING, logger="lecturelog.config.model_policy"):
        cfg = LlmConfig()

    assert cfg.split_models == ["google/gemini-3.6-flash"]
    assert "LLM_MODELS_SPLIT" in caplog.text
    assert "исключены неразрешённые модели" in caplog.text


@pytest.mark.parametrize(
    "bad_value",
    [
        "google/gemini-2.5-pro",
        "google/gemini-3.6-pro,google/hydrogen",
        "google/gemma-4-31b-it:free",
        "openai/gpt-4o",
        "google/gemini-3.5-flash:free",
    ],
)
def test_config_fails_fast_when_no_safe_candidate_remains(monkeypatch, bad_value):
    """Отсутствие безопасного кандидата обнаруживается на старте до отправки HTTP."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MODELS_RENDER", bad_value)

    with pytest.raises(ValueError, match="LLM_MODELS_RENDER"):
        LlmConfig()


def test_frames_config_fails_fast_when_only_hydrogen_configured(monkeypatch):
    monkeypatch.setenv("LLM_MODELS_FRAMES_CLASSIFY", "google/gemini-2.5-pro")

    with pytest.raises(ValueError, match="LLM_MODELS_FRAMES_CLASSIFY"):
        FramesConfig()


@pytest.mark.parametrize(
    ("model", "allowed"),
    [
        ("google/gemini-3.6-flash", True),
        ("google/gemini-3.5-flash", True),
        ("google/gemini-3.5-flash-lite", True),
        ("google/gemini-3.8-flash", True),
        ("google/gemini-3-flash-preview", True),
        ("google/gemini-2.5-pro", False),
        ("google/gemini-3.5-pro", False),
        ("google/gemini-hydrogen", False),
        ("google/hydrogen", False),
        ("google/gemma-4-31b-it:free", False),
        ("google/gemma-3-27b-it", False),
        ("google/gemini-3.5-flash:free", False),
        ("openai/gpt-4o", False),
        ("", False),
    ],
)
def test_is_allowed_gemini_model_policy(model, allowed):
    assert is_allowed_gemini_model(model) is allowed
