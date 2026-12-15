from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_documented_env_examples_include_frames_classify_config():
    for relative in ("README.md", ".env.example", "deploy/env.core.example"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "LLM_MODELS_FRAMES_CLASSIFY" in text, relative
        assert "LLM_EFFORT_FRAMES_CLASSIFY" in text, relative


def test_documented_env_examples_include_youtube_proxy():
    for relative in ("README.md", ".env.example", "deploy/env.core.example"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "YOUTUBE_PROXY" in text, relative
        assert "socks5h://" in text, relative


def test_documented_env_examples_include_byok_stage_routes_and_preflight():
    for relative in ("README.md", ".env.example"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        for var in (
            "LLM_MODELS_SLIDE_MATCH_LEGACY_PASS1",
            "LLM_MODELS_SLIDE_MATCH_LEGACY_PASS2",
            "LLM_MODELS_SLIDE_CATALOG",
            "LLM_MODELS_SLIDE_VERIFY",
        ):
            assert var in text, (relative, var)
    assert (ROOT / "docs/byok-preflight.md").is_file()
    assert "check_byok.py" in (ROOT / "README.md").read_text(encoding="utf-8")
