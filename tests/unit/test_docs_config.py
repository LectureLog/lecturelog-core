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


def test_env_templates_and_byok_doc_keep_flash_defaults_without_unverified_models():
    from lecturelog.config.model_policy import DEFAULT_VIDEO_QC_MODELS

    core_env = (ROOT / "deploy/env.core.example").read_text(encoding="utf-8")
    for line in core_env.splitlines():
        stripped = line.strip()
        if stripped.startswith("LLM_MODELS_"):
            assert "google/gemini-3.5-flash" not in stripped, stripped
            assert "flash-lite" not in stripped, stripped

    root_env = (ROOT / ".env.example").read_text(encoding="utf-8")
    video_lines = [
        line.strip()
        for line in root_env.splitlines()
        if line.strip().startswith("LLM_MODELS_VIDEO_SLIDES=")
    ]
    assert video_lines
    assert all("flash-lite" not in line for line in video_lines)

    byok_doc = (ROOT / "docs/byok-preflight.md").read_text(encoding="utf-8")
    qc_rows = [line for line in byok_doc.splitlines() if "LLM_MODELS_VIDEO_SLIDES" in line]
    assert qc_rows
    expected_qc = ",".join(DEFAULT_VIDEO_QC_MODELS)
    assert any(expected_qc in row and "flash-lite" not in row for row in qc_rows)
