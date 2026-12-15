"""Тесты preflight-проверки Google AI Studio BYOK и отключения shared capacity."""

from __future__ import annotations

import json

import httpx
import pytest

from lecturelog.config.settings import FramesConfig, LlmConfig
from lecturelog.infrastructure.llm.byok_preflight import run_byok_preflight
from scripts.check_byok import main as check_byok_main


@pytest.fixture(autouse=True)
def _ignore_env_file(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


def _configs(monkeypatch) -> tuple[LlmConfig, FramesConfig]:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret-test")
    monkeypatch.setenv("LLM_MODELS_SPLIT", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_SUBSPLIT", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_RENDER", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_SLIDE_MATCH", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_FRAMES_CLASSIFY", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_VIDEO_SLIDES", "google/gemini-3.5-flash-lite")
    return LlmConfig(), FramesConfig()


@pytest.mark.asyncio
async def test_preflight_dry_run_validates_config_but_does_not_confirm_live_route(monkeypatch):
    llm_cfg, frames_cfg = _configs(monkeypatch)

    report = await run_byok_preflight(llm_cfg, frames_cfg, dry_run=True)

    assert report.config_ok is True
    assert report.dry_run is True
    assert report.route_confirmed is False
    assert report.ready_for_live_run is False
    assert set(report.stage_models) == {
        "split",
        "subsplit",
        "render",
        "slide_match_legacy_pass1",
        "slide_match_legacy_pass2",
        "slide_catalog",
        "slide_verify",
        "frames_classify",
        "frames_qc",
    }


@pytest.mark.asyncio
async def test_preflight_live_confirms_byok_and_strict_provider(monkeypatch):
    llm_cfg, frames_cfg = _configs(monkeypatch)
    seen_completions: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            seen_completions.append(body)
            return httpx.Response(
                200,
                json={
                    "id": f"gen-{body['model']}",
                    "choices": [{"message": {"content": "OK"}}],
                },
            )
        if request.url.path.endswith("/generation"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "id": request.url.params["id"],
                        "is_byok": True,
                        "provider_name": "Google AI Studio",
                    }
                },
            )
        raise AssertionError(f"Неожиданный путь: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await run_byok_preflight(llm_cfg, frames_cfg, dry_run=False, http_client=client)

    assert report.config_ok is True
    assert report.route_confirmed is True
    assert report.ready_for_live_run is True
    assert report.errors == ()
    assert [b["model"] for b in seen_completions] == [
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash-lite",
    ]
    for body in seen_completions:
        assert body["provider"] == {"only": ["google-ai-studio"], "allow_fallbacks": False}


@pytest.mark.asyncio
async def test_preflight_fails_when_shared_capacity_used_is_byok_false(monkeypatch):
    """Если OpenRouter ответил не по BYOK (is_byok=false), маршрут не подтверждён."""
    llm_cfg, frames_cfg = _configs(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={"id": "gen-shared", "choices": [{"message": {"content": "OK"}}]},
            )
        return httpx.Response(
            200,
            json={
                "data": {
                    "id": "gen-shared",
                    "is_byok": False,
                    "provider_name": "Google AI Studio",
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await run_byok_preflight(llm_cfg, frames_cfg, dry_run=False, http_client=client)

    assert report.route_confirmed is False
    assert report.ready_for_live_run is False
    assert any("shared capacity" in err for err in report.errors)


@pytest.mark.asyncio
async def test_preflight_fails_on_401_without_leaking_key(monkeypatch):
    llm_cfg, frames_cfg = _configs(monkeypatch)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid BYOK credentials"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await run_byok_preflight(llm_cfg, frames_cfg, dry_run=False, http_client=client)

    assert report.route_confirmed is False
    assert report.ready_for_live_run is False
    assert any("HTTP 401" in err for err in report.errors)
    assert "sk-or-secret-test" not in json.dumps(report.to_dict())


def test_cli_dry_run_reports_not_ready_for_live_run(monkeypatch, capsys):
    _configs(monkeypatch)

    code = check_byok_main(["--dry-run", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["config_ok"] is True
    assert payload["route_confirmed"] is False
    assert payload["ready_for_live_run"] is False


def test_cli_fails_when_only_hydrogen_configured(monkeypatch, capsys):
    _configs(monkeypatch)
    monkeypatch.setenv("LLM_MODELS_RENDER", "google/gemini-2.5-pro")

    code = check_byok_main(["--dry-run", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 1
    assert payload["config_ok"] is False
    assert payload["ready_for_live_run"] is False
