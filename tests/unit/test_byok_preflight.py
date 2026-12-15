"""Тесты preflight-проверки Google AI Studio BYOK и отключения shared capacity."""

from __future__ import annotations

import json

import httpx
import pytest

from lecturelog.config.model_policy import BYOK_PROVIDER
from lecturelog.config.settings import FramesConfig, LlmConfig
from lecturelog.infrastructure.llm.byok_preflight import (
    OpenRouterKeyStatus,
    PreflightReport,
    run_byok_preflight,
)
from scripts.check_byok import main as check_byok_main


@pytest.fixture(autouse=True)
def _ignore_env_file(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


def _configs(monkeypatch) -> tuple[LlmConfig, FramesConfig]:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret-test-987654")
    monkeypatch.setenv("LLM_MODELS_SPLIT", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_SUBSPLIT", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_RENDER", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_SLIDE_MATCH", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_FRAMES_CLASSIFY", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_VIDEO_SLIDES", "google/gemini-3.5-flash-lite")
    return LlmConfig(), FramesConfig()


def _key_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "data": {
                "label": "sk-or-secret-test-987654",
                "is_free_tier": False,
                "limit": 10.0,
                "limit_remaining": 10.0,
                "include_byok_in_limit": False,
            }
        },
    )


def _endpoints_response(
    *,
    tag: str = "google-ai-studio",
    status: int = 0,
    supported_parameters: list[str] | None = None,
    structured_outputs: bool | None = None,
) -> httpx.Response:
    ep: dict = {
        "name": "Google AI Studio",
        "provider_name": "Google AI Studio",
        "tag": tag,
        "status": status,
        "supported_parameters": (
            ["structured_outputs", "response_format"]
            if supported_parameters is None
            else supported_parameters
        ),
    }
    if structured_outputs is not None:
        ep["structured_outputs"] = structured_outputs
    return httpx.Response(200, json={"data": {"endpoints": [ep]}})


@pytest.mark.asyncio
async def test_preflight_dry_run_validates_config_but_does_not_confirm_live_route(monkeypatch):
    llm_cfg, frames_cfg = _configs(monkeypatch)

    report = await run_byok_preflight(llm_cfg, frames_cfg, dry_run=True)

    assert report.config_ok is True
    assert report.dry_run is True
    assert report.live_probe is False
    assert report.read_only_ok is False
    assert report.route_confirmed is False
    assert report.ready_for_live_run is False
    assert report.key_status is None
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
async def test_preflight_default_read_only_checks_key_and_endpoints_without_chat_completions(
    monkeypatch,
):
    llm_cfg, frames_cfg = _configs(monkeypatch)
    seen_requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, request.url.path))
        if request.url.path.endswith("/key"):
            assert request.headers["Authorization"] == "Bearer sk-or-secret-test-987654"
            return _key_response()
        if request.url.path.endswith("/endpoints"):
            return _endpoints_response()
        raise AssertionError(
            f"Неожиданный запрос в read-only режиме: {request.method} {request.url}"
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await run_byok_preflight(llm_cfg, frames_cfg, http_client=client)

    assert report.mode == "read_only"
    assert report.config_ok is True
    assert report.read_only_ok is True
    assert report.route_confirmed is False
    assert report.ready_for_live_run is False
    assert report.errors == ()
    assert report.key_status == OpenRouterKeyStatus(
        ok=True,
        is_free_tier=False,
        limit=10.0,
        limit_remaining=10.0,
        include_byok_in_limit=False,
    )
    assert seen_requests == [
        ("GET", "/api/v1/key"),
        ("GET", "/api/v1/models/google/gemini-3.6-flash/endpoints"),
        ("GET", "/api/v1/models/google/gemini-3.5-flash-lite/endpoints"),
    ]
    assert "sk-or-secret-test-987654" not in json.dumps(report.to_dict())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint_kwargs", "expected_error_part"),
    [
        ({"tag": "google-vertex", "status": 0}, "google-ai-studio"),
        ({"tag": "google-ai-studio", "status": -2}, "status=-2"),
        (
            {"tag": "google-ai-studio", "status": 0, "supported_parameters": ["temperature"]},
            "structured_outputs",
        ),
    ],
)
async def test_preflight_read_only_rejects_bad_endpoint_and_blocks_live_probe(
    monkeypatch, endpoint_kwargs, expected_error_part
):
    llm_cfg, frames_cfg = _configs(monkeypatch)
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path.endswith("/key"):
            return _key_response()
        if request.url.path.endswith("/endpoints"):
            return _endpoints_response(**endpoint_kwargs)
        raise AssertionError(
            f"/chat/completions не должен вызываться при ошибке endpoints: {request.url}"
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await run_byok_preflight(
            llm_cfg,
            frames_cfg,
            live_probe=True,
            http_client=client,
        )

    assert report.read_only_ok is False
    assert report.route_confirmed is False
    assert report.ready_for_live_run is False
    assert any(expected_error_part in err for err in report.errors)
    assert not any(path.endswith("/chat/completions") for path in seen_paths)


@pytest.mark.asyncio
async def test_preflight_live_probe_confirms_byok_strict_provider_and_zero_cost(monkeypatch):
    llm_cfg, frames_cfg = _configs(monkeypatch)
    seen_completions: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/key"):
            return _key_response()
        if request.url.path.endswith("/endpoints"):
            return _endpoints_response()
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
                        "cost": 0,
                        "total_cost": 0.0,
                    }
                },
            )
        raise AssertionError(f"Неожиданный путь: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await run_byok_preflight(
            llm_cfg,
            frames_cfg,
            live_probe=True,
            http_client=client,
        )

    assert report.mode == "live_probe"
    assert report.config_ok is True
    assert report.read_only_ok is True
    assert report.route_confirmed is True
    assert report.ready_for_live_run is True
    assert report.errors == ()
    assert [b["model"] for b in seen_completions] == [
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash-lite",
    ]
    for body in seen_completions:
        assert body["provider"] == BYOK_PROVIDER


@pytest.mark.asyncio
async def test_preflight_live_probe_fails_when_shared_capacity_used_is_byok_false(monkeypatch):
    """Если OpenRouter ответил не по BYOK (is_byok=false), маршрут не подтверждён."""
    llm_cfg, frames_cfg = _configs(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/key"):
            return _key_response()
        if request.url.path.endswith("/endpoints"):
            return _endpoints_response()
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
        report = await run_byok_preflight(
            llm_cfg,
            frames_cfg,
            live_probe=True,
            http_client=client,
        )

    assert report.route_confirmed is False
    assert report.ready_for_live_run is False
    assert any("Never use shared capacity" in err for err in report.errors)


@pytest.mark.asyncio
async def test_preflight_live_probe_fails_when_generation_reports_nonzero_cost(monkeypatch):
    llm_cfg, frames_cfg = _configs(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/key"):
            return _key_response()
        if request.url.path.endswith("/endpoints"):
            return _endpoints_response()
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={"id": "gen-billed", "choices": [{"message": {"content": "OK"}}]},
            )
        return httpx.Response(
            200,
            json={
                "data": {
                    "id": "gen-billed",
                    "is_byok": True,
                    "provider_name": "Google AI Studio",
                    "total_cost": 0.00042,
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await run_byok_preflight(
            llm_cfg,
            frames_cfg,
            live_probe=True,
            http_client=client,
        )

    assert report.route_confirmed is False
    assert report.ready_for_live_run is False
    assert any("стоимость OpenRouter" in err for err in report.errors)


@pytest.mark.asyncio
async def test_preflight_live_probe_retries_generation_404_and_succeeds_on_200(monkeypatch):
    llm_cfg, frames_cfg = _configs(monkeypatch)
    generation_attempts: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/key"):
            return _key_response()
        if request.url.path.endswith("/endpoints"):
            return _endpoints_response()
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "id": f"gen-{body['model']}",
                    "choices": [{"message": {"content": "OK"}}],
                },
            )
        if request.url.path.endswith("/generation"):
            gen_id = request.url.params["id"]
            generation_attempts[gen_id] = generation_attempts.get(gen_id, 0) + 1
            if generation_attempts[gen_id] == 1:
                return httpx.Response(
                    404,
                    json={"error": {"message": f"Generation {gen_id} not found"}},
                )
            return httpx.Response(
                200,
                json={
                    "data": {
                        "id": gen_id,
                        "is_byok": True,
                        "provider_name": "Google AI Studio",
                        "cost": 0,
                    }
                },
            )
        raise AssertionError(f"Неожиданный путь: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await run_byok_preflight(
            llm_cfg,
            frames_cfg,
            live_probe=True,
            http_client=client,
            generation_retry_delays=(0.0, 0.0),
        )

    assert report.route_confirmed is True
    assert report.ready_for_live_run is True
    assert report.errors == ()
    assert generation_attempts == {
        "gen-google/gemini-3.6-flash": 2,
        "gen-google/gemini-3.5-flash-lite": 2,
    }


@pytest.mark.asyncio
async def test_preflight_live_probe_falls_back_to_completions_body_when_generation_404_persists(
    monkeypatch,
):
    llm_cfg, frames_cfg = _configs(monkeypatch)
    generation_attempts: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/key"):
            return _key_response()
        if request.url.path.endswith("/endpoints"):
            return _endpoints_response()
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "id": f"gen-{body['model']}",
                    "provider": "Google AI Studio",
                    "usage": {"is_byok": True, "cost": 0},
                    "choices": [{"message": {"content": "OK"}}],
                },
            )
        if request.url.path.endswith("/generation"):
            gen_id = request.url.params["id"]
            generation_attempts[gen_id] = generation_attempts.get(gen_id, 0) + 1
            return httpx.Response(
                404,
                json={"error": {"message": f"Generation {gen_id} not found"}},
            )
        raise AssertionError(f"Неожиданный путь: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await run_byok_preflight(
            llm_cfg,
            frames_cfg,
            live_probe=True,
            http_client=client,
            generation_retry_delays=(0.0, 0.0),
        )

    assert report.route_confirmed is True
    assert report.ready_for_live_run is True
    assert report.errors == ()
    assert generation_attempts == {
        "gen-google/gemini-3.6-flash": 3,
        "gen-google/gemini-3.5-flash-lite": 3,
    }
    assert all(
        check.ok
        and check.is_byok is True
        and check.provider_name == "Google AI Studio"
        and check.cost == 0.0
        for check in report.checks
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "completions_extra",
    [
        {"provider": "Google AI Studio", "usage": {"is_byok": False, "cost": 0}},
        {"provider": "Google AI Studio", "usage": {"is_byok": True, "cost": 0.001}},
        {"provider": "Google Vertex", "usage": {"is_byok": True, "cost": 0}},
        {},
    ],
)
async def test_preflight_live_probe_fails_closed_on_generation_404_with_bad_completions_metadata(
    monkeypatch,
    completions_extra,
):
    llm_cfg, frames_cfg = _configs(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/key"):
            return _key_response()
        if request.url.path.endswith("/endpoints"):
            return _endpoints_response()
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "id": "gen-fallback-fail",
                    "choices": [{"message": {"content": "OK"}}],
                    **completions_extra,
                },
            )
        if request.url.path.endswith("/generation"):
            return httpx.Response(404, json={"error": {"message": "Generation not found"}})
        raise AssertionError(f"Неожиданный путь: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await run_byok_preflight(
            llm_cfg,
            frames_cfg,
            live_probe=True,
            http_client=client,
            generation_retry_delays=(),
        )

    assert report.route_confirmed is False
    assert report.ready_for_live_run is False
    assert report.errors


@pytest.mark.asyncio
async def test_preflight_fails_on_401_without_leaking_key(monkeypatch):
    llm_cfg, frames_cfg = _configs(monkeypatch)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid OpenRouter credentials"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await run_byok_preflight(
            llm_cfg,
            frames_cfg,
            live_probe=True,
            http_client=client,
        )

    assert report.read_only_ok is False
    assert report.route_confirmed is False
    assert report.ready_for_live_run is False
    assert any("HTTP 401" in err for err in report.errors)
    assert "sk-or-secret-test-987654" not in json.dumps(report.to_dict())


def test_cli_dry_run_reports_not_ready_for_live_run(monkeypatch, capsys):
    _configs(monkeypatch)

    code = check_byok_main(["--dry-run", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["mode"] == "dry_run"
    assert payload["config_ok"] is True
    assert payload["route_confirmed"] is False
    assert payload["ready_for_live_run"] is False


def test_cli_default_read_only_returns_zero_when_read_only_ok(monkeypatch, capsys):
    _configs(monkeypatch)

    async def fake_preflight(
        llm_cfg,
        frames_cfg,
        *,
        dry_run=False,
        live_probe=False,
        timeout_s=30.0,
    ):
        assert dry_run is False
        assert live_probe is False
        from lecturelog.infrastructure.llm.byok_preflight import (
            ModelPreflightResult,
            collect_stage_models,
        )

        return PreflightReport(
            config_ok=True,
            dry_run=False,
            live_probe=False,
            route_confirmed=False,
            key_status=OpenRouterKeyStatus(ok=True, is_free_tier=False, limit=10.0),
            stage_models=collect_stage_models(llm_cfg, frames_cfg),
            checks=(
                ModelPreflightResult(
                    model="google/gemini-3.6-flash",
                    ok=True,
                    endpoint_ok=True,
                    endpoint_tag="google-ai-studio",
                    endpoint_status=0,
                    structured_outputs=True,
                ),
            ),
            errors=(),
        )

    monkeypatch.setattr("scripts.check_byok.run_byok_preflight", fake_preflight)

    code = check_byok_main(["--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["mode"] == "read_only"
    assert payload["read_only_ok"] is True
    assert payload["route_confirmed"] is False
    assert payload["ready_for_live_run"] is False


def test_cli_fails_when_only_hydrogen_configured_without_leaking_api_key(monkeypatch, capsys):
    _configs(monkeypatch)
    monkeypatch.setenv("LLM_MODELS_RENDER", "google/gemini-2.5-pro")

    code = check_byok_main(["--dry-run", "--json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert code == 1
    assert payload["config_ok"] is False
    assert payload["ready_for_live_run"] is False
    assert "sk-or-secret-test-987654" not in captured.out
    assert "sk-or-secret-test-987654" not in captured.err
    assert "input_value" not in captured.out
