"""HTTP-level tests of Google AI Studio BYOK policy through real AsyncOpenAI + LlmClient."""

from __future__ import annotations

import json
import logging

import httpx
import openai
import pytest

from lecturelog.infrastructure.llm.llm_client import ByokPolicyViolationError, LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown


def _chat_completion_json(
    content: str,
    *,
    model: str = "google/gemini-3.6-flash",
    usage_extra: dict | None = None,
) -> dict:
    usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    if usage_extra:
        usage.update(usage_extra)
    return {
        "id": "gen-test-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
    }


def _make_real_client(handler) -> tuple[openai.AsyncOpenAI, LlmClient]:
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-test-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    return sdk_client, LlmClient(sdk_client, ModelCooldown())


@pytest.mark.asyncio
async def test_http_request_enforces_google_ai_studio_byok_and_no_fallbacks():
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        return httpx.Response(200, json=_chat_completion_json("готово", model=body["model"]))

    sdk_client, llm = _make_real_client(handler)
    try:
        result = await llm.call("привет", models=["google/gemini-3.6-flash"], effort="medium")
    finally:
        await sdk_client.close()

    assert result == "готово"
    assert len(captured_bodies) == 1
    sent = captured_bodies[0]
    assert sent["model"] == "google/gemini-3.6-flash"
    assert sent["provider"] == {"only": ["google-ai-studio"], "allow_fallbacks": False}
    assert sent["reasoning"] == {"effort": "medium", "exclude": True}


@pytest.mark.asyncio
async def test_http_mixed_legacy_list_never_calls_hydrogen_or_non_gemini(monkeypatch, caplog):
    captured_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_models.append(body["model"])
        return httpx.Response(200, json=_chat_completion_json("ok", model=body["model"]))

    policy_logger = logging.getLogger("lecturelog.config.model_policy")
    monkeypatch.setattr(policy_logger, "disabled", False)
    sdk_client, llm = _make_real_client(handler)
    try:
        with caplog.at_level(logging.WARNING, logger="lecturelog.config.model_policy"):
            result = await llm.call(
                "запрос",
                models=[
                    "google/gemini-2.5-pro",
                    "google/gemini-hydrogen",
                    "google/gemma-4-31b-it:free",
                    "openai/gpt-4o",
                    "google/gemini-3.5-flash",
                ],
            )
    finally:
        await sdk_client.close()

    assert result == "ok"
    assert captured_models == ["google/gemini-3.5-flash"]
    assert "исключены неразрешённые модели" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_models",
    [
        [],
        ["google/gemini-2.5-pro"],
        ["google/gemini-hydrogen", "google/gemma-4-31b-it:free"],
        ["openai/gpt-4o", "google/gemini-3.5-flash:free"],
    ],
)
async def test_http_rejects_disallowed_only_models_before_sending_request(bad_models):
    sent_requests = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal sent_requests
        sent_requests += 1
        return httpx.Response(200, json=_chat_completion_json("unexpected"))

    sdk_client, llm = _make_real_client(handler)
    try:
        with pytest.raises(ValueError, match="Google AI Studio BYOK"):
            await llm.call("запрос", models=bad_models)
    finally:
        await sdk_client.close()

    assert sent_requests == 0


@pytest.mark.asyncio
async def test_http_401_openrouter_auth_error_does_not_open_fallback_or_switch_provider():
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            401,
            json={
                "error": {
                    "message": "Invalid OpenRouter API key",
                    "metadata": {"is_byok": False, "provider_name": "OpenRouter"},
                }
            },
        )

    sdk_client, llm = _make_real_client(handler)
    try:
        with pytest.raises(openai.AuthenticationError):
            await llm.call(
                "запрос",
                models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
            )
    finally:
        await sdk_client.close()

    assert len(captured_bodies) == 1
    assert captured_bodies[0]["provider"] == {
        "only": ["google-ai-studio"],
        "allow_fallbacks": False,
    }


@pytest.mark.asyncio
async def test_http_401_byok_auth_error_keeps_strict_google_ai_studio_provider_on_retry():
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        return httpx.Response(
            401,
            json={
                "error": {
                    "message": "BYOK credential rejected",
                    "metadata": {"is_byok": True, "provider_name": "Google AI Studio"},
                }
            },
        )

    sdk_client, llm = _make_real_client(handler)
    try:
        with pytest.raises(RuntimeError, match="401: BYOK-ключ отклонён"):
            await llm.call(
                "запрос",
                models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
                retries=2,
            )
    finally:
        await sdk_client.close()

    assert [b["model"] for b in captured_bodies] == [
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash",
    ]
    for body in captured_bodies:
        assert body["provider"] == {"only": ["google-ai-studio"], "allow_fallbacks": False}


@pytest.mark.asyncio
async def test_http_403_permission_denied_does_not_open_fallback_or_switch_provider():
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            403,
            json={
                "error": {
                    "message": "Google AI Studio BYOK key lacks access to model",
                    "metadata": {"is_byok": True, "provider_name": "Google AI Studio"},
                }
            },
        )

    sdk_client, llm = _make_real_client(handler)
    try:
        with pytest.raises(openai.PermissionDeniedError):
            await llm.call(
                "запрос",
                models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
            )
    finally:
        await sdk_client.close()

    assert len(captured_bodies) == 1
    assert captured_bodies[0]["provider"] == {
        "only": ["google-ai-studio"],
        "allow_fallbacks": False,
    }


@pytest.mark.asyncio
async def test_http_rejects_response_when_usage_is_byok_false_without_retry():
    captured_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_models.append(body["model"])
        return httpx.Response(
            200,
            json=_chat_completion_json(
                "текст из shared capacity",
                model=body["model"],
                usage_extra={"is_byok": False, "cost": 0.0005},
            ),
        )

    sdk_client, llm = _make_real_client(handler)
    try:
        with pytest.raises(ByokPolicyViolationError, match="usage.is_byok=False"):
            await llm.call(
                "запрос",
                models=["google/gemini-3.6-flash", "google/gemini-3.8-flash"],
                retries=3,
            )
    finally:
        await sdk_client.close()

    assert captured_models == ["google/gemini-3.6-flash"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage_extra",
    [
        {"cost": 0.0012},
        {"total_cost": 0.0008},
    ],
)
async def test_http_rejects_response_when_usage_cost_positive_without_is_byok_true(usage_extra):
    captured_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_models.append(body["model"])
        return httpx.Response(
            200,
            json=_chat_completion_json(
                "платный ответ",
                model=body["model"],
                usage_extra=usage_extra,
            ),
        )

    sdk_client, llm = _make_real_client(handler)
    try:
        with pytest.raises(ByokPolicyViolationError, match="без подтверждения is_byok=True"):
            await llm.call(
                "запрос",
                models=["google/gemini-3.6-flash", "google/gemini-3.8-flash"],
                retries=3,
            )
    finally:
        await sdk_client.close()

    assert captured_models == ["google/gemini-3.6-flash"]


@pytest.mark.asyncio
async def test_http_accepts_response_when_usage_confirms_byok_true_and_zero_cost():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=_chat_completion_json(
                "ok-byok",
                model=body["model"],
                usage_extra={"is_byok": True, "cost": 0.0},
            ),
        )

    sdk_client, llm = _make_real_client(handler)
    try:
        result = await llm.call("запрос", models=["google/gemini-3.6-flash"])
    finally:
        await sdk_client.close()

    assert result == "ok-byok"
