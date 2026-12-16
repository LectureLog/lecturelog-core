import base64
import json

import httpx
import openai
import pytest

import lecturelog.infrastructure.llm.llm_client as mod
from lecturelog.application.error_classifier import classify_error
from lecturelog.domain.enums import ErrorCode
from lecturelog.infrastructure.llm.llm_client import (
    _NETWORK_BACKOFF_S as _NETWORK_BACKOFF_S_EXPECTED,
)
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown


async def _no_sleep(_delay):
    """Ретраи 5xx ждут по-настоящему — в тестах пауза не нужна."""


class FakeCompletions:
    def __init__(self, behaviors):
        self._b = list(behaviors)
        self.calls = 0
        self.kwargs_history: list[dict] = []

    async def create(self, **kwargs):
        self.kwargs_history.append(kwargs)
        b = self._b[self.calls]
        self.calls += 1
        if isinstance(b, Exception):
            raise b
        return b


class FakeChat:
    def __init__(self, b):
        self.completions = FakeCompletions(b)


class FakeAsyncOpenAI:
    def __init__(self, b):
        self.chat = FakeChat(b)


def _resp(text, pt=10, ct=5):
    class M:
        content = text

    class C:
        message = M()

    class U:
        prompt_tokens = pt
        completion_tokens = ct
        total_tokens = pt + ct

    class R:
        choices = [C()]
        usage = U()

    return R()


def _truncated_resp(text, *, native_finish=None, choice_error=None):
    """Ответ, оборванный апстримом: контент частичный, usage нулевой.

    Так выглядят RECITATION-фильтр Gemini и 503 provider_overloaded от
    OpenRouter — HTTP-ошибки при этом нет, приходит 200 с обрывком.
    """

    class M:
        content = text

    class C:
        message = M()
        finish_reason = "error"
        native_finish_reason = native_finish
        error = choice_error

    class U:
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

    class R:
        choices = [C()]
        usage = U()

    return R()


def _no_choices_resp(*, choices=None, error=None):
    """Ответ 200 без единого choice: тело содержит только ошибку провайдера.

    Так OpenRouter отвечает, когда провайдер отвалился до начала генерации:
    HTTP-ошибки нет, `choices` приходит пустым или отсутствует вовсе.
    """

    class R:
        pass

    resp = R()
    resp.choices = choices
    resp.error = error
    resp.usage = None
    return resp


def _rate_limit_error(raw_metadata: str) -> openai.RateLimitError:
    body = {
        "error": {
            "message": "rate limited",
            "metadata": {"raw": raw_metadata},
        }
    }
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(429, request=request, json=body)
    return openai.RateLimitError(message="rate limited", response=response, body=body)


def _authentication_error(*, byok: bool, sdk_unwrapped: bool = False) -> openai.AuthenticationError:
    error_body = {
        "message": "authentication failed",
        "metadata": {
            "is_byok": byok,
            "provider_name": "Google AI Studio" if byok else "OpenRouter",
        },
    }
    body = error_body if sdk_unwrapped else {"error": error_body}
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(401, request=request, json=body)
    return openai.AuthenticationError(message="authentication failed", response=response, body=body)


def _upstream_unavailable_error() -> openai.InternalServerError:
    """503 от Google AI Studio: перегрузка провайдера, а не проблема запроса."""
    body = {
        "error": {
            "message": "Provider returned error",
            "code": 503,
            "metadata": {"provider_name": "Google AI Studio", "provider_error_code": "503"},
        }
    }
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(503, request=request, json=body)
    return openai.InternalServerError(
        message="Provider returned error", response=response, body=body
    )


_RPM_RAW = json.dumps(
    {
        "error": {
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": "GenerateContentPerMinutePerProjectPerModel"}],
                },
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "12s",
                },
            ]
        }
    }
)


@pytest.mark.asyncio
async def test_returns_content():
    client = LlmClient(FakeAsyncOpenAI([_resp("привет")]), ModelCooldown())
    out = await client.call("q", models=["google/gemini-3.5-flash"])
    assert out == "привет"


@pytest.mark.asyncio
async def test_usage_callback_reads_openai_fields():
    seen = []
    client = LlmClient(FakeAsyncOpenAI([_resp("x", pt=12, ct=7)]), ModelCooldown())
    await client.call("q", models=["google/gemini-3.6-flash"], on_usage=lambda p: seen.append(p))
    assert seen[0] == {"model": "google/gemini-3.6-flash", "prompt": 12, "output": 7}


@pytest.mark.asyncio
async def test_usage_callback_supports_async():
    seen = []

    async def on_usage(payload):
        seen.append(payload)

    client = LlmClient(FakeAsyncOpenAI([_resp("x", pt=1, ct=2)]), ModelCooldown())
    await client.call("q", models=["google/gemini-3.6-flash"], on_usage=on_usage)
    assert seen[0] == {"model": "google/gemini-3.6-flash", "prompt": 1, "output": 2}


@pytest.mark.asyncio
async def test_forces_byok_provider_and_extra_body():
    fake = FakeAsyncOpenAI([_resp("ok")])
    client = LlmClient(fake, ModelCooldown())
    await client.call("q", models=["google/gemini-3.6-flash"], effort="low")
    kwargs = fake.chat.completions.kwargs_history[0]
    assert kwargs["extra_body"]["provider"] == {
        "only": ["google-ai-studio"],
        "allow_fallbacks": False,
    }
    assert kwargs["extra_body"]["reasoning"] == {"effort": "low", "exclude": True}


@pytest.mark.asyncio
async def test_temperature_is_forwarded_only_when_requested():
    fake = FakeAsyncOpenAI([_resp("ok"), _resp("ok")])
    client = LlmClient(fake, ModelCooldown())

    await client.call("q", models=["google/gemini-3.6-flash"], temperature=0)
    await client.call("q", models=["google/gemini-3.6-flash"])

    assert fake.chat.completions.kwargs_history[0]["temperature"] == 0
    assert "temperature" not in fake.chat.completions.kwargs_history[1]


@pytest.mark.asyncio
async def test_no_reasoning_field_when_effort_none():
    fake = FakeAsyncOpenAI([_resp("ok")])
    client = LlmClient(fake, ModelCooldown())
    await client.call("q", models=["google/gemini-3.6-flash"])
    kwargs = fake.chat.completions.kwargs_history[0]
    assert "reasoning" not in kwargs["extra_body"]


@pytest.mark.asyncio
async def test_images_encoded_as_data_urls():
    fake = FakeAsyncOpenAI([_resp("ok")])
    client = LlmClient(fake, ModelCooldown())
    await client.call("q", models=["google/gemini-3.6-flash"], images=[b"pngbytes"])
    kwargs = fake.chat.completions.kwargs_history[0]
    content = kwargs["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "q"}
    expected_b64 = base64.b64encode(b"pngbytes").decode()
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{expected_b64}"},
    }


@pytest.mark.asyncio
async def test_images_mime_detected_by_magic_bytes_jpeg():
    fake = FakeAsyncOpenAI([_resp("ok")])
    client = LlmClient(fake, ModelCooldown())
    jpeg_bytes = b"\xff\xd8\xff\xe0restofjpeg"
    await client.call("q", models=["google/gemini-3.6-flash"], images=[jpeg_bytes])
    kwargs = fake.chat.completions.kwargs_history[0]
    content = kwargs["messages"][0]["content"]
    expected_b64 = base64.b64encode(jpeg_bytes).decode()
    assert content[1]["image_url"]["url"] == f"data:image/jpeg;base64,{expected_b64}"


@pytest.mark.asyncio
async def test_images_mime_detected_by_magic_bytes_png():
    fake = FakeAsyncOpenAI([_resp("ok")])
    client = LlmClient(fake, ModelCooldown())
    png_bytes = b"\x89PNGrestofpng"
    await client.call("q", models=["google/gemini-3.6-flash"], images=[png_bytes])
    kwargs = fake.chat.completions.kwargs_history[0]
    content = kwargs["messages"][0]["content"]
    expected_b64 = base64.b64encode(png_bytes).decode()
    assert content[1]["image_url"]["url"] == f"data:image/png;base64,{expected_b64}"


@pytest.mark.asyncio
async def test_response_json_sets_response_format():
    fake = FakeAsyncOpenAI([_resp("{}")])
    client = LlmClient(fake, ModelCooldown())
    await client.call("q", models=["google/gemini-3.6-flash"], response_json=True)
    kwargs = fake.chat.completions.kwargs_history[0]
    assert kwargs["response_format"] == {"type": "json_object"}


class SpyModelCooldown(ModelCooldown):
    """ModelCooldown со шпионом на mark_rate_limited.

    Реальная логика (acquire/задержки) не подменяется — записываем только
    аргументы вызова, чтобы проверить (модель, ttl) явно.
    """

    def __init__(self) -> None:
        super().__init__()
        self.marked: list[tuple[str, float]] = []

    async def mark_rate_limited(self, model: str, ttl: float, *, kind: str = "unknown") -> float:
        self.marked.append((model, ttl))
        return await super().mark_rate_limited(model, ttl, kind=kind)


@pytest.mark.asyncio
async def test_rate_limit_retries_other_model_and_marks_cooldown():
    cooldown = SpyModelCooldown()
    fake = FakeAsyncOpenAI([_rate_limit_error(_RPM_RAW), _resp("second model ok")])
    client = LlmClient(fake, cooldown)
    out = await client.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])
    assert out == "second model ok"
    assert fake.chat.completions.calls == 2

    history = fake.chat.completions.kwargs_history
    # ретрай ушёл на другую модель, а не повторно на m1
    assert history[0]["model"] == "google/gemini-3.6-flash"
    assert history[1]["model"] == "google/gemini-3.5-flash"

    # BYOK provider форсируется в обоих вызовах (и первом, и ретрае)
    expected_provider = {"only": ["google-ai-studio"], "allow_fallbacks": False}
    assert history[0]["extra_body"]["provider"] == expected_provider
    assert history[1]["extra_body"]["provider"] == expected_provider

    # mark_rate_limited вызван ровно один раз, для m1, с ttl из retryDelay="12s"
    assert cooldown.marked == [("google/gemini-3.6-flash", 12.0)]

    # первая модель должна остывать
    picked = await cooldown.acquire(["google/gemini-3.6-flash", "google/gemini-3.5-flash"])
    assert picked == "google/gemini-3.5-flash"


@pytest.mark.asyncio
async def test_raises_after_retries_exhausted_with_429_marker():
    clock = FakeClock()
    cooldown = ModelCooldown(time_func=clock, sleep_func=clock.sleep)
    fake = FakeAsyncOpenAI([_rate_limit_error(_RPM_RAW) for _ in range(3)])
    client = LlmClient(fake, cooldown, clock=clock, sleep=clock.sleep)
    with pytest.raises(RuntimeError) as exc_info:
        await client.call("q", models=["google/gemini-3.6-flash"], retries=3)
    message = str(exc_info.value)
    assert "429" in message or "RESOURCE_EXHAUSTED" in message
    assert clock.slept == [12.0, 12.0]


@pytest.mark.asyncio
async def test_non_rate_limit_error_propagates():
    client = LlmClient(FakeAsyncOpenAI([ValueError("boom")]), ModelCooldown())
    with pytest.raises(ValueError):
        await client.call("q", models=["google/gemini-3.6-flash"])


@pytest.mark.asyncio
async def test_google_byok_auth_error_falls_back_to_next_model(monkeypatch):
    import lecturelog.infrastructure.llm.llm_client as mod

    monkeypatch.setattr(mod, "_BYOK_AUTH_COOLDOWN_S", 60.0)
    cooldown = SpyModelCooldown()
    fake = FakeAsyncOpenAI([_authentication_error(byok=True), _resp("fallback ok")])
    client = LlmClient(fake, cooldown)

    assert (
        await client.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])
        == "fallback ok"
    )
    assert [item["model"] for item in fake.chat.completions.kwargs_history] == [
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash",
    ]
    assert cooldown.marked == [("google/gemini-3.6-flash", 60.0)]


@pytest.mark.asyncio
async def test_google_byok_auth_error_with_sdk_unwrapped_body_falls_back(monkeypatch):
    import lecturelog.infrastructure.llm.llm_client as mod

    monkeypatch.setattr(mod, "_BYOK_AUTH_COOLDOWN_S", 60.0)
    fake = FakeAsyncOpenAI(
        [_authentication_error(byok=True, sdk_unwrapped=True), _resp("fallback ok")]
    )
    client = LlmClient(fake, ModelCooldown())

    assert (
        await client.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])
        == "fallback ok"
    )


@pytest.mark.asyncio
async def test_byok_auth_errors_exhausted_do_not_claim_rate_limit():
    """Причина в тексте обёртки — по ней классифицируется error_code задачи.

    Раньше причина по умолчанию была «429/RESOURCE_EXHAUSTED», и мёртвый ключ
    превращался у клиента в rate_limit.
    """
    fake = FakeAsyncOpenAI([_authentication_error(byok=True) for _ in range(3)])
    client = LlmClient(fake, ModelCooldown())

    with pytest.raises(RuntimeError) as exc_info:
        await client.call("q", models=["google/gemini-3.6-flash"], retries=3)

    message = str(exc_info.value)
    assert "429" not in message
    assert "RESOURCE_EXHAUSTED" not in message
    assert classify_error(exc_info.value) is not ErrorCode.RATE_LIMIT


@pytest.mark.asyncio
async def test_last_reason_follows_last_error(monkeypatch):
    """Причина в тексте — от последней ошибки, а не от первой нестандартной."""
    monkeypatch.setattr(mod.asyncio, "sleep", _no_sleep)
    fake = FakeAsyncOpenAI([_upstream_unavailable_error(), _rate_limit_error(_RPM_RAW)])
    client = LlmClient(fake, ModelCooldown())

    with pytest.raises(RuntimeError) as exc_info:
        await client.call(
            "q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"], retries=2
        )

    assert "(429/RESOURCE_EXHAUSTED)" in str(exc_info.value)


@pytest.mark.asyncio
async def test_openrouter_auth_error_does_not_fallback():
    client = LlmClient(
        FakeAsyncOpenAI([_authentication_error(byok=False)]),
        ModelCooldown(),
    )

    with pytest.raises(openai.AuthenticationError):
        await client.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])


def _timeout_error() -> openai.APITimeoutError:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return openai.APITimeoutError(request=request)


@pytest.mark.asyncio
async def test_network_timeout_retried_without_cooldown(monkeypatch):
    # Разовый сетевой флап: повтор проходит, cooldown модели не выставляется
    import lecturelog.infrastructure.llm.llm_client as mod

    monkeypatch.setattr(mod, "_NETWORK_BACKOFF_S", 0.0)
    cooldown = ModelCooldown()
    fake = FakeAsyncOpenAI([_timeout_error(), _resp("ок")])
    client = LlmClient(fake, cooldown)
    out = await client.call("q", models=["google/gemini-3.6-flash"])
    assert out == "ок"
    assert fake.chat.completions.calls == 2


@pytest.mark.asyncio
async def test_network_errors_exhaust_retries(monkeypatch):
    import lecturelog.infrastructure.llm.llm_client as mod

    monkeypatch.setattr(mod, "_NETWORK_BACKOFF_S", 0.0)
    fake = FakeAsyncOpenAI([_timeout_error() for _ in range(3)])
    client = LlmClient(fake, ModelCooldown())
    with pytest.raises(RuntimeError):
        await client.call("q", models=["google/gemini-3.6-flash"], retries=3)


@pytest.mark.asyncio
async def test_max_tokens_override_is_forwarded():
    """Отдельный вызов может опустить потолок ниже общего, не трогая остальные стадии."""
    fake = FakeAsyncOpenAI([_resp("ok"), _resp("ok")])
    client = LlmClient(fake, ModelCooldown())

    await client.call("q", models=["google/gemini-3.6-flash"], max_tokens=16384)
    await client.call("q", models=["google/gemini-3.6-flash"])

    assert fake.chat.completions.kwargs_history[0]["max_tokens"] == 16384
    assert fake.chat.completions.kwargs_history[1]["max_tokens"] == 65536


@pytest.mark.asyncio
async def test_client_default_max_tokens_comes_from_configuration():
    """Потолок ответа задаётся настройкой, а не зашит в клиенте."""
    fake = FakeAsyncOpenAI([_resp("ok")])
    client = LlmClient(fake, ModelCooldown(), max_tokens=8192)

    await client.call("q", models=["google/gemini-3.6-flash"])

    assert fake.chat.completions.kwargs_history[0]["max_tokens"] == 8192


@pytest.mark.asyncio
async def test_response_schema_is_sent_in_strict_mode():
    """json_object гарантирует лишь валидный JSON; схему провайдер соблюдает только в strict."""
    fake = FakeAsyncOpenAI([_resp("{}")])
    client = LlmClient(fake, ModelCooldown())
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}

    await client.call(
        "q",
        models=["google/gemini-3.6-flash"],
        response_schema=schema,
        response_schema_name="catalog",
    )

    sent = fake.chat.completions.kwargs_history[0]["response_format"]
    assert sent["type"] == "json_schema"
    assert sent["json_schema"]["name"] == "catalog"
    assert sent["json_schema"]["strict"] is True
    assert sent["json_schema"]["schema"] == schema


@pytest.mark.asyncio
async def test_recitation_truncation_retries_on_other_model():
    """RECITATION — проблема конкретного входа: этот вызов пробует резерв, не закрывая маршрут."""
    cooldown = SpyModelCooldown()
    fake = FakeAsyncOpenAI(
        [
            _truncated_resp('{"slides":[{"slide_num":13,"title":"Кома', native_finish="RECITATION"),
            _resp("полный ответ"),
        ]
    )
    client = LlmClient(fake, cooldown)

    out = await client.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])

    assert out == "полный ответ"
    history = fake.chat.completions.kwargs_history
    assert [item["model"] for item in history] == [
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash",
    ]
    # Здоровый маршрут не закрыт для других лекций.
    assert cooldown.marked == []
    assert (
        await cooldown.acquire(["google/gemini-3.6-flash", "google/gemini-3.5-flash"])
        == "google/gemini-3.6-flash"
    )


@pytest.mark.asyncio
async def test_provider_overloaded_truncation_is_retried():
    """503 в SSE-потоке приходит как 200 с обрывком — это транзиентная ошибка, не ответ."""
    fake = FakeAsyncOpenAI(
        [
            _truncated_resp(
                '{"slides":[{"slide_num":1,"title":"Разр',
                choice_error={
                    "code": 503,
                    "message": "JSON error injected into SSE stream",
                    "metadata": {"error_type": "provider_overloaded"},
                },
            ),
            _resp("полный ответ"),
        ]
    )
    client = LlmClient(fake, SpyModelCooldown())

    out = await client.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])

    assert out == "полный ответ"
    assert fake.chat.completions.calls == 2


@pytest.mark.asyncio
async def test_response_without_choices_overload_retries_same_model_like_http_503(monkeypatch):
    """HTTP 200 с error payload 503/provider_overloaded ведёт себя как HTTP 503:
    внутри текущей операции переключает на другого кандидата с backoff, не закрывая primary."""
    slept: list[float] = []

    async def fake_sleep(delay):
        slept.append(delay)

    monkeypatch.setattr(mod.asyncio, "sleep", fake_sleep)
    cooldown = SpyModelCooldown()
    fake = FakeAsyncOpenAI(
        [
            _no_choices_resp(
                error={
                    "code": 503,
                    "message": "JSON error injected into SSE stream",
                    "metadata": {"error_type": "provider_overloaded"},
                }
            ),
            _resp("полный ответ"),
        ]
    )
    client = LlmClient(fake, cooldown, jitter=lambda: 0.5)

    out = await client.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])

    assert out == "полный ответ"
    assert [item["model"] for item in fake.chat.completions.kwargs_history] == [
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash",
    ]
    assert cooldown.marked == []
    assert (
        await cooldown.acquire(["google/gemini-3.6-flash", "google/gemini-3.5-flash"])
        == "google/gemini-3.6-flash"
    )
    assert slept == [_NETWORK_BACKOFF_S_EXPECTED]


@pytest.mark.asyncio
async def test_empty_choices_list_falls_back_to_next_model():
    """Пустой список choices — та же ситуация, что и полное отсутствие поля."""
    fake = FakeAsyncOpenAI([_no_choices_resp(choices=[]), _resp("полный ответ")])
    client = LlmClient(fake, SpyModelCooldown())

    out = await client.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])

    assert out == "полный ответ"
    assert fake.chat.completions.calls == 2


@pytest.mark.asyncio
async def test_response_without_choices_exhausts_retries_with_clear_message():
    """Когда повторы не помогли, наверх идёт понятная ошибка, а не TypeError."""
    clock = FakeClock()
    fake = FakeAsyncOpenAI([_no_choices_resp(error={"code": 503}) for _ in range(3)])
    client = LlmClient(
        fake,
        ModelCooldown(time_func=clock, sleep_func=clock.sleep),
        clock=clock,
        sleep=clock.sleep,
    )

    with pytest.raises(RuntimeError) as exc_info:
        await client.call("q", models=["google/gemini-3.6-flash"], retries=3)

    assert "503" in str(exc_info.value) or "без choices" in str(exc_info.value)


@pytest.mark.asyncio
async def test_truncated_response_never_returned_to_caller():
    """Обрывок не должен утекать наверх как валидный ответ: там его ждёт парсер схемы."""
    clock = FakeClock()
    fake = FakeAsyncOpenAI(
        [
            _truncated_resp('{"slides":[{"slide_num":13', native_finish="RECITATION")
            for _ in range(3)
        ]
    )
    client = LlmClient(
        fake,
        ModelCooldown(time_func=clock, sleep_func=clock.sleep),
        clock=clock,
        sleep=clock.sleep,
    )

    with pytest.raises(RuntimeError) as exc_info:
        await client.call("q", models=["google/gemini-3.6-flash"], retries=3)

    assert "RECITATION" in str(exc_info.value)


@pytest.mark.asyncio
async def test_usage_not_emitted_for_truncated_response():
    """Нулевой usage оборванного ответа не должен попадать в статистику задачи."""
    seen = []
    fake = FakeAsyncOpenAI([_truncated_resp("обрывок", native_finish="RECITATION"), _resp("ok")])
    client = LlmClient(fake, SpyModelCooldown())

    await client.call(
        "q",
        models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
        on_usage=lambda p: seen.append(p),
    )

    assert [item["model"] for item in seen] == ["google/gemini-3.5-flash"]


@pytest.mark.asyncio
async def test_single_503_retries_same_model_without_switching_other_sections(monkeypatch):
    """Одиночный 503 переключает текущую операцию на другого кандидата с backoff+jitter,
    но не закрывает основную модель глобально для остальных разделов."""
    slept: list[float] = []

    async def fake_sleep(delay):
        slept.append(delay)

    monkeypatch.setattr(mod.asyncio, "sleep", fake_sleep)
    cooldown = ModelCooldown(overload_threshold=3, overload_cooldown_s=60.0)
    fake = FakeAsyncOpenAI([_upstream_unavailable_error(), _resp("резерв ответил")])
    client = LlmClient(fake, cooldown, jitter=lambda: 0.5)

    out = await client.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])

    assert out == "резерв ответил"
    history = fake.chat.completions.kwargs_history
    assert [item["model"] for item in history] == [
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash",
    ]
    assert slept == [_NETWORK_BACKOFF_S_EXPECTED]
    # Остальные разделы остаются на основной модели, а не уходят на резерв.
    assert (
        await cooldown.acquire(["google/gemini-3.6-flash", "google/gemini-3.5-flash"])
        == "google/gemini-3.6-flash"
    )


@pytest.mark.asyncio
async def test_series_of_503_opens_circuit_and_allows_single_recovery_probe(monkeypatch):
    """После серии 503 открывается circuit; после cooldown допускается ровно одна проба."""
    clock = FakeClock()
    monkeypatch.setattr(mod.asyncio, "sleep", clock.sleep)
    cooldown = ModelCooldown(time_func=clock, overload_threshold=2, overload_cooldown_s=60.0)
    fake = FakeAsyncOpenAI(
        [
            _upstream_unavailable_error(),
            _upstream_unavailable_error(),
            _upstream_unavailable_error(),
            _resp("резерв ответил"),
        ]
    )
    client = LlmClient(fake, cooldown, clock=clock, sleep=clock.sleep, jitter=lambda: 0.5)

    # В первой операции 3.6 -> 3.5 -> 3.6: вторая ошибка на 3.6 открывает circuit на 60с.
    with pytest.raises(RuntimeError):
        await client.call(
            "q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"], retries=3
        )
    # Следующая операция сразу идёт на резерв, минуя открытый circuit primary.
    out = await client.call(
        "q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"], retries=3
    )
    assert out == "резерв ответил"
    assert [item["model"] for item in fake.chat.completions.kwargs_history] == [
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash",
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash",
    ]

    # После истечения cooldown одновременно допускается ровно одна проба на primary.
    clock.now += 60.0
    m1, probe1 = await cooldown.acquire_with_probe(
        ["google/gemini-3.6-flash", "google/gemini-3.5-flash"]
    )
    m2, probe2 = await cooldown.acquire_with_probe(
        ["google/gemini-3.6-flash", "google/gemini-3.5-flash"]
    )
    assert (m1, probe1) == ("google/gemini-3.6-flash", True)
    assert (m2, probe2) == ("google/gemini-3.5-flash", False)
    await cooldown.record_success("google/gemini-3.6-flash")


class FakeClock:
    """Часы, которые двигает только подменённый asyncio.sleep."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.slept.append(delay)
        self.now += delay


@pytest.mark.asyncio
async def test_provider_unavailable_waits_for_soonest_model_within_budget(monkeypatch):
    """Когда остывают все модели, ждём ближайшую в пределах единого бюджета и срока."""
    clock = FakeClock()
    monkeypatch.setattr(mod.asyncio, "sleep", clock.sleep)
    monkeypatch.setattr(mod, "_UPSTREAM_ERROR_COOLDOWN_S", 60.0)
    cooldown = ModelCooldown(time_func=clock, overload_threshold=1, overload_cooldown_s=60.0)
    fake = FakeAsyncOpenAI([_upstream_unavailable_error() for _ in range(3)] + [_resp("ok")])
    client = LlmClient(fake, cooldown, clock=clock, sleep=clock.sleep, jitter=lambda: 0.5)

    assert (
        await client.call(
            "q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"], retries=4
        )
        == "ok"
    )

    assert [item["model"] for item in fake.chat.completions.kwargs_history] == [
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash",
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash",
    ]
    assert clock.slept == [_NETWORK_BACKOFF_S_EXPECTED, 58.0, 2.0]


@pytest.mark.asyncio
async def test_provider_unavailable_longer_than_budget_fails_with_models(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(mod.asyncio, "sleep", clock.sleep)
    cooldown = ModelCooldown(time_func=clock, overload_threshold=2, overload_cooldown_s=60.0)
    fake = FakeAsyncOpenAI([_upstream_unavailable_error() for _ in range(100)])
    client = LlmClient(
        fake,
        cooldown,
        clock=clock,
        sleep=clock.sleep,
        upstream_budget_s=200.0,
        jitter=lambda: 0.5,
    )

    with pytest.raises(RuntimeError) as exc_info:
        await client.call(
            "q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"], retries=10
        )

    message = str(exc_info.value)
    assert "503" in message
    assert "google/gemini-3.6-flash" in message and "google/gemini-3.5-flash" in message
    assert classify_error(exc_info.value) is ErrorCode.RATE_LIMIT
    assert clock.now <= 200.0
    assert fake.chat.completions.calls <= 10


@pytest.mark.asyncio
async def test_provider_unavailable_respects_attempt_budget_without_bypass(monkeypatch):
    """503 не обходит единый бюджет попыток: 3 для обязательной, 2 для опциональной."""
    clock = FakeClock()
    monkeypatch.setattr(mod.asyncio, "sleep", clock.sleep)
    fake_req = FakeAsyncOpenAI([_upstream_unavailable_error() for _ in range(10)])
    client_req = LlmClient(
        fake_req, ModelCooldown(time_func=clock), clock=clock, sleep=clock.sleep, jitter=lambda: 0.5
    )

    with pytest.raises(RuntimeError):
        await client_req.call(
            "q",
            models=[
                "google/gemini-3.6-flash",
                "google/gemini-3.5-flash",
                "google/gemini-3.8-flash",
            ],
        )
    assert fake_req.chat.completions.calls == 3

    fake_opt = FakeAsyncOpenAI([_upstream_unavailable_error() for _ in range(10)])
    client_opt = LlmClient(
        fake_opt, ModelCooldown(time_func=clock), clock=clock, sleep=clock.sleep, jitter=lambda: 0.5
    )

    with pytest.raises(RuntimeError):
        await client_opt.call(
            "q",
            models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"],
            optional=True,
        )
    assert fake_opt.chat.completions.calls == 2


@pytest.mark.asyncio
async def test_provider_unavailable_backs_off_with_escalation_and_jitter(monkeypatch):
    """Пауза при 503 нарастает и включает случайный разброс (jitter)."""
    slept: list[float] = []

    async def fake_sleep(delay):
        slept.append(delay)

    jitter_values = iter([0.0, 1.0])
    fake = FakeAsyncOpenAI(
        [_upstream_unavailable_error(), _upstream_unavailable_error(), _resp("ok")]
    )
    client = LlmClient(
        fake,
        ModelCooldown(overload_threshold=3),
        sleep=fake_sleep,
        jitter=lambda: next(jitter_values),
    )

    assert (
        await client.call(
            "q",
            models=[
                "google/gemini-3.6-flash",
                "google/gemini-3.5-flash",
                "google/gemini-3.5-flash-lite",
            ],
        )
        == "ok"
    )
    # 1-й повтор: base=2.0, jitter=0.0 -> 0.75 * 2.0 = 1.5
    # 2-й повтор: base=4.0, jitter=1.0 -> 1.25 * 4.0 = 5.0
    assert slept == [1.5, 5.0]
    assert slept[1] > slept[0]


@pytest.mark.asyncio
async def test_http_200_choice_overload_handled_identically_to_http_503():
    """Перегрузка в теле HTTP 200 (choice.error 503) переключает на другого кандидата
    с backoff+jitter, не закрывая primary глобально."""
    slept: list[float] = []

    async def fake_sleep(delay):
        slept.append(delay)

    cooldown = ModelCooldown(overload_threshold=3, overload_cooldown_s=60.0)
    fake = FakeAsyncOpenAI(
        [
            _truncated_resp(
                "partial",
                choice_error={
                    "code": 503,
                    "message": "This model is currently experiencing high demand.",
                    "metadata": {"error_type": "provider_overloaded"},
                },
            ),
            _resp("ok"),
        ]
    )
    client = LlmClient(fake, cooldown, sleep=fake_sleep, jitter=lambda: 0.5)

    out = await client.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])
    assert out == "ok"
    assert [item["model"] for item in fake.chat.completions.kwargs_history] == [
        "google/gemini-3.6-flash",
        "google/gemini-3.5-flash",
    ]
    assert (
        await cooldown.acquire(["google/gemini-3.6-flash", "google/gemini-3.5-flash"])
        == "google/gemini-3.6-flash"
    )
    assert slept == [_NETWORK_BACKOFF_S_EXPECTED]


@pytest.mark.asyncio
async def test_http200_body_429_rpd_all_models_raises_deferrable_quota_blocked() -> None:
    from types import SimpleNamespace

    from lecturelog.domain.exceptions import LlmCallError

    rpd_raw = json.dumps(
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                                "quotaMetric": (
                                    "generativelanguage.googleapis.com/"
                                    "generate_content_free_tier_requests"
                                ),
                                "quotaValue": "20",
                            }
                        ],
                    }
                ],
            }
        }
    )
    err_payload = {
        "code": 429,
        "message": "Provider returned error",
        "metadata": {"provider_name": "Google AI Studio", "is_byok": True, "raw": rpd_raw},
    }
    resp_no_choices = SimpleNamespace(choices=[], error=err_payload, usage=None)
    resp_choice_err = _truncated_resp("partial", choice_error=err_payload)

    cooldown = ModelCooldown()
    fake = FakeAsyncOpenAI([resp_no_choices, resp_choice_err])
    client = LlmClient(fake, cooldown, max_attempts_required=2)

    with pytest.raises(LlmCallError) as exc_info:
        await client.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])

    err = exc_info.value
    assert err.outcome == "quota_blocked"
    assert err.quota_kind == "rpd"
    assert err.rpd_deferrable is True
    assert err.attempts_used == 2
    for m in ("google/gemini-3.6-flash", "google/gemini-3.5-flash"):
        blk = await cooldown.next_available([m])
        assert blk is not None and blk.kind == "rpd"


@pytest.mark.asyncio
async def test_http200_body_401_non_byok_fails_fast_and_byok_fails_over() -> None:
    from types import SimpleNamespace

    from lecturelog.domain.exceptions import LlmCallError

    cooldown = ModelCooldown()
    non_byok_resp = SimpleNamespace(
        choices=[],
        error={"code": 401, "message": "Invalid API key"},
        usage=None,
    )
    fake1 = FakeAsyncOpenAI([non_byok_resp, _resp("should-not-run")])
    client1 = LlmClient(fake1, cooldown, max_attempts_required=3)

    with pytest.raises(LlmCallError) as exc_info:
        await client1.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])
    assert exc_info.value.outcome == "auth_error"
    assert exc_info.value.attempts_used == 1
    assert len(fake1.chat.completions.kwargs_history) == 1

    byok_resp = SimpleNamespace(
        choices=[],
        error={
            "code": 401,
            "message": "API key not valid",
            "metadata": {"provider_name": "Google AI Studio", "is_byok": True},
        },
        usage=None,
    )
    fake2 = FakeAsyncOpenAI([byok_resp, _resp("fallback-ok")])
    client2 = LlmClient(fake2, cooldown, max_attempts_required=3)
    out = await client2.call("q", models=["google/gemini-3.6-flash", "google/gemini-3.5-flash"])
    assert out == "fallback-ok"
    blk = await cooldown.next_available(["google/gemini-3.6-flash"])
    assert blk is not None and blk.kind == "byok_auth"


@pytest.mark.asyncio
async def test_http200_malformed_choices_type_and_json_decode_error_failover() -> None:
    from types import SimpleNamespace

    cooldown = ModelCooldown()
    fake = FakeAsyncOpenAI(
        [
            SimpleNamespace(choices="oops", error=None, usage=None),
            json.JSONDecodeError("Expecting value", "", 0),
            _resp("recovered"),
        ]
    )
    client = LlmClient(fake, cooldown, max_attempts_required=3)
    out = await client.call(
        "q",
        models=[
            "google/gemini-3.6-flash",
            "google/gemini-3.5-flash",
            "google/gemini-3.5-flash-lite",
        ],
    )
    assert out == "recovered"
    assert len(fake.chat.completions.kwargs_history) == 3
    blk_json = await cooldown.next_available(["google/gemini-3.5-flash"])
    assert blk_json is not None and blk_json.kind == "invalid_json"


@pytest.mark.asyncio
async def test_call_stop_on_outcomes_aborts_retry_loop_immediately() -> None:
    from types import SimpleNamespace

    from lecturelog.domain.exceptions import LlmCallError

    length_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="truncated"),
                finish_reason="length",
                native_finish_reason="MAX_TOKENS",
                error=None,
            )
        ],
        error=None,
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, is_byok=True),
        model="google/gemini-3.6-flash",
    )
    fake = FakeAsyncOpenAI([length_resp, _resp("should-not-run")])
    client = LlmClient(fake, ModelCooldown(), max_attempts_required=3)

    with pytest.raises(LlmCallError) as exc_info:
        await client.call(
            "q",
            models=["google/gemini-3.6-flash", "google/gemini-3.8-flash"],
            stop_on_outcomes=("length_limit", "truncated_response", "recitation", "empty_content"),
        )
    assert exc_info.value.outcome == "length_limit"
    assert exc_info.value.attempts_used == 1
    assert len(fake.chat.completions.kwargs_history) == 1
