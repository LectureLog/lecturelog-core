from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import openai
import pytest

from lecturelog.domain.ports import SlideImage
from lecturelog.domain.slides import SlideAsset
from lecturelog.infrastructure.frames.types import FramesTuning
from lecturelog.infrastructure.frames.vlm import qc_frames
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.telemetry import RouterAttemptEvent, llm_operation
from lecturelog.infrastructure.slides.alignment.service import DocumentAlignmentService


class _ListSink:
    def __init__(self) -> None:
        self.events: list[RouterAttemptEvent] = []

    def record(self, event: RouterAttemptEvent) -> None:
        self.events.append(event)


def _make_503() -> openai.InternalServerError:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp = httpx.Response(503, request=req, json={"error": {"message": "UNAVAILABLE"}})
    return openai.InternalServerError("503 UNAVAILABLE", response=resp, body=None)


@pytest.mark.asyncio
async def test_llm_client_cancel_during_backoff_and_clock_advance_sends_zero_more() -> None:
    now = 0.0
    sleep_started = asyncio.Event()
    sleep_gate = asyncio.Event()
    calls = 0

    async def fake_sleep(_seconds: float) -> None:
        sleep_started.set()
        await sleep_gate.wait()

    class FakeCompletions:
        async def create(self, **_kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            raise _make_503()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    sink = _ListSink()
    client = LlmClient(
        FakeClient(),
        ModelCooldown(),
        clock=lambda: now,
        sleep=fake_sleep,
        telemetry=sink,
    )

    task = asyncio.create_task(
        client.call(
            prompt="hi",
            models=["google/gemini-3.6-flash"],
            stage="render",
            work_unit="section:0",
        )
    )
    await sleep_started.wait()
    assert calls == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Продвигаем часы и открываем gate — новых отправок быть не должно.
    now += 1000.0
    sleep_gate.set()
    await asyncio.sleep(0)
    assert calls == 1

    finished = [e for e in sink.events if e.event_type == "operation_finished"]
    assert len(finished) == 1
    assert finished[0].outcome == "cancelled"


@pytest.mark.asyncio
async def test_llm_client_cancel_in_flight_records_indeterminate_attempt() -> None:
    entered = asyncio.Event()

    class HangingCompletions:
        async def create(self, **_kwargs: Any) -> Any:
            entered.set()
            await asyncio.Future()

    class FakeClient:
        chat = type("Chat", (), {"completions": HangingCompletions()})()

    sink = _ListSink()
    client = LlmClient(
        FakeClient(),
        ModelCooldown(),
        telemetry=sink,
    )

    async def run() -> None:
        with llm_operation(stage="render", work_unit="section:0", sink=sink):
            await client.call(prompt="hi", models=["google/gemini-3.6-flash"])

    task = asyncio.create_task(run())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    http_events = [e for e in sink.events if e.event_type == "router_http_attempt"]
    assert len(http_events) == 1
    assert http_events[0].outcome == "cancelled"
    assert http_events[0].indeterminate is True

    finished = [e for e in sink.events if e.event_type == "operation_finished"]
    assert len(finished) == 1
    assert finished[0].outcome == "cancelled"


@pytest.mark.asyncio
async def test_catalog_skips_schema_repair_and_remaining_batches_on_llm_error(
    tmp_path: Path,
) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "document_slide_catalog_v3.md").write_text("catalog", encoding="utf-8")

    # Делаем 10 слайдов — при размере батча по умолчанию (<=6) будет минимум 2 батча.
    assets: list[SlideAsset] = []
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    for i in range(1, 11):
        img = tmp_path / f"slide_{i}.png"
        img.write_bytes(png_bytes)
        assets.append(
            SlideAsset(
                slide_num=i,
                path=img,
                origin="document",
                extracted_text=f"Заголовок {i}\nТекст слайда {i}",
                native_text_quality="good",
            )
        )

    llm = AsyncMock()
    llm.call.side_effect = RuntimeError("Error code: 429 - RESOURCE_EXHAUSTED")

    svc = DocumentAlignmentService(
        llm=llm,
        models=["google/gemini-3.6-flash"],
        prompts_dir=prompts_dir,
    )
    entries, verified = await svc._catalog(assets, on_usage=None)

    # Не должно быть ни schema_repair (2-го вызова на 1-м батче), ни вызовов для 2-го батча.
    assert llm.call.await_count == 1
    assert verified == set()
    assert len(entries) == 10


@pytest.mark.asyncio
async def test_qc_frames_stops_sending_batches_on_llm_error_and_keeps_all_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "frames_qc_v1.md").write_text("qc", encoding="utf-8")

    from lecturelog.infrastructure.frames import vlm as vlm_mod

    monkeypatch.setattr(vlm_mod.cv2, "imread", lambda _p: object())
    monkeypatch.setattr(vlm_mod, "_encode_jpeg", lambda _img: b"\xff\xd8fake")

    items = [SlideImage(path=tmp_path / f"f{i}.png", timestamp=float(i * 10)) for i in range(1, 6)]
    llm = AsyncMock()
    llm.call.side_effect = RuntimeError("Error code: 429 - RESOURCE_EXHAUSTED")

    tuning = FramesTuning(vlm_batch=2)
    out = await qc_frames(
        llm=llm,
        models=["google/gemini-3.5-flash-lite"],
        effort="low",
        items=items,
        srt_text_at=lambda _ts: "реплика",
        tuning=tuning,
        prompts_dir=prompts_dir,
    )

    assert llm.call.await_count == 1
    assert len(out) == 5
    assert [x.timestamp for x in out] == [10.0, 20.0, 30.0, 40.0, 50.0]
