from __future__ import annotations

import asyncio
import gc
import json
from pathlib import Path
from typing import Any

import pytest

from lecturelog.domain.slides import SlideAsset, StructurizeContext
from lecturelog.infrastructure.llm.telemetry import current_operation
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer


@pytest.fixture
def prompts_dir(tmp_path: Path) -> Path:
    d = tmp_path / "prompts"
    d.mkdir()
    for name in (
        "split_topics_v1.md",
        "split_v1.md",
        "section_v1.md",
        "slide_match_topics_v1.md",
        "slide_match_v1.md",
    ):
        (d / name).write_text("prompt", encoding="utf-8")
    return d


def _write_srt(tmp_path: Path) -> Path:
    srt = tmp_path / "lecture.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:10,000\nПервая реплика.\n\n"
        "2\n00:00:10,000 --> 00:00:20,000\nВторая реплика.\n\n"
        "3\n00:00:20,000 --> 00:00:30,000\nТретья реплика.\n\n"
        "4\n00:00:30,000 --> 00:00:40,000\nЧетвёртая реплика.\n\n"
        "5\n00:00:40,000 --> 00:00:50,000\nПятая реплика.\n",
        encoding="utf-8",
    )
    return srt


def _make_structurizer(
    gemini: Any,
    prompts_dir: Path,
    *,
    concurrency_subsplit: int = 2,
    concurrency_render: int = 2,
) -> GeminiStructurizer:
    return GeminiStructurizer(
        gemini_client=gemini,
        split_models=["google/gemini-3.8-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        slide_match_legacy_pass1_models=["google/gemini-3.6-flash"],
        slide_match_legacy_pass2_models=["google/gemini-3.6-flash"],
        prompts_dir=prompts_dir,
        concurrency_subsplit=concurrency_subsplit,
        concurrency_render=concurrency_render,
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
        document_alignment_mode="legacy",
    )


@pytest.mark.asyncio
async def test_render_failure_cancels_in_flight_stops_queued_and_drains(
    tmp_path: Path, prompts_dir: Path
) -> None:
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, object]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: unhandled.append(dict(ctx)))

    topics = [{"title": "Тема 1", "start": "0:00", "end": "0:50"}]
    sections = [
        {"title": f"Раздел {i}", "start": f"0:{i * 10:02d}", "end": f"0:{(i + 1) * 10:02d}"}
        for i in range(5)
    ]

    render_started: list[str] = []
    other_started = asyncio.Event()
    in_flight_cancelled = False
    active_renders = 0
    max_active_renders = 0

    class FakeGemini:
        async def call(self, **_kwargs: Any) -> str:
            nonlocal in_flight_cancelled, active_renders, max_active_renders
            op = current_operation()
            assert op is not None
            if op.stage == "split_topics":
                return json.dumps(topics)
            if op.stage == "subsplit":
                return json.dumps(sections)
            assert op.stage == "render"
            render_started.append(op.work_unit)
            active_renders += 1
            max_active_renders = max(max_active_renders, active_renders)
            try:
                if op.work_unit == "section:0":
                    await other_started.wait()
                    raise RuntimeError("Error code: 429 - RESOURCE_EXHAUSTED")
                if op.work_unit == "section:1":
                    other_started.set()
                    try:
                        await asyncio.Future()
                    except asyncio.CancelledError:
                        in_flight_cancelled = True
                        raise
                return f"Текст {op.work_unit}"
            finally:
                active_renders -= 1

    structurizer = _make_structurizer(FakeGemini(), prompts_dir, concurrency_render=2)
    try:
        with pytest.raises(RuntimeError, match="429"):
            await structurizer.structurize(
                srt_path=_write_srt(tmp_path),
                slide_assets=[],
                context=StructurizeContext("audio"),
                output_dir=tmp_path / "out",
            )
        gc.collect()
        await asyncio.sleep(0)
        assert render_started == ["section:0", "section:1"]
        assert in_flight_cancelled is True
        assert max_active_renders <= 2
        assert active_renders == 0
        assert unhandled == []
    finally:
        loop.set_exception_handler(prev_handler)


@pytest.mark.asyncio
async def test_render_progress_callback_error_stops_stage(
    tmp_path: Path, prompts_dir: Path
) -> None:
    topics = [{"title": "Тема 1", "start": "0:00", "end": "0:50"}]
    sections = [
        {"title": f"Раздел {i}", "start": f"0:{i * 10:02d}", "end": f"0:{(i + 1) * 10:02d}"}
        for i in range(4)
    ]

    render_started: list[str] = []
    other_started = asyncio.Event()
    other_cancelled = False

    class FakeGemini:
        async def call(self, **_kwargs: Any) -> str:
            nonlocal other_cancelled
            op = current_operation()
            assert op is not None
            if op.stage == "split_topics":
                return json.dumps(topics)
            if op.stage == "subsplit":
                return json.dumps(sections)
            render_started.append(op.work_unit)
            if op.work_unit == "section:0":
                await other_started.wait()
                return "Готово 0"
            if op.work_unit == "section:1":
                other_started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    other_cancelled = True
                    raise
            return "Готово"

    async def failing_progress(pct: int) -> None:
        if pct > 50:
            raise RuntimeError("db-write-failed")

    structurizer = _make_structurizer(FakeGemini(), prompts_dir, concurrency_render=2)
    with pytest.raises(RuntimeError, match="db-write-failed"):
        await structurizer.structurize(
            srt_path=_write_srt(tmp_path),
            slide_assets=[],
            context=StructurizeContext("audio"),
            output_dir=tmp_path / "out",
            on_progress=failing_progress,
        )

    assert render_started == ["section:0", "section:1"]
    assert other_cancelled is True


@pytest.mark.asyncio
async def test_subsplit_llm_error_propagates_and_stops_other_topics(
    tmp_path: Path, prompts_dir: Path
) -> None:
    topics = [
        {"title": f"Тема {i}", "start": f"0:{i * 10:02d}", "end": f"0:{(i + 1) * 10:02d}"}
        for i in range(4)
    ]

    subsplit_started: list[str] = []
    other_started = asyncio.Event()
    other_cancelled = False

    class FakeGemini:
        async def call(self, **_kwargs: Any) -> str:
            nonlocal other_cancelled
            op = current_operation()
            assert op is not None
            if op.stage == "split_topics":
                return json.dumps(topics)
            assert op.stage == "subsplit"
            subsplit_started.append(op.work_unit)
            if op.work_unit == "topic:0":
                await other_started.wait()
                raise RuntimeError("Error code: 429 - RESOURCE_EXHAUSTED")
            if op.work_unit == "topic:1":
                other_started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    other_cancelled = True
                    raise
            return json.dumps([{"title": "S", "start": "0:00", "end": "0:10"}])

    structurizer = _make_structurizer(FakeGemini(), prompts_dir, concurrency_subsplit=2)
    with pytest.raises(RuntimeError, match="429"):
        await structurizer.structurize(
            srt_path=_write_srt(tmp_path),
            slide_assets=[],
            context=StructurizeContext("audio"),
            output_dir=tmp_path / "out",
        )

    assert subsplit_started == ["topic:0", "topic:1"]
    assert other_cancelled is True


@pytest.mark.asyncio
async def test_slide_match_sections_llm_error_propagates_and_stops_other_topics(
    tmp_path: Path, prompts_dir: Path
) -> None:
    topics = [
        {"title": f"Тема {i}", "start": f"0:{i * 10:02d}", "end": f"0:{(i + 1) * 10:02d}"}
        for i in range(4)
    ]
    slide = tmp_path / "s1.png"
    slide.write_bytes(b"png")

    fine_started: list[str] = []
    other_started = asyncio.Event()
    other_cancelled = False

    class FakeGemini:
        async def call(self, **_kwargs: Any) -> str:
            nonlocal other_cancelled
            op = current_operation()
            assert op is not None
            if op.stage == "split_topics":
                return json.dumps(topics)
            if op.stage == "subsplit":
                idx = int(op.work_unit.split(":")[1])
                return json.dumps(
                    [
                        {
                            "title": f"S{idx}",
                            "start": f"0:{idx * 10:02d}",
                            "end": f"0:{(idx + 1) * 10:02d}",
                        }
                    ]
                )
            if op.stage == "slide_match_topics":
                return json.dumps({str(i): [1] for i in range(4)})
            assert op.stage == "slide_match_sections"
            fine_started.append(op.work_unit)
            if op.work_unit == "topic:0":
                await other_started.wait()
                raise RuntimeError("Error code: 429 - RESOURCE_EXHAUSTED")
            if op.work_unit == "topic:1":
                other_started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    other_cancelled = True
                    raise
            return json.dumps({"0": [1]})

    structurizer = _make_structurizer(FakeGemini(), prompts_dir, concurrency_subsplit=2)
    with pytest.raises(RuntimeError, match="429"):
        await structurizer.structurize(
            srt_path=_write_srt(tmp_path),
            slide_assets=[
                SlideAsset(
                    1,
                    slide,
                    "document",
                    extracted_text="slide 1",
                    native_text_quality="good",
                )
            ],
            context=StructurizeContext("audio"),
            output_dir=tmp_path / "out",
        )

    assert fine_started == ["topic:0", "topic:1"]
    assert other_cancelled is True


@pytest.mark.asyncio
async def test_external_cancel_during_render_drains_children(
    tmp_path: Path, prompts_dir: Path
) -> None:
    topics = [{"title": "Тема 1", "start": "0:00", "end": "0:30"}]
    sections = [
        {"title": f"Раздел {i}", "start": f"0:{i * 10:02d}", "end": f"0:{(i + 1) * 10:02d}"}
        for i in range(3)
    ]
    entered = asyncio.Event()
    drained = False

    class FakeGemini:
        async def call(self, **_kwargs: Any) -> str:
            nonlocal drained
            op = current_operation()
            assert op is not None
            if op.stage == "split_topics":
                return json.dumps(topics)
            if op.stage == "subsplit":
                return json.dumps(sections)
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                await asyncio.sleep(0)
                drained = True
                raise

    structurizer = _make_structurizer(FakeGemini(), prompts_dir, concurrency_render=2)
    task = asyncio.create_task(
        structurizer.structurize(
            srt_path=_write_srt(tmp_path),
            slide_assets=[],
            context=StructurizeContext("audio"),
            output_dir=tmp_path / "out",
        )
    )
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert drained is True
