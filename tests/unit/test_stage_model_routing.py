"""Тесты независимой маршрутизации моделей по стадиям через Google AI Studio BYOK."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import httpx
import numpy as np
import openai
import pytest

from lecturelog.application.factories import slide_provider_factory
from lecturelog.config.settings import FramesConfig, LlmConfig
from lecturelog.domain.slides import SlideAsset
from lecturelog.infrastructure.frames.types import FramesTuning, Regime
from lecturelog.infrastructure.frames.vlm import classify_regimes, qc_frames
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer

_MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _chat_ok(content: str, *, model: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-stage-test",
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
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def _write_prompts(tmp_path: Path) -> Path:
    prompts = tmp_path / "prompts"
    prompts.mkdir(exist_ok=True)
    for name in (
        "split_topics_v1.md",
        "split_v1.md",
        "slide_match_topics_v1.md",
        "slide_match_v1.md",
        "section_v1.md",
        "document_slide_catalog_v3.md",
        "document_slide_semantic_match_v1.md",
        "frames_classify_v1.md",
        "frames_qc_v1.md",
    ):
        (prompts / name).write_text(f"PROMPT {name} {{title}} {{start}} {{end}}", encoding="utf-8")
    return prompts


def _extract_prompt_text(body: dict) -> str:
    content = body["messages"][0]["content"]
    if isinstance(content, str):
        return content
    return " ".join(part.get("text", "") for part in content if part.get("type") == "text")


def _has_images(body: dict) -> bool:
    content = body["messages"][0]["content"]
    if not isinstance(content, list):
        return False
    return any(part.get("type") == "image_url" for part in content)


def _make_llm(handler) -> tuple[openai.AsyncOpenAI, LlmClient]:
    sdk = openai.AsyncOpenAI(
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    return sdk, LlmClient(sdk, ModelCooldown())


def _stage_cfg(monkeypatch) -> LlmConfig:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MODELS_SPLIT", "google/gemini-3.8-flash")
    monkeypatch.setenv("LLM_MODELS_SUBSPLIT", "google/gemini-3.5-flash-lite")
    monkeypatch.setenv("LLM_MODELS_RENDER", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_SLIDE_MATCH_LEGACY_PASS1", "google/gemini-3.5-flash")
    monkeypatch.setenv("LLM_MODELS_SLIDE_MATCH_LEGACY_PASS2", "google/gemini-3-flash-preview")
    monkeypatch.setenv("LLM_MODELS_SLIDE_CATALOG", "google/gemini-3.6-flash-catalog")
    monkeypatch.setenv("LLM_MODELS_SLIDE_VERIFY", "google/gemini-3.5-flash-verify")
    return LlmConfig()


@pytest.mark.asyncio
async def test_shadow_mode_routes_all_stages_independently_over_byok_http(monkeypatch, tmp_path):
    """В shadow-режиме все стадии (split, subsplit, v2 catalog/verify, legacy pass1/2, render)
    используют собственные списки моделей и строгий провайдер google-ai-studio."""
    monkeypatch.chdir(tmp_path)
    cfg = _stage_cfg(monkeypatch)
    prompts = _write_prompts(tmp_path)

    srt = tmp_path / "lecture.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:02:00,000\n"
        "Обсуждаем теорему Байеса и условную вероятность формулы.\n",
        encoding="utf-8",
    )
    slide_path = tmp_path / "slide_1.png"
    slide_path.write_bytes(_MINIMAL_PNG)
    slide_assets = [
        SlideAsset(
            slide_num=1,
            path=slide_path,
            origin="document",
            extracted_text="Теорема Байеса\nУсловная вероятность",
            native_text_quality="good",
        )
    ]

    observed: list[tuple[str, str, bool]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["provider"] == {"only": ["google-ai-studio"], "allow_fallbacks": False}
        prompt_text = _extract_prompt_text(body)
        model = body["model"]
        has_img = _has_images(body)

        if "split_topics_v1.md" in prompt_text:
            observed.append(("split", model, has_img))
            return _chat_ok(
                json.dumps([{"title": "Тема 1", "start": "0:00", "end": "2:00"}]),
                model=model,
            )
        if "split_v1.md" in prompt_text:
            observed.append(("subsplit", model, has_img))
            return _chat_ok(
                json.dumps([{"title": "Подтема 1", "start": "0:00", "end": "2:00"}]),
                model=model,
            )
        if "document_slide_catalog_v3.md" in prompt_text:
            observed.append(("v2_catalog", model, has_img))
            return _chat_ok(
                json.dumps(
                    {
                        "slides": [
                            {
                                "slide_num": 1,
                                "role": "content",
                                "title": "Теорема Байеса",
                                "visible_text": "Теорема Байеса и условная вероятность",
                                "source_concepts": ["теорема Байеса"],
                                "transcript_language_terms": ["Байеса", "вероятность"],
                                "visual_summary": "Формула Байеса",
                                "formulas": ["P(A|B)"],
                                "proper_nouns": ["Байес"],
                            }
                        ]
                    }
                ),
                model=model,
            )
        if "document_slide_semantic_match_v1.md" in prompt_text:
            observed.append(("v2_verify", model, has_img))
            return _chat_ok(
                json.dumps(
                    {
                        "slide_num": 1,
                        "global_section_id": 0,
                        "evidence_block_ids": [1],
                        "evidence_quote": "Обсуждаем теорему Байеса",
                        "semantic_tier": "explicit",
                        "reason": "явное упоминание теоремы Байеса",
                    }
                ),
                model=model,
            )
        if "slide_match_topics_v1.md" in prompt_text:
            observed.append(("legacy_pass1", model, has_img))
            return _chat_ok(json.dumps({"0": [1]}), model=model)
        if "slide_match_v1.md" in prompt_text:
            observed.append(("legacy_pass2", model, has_img))
            return _chat_ok(json.dumps({"0": [1]}), model=model)
        if "section_v1.md" in prompt_text:
            observed.append(("render", model, has_img))
            return _chat_ok("## Подтема 1\nКонспект по теореме Байеса.", model=model)
        raise AssertionError(f"Неожиданный промпт: {prompt_text[:80]}")

    sdk, llm = _make_llm(handler)
    try:
        structurizer = GeminiStructurizer(
            gemini_client=llm,
            split_models=cfg.split_models,
            subsplit_models=cfg.subsplit_models,
            render_models=cfg.render_models,
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=prompts,
            effort_split=cfg.effort_split,
            effort_subsplit=cfg.effort_subsplit,
            effort_render=cfg.effort_render,
            effort_slide_match=cfg.effort_slide_match,
            slide_match_models=cfg.slide_match_models,
            slide_match_legacy_pass1_models=cfg.slide_match_legacy_pass1_models,
            slide_match_legacy_pass2_models=cfg.slide_match_legacy_pass2_models,
            slide_catalog_models=cfg.slide_catalog_models,
            slide_verify_models=cfg.slide_verify_models,
            document_alignment_mode="shadow",
        )
        await structurizer.structurize(
            srt_path=srt,
            output_dir=tmp_path / "out",
            slide_assets=slide_assets,
        )
    finally:
        await sdk.close()

    by_stage = {stage: model for stage, model, _img in observed}
    assert by_stage == {
        "split": "google/gemini-3.8-flash",
        "subsplit": "google/gemini-3.5-flash-lite",
        "v2_catalog": "google/gemini-3.6-flash-catalog",
        "v2_verify": "google/gemini-3.5-flash-verify",
        "legacy_pass1": "google/gemini-3.5-flash",
        "legacy_pass2": "google/gemini-3-flash-preview",
        "render": "google/gemini-3.6-flash",
    }
    assert (tmp_path / "out" / "document-slide-alignment.json").is_file()


@pytest.mark.asyncio
async def test_no_slides_disables_all_visual_requests(monkeypatch, tmp_path):
    """При отключении слайдов (no_slides) не выполняется ни один визуальный запрос."""
    monkeypatch.chdir(tmp_path)
    cfg = _stage_cfg(monkeypatch)
    prompts = _write_prompts(tmp_path)

    assert (
        slide_provider_factory(
            no_slides=True,
            document_provider=object(),  # type: ignore[arg-type]
            video_provider=object(),  # type: ignore[arg-type]
        )
        is None
    )

    srt = tmp_path / "lecture.srt"
    srt.write_text("1\n00:00:00,000 --> 00:01:00,000\nПросто речь без слайдов.\n", encoding="utf-8")

    observed_stages: list[tuple[str, bool]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt_text = _extract_prompt_text(body)
        has_img = _has_images(body)
        if "split_topics_v1.md" in prompt_text:
            observed_stages.append(("split", has_img))
            return _chat_ok(
                json.dumps([{"title": "Тема", "start": "0:00", "end": "1:00"}]),
                model=body["model"],
            )
        if "split_v1.md" in prompt_text:
            observed_stages.append(("subsplit", has_img))
            return _chat_ok(
                json.dumps([{"title": "Подтема", "start": "0:00", "end": "1:00"}]),
                model=body["model"],
            )
        if "section_v1.md" in prompt_text:
            observed_stages.append(("render", has_img))
            return _chat_ok("## Подтема\nТекст.", model=body["model"])
        raise AssertionError(f"Визуальная стадия не должна вызываться: {prompt_text[:80]}")

    sdk, llm = _make_llm(handler)
    try:
        structurizer = GeminiStructurizer(
            gemini_client=llm,
            split_models=cfg.split_models,
            subsplit_models=cfg.subsplit_models,
            render_models=cfg.render_models,
            concurrency_subsplit=1,
            concurrency_render=1,
            prompts_dir=prompts,
            effort_split=cfg.effort_split,
            effort_subsplit=cfg.effort_subsplit,
            effort_render=cfg.effort_render,
            effort_slide_match=cfg.effort_slide_match,
            slide_match_legacy_pass1_models=cfg.slide_match_legacy_pass1_models,
            slide_match_legacy_pass2_models=cfg.slide_match_legacy_pass2_models,
            slide_catalog_models=cfg.slide_catalog_models,
            slide_verify_models=cfg.slide_verify_models,
            document_alignment_mode="v2",
        )
        await structurizer.structurize(
            srt_path=srt,
            output_dir=tmp_path / "out",
            slide_assets=[],
        )
    finally:
        await sdk.close()

    assert observed_stages == [("split", False), ("subsplit", False), ("render", False)]


@pytest.mark.asyncio
async def test_frames_classify_and_qc_use_distinct_byok_routes(monkeypatch, tmp_path):
    """Классификация кадров и QC используют собственные разрешённые маршруты BYOK."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_MODELS_FRAMES_CLASSIFY", "google/gemini-3.8-flash")
    monkeypatch.setenv("LLM_MODELS_VIDEO_SLIDES", "google/gemini-3.5-flash-lite")
    frames_cfg = FramesConfig()
    prompts = _write_prompts(tmp_path)

    captured: list[tuple[str, str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt_text = _extract_prompt_text(body)
        if "frames_classify_v1.md" in prompt_text:
            captured.append(("classify", body["model"], body["provider"]))
            return _chat_ok(
                json.dumps({"results": [{"idx": 1, "type": "slides", "board_kind": "none"}]}),
                model=body["model"],
            )
        if "frames_qc_v1.md" in prompt_text:
            captured.append(("qc", body["model"], body["provider"]))
            return _chat_ok(
                json.dumps({"results": [{"idx": 1, "keep": True, "caption": "Слайд 1"}]}),
                model=body["model"],
            )
        raise AssertionError(f"Неожиданный промпт: {prompt_text[:80]}")

    sdk, llm = _make_llm(handler)
    try:
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        regimes = [Regime(start_s=0.0, end_s=10.0, kind="slides")]
        await classify_regimes(
            llm=llm,
            models=frames_cfg.classify_models,
            effort=frames_cfg.classify_effort,
            regimes=regimes,
            rep_frames=[frame],
            micro_rate=[0.0],
            tuning=FramesTuning(),
            prompts_dir=prompts,
        )

        from lecturelog.domain.ports import SlideImage

        img_path = tmp_path / "frame.png"
        cv2.imwrite(str(img_path), frame)
        await qc_frames(
            llm=llm,
            models=frames_cfg.models,
            effort=frames_cfg.effort,
            items=[SlideImage(path=img_path, timestamp=5.0)],
            srt_text_at=lambda _ts: "реплика",
            tuning=FramesTuning(),
            prompts_dir=prompts,
        )
    finally:
        await sdk.close()

    expected_provider = {"only": ["google-ai-studio"], "allow_fallbacks": False}
    assert captured == [
        ("classify", "google/gemini-3.8-flash", expected_provider),
        ("qc", "google/gemini-3.5-flash-lite", expected_provider),
    ]
