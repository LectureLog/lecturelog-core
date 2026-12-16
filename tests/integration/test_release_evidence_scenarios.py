"""Сквозные приёмочные тесты доказательной базы релиза (тикет 22):

1. Проверка безопасных дефолтов (`LlmConfig` / `FramesConfig`): все оптимизации 17–21
   выключены по умолчанию, Hydrogen отсутствует во всех стадиях.
2. Сквозной сценарий 12 и 18 коротких разделов (`unified_plan=True`, `paired_render=True`):
   реальный `GeminiStructurizer` + `LlmClient` + `AsyncOpenAI` + управляемый HTTP = ровно
   7 и 10 HTTP-отправок на лекцию, без Hydrogen, с полным покрытием всех реплик и
   корректными границами клипов.
3. Сквозной прогон стенда 24 (`experiment_runner.py`) в offline/mock-режиме по всем
   переключателям (контроль, 17, 18, 19, 20, 21 и итоговая комбинация) с проверкой
   отделения simulated от measured, фиксации паспортов и слепого пакета для судьи.
4. Сквозной откат профиля на изолированной среде PostgreSQL + MinIO с активной и
   ожидающей (`WAITING_QUOTA`) задачами, отключением отложенного приёма и возвратом
   флагов оптимизаций в `False` без потери готовых чекпоинтов.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import aioboto3
import httpx
import openai
import pytest
from aiobotocore.config import AioConfig
from sqlalchemy import text

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.pipeline_service import PipelineService
from lecturelog.application.progress_plan import ProgressPlan
from lecturelog.application.worker import PipelineWorker
from lecturelog.benchmarks.experiment_runner import (
    ExperimentConfig,
    LectureInputSpec,
    VariantConfig,
    build_comparison_report,
    export_blind_judge_bundles,
    render_comparison_report_markdown,
    run_experiment,
)
from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.config.settings import FramesConfig, LlmConfig
from lecturelog.domain.enums import ErrorCode, TaskStatus
from lecturelog.domain.models import Section
from lecturelog.infrastructure.export.obsidian_exporter import ObsidianExporter
from lecturelog.infrastructure.export.structure import build_structure
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.quota_pacer import GlobalQuotaPacer
from lecturelog.infrastructure.llm.quota_store import PostgresQuotaStore, next_pacific_midnight_utc
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
    build_openrouter_http_client,
    current_operation,
)
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.srt import parse_ordered_cues, parse_srt_time
from lecturelog.infrastructure.storage.s3_storage import S3Storage
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer
from lecturelog.infrastructure.webhook.http_notifier import SIGNATURE_HEADER, HttpWebhookNotifier

_SECTION_ID_RE = re.compile(r"section_id:\s*(sec_\d+)")
_PG_MINIO_REQUIRED_ENV = (
    "TEST_PG_URL",
    "TEST_MINIO_ENDPOINT",
    "TEST_MINIO_ACCESS_KEY",
    "TEST_MINIO_SECRET_KEY",
    "TEST_MINIO_BUCKET",
)


def _missing_pg_minio_env() -> list[str]:
    return [name for name in _PG_MINIO_REQUIRED_ENV if not os.environ.get(name)]


def _fmt_srt_ts(total_seconds: int) -> str:
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},000"


def _build_multi_cue_srt(
    section_count: int,
    *,
    cues_per_section: int = 2,
    cue_duration_s: int = 15,
) -> str:
    blocks: list[str] = []
    cue_id = 1
    for _sec_idx in range(section_count):
        for _local_idx in range(cues_per_section):
            start_s = (cue_id - 1) * cue_duration_s
            end_s = cue_id * cue_duration_s
            blocks.append(
                f"{cue_id}\n{_fmt_srt_ts(start_s)} --> {_fmt_srt_ts(end_s)}\n"
                "Спокойный рассказ преподавателя: разбираем определение, "
                "базовое свойство и практический пример из лекции."
            )
            cue_id += 1
    return "\n\n".join(blocks) + "\n"


def _chat_ok(
    content: str,
    *,
    model: str = "google/gemini-3.6-flash",
    prompt_tokens: int = 240,
    completion_tokens: int = 80,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-release-evidence",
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
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "is_byok": True,
            },
        },
    )


def _is_paired_render_request(body: dict[str, Any]) -> bool:
    rf = body.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        js = rf.get("json_schema")
        if isinstance(js, dict) and js.get("name") == "paired_section_render":
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Дефолтные флаги оптимизаций 17–21 и отсутствие Hydrogen
# ---------------------------------------------------------------------------


def test_default_config_keeps_all_optimizations_17_to_21_off_and_forbids_hydrogen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    for env_key in (
        "LLM_COMPACT_TRANSCRIPT",
        "LLM_LITE_SUBSPLIT",
        "LLM_LITE_SLIDE_MATCH_LEGACY",
        "LLM_LITE_SLIDE_MATCH_LEGACY_PASS1",
        "LLM_LITE_SLIDE_MATCH_LEGACY_PASS2",
        "LLM_LITE_SLIDE_CATALOG",
        "LLM_LITE_SLIDE_VERIFY",
        "LLM_LITE_VIDEO_SLIDES",
        "LLM_RENDER_PROFILE",
        "LLM_UNIFIED_PLAN",
        "LLM_PAIRED_RENDER",
        "LLM_MODELS_SPLIT",
        "LLM_MODELS_SUBSPLIT",
        "LLM_MODELS_RENDER",
        "LLM_MODELS_RENDER_LITE",
        "LLM_MODELS_SLIDE_MATCH",
        "LLM_MODELS_SLIDE_MATCH_LEGACY_PASS1",
        "LLM_MODELS_SLIDE_MATCH_LEGACY_PASS2",
        "LLM_MODELS_SLIDE_CATALOG",
        "LLM_MODELS_SLIDE_VERIFY",
        "LLM_MODELS_VIDEO_SLIDES",
        "LLM_MODELS_FRAMES_CLASSIFY",
    ):
        monkeypatch.delenv(env_key, raising=False)

    llm_cfg = LlmConfig()
    frames_cfg = FramesConfig()

    # Тикет 17: компактный транскрипт выключен по умолчанию.
    assert llm_cfg.compact_transcript is False
    # Тикет 18: все Lite-переключатели вспомогательных операций выключены по умолчанию.
    assert llm_cfg.lite_subsplit is False
    assert llm_cfg.lite_slide_match_legacy is False
    assert llm_cfg.lite_slide_match_legacy_pass1 is False
    assert llm_cfg.lite_slide_match_legacy_pass2 is False
    assert llm_cfg.lite_slide_catalog is False
    assert llm_cfg.lite_slide_verify is False
    assert frames_cfg.lite_qc is False
    # Тикет 19: профиль оформления по умолчанию — проверенный flash.
    assert llm_cfg.render_profile == "flash"
    # Тикет 20: единый план выключен по умолчанию.
    assert llm_cfg.unified_plan is False
    # Тикет 21: парное оформление выключено по умолчанию.
    assert llm_cfg.paired_render is False

    # Hydrogen полностью отсутствует во всех дефолтных списках моделей.
    all_default_models = [
        *llm_cfg.split_models,
        *llm_cfg.subsplit_models,
        *llm_cfg.render_models,
        *llm_cfg.render_lite_models,
        *llm_cfg.slide_match_models,
        *llm_cfg.slide_match_legacy_pass1_models,
        *llm_cfg.slide_match_legacy_pass2_models,
        *llm_cfg.slide_catalog_models,
        *llm_cfg.slide_verify_models,
        *frames_cfg.models,
        *frames_cfg.classify_models,
    ]
    assert all_default_models
    for model_name in all_default_models:
        assert "hydrogen" not in model_name.lower()
        assert model_name.startswith("google/gemini-")


# ---------------------------------------------------------------------------
# 2. Сквозной сценарий 12 и 18 коротких разделов = ровно 7 и 10 HTTP-отправок
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("total_sections", "topic_sizes", "expected_http_calls"),
    [
        # 5 тем, 12 коротких разделов (2+2+2+4+2): 1 unified_plan + 6 пар = 7 HTTP
        (12, [2, 2, 2, 4, 2], 7),
        # 7 тем, 18 коротких разделов (2+2+2+4+2+4+2): 1 unified_plan + 9 пар = 10 HTTP
        (18, [2, 2, 2, 4, 2, 4, 2], 10),
    ],
)
async def test_release_evidence_unified_plan_and_paired_render_12_and_18_sections_exact_http(
    tmp_path: Path,
    total_sections: int,
    topic_sizes: list[int],
    expected_http_calls: int,
) -> None:
    cues_per_section = 2
    cue_duration_s = 15
    srt_text = _build_multi_cue_srt(
        total_sections,
        cues_per_section=cues_per_section,
        cue_duration_s=cue_duration_s,
    )
    srt_path = tmp_path / f"synthetic_{total_sections}.srt"
    srt_path.write_text(srt_text, encoding="utf-8")
    ordered_cues = parse_ordered_cues(srt_text)
    assert len(ordered_cues) == total_sections * cues_per_section

    unified_topics: list[dict[str, Any]] = []
    sec_cursor = 0
    for t_idx, size in enumerate(topic_sizes):
        topic_sections = []
        for _ in range(size):
            start_cue = sec_cursor * cues_per_section + 1
            topic_sections.append(
                {
                    "title": f"Раздел {sec_cursor + 1}",
                    "start_cue": start_cue,
                }
            )
            sec_cursor += 1
        unified_topics.append({"title": f"Тема {t_idx + 1}", "sections": topic_sections})

    wire_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_requests.append(body)
        model = str(body["model"])
        assert "hydrogen" not in model.lower()
        assert body["provider"] == {"only": ["google-ai-studio"], "allow_fallbacks": False}
        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            return _chat_ok(json.dumps(unified_topics, ensure_ascii=False), model=model)
        assert _is_paired_render_request(body)
        ids = _SECTION_ID_RE.findall(prompt)
        assert len(ids) == 2
        return _chat_ok(
            json.dumps(
                {
                    "sections": [
                        {
                            "section_id": ids[0],
                            "markdown": (
                                f"Определение и теоретическая основа первого блока "
                                f"(порядковый индекс {ids[0].split('_')[1]})."
                            ),
                        },
                        {
                            "section_id": ids[1],
                            "markdown": (
                                f"Практический разбор и ключевой пример второго блока "
                                f"(порядковый индекс {ids[1].split('_')[1]})."
                            ),
                        },
                    ]
                },
                ensure_ascii=False,
            ),
            model=model,
        )

    telemetry = RouterTelemetryRegistry()
    http_client = build_openrouter_http_client(
        transport=httpx.MockTransport(handler),
        telemetry=telemetry,
    )
    sdk_client = openai.AsyncOpenAI(
        api_key="sk-or-ci-fake-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm_client = LlmClient(
        sdk_client,
        ModelCooldown(),
        telemetry=telemetry,
        max_attempts_required=3,
    )
    structurizer = GeminiStructurizer(
        gemini_client=llm_client,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=2,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        unified_plan=True,
        paired_render=True,
    )

    try:
        with bind_task_telemetry(f"release-evidence-{total_sections}", telemetry):
            result = await structurizer.structurize(srt_path, tmp_path / "run")
    finally:
        await http_client.aclose()

    # Ровно 7 и 10 HTTP-отправок на лекцию.
    assert len(wire_requests) == expected_http_calls
    summary = telemetry.summary_for(f"release-evidence-{total_sections}")
    assert summary.router_http_attempts == expected_http_calls

    flat_sections = [s for t in result.topics for s in t.sections]
    assert len(flat_sections) == total_sections
    assert [s.title for s in flat_sections] == [f"Раздел {i + 1}" for i in range(total_sections)]

    # Проверка полного покрытия всех реплик: каждая реплика ровно в одном разделе,
    # без пропусков и наложений, с корректными границами клипов.
    cue_membership: dict[int, list[int]] = {idx: [] for idx in range(1, len(ordered_cues) + 1)}
    prev_end_s = 0.0
    for sec_idx, sec in enumerate(flat_sections):
        start_s = parse_srt_time(sec.start)
        end_s = parse_srt_time(sec.end)
        assert start_s == pytest.approx(prev_end_s)
        assert end_s == pytest.approx((sec_idx + 1) * cues_per_section * cue_duration_s)
        prev_end_s = end_s
        for cue_idx, cue in enumerate(ordered_cues, start=1):
            if cue.start_s >= start_s and cue.end_s <= end_s:
                cue_membership[cue_idx].append(sec_idx)

    for cue_idx, owners in cue_membership.items():
        assert len(owners) == 1, f"Реплика {cue_idx} попала в разделы {owners} вместо ровно одного"

    # Проверка экспорта и structure.json: каждый раздел присутствует ровно один раз.
    exporter = ObsidianExporter()
    export_res = await exporter.export(
        topics=result.topics,
        media_fragments=[],
        output_dir=tmp_path / "export",
        media_kind="audio",
    )
    structure = build_structure(
        topics=result.topics,
        media_targets=export_res.media_targets,
        slide_targets=export_res.slide_targets,
        output_root=tmp_path / "export" / "output",
        task_id=f"release-evidence-{total_sections}",
        media_kind="audio",
    )
    exported_titles = [
        sub["title"] for topic in structure["sections"] for sub in topic["subtopics"]
    ]
    assert exported_titles == [f"Раздел {i + 1}" for i in range(total_sections)]


# ---------------------------------------------------------------------------
# 3. Прогон стенда 24 в offline/simulated режиме по всем переключателям 17–21
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_release_evidence_benchmark_suite_separates_simulated_and_exports_blind_bundles(
    tmp_path: Path,
) -> None:
    srt_path = tmp_path / "dev_lecture.srt"
    srt_path.write_text(
        _build_multi_cue_srt(4, cues_per_section=1, cue_duration_s=30), encoding="utf-8"
    )

    variants = [
        VariantConfig(name="control_flash", role="control"),
        VariantConfig(name="exp_17_compact", role="experiment", compact_transcript=True),
        VariantConfig(name="exp_18_lite_aux", role="experiment", lite_subsplit=True),
        VariantConfig(name="exp_19_lite_render", role="experiment", render_profile="lite"),
        VariantConfig(name="exp_20_unified_plan", role="experiment", unified_plan=True),
        VariantConfig(name="exp_21_paired_render", role="experiment", paired_render=True),
        VariantConfig(
            name="exp_combo_17_21",
            role="experiment",
            compact_transcript=True,
            lite_subsplit=True,
            render_profile="lite",
            unified_plan=True,
            paired_render=True,
        ),
    ]
    cfg = ExperimentConfig(
        experiment_id="release-evidence-offline-matrix",
        stage="full",
        execution_mode="mock",
        cache_mode="cold",
        output_dir=tmp_path / "bench_out",
        lectures=[
            LectureInputSpec(
                lecture_id="dev-sim-01",
                split="development",
                modality="audio_only",
                srt_path=srt_path,
                duration_s=120.0,
            )
        ],
        variants=variants,
    )

    state = await run_experiment(cfg, git_revision="5380182")
    assert state.series_status == "completed"
    assert len(state.runs) == len(variants)

    report = build_comparison_report(state)
    # Строгое отделение simulated (mock) от живого measured:
    assert report.is_live_measured is False
    assert report.measurement_kind == "mock"
    assert report.verification_passed is False

    md = render_comparison_report_markdown(report)
    assert "тестовый/offline режим `mock`" in md
    assert "НЕ живыми измерениями Gemini" in md
    assert "проверка пройдена: `нет`" in md

    by_name = {r.variant_name: r for r in state.runs}
    expected_srt_hash = hashlib.sha256(srt_path.read_bytes()).hexdigest()
    for name, rec in by_name.items():
        assert rec.status == "completed", f"Вариант {name} завершился со статусом {rec.status}"
        assert rec.git_revision == "5380182"
        assert rec.input_checksums["transcript_srt"] == expected_srt_hash
        assert rec.models
        assert rec.prompt_versions

    # Проверяем фиксацию переключателей 17–21 и фактических моделей в паспортах.
    assert by_name["exp_17_compact"].options["compact_transcript"] is True
    assert by_name["exp_18_lite_aux"].options["lite_subsplit"] is True
    assert by_name["exp_18_lite_aux"].models["subsplit"][0] == "google/gemini-3.5-flash-lite"
    assert by_name["exp_19_lite_render"].options["render_profile"] == "lite"
    assert by_name["exp_20_unified_plan"].options["unified_plan"] is True
    assert by_name["exp_21_paired_render"].options["paired_render"] is True
    assert by_name["exp_combo_17_21"].options["compact_transcript"] is True
    assert by_name["exp_combo_17_21"].options["unified_plan"] is True
    assert by_name["exp_combo_17_21"].options["paired_render"] is True
    assert by_name["exp_combo_17_21"].metrics.router_http_attempts < (
        by_name["control_flash"].metrics.router_http_attempts
    )

    # Слепой пакет для судьи: формируется для каждой пары, без утечки имён вариантов и моделей.
    bundles_dir = tmp_path / "blind_bundles"
    bundles = export_blind_judge_bundles(state, cfg.lectures, output_dir=bundles_dir, seed=7)
    assert len(bundles) == len(variants) - 1
    forbidden_tokens = [
        *(v.name for v in variants),
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
    ]
    for bundle_key, paths in bundles.items():
        judge_ws = bundles_dir / bundle_key / "judge_workspace"
        assert judge_ws.is_dir()
        for candidate_file in judge_ws.rglob("*"):
            if candidate_file.is_file():
                text_body = candidate_file.read_text(encoding="utf-8").lower()
                for tok in forbidden_tokens:
                    assert tok.lower() not in text_body, (
                        f"Утечка {tok!r} в слепом файле {candidate_file}"
                    )
        assert paths["blinding_key"].is_file()


# ---------------------------------------------------------------------------
# 4. Откат профиля на изолированной среде PostgreSQL + MinIO
#    с активной задачей, ожидающей задачей и возвратом флагов 17–21 в False
# ---------------------------------------------------------------------------


class _MutableClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def unix_now(self) -> float:
        return self.now.timestamp()


class _RecordingWebhookServer:
    def __init__(self, secret: str = "release-evidence-webhook-secret") -> None:
        self.secret = secret
        self.deliveries: list[dict[str, Any]] = []
        self._client = httpx.AsyncClient(transport=httpx.MockTransport(self._handle))
        self.notifier = HttpWebhookNotifier(
            callback_url="https://platform.test/api/webhook",
            secret=secret,
            client=self._client,
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        raw = request.content
        sig = request.headers[SIGNATURE_HEADER]
        expected = hmac.new(self.secret.encode(), raw, hashlib.sha256).hexdigest()
        assert sig == expected
        self.deliveries.append(json.loads(raw.decode("utf-8")))
        return httpx.Response(200)

    async def aclose(self) -> None:
        await self._client.aclose()


class _FixedTranscriber:
    def __init__(self, srt_text: str) -> None:
        self._settings = {"provider": "groq", "model": "whisper-large-v3"}
        self._srt_text = srt_text

    async def transcribe(self, audio_path: Path, output_dir: Path, on_progress=None, on_usage=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        srt = output_dir / "transcript.srt"
        srt.write_text(self._srt_text, encoding="utf-8")
        if on_usage is not None:
            res = on_usage({"audio_seconds": 90, "provider": "groq", "model": "whisper-large-v3"})
            if res is not None:
                await res
        if on_progress is not None:
            res = on_progress(100)
            if res is not None:
                await res
        return srt


class _StubCutter:
    async def cut(self, source_path: Path, sections: list[Section], output_dir: Path) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []
        for idx, _sec in enumerate(sections):
            p = output_dir / f"clip_{idx}.mp3"
            p.write_bytes(f"MP3-{idx}".encode())
            files.append(p)
        return files


def _rpd_429_response(model: str) -> httpx.Response:
    raw = json.dumps(
        {
            "error": {
                "code": 429,
                "message": "Resource has been exhausted",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                                "quotaMetric": (
                                    "generativelanguage.googleapis.com/"
                                    "generate_requests_per_model_per_day"
                                ),
                                "quotaDimensions": {"model": model},
                                "quotaValue": "20",
                            }
                        ],
                    }
                ],
            }
        }
    )
    return httpx.Response(
        429,
        json={
            "error": {"code": 429, "message": "Provider returned error", "metadata": {"raw": raw}}
        },
    )


class _ScriptedRollbackTransport(httpx.AsyncBaseTransport):
    """Управляемый HTTP-транспорт OpenRouter для сценария отката с активной и ожидающей задачами."""

    def __init__(
        self,
        *,
        rpd_on: set[tuple[str, str]],
        pause_on: tuple[str, str] | None = None,
    ) -> None:
        self.rpd_on = set(rpd_on)
        self.pause_on = pause_on
        self.pause_reached = asyncio.Event()
        self.release_pause = asyncio.Event()
        self.calls: list[tuple[str, str, str]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = str(body["model"])
        op = current_operation()
        stage = op.stage if op is not None else "unknown"
        unit = op.work_unit if op is not None else "unknown"
        self.calls.append((stage, unit, model))

        if self.pause_on is not None and (stage, unit) == self.pause_on:
            self.pause_reached.set()
            await self.release_pause.wait()

        if (stage, unit) in self.rpd_on:
            return _rpd_429_response(model)

        prompt = str(body["messages"][0]["content"])
        if "start_cue" in prompt:
            content = json.dumps(
                [
                    {
                        "title": "Распределённые системы",
                        "sections": [
                            {"title": "Введение", "start_cue": 1},
                            {"title": "Консенсус", "start_cue": 2},
                            {"title": "Восстановление", "start_cue": 3},
                        ],
                    }
                ],
                ensure_ascii=False,
            )
        elif stage == "split_topics":
            content = json.dumps(
                [{"title": "Распределённые системы", "start": "00:00:00", "end": "00:01:30"}],
                ensure_ascii=False,
            )
        elif stage == "subsplit":
            content = json.dumps(
                [
                    {"title": "Введение", "start": "00:00:00", "end": "00:00:30"},
                    {"title": "Консенсус", "start": "00:00:30", "end": "00:01:00"},
                    {"title": "Восстановление", "start": "00:01:00", "end": "00:01:30"},
                ],
                ensure_ascii=False,
            )
        elif _is_paired_render_request(body):
            ids = _SECTION_ID_RE.findall(prompt)
            content = json.dumps(
                {
                    "sections": [
                        {
                            "section_id": ids[0],
                            "markdown": "Подробное введение в узлы и модель отказов.",
                        },
                        {
                            "section_id": ids[1],
                            "markdown": "Подробный разбор алгоритмов консенсуса и репликации.",
                        },
                    ]
                },
                ensure_ascii=False,
            )
        else:
            content = f"Подробный оформленный раздел для {unit} с примерами и определениями."

        return _chat_ok(content, model=model)


@pytest.mark.skipif(
    bool(_missing_pg_minio_env()),
    reason="PG+MinIO rollback test requires TEST_PG_URL and TEST_MINIO_* env vars",
)
@pytest.mark.asyncio
async def test_release_evidence_pg_minio_rollback_with_active_and_waiting_tasks(
    tmp_path: Path,
) -> None:
    """На изолированной среде PG+MinIO воспроизводится откат профиля с активной и
    ожидающей задачами: отключение отложенного приёма и возврат флагов оптимизаций
    17–21 в False не теряет готовые чекпоинты и доводит обе задачи до одного DONE."""
    pg_url = os.environ["TEST_PG_URL"]
    endpoint = os.environ["TEST_MINIO_ENDPOINT"]
    access_key = os.environ["TEST_MINIO_ACCESS_KEY"]
    secret_key = os.environ["TEST_MINIO_SECRET_KEY"]
    bucket = os.environ["TEST_MINIO_BUCKET"]

    env = os.environ.copy()
    env["DATABASE_URL"] = pg_url
    proc = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"alembic upgrade head failed: {proc.stderr}"

    engine = make_engine(pg_url)
    session_factory = make_session_factory(engine)
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "TRUNCATE TABLE task_checkpoints, tasks, quota_task_reservations, "
                "quota_permits, quota_pacing_state CASCADE"
            )
        )

    session = aioboto3.Session()
    cfg = AioConfig(signature_version="s3v4", s3={"addressing_style": "path"})
    async with session.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="us-east-1",
        config=cfg,
    ) as s3:
        existing = [b["Name"] for b in (await s3.list_buckets()).get("Buckets", [])]
        if bucket not in existing:
            await s3.create_bucket(Bucket=bucket)
        listed = await s3.list_objects_v2(Bucket=bucket)
        objs = [{"Key": o["Key"]} for o in listed.get("Contents", [])]
        if objs:
            await s3.delete_objects(Bucket=bucket, Delete={"Objects": objs})

    storage = S3Storage(
        internal_endpoint=endpoint,
        public_endpoint=None,
        bucket=bucket,
        access_key=access_key,
        secret_key=secret_key,
        region="us-east-1",
    )
    repo = PostgresTaskRepository(session_factory)
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    srt_text = _build_multi_cue_srt(3, cues_per_section=1, cue_duration_s=30)

    clock = _MutableClock(datetime(2026, 12, 15, 22, 0, tzinfo=UTC))
    reset_at = next_pacific_midnight_utc(clock())
    webhook_srv = _RecordingWebhookServer()

    scope = QuotaScope(project_group="default", model_group="google/gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        limits={scope: QuotaGroupLimit(rpm=None, tpm=1_000_000, rpd=100, max_inflight=4)},
        global_max_inflight=4,
        scarce_max_inflight=2,
    )

    async def _fast_sleep(_: float) -> None:
        return None

    def _make_pacer(holder_id: str) -> tuple[GlobalQuotaPacer, ModelCooldown]:
        cd = ModelCooldown(time_func=clock.unix_now)
        p = GlobalQuotaPacer(
            store=PostgresQuotaStore(session_factory=session_factory, clock=clock),
            policy=policy,
            cooldown=cd,
            holder_id=holder_id,
            clock=time.monotonic,
            wall_clock=clock.unix_now,
            sleep=_fast_sleep,
            heartbeat_interval_s=None,
        )
        return p, cd

    # --- Фаза 1: включены оптимизации (compact_transcript + unified_plan + paired_render)
    #     и отложенная очередь. Задача A уходит в WAITING_QUOTA после частичного чекпоинта. ---
    pacer1, cooldown1 = _make_pacer("rollback-phase-1")
    transport_wait = _ScriptedRollbackTransport(rpd_on={("render", "section:2")})
    http1 = build_openrouter_http_client(transport=transport_wait)
    sdk1 = openai.AsyncOpenAI(
        api_key="sk-or-ci-fake-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http1,
        max_retries=0,
    )
    llm1 = LlmClient(
        sdk1,
        cooldown1,
        pacer=pacer1,
        sleep=_fast_sleep,
        operation_deadline_s=15.0,
        max_attempts_required=2,
    )
    struct1 = GeminiStructurizer(
        gemini_client=llm1,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        compact_transcript=True,
        unified_plan=True,
        paired_render=True,
    )
    service1 = PipelineService(
        repository=repo,
        transcriber=_FixedTranscriber(srt_text),
        structurizer=struct1,
        audio_cutter=_StubCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook_srv.notifier,
        storage=storage,
        clock=clock,
        quota_defer_enabled=True,
        quota_pacer=pacer1,
    )
    worker1 = PipelineWorker(
        service=service1,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        webhook_notifier=webhook_srv.notifier,
    )

    def _make_test_app(worker_inst: PipelineWorker) -> Any:
        app = create_app()
        app.state.frames_provider_factory = None
        app.dependency_overrides[deps.get_repository] = lambda: repo
        app.dependency_overrides[deps.get_storage] = lambda: storage
        app.dependency_overrides[deps.get_work_dir] = lambda: work_dir
        app.dependency_overrides[deps.get_worker] = lambda: worker_inst
        return app

    app1 = _make_test_app(worker1)

    await worker1.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://test"
        ) as client1:
            resp_a = await client1.post(
                "/api/v1/tasks",
                files={"audio": ("waiting_lecture.mp3", b"audio-a", "audio/mpeg")},
            )
            assert resp_a.status_code == 200
            waiting_tid = resp_a.json()["task_id"]
        await worker1._queue.join()

        row_a = await repo.get(waiting_tid)
        assert row_a is not None
        assert row_a.status == TaskStatus.WAITING_QUOTA
        assert row_a.progress_pct > 0
        # Во время ожидания терминальный вебхук не отправлялся.
        assert webhook_srv.deliveries == []
    finally:
        await worker1.stop()
        await http1.aclose()
        await pacer1.aclose()

    # --- Фаза 2: сдвигаем время за сброс RPD; запускаем активную задачу B (останавливаемся
    #     посреди рендера) и откатываем профиль (quota_defer_enabled=False, флаги 17–21=False). ---
    clock.now = reset_at + timedelta(seconds=5)

    pacer_active, cooldown_active = _make_pacer("active-before-rollback")
    transport_active = _ScriptedRollbackTransport(rpd_on=set(), pause_on=("render", "section:1"))
    http_active = build_openrouter_http_client(transport=transport_active)
    sdk_active = openai.AsyncOpenAI(
        api_key="sk-or-ci-fake-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_active,
        max_retries=0,
    )
    llm_active = LlmClient(
        sdk_active,
        cooldown_active,
        pacer=pacer_active,
        sleep=_fast_sleep,
        operation_deadline_s=15.0,
        max_attempts_required=2,
    )
    struct_active = GeminiStructurizer(
        gemini_client=llm_active,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
    )
    service_active = PipelineService(
        repository=repo,
        transcriber=_FixedTranscriber(srt_text),
        structurizer=struct_active,
        audio_cutter=_StubCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook_srv.notifier,
        storage=storage,
        clock=clock,
        quota_defer_enabled=True,
        quota_pacer=pacer_active,
    )
    worker_active = PipelineWorker(
        service=service_active,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        webhook_notifier=webhook_srv.notifier,
    )
    app_active = _make_test_app(worker_active)

    # Откаченный воркер (флаги 17–21 выключены, приём новых отложенных задач выключен).
    pacer_rb, cooldown_rb = _make_pacer("rollback-worker")
    transport_rb = _ScriptedRollbackTransport(rpd_on=set())
    http_rb = build_openrouter_http_client(transport=transport_rb)
    sdk_rb = openai.AsyncOpenAI(
        api_key="sk-or-ci-fake-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=http_rb,
        max_retries=0,
    )
    llm_rb = LlmClient(
        sdk_rb,
        cooldown_rb,
        pacer=pacer_rb,
        sleep=_fast_sleep,
        operation_deadline_s=15.0,
        max_attempts_required=2,
    )
    struct_rb = GeminiStructurizer(
        gemini_client=llm_rb,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=Path("prompts"),
        effort_split="medium",
        effort_subsplit="medium",
        effort_render="medium",
        compact_transcript=False,
        unified_plan=False,
        paired_render=False,
        render_profile="flash",
    )
    service_rb = PipelineService(
        repository=repo,
        transcriber=_FixedTranscriber(srt_text),
        structurizer=struct_rb,
        audio_cutter=_StubCutter(),
        exporter=ObsidianExporter(),
        progress_plan_factory=ProgressPlan.for_audio,
        webhook_notifier=webhook_srv.notifier,
        storage=storage,
        clock=clock,
        quota_defer_enabled=False,
        quota_pacer=pacer_rb,
    )
    worker_rb = PipelineWorker(
        service=service_rb,
        concurrency=1,
        clock=clock,
        repository=repo,
        storage=storage,
        work_dir=work_dir,
        webhook_notifier=webhook_srv.notifier,
    )
    app_rb = _make_test_app(worker_rb)

    await worker_active.start()
    await worker_rb.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_active), base_url="http://test"
        ) as client_active:
            resp_b = await client_active.post(
                "/api/v1/tasks",
                files={"audio": ("active_lecture.mp3", b"audio-b", "audio/mpeg")},
            )
            assert resp_b.status_code == 200
            active_tid = resp_b.json()["task_id"]

        # Ждём, пока активная задача B окажется в середине оформления (раздел 1).
        await asyncio.wait_for(transport_active.pause_reached.wait(), timeout=10.0)

        # Пока B активна, откаченный воркер НЕ прерывает B, а подхватывает только ожидающую A!
        recovered = await worker_rb.recover_once()
        assert recovered == 1

        # Отпускаем активную задачу B и дожидаемся завершения обоих воркеров.
        transport_active.release_pause.set()
        await worker_active._queue.join()
        await worker_rb._queue.join()

        done_a = await repo.get(waiting_tid)
        done_b = await repo.get(active_tid)
        assert done_a is not None and done_a.status == TaskStatus.DONE
        assert done_b is not None and done_b.status == TaskStatus.DONE

        # Для каждой задачи — ровно один терминальный вебхук со статусом done.
        hooks_a = [h for h in webhook_srv.deliveries if h["task_id"] == waiting_tid]
        hooks_b = [h for h in webhook_srv.deliveries if h["task_id"] == active_tid]
        assert len(hooks_a) == 1 and hooks_a[0]["status"] == "done"
        assert len(hooks_b) == 1 and hooks_b[0]["status"] == "done"

        # Новая задача C при откате (quota_defer_enabled=False) при RPD немедленно
        # завершается одним FAILED (RATE_LIMIT) без постановки в WAITING_QUOTA.
        transport_rb.rpd_on.add(("split_topics", "lecture"))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_rb), base_url="http://test"
        ) as client_rb:
            resp_c = await client_rb.post(
                "/api/v1/tasks",
                files={"audio": ("post_rollback.mp3", b"audio-c", "audio/mpeg")},
            )
            assert resp_c.status_code == 200
            new_tid = resp_c.json()["task_id"]
        await worker_rb._queue.join()

        failed_c = await repo.get(new_tid)
        assert failed_c is not None
        assert failed_c.status == TaskStatus.FAILED
        assert failed_c.error_code == ErrorCode.RATE_LIMIT
        assert failed_c.defer_count == 0
        hooks_c = [h for h in webhook_srv.deliveries if h["task_id"] == new_tid]
        assert len(hooks_c) == 1 and hooks_c[0]["status"] == "failed"
    finally:
        transport_active.release_pause.set()
        await worker_active.stop()
        await worker_rb.stop()
        await http_active.aclose()
        await http_rb.aclose()
        await pacer_active.aclose()
        await pacer_rb.aclose()
        await webhook_srv.aclose()
        await engine.dispose()
