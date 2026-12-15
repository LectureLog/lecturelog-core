"""Unit-тесты бюджета входных токенов, суточного RPD, приоритетов и дробления (тикет 09)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import cv2
import httpx
import numpy as np
import openai
import pytest

from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.domain.exceptions import LlmCallError
from lecturelog.domain.ports import SlideImage
from lecturelog.domain.slides import SlideAsset
from lecturelog.infrastructure.frames.types import FramesTuning, Regime
from lecturelog.infrastructure.frames.vlm import classify_regimes, qc_frames
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.model_cooldown import ModelCooldown
from lecturelog.infrastructure.llm.quota_pacer import (
    AcquiredPermit,
    GlobalQuotaPacer,
    QuotaAcquireBlocked,
)
from lecturelog.infrastructure.llm.quota_store import InMemoryQuotaStore, next_pacific_midnight_utc
from lecturelog.infrastructure.llm.telemetry import (
    RouterTelemetryRegistry,
    bind_task_telemetry,
)
from lecturelog.infrastructure.slides.alignment.service import DocumentAlignmentService
from lecturelog.infrastructure.structurize.gemini_structurizer import GeminiStructurizer

_PACIFIC = ZoneInfo("America/Los_Angeles")


class _ManualClock:
    def __init__(self, start_epoch: float = 1_773_000_000.0) -> None:
        self.epoch = start_epoch
        self.mono = 1000.0
        self.slept: list[float] = []

    def wall(self) -> float:
        return self.epoch

    def monotonic(self) -> float:
        return self.mono

    def dt(self) -> datetime:
        return datetime.fromtimestamp(self.epoch, tz=UTC)

    async def sleep(self, seconds: float) -> None:
        s = max(0.0, float(seconds))
        self.slept.append(s)
        self.epoch += s
        self.mono += s


def _make_fake_resp(text: str, *, prompt_tokens: int = 120, completion_tokens: int = 30):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                native_finish_reason="STOP",
                error=None,
                message=SimpleNamespace(content=text),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            is_byok=True,
        ),
        error=None,
    )


@pytest.mark.asyncio
async def test_two_lectures_and_qc_priority_reservation_and_cancel_release():
    """Две лекции и опциональный QC при малом RPD:
    - лекция 1 резервирует обязательные запросы;
    - опциональный QC не съедает зарезервированный остаток;
    - новая лекция 2 при нехватке получает next_available_at;
    - после отмены лекции 1 её неиспользованный резерв освобождается для лекции 2.
    """
    clock = _ManualClock()
    store = InMemoryQuotaStore(clock=clock.dt)
    policy = QuotaPacingPolicy(
        default_project_group="proj-a",
        global_max_inflight=2,
        limits={
            QuotaScope("proj-a", "gemini-3.6-flash"): QuotaGroupLimit(
                rpm=60.0,
                tpm=50_000,
                rpd=5,
                production_rpd_reserve=1,
            ),
        },
        model_aliases={"google/gemini-3.6-flash-alias": "gemini-3.6-flash"},
        key_project_groups={"key-1": "proj-a", "key-2": "proj-a"},
    )
    cooldown = ModelCooldown(time_func=clock.wall, sleep_func=clock.sleep)
    telemetry = RouterTelemetryRegistry()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cooldown,
        telemetry=telemetry,
        permit_ttl_s=30.0,
        heartbeat_interval_s=None,
        clock=clock.monotonic,
        wall_clock=clock.wall,
        sleep=clock.sleep,
    )

    # Лекция 1 резервирует 4 обязательных запроса (остаётся 1 из 5).
    res1 = await pacer.reserve_task_budget(
        task_id="lecture-1",
        model="google/gemini-3.6-flash",
        required_requests=4,
        key_id="key-1",
    )
    assert res1.granted is True
    assert res1.reserved_requests == 4
    assert res1.available_requests == 1

    # Лекция 2 просит 3 обязательных запроса — не хватает, получает время следующей возможности.
    res2_denied = await pacer.reserve_task_budget(
        task_id="lecture-2",
        model="google/gemini-3.6-flash-alias",
        required_requests=3,
        key_id="key-2",
    )
    assert res2_denied.granted is False
    assert res2_denied.reason == "rpd_insufficient"
    assert res2_denied.next_available_at == next_pacific_midnight_utc(clock.dt())

    # Опциональный QC не может забрать остаток (1 запрос защищён production_rpd_reserve=1).
    qc_blocked = await pacer.acquire(
        ["google/gemini-3.6-flash"],
        task_id="qc-1",
        stage="frames_qc",
        priority="optional",
        wait_timeout_s=5.0,
    )
    assert isinstance(qc_blocked, QuotaAcquireBlocked)
    assert qc_blocked.reason == "rpd_reserved_for_required"
    assert qc_blocked.quota_source == "local_forecast"

    # Лекция 1 выполняет 1 запрос из своего резерва (остаётся 3 в резерве, 1 использован).
    lease1 = await pacer.acquire(
        ["google/gemini-3.6-flash"],
        task_id="lecture-1",
        stage="render",
        priority="required",
        estimated_input_tokens=1000,
    )
    assert isinstance(lease1, AcquiredPermit)
    assert lease1.daily_requests_used == 1
    await pacer.release(lease1, outcome="ok", actual_input_tokens=850)

    # Лекция 1 отменена — освобождает 3 неиспользованных резервных запроса.
    released = await pacer.release_task_reservation(task_id="lecture-1")
    assert released == 3

    # Теперь лекция 2 успешно резервирует 3 обязательных запроса (1 использован + 3 резерв <= 5).
    res2_ok = await pacer.reserve_task_budget(
        task_id="lecture-2",
        model="google/gemini-3.6-flash-alias",
        required_requests=3,
        key_id="key-2",
    )
    assert res2_ok.granted is True
    assert res2_ok.reserved_requests == 3

    snap = await pacer.diagnostics_snapshot_async()
    assert snap.estimated_input_tokens_total == 1000
    assert snap.reconciled_input_tokens_total == 850
    scope_diag = snap.local_budget_by_scope["proj-a::gemini-3.6-flash"]
    assert scope_diag["local_forecast"]["daily_requests_used"] == 1
    assert scope_diag["local_forecast"]["daily_requests_reserved"] == 3
    assert scope_diag["local_forecast"]["tpm_window_used"] == 850


@pytest.mark.asyncio
async def test_required_waiter_preempts_optional_waiter_in_pacer_queue():
    """В очереди диспетчера обязательный запрос обслуживается раньше опционального."""
    clock = _ManualClock()
    store = InMemoryQuotaStore(clock=clock.dt)
    policy = QuotaPacingPolicy(
        default_project_group="proj-prio",
        global_max_inflight=1,
        limits={
            QuotaScope("proj-prio", "gemini-3.6-flash"): QuotaGroupLimit(
                rpm=600.0, tpm=100_000, rpd=100
            )
        },
    )
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=ModelCooldown(time_func=clock.wall, sleep_func=clock.sleep),
        permit_ttl_s=30.0,
        heartbeat_interval_s=None,
        poll_interval_s=0.01,
        clock=clock.monotonic,
        wall_clock=clock.wall,
        sleep=clock.sleep,
    )
    first = await pacer.acquire(["google/gemini-3.6-flash"], task_id="holder", priority="required")
    assert isinstance(first, AcquiredPermit)

    order: list[str] = []

    async def _run(name: str, priority: str) -> None:
        res = await pacer.acquire(["google/gemini-3.6-flash"], task_id=name, priority=priority)
        assert isinstance(res, AcquiredPermit)
        order.append(name)
        await pacer.release(res, outcome="ok")

    # Опциональный встал в очередь первым, обязательный — вторым.
    t_opt = asyncio.create_task(_run("optional-qc", "optional"))
    await asyncio.sleep(0.02)
    t_req = asyncio.create_task(_run("required-render", "required"))
    await asyncio.sleep(0.02)

    await pacer.release(first, outcome="ok")
    await asyncio.gather(t_opt, t_req)

    assert order == ["required-render", "optional-qc"]


@pytest.mark.asyncio
async def test_llm_client_tpm_oversized_fails_immediately_and_reconciles_usage():
    """Запрос больше 80% TPM немедленно даёт LlmCallError(outcome='tpm_oversized') без ожидания;
    успешный запрос сверяет прогноз с фактическим usage, а неопределённый таймаут сохраняет оценку.
    """
    clock = _ManualClock()
    store = InMemoryQuotaStore(clock=clock.dt)
    # TPM=1000 -> эффективный предел с 20% запасом = 800.
    policy = QuotaPacingPolicy(
        default_project_group="proj-tpm",
        tpm_utilization=0.8,
        global_max_inflight=2,
        limits={
            QuotaScope("proj-tpm", "gemini-3.6-flash"): QuotaGroupLimit(rpm=60.0, tpm=1000, rpd=10)
        },
    )
    cooldown = ModelCooldown(time_func=clock.wall, sleep_func=clock.sleep)
    telemetry = RouterTelemetryRegistry()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cooldown,
        telemetry=telemetry,
        permit_ttl_s=30.0,
        heartbeat_interval_s=None,
        clock=clock.monotonic,
        wall_clock=clock.wall,
        sleep=clock.sleep,
    )

    calls = 0

    async def _create(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return _make_fake_resp("ok", prompt_tokens=150, completion_tokens=10)
        raise TimeoutError("read timeout")

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
    llm = LlmClient(
        fake_openai,
        cooldown,
        pacer=pacer,
        telemetry=telemetry,
        clock=clock.monotonic,
        sleep=clock.sleep,
        max_attempts_required=1,
    )

    with bind_task_telemetry("task-oversized", telemetry):
        # 1) Слишком большой запрос (> 800 токенов) падает сразу без HTTP-вызова и без сна.
        with pytest.raises(LlmCallError) as exc_info:
            await llm.call("слово " * 1000, models=["google/gemini-3.6-flash"], stage="render")
        assert exc_info.value.outcome == "tpm_oversized"
        assert exc_info.value.attempts_used == 0
        assert calls == 0
        assert clock.slept == []

        # 2) Обычный запрос: сверяется с actual_input_tokens=150.
        out = await llm.call("короткий запрос", models=["google/gemini-3.6-flash"], stage="render")
        assert out == "ok"
        budget = await pacer.budget_snapshot(model="google/gemini-3.6-flash")
        assert budget.tpm_window_used == 150
        assert budget.daily_requests_used == 1

        # 3) Неопределённый исход (TimeoutError): оценка НЕ обнуляется и RPD НЕ откатывается.
        with pytest.raises(LlmCallError) as err_timeout:
            await llm.call("запрос с таймаутом", models=["google/gemini-3.6-flash"], stage="render")
        assert err_timeout.value.indeterminate is True
        budget_after = await pacer.budget_snapshot(model="google/gemini-3.6-flash")
        assert budget_after.tpm_window_used > 150
        assert budget_after.daily_requests_used == 2

    summary = telemetry.summary_for("task-oversized")
    # Разделение фактических попыток, локального прогноза и сигналов провайдера.
    assert summary.router_http_attempts == 2
    assert summary.prompt_tokens == 150
    assert summary.estimated_input_tokens > 0
    assert summary.local_budget_blocks >= 1
    metrics_names = {s["metric"] for s in telemetry.metrics_snapshot().series()}
    assert "router_http_attempts_total" in metrics_names
    assert "quota_local_estimated_input_tokens_total" in metrics_names
    assert "quota_local_budget_blocks_total" in metrics_names


@pytest.mark.asyncio
async def test_429_unknown_with_previous_rpd_blocks_until_pacific_midnight():
    """Если финальный 429 без явной причины (unknown), но в previous_errors есть PerDay —
    включается суточная блокировка до полуночи Pacific, и поздний короткий отказ её не стирает.
    """
    clock = _ManualClock(start_epoch=1_700_000_000.0)
    store = InMemoryQuotaStore(clock=clock.dt)
    policy = QuotaPacingPolicy(
        default_project_group="proj-rpd",
        limits={QuotaScope("proj-rpd", "gemini-3.6-flash"): QuotaGroupLimit(rpm=60.0, rpd=100)},
    )
    cooldown = ModelCooldown(time_func=clock.wall, sleep_func=clock.sleep)
    telemetry = RouterTelemetryRegistry()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cooldown,
        telemetry=telemetry,
        permit_ttl_s=30.0,
        heartbeat_interval_s=None,
        clock=clock.monotonic,
        wall_clock=clock.wall,
        sleep=clock.sleep,
    )

    prev_rpd_raw = json.dumps(
        {
            "error": {
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                        ],
                    }
                ]
            }
        }
    )
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp_429 = httpx.Response(
        429,
        request=req,
        json={
            "error": {
                "code": 429,
                "message": "Rate limit exceeded",
                "metadata": {
                    "raw": "rate limited",
                    "provider_name": "Google AI Studio",
                    "previous_errors": [
                        {
                            "code": 429,
                            "provider_name": "Google AI Studio",
                            "raw": prev_rpd_raw,
                        }
                    ],
                },
            }
        },
    )
    err_429 = openai.RateLimitError("429", response=resp_429, body=resp_429.json())

    async def _create(**kwargs):
        raise err_429

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
    llm = LlmClient(
        fake_openai,
        cooldown,
        pacer=pacer,
        telemetry=telemetry,
        clock=clock.monotonic,
        sleep=clock.sleep,
        operation_deadline_s=120.0,
    )

    with (
        bind_task_telemetry("task-prev-rpd", telemetry),
        pytest.raises(LlmCallError) as exc_info,
    ):
        await llm.call("q", models=["google/gemini-3.6-flash"], stage="render")

    assert exc_info.value.outcome == "quota_blocked"
    assert exc_info.value.quota_kind == "rpd"
    assert exc_info.value.next_available_at is not None

    # Попытка записать короткий RPM-блок поверх RPD не сокращает суточную блокировку.
    short_until = clock.dt() + timedelta(seconds=15)
    effective = await pacer.record_block(
        model="google/gemini-3.6-flash",
        blocked_until=short_until,
        kind="rpm",
    )
    assert effective > short_until + timedelta(hours=1)
    budget = await pacer.budget_snapshot(model="google/gemini-3.6-flash")
    assert budget.daily_provider_exhausted_until is not None
    assert budget.daily_provider_exhausted_until > short_until + timedelta(hours=1)


@pytest.mark.asyncio
async def test_vlm_classify_and_qc_split_batch_once_under_tpm(tmp_path: Path):
    """VLM classify_regimes и qc_frames делят батч на 1 уровень по границам кадров под окном TPM."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "frames_classify_v1.md").write_text("Classify frames", encoding="utf-8")
    (prompts_dir / "frames_qc_v1.md").write_text("QC frames", encoding="utf-8")

    # 4 маленьких кадра (каждый ~258 токенов -> батч 4 кадра > 1000, но 2 половины по 2 <= 900).
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    regimes = [Regime(start_s=i * 10.0, end_s=(i + 1) * 10.0, kind="slides") for i in range(4)]
    rep_frames = [frame.copy() for _ in range(4)]

    classify_calls: list[int] = []

    class _FakeVlmLlm:
        def effective_tpm_for(self, models: list[str]) -> int:
            return 700  # 4 кадра (~1060 tok) > 700, 2 кадра (~540 tok) <= 700.

        async def call(self, prompt, models, images=None, **kwargs):
            n = len(images or [])
            classify_calls.append(n)
            return json.dumps(
                {
                    "results": [
                        {"idx": i + 1, "type": "slides", "keep": True, "caption": f"c{i + 1}"}
                        for i in range(n)
                    ]
                }
            )

    out_regimes = await classify_regimes(
        llm=_FakeVlmLlm(),
        models=["google/gemini-3.5-flash-lite"],
        effort="low",
        regimes=regimes,
        rep_frames=rep_frames,
        micro_rate=[0.0] * 4,
        tuning=FramesTuning(vlm_batch=4),
        prompts_dir=prompts_dir,
    )
    assert len(out_regimes) == 4
    assert classify_calls == [2, 2]

    # То же для qc_frames: 4 кадра -> 2 вызова по 2 кадра, подписи сохранены.
    slide_items: list[SlideImage] = []
    for i in range(4):
        p = tmp_path / f"f{i}.jpg"
        cv2.imwrite(str(p), frame)
        slide_items.append(SlideImage(path=p, timestamp=float(i * 10)))

    qc_calls: list[int] = []

    class _FakeQcLlm(_FakeVlmLlm):
        async def call(self, prompt, models, images=None, **kwargs):
            n = len(images or [])
            qc_calls.append(n)
            return json.dumps(
                {
                    "results": [
                        {"idx": i + 1, "keep": True, "caption": f"cap-{len(qc_calls)}-{i + 1}"}
                        for i in range(n)
                    ]
                }
            )

    out_qc = await qc_frames(
        llm=_FakeQcLlm(),
        models=["google/gemini-3.5-flash-lite"],
        effort="low",
        items=slide_items,
        srt_text_at=lambda _ts: "реплика",
        tuning=FramesTuning(vlm_batch=4),
        prompts_dir=prompts_dir,
    )
    assert qc_calls == [2, 2]
    assert [item.caption for item in out_qc] == ["cap-1-1", "cap-1-2", "cap-2-1", "cap-2-2"]


@pytest.mark.asyncio
async def test_slide_catalog_splits_batch_once_under_tpm(tmp_path: Path):
    """DocumentAlignmentService._catalog делит батч слайдов на 1 уровень при превышении TPM."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "document_slide_catalog_v3.md").write_text("Catalog slides", encoding="utf-8")

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    assets: list[SlideAsset] = []
    for num in (1, 2, 3, 4):
        p = tmp_path / f"slide_{num}.png"
        cv2.imwrite(str(p), img)
        assets.append(
            SlideAsset(
                slide_num=num,
                path=p,
                origin="document",
                extracted_text=f"Slide {num}",
                native_text_quality="good",
            )
        )

    call_sizes: list[int] = []

    class _FakeCatalogLlm:
        def effective_tpm_for(self, models: list[str]) -> int:
            return 1400  # 4 слайда + JSON-схема > 1400, 2 слайда + JSON-схема <= 1400.

        async def call(self, prompt, models, images=None, **kwargs):
            n = len(images or [])
            call_sizes.append(n)
            # Извлекаем список slide_num из хвоста промпта.
            marker = "slide_num в порядке изображений: "
            nums = json.loads(prompt.split(marker, 1)[1].splitlines()[0])
            return json.dumps(
                {
                    "slides": [
                        {
                            "slide_num": sn,
                            "role": "content",
                            "title": f"Title {sn}",
                            "visible_text": f"Text {sn}",
                            "source_concepts": [f"concept-{sn}"],
                            "transcript_language_terms": [],
                            "visual_summary": "",
                            "formulas": [],
                            "proper_nouns": [],
                        }
                        for sn in nums
                    ]
                }
            )

    svc = DocumentAlignmentService(
        llm=_FakeCatalogLlm(),  # type: ignore[arg-type]
        catalog_models=["google/gemini-3.6-flash"],
        prompts_dir=prompts_dir,
    )
    entries, verified = await svc._catalog(assets, on_usage=None)
    assert call_sizes == [2, 2]
    assert verified == {1, 2, 3, 4}
    assert sorted(entries.keys()) == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_qc_frames_split_batch_avoids_dup_group_collision(tmp_path: Path):
    """При дроблении qc_frames на 2 подгруппы одинаковый dup_group=1 не коллизирует."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "frames_qc_v1.md").write_text("QC frames", encoding="utf-8")

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    slide_items: list[SlideImage] = []
    for i in range(4):
        p = tmp_path / f"dup_f{i}.jpg"
        cv2.imwrite(str(p), frame)
        slide_items.append(SlideImage(path=p, timestamp=float(i * 10)))

    part_calls = 0

    class _FakeDupQcLlm:
        def effective_tpm_for(self, models: list[str]) -> int:
            return 700  # 4 кадра > 700, 2 кадра <= 700.

        async def call(self, prompt, models, images=None, **kwargs):
            nonlocal part_calls
            part_calls += 1
            return json.dumps(
                {
                    "results": [
                        {
                            "idx": 1,
                            "keep": True,
                            "dup_group": 1,
                            "caption": f"part{part_calls}-first",
                        },
                        {
                            "idx": 2,
                            "keep": True,
                            "dup_group": 1,
                            "caption": f"part{part_calls}-dup",
                        },
                    ]
                }
            )

    out_qc = await qc_frames(
        llm=_FakeDupQcLlm(),
        models=["google/gemini-3.5-flash-lite"],
        effort="low",
        items=slide_items,
        srt_text_at=lambda _ts: "реплика",
        tuning=FramesTuning(vlm_batch=4),
        prompts_dir=prompts_dir,
    )
    assert part_calls == 2
    assert [item.caption for item in out_qc] == ["part1-first", "part2-first"]


@pytest.mark.asyncio
async def test_http_429_rpm_with_previous_errors_per_day_blocks_until_pacific_midnight():
    """429 RPM с коротким retryDelay + PerDay в previous_errors -> блок RPD до полуночи Pacific."""
    clock = _ManualClock(start_epoch=datetime(2026, 5, 20, 12, 0, tzinfo=_PACIFIC).timestamp())
    store = InMemoryQuotaStore(clock=clock.dt)
    policy = QuotaPacingPolicy(
        default_project_group="proj-rpm-prev",
        limits={
            QuotaScope("proj-rpm-prev", "gemini-3.6-flash"): QuotaGroupLimit(
                rpm=60.0, tpm=100_000, rpd=100
            )
        },
    )
    cooldown = ModelCooldown(time_func=clock.wall, sleep_func=clock.sleep)
    telemetry = RouterTelemetryRegistry()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cooldown,
        telemetry=telemetry,
        permit_ttl_s=30.0,
        heartbeat_interval_s=None,
        clock=clock.monotonic,
        wall_clock=clock.wall,
        sleep=clock.sleep,
    )

    rpm_raw = json.dumps(
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                            }
                        ],
                    },
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "15s"},
                ],
            }
        }
    )
    prev_rpd_raw = json.dumps(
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
                            }
                        ],
                    }
                ],
            }
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": 429,
                    "message": "Provider returned error",
                    "metadata": {
                        "raw": rpm_raw,
                        "provider_name": "Google AI Studio",
                        "previous_errors": [
                            {
                                "code": 429,
                                "provider_name": "Google AI Studio",
                                "raw": prev_rpd_raw,
                            }
                        ],
                    },
                }
            },
        )

    sdk = openai.AsyncOpenAI(
        api_key="sk-test",
        base_url="https://openrouter.ai/api/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    llm = LlmClient(
        sdk,
        cooldown,
        operation_deadline_s=60.0,
        clock=clock.monotonic,
        sleep=clock.sleep,
        telemetry=telemetry,
        pacer=pacer,
    )
    try:
        with bind_task_telemetry("task-rpm-prev-rpd", telemetry), pytest.raises(LlmCallError) as ei:
            await llm.call("hello", models=["google/gemini-3.6-flash"])
    finally:
        await sdk.close()

    assert ei.value.outcome == "quota_blocked"
    assert ei.value.quota_kind == "rpd"

    expected_midnight = next_pacific_midnight_utc(clock.dt())
    cd_block = await cooldown.next_available(["google/gemini-3.6-flash"])
    assert cd_block is not None
    assert cd_block.kind == "rpd"
    assert abs(cd_block.blocked_until - expected_midnight.timestamp()) <= 2.0

    budget = await pacer.budget_snapshot(model="google/gemini-3.6-flash")
    assert budget.daily_provider_exhausted_until is not None
    assert abs((budget.daily_provider_exhausted_until - expected_midnight).total_seconds()) <= 2.0


@pytest.mark.asyncio
async def test_structurizer_reserves_budget_prioritizes_required_and_releases_on_cancel_and_error(
    tmp_path: Path,
):
    """GeminiStructurizer резервирует RPD до рендера и освобождает резерв в finally."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "split_topics_v1.md").write_text("Split topics", encoding="utf-8")
    (prompts_dir / "split_v1.md").write_text("Subsplit topic", encoding="utf-8")
    (prompts_dir / "section_v1.md").write_text("Render {title} ({start}-{end})", encoding="utf-8")

    srt_path = tmp_path / "lecture.srt"
    srt_path.write_text(
        "1\n00:00:00,000 --> 00:00:10,000\nПервая реплика.\n\n"
        "2\n00:00:10,000 --> 00:00:20,000\nВторая реплика.\n\n"
        "3\n00:00:20,000 --> 00:00:30,000\nТретья реплика.\n",
        encoding="utf-8",
    )

    clock = _ManualClock()
    store = InMemoryQuotaStore(clock=clock.dt)
    policy = QuotaPacingPolicy(
        default_project_group="proj-struct",
        global_max_inflight=4,
        limits={
            QuotaScope("proj-struct", "gemini-3.6-flash"): QuotaGroupLimit(
                rpm=600.0,
                tpm=200_000,
                rpd=5,
                production_rpd_reserve=1,
            )
        },
    )
    cooldown = ModelCooldown(time_func=clock.wall, sleep_func=clock.sleep)
    telemetry = RouterTelemetryRegistry()
    pacer = GlobalQuotaPacer(
        store=store,
        policy=policy,
        cooldown=cooldown,
        telemetry=telemetry,
        permit_ttl_s=30.0,
        heartbeat_interval_s=None,
        clock=clock.monotonic,
        wall_clock=clock.wall,
        sleep=clock.sleep,
    )

    render_entered = asyncio.Event()
    release_render = asyncio.Event()
    fail_on_render = False
    http_calls = 0

    class _FakeSdk:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **kwargs):
            nonlocal http_calls
            http_calls += 1
            messages = kwargs["messages"]
            prompt = messages[0]["content"]
            if prompt.startswith("Split topics"):
                content = json.dumps([{"title": "Тема 1", "start": "00:00:00", "end": "00:00:30"}])
            elif prompt.startswith("Subsplit topic"):
                content = json.dumps(
                    [
                        {"title": "Раздел 1", "start": "00:00:00", "end": "00:00:10"},
                        {"title": "Раздел 2", "start": "00:00:10", "end": "00:00:20"},
                        {"title": "Раздел 3", "start": "00:00:20", "end": "00:00:30"},
                    ]
                )
            else:
                if fail_on_render:
                    raise RuntimeError("boom during render")
                render_entered.set()
                await release_render.wait()
                content = "Готовый конспект раздела."
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=40,
                    total_tokens=140,
                    is_byok=True,
                    cost=0.0,
                ),
            )

    llm = LlmClient(
        _FakeSdk(),  # type: ignore[arg-type]
        cooldown,
        operation_deadline_s=60.0,
        clock=clock.monotonic,
        sleep=clock.sleep,
        telemetry=telemetry,
        pacer=pacer,
    )
    structurizer = GeminiStructurizer(
        gemini_client=llm,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=prompts_dir,
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
    )

    async def _run_lecture(task_id: str, out_sub: str):
        with bind_task_telemetry(task_id, telemetry):
            return await structurizer.structurize(
                srt_path=srt_path,
                output_dir=tmp_path / out_sub,
            )

    # Лекция 1 запускается: split (1) + subsplit (1) + 3 render = 5 RPD.
    task1 = asyncio.create_task(_run_lecture("lecture-1", "out1"))
    await asyncio.wait_for(render_entered.wait(), timeout=2.0)

    # Во время первого render: 2 запроса уже выполнены + 1 в полёте + 2 зарезервированы = 5 RPD.
    snap = await pacer.diagnostics_snapshot_async()
    scope_forecast = snap.local_budget_by_scope["proj-struct::gemini-3.6-flash"]["local_forecast"]
    assert scope_forecast["daily_requests_used"] == 3
    assert scope_forecast["daily_requests_reserved"] == 2

    # Опциональный QC не может забрать бюджет у обязательной задачи и получает quota_scope.
    qc_res = await pacer.acquire(
        ["google/gemini-3.6-flash"],
        task_id="qc-optional",
        stage="frames_qc",
        priority="optional",
        wait_timeout_s=1.0,
    )
    assert isinstance(qc_res, QuotaAcquireBlocked)
    assert qc_res.reason in ("rpd_exhausted", "rpd_reserved_for_required")
    assert qc_res.quota_scope == "proj-struct::gemini-3.6-flash"

    # Новая задача (lecture-2) отклоняется на резервировании ДО HTTP-вызова с next_available_at.
    calls_before_lecture2 = http_calls
    with pytest.raises(LlmCallError) as ei_new:
        await _run_lecture("lecture-2", "out2")
    assert http_calls == calls_before_lecture2
    assert ei_new.value.outcome == "quota_blocked"
    assert ei_new.value.quota_kind == "rpd_exhausted"
    assert ei_new.value.next_available_at == pytest.approx(
        next_pacific_midnight_utc(clock.dt()).timestamp(), abs=1.0
    )

    # Отмена лекции 1 гарантированно освобождает неиспользованный резерв в finally.
    task1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task1

    snap_after_cancel = await pacer.diagnostics_snapshot_async()
    forecast_after_cancel = snap_after_cancel.local_budget_by_scope[
        "proj-struct::gemini-3.6-flash"
    ]["local_forecast"]
    assert forecast_after_cancel["daily_requests_reserved"] == 0

    # Проверка освобождения резерва при ошибке во время render (на новом pacer с RPD=5).
    store2 = InMemoryQuotaStore(clock=clock.dt)
    pacer2 = GlobalQuotaPacer(
        store=store2,
        policy=policy,
        cooldown=ModelCooldown(time_func=clock.wall, sleep_func=clock.sleep),
        telemetry=telemetry,
        permit_ttl_s=30.0,
        heartbeat_interval_s=None,
        clock=clock.monotonic,
        wall_clock=clock.wall,
        sleep=clock.sleep,
    )
    fail_on_render = True
    llm2 = LlmClient(
        _FakeSdk(),  # type: ignore[arg-type]
        ModelCooldown(time_func=clock.wall, sleep_func=clock.sleep),
        operation_deadline_s=60.0,
        clock=clock.monotonic,
        sleep=clock.sleep,
        telemetry=telemetry,
        pacer=pacer2,
    )
    structurizer2 = GeminiStructurizer(
        gemini_client=llm2,
        split_models=["google/gemini-3.6-flash"],
        subsplit_models=["google/gemini-3.6-flash"],
        render_models=["google/gemini-3.6-flash"],
        concurrency_subsplit=1,
        concurrency_render=1,
        prompts_dir=prompts_dir,
        effort_split="low",
        effort_subsplit="low",
        effort_render="low",
    )
    with bind_task_telemetry("lecture-err", telemetry), pytest.raises(RuntimeError, match="boom"):
        await structurizer2.structurize(srt_path=srt_path, output_dir=tmp_path / "out_err")

    snap_after_err = await pacer2.diagnostics_snapshot_async()
    forecast_after_err = snap_after_err.local_budget_by_scope["proj-struct::gemini-3.6-flash"][
        "local_forecast"
    ]
    assert forecast_after_err["daily_requests_reserved"] == 0


@pytest.mark.asyncio
async def test_reserve_task_budget_ignores_transient_blocks_and_blocks_on_rpd() -> None:
    """Короткие rpm/upstream_5xx блокировки не отклоняют суточный резерв, а rpd — отклоняет."""
    from datetime import UTC, datetime, timedelta

    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from lecturelog.infrastructure.llm.quota_store import PostgresQuotaStore
    from lecturelog.infrastructure.persistence.orm import Base

    now = datetime(2026, 12, 15, 18, 0, tzinfo=UTC)
    scope = QuotaScope(project_group="proj-transient", model_group="gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        default_project_group="proj-transient",
        rpm_utilization=1.0,
        tpm_utilization=0.8,
        global_max_inflight=2,
        limits={
            scope: QuotaGroupLimit(rpm=10, tpm=100_000, rpd=10, max_inflight=2),
        },
    )

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    try:
        stores = [
            InMemoryQuotaStore(clock=lambda: now),
            PostgresQuotaStore(session_factory, clock=lambda: now),
        ]
        for store in stores:
            # Короткий 429 RPM не должен мешать суточному резервированию.
            await store.record_block(
                scope=scope,
                kind="rpm",
                blocked_until=now + timedelta(seconds=20),
                now=now,
            )
            dec_rpm = await store.reserve_task_budget(
                task_id="task-rpm",
                scope=scope,
                required_requests=3,
                policy=policy,
                now=now,
            )
            assert dec_rpm.granted is True
            assert dec_rpm.reserved_requests == 3

            # Временная перегрузка 503 (overload) тоже не должна давать rpd_exhausted.
            for _ in range(3):
                await store.record_overload(
                    scope=scope,
                    threshold=3,
                    cooldown_s=30.0,
                    now=now,
                )
            dec_503 = await store.reserve_task_budget(
                task_id="task-503",
                scope=scope,
                required_requests=2,
                policy=policy,
                now=now,
            )
            assert dec_503.granted is True
            assert dec_503.reserved_requests == 2

            # Подтверждённый суточный 429 RPD обязан отклонить резерв.
            rpd_until = now + timedelta(hours=6)
            await store.record_block(
                scope=scope,
                kind="rpd",
                blocked_until=rpd_until,
                now=now,
            )
            dec_rpd = await store.reserve_task_budget(
                task_id="task-rpd",
                scope=scope,
                required_requests=1,
                policy=policy,
                now=now,
            )
            assert dec_rpd.granted is False
            assert dec_rpd.reason == "blocked"
            assert dec_rpd.next_available_at == rpd_until
    finally:
        await engine.dispose()
