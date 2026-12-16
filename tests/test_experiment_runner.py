"""Тесты воспроизводимого стенда сравнительных прогонов (тикет 24)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from lecturelog.benchmarks.experiment_runner import (
    BudgetLimits,
    ExperimentConfig,
    LectureInputSpec,
    LiveRunBlockedError,
    SeriesBudgetQuotaStore,
    VariantConfig,
    build_comparison_report,
    compute_render_section_cache_key,
    export_blind_judge_bundles,
    render_comparison_report_markdown,
    run_experiment,
)
from lecturelog.config.quota_policy import QuotaGroupLimit, QuotaPacingPolicy, QuotaScope
from lecturelog.infrastructure.llm.byok_preflight import (
    ModelPreflightResult,
    OpenRouterKeyStatus,
    PreflightReport,
)
from lecturelog.infrastructure.llm.quota_store import InMemoryQuotaStore


@pytest.mark.asyncio
async def test_series_budget_store_stops_before_exceeding_request_reserve():
    inner = InMemoryQuotaStore()
    limits = BudgetLimits(
        max_requests=5,
        reserve_requests=2,  # доступный потолок = 3
        max_input_tokens=100_000,
        reserve_input_tokens=0,
    )
    store = SeriesBudgetQuotaStore(inner, limits=limits)
    scope = QuotaScope(project_group="default", model_group="google/gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        limits={scope: QuotaGroupLimit(rpm=60, tpm=1_000_000, rpd=100)},
        global_max_inflight=2,
        scarce_max_inflight=1,
    )
    now = datetime(2026, 12, 15, 12, 0, 0, tzinfo=UTC)

    for idx in range(3):
        decision = await store.try_acquire(
            scope=scope,
            model="google/gemini-3.6-flash",
            holder_id="runner-1",
            policy=policy,
            permit_ttl_s=30.0,
            task_id=f"task-{idx}",
            stage="render",
            estimated_input_tokens=500,
            now=now,
        )
        assert decision.granted is True
        assert decision.permit is not None
        await store.release_permit(
            decision.permit.permit_id,
            holder_id="runner-1",
            outcome="ok",
            actual_input_tokens=600,
            now=now,
        )

    assert store.used_requests == 3
    assert store.used_input_tokens == 1800

    # 4-я попытка нарушила бы резерв (5 - 2 = 3) -> должна быть остановлена ДО выдачи разрешения.
    blocked = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="runner-1",
        policy=policy,
        permit_ttl_s=30.0,
        task_id="task-3",
        stage="render",
        estimated_input_tokens=500,
        now=now,
    )
    assert blocked.granted is False
    assert blocked.reason == "rpd_exhausted"
    assert store.budget_exhausted is True
    assert store.used_requests == 3


@pytest.mark.asyncio
async def test_series_budget_store_stops_before_exceeding_input_token_reserve():
    inner = InMemoryQuotaStore()
    limits = BudgetLimits(
        max_requests=20,
        reserve_requests=0,
        max_input_tokens=2000,
        reserve_input_tokens=500,  # доступный потолок = 1500
    )
    store = SeriesBudgetQuotaStore(inner, limits=limits)
    scope = QuotaScope(project_group="default", model_group="google/gemini-3.6-flash")
    policy = QuotaPacingPolicy(
        limits={scope: QuotaGroupLimit(rpm=60, tpm=1_000_000, rpd=100)},
        global_max_inflight=2,
        scarce_max_inflight=1,
    )
    now = datetime(2026, 12, 15, 12, 0, 0, tzinfo=UTC)

    d1 = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="runner-1",
        policy=policy,
        permit_ttl_s=30.0,
        task_id="t1",
        stage="split",
        estimated_input_tokens=1000,
        now=now,
    )
    assert d1.granted is True
    assert d1.permit is not None
    await store.release_permit(
        d1.permit.permit_id,
        holder_id="runner-1",
        outcome="ok",
        actual_input_tokens=1100,
        now=now,
    )

    # Следующий запрос на 500 токенов превысит 1500 (1100 + 500 = 1600 > 1500).
    d2 = await store.try_acquire(
        scope=scope,
        model="google/gemini-3.6-flash",
        holder_id="runner-1",
        policy=policy,
        permit_ttl_s=30.0,
        task_id="t2",
        stage="render",
        estimated_input_tokens=500,
        now=now,
    )
    assert d2.granted is False
    assert store.budget_exhausted is True
    assert "input_tokens" in (store.exhausted_reason or "")
    assert store.used_input_tokens == 1100


def test_experiment_config_defaults_offline_and_blocks_holdout(tmp_path: Path):
    srt = tmp_path / "sample.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:05,000\nПривет.\n", encoding="utf-8")

    cfg = ExperimentConfig(
        experiment_id="exp-01",
        stage="full",
        output_dir=tmp_path / "out",
        lectures=[LectureInputSpec(lecture_id="dev-demo", split="development", srt_path=srt)],
        variants=[
            VariantConfig(name="control_flash", role="control"),
            VariantConfig(name="exp_compact", role="experiment", compact_transcript=True),
        ],
    )
    assert cfg.execution_mode == "mock"
    assert cfg.allow_live is False
    assert cfg.cache_mode == "cold"

    with pytest.raises(ValueError, match="holdout"):
        ExperimentConfig(
            experiment_id="exp-bad",
            stage="full",
            output_dir=tmp_path / "out",
            lectures=[
                LectureInputSpec(
                    lecture_id="compilers-riscv-leak",
                    split="development",
                    srt_path=srt,
                )
            ],
            variants=[
                VariantConfig(name="control", role="control"),
                VariantConfig(name="exp", role="experiment"),
            ],
        )


_SAMPLE_SRT = """\
1
00:00:00,000 --> 00:01:30,000
Сегодня разберём алгоритмы сортировки и базовую асимптотику O(n log n).

2
00:01:30,000 --> 00:03:00,000
Быстрая сортировка работает в среднем за O(n log n), но в худшем случае не быстрее O(n^2).

3
00:03:00,000 --> 00:04:30,000
Сортировка слиянием гарантирует O(n log n) всегда, однако требует O(n) дополнительной памяти.
"""


@pytest.mark.asyncio
async def test_full_path_mock_comparison_runs_real_core_components_without_network(tmp_path: Path):
    srt = tmp_path / "lecture.srt"
    srt.write_text(_SAMPLE_SRT, encoding="utf-8")

    cfg = ExperimentConfig(
        experiment_id="exp-full-01",
        stage="full",
        execution_mode="mock",
        output_dir=tmp_path / "exp_out",
        lectures=[LectureInputSpec(lecture_id="dev-sort", split="development", srt_path=srt)],
        variants=[
            VariantConfig(name="control_flash", role="control", compact_transcript=False),
            VariantConfig(name="exp_compact", role="experiment", compact_transcript=True),
        ],
    )

    state = await run_experiment(cfg)
    assert state.series_status == "completed"
    assert len(state.runs) == 2

    by_variant = {r.variant_name: r for r in state.runs}
    ctrl = by_variant["control_flash"]
    exp = by_variant["exp_compact"]

    assert ctrl.status == "completed"
    assert exp.status == "completed"
    assert ctrl.measurement_kind == "mock"
    assert exp.measurement_kind == "mock"
    assert ctrl.input_checksums == exp.input_checksums
    assert "transcript_srt" in ctrl.input_checksums
    assert ctrl.git_revision
    assert ctrl.prompt_versions != exp.prompt_versions  # raw vs compact prompts
    assert ctrl.cache_namespace != exp.cache_namespace
    assert ctrl.metrics.router_http_attempts >= 3  # split + subsplit + render
    assert exp.metrics.router_http_attempts >= 3
    assert Path(ctrl.artifact_paths["note_md"]).is_file()
    assert Path(ctrl.artifact_paths["structure_json"]).is_file()
    assert Path(exp.artifact_paths["note_md"]).is_file()


@pytest.mark.asyncio
async def test_single_stage_render_reuses_fixed_plan_without_running_split_or_subsplit(
    tmp_path: Path,
):
    srt = tmp_path / "lecture.srt"
    srt.write_text(_SAMPLE_SRT, encoding="utf-8")
    plan_path = tmp_path / "fixed_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "topics": [
                    {
                        "title": "Алгоритмы сортировки",
                        "start": "00:00:00",
                        "end": "00:04:30",
                        "sections": [
                            {
                                "title": "Быстрая сортировка",
                                "start": "00:00:00",
                                "end": "00:03:00",
                                "slide_indices": [],
                            },
                            {
                                "title": "Сортировка слиянием",
                                "start": "00:03:00",
                                "end": "00:04:30",
                                "slide_indices": [],
                            },
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cfg = ExperimentConfig(
        experiment_id="exp-render-only",
        stage="render",
        execution_mode="mock",
        output_dir=tmp_path / "exp_render_out",
        lectures=[
            LectureInputSpec(
                lecture_id="dev-sort",
                split="development",
                srt_path=srt,
                plan_path=plan_path,
            )
        ],
        variants=[
            VariantConfig(name="control_flash", role="control", render_profile="flash"),
            VariantConfig(name="exp_lite", role="experiment", render_profile="lite"),
        ],
    )

    state = await run_experiment(cfg)
    assert state.series_status == "completed"
    assert len(state.runs) == 2

    for run in state.runs:
        assert run.status == "completed"
        assert "plan_json" in run.input_checksums
        # Только 2 секции оформлены — split и subsplit не запускались!
        assert run.metrics.router_http_attempts == 2
        assert "split_topics" not in run.metrics.by_stage
        assert "subsplit" not in run.metrics.by_stage
        assert "render" in run.metrics.by_stage
        assert Path(run.artifact_paths["note_md"]).is_file()


@pytest.mark.asyncio
async def test_single_stage_plan_does_not_run_render(tmp_path: Path):
    srt = tmp_path / "lecture.srt"
    srt.write_text(_SAMPLE_SRT, encoding="utf-8")

    cfg = ExperimentConfig(
        experiment_id="exp-plan-only",
        stage="plan",
        execution_mode="mock",
        output_dir=tmp_path / "exp_plan_out",
        lectures=[LectureInputSpec(lecture_id="dev-sort", split="development", srt_path=srt)],
        variants=[
            VariantConfig(name="control_raw", role="control", compact_transcript=False),
            VariantConfig(name="exp_compact", role="experiment", compact_transcript=True),
        ],
    )

    state = await run_experiment(cfg)
    assert state.series_status == "completed"
    for run in state.runs:
        assert run.status == "completed"
        assert "render" not in run.metrics.by_stage
        assert "split_topics" in run.metrics.by_stage
        assert "subsplit" in run.metrics.by_stage
        assert Path(run.artifact_paths["plan_json"]).is_file()


@pytest.mark.asyncio
async def test_budget_limit_with_retries_pauses_and_resumes_without_duplicating_confirmed(
    tmp_path: Path,
):
    srt = tmp_path / "lecture.srt"
    srt.write_text(_SAMPLE_SRT, encoding="utf-8")

    # 2 лекции x 2 варианта = 4 прогона; stage="plan" требует 2 запроса на прогон.
    # На первом запросе инжектируем один 503 (первый прогон потратит 3 попытки).
    # Лимит: max_requests=5, reserve_requests=1 -> доступно 4 попытки.
    # Первый прогон завершится (3 попытки), второй встанет на паузу до превышения резерва.
    import httpx

    from lecturelog.benchmarks.experiment_runner import build_default_mock_transport

    http_calls: list[tuple[str, str]] = []
    injected_503 = False

    def _transport_factory(lec: LectureInputSpec, var: VariantConfig) -> httpx.AsyncBaseTransport:
        base = build_default_mock_transport()

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal injected_503
            http_calls.append((lec.lecture_id, var.name))
            if not injected_503:
                injected_503 = True
                return httpx.Response(503, json={"error": {"code": 503, "message": "Overloaded"}})
            return base.handle_request(request)

        return httpx.MockTransport(_handler)

    out_dir = tmp_path / "budget_resume_out"
    lectures = [
        LectureInputSpec(lecture_id="dev-lec-1", split="development", srt_path=srt),
        LectureInputSpec(lecture_id="dev-lec-2", split="development", srt_path=srt),
    ]
    variants = [
        VariantConfig(name="control", role="control"),
        VariantConfig(name="exp", role="experiment", compact_transcript=True),
    ]

    cfg_limited = ExperimentConfig(
        experiment_id="exp-budget",
        stage="plan",
        execution_mode="mock",
        output_dir=out_dir,
        lectures=lectures,
        variants=variants,
        budget=BudgetLimits(max_requests=5, reserve_requests=1),
        alternate_order=True,
    )

    state1 = await run_experiment(cfg_limited, transport_factory=_transport_factory)
    assert state1.series_status == "incomplete_budget"
    assert state1.incomplete_reason is not None
    # Никогда не превышаем доступный резерв (5 - 1 = 4) даже с учётом ретраев!
    assert state1.budget_used_requests <= 4
    assert len(http_calls) <= 4
    completed_first = [r for r in state1.runs if r.status == "completed"]
    assert len(completed_first) == 1
    first_completed_key = (completed_first[0].lecture_id, completed_first[0].variant_name)

    # Проверяем чередование очереди: lec-1 (control, exp), lec-2 (exp, control).
    assert [(q["lecture_id"], q["variant_name"]) for q in state1.queue_order] == [
        ("dev-lec-1", "control"),
        ("dev-lec-1", "exp"),
        ("dev-lec-2", "exp"),
        ("dev-lec-2", "control"),
    ]

    # Возобновляем с увеличенным бюджетом: подтверждённый прогон не должен повторяться.
    calls_before_resume = len(http_calls)
    cfg_resumed = cfg_limited.model_copy(
        update={"budget": BudgetLimits(max_requests=30, reserve_requests=1)}
    )
    state2 = await run_experiment(cfg_resumed, transport_factory=_transport_factory)
    assert state2.series_status == "completed"
    assert len(state2.runs) == 4
    assert all(r.status == "completed" for r in state2.runs)
    # Ни одного нового вызова для уже подтверждённой пары!
    new_calls = http_calls[calls_before_resume:]
    assert first_completed_key not in new_calls


@pytest.mark.asyncio
async def test_live_mode_requires_explicit_opt_in_and_confirmed_byok_preflight(tmp_path: Path):
    srt = tmp_path / "lecture.srt"
    srt.write_text(_SAMPLE_SRT, encoding="utf-8")

    # 1. Без allow_live=True живой запуск заблокирован.
    cfg_no_opt_in = ExperimentConfig(
        experiment_id="exp-live-blocked",
        stage="plan",
        execution_mode="live",
        allow_live=False,
        output_dir=tmp_path / "live_1",
        lectures=[LectureInputSpec(lecture_id="dev-1", srt_path=srt)],
        variants=[VariantConfig(name="control", role="control")],
    )
    with pytest.raises(LiveRunBlockedError, match="allow_live"):
        await run_experiment(cfg_no_opt_in)

    # 2. С allow_live=True, но с неподтверждённым preflight (dry_run / read_only) — заблокирован!
    cfg_live = cfg_no_opt_in.model_copy(
        update={"allow_live": True, "output_dir": tmp_path / "live_2"}
    )
    unconfirmed_report = PreflightReport(
        config_ok=True,
        dry_run=False,
        live_probe=False,
        route_confirmed=False,
        key_status=OpenRouterKeyStatus(ok=True),
        stage_models={"split": ["google/gemini-3.6-flash"]},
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
    with pytest.raises(LiveRunBlockedError, match="BYOK"):
        await run_experiment(cfg_live, preflight_report=unconfirmed_report)

    # 3. С подтверждённым BYOK preflight и контролируемым транспортом — проходит через pacer.
    confirmed_report = PreflightReport(
        config_ok=True,
        dry_run=False,
        live_probe=True,
        route_confirmed=True,
        key_status=OpenRouterKeyStatus(ok=True),
        stage_models={
            "split": ["google/gemini-3.6-flash", "google/gemini-3.8-flash"],
            "subsplit": ["google/gemini-3.6-flash", "google/gemini-3.8-flash"],
        },
        checks=(
            ModelPreflightResult(
                model="google/gemini-3.6-flash",
                ok=True,
                endpoint_ok=True,
                is_byok=True,
                provider_name="Google AI Studio",
                cost=0.0,
            ),
            ModelPreflightResult(
                model="google/gemini-3.8-flash",
                ok=True,
                endpoint_ok=True,
                is_byok=True,
                provider_name="Google AI Studio",
                cost=0.0,
            ),
        ),
        errors=(),
    )
    from lecturelog.benchmarks.experiment_runner import build_default_mock_transport
    from lecturelog.infrastructure.llm.quota_store import InMemoryQuotaStore

    state_live = await run_experiment(
        cfg_live,
        preflight_report=confirmed_report,
        live_api_key="sk-or-v1-test-live-key",
        quota_store=InMemoryQuotaStore(),
        transport_factory=lambda _l, _v: build_default_mock_transport(),
    )
    assert state_live.series_status == "completed"
    assert state_live.runs[0].measurement_kind == "measured"


@pytest.mark.asyncio
async def test_replay_mode_and_warm_resume_vs_cold_separation(tmp_path: Path):
    srt = tmp_path / "lecture.srt"
    srt.write_text(_SAMPLE_SRT, encoding="utf-8")
    plan_path = tmp_path / "fixed_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "topics": [
                    {
                        "title": "Сортировки",
                        "start": "00:00:00",
                        "end": "00:04:30",
                        "sections": [
                            {"title": "Быстрая сортировка", "start": "00:00:00", "end": "00:03:00"},
                            {
                                "title": "Сортировка слиянием",
                                "start": "00:03:00",
                                "end": "00:04:30",
                            },
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    replay_path = tmp_path / "replay.json"
    replay_path.write_text(
        json.dumps(
            {
                "responses": [
                    {
                        "content": "Быстрая сортировка: O(n log n) в среднем.",
                        "prompt_tokens": 111,
                        "completion_tokens": 30,
                    },
                    {
                        "content": "Сортировка слиянием: O(n log n) всегда.",
                        "prompt_tokens": 122,
                        "completion_tokens": 35,
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Холодный прогон в режиме replay
    cfg_cold = ExperimentConfig(
        experiment_id="exp-replay-cache",
        stage="render",
        execution_mode="replay",
        cache_mode="cold",
        replay_file=replay_path,
        output_dir=tmp_path / "cold_out",
        lectures=[LectureInputSpec(lecture_id="dev-sort", srt_path=srt, plan_path=plan_path)],
        variants=[VariantConfig(name="control", role="control")],
    )
    state_cold = await run_experiment(cfg_cold)
    assert state_cold.series_status == "completed"
    cold_run = state_cold.runs[0]
    assert cold_run.measurement_kind == "replayed"
    assert cold_run.cache_mode == "cold"
    assert cold_run.metrics.router_http_attempts == 2
    assert cold_run.metrics.checkpoint_hits == 0

    # Тёплое возобновление (warm_resume) на том же изолированном кеше секций:
    # секция 0 уже в кеше -> только 1 HTTP-вызов вместо 2!
    cfg_warm = cfg_cold.model_copy(
        update={
            "cache_mode": "warm_resume",
            "output_dir": tmp_path / "warm_out",
        }
    )
    # Предзаполняем 1-ю секцию в изолированном каталоге warm_resume-кеша с валидным cache_key.
    warm_seed = tmp_path / "warm_seed"
    warm_seed.mkdir()
    sec0_spec = {
        "title": "Быстрая сортировка",
        "start": "00:00:00",
        "end": "00:03:00",
        "slide_indices": [],
    }
    sec0_cache_key = compute_render_section_cache_key(
        lecture_id=cold_run.lecture_id,
        input_checksums=cold_run.input_checksums,
        section_index=0,
        section_spec=sec0_spec,
        models=cold_run.models,
        efforts=cold_run.efforts,
        options=cold_run.options,
        prompt_versions=cold_run.prompt_versions,
    )
    (warm_seed / "section_0.json").write_text(
        json.dumps(
            {
                "cache_key": sec0_cache_key,
                "title": "Быстрая сортировка",
                "start": "00:00:00",
                "end": "00:03:00",
                "content": "Кешированный конспект быстрой сортировки.",
                "slide_indices": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    state_warm = await run_experiment(cfg_warm, warm_cache_seed_dir=warm_seed)
    assert state_warm.series_status == "completed"
    warm_run = state_warm.runs[0]
    assert warm_run.cache_mode == "warm_resume"
    assert warm_run.metrics.checkpoint_hits == 1
    assert warm_run.metrics.router_http_attempts == 1


@pytest.mark.asyncio
async def test_comparison_report_includes_cost_per_completion_pairs_and_provenance(tmp_path: Path):
    srt = tmp_path / "lecture.srt"
    srt.write_text(_SAMPLE_SRT, encoding="utf-8")

    # Запускаем серию, где 1-й прогон успешен, а 2-й прерывается по бюджету.
    cfg = ExperimentConfig(
        experiment_id="exp-report-01",
        stage="full",
        execution_mode="mock",
        output_dir=tmp_path / "rep_out",
        lectures=[LectureInputSpec(lecture_id="dev-sort", split="development", srt_path=srt)],
        variants=[
            VariantConfig(name="control_flash", role="control", compact_transcript=False),
            VariantConfig(name="exp_compact", role="experiment", compact_transcript=True),
        ],
        budget=BudgetLimits(
            max_requests=5, reserve_requests=0
        ),  # 1-й прогон = 4 запроса (split + subsplit + 2 render), 2-й упрётся
    )
    state = await run_experiment(cfg)
    assert state.series_status == "incomplete_budget"

    report = build_comparison_report(state)
    # Неполная проверка НИКОГДА не считается пройденной!
    assert report.verification_passed is False
    assert report.series_status == "incomplete_budget"
    assert report.measurement_kind == "mock"
    assert len(report.pairs) == 1
    assert report.pairs[0].lecture_id == "dev-sort"
    assert report.pairs[0].is_comparable is False
    assert report.pairs[0].delta_attempts is None

    # У exp_compact 0 завершений, но попытки были -> cost_per_completed=None, виден абс. расход.
    by_var = {s.variant_name: s for s in report.variant_summaries}
    assert by_var["control_flash"].completed_runs == 1
    assert by_var["control_flash"].requests_per_completed_run == float(
        by_var["control_flash"].total_router_http_attempts
    )
    assert by_var["exp_compact"].completed_runs == 0
    assert by_var["exp_compact"].requests_per_completed_run is None
    assert by_var["exp_compact"].total_router_http_attempts >= 1

    md = render_comparison_report_markdown(report)
    assert "НЕ ПРОЙДЕНА" in md or "неполн" in md.lower()
    assert "mock" in md.lower()
    assert "dev-sort" in md
    assert "control_flash" in md
    assert "exp_compact" in md


@pytest.mark.asyncio
async def test_blind_judge_bundle_anonymizes_profiles_models_and_separates_mapping(tmp_path: Path):
    srt = tmp_path / "lecture.srt"
    srt.write_text(_SAMPLE_SRT, encoding="utf-8")

    cfg = ExperimentConfig(
        experiment_id="exp-blind-01",
        stage="full",
        execution_mode="mock",
        output_dir=tmp_path / "blind_out",
        lectures=[LectureInputSpec(lecture_id="dev-sort", split="development", srt_path=srt)],
        variants=[
            VariantConfig(
                name="control_flash_profile",
                role="control",
                render_models=["google/gemini-3.6-flash"],
            ),
            VariantConfig(
                name="exp_lite_profile",
                role="experiment",
                render_profile="lite",
                render_lite_models=["google/gemini-3.5-flash-lite"],
            ),
        ],
    )
    state = await run_experiment(cfg)
    assert state.series_status == "completed"

    bundles = export_blind_judge_bundles(
        state,
        cfg.lectures,
        output_dir=tmp_path / "blind_bundles",
        seed=123,
    )
    assert "dev-sort" in bundles
    bundle = bundles["dev-sort"]
    judge_dir = bundle["judge_workspace"]
    blinding_key_path = bundle["blinding_key"]

    # Таблица соответствия лежит строго за пределами рабочего каталога судьи.
    assert blinding_key_path.is_file()
    assert judge_dir not in blinding_key_path.parents

    # Проверяем, что внутри judge_workspace нет утечек имён профилей, моделей и подсказок.
    forbidden_tokens = (
        "control_flash_profile",
        "exp_lite_profile",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "google/gemini",
    )
    for file_path in judge_dir.rglob("*"):
        if file_path.is_file():
            text = file_path.read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                assert tok not in text, f"Утечка {tok!r} в {file_path}"

    # А в отдельном blinding_key.json соответствие сохранено полностью.
    key_data = json.loads(blinding_key_path.read_text(encoding="utf-8"))
    mapped_variants = {
        key_data["mapping"]["candidate_A"]["variant_name"],
        key_data["mapping"]["candidate_B"]["variant_name"],
    }
    assert mapped_variants == {"control_flash_profile", "exp_lite_profile"}


def test_cli_demo_runs_offline_and_produces_report_and_blind_bundle(tmp_path: Path):
    from scripts.experiment_runner import main as cli_main

    out_dir = tmp_path / "cli_demo"
    rc = cli_main(["demo", "--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "run" / "state.json").is_file()
    assert (out_dir / "run" / "comparison_report.md").is_file()
    assert (out_dir / "run" / "blind_bundles" / "dev-synthetic" / "blinding_key.json").is_file()
    assert (
        out_dir
        / "run"
        / "blind_bundles"
        / "dev-synthetic"
        / "judge_workspace"
        / "pass_a"
        / "candidate_A_note.md"
    ).is_file()


@pytest.mark.asyncio
async def test_resume_preserves_prior_paused_spend_and_rejects_incompatible_state(tmp_path: Path):
    srt = tmp_path / "lecture.srt"
    srt.write_text(_SAMPLE_SRT, encoding="utf-8")
    out_dir = tmp_path / "resume_cost_out"

    cfg = ExperimentConfig(
        experiment_id="exp-cost-history",
        stage="plan",
        execution_mode="mock",
        output_dir=out_dir,
        lectures=[LectureInputSpec(lecture_id="dev-1", srt_path=srt)],
        variants=[
            VariantConfig(name="control", role="control"),
            VariantConfig(name="exp", role="experiment", compact_transcript=True),
        ],
        budget=BudgetLimits(max_requests=3, reserve_requests=0),  # control=2, exp упрётся на 2-м
    )
    state1 = await run_experiment(cfg)
    assert state1.series_status == "incomplete_budget"
    paused_exp = next(r for r in state1.runs if r.variant_name == "exp")
    assert paused_exp.status == "paused_budget"
    paused_attempts = paused_exp.metrics.router_http_attempts
    assert paused_attempts == 1

    # Несовместимый режим при возобновлении обязан падать с ValueError.
    cfg_bad = cfg.model_copy(update={"cache_mode": "warm_resume"})
    with pytest.raises(ValueError, match="cache_mode"):
        await run_experiment(cfg_bad)

    # Возобновление с расширенным бюджетом сохраняет историю расхода прерванного прогона.
    cfg_ok = cfg.model_copy(update={"budget": BudgetLimits(max_requests=20, reserve_requests=0)})
    state2 = await run_experiment(cfg_ok)
    assert state2.series_status == "completed"
    assert len(state2.prior_failed_runs) == 1
    report = build_comparison_report(state2)
    exp_summary = next(s for s in report.variant_summaries if s.variant_name == "exp")
    # 1 прерванная попытка + 2 успешные попытки = 3 попытки на 1 завершение!
    assert exp_summary.total_router_http_attempts == paused_attempts + 2
    assert exp_summary.requests_per_completed_run == float(paused_attempts + 2)


@pytest.mark.asyncio
async def test_live_mode_probes_experiment_models_and_uses_env_pacing_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import httpx

    from lecturelog.benchmarks.experiment_runner import (
        build_default_mock_transport,
        load_preflight_report,
    )

    srt = tmp_path / "lecture.srt"
    srt.write_text(_SAMPLE_SRT, encoding="utf-8")
    monkeypatch.setenv(
        "LLM_QUOTA_LIMITS_JSON",
        json.dumps({"default::gemini-3.5-flash-lite": {"rpm": 30, "tpm": 500000, "rpd": 50}}),
    )

    probed_models: list[str] = []

    def _preflight_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/key"):
            return httpx.Response(200, json={"data": {"is_free_tier": False}})
        if "/endpoints" in path:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "endpoints": [
                            {
                                "tag": "google-ai-studio",
                                "status": 0,
                                "structured_outputs": True,
                                "provider_name": "Google AI Studio",
                            }
                        ]
                    }
                },
            )
        if path.endswith("/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            probed_models.append(body["model"])
            return httpx.Response(
                200,
                json={
                    "id": f"gen-probe-{len(probed_models)}",
                    "choices": [{"message": {"content": "OK"}}],
                },
            )
        if path.endswith("/generation"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "is_byok": True,
                        "provider_name": "Google AI Studio",
                        "cost": 0.0,
                    }
                },
            )
        return httpx.Response(404)

    cfg = ExperimentConfig(
        experiment_id="exp-live-lite-probe",
        stage="plan",
        execution_mode="live",
        allow_live=True,
        output_dir=tmp_path / "live_probe_out",
        lectures=[LectureInputSpec(lecture_id="dev-1", srt_path=srt)],
        variants=[
            VariantConfig(name="exp_lite_sub", role="experiment", lite_subsplit=True),
        ],
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_preflight_handler)) as pf_client:
        state = await run_experiment(
            cfg,
            live_api_key="sk-or-v1-test-key",
            preflight_http_client=pf_client,
            quota_store=InMemoryQuotaStore(),
            transport_factory=lambda _l, _v: build_default_mock_transport(),
        )
    assert state.series_status == "completed"
    assert "google/gemini-3.5-flash-lite" in probed_models

    # Проверяем загрузку JSON-отчёта preflight для CLI --preflight-report.
    pf_json = tmp_path / "preflight.json"
    pf_json.write_text(
        json.dumps(
            {
                "config_ok": True,
                "dry_run": False,
                "live_probe": True,
                "route_confirmed": True,
                "key_status": {"ok": True},
                "stage_models": {"split": ["google/gemini-3.6-flash"]},
                "checks": [
                    {
                        "model": "google/gemini-3.6-flash",
                        "ok": True,
                        "is_byok": True,
                        "provider_name": "Google AI Studio",
                        "cost": 0.0,
                    }
                ],
                "errors": [],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_preflight_report(pf_json)
    assert loaded.ready_for_live_run is True


@pytest.mark.asyncio
async def test_live_auto_preflight_scopes_probes_to_required_experiment_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import httpx

    from lecturelog.benchmarks.experiment_runner import build_default_mock_transport

    srt = tmp_path / "lecture.srt"
    srt.write_text(_SAMPLE_SRT, encoding="utf-8")
    monkeypatch.setenv("LLM_MODELS_FRAMES_CLASSIFY", "google/gemini-3.6-flash")
    monkeypatch.setenv("LLM_MODELS_SLIDE_CATALOG", "google/gemini-3.6-flash")
    monkeypatch.setenv(
        "LLM_QUOTA_LIMITS_JSON",
        json.dumps({"default::gemini-3.5-flash-lite": {"rpm": 30, "tpm": 500000, "rpd": 50}}),
    )

    probed_models: list[str] = []

    def _preflight_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/key"):
            return httpx.Response(200, json={"data": {"is_free_tier": False}})
        if "/endpoints" in path:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "endpoints": [
                            {
                                "tag": "google-ai-studio",
                                "status": 0,
                                "structured_outputs": True,
                                "provider_name": "Google AI Studio",
                            }
                        ]
                    }
                },
            )
        if path.endswith("/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            probed_models.append(body["model"])
            return httpx.Response(
                200,
                json={
                    "id": f"gen-scoped-{len(probed_models)}",
                    "choices": [{"message": {"content": "OK"}}],
                },
            )
        if path.endswith("/generation"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "is_byok": True,
                        "provider_name": "Google AI Studio",
                        "cost": 0.0,
                    }
                },
            )
        return httpx.Response(404)

    cfg = ExperimentConfig(
        experiment_id="exp-live-scoped-probe",
        stage="plan",
        execution_mode="live",
        allow_live=True,
        output_dir=tmp_path / "live_scoped_out",
        lectures=[LectureInputSpec(lecture_id="dev-1", srt_path=srt)],
        variants=[
            VariantConfig(
                name="exp_lite_plan",
                role="experiment",
                split_models=["google/gemini-3.5-flash-lite"],
                subsplit_models=["google/gemini-3.5-flash-lite"],
            ),
        ],
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_preflight_handler)) as pf_client:
        state = await run_experiment(
            cfg,
            live_api_key="sk-or-v1-test-key",
            preflight_http_client=pf_client,
            quota_store=InMemoryQuotaStore(),
            transport_factory=lambda _l, _v: build_default_mock_transport(),
        )
    assert state.series_status == "completed"
    assert probed_models == ["google/gemini-3.5-flash-lite"]

    # Проверяем, что env-переключатели LLM_LITE_*=true не подмешивают Lite в Flash-only эксперимент.
    probed_models.clear()
    monkeypatch.setenv("LLM_LITE_SUBSPLIT", "true")
    monkeypatch.setenv("LLM_LITE_VIDEO_SLIDES", "true")
    monkeypatch.setenv(
        "LLM_QUOTA_LIMITS_JSON",
        json.dumps({"default::gemini-3.6-flash": {"rpm": 30, "tpm": 500000, "rpd": 50}}),
    )
    flash_cfg = ExperimentConfig(
        experiment_id="exp-live-scoped-flash-only",
        stage="plan",
        execution_mode="live",
        allow_live=True,
        output_dir=tmp_path / "live_scoped_flash_out",
        lectures=[LectureInputSpec(lecture_id="dev-1", srt_path=srt)],
        variants=[
            VariantConfig(
                name="control_flash_plan",
                role="control",
                split_models=["google/gemini-3.6-flash"],
                subsplit_models=["google/gemini-3.6-flash"],
            ),
        ],
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_preflight_handler)) as pf_client:
        flash_state = await run_experiment(
            flash_cfg,
            live_api_key="sk-or-v1-test-key",
            preflight_http_client=pf_client,
            quota_store=InMemoryQuotaStore(),
            transport_factory=lambda _l, _v: build_default_mock_transport(),
        )
    assert flash_state.series_status == "completed"
    assert probed_models == ["google/gemini-3.6-flash"]


@pytest.mark.asyncio
async def test_variant_config_supports_unified_plan_and_paired_render_with_safe_defaults(
    tmp_path: Path,
):
    default_var = VariantConfig(name="ctrl", role="control")
    assert default_var.unified_plan is False
    assert default_var.paired_render is False

    srt = tmp_path / "lec.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:30,000\nВведение в тему и постановка задачи.\n\n"
        "2\n00:00:30,000 --> 00:01:00,000\nРазбор основного механизма и примера.\n",
        encoding="utf-8",
    )

    cfg = ExperimentConfig(
        experiment_id="exp-unified-paired-defaults",
        stage="full",
        execution_mode="mock",
        cache_mode="cold",
        output_dir=tmp_path / "out_full",
        lectures=[LectureInputSpec(lecture_id="dev-up-1", srt_path=srt)],
        variants=[
            VariantConfig(name="control", role="control"),
            VariantConfig(
                name="exp_unified_paired",
                role="experiment",
                unified_plan=True,
                paired_render=True,
            ),
        ],
    )
    state = await run_experiment(cfg, git_revision="deadbeef")
    assert state.series_status == "completed"
    by_var = {r.variant_name: r for r in state.runs}
    assert by_var["control"].options["unified_plan"] is False
    assert by_var["control"].options["paired_render"] is False
    assert by_var["exp_unified_paired"].options["unified_plan"] is True
    assert by_var["exp_unified_paired"].options["paired_render"] is True
    # Единый план (1 вызов) + парное оформление 2 разделов (1 вызов) = 2 HTTP-отправки
    # против контроля (split + subsplit + 2 render = 4 HTTP-отправки при одинаковых 2 разделах).
    assert by_var["exp_unified_paired"].metrics.router_http_attempts == 2
    assert by_var["control"].metrics.router_http_attempts == 4
    assert "unified_plan" in by_var["exp_unified_paired"].prompt_versions

    cfg_plan = ExperimentConfig(
        experiment_id="exp-unified-plan-stage",
        stage="plan",
        execution_mode="mock",
        cache_mode="cold",
        output_dir=tmp_path / "out_plan",
        lectures=[LectureInputSpec(lecture_id="dev-up-1", srt_path=srt)],
        variants=[
            VariantConfig(name="exp_unified", role="experiment", unified_plan=True),
        ],
    )
    state_plan = await run_experiment(cfg_plan, git_revision="deadbeef")
    assert state_plan.series_status == "completed"
    assert state_plan.runs[0].metrics.router_http_attempts == 1


@pytest.mark.asyncio
async def test_stage_render_with_paired_render_sends_paired_requests_and_sanitizes_tokens(
    tmp_path: Path,
):
    from lecturelog.benchmarks.experiment_runner import _strip_identifying_tokens

    assert _strip_identifying_tokens("SQLite export with lite and exp", ("lite", "exp")) == (
        "SQLite export with [redacted-profile] and [redacted-profile]"
    )

    srt = tmp_path / "lec_render.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:30,000\nВведение в тему и постановка задачи.\n\n"
        "2\n00:00:30,000 --> 00:01:00,000\nРазбор основного механизма и примера.\n",
        encoding="utf-8",
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "topics": [
                    {
                        "title": "Тема 1",
                        "start": "00:00:00,000",
                        "end": "00:01:00,000",
                        "sections": [
                            {
                                "title": "Раздел 1",
                                "start": "00:00:00,000",
                                "end": "00:00:30,000",
                            },
                            {
                                "title": "Раздел 2",
                                "start": "00:00:30,000",
                                "end": "00:01:00,000",
                            },
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cfg_render = ExperimentConfig(
        experiment_id="exp-stage-render-paired",
        stage="render",
        execution_mode="mock",
        cache_mode="cold",
        output_dir=tmp_path / "out_render",
        lectures=[LectureInputSpec(lecture_id="dev-r-1", srt_path=srt, plan_path=plan_path)],
        variants=[
            VariantConfig(name="control_single", role="control", paired_render=False),
            VariantConfig(name="exp_paired", role="experiment", paired_render=True),
        ],
    )
    state_render = await run_experiment(cfg_render, git_revision="deadbeef")
    assert state_render.series_status == "completed"
    by_var = {r.variant_name: r for r in state_render.runs}
    # Контроль делает 2 одиночных вызова рендера; paired_render=True — 1 парный вызов!
    assert by_var["control_single"].metrics.router_http_attempts == 2
    assert by_var["exp_paired"].metrics.router_http_attempts == 1


def _make_tiny_png(seed: int = 1) -> bytes:
    import struct
    import zlib

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    w, h = 32, 32
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(bytes([(seed * 31 + x + y) % 256 for x in range(w * 3)]))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), level=1))
        + _chunk(b"IEND", b"")
    )


def _make_multi_cue_srt(cues: int = 12) -> str:
    blocks = []
    for i in range(1, cues + 1):
        s = (i - 1) * 20
        e = i * 20
        h1, r1 = divmod(s, 3600)
        m1, s1 = divmod(r1, 60)
        h2, r2 = divmod(e, 3600)
        m2, s2 = divmod(r2, 60)
        blocks.append(
            f"{i}\n{h1:02d}:{m1:02d}:{s1:02d},000 --> {h2:02d}:{m2:02d}:{s2:02d},000\n"
            f"Реплика {i}: рассмотрим основное определение сортировки слиянием и порядок обхода."
        )
    return "\n\n".join(blocks) + "\n"


@pytest.mark.asyncio
async def test_er02_mock_transport_equal_sections_for_raw_compact_and_unified_plan(tmp_path: Path):
    srt = tmp_path / "lec12.srt"
    srt.write_text(_make_multi_cue_srt(12), encoding="utf-8")

    cfg = ExperimentConfig(
        experiment_id="exp-er02-sections",
        stage="full",
        execution_mode="mock",
        cache_mode="cold",
        output_dir=tmp_path / "out_er02",
        alternate_order=False,
        lectures=[LectureInputSpec(lecture_id="dev-er02", srt_path=srt)],
        variants=[
            VariantConfig(
                name="ctrl_raw", role="control", compact_transcript=False, unified_plan=False
            ),
            VariantConfig(
                name="exp_compact", role="experiment", compact_transcript=True, unified_plan=False
            ),
            VariantConfig(
                name="exp_unified", role="experiment", compact_transcript=True, unified_plan=True
            ),
        ],
    )
    state = await run_experiment(cfg)
    assert state.series_status == "completed"

    by_var = {r.variant_name: r for r in state.runs}
    section_counts = {}
    for name, run in by_var.items():
        struct_data = json.loads(Path(run.artifact_paths["structure_json"]).read_text("utf-8"))
        section_counts[name] = sum(len(t["subtopics"]) for t in struct_data["sections"])

    assert section_counts == {"ctrl_raw": 2, "exp_compact": 2, "exp_unified": 2}
    assert by_var["ctrl_raw"].metrics.router_http_attempts == 4
    assert by_var["exp_compact"].metrics.router_http_attempts == 4
    assert by_var["exp_unified"].metrics.router_http_attempts == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["full", "plan", "subsplit"])
async def test_er03_warm_resume_rejected_for_non_render_stages(tmp_path: Path, stage: str):
    srt = tmp_path / "lec.srt"
    srt.write_text(_SAMPLE_SRT, encoding="utf-8")

    with pytest.raises(ValueError, match="warm_resume"):
        ExperimentConfig(
            experiment_id=f"exp-er03-{stage}",
            stage=stage,  # type: ignore[arg-type]
            execution_mode="mock",
            cache_mode="warm_resume",
            output_dir=tmp_path / f"out_{stage}",
            lectures=[LectureInputSpec(lecture_id="dev-er03", srt_path=srt)],
            variants=[VariantConfig(name="ctrl", role="control")],
        )

    # Даже при обходе валидатора модели сам run_experiment обязан отклонить warm_resume fail-closed.
    cfg_bypass = ExperimentConfig.model_construct(
        experiment_id=f"exp-er03-bypass-{stage}",
        stage=stage,
        execution_mode="mock",
        allow_live=False,
        cache_mode="warm_resume",
        output_dir=tmp_path / f"out_bypass_{stage}",
        prompts_dir=Path("prompts"),
        lectures=[LectureInputSpec(lecture_id="dev-er03", srt_path=srt)],
        variants=[VariantConfig(name="ctrl", role="control")],
        budget=BudgetLimits(),
        alternate_order=False,
        replay_file=None,
    )
    with pytest.raises(ValueError, match="warm_resume"):
        await run_experiment(cfg_bypass)


@pytest.mark.asyncio
async def test_er04_render_warm_cache_rejects_unsigned_and_isolates_lectures_and_variants(
    tmp_path: Path,
):
    srt1 = tmp_path / "lec1.srt"
    srt1.write_text(_make_multi_cue_srt(6), encoding="utf-8")
    srt2 = tmp_path / "lec2.srt"
    srt2.write_text(
        _make_multi_cue_srt(6).replace("сортировки слиянием", "хеш-таблиц"), encoding="utf-8"
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "topics": [
                    {
                        "title": "Тема 1",
                        "start": "00:00:00",
                        "end": "00:02:00",
                        "sections": [
                            {
                                "title": "Раздел 1",
                                "start": "00:00:00",
                                "end": "00:01:00",
                                "slide_indices": [],
                            },
                            {
                                "title": "Раздел 2",
                                "start": "00:01:00",
                                "end": "00:02:00",
                                "slide_indices": [],
                            },
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 1. Неподписанный section_0.json не должен подхватываться ни одной парой (лекция, вариант).
    unsigned_seed = tmp_path / "unsigned_seed"
    unsigned_seed.mkdir()
    (unsigned_seed / "section_0.json").write_text(
        json.dumps(
            {
                "title": "Раздел 1",
                "start": "00:00:00",
                "end": "00:01:00",
                "content": "FOREIGN_UNSIGNED_MARKER",
                "slide_indices": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cfg = ExperimentConfig(
        experiment_id="exp-er04-unsigned",
        stage="render",
        execution_mode="mock",
        cache_mode="warm_resume",
        output_dir=tmp_path / "out_er04_unsigned",
        alternate_order=False,
        lectures=[
            LectureInputSpec(lecture_id="lec-1", srt_path=srt1, plan_path=plan_path),
            LectureInputSpec(lecture_id="lec-2", srt_path=srt2, plan_path=plan_path),
        ],
        variants=[
            VariantConfig(name="ctrl_flash", role="control", compact_transcript=False),
            VariantConfig(name="exp_compact", role="experiment", compact_transcript=True),
        ],
    )
    st_unsigned = await run_experiment(cfg, warm_cache_seed_dir=unsigned_seed)
    assert st_unsigned.series_status == "completed"
    for run in st_unsigned.runs:
        assert run.metrics.checkpoint_hits == 0
        assert run.metrics.router_http_attempts == 2
        assert "FOREIGN_UNSIGNED_MARKER" not in Path(run.artifact_paths["note_md"]).read_text(
            "utf-8"
        )

    # 2. Подписанный section_0.json от (lec-1, ctrl_flash) попадает ТОЛЬКО в (lec-1, ctrl_flash).
    target_run = next(
        r for r in st_unsigned.runs if r.lecture_id == "lec-1" and r.variant_name == "ctrl_flash"
    )
    valid_key = compute_render_section_cache_key(
        lecture_id=target_run.lecture_id,
        input_checksums=target_run.input_checksums,
        section_index=0,
        section_spec={
            "title": "Раздел 1",
            "start": "00:00:00",
            "end": "00:01:00",
            "slide_indices": [],
        },
        models=target_run.models,
        efforts=target_run.efforts,
        options=target_run.options,
        prompt_versions=target_run.prompt_versions,
    )
    signed_seed = tmp_path / "signed_seed"
    signed_seed.mkdir()
    (signed_seed / "section_0.json").write_text(
        json.dumps(
            {
                "cache_key": valid_key,
                "title": "Раздел 1",
                "start": "00:00:00",
                "end": "00:01:00",
                "content": "SIGNED_ONLY_FOR_LEC1_CTRL",
                "slide_indices": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cfg_signed = cfg.model_copy(
        update={"experiment_id": "exp-er04-signed", "output_dir": tmp_path / "out_er04_signed"}
    )
    st_signed = await run_experiment(cfg_signed, warm_cache_seed_dir=signed_seed)
    for run in st_signed.runs:
        note = Path(run.artifact_paths["note_md"]).read_text("utf-8")
        if run.lecture_id == "lec-1" and run.variant_name == "ctrl_flash":
            assert run.metrics.checkpoint_hits == 1
            assert run.metrics.router_http_attempts == 1
            assert "SIGNED_ONLY_FOR_LEC1_CTRL" in note
        else:
            assert run.metrics.checkpoint_hits == 0
            assert run.metrics.router_http_attempts == 2
            assert "SIGNED_ONLY_FOR_LEC1_CTRL" not in note


@pytest.mark.asyncio
async def test_er05_and_er06b_failed_delta_null_and_prior_failed_runs_in_pairs(tmp_path: Path):
    import httpx

    from lecturelog.benchmarks.experiment_runner import build_default_mock_transport

    srt = tmp_path / "lec.srt"
    srt.write_text(_make_multi_cue_srt(6), encoding="utf-8")
    out_dir = tmp_path / "out_er05_06b"

    def _fail_exp_factory(lec: LectureInputSpec, var: VariantConfig) -> httpx.AsyncBaseTransport:
        if var.role == "control":
            return build_default_mock_transport(
                srt_start="00:00:00", srt_end="00:02:00", cue_count=6
            )

        def _bad(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": {"message": "synthetic bad request"}})

        return httpx.MockTransport(_bad)

    cfg = ExperimentConfig(
        experiment_id="exp-er05-06b",
        stage="full",
        execution_mode="mock",
        cache_mode="cold",
        output_dir=out_dir,
        alternate_order=False,
        lectures=[LectureInputSpec(lecture_id="dev-er05", srt_path=srt)],
        variants=[
            VariantConfig(name="ctrl", role="control"),
            VariantConfig(name="exp", role="experiment"),
        ],
    )
    # ER-05: при падении эксперимента дельты строго None, фактические попытки сохранены.
    st_failed = await run_experiment(cfg, transport_factory=_fail_exp_factory)
    rep_failed = build_comparison_report(st_failed)
    pair_failed = rep_failed.pairs[0]
    assert pair_failed.control_status == "completed"
    assert pair_failed.experiment_status == "failed"
    assert pair_failed.experiment_attempts == 1
    assert pair_failed.is_comparable is False
    assert "experiment_status:failed" in pair_failed.incomparable_reasons
    assert pair_failed.delta_attempts is None
    assert pair_failed.delta_prompt_tokens is None
    assert pair_failed.delta_generation_ms is None
    assert rep_failed.comparable_pairs_count == 0

    # ER-06b: при возобновлении после сбоя PairComparisonRow учитывает prior_failed_runs.
    st_resumed = await run_experiment(cfg)
    assert st_resumed.series_status == "completed"
    assert len(st_resumed.prior_failed_runs) == 1
    rep_resumed = build_comparison_report(st_resumed)
    exp_vs = next(s for s in rep_resumed.variant_summaries if s.variant_name == "exp")
    pair_res = rep_resumed.pairs[0]

    assert pair_res.is_comparable is True
    assert pair_res.experiment_prior_failed_runs == 1
    assert pair_res.experiment_prior_failed_attempts == 1
    assert pair_res.experiment_last_attempt_attempts == 4
    assert pair_res.experiment_attempts == exp_vs.total_router_http_attempts == 5
    assert pair_res.delta_attempts == 1
    md = render_comparison_report_markdown(rep_resumed)
    assert "пред. сбои: 1" in md


@pytest.mark.asyncio
async def test_er07_skipped_optional_operations_reported_and_mark_pair_incomparable(tmp_path: Path):
    import httpx

    from lecturelog.benchmarks.experiment_runner import build_default_mock_transport

    srt = tmp_path / "lec.srt"
    srt.write_text(_make_multi_cue_srt(6), encoding="utf-8")
    slides = []
    for idx in range(1, 7):
        sp = tmp_path / f"slide_{idx}.png"
        sp.write_bytes(_make_tiny_png(idx))
        slides.append(sp)

    def _skip_catalog_factory(
        _lec: LectureInputSpec, var: VariantConfig
    ) -> httpx.AsyncBaseTransport:
        inner = build_default_mock_transport(srt_start="00:00:00", srt_end="00:02:00", cue_count=6)

        def _h(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            rf = body.get("response_format") or {}
            sname = (rf.get("json_schema") or {}).get("name") if isinstance(rf, dict) else ""
            if sname == "slide_catalog" and var.role == "experiment":
                return httpx.Response(503, json={"error": {"message": "catalog overload"}})
            return inner.handle_request(request)

        return httpx.MockTransport(_h)

    cfg = ExperimentConfig(
        experiment_id="exp-er07-skipped",
        stage="full",
        execution_mode="mock",
        cache_mode="cold",
        output_dir=tmp_path / "out_er07",
        alternate_order=False,
        lectures=[
            LectureInputSpec(
                lecture_id="dev-deck-skip",
                modality="document_pdf",
                srt_path=srt,
                slide_paths=slides,
            )
        ],
        variants=[
            VariantConfig(name="ctrl_v2", role="control", document_alignment_mode="v2"),
            VariantConfig(name="exp_v2_degraded", role="experiment", document_alignment_mode="v2"),
        ],
    )
    state = await run_experiment(cfg, transport_factory=_skip_catalog_factory)
    report = build_comparison_report(state)
    exp_vs = next(s for s in report.variant_summaries if s.variant_name == "exp_v2_degraded")
    pair = report.pairs[0]

    assert exp_vs.total_skipped_operations > 0
    assert exp_vs.degraded_runs == 1
    assert exp_vs.skip_reasons
    assert pair.is_comparable is False
    assert pair.experiment_skipped_operations == exp_vs.total_skipped_operations
    assert pair.delta_attempts is None
    assert pair.delta_prompt_tokens is None
    assert pair.delta_generation_ms is None

    md = render_comparison_report_markdown(report)
    assert "ПРЕДУПРЕЖДЕНИЕ (пропущенные/деградировавшие опциональные операции)" in md
    assert "Пропущено опц." in md


@pytest.mark.asyncio
async def test_er08_mock_isolates_cooldown_across_runs_and_records_fallback_drift(tmp_path: Path):
    import httpx

    from lecturelog.benchmarks.experiment_runner import build_default_mock_transport

    srt = tmp_path / "lec.srt"
    srt.write_text(_make_multi_cue_srt(6), encoding="utf-8")
    sent_models: dict[str, list[str]] = {"ctrl_429": [], "exp_clean": []}

    def _cooldown_factory(_lec: LectureInputSpec, var: VariantConfig) -> httpx.AsyncBaseTransport:
        inner = build_default_mock_transport(srt_start="00:00:00", srt_end="00:02:00", cue_count=6)

        def _h(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            model = str(body.get("model"))
            sent_models[var.name].append(model)
            if var.name == "ctrl_429" and model == "google/gemini-3.6-flash":
                return httpx.Response(
                    429,
                    json={
                        "error": {
                            "code": 429,
                            "message": (
                                "Quota exceeded for metric: generate_requests_per_model_per_day"
                            ),
                        }
                    },
                )
            return inner.handle_request(request)

        return httpx.MockTransport(_h)

    cfg = ExperimentConfig(
        experiment_id="exp-er08-cooldown",
        stage="full",
        execution_mode="mock",
        cache_mode="cold",
        output_dir=tmp_path / "out_er08",
        alternate_order=False,
        lectures=[LectureInputSpec(lecture_id="dev-er08", srt_path=srt)],
        variants=[
            VariantConfig(name="ctrl_429", role="control"),
            VariantConfig(name="exp_clean", role="experiment"),
        ],
    )
    state = await run_experiment(cfg, transport_factory=_cooldown_factory)
    assert state.series_status == "completed"

    # В mock-серии блокировка 3.6-flash в ctrl_429 не должна утекать в exp_clean.
    assert "google/gemini-3.8-flash" in sent_models["ctrl_429"]
    assert all(m == "google/gemini-3.6-flash" for m in sent_models["exp_clean"])

    by_var = {r.variant_name: r for r in state.runs}
    assert by_var["ctrl_429"].model_fallback_events
    assert not by_var["exp_clean"].model_fallback_events
    assert by_var["exp_clean"].actual_models

    report = build_comparison_report(state)
    pair = report.pairs[0]
    assert pair.control_model_fallback is True
    assert pair.experiment_model_fallback is False
    assert pair.is_comparable is False
    assert "control_model_fallback_drift" in pair.incomparable_reasons
    assert pair.delta_attempts is None

    md = render_comparison_report_markdown(report)
    assert "смена фактической модели / fallback" in md


@pytest.mark.asyncio
async def test_er09_deck_path_renders_valid_pdf_and_fails_closed_on_corrupt_or_missing_slides(
    tmp_path: Path,
):
    import fitz

    srt = tmp_path / "lec.srt"
    srt.write_text(_make_multi_cue_srt(6), encoding="utf-8")

    # 1. Валидный PDF через deck_path (без slide_paths) рендерится в реальные слайды.
    valid_pdf = tmp_path / "deck_valid.pdf"
    doc = fitz.open()
    for page_num in (1, 2):
        page = doc.new_page()
        page.insert_text((72, 72), f"Slide {page_num}: Merge Sort")
    doc.save(valid_pdf)
    doc.close()

    cfg_valid = ExperimentConfig(
        experiment_id="exp-er09-valid-pdf",
        stage="full",
        execution_mode="mock",
        cache_mode="cold",
        output_dir=tmp_path / "out_er09_valid",
        lectures=[
            LectureInputSpec(
                lecture_id="dev-pdf-ok",
                modality="document_pdf",
                srt_path=srt,
                deck_path=valid_pdf,
                slide_paths=[],
            )
        ],
        variants=[VariantConfig(name="ctrl_v2", role="control", document_alignment_mode="v2")],
    )
    st_valid = await run_experiment(cfg_valid)
    assert st_valid.series_status == "completed"
    rec_valid = st_valid.runs[0]
    assert rec_valid.status == "completed"
    assert rec_valid.effective_slide_count == 2
    assert "slide_catalog" in rec_valid.metrics.by_stage

    # 2. Битый PDF в deck_path обязан падать fail-closed, а не прогоняться как audio_only.
    corrupt_pdf = tmp_path / "deck_corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\n%corrupt\n")
    cfg_corrupt = ExperimentConfig(
        experiment_id="exp-er09-corrupt-pdf",
        stage="full",
        execution_mode="mock",
        cache_mode="cold",
        output_dir=tmp_path / "out_er09_corrupt",
        lectures=[
            LectureInputSpec(
                lecture_id="dev-pdf-bad",
                modality="document_pdf",
                srt_path=srt,
                deck_path=corrupt_pdf,
                slide_paths=[],
            )
        ],
        variants=[VariantConfig(name="ctrl_v2", role="control", document_alignment_mode="v2")],
    )
    st_corrupt = await run_experiment(cfg_corrupt)
    assert st_corrupt.series_status == "incomplete_failed"
    assert st_corrupt.runs[0].status == "failed"
    assert st_corrupt.runs[0].effective_slide_count == 0
    assert st_corrupt.runs[0].metrics.router_http_attempts == 0

    # 3. Документная модальность без slide_paths и без deck_path также падает fail-closed.
    cfg_missing = ExperimentConfig(
        experiment_id="exp-er09-no-slides",
        stage="full",
        execution_mode="mock",
        cache_mode="cold",
        output_dir=tmp_path / "out_er09_missing",
        lectures=[
            LectureInputSpec(
                lecture_id="dev-pdf-empty",
                modality="document_pdf",
                srt_path=srt,
                deck_path=None,
                slide_paths=[],
            )
        ],
        variants=[VariantConfig(name="ctrl_v2", role="control", document_alignment_mode="v2")],
    )
    st_missing = await run_experiment(cfg_missing)
    assert st_missing.series_status == "incomplete_failed"
    assert st_missing.runs[0].status == "failed"
    assert st_missing.runs[0].metrics.router_http_attempts == 0


@pytest.mark.asyncio
async def test_er11_manifest_loader_roles_natural_slide_order_missing_srt_and_holdout_guard(
    tmp_path: Path,
):
    from lecturelog.benchmarks.experiment_runner import load_lectures_from_manifest
    from lecturelog.benchmarks.quality_baseline import (
        BaselineManifest,
        InputArtifact,
        LectureEntry,
        sha256_file,
    )

    dataset_root = tmp_path / "dataset"
    # Лекция 1: subtitles_srt + 12 PNG слайдов, из которых в манифесте явно указаны только 2.
    lec1_dir = dataset_root / "development" / "dev-01"
    slides_dir = lec1_dir / "slides"
    slides_dir.mkdir(parents=True)
    srt1 = lec1_dir / "subtitles.srt"
    srt1.write_text(_SAMPLE_SRT, encoding="utf-8")
    for idx in range(1, 13):
        (slides_dir / f"slide_{idx}.png").write_bytes(_make_tiny_png(idx))

    # Лекция 2: transcript_srt + slides_pdf.
    lec2_dir = dataset_root / "development" / "dev-02"
    lec2_dir.mkdir(parents=True)
    srt2 = lec2_dir / "transcript.srt"
    srt2.write_text(_SAMPLE_SRT, encoding="utf-8")
    pdf2 = lec2_dir / "slides.pdf"
    pdf2.write_bytes(b"%PDF-1.4\n%stub\n")

    # Лекция 3: нет SRT (только deck_pdf) -> не должна молча исчезать!
    lec3_dir = dataset_root / "validation" / "val-03-nosrt"
    lec3_dir.mkdir(parents=True)
    pdf3 = lec3_dir / "deck.pdf"
    pdf3.write_bytes(b"%PDF-1.4\n%stub3\n")

    def _artifact(role: str, path: Path) -> InputArtifact:
        return InputArtifact(
            role=role,
            relative_path=str(path.relative_to(dataset_root)),
            sha256=sha256_file(path),
            size_bytes=path.stat().st_size,
        )

    manifest = BaselineManifest(
        created_at="2026-12-15T00:00:00Z",
        dataset_root_note="synthetic test dataset",
        holdout_policy="holdout excluded",
        lectures=[
            LectureEntry(
                lecture_id="dev-01",
                split="development",
                title="Лекция 1",
                lecturer="Лектор А",
                source_origin="synthetic",
                language="ru",
                modality="video",
                inputs=[
                    _artifact("subtitles_srt", srt1),
                    _artifact("slide_01", slides_dir / "slide_1.png"),
                    _artifact("slide_10", slides_dir / "slide_10.png"),
                ],
            ),
            LectureEntry(
                lecture_id="dev-02",
                split="development",
                title="Лекция 2",
                lecturer="Лектор Б",
                source_origin="synthetic",
                language="ru",
                modality="document_pdf",
                inputs=[
                    _artifact("transcript_srt", srt2),
                    _artifact("slides_pdf", pdf2),
                ],
            ),
            LectureEntry(
                lecture_id="val-03-nosrt",
                split="validation",
                title="Лекция 3 без SRT",
                lecturer="Лектор В",
                source_origin="synthetic",
                language="ru",
                modality="document_pdf",
                inputs=[_artifact("deck_pdf", pdf3)],
            ),
        ],
    )
    manifest_path = dataset_root / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    # Запрещённый сплит holdout и несуществующие lecture_ids отклоняются явно.
    with pytest.raises(ValueError, match="holdout"):
        load_lectures_from_manifest(manifest_path, dataset_root, splits=("holdout",))
    with pytest.raises(ValueError, match="не найдены"):
        load_lectures_from_manifest(
            manifest_path, dataset_root, splits=("development",), lecture_ids={"missing-id"}
        )

    loaded = load_lectures_from_manifest(
        manifest_path, dataset_root, splits=("development", "validation")
    )
    assert [lec.lecture_id for lec in loaded] == ["dev-01", "dev-02", "val-03-nosrt"]
    by_id = {lec.lecture_id: lec for lec in loaded}

    # Все 12 слайдов собраны в естественном числовом порядке (slide_2 раньше slide_10).
    assert by_id["dev-01"].input_status == "ready"
    assert by_id["dev-01"].srt_path == srt1
    assert [p.name for p in by_id["dev-01"].slide_paths] == [f"slide_{i}.png" for i in range(1, 13)]

    # Роль slides_pdf распознаётся как deck_path.
    assert by_id["dev-02"].input_status == "ready"
    assert by_id["dev-02"].deck_path == pdf2

    # Лекция без SRT сохранена с input_status="missing_input" и при прогоне даёт status="skipped".
    missing_lec = by_id["val-03-nosrt"]
    assert missing_lec.input_status == "missing_input"
    assert missing_lec.srt_path is None
    assert missing_lec.blocked_reason

    cfg_skip = ExperimentConfig(
        experiment_id="exp-er11-missing-srt",
        stage="plan",
        execution_mode="mock",
        output_dir=tmp_path / "out_er11_skip",
        lectures=[missing_lec],
        variants=[VariantConfig(name="ctrl", role="control")],
    )
    st_skip = await run_experiment(cfg_skip)
    assert len(st_skip.runs) == 1
    assert st_skip.runs[0].status == "skipped"
    assert st_skip.runs[0].metrics.router_http_attempts == 0
    assert st_skip.runs[0].skip_reasons


def test_build_comparison_report_verification_passed_requires_clean_comparable_live_runs() -> None:
    from lecturelog.benchmarks.experiment_runner import (
        ExperimentRunRecord,
        ExperimentState,
        RunMetrics,
    )

    def _make_run(
        *,
        experiment_id: str,
        variant_name: str,
        role: str,
        skipped_operations: int = 0,
        model_fallback_events: list[str] | None = None,
    ) -> ExperimentRunRecord:
        return ExperimentRunRecord(
            run_id=f"{experiment_id}-{variant_name}",
            experiment_id=experiment_id,
            lecture_id="dev-01",
            split="development",
            modality="audio_only",
            stage="full",
            execution_mode="live",
            cache_mode="cold",
            cache_namespace="ns-test",
            git_revision="deadbeef",
            variant_name=variant_name,
            role=role,  # type: ignore[arg-type]
            status="completed",
            measurement_kind="measured",
            started_at="2026-12-15T00:00:00Z",
            finished_at="2026-12-15T00:01:00Z",
            metrics=RunMetrics(
                router_http_attempts=3,
                responses_with_usage=3,
                accepted_results=3,
                prompt_tokens=1000,
                output_tokens=300,
                generation_duration_ms=500.0,
                wall_duration_ms=550.0,
                skipped_operations=skipped_operations,
            ),
            skip_reasons=["optional_skipped"] if skipped_operations > 0 else [],
            model_fallback_events=list(model_fallback_events or []),
        )

    # 1) Чистая live-серия с сопоставимыми парами и без деградации -> verification_passed=True.
    clean_state = ExperimentState(
        experiment_id="exp-live-clean",
        stage="full",
        execution_mode="live",
        cache_mode="cold",
        series_status="completed",
        runs=[
            _make_run(experiment_id="exp-live-clean", variant_name="ctrl", role="control"),
            _make_run(experiment_id="exp-live-clean", variant_name="exp", role="experiment"),
        ],
    )
    clean_report = build_comparison_report(clean_state)
    assert clean_report.is_live_measured is True
    assert clean_report.comparable_pairs_count == 1
    assert clean_report.verification_passed is True

    # 2) Live-серия с degraded_runs > 0 (skipped_operations > 0) -> verification_passed=False.
    degraded_state = ExperimentState(
        experiment_id="exp-live-degraded",
        stage="full",
        execution_mode="live",
        cache_mode="cold",
        series_status="completed",
        runs=[
            _make_run(experiment_id="exp-live-degraded", variant_name="ctrl", role="control"),
            _make_run(
                experiment_id="exp-live-degraded",
                variant_name="exp",
                role="experiment",
                skipped_operations=1,
            ),
        ],
    )
    degraded_report = build_comparison_report(degraded_state)
    assert any(s.degraded_runs > 0 for s in degraded_report.variant_summaries)
    assert degraded_report.pairs[0].is_comparable is False
    assert degraded_report.verification_passed is False

    # 3) Live-серия с is_comparable == False из-за fallback модели (без degraded_runs) -> False.
    fallback_state = ExperimentState(
        experiment_id="exp-live-fallback",
        stage="full",
        execution_mode="live",
        cache_mode="cold",
        series_status="completed",
        runs=[
            _make_run(experiment_id="exp-live-fallback", variant_name="ctrl", role="control"),
            _make_run(
                experiment_id="exp-live-fallback",
                variant_name="exp",
                role="experiment",
                model_fallback_events=["google/gemini-3.6-flash->google/gemini-3.8-flash"],
            ),
        ],
    )
    fallback_report = build_comparison_report(fallback_state)
    assert not any(s.degraded_runs > 0 for s in fallback_report.variant_summaries)
    assert fallback_report.pairs[0].is_comparable is False
    assert fallback_report.verification_passed is False
