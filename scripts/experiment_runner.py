"""CLI воспроизводимого стенда сравнительных прогонов (тикет 24).

По умолчанию внешние сетевые запросы ВЫКЛЮЧЕНЫ (`execution_mode="mock"`).
Для живого прогона обязателен явный флаг `--live` и подтверждённый BYOK preflight (тикет 23).

Примеры:
    uv run python scripts/experiment_runner.py demo --output-dir /path/to/demo
    uv run python scripts/experiment_runner.py run experiment.json
    uv run python scripts/experiment_runner.py run experiment.json --live
    uv run python scripts/experiment_runner.py report /path/to/out/state.json --output report.md
    uv run python scripts/experiment_runner.py prepare-blind experiment.json --output-dir /tmp/blind
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from lecturelog.benchmarks.experiment_runner import (
    ExperimentConfig,
    ExperimentState,
    LectureInputSpec,
    LiveRunBlockedError,
    VariantConfig,
    build_comparison_report,
    export_blind_judge_bundles,
    load_preflight_report,
    render_comparison_report_markdown,
    run_experiment,
)


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = ExperimentConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    if args.live:
        cfg = cfg.model_copy(update={"execution_mode": "live", "allow_live": True})
    elif cfg.execution_mode == "live" and not args.live:
        cfg = cfg.model_copy(update={"allow_live": False})

    preflight = (
        load_preflight_report(args.preflight_report) if args.preflight_report is not None else None
    )

    try:
        state = asyncio.run(run_experiment(cfg, preflight_report=preflight))
    except LiveRunBlockedError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 2

    report = build_comparison_report(state)
    report_json_path = cfg.output_dir / "comparison_report.json"
    report_md_path = cfg.output_dir / "comparison_report.md"
    report_json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    report_md_path.write_text(render_comparison_report_markdown(report), encoding="utf-8")

    print(
        json.dumps(
            {
                "experiment_id": state.experiment_id,
                "series_status": state.series_status,
                "incomplete_reason": state.incomplete_reason,
                "verification_passed": report.verification_passed,
                "budget_used_requests": state.budget_used_requests,
                "budget_used_input_tokens": state.budget_used_input_tokens,
                "state_path": str(cfg.output_dir / "state.json"),
                "report_md": str(report_md_path),
                "report_json": str(report_json_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if state.series_status == "completed" else 1


def _cmd_report(args: argparse.Namespace) -> int:
    state = ExperimentState.load(args.state)
    report = build_comparison_report(state)
    md = render_comparison_report_markdown(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(md, encoding="utf-8")
    else:
        print(md)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return 0


def _cmd_prepare_blind(args: argparse.Namespace) -> int:
    cfg = ExperimentConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    state_path = args.state or (cfg.output_dir / "state.json")
    state = ExperimentState.load(state_path)
    out_dir = args.output_dir or (cfg.output_dir / "blind_bundles")
    bundles = export_blind_judge_bundles(
        state,
        cfg.lectures,
        output_dir=out_dir,
        seed=args.seed if args.seed is not None else cfg.seed,
    )
    print(
        json.dumps(
            {lec_id: {k: str(v) for k, v in paths.items()} for lec_id, paths in bundles.items()},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    srt_path = out_dir / "synthetic_lecture.srt"
    srt_path.write_text(
        "1\n00:00:00,000 --> 00:01:30,000\n"
        "Введение в сортировки и асимптотику O(n log n).\n\n"
        "2\n00:01:30,000 --> 00:03:00,000\n"
        "Быстрая сортировка в худшем случае не быстрее O(n^2).\n",
        encoding="utf-8",
    )
    cfg = ExperimentConfig(
        experiment_id="demo-offline-comparison",
        stage="full",
        execution_mode="mock",
        output_dir=out_dir / "run",
        lectures=[LectureInputSpec(lecture_id="dev-synthetic", srt_path=srt_path)],
        variants=[
            VariantConfig(name="control_raw", role="control", compact_transcript=False),
            VariantConfig(name="exp_compact", role="experiment", compact_transcript=True),
        ],
    )
    state = asyncio.run(run_experiment(cfg))
    report = build_comparison_report(state)
    report_md = cfg.output_dir / "comparison_report.md"
    report_md.write_text(render_comparison_report_markdown(report), encoding="utf-8")
    bundles = export_blind_judge_bundles(
        state, cfg.lectures, output_dir=cfg.output_dir / "blind_bundles", seed=cfg.seed
    )
    print(
        json.dumps(
            {
                "series_status": state.series_status,
                "report_md": str(report_md),
                "blind_bundles": {
                    k: {bk: str(bv) for bk, bv in v.items()} for k, v in bundles.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Воспроизводимый стенд сравнительных прогонов LectureLog Core."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Запустить или возобновить серию сравнительных прогонов.")
    p_run.add_argument("config", type=Path, help="Путь к JSON-конфигурации ExperimentConfig.")
    p_run.add_argument(
        "--live",
        action="store_true",
        help=(
            "Явно разрешить живые HTTP-запросы к OpenRouter (требуется подтверждённый "
            "BYOK preflight из тикета 23 и работа через GlobalQuotaPacer)."
        ),
    )
    p_run.add_argument(
        "--preflight-report",
        type=Path,
        default=None,
        help="Путь к JSON-отчёту `scripts/check_byok.py --live-probe --json`.",
    )
    p_run.set_defaults(func=_cmd_run)

    p_rep = sub.add_parser("report", help="Сформировать отчёт сравнения из state.json.")
    p_rep.add_argument("state", type=Path, help="Путь к state.json серии.")
    p_rep.add_argument("--output", type=Path, default=None, help="Куда сохранить Markdown-отчёт.")
    p_rep.add_argument("--json-output", type=Path, default=None, help="Куда сохранить JSON-отчёт.")
    p_rep.set_defaults(func=_cmd_report)

    p_blind = sub.add_parser(
        "prepare-blind",
        help="Собрать анонимизированные комплекты для слепого судьи (mapping отдельно).",
    )
    p_blind.add_argument("config", type=Path, help="Путь к JSON-конфигурации ExperimentConfig.")
    p_blind.add_argument("--state", type=Path, default=None, help="Путь к state.json.")
    p_blind.add_argument("--output-dir", type=Path, default=None, help="Каталог комплектов.")
    p_blind.add_argument("--seed", type=int, default=None, help="Seed для рандомизации A/B.")
    p_blind.set_defaults(func=_cmd_prepare_blind)

    p_demo = sub.add_parser(
        "demo",
        help="Запустить быстрый offline-mock прогон на синтетической лекции (без ключей и сети).",
    )
    p_demo.add_argument("--output-dir", type=Path, required=True, help="Каталог вне Git.")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
