"""CLI для манифеста контрольной выборки и слепого сравнения конспектов."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lecturelog.benchmarks.quality_baseline import (
    BaselineManifest,
    BlindAuditInput,
    build_synthetic_demo_pair,
    compute_coverage_summary,
    prepare_blind_pair,
    render_blind_comparison_report,
    validate_manifest,
)


def _cmd_validate_manifest(args: argparse.Namespace) -> int:
    manifest = BaselineManifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
    errors = validate_manifest(manifest, dataset_root=args.dataset_root)
    summary = compute_coverage_summary(manifest)
    print(json.dumps({"coverage": summary, "errors": errors}, ensure_ascii=False, indent=2))
    return 1 if errors else 0


def _cmd_prepare_blind_pair(args: argparse.Namespace) -> int:
    run_left = json.loads(args.left.read_text(encoding="utf-8"))
    run_right = json.loads(args.right.read_text(encoding="utf-8"))
    segment_specs = (
        json.loads(args.segments.read_text(encoding="utf-8")) if args.segments is not None else None
    )
    paths = prepare_blind_pair(
        lecture_id=args.lecture_id,
        run_left=run_left,
        run_right=run_right,
        output_dir=args.output_dir,
        seed=args.seed,
        segment_specs=segment_specs,
    )
    print(
        json.dumps(
            {key: str(val) for key, val in paths.items()},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_render_report(args: argparse.Namespace) -> int:
    audit = BlindAuditInput.model_validate_json(args.audit.read_text(encoding="utf-8"))
    report = render_blind_comparison_report(audit)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report)
    return 0


def _cmd_demo_synthetic(args: argparse.Namespace) -> int:
    result = build_synthetic_demo_pair(args.output_dir)
    print(
        json.dumps(
            {
                "report_path": str(result["report_path"]),
                "audit_path": str(result["audit_path"]),
                "blinding_key": str(result["bundle"]["blinding_key"]),
                "pass_a": str(result["bundle"]["pass_a"]),
                "pass_b_diagnostics": str(result["bundle"]["pass_b_diagnostics"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Управление контрольной выборкой и слепым сравнением конспектов."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_val = subparsers.add_parser("validate-manifest", help="Проверить манифест и хеши входов.")
    p_val.add_argument("manifest", type=Path, help="Путь к manifest.json (вне Git).")
    p_val.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Каталог с файлами выборки для перепроверки SHA-256 на диске.",
    )
    p_val.set_defaults(func=_cmd_validate_manifest)

    p_pair = subparsers.add_parser(
        "prepare-blind-pair",
        help="Собрать пакет слепого сравнения (Pass A / Pass B) по двум прогонам.",
    )
    p_pair.add_argument("--lecture-id", required=True)
    p_pair.add_argument("--left", type=Path, required=True)
    p_pair.add_argument("--right", type=Path, required=True)
    p_pair.add_argument("--output-dir", type=Path, required=True)
    p_pair.add_argument("--segments", type=Path, default=None)
    p_pair.add_argument("--seed", type=int, default=42)
    p_pair.set_defaults(func=_cmd_prepare_blind_pair)

    p_rep = subparsers.add_parser(
        "render-report",
        help="Посчитать метрики и отрендерить Markdown-отчёт слепого сравнения.",
    )
    p_rep.add_argument("audit", type=Path, help="Путь к JSON с заполненным аудитом Pass A/B.")
    p_rep.add_argument("--output", type=Path, default=None, help="Куда сохранить Markdown-отчёт.")
    p_rep.set_defaults(func=_cmd_render_report)

    p_demo = subparsers.add_parser(
        "demo-synthetic",
        help="Сгенерировать синтетический отладочный пакет и отчёт слепого сравнения.",
    )
    p_demo.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Каталог вне Git для сохранения пакета и отчёта.",
    )
    p_demo.set_defaults(func=_cmd_demo_synthetic)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
