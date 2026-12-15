"""CLI preflight-проверки Google AI Studio BYOK в OpenRouter до живого запуска.

Использование:
    uv run python scripts/check_byok.py            # живая проверка маршрута и BYOK
    uv run python scripts/check_byok.py --dry-run  # проверка конфигурации (без разрешения)
    uv run python scripts/check_byok.py --json     # вывод отчёта в JSON
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from lecturelog.config.settings import FramesConfig, LlmConfig
from lecturelog.infrastructure.llm.byok_preflight import PreflightReport, run_byok_preflight


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Проверка маршрута Google AI Studio BYOK и отсутствия shared capacity в OpenRouter"
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Проверить только локальную конфигурацию без HTTP-запросов "
            "(не даёт разрешения на живой прогон)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Вывести структурированный отчёт в JSON.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Таймаут HTTP-пробы в секундах (по умолчанию 30).",
    )
    return parser.parse_args(argv)


def _format_human_report(report: PreflightReport) -> str:
    lines = ["=== Google AI Studio BYOK Preflight ===", "Маршруты по стадиям:"]
    for stage, models in report.stage_models.items():
        lines.append(f"  - {stage}: {', '.join(models)}")
    if report.dry_run:
        lines.append("")
        lines.append(
            "DRY-RUN: конфигурация прошла локальную проверку, но живой маршрут BYOK "
            "НЕ подтверждён (не является разрешением на живой прогон)."
        )
    else:
        lines.append("")
        lines.append("Результаты проверки моделей через OpenRouter:")
        for item in report.checks:
            status = "OK" if item.ok else "FAIL"
            detail = (
                f"is_byok={item.is_byok}, provider={item.provider_name}"
                if item.ok
                else (item.error or "маршрут не подтверждён")
            )
            lines.append(f"  [{status}] {item.model}: {detail}")
    if report.errors:
        lines.append("")
        lines.append("Ошибки:")
        for err in report.errors:
            lines.append(f"  * {err}")
    lines.append("")
    if report.ready_for_live_run:
        lines.append("ИТОГ: READY FOR LIVE RUN (BYOK Google AI Studio подтверждён).")
    else:
        lines.append(
            "ИТОГ: NOT READY FOR LIVE RUN (неподтверждённый маршрут не разрешает живой прогон)."
        )
    return "\n".join(lines)


async def _run_async(args: argparse.Namespace) -> int:
    try:
        llm_cfg = LlmConfig()
        frames_cfg = FramesConfig()
    except Exception as exc:
        if args.as_json:
            print(
                json.dumps(
                    {
                        "config_ok": False,
                        "dry_run": args.dry_run,
                        "route_confirmed": False,
                        "ready_for_live_run": False,
                        "errors": [str(exc)],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(f"ОШИБКА конфигурации BYOK: {exc}", file=sys.stderr)
        return 1

    report = await run_byok_preflight(
        llm_cfg,
        frames_cfg,
        dry_run=args.dry_run,
        timeout_s=args.timeout,
    )
    if args.as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(_format_human_report(report))

    if args.dry_run:
        return 0 if report.config_ok else 1
    return 0 if report.ready_for_live_run else 1


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
