"""CLI preflight-проверки Google AI Studio BYOK в OpenRouter до живого запуска.

Использование:
    uv run python scripts/check_byok.py              # read-only проверка /key и /endpoints
    uv run python scripts/check_byok.py --live-probe # opt-in проба /chat/completions + /generation
    uv run python scripts/check_byok.py --dry-run    # только локальная проверка конфига (без сети)
    uv run python scripts/check_byok.py --json       # вывод отчёта в JSON
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from pydantic import ValidationError

from lecturelog.config.settings import FramesConfig, LlmConfig
from lecturelog.infrastructure.llm.byok_preflight import PreflightReport, run_byok_preflight


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Проверка маршрута Google AI Studio BYOK и отсутствия shared capacity в OpenRouter"
        )
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Проверить только локальную конфигурацию без HTTP-запросов "
            "(не даёт разрешения на живой прогон)."
        ),
    )
    mode_group.add_argument(
        "--live-probe",
        action="store_true",
        help=(
            "После read-only проверки отправить минимальную живую пробу "
            "/chat/completions + /generation для подтверждения is_byok=true и cost=0."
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
        help="Таймаут HTTP-запросов в секундах (по умолчанию 30).",
    )
    return parser.parse_args(argv)


def _extract_config_errors(exc: Exception) -> list[str]:
    """Извлечь диагностику ошибок конфигурации без дампа input_value (защита секретов)."""
    if isinstance(exc, ValidationError):
        messages = [str(err["msg"]) for err in exc.errors() if "msg" in err]
        return messages or ["ошибка валидации конфигурации BYOK"]
    return [str(exc)]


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
        if report.key_status is not None:
            lines.append("")
            key = report.key_status
            if key.ok:
                lines.append(
                    "Ключ OpenRouter (/api/v1/key): OK "
                    f"(is_free_tier={key.is_free_tier}, limit={key.limit}, "
                    f"limit_remaining={key.limit_remaining}, "
                    f"include_byok_in_limit={key.include_byok_in_limit})"
                )
            else:
                lines.append(f"Ключ OpenRouter (/api/v1/key): FAIL ({key.error})")
        if report.checks:
            lines.append("")
            header = (
                "Результаты живой пробы моделей через OpenRouter (--live-probe):"
                if report.live_probe
                else "Результаты read-only проверки эндпоинтов OpenRouter (google-ai-studio):"
            )
            lines.append(header)
            for item in report.checks:
                status = "OK" if item.ok else "FAIL"
                if item.ok and report.live_probe:
                    detail = (
                        f"is_byok={item.is_byok}, provider={item.provider_name}, "
                        f"cost={item.cost}, endpoint_status={item.endpoint_status}, "
                        f"structured_outputs={item.structured_outputs}"
                    )
                elif item.ok:
                    detail = (
                        f"tag={item.endpoint_tag}, status={item.endpoint_status}, "
                        f"structured_outputs={item.structured_outputs}"
                    )
                else:
                    detail = item.error or "маршрут не подтверждён"
                lines.append(f"  [{status}] {item.model}: {detail}")
        if not report.live_probe and report.read_only_ok:
            lines.append("")
            lines.append(
                "READ-ONLY OK: ключ OpenRouter и эндпоинты google-ai-studio проверены без "
                "вызовов /chat/completions. Тумблер 'Never use shared capacity' и живой BYOK "
                "не подтверждались — для финального подтверждения запустите с --live-probe."
            )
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
        error_messages = _extract_config_errors(exc)
        if args.as_json:
            print(
                json.dumps(
                    {
                        "mode": (
                            "dry_run"
                            if args.dry_run
                            else ("live_probe" if args.live_probe else "read_only")
                        ),
                        "config_ok": False,
                        "dry_run": args.dry_run,
                        "live_probe": args.live_probe,
                        "read_only_ok": False,
                        "route_confirmed": False,
                        "ready_for_live_run": False,
                        "errors": error_messages,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            for msg in error_messages:
                print(f"ОШИБКА конфигурации BYOK: {msg}", file=sys.stderr)
        return 1

    report = await run_byok_preflight(
        llm_cfg,
        frames_cfg,
        dry_run=args.dry_run,
        live_probe=args.live_probe,
        timeout_s=args.timeout,
    )
    if args.as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(_format_human_report(report))

    if args.dry_run:
        return 0 if report.config_ok else 1
    if args.live_probe:
        return 0 if report.ready_for_live_run else 1
    return 0 if report.read_only_ok else 1


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
