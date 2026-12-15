"""Точки касания VLM (дизайн §5.C, §5.F): классификация режимов и QC кадров.

Оба вызова батчевые (≤ vlm_batch картинок), JSON-mode, flash-lite первым в
fallback-списке. Ошибки VLM НЕ пробрасываются политикам — вызывающий код
(provider) деградирует до временных сигнатур / пропуска QC (дизайн §10)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lecturelog.domain.exceptions import LlmOutputError
from lecturelog.domain.ports import SlideImage
from lecturelog.infrastructure.frames.types import FramesTuning, Regime
from lecturelog.infrastructure.llm.telemetry import (
    llm_operation,
    record_skipped_operation,
    skip_reason_for,
)

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path("prompts")
_MIN_BBOX_AREA = 0.10


def _encode_jpeg(gray_or_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", gray_or_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("не удалось закодировать кадр в JPEG")
    return buf.tobytes()


def _parse_json(raw: str) -> Any:
    text = raw.strip()
    if text.startswith("```"):
        text = "\n".join(line for line in text.splitlines() if not line.startswith("```")).strip()
    return json.loads(text)


def _parse_verdicts(raw: str) -> list:
    """Достаёт список вердиктов из ответа VLM.

    LlmClient в режиме response_json=True форсирует top-level JSON-ОБЪЕКТ
    (response_format={"type": "json_object"}), поэтому промпты просят обёртку
    {"results": [...]}. Голый массив тоже принимаем — на случай, если модель
    его всё же вернёт (устойчивость к отклонениям формата)."""
    parsed = _parse_json(raw)
    if isinstance(parsed, dict):
        return parsed.get("results", [])
    return parsed


def _valid_bbox(bbox: Any) -> tuple[float, float, float, float] | None:
    """Неправдоподобный bbox (площадь < 10% или выход за кадр) → None (полный кадр)."""
    if not (isinstance(bbox, list) and len(bbox) == 4):
        return None
    try:
        x, y, w, h = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
        return None
    if x + w > 1.001 or y + h > 1.001 or w * h < _MIN_BBOX_AREA:
        return None
    return (x, y, w, h)


_skip_reason_for = skip_reason_for


async def classify_regimes(
    llm: Any,
    models: list[str],
    effort: str,
    regimes: list[Regime],
    rep_frames: list[np.ndarray],
    micro_rate: list[float],
    tuning: FramesTuning,
    on_usage: Any = None,
    prompts_dir: Path = _PROMPTS_DIR,
) -> list[Regime]:
    """VLM уточняет/перебивает предварительный тип из сегментации.

    Тай-брейкер (дизайн §5.C): «слайды с кодом» не печатают — если VLM сказал
    code, а micro_rate режима низкий, оставляем slides.

    Отказ атомарен: вердикты всех батчей сначала копятся во временной карте и
    применяются к Regime только после успешного прохода всех батчей — сбой на
    середине не оставляет частичных VLM-мутаций (provider тогда деградирует
    до чистых сигнатур сегментации B)."""
    prompt = (prompts_dir / "frames_classify_v1.md").read_text(encoding="utf-8")
    pending: dict[int, dict] = {}  # глобальный индекс режима → вердикт VLM
    for start in range(0, len(regimes), tuning.vlm_batch):
        batch = regimes[start : start + tuning.vlm_batch]
        images = [_encode_jpeg(f) for f in rep_frames[start : start + tuning.vlm_batch]]
        work_unit = f"batch:{start}:{start + len(batch) - 1}"
        with llm_operation(stage="frames_classify", work_unit=work_unit, optional=True) as op:
            try:
                raw = await llm.call(
                    prompt=prompt,
                    models=models,
                    images=images,
                    on_usage=on_usage,
                    response_json=True,
                    effort=effort,
                )
            except Exception as error:
                skip_reason = _skip_reason_for(error)
                for rem_start in range(start + tuning.vlm_batch, len(regimes), tuning.vlm_batch):
                    rem_end = min(rem_start + tuning.vlm_batch, len(regimes)) - 1
                    record_skipped_operation(
                        stage="frames_classify",
                        work_unit=f"batch:{rem_start}:{rem_end}",
                        reason=skip_reason,
                    )
                raise
            verdicts = _parse_verdicts(raw)
            if not isinstance(verdicts, list):
                op.reject("schema_error")
                raise LlmOutputError(
                    "ответ классификации режимов должен содержать список вердиктов",
                    reason="schema_error",
                )
            op.accept()
        by_idx = {int(v.get("idx", 0)): v for v in verdicts if isinstance(v, dict)}
        for offset in range(len(batch)):
            v = by_idx.get(offset + 1)
            if v is not None:
                pending[start + offset] = v
    # Все батчи прошли успешно — только теперь применяем вердикты
    for i, v in pending.items():
        regime = regimes[i]
        vlm_kind = str(v.get("type", regime.kind))
        if vlm_kind in ("code", "terminal") and micro_rate[i] < 0.2:
            vlm_kind = regime.kind  # временнáя сигнатура — тай-брейкер
        if vlm_kind == "board" and regime.kind == "slides":
            # Белый слайд с тёмным текстом внешне неотличим от маркерной доски,
            # но доска даёт накопление письма, а не плато слайдов. Ошибка в эту
            # сторону дорогая: board-рендер выдаёт ч/б кадр с ghosting'ом.
            vlm_kind = regime.kind
        regime.kind = vlm_kind
        regime.bbox = _valid_bbox(v.get("content_bbox"))
        bk = str(v.get("board_kind", "none"))
        regime.board_kind = bk if bk in ("chalk", "marker") else "none"
        if regime.kind != "board":
            regime.board_kind = "none"
    return regimes


async def qc_frames(
    llm: Any,
    models: list[str],
    effort: str,
    items: list[SlideImage],
    srt_text_at: Callable[[float], str],
    tuning: FramesTuning,
    on_usage: Any = None,
    prompts_dir: Path = _PROMPTS_DIR,
) -> list[SlideImage]:
    """QC + подписи (дизайн §5.F): keep/drop, caption, группы семантических
    дублей (из группы остаётся первый keep). Ошибка парсинга батча —
    деградация: батч возвращается как есть, без подписей."""
    base_prompt = (prompts_dir / "frames_qc_v1.md").read_text(encoding="utf-8")
    result: list[SlideImage] = []
    for start in range(0, len(items), tuning.vlm_batch):
        batch = items[start : start + tuning.vlm_batch]
        legend = "\n".join(
            f"{i + 1}. ts={item.timestamp:.0f}с; реплика: «{srt_text_at(item.timestamp)}»"
            for i, item in enumerate(batch)
        )
        images = [_encode_jpeg(cv2.imread(str(item.path))) for item in batch]
        work_unit = f"batch:{start}:{start + len(batch) - 1}"
        with llm_operation(stage="frames_qc", work_unit=work_unit, optional=True) as op:
            try:
                raw = await llm.call(
                    prompt=f"{base_prompt}\n\nКадры:\n{legend}",
                    models=models,
                    images=images,
                    on_usage=on_usage,
                    response_json=True,
                    effort=effort,
                )
            except Exception as error:  # noqa: BLE001 — деградация при недоступности LLM
                skip_reason = _skip_reason_for(error)
                logger.warning(
                    "QC-стадия недоступна (%s): оставшиеся кадры сохраняются без подписей",
                    error,
                )
                for rem_start in range(start + tuning.vlm_batch, len(items), tuning.vlm_batch):
                    rem_end = min(rem_start + tuning.vlm_batch, len(items)) - 1
                    record_skipped_operation(
                        stage="frames_qc",
                        work_unit=f"batch:{rem_start}:{rem_end}",
                        reason=skip_reason,
                    )
                result.extend(items[start:])
                break
            try:
                verdicts = _parse_verdicts(raw)
                by_idx = {int(v["idx"]): v for v in verdicts if isinstance(v, dict)}
                op.accept()
            except (json.JSONDecodeError, ValueError, TypeError, KeyError) as error:
                reason = (
                    "invalid_json" if isinstance(error, json.JSONDecodeError) else "schema_error"
                )
                op.reject(reason)
                logger.warning("QC-батч не распарсен (%s): кадры остаются без QC", error)
                result.extend(batch)
                continue
        seen_groups: set[int] = set()
        for i, item in enumerate(batch):
            v = by_idx.get(i + 1)
            if v is None:
                result.append(item)
                continue
            if not v.get("keep", True):
                continue
            group = v.get("dup_group")
            if isinstance(group, int):
                if group in seen_groups:
                    continue
                seen_groups.add(group)
            caption = v.get("caption")
            result.append(
                SlideImage(
                    path=item.path,
                    timestamp=item.timestamp,
                    caption=str(caption) if caption else None,
                )
            )
    return result
