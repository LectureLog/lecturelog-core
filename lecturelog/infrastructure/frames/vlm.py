"""Точки касания VLM (дизайн §5.C, §5.F): классификация режимов и QC кадров.

Оба вызова батчевые (≤ vlm_batch картинок), JSON-mode, flash-lite первым в
fallback-списке. Ошибки VLM НЕ пробрасываются политикам — вызывающий код
(provider) деградирует до временных сигнатур / пропуска QC (дизайн §10)."""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lecturelog.domain.exceptions import LlmOutputError, TaskOwnershipLost
from lecturelog.domain.ports import SlideImage
from lecturelog.infrastructure.frames.checkpoints import (
    VideoFrameCheckpointStore,
    classify_batch_fingerprint,
    prompt_fingerprint,
    qc_batch_fingerprint,
    sha256_bytes,
    sha256_file_sync,
    tuning_fingerprint,
)
from lecturelog.infrastructure.frames.types import FramesTuning, Regime
from lecturelog.infrastructure.llm.telemetry import (
    llm_operation,
    record_skipped_operation,
    skip_reason_for,
)
from lecturelog.infrastructure.llm.token_estimator import (
    estimate_input_tokens,
    split_work_items_once,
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


def _effective_tpm_for(llm: Any, models: list[str]) -> int | None:
    getter = getattr(llm, "effective_tpm_for", None)
    if callable(getter):
        val = getter(models)
        if isinstance(val, int) and val > 0:
            return val
    return None


def _build_qc_legend(
    batch: list[SlideImage],
    srt_texts: list[str],
    indices: list[int],
) -> str:
    return "\n".join(
        f"{pos + 1}. ts={batch[idx].timestamp:.0f}с; реплика: «{srt_texts[idx]}»"
        for pos, idx in enumerate(indices)
    )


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
    *,
    checkpoint_store: VideoFrameCheckpointStore | None = None,
    video_sha256: str | None = None,
) -> list[Regime]:
    """VLM уточняет/перебивает предварительный тип из сегментации.

    Тай-брейкер (дизайн §5.C): «слайды с кодом» не печатают — если VLM сказал
    code, а micro_rate режима низкий, оставляем slides.

    Отказ атомарен: вердикты всех батчей сначала копятся во временной карте и
    применяются к Regime только после успешного прохода всех батчей — сбой на
    середине не оставляет частичных VLM-мутаций (provider тогда деградирует
    до чистых сигнатур сегментации B)."""
    prompt = (prompts_dir / "frames_classify_v1.md").read_text(encoding="utf-8")
    tuning_fp = tuning_fingerprint(tuning) if checkpoint_store is not None else ""
    prompt_fp = (
        prompt_fingerprint("frames_classify_v1.md", prompt) if checkpoint_store is not None else ""
    )
    pending: dict[int, dict] = {}  # глобальный индекс режима → вердикт VLM
    for start in range(0, len(regimes), tuning.vlm_batch):
        batch = regimes[start : start + tuning.vlm_batch]
        end = start + len(batch) - 1
        images = [_encode_jpeg(f) for f in rep_frames[start : start + tuning.vlm_batch]]
        work_unit = f"batch:{start}:{end}"
        batch_fp = ""
        if checkpoint_store is not None:
            regime_entries = [
                {
                    "start_s": round(r.start_s, 6),
                    "end_s": round(r.end_s, 6),
                    "kind": r.kind,
                    "micro_rate": round(micro_rate[start + idx], 6),
                    "rep_sha256": sha256_bytes(images[idx]),
                }
                for idx, r in enumerate(batch)
            ]
            batch_fp = classify_batch_fingerprint(
                video_sha256=video_sha256 or "",
                tuning_fp=tuning_fp,
                prompt_fp=prompt_fp,
                start=start,
                end=end,
                total_regimes=len(regimes),
                regime_entries=regime_entries,
                allowed_models=models,
                effort=effort,
            )
            cached = await checkpoint_store.load_classify_batch(
                work_unit,
                batch_fp,
                allowed_models=models,
                expected_effort=effort,
            )
            if cached is not None:
                for offset in range(len(batch)):
                    v = cached.get(offset + 1)
                    if v is not None:
                        pending[start + offset] = v
                continue

        used_model: list[str | None] = [None]

        async def _track_usage(payload: dict, _used: list[str | None] = used_model) -> None:
            if isinstance(payload, dict) and payload.get("model"):
                _used[0] = str(payload["model"])
            if on_usage is not None:
                res = on_usage(payload)
                if inspect.isawaitable(res):
                    await res

        max_tpm = _effective_tpm_for(llm, models)
        by_idx: dict[int, dict] = {}
        try:
            if max_tpm is not None:
                sub_groups = split_work_items_once(
                    list(range(len(batch))),
                    estimate_tokens=lambda idxs, _imgs=images: (
                        estimate_input_tokens(
                            prompt=prompt,
                            images=[_imgs[i] for i in idxs],
                            response_json=True,
                        ).total_tokens
                    ),
                    max_tokens=max_tpm,
                    work_name=f"frames_classify:{work_unit}",
                )
            else:
                sub_groups = [list(range(len(batch)))]
            for sub_idx, idxs in enumerate(sub_groups):
                sub_work_unit = (
                    work_unit if len(sub_groups) == 1 else f"{work_unit}:part{sub_idx + 1}"
                )
                sub_images = [images[i] for i in idxs]
                with llm_operation(
                    stage="frames_classify", work_unit=sub_work_unit, optional=True
                ) as op:
                    raw = await llm.call(
                        prompt=prompt,
                        models=models,
                        images=sub_images,
                        on_usage=_track_usage,
                        response_json=True,
                        effort=effort,
                    )
                    verdicts = _parse_verdicts(raw)
                    if not isinstance(verdicts, list):
                        op.reject("schema_error")
                        raise LlmOutputError(
                            "ответ классификации режимов должен содержать список вердиктов",
                            reason="schema_error",
                        )
                    op.accept()
                for v in verdicts:
                    if not isinstance(v, dict):
                        continue
                    local_pos = int(v.get("idx", 0))
                    if 1 <= local_pos <= len(idxs):
                        by_idx[idxs[local_pos - 1] + 1] = v
        except TaskOwnershipLost:
            raise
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
        batch_verdicts: dict[int, dict] = {}
        for offset in range(len(batch)):
            v = by_idx.get(offset + 1)
            if v is not None:
                batch_verdicts[offset + 1] = v
                pending[start + offset] = v
        if checkpoint_store is not None:
            await checkpoint_store.save_classify_batch(
                work_unit,
                batch_fp,
                batch_verdicts,
                model=used_model[0] or (models[0] if models else None),
                effort=effort,
            )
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
    *,
    checkpoint_store: VideoFrameCheckpointStore | None = None,
    video_sha256: str | None = None,
    frame_hashes: dict[Path, str] | None = None,
) -> list[SlideImage]:
    """QC + подписи (дизайн §5.F): keep/drop, caption, группы семантических
    дублей (из группы остаётся первый keep). Ошибка парсинга батча —
    деградация: батч возвращается как есть, без подписей."""
    base_prompt = (prompts_dir / "frames_qc_v1.md").read_text(encoding="utf-8")
    tuning_fp = tuning_fingerprint(tuning) if checkpoint_store is not None else ""
    prompt_fp = (
        prompt_fingerprint("frames_qc_v1.md", base_prompt) if checkpoint_store is not None else ""
    )
    result: list[SlideImage] = []
    for start in range(0, len(items), tuning.vlm_batch):
        batch = items[start : start + tuning.vlm_batch]
        end = start + len(batch) - 1
        work_unit = f"batch:{start}:{end}"
        srt_texts = [srt_text_at(item.timestamp) for item in batch]

        by_idx: dict[int, dict] | None = None
        batch_fp = ""
        if checkpoint_store is not None:
            frame_entries = []
            for item, srt_text in zip(batch, srt_texts, strict=True):
                img_sha = (frame_hashes or {}).get(item.path)
                if img_sha is None:
                    img_sha, _ = sha256_file_sync(item.path)
                frame_entries.append(
                    {
                        "timestamp": round(item.timestamp or 0.0, 6),
                        "filename": item.path.name,
                        "image_sha256": img_sha,
                        "srt_text": srt_text,
                    }
                )
            batch_fp = qc_batch_fingerprint(
                video_sha256=video_sha256 or "",
                tuning_fp=tuning_fp,
                prompt_fp=prompt_fp,
                start=start,
                end=end,
                frame_entries=frame_entries,
                allowed_models=models,
                effort=effort,
            )
            by_idx = await checkpoint_store.load_qc_batch(
                work_unit,
                batch_fp,
                allowed_models=models,
                expected_effort=effort,
            )

        if by_idx is None:
            images = [_encode_jpeg(cv2.imread(str(item.path))) for item in batch]
            used_model: list[str | None] = [None]

            async def _track_usage(payload: dict, _used: list[str | None] = used_model) -> None:
                if isinstance(payload, dict) and payload.get("model"):
                    _used[0] = str(payload["model"])
                if on_usage is not None:
                    res = on_usage(payload)
                    if inspect.isawaitable(res):
                        await res

            max_tpm = _effective_tpm_for(llm, models)
            try:
                if max_tpm is not None:
                    sub_groups = split_work_items_once(
                        list(range(len(batch))),
                        estimate_tokens=lambda idxs, _imgs=images, _b=batch, _s=srt_texts: (
                            estimate_input_tokens(
                                prompt=(
                                    f"{base_prompt}\n\nКадры:\n"
                                    f"{_build_qc_legend(_b, _s, list(idxs))}"
                                ),
                                images=[_imgs[i] for i in idxs],
                                response_json=True,
                            ).total_tokens
                        ),
                        max_tokens=max_tpm,
                        work_name=f"frames_qc:{work_unit}",
                    )
                else:
                    sub_groups = [list(range(len(batch)))]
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

            merged_idx: dict[int, dict] = {}
            qc_abort = False
            qc_parse_failed = False
            dup_group_offset = 0
            for sub_idx, idxs in enumerate(sub_groups):
                sub_work_unit = (
                    work_unit if len(sub_groups) == 1 else f"{work_unit}:part{sub_idx + 1}"
                )
                legend = _build_qc_legend(batch, srt_texts, idxs)
                sub_images = [images[i] for i in idxs]
                with llm_operation(stage="frames_qc", work_unit=sub_work_unit, optional=True) as op:
                    try:
                        raw = await llm.call(
                            prompt=f"{base_prompt}\n\nКадры:\n{legend}",
                            models=models,
                            images=sub_images,
                            on_usage=_track_usage,
                            response_json=True,
                            effort=effort,
                        )
                    except TaskOwnershipLost:
                        raise
                    except Exception as error:  # noqa: BLE001 — деградация при недоступности LLM
                        skip_reason = _skip_reason_for(error)
                        logger.warning(
                            "QC-стадия недоступна (%s): оставшиеся кадры сохраняются без подписей",
                            error,
                        )
                        for rem_start in range(
                            start + tuning.vlm_batch, len(items), tuning.vlm_batch
                        ):
                            rem_end = min(rem_start + tuning.vlm_batch, len(items)) - 1
                            record_skipped_operation(
                                stage="frames_qc",
                                work_unit=f"batch:{rem_start}:{rem_end}",
                                reason=skip_reason,
                            )
                        result.extend(items[start:])
                        qc_abort = True
                        break
                    try:
                        verdicts = _parse_verdicts(raw)
                        if not isinstance(verdicts, list):
                            raise TypeError("verdicts must be a list")
                        sub_max_group = 0
                        for v in verdicts:
                            if not isinstance(v, dict):
                                continue
                            local_pos = int(v["idx"])
                            if 1 <= local_pos <= len(idxs):
                                entry = dict(v)
                                group = entry.get("dup_group")
                                if (
                                    len(sub_groups) > 1
                                    and isinstance(group, int)
                                    and not isinstance(group, bool)
                                    and group > 0
                                ):
                                    if group > sub_max_group:
                                        sub_max_group = group
                                    entry["dup_group"] = group + dup_group_offset
                                merged_idx[idxs[local_pos - 1] + 1] = entry
                        dup_group_offset += sub_max_group
                        op.accept()
                    except (json.JSONDecodeError, ValueError, TypeError, KeyError) as error:
                        reason = (
                            "invalid_json"
                            if isinstance(error, json.JSONDecodeError)
                            else "schema_error"
                        )
                        op.reject(reason)
                        logger.warning("QC-батч не распарсен (%s): кадры остаются без QC", error)
                        result.extend(batch)
                        qc_parse_failed = True
                        break
            if qc_abort:
                break
            if qc_parse_failed:
                continue
            by_idx = merged_idx
            if checkpoint_store is not None:
                await checkpoint_store.save_qc_batch(
                    work_unit,
                    batch_fp,
                    by_idx,
                    model=used_model[0] or (models[0] if models else None),
                    effort=effort,
                )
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
