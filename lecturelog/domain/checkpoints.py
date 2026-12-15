from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from lecturelog.domain.durable_inputs import StoredArtifactRef, safe_input_filename

logger = logging.getLogger(__name__)


def parse_srt_time(value: str) -> float:
    """Разобрать SRT-таймкод (HH:MM:SS,mmm или MM:SS,mmm) в секунды без импорта infrastructure."""
    text = value.strip().replace(",", ".")
    parts = text.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    raise ValueError(f"Некорректный SRT-таймкод: {value!r}")


CHECKPOINTS_SCHEMA_VERSION = 1
TRANSCRIPT_PROCESSING_VERSION = "transcribe_v1"
TOPICS_PLAN_PROCESSING_VERSION = "plan_v1"
UNIFIED_PLAN_PROCESSING_VERSION = "unified_plan_v1"
TOPIC_SUBSPLIT_PROCESSING_VERSION = "subsplit_v1"
SECTION_PLAN_PROCESSING_VERSION = "section_plan_v1"
SECTION_RENDER_PROCESSING_VERSION = "render_v1"
FINAL_STRUCTURE_PROCESSING_VERSION = "final_structure_v1"
DECK_PAGES_PROCESSING_VERSION = "deck_render_dpi200_v1"
SLIDE_CATALOG_PROCESSING_VERSION = "slide_catalog_v1"
SLIDE_SEMANTIC_VERIFY_PROCESSING_VERSION = "slide_semantic_verify_v1"
SLIDE_SEMANTIC_RECHECK_PROCESSING_VERSION = "slide_semantic_recheck_v1"
LEGACY_SLIDE_MATCH_TOPICS_PROCESSING_VERSION = "slide_match_topics_v1"
LEGACY_SLIDE_MATCH_SECTIONS_PROCESSING_VERSION = "slide_match_sections_v1"
DEFAULT_QUALITY_POLICY_VERSION = "v1"

_SLIDE_MARKER_RE = re.compile(r"<!--\s*slide:\d+\s*-->")


def task_checkpoints_prefix(task_id: str) -> str:
    """Префикс чекпоинтов текущей задачи, строго изолированный от других задач и results/."""
    return f"tasks/{task_id}/checkpoints/"


def is_valid_checkpoint_key(task_id: str, key: str) -> bool:
    """Проверить, что ключ объекта лежит внутри tasks/<task_id>/checkpoints/ без traversal."""
    if not key or "\x00" in key:
        return False
    parts = PurePosixPath(key).parts
    if ".." in parts:
        return False
    return key.startswith(task_checkpoints_prefix(task_id))


def transcript_checkpoint_key(task_id: str, sha256: str) -> str:
    return f"{task_checkpoints_prefix(task_id)}transcript/{sha256}.srt"


def topics_plan_checkpoint_key(task_id: str, plan_id: str, sha256: str) -> str:
    return f"{task_checkpoints_prefix(task_id)}plan/{plan_id}/{sha256}.json"


def topic_subsplit_checkpoint_key(task_id: str, plan_id: str, topic_index: int, sha256: str) -> str:
    return f"{task_checkpoints_prefix(task_id)}subsplit/{plan_id}/topic_{topic_index}_{sha256}.json"


def section_plan_checkpoint_key(task_id: str, plan_id: str, sha256: str) -> str:
    return f"{task_checkpoints_prefix(task_id)}section_plan/{plan_id}/{sha256}.json"


def rendered_section_checkpoint_key(
    task_id: str, plan_id: str, section_index: int, sha256: str
) -> str:
    prefix = task_checkpoints_prefix(task_id)
    return f"{prefix}sections/{plan_id}/section_{section_index}_{sha256}.json"


def final_structure_checkpoint_key(task_id: str, sha256: str) -> str:
    return f"{task_checkpoints_prefix(task_id)}final_structure/{sha256}.json"


def deck_pages_checkpoint_key(task_id: str, sha256: str) -> str:
    return f"{task_checkpoints_prefix(task_id)}deck/manifest_{sha256}.json"


def deck_page_image_checkpoint_key(task_id: str, filename: str, sha256: str) -> str:
    safe_name = safe_input_filename(filename, default="slide.png")
    return f"{task_checkpoints_prefix(task_id)}deck/pages/{sha256[:16]}-{safe_name}"


def slide_catalog_batch_checkpoint_key(task_id: str, work_unit: str, sha256: str) -> str:
    safe_unit = _safe_key_segment(work_unit, default="batch")
    return f"{task_checkpoints_prefix(task_id)}slide_catalog/{safe_unit}_{sha256[:16]}.json"


def slide_semantic_verify_checkpoint_key(
    task_id: str, plan_id: str, slide_num: int, sha256: str
) -> str:
    safe_plan = _safe_key_segment(plan_id or "noplan", default="noplan")
    return (
        f"{task_checkpoints_prefix(task_id)}slide_verify/{safe_plan}/"
        f"slide_{slide_num}_{sha256[:16]}.json"
    )


def slide_semantic_recheck_checkpoint_key(
    task_id: str, plan_id: str, slide_num: int, sha256: str
) -> str:
    safe_plan = _safe_key_segment(plan_id or "noplan", default="noplan")
    return (
        f"{task_checkpoints_prefix(task_id)}slide_recheck/{safe_plan}/"
        f"slide_{slide_num}_{sha256[:16]}.json"
    )


def legacy_slide_match_topics_checkpoint_key(task_id: str, plan_id: str, sha256: str) -> str:
    safe_plan = _safe_key_segment(plan_id or "noplan", default="noplan")
    return f"{task_checkpoints_prefix(task_id)}slide_match_topics/{safe_plan}/{sha256[:16]}.json"


def legacy_slide_match_section_checkpoint_key(
    task_id: str, plan_id: str, topic_index: int, sha256: str
) -> str:
    safe_plan = _safe_key_segment(plan_id or "noplan", default="noplan")
    return (
        f"{task_checkpoints_prefix(task_id)}slide_match_sections/{safe_plan}/"
        f"topic_{topic_index}_{sha256[:16]}.json"
    )


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_models_set(models: Sequence[str]) -> list[str]:
    """Канонический набор моделей стадии без зависимости от порядка равноценных резервов."""
    return sorted({model.strip().lower() for model in models if model and model.strip()})


def is_model_allowed(recorded_model: str | None, allowed_models: Sequence[str]) -> bool:
    """Проверить, что фактическая модель чекпоинта по-прежнему разрешена политикой стадии."""
    if not recorded_model:
        return True
    allowed = set(canonical_models_set(allowed_models))
    if not allowed:
        return True
    return recorded_model.strip().lower() in allowed


def compute_plan_id(plan_fingerprint: str, topics_data: Sequence[dict[str, Any]]) -> str:
    """Детерминированный идентификатор версии плана (меняется при смене входа или состава тем)."""
    digest = _canonical_sha256(
        {
            "plan_fingerprint": plan_fingerprint,
            "topics": [
                {
                    "title": str(item["title"]),
                    "start": str(item["start"]),
                    "end": str(item["end"]),
                }
                for item in topics_data
            ],
        }
    )
    return f"plan-{digest[:24]}"


def compute_transcript_fingerprint(
    *,
    media_sha256: str,
    processing_version: str = TRANSCRIPT_PROCESSING_VERSION,
    transcribe_settings: dict[str, Any] | None = None,
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
) -> str:
    return _canonical_sha256(
        {
            "kind": "transcript",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "media_sha256": media_sha256,
            "transcribe_settings": dict(sorted((transcribe_settings or {}).items())),
        }
    )


def compute_topics_plan_fingerprint(
    *,
    srt_sha256: str,
    cue_count: int,
    compact_transcript: bool,
    representation_version: str,
    prompt_file: str,
    prompt_sha256: str,
    effort: str,
    models: Sequence[str],
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
    processing_version: str = TOPICS_PLAN_PROCESSING_VERSION,
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
) -> str:
    return _canonical_sha256(
        {
            "kind": "topics_plan",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "quality_policy_version": quality_policy_version,
            "srt_sha256": srt_sha256,
            "cue_count": int(cue_count),
            "compact_transcript": bool(compact_transcript),
            "representation_version": representation_version,
            "prompt_file": prompt_file,
            "prompt_sha256": prompt_sha256,
            "effort": effort.strip().lower(),
            "allowed_models": canonical_models_set(models),
        }
    )


def compute_unified_plan_fingerprint(
    *,
    srt_sha256: str,
    cue_count: int,
    compact_transcript: bool,
    representation_version: str,
    prompt_file: str,
    prompt_sha256: str,
    effort: str,
    models: Sequence[str],
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
    processing_version: str = UNIFIED_PLAN_PROCESSING_VERSION,
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
) -> str:
    """Отпечаток единого плана (не пересекается с двухэтапным topics_plan)."""
    return _canonical_sha256(
        {
            "kind": "unified_plan",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "quality_policy_version": quality_policy_version,
            "srt_sha256": srt_sha256,
            "cue_count": int(cue_count),
            "compact_transcript": bool(compact_transcript),
            "representation_version": representation_version,
            "prompt_file": prompt_file,
            "prompt_sha256": prompt_sha256,
            "effort": effort.strip().lower(),
            "allowed_models": canonical_models_set(models),
        }
    )


def compute_topic_subsplit_fingerprint(
    *,
    plan_id: str,
    plan_fingerprint: str,
    topic_index: int,
    topic_title: str,
    topic_start: str,
    topic_end: str,
    fragment_sha256: str,
    srt_sha256: str,
    compact_transcript: bool,
    representation_version: str,
    prompt_file: str,
    prompt_sha256: str,
    effort: str,
    models: Sequence[str],
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
    processing_version: str = TOPIC_SUBSPLIT_PROCESSING_VERSION,
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
) -> str:
    return _canonical_sha256(
        {
            "kind": "topic_subsplit",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "quality_policy_version": quality_policy_version,
            "plan_id": plan_id,
            "plan_fingerprint": plan_fingerprint,
            "topic_index": int(topic_index),
            "topic": {
                "title": topic_title,
                "start": topic_start,
                "end": topic_end,
            },
            "fragment_sha256": fragment_sha256,
            "srt_sha256": srt_sha256,
            "compact_transcript": bool(compact_transcript),
            "representation_version": representation_version,
            "prompt_file": prompt_file,
            "prompt_sha256": prompt_sha256,
            "effort": effort.strip().lower(),
            "allowed_models": canonical_models_set(models),
        }
    )


def compute_section_plan_fingerprint(
    *,
    plan_id: str,
    plan_fingerprint: str,
    srt_sha256: str,
    cue_count: int,
    subsplit_deps: Sequence[tuple[int, str, str]],
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
    processing_version: str = SECTION_PLAN_PROCESSING_VERSION,
) -> str:
    return _canonical_sha256(
        {
            "kind": "section_plan",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "plan_id": plan_id,
            "plan_fingerprint": plan_fingerprint,
            "srt_sha256": srt_sha256,
            "cue_count": int(cue_count),
            "subsplits": [
                {
                    "topic_index": int(idx),
                    "fingerprint": fp,
                    "artifact_sha256": sha,
                }
                for idx, fp, sha in sorted(subsplit_deps, key=lambda item: item[0])
            ],
        }
    )


def compute_rendered_section_fingerprint(
    *,
    plan_id: str,
    section_plan_fingerprint: str,
    srt_sha256: str,
    section_index: int,
    title: str,
    start: str,
    end: str,
    cue_range: tuple[int, int] | None,
    fragment_sha256: str,
    compact_transcript: bool,
    representation_version: str,
    slide_context_sha256: str,
    images_sha256: Sequence[str],
    prompt_file: str,
    prompt_sha256: str,
    effort: str,
    models: Sequence[str],
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
    processing_version: str = SECTION_RENDER_PROCESSING_VERSION,
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
) -> str:
    return _canonical_sha256(
        {
            "kind": "rendered_section",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "quality_policy_version": quality_policy_version,
            "plan_id": plan_id,
            "section_plan_fingerprint": section_plan_fingerprint,
            "srt_sha256": srt_sha256,
            "section_index": int(section_index),
            "section": {
                "title": title,
                "start": start,
                "end": end,
                "cue_range": [int(cue_range[0]), int(cue_range[1])]
                if cue_range is not None
                else None,
            },
            "fragment_sha256": fragment_sha256,
            "compact_transcript": bool(compact_transcript),
            "representation_version": representation_version,
            "slide_context_sha256": slide_context_sha256,
            "images_sha256": list(images_sha256),
            "prompt_file": prompt_file,
            "prompt_sha256": prompt_sha256,
            "effort": effort.strip().lower(),
            "allowed_models": canonical_models_set(models),
        }
    )


def compute_final_structure_fingerprint(
    *,
    srt_sha256: str,
    media_kind: str,
    slides_origin: str,
    slides_signature: str,
    structurize_config: dict[str, Any] | None = None,
    plan_id: str | None = None,
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
    processing_version: str = FINAL_STRUCTURE_PROCESSING_VERSION,
) -> str:
    return _canonical_sha256(
        {
            "kind": "final_structure",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "srt_sha256": srt_sha256,
            "media_kind": media_kind,
            "slides_origin": slides_origin,
            "slides_signature": slides_signature,
            "structurize_config": structurize_config or {},
            "plan_id": plan_id,
        }
    )


def compute_deck_pages_fingerprint(
    *,
    deck_sha256: str,
    deck_suffix: str,
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
    processing_version: str = DECK_PAGES_PROCESSING_VERSION,
) -> str:
    """Отпечаток рендера страниц колоды: зависит только от колоды и версии её обработки."""
    return _canonical_sha256(
        {
            "kind": "deck_pages",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "deck_sha256": deck_sha256,
            "deck_suffix": deck_suffix.strip().lower(),
        }
    )


def compute_slide_catalog_batch_fingerprint(
    *,
    work_unit: str,
    pages: Sequence[dict[str, Any]],
    prompt_file: str,
    prompt_sha256: str,
    effort: str | None,
    models: Sequence[str],
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
    processing_version: str = SLIDE_CATALOG_PROCESSING_VERSION,
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
) -> str:
    """Отпечаток группы каталога: зависит только от страниц колоды и обработки каталога."""
    return _canonical_sha256(
        {
            "kind": "slide_catalog_batch",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "quality_policy_version": quality_policy_version,
            "work_unit": work_unit,
            "pages": list(pages),
            "prompt_file": prompt_file,
            "prompt_sha256": prompt_sha256,
            "effort": (effort or "").strip().lower(),
            "allowed_models": canonical_models_set(models),
        }
    )


def compute_slide_semantic_verify_fingerprint(
    *,
    plan_id: str,
    section_layout_sha256: str,
    srt_sha256: str,
    slide_num: int,
    catalog_entry_sha256: str,
    candidates_payload_sha256: str,
    slide_window: tuple[float, float] | None,
    prompt_file: str,
    prompt_sha256: str,
    effort: str | None,
    models: Sequence[str],
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
    processing_version: str = SLIDE_SEMANTIC_VERIFY_PROCESSING_VERSION,
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
) -> str:
    """Отпечаток проверки привязки: зависит от каталога, плана, реплик и окна слайда."""
    return _canonical_sha256(
        {
            "kind": "slide_semantic_verify",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "quality_policy_version": quality_policy_version,
            "plan_id": plan_id,
            "section_layout_sha256": section_layout_sha256,
            "srt_sha256": srt_sha256,
            "slide_num": int(slide_num),
            "catalog_entry_sha256": catalog_entry_sha256,
            "candidates_payload_sha256": candidates_payload_sha256,
            "slide_window": (
                [round(float(slide_window[0]), 6), round(float(slide_window[1]), 6)]
                if slide_window is not None
                else None
            ),
            "prompt_file": prompt_file,
            "prompt_sha256": prompt_sha256,
            "effort": (effort or "").strip().lower(),
            "allowed_models": canonical_models_set(models),
        }
    )


def compute_slide_semantic_recheck_fingerprint(
    *,
    verify_fingerprint: str,
    first_verdict_section_id: int,
    first_verdict_tier: str,
    effort: str | None,
    models: Sequence[str],
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
    processing_version: str = SLIDE_SEMANTIC_RECHECK_PROCESSING_VERSION,
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
) -> str:
    """Отпечаток независимого подтверждения сильного вердикта."""
    return _canonical_sha256(
        {
            "kind": "slide_semantic_recheck",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "quality_policy_version": quality_policy_version,
            "verify_fingerprint": verify_fingerprint,
            "first_verdict_section_id": int(first_verdict_section_id),
            "first_verdict_tier": first_verdict_tier,
            "effort": (effort or "").strip().lower(),
            "allowed_models": canonical_models_set(models),
        }
    )


def compute_legacy_slide_match_topics_fingerprint(
    *,
    plan_id: str,
    plan_fingerprint: str,
    srt_sha256: str,
    topics_data: Sequence[dict[str, Any]],
    slide_images_sha256: Sequence[str],
    prompt_file: str,
    prompt_sha256: str,
    effort: str | None,
    models: Sequence[str],
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
    processing_version: str = LEGACY_SLIDE_MATCH_TOPICS_PROCESSING_VERSION,
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
) -> str:
    return _canonical_sha256(
        {
            "kind": "legacy_slide_match_topics",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "quality_policy_version": quality_policy_version,
            "plan_id": plan_id,
            "plan_fingerprint": plan_fingerprint,
            "srt_sha256": srt_sha256,
            "topics": [
                {
                    "title": str(item["title"]),
                    "start": str(item["start"]),
                    "end": str(item["end"]),
                }
                for item in topics_data
            ],
            "slide_images_sha256": list(slide_images_sha256),
            "prompt_file": prompt_file,
            "prompt_sha256": prompt_sha256,
            "effort": (effort or "").strip().lower(),
            "allowed_models": canonical_models_set(models),
        }
    )


def compute_legacy_slide_match_section_fingerprint(
    *,
    plan_id: str,
    section_plan_fingerprint: str,
    srt_sha256: str,
    topic_index: int,
    sections_data: Sequence[dict[str, Any]],
    slide_indices: Sequence[int],
    slide_images_sha256: Sequence[str],
    prompt_file: str,
    prompt_sha256: str,
    effort: str | None,
    models: Sequence[str],
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION,
    processing_version: str = LEGACY_SLIDE_MATCH_SECTIONS_PROCESSING_VERSION,
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
) -> str:
    return _canonical_sha256(
        {
            "kind": "legacy_slide_match_section",
            "schema_version": schema_version,
            "processing_version": processing_version,
            "quality_policy_version": quality_policy_version,
            "plan_id": plan_id,
            "section_plan_fingerprint": section_plan_fingerprint,
            "srt_sha256": srt_sha256,
            "topic_index": int(topic_index),
            "sections": [
                {
                    "title": str(item["title"]),
                    "start": str(item["start"]),
                    "end": str(item["end"]),
                }
                for item in sections_data
            ],
            "slide_indices": [int(i) for i in slide_indices],
            "slide_images_sha256": list(slide_images_sha256),
            "prompt_file": prompt_file,
            "prompt_sha256": prompt_sha256,
            "effort": (effort or "").strip().lower(),
            "allowed_models": canonical_models_set(models),
        }
    )


def validate_rendered_section_content(content: Any) -> str:
    """Проверить полноту оформленного раздела: не пустой, не обрывок кода/формулы."""
    if not isinstance(content, str):
        raise ValueError("содержимое раздела должно быть строкой")
    cleaned = content.strip()
    if not cleaned:
        raise ValueError("содержимое раздела пустое")
    if not _SLIDE_MARKER_RE.sub("", cleaned).strip():
        raise ValueError("раздел содержит только маркеры слайдов без текста")

    fence_char: str | None = None
    fence_len = 0
    in_display_math = False
    for raw_line in cleaned.splitlines():
        stripped = raw_line.lstrip()
        if fence_char is None:
            if stripped.startswith("```") or stripped.startswith("~~~"):
                ch = stripped[0]
                run_len = len(stripped) - len(stripped.lstrip(ch))
                fence_char = ch
                fence_len = run_len
                continue
            if stripped.strip() == "$$":
                in_display_math = not in_display_math
        else:
            if (
                stripped.startswith(fence_char * fence_len)
                and stripped.strip(fence_char).strip() == ""
            ):
                fence_char = None
                fence_len = 0

    if fence_char is not None:
        raise ValueError("обрывок раздела: незакрытый блок кода")
    if in_display_math:
        raise ValueError("обрывок раздела: незакрытый блок формул")
    return cleaned


def _validate_time_item(item: Any, *, require_end: bool, label: str) -> dict[str, str]:
    if not isinstance(item, dict):
        raise ValueError(f"{label}: элемент должен быть словарём")
    title = item.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"{label}: отсутствует непустой title")
    raw_start = item.get("start")
    if not isinstance(raw_start, str) or not raw_start.strip():
        raise ValueError(f"{label}: отсутствует start")
    try:
        start_s = parse_srt_time(raw_start)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label}: некорректный start={raw_start!r}") from exc
    if start_s < 0:
        raise ValueError(f"{label}: отрицательный start={raw_start!r}")

    raw_end = item.get("end")
    result: dict[str, str] = {"title": title.strip(), "start": raw_start.strip()}
    if raw_end in (None, ""):
        if require_end:
            raise ValueError(f"{label}: отсутствует end")
        return result
    if not isinstance(raw_end, str):
        raise ValueError(f"{label}: некорректный тип end")
    try:
        end_s = parse_srt_time(raw_end)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label}: некорректный end={raw_end!r}") from exc
    if end_s <= start_s:
        raise ValueError(f"{label}: end ({raw_end}) <= start ({raw_start})")
    result["end"] = raw_end.strip()
    return result


def validate_topics_data(topics_data: Any) -> list[dict[str, str]]:
    """Проверить полноту и корректность списка тем перед сохранением или загрузкой."""
    if not isinstance(topics_data, list) or not topics_data:
        raise ValueError("topics_plan должен быть непустым списком тем")
    return [
        _validate_time_item(item, require_end=True, label=f"topic[{idx}]")
        for idx, item in enumerate(topics_data)
    ]


def validate_topic_sections(sections_data: Any) -> list[dict[str, str]]:
    """Проверить полноту и корректность разбиения одной темы на разделы."""
    if not isinstance(sections_data, list) or not sections_data:
        raise ValueError("topic_subsplit должен быть непустым списком разделов")
    return [
        _validate_time_item(item, require_end=True, label=f"section[{idx}]")
        for idx, item in enumerate(sections_data)
    ]


def validate_plan_boundaries(
    topics_sections: Sequence[Sequence[dict[str, Any]]],
    cue_ranges: Sequence[tuple[int, int]] | None,
    cue_count: int,
) -> list[list[dict[str, str]]]:
    """Проверить инвариант границ: каждая исходная реплика 1..N покрыта ровно раз, пустых нет."""
    if not isinstance(topics_sections, Sequence) or isinstance(topics_sections, (str, bytes)):
        raise ValueError("topics_sections должен быть последовательностью списков разделов")

    validated_topics: list[list[dict[str, str]]] = []
    flat_count = 0
    for topic_idx, sections in enumerate(topics_sections):
        if not isinstance(sections, Sequence) or isinstance(sections, (str, bytes)):
            raise ValueError(f"topics_sections[{topic_idx}] должен быть списком")
        validated_sections = [
            _validate_time_item(
                section, require_end=True, label=f"topic[{topic_idx}].section[{sec_idx}]"
            )
            for sec_idx, section in enumerate(sections)
        ]
        validated_topics.append(validated_sections)
        flat_count += len(validated_sections)

    if flat_count == 0:
        raise ValueError("план не содержит ни одного раздела")

    if cue_count > 0:
        if cue_ranges is None:
            raise ValueError("отсутствуют cue_ranges при непустом транскрипте")
        if len(cue_ranges) != flat_count:
            raise ValueError(
                f"число cue_ranges ({len(cue_ranges)}) не совпадает "
                f"с числом разделов ({flat_count})"
            )
        expected_start = 1
        for sec_idx, pair in enumerate(cue_ranges):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"некорректный cue_range[{sec_idx}]")
            first, last = int(pair[0]), int(pair[1])
            if first > last:
                raise ValueError(f"пустой раздел в cue_range[{sec_idx}]: ({first}, {last})")
            if first != expected_start:
                raise ValueError(
                    f"нарушено покрытие реплик в cue_range[{sec_idx}]: "
                    f"ожидалась реплика {expected_start}, получена {first}"
                )
            if last > cue_count:
                raise ValueError(
                    f"cue_range[{sec_idx}] выходит за число реплик ({last} > {cue_count})"
                )
            expected_start = last + 1
        if expected_start != cue_count + 1:
            raise ValueError(
                f"не все реплики покрыты: завершено на {expected_start - 1} из {cue_count}"
            )
    return validated_topics


class TranscriptCheckpointRef(BaseModel):
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    processing_version: str = TRANSCRIPT_PROCESSING_VERSION
    fingerprint: str
    srt_sha256: str
    cue_count: int
    transcribe_provider: str | None = None
    transcribe_model: str | None = None
    artifact: StoredArtifactRef
    created_at: str


class TopicsPlanCheckpointRef(BaseModel):
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    processing_version: str = TOPICS_PLAN_PROCESSING_VERSION
    plan_id: str
    fingerprint: str
    srt_sha256: str
    topic_count: int
    model: str | None = None
    effort: str | None = None
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION
    artifact: StoredArtifactRef
    created_at: str


class TopicSubsplitCheckpointRef(BaseModel):
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    processing_version: str = TOPIC_SUBSPLIT_PROCESSING_VERSION
    plan_id: str
    topic_index: int
    fingerprint: str
    srt_sha256: str
    section_count: int
    model: str | None = None
    effort: str | None = None
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION
    fallback_used: bool = False
    artifact: StoredArtifactRef
    created_at: str


class SectionPlanCheckpointRef(BaseModel):
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    processing_version: str = SECTION_PLAN_PROCESSING_VERSION
    plan_id: str
    fingerprint: str
    srt_sha256: str
    topic_count: int
    section_count: int
    cue_count: int
    artifact: StoredArtifactRef
    created_at: str


class RenderedSectionCheckpointRef(BaseModel):
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    processing_version: str = SECTION_RENDER_PROCESSING_VERSION
    plan_id: str
    section_index: int
    fingerprint: str
    srt_sha256: str
    content_sha256: str
    model: str | None = None
    effort: str | None = None
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION
    artifact: StoredArtifactRef
    created_at: str


class FinalStructureCheckpointRef(BaseModel):
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    processing_version: str = FINAL_STRUCTURE_PROCESSING_VERSION
    plan_id: str | None = None
    fingerprint: str
    srt_sha256: str
    media_kind: str
    slides_origin: str
    topic_count: int
    section_count: int
    artifact: StoredArtifactRef
    created_at: str


class DeckPagesCheckpointRef(BaseModel):
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    processing_version: str = DECK_PAGES_PROCESSING_VERSION
    fingerprint: str
    deck_sha256: str
    page_count: int
    artifact: StoredArtifactRef
    created_at: str


class SlideCatalogBatchCheckpointRef(BaseModel):
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    processing_version: str = SLIDE_CATALOG_PROCESSING_VERSION
    work_unit: str
    slide_nums: list[int]
    fingerprint: str
    model: str | None = None
    effort: str | None = None
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION
    artifact: StoredArtifactRef
    created_at: str


class SlideSemanticVerifyCheckpointRef(BaseModel):
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    processing_version: str = SLIDE_SEMANTIC_VERIFY_PROCESSING_VERSION
    plan_id: str
    slide_num: int
    decision: str
    fingerprint: str
    srt_sha256: str
    model: str | None = None
    effort: str | None = None
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION
    artifact: StoredArtifactRef
    created_at: str


class SlideSemanticRecheckCheckpointRef(BaseModel):
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    processing_version: str = SLIDE_SEMANTIC_RECHECK_PROCESSING_VERSION
    plan_id: str
    slide_num: int
    confirmed: bool
    fingerprint: str
    verify_fingerprint: str
    srt_sha256: str
    model: str | None = None
    effort: str | None = None
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION
    artifact: StoredArtifactRef
    created_at: str


class LegacySlideMatchTopicsCheckpointRef(BaseModel):
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    processing_version: str = LEGACY_SLIDE_MATCH_TOPICS_PROCESSING_VERSION
    plan_id: str
    fingerprint: str
    srt_sha256: str
    topic_count: int
    model: str | None = None
    effort: str | None = None
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION
    artifact: StoredArtifactRef
    created_at: str


class LegacySlideMatchSectionCheckpointRef(BaseModel):
    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    processing_version: str = LEGACY_SLIDE_MATCH_SECTIONS_PROCESSING_VERSION
    plan_id: str
    topic_index: int
    fingerprint: str
    srt_sha256: str
    model: str | None = None
    effort: str | None = None
    quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION
    artifact: StoredArtifactRef
    created_at: str


class IndeterminateUnitRef(BaseModel):
    """Запись неопределённого исхода единицы (ответ потерян до фиксации или таймаут)."""

    stage: str
    work_unit: str
    attempts: int = 1
    reason: str
    model: str | None = None
    effort: str | None = None
    updated_at: str


class TaskCheckpoints(BaseModel):
    """Версионированный реестр чекпоинтов текущей задачи в БД (без содержимого лекции)."""

    schema_version: int = CHECKPOINTS_SCHEMA_VERSION
    transcript: TranscriptCheckpointRef | None = None
    topics_plan: TopicsPlanCheckpointRef | None = None
    topic_subsplits: dict[str, TopicSubsplitCheckpointRef] = Field(default_factory=dict)
    section_plan: SectionPlanCheckpointRef | None = None
    rendered_sections: dict[str, RenderedSectionCheckpointRef] = Field(default_factory=dict)
    final_structure: FinalStructureCheckpointRef | None = None
    deck_pages: DeckPagesCheckpointRef | None = None
    slide_catalog_batches: dict[str, SlideCatalogBatchCheckpointRef] = Field(default_factory=dict)
    slide_semantic_verifications: dict[str, SlideSemanticVerifyCheckpointRef] = Field(
        default_factory=dict
    )
    slide_semantic_rechecks: dict[str, SlideSemanticRecheckCheckpointRef] = Field(
        default_factory=dict
    )
    legacy_slide_match_topics: LegacySlideMatchTopicsCheckpointRef | None = None
    legacy_slide_match_sections: dict[str, LegacySlideMatchSectionCheckpointRef] = Field(
        default_factory=dict
    )
    indeterminate_units: dict[str, IndeterminateUnitRef] = Field(default_factory=dict)

    def diagnostic_dict(self) -> dict[str, object]:
        """Безопасная сводка для диагностики и логов: с моделью и effort, без хешей и ключей."""
        return {
            "schema_version": self.schema_version,
            "transcript": (
                {
                    "present": True,
                    "processing_version": self.transcript.processing_version,
                    "cue_count": self.transcript.cue_count,
                    "transcribe_provider": self.transcript.transcribe_provider,
                    "transcribe_model": self.transcript.transcribe_model,
                }
                if self.transcript is not None
                else {"present": False}
            ),
            "topics_plan": (
                {
                    "present": True,
                    "plan_id": self.topics_plan.plan_id,
                    "processing_version": self.topics_plan.processing_version,
                    "topic_count": self.topics_plan.topic_count,
                    "model": self.topics_plan.model,
                    "effort": self.topics_plan.effort,
                    "quality_policy_version": self.topics_plan.quality_policy_version,
                }
                if self.topics_plan is not None
                else {"present": False}
            ),
            "topic_subsplits": {
                key: {
                    "plan_id": item.plan_id,
                    "processing_version": item.processing_version,
                    "section_count": item.section_count,
                    "model": item.model,
                    "effort": item.effort,
                    "quality_policy_version": item.quality_policy_version,
                    "fallback_used": item.fallback_used,
                }
                for key, item in sorted(
                    self.topic_subsplits.items(),
                    key=lambda pair: int(pair[0]) if pair[0].isdigit() else pair[0],
                )
            },
            "section_plan": (
                {
                    "present": True,
                    "plan_id": self.section_plan.plan_id,
                    "processing_version": self.section_plan.processing_version,
                    "topic_count": self.section_plan.topic_count,
                    "section_count": self.section_plan.section_count,
                    "cue_count": self.section_plan.cue_count,
                }
                if self.section_plan is not None
                else {"present": False}
            ),
            "rendered_sections": {
                key: {
                    "plan_id": item.plan_id,
                    "processing_version": item.processing_version,
                    "section_index": item.section_index,
                    "model": item.model,
                    "effort": item.effort,
                    "quality_policy_version": item.quality_policy_version,
                }
                for key, item in sorted(
                    self.rendered_sections.items(),
                    key=lambda pair: int(pair[0]) if pair[0].isdigit() else pair[0],
                )
            },
            "final_structure": (
                {
                    "present": True,
                    "plan_id": self.final_structure.plan_id,
                    "processing_version": self.final_structure.processing_version,
                    "media_kind": self.final_structure.media_kind,
                    "slides_origin": self.final_structure.slides_origin,
                    "topic_count": self.final_structure.topic_count,
                    "section_count": self.final_structure.section_count,
                }
                if self.final_structure is not None
                else {"present": False}
            ),
            "deck_pages": (
                {
                    "present": True,
                    "processing_version": self.deck_pages.processing_version,
                    "page_count": self.deck_pages.page_count,
                }
                if self.deck_pages is not None
                else {"present": False}
            ),
            "slide_catalog_batches": {
                key: {
                    "processing_version": item.processing_version,
                    "slide_nums": list(item.slide_nums),
                    "model": item.model,
                    "effort": item.effort,
                    "quality_policy_version": item.quality_policy_version,
                }
                for key, item in sorted(self.slide_catalog_batches.items())
            },
            "slide_semantic_verifications": {
                key: {
                    "plan_id": item.plan_id,
                    "slide_num": item.slide_num,
                    "decision": item.decision,
                    "model": item.model,
                    "effort": item.effort,
                    "quality_policy_version": item.quality_policy_version,
                }
                for key, item in sorted(
                    self.slide_semantic_verifications.items(),
                    key=lambda pair: int(pair[0]) if pair[0].isdigit() else pair[0],
                )
            },
            "slide_semantic_rechecks": {
                key: {
                    "plan_id": item.plan_id,
                    "slide_num": item.slide_num,
                    "confirmed": item.confirmed,
                    "model": item.model,
                    "effort": item.effort,
                    "quality_policy_version": item.quality_policy_version,
                }
                for key, item in sorted(
                    self.slide_semantic_rechecks.items(),
                    key=lambda pair: int(pair[0]) if pair[0].isdigit() else pair[0],
                )
            },
            "legacy_slide_match_topics": (
                {
                    "present": True,
                    "plan_id": self.legacy_slide_match_topics.plan_id,
                    "topic_count": self.legacy_slide_match_topics.topic_count,
                    "model": self.legacy_slide_match_topics.model,
                    "effort": self.legacy_slide_match_topics.effort,
                }
                if self.legacy_slide_match_topics is not None
                else {"present": False}
            ),
            "legacy_slide_match_sections": {
                key: {
                    "plan_id": item.plan_id,
                    "topic_index": item.topic_index,
                    "model": item.model,
                    "effort": item.effort,
                }
                for key, item in sorted(
                    self.legacy_slide_match_sections.items(),
                    key=lambda pair: int(pair[0]) if pair[0].isdigit() else pair[0],
                )
            },
            "indeterminate_units": {
                key: {
                    "stage": item.stage,
                    "work_unit": item.work_unit,
                    "attempts": item.attempts,
                    "reason": item.reason,
                    "model": item.model,
                    "effort": item.effort,
                }
                for key, item in sorted(self.indeterminate_units.items())
            },
        }


def parse_task_checkpoints(raw: dict | None) -> TaskCheckpoints:
    """Разобрать состояние чекпоинтов задачи; повреждённые метаданные безопасно сбрасываются."""
    if raw is None:
        return TaskCheckpoints()
    try:
        parsed = TaskCheckpoints.model_validate(raw)
    except ValidationError as exc:
        logger.warning("Некорректная структура checkpoints в БД, пересобираем: %s", exc)
        return TaskCheckpoints()
    if parsed.schema_version != CHECKPOINTS_SCHEMA_VERSION:
        logger.warning(
            "Неподдерживаемая schema_version checkpoints (%s), пересобираем",
            parsed.schema_version,
        )
        return TaskCheckpoints()
    return parsed


VIDEO_CHECKPOINT_SCHEMA_VERSION = 1

_SAFE_SEGMENT_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def _safe_key_segment(raw: str, *, default: str = "item") -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("-", raw.strip()).strip("-.")
    return cleaned[:96] or default


def task_checkpoint_artifact_key(
    task_id: str,
    stage: str,
    unit_key: str,
    sha256_hex: str,
) -> str:
    """Неизменяемый ключ JSON-артефакта контрольной точки внутри tasks/<task_id>/."""
    safe_stage = _safe_key_segment(stage, default="stage")
    safe_unit = _safe_key_segment(unit_key, default="unit")
    short_hash = _safe_key_segment(sha256_hex[:16], default="0" * 16)
    return f"tasks/{task_id}/checkpoints/{safe_stage}/{safe_unit}-{short_hash}.json"


def task_frame_image_key(task_id: str, filename: str, sha256_hex: str) -> str:
    """Неизменяемый ключ сохранённого видеокадра внутри tasks/<task_id>/frames/."""
    safe_name = safe_input_filename(filename, default="frame.jpg")
    short_hash = _safe_key_segment(sha256_hex[:16], default="0" * 16)
    return f"tasks/{task_id}/frames/rendered/{short_hash}-{safe_name}"


class TaskCheckpoint(BaseModel):
    """Зафиксированная контрольная точка единицы работы в PostgreSQL."""

    task_id: str
    stage: str
    unit_key: str
    schema_version: int = VIDEO_CHECKPOINT_SCHEMA_VERSION
    fingerprint: str
    artifact_key: str
    artifact_sha256: str
    artifact_size_bytes: int
    model: str | None = None
    effort: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)
