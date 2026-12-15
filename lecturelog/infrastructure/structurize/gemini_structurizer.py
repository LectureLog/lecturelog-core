from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from lecturelog.config.model_policy import DEFAULT_RENDER_LITE_MODELS
from lecturelog.domain.checkpoints import (
    DEFAULT_QUALITY_POLICY_VERSION,
    TOPIC_SUBSPLIT_PROCESSING_VERSION,
    UNIFIED_PLAN_PROCESSING_VERSION,
    canonical_models_set,
    compute_legacy_slide_match_section_fingerprint,
    compute_legacy_slide_match_topics_fingerprint,
    compute_plan_id,
    compute_rendered_section_fingerprint,
    compute_section_plan_fingerprint,
    compute_topic_subsplit_fingerprint,
    compute_topics_plan_fingerprint,
    compute_unified_plan_fingerprint,
    sha256_text,
    validate_plan_boundaries,
    validate_rendered_section_content,
    validate_topic_sections,
    validate_topics_data,
)
from lecturelog.domain.exceptions import LlmCallError, LlmOutputError, TaskOwnershipLost
from lecturelog.domain.models import Section, Topic
from lecturelog.domain.paired_render import (
    DEFAULT_PAIRED_MAX_INPUT_TOKENS,
    DEFAULT_PAIRED_MAX_OUTPUT_TOKENS,
    DEFAULT_PAIRED_MAX_SECTION_INPUT_TOKENS,
    DEFAULT_PAIRED_MAX_TOTAL_TOKENS,
    PAIRED_RENDER_RESPONSE_SCHEMA,
    PairedRenderBudget,
    PairedRenderUnit,
    PairedSectionCandidate,
    PairedSectionInput,
    build_paired_render_prompt,
    plan_paired_render_units,
    validate_paired_render_response,
)
from lecturelog.domain.ports import ProgressCallback, Structurizer, UsageCallback
from lecturelog.domain.render_routing import (
    RenderProfile,
    SectionRenderRoute,
    evaluate_rendered_section_quality,
    select_section_render_route,
)
from lecturelog.domain.slides import (
    SlideAsset,
    SlideAssignment,
    SlideCatalogEntry,
    SlidePlacement,
    StructurizeContext,
    StructurizeResult,
    TranscriptBlock,
    TranscriptRepresentationInfo,
)
from lecturelog.infrastructure.concurrency import run_bounded_stage
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.telemetry import (
    bind_task_telemetry,
    current_task_id,
    current_telemetry_sink,
    llm_operation,
    record_checkpoint_hit,
    record_indeterminate_outcome,
    record_skipped_operation,
)
from lecturelog.infrastructure.llm.token_estimator import estimate_input_tokens
from lecturelog.infrastructure.slides.alignment.anchoring import anchor_assignment
from lecturelog.infrastructure.slides.alignment.catalog import (
    detect_boilerplate_lines,
    native_text_fallback,
)
from lecturelog.infrastructure.slides.alignment.diagnostics import write_diagnostic
from lecturelog.infrastructure.slides.alignment.service import (
    AlignmentTuning,
    DocumentAlignmentService,
)
from lecturelog.infrastructure.srt import (
    build_transcript_representation_info,
    extract_compact_planning_fragment,
    extract_compact_render_fragment,
    extract_srt_cue_range,
    extract_srt_fragment,
    format_compact_planning_transcript,
    format_compact_render_transcript,
    format_srt_seconds,
    format_time,
    parse_ordered_cues,
    parse_srt_blocks,
    parse_srt_time,
    snap_sections_to_cues,
)
from lecturelog.infrastructure.structurize.slide_backfill import backfill_missing_slides
from lecturelog.infrastructure.structurize.slide_mapping import normalize_slide_mapping
from lecturelog.infrastructure.structurize.unified_plan import (
    UnifiedPlanFatalError,
    build_section_timeline_from_cue_ranges,
    infer_topic_cue_bounds,
    parse_and_validate_unified_plan,
    snap_repaired_topic_sections_to_cues,
)

if TYPE_CHECKING:
    from lecturelog.application.checkpoints import TaskCheckpointSession

logger = logging.getLogger(__name__)

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")


class SubsplitDefectError(ValueError):
    """Локальный дефект разбиения одной темы (заголовок, порядок, покрытие, границы)."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def validate_subsplit_sections(
    raw_sections: Any,
    *,
    topic_start: str,
    topic_end: str,
    ordered_cues: Sequence[TranscriptBlock] | None = None,
) -> list[dict[str, str]]:
    """Проверить разбиение одной темы: схема, русские заголовки, порядок, границы и покрытие."""
    if not isinstance(raw_sections, list) or not raw_sections:
        raise SubsplitDefectError(
            "schema_error", "Ответ subsplit должен быть непустым JSON-массивом"
        )

    topic_start_s = parse_srt_time(topic_start)
    topic_end_s = parse_srt_time(topic_end)
    topic_duration = max(0.0, topic_end_s - topic_start_s)
    bound_tol = max(15.0, topic_duration * 0.1)

    normalized: list[dict[str, str]] = []
    parsed_spans: list[tuple[float, float]] = []
    prev_start_s: float | None = None
    prev_end_s: float | None = None

    for idx, item in enumerate(raw_sections):
        if not isinstance(item, dict):
            raise SubsplitDefectError("schema_error", f"section[{idx}] должен быть объектом JSON")
        raw_title = item.get("title")
        if not isinstance(raw_title, str) or not raw_title.strip():
            raise SubsplitDefectError(
                "schema_error", f"section[{idx}] не содержит непустого заголовка"
            )
        title = raw_title.strip()
        if not _CYRILLIC_RE.search(title):
            raise SubsplitDefectError(
                "non_russian_title",
                f"section[{idx}] имеет нерусский заголовок: {title!r}",
            )

        raw_start = item.get("start")
        raw_end = item.get("end")
        if not isinstance(raw_start, str) or not raw_start.strip():
            raise SubsplitDefectError("invalid_boundaries", f"section[{idx}] не содержит start")
        if not isinstance(raw_end, str) or not raw_end.strip():
            raise SubsplitDefectError("invalid_boundaries", f"section[{idx}] не содержит end")
        try:
            start_s = parse_srt_time(raw_start)
            end_s = parse_srt_time(raw_end)
        except (ValueError, TypeError) as exc:
            raise SubsplitDefectError(
                "invalid_boundaries", f"section[{idx}] имеет некорректный таймкод: {exc}"
            ) from exc

        if start_s < 0 or end_s <= start_s:
            raise SubsplitDefectError(
                "invalid_boundaries",
                f"section[{idx}] имеет непригодные границы ({raw_start} -> {raw_end})",
            )
        if start_s < max(0.0, topic_start_s - bound_tol) or end_s > topic_end_s + bound_tol:
            raise SubsplitDefectError(
                "invalid_boundaries",
                f"section[{idx}] выходит за границы темы ({topic_start}..{topic_end})",
            )
        if (
            prev_start_s is not None
            and prev_end_s is not None
            and (start_s < prev_start_s or end_s <= prev_end_s)
        ):
            raise SubsplitDefectError(
                "non_monotonic_sequence",
                f"section[{idx}] нарушает последовательность ({raw_start}..{raw_end})",
            )
        prev_start_s = start_s
        prev_end_s = end_s
        parsed_spans.append((start_s, end_s))
        normalized.append({"title": title, "start": raw_start.strip(), "end": raw_end.strip()})

    in_topic_cues = (
        [cue for cue in ordered_cues if cue.end_s > topic_start_s and cue.start_s < topic_end_s]
        if ordered_cues
        else []
    )
    cov_tol = max(15.0, topic_duration * 0.2)
    if in_topic_cues:
        uncovered = [
            cue
            for cue in in_topic_cues
            if not any(
                sec_end > cue.start_s and sec_start < cue.end_s
                for sec_start, sec_end in parsed_spans
            )
        ]
        uncovered_duration = sum(max(0.0, cue.end_s - cue.start_s) for cue in uncovered)
        if uncovered and (
            uncovered_duration > cov_tol or (len(uncovered) / len(in_topic_cues)) > 0.25
        ):
            raise SubsplitDefectError(
                "incomplete_coverage",
                f"subsplit не покрыл реплики темы: {[c.block_id for c in uncovered[:5]]}",
            )
    elif topic_duration > 0:
        if (
            parsed_spans[0][0] > topic_start_s + cov_tol
            or parsed_spans[-1][1] < topic_end_s - cov_tol
        ):
            raise SubsplitDefectError(
                "incomplete_coverage",
                f"subsplit не покрывает интервал темы ({topic_start}..{topic_end})",
            )
        for (_, prev_end), (next_start, _) in zip(parsed_spans, parsed_spans[1:], strict=False):
            if next_start - prev_end > cov_tol:
                raise SubsplitDefectError(
                    "incomplete_coverage",
                    "subsplit оставил непокрытый разрыв внутри темы",
                )

    return normalized


def _extract_repairable_subsplit_sections(raw_text: str) -> list[dict[str, Any]] | None:
    """Извлечь подтемы для downstream-починки `_repair_section_timeline`/`snap_sections_to_cues`.

    Используется только после исчерпания локальных повторов на дефектах границ/покрытия:
    сохраняет разбиение с валидными русскими заголовками и монотонными `start`, чтобы
    не схлопывать всю тему в одну секцию там, где соседние границы и привязка реплик
    способны безопасно восстановить таймлайн.
    """
    try:
        parsed = _parse_json(raw_text)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(parsed, list) or not parsed:
        return None
    result: list[dict[str, Any]] = []
    prev_start_s: float | None = None
    for item in parsed:
        if not isinstance(item, dict):
            return None
        raw_title = item.get("title")
        raw_start = item.get("start")
        if not isinstance(raw_title, str) or not raw_title.strip():
            return None
        title = raw_title.strip()
        if not _CYRILLIC_RE.search(title):
            return None
        if not isinstance(raw_start, str) or not raw_start.strip():
            return None
        try:
            start_s = parse_srt_time(raw_start)
        except (ValueError, TypeError):
            return None
        if start_s < 0 or (prev_start_s is not None and start_s < prev_start_s):
            return None
        prev_start_s = start_s
        entry: dict[str, Any] = {"title": title, "start": raw_start.strip()}
        raw_end = item.get("end")
        if raw_end not in (None, ""):
            if not isinstance(raw_end, str):
                return None
            try:
                parse_srt_time(raw_end)
            except (ValueError, TypeError):
                return None
            entry["end"] = raw_end.strip()
        result.append(entry)
    return result


def _repair_section_timeline(
    topics_sections: list[list[dict[str, Any]]],
    srt_content: str,
    *,
    default_end: float | None = None,
) -> None:
    """Чинит секции, у которых сплиттер выдал end <= start или не выдал end вовсе.

    Битая граница обходится дорого: ffmpeg падает на нарезке («-to value smaller
    than -ss») уже после того, как потрачены транскрипция и все LLM-стадии, а
    выравнивание слайдов отбрасывает всю колоду разом (fail-closed по
    «invalid section timeline»). Чиним по соседям — конец битой секции берём из
    начала следующей, а для последней секции из конца транскрипта, — потому что
    содержание секции при этом уже отрендерено и терять его незачем.

    Тот же путь чинит и темы: им достаточно передать список тем одним «разделом».
    """

    flat = [section for sections in topics_sections for section in sections]
    if not flat:
        return

    transcript_end = max((block.end_s for block in parse_srt_blocks(srt_content)), default=0.0)
    for index, section in enumerate(flat):
        start = parse_srt_time(str(section["start"]))
        raw_end = section.get("end")
        end_missing = raw_end in (None, "")
        if not end_missing and parse_srt_time(str(raw_end)) > start:
            continue

        fallback_candidates = (
            (*(parse_srt_time(str(item["start"])) for item in flat[index + 1 :]),)
            + ((default_end,) if default_end is not None else ())
            + (transcript_end,)
        )
        repaired = next(
            (candidate for candidate in fallback_candidates if candidate > start),
            start + 1.0,
        )
        if end_missing:
            logger.warning(
                "секция %r пришла без end (start %s); конец достроен по соседям",
                section.get("title"),
                section["start"],
            )
        else:
            logger.warning(
                "секция %r имеет end <= start (%s → %s); конец исправлен по соседям",
                section.get("title"),
                section["start"],
                raw_end,
            )
        section["end"] = format_srt_seconds(repaired)


def _parse_json(raw_text: str) -> Any:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


def _slide_context_block(entries: list[SlideCatalogEntry]) -> str:
    """Справочник написаний имён собственных со слайдов для рендера.

    ASR коверкает имена собственные и аббревиатуры («Мониак» вместо ENIAC), а на
    слайде они записаны верно. Блок даёт рендеру эти написания и прямо запрещает
    переносить в конспект то, чего не было в речи, — иначе исправление опечаток
    превратится в пересказ слайдов.
    """
    names = dict.fromkeys(
        value.strip()
        for entry in entries
        for value in entry.proper_nouns
        if value and value.strip()
    )
    if not names:
        return ""
    return (
        "\n## Написания имён и терминов из презентации\n\n"
        "Ниже — имена, названия и аббревиатуры в том написании, как они приведены"
        " на слайдах. Транскрипт получен распознаванием речи и мог их исказить:"
        " если в тексте встречается явно искажённый вариант одного из них, пиши"
        " как здесь.\n"
        "Это справочник написаний, а не источник содержания: не добавляй в"
        " конспект факты со слайдов, которых не было в речи лектора.\n\n" + ", ".join(names) + "\n"
    )


def _section_spelling_slides(
    assignments: tuple[SlideAssignment, ...],
    catalog: dict[int, SlideCatalogEntry],
) -> dict[int, list[int]]:
    """Номера страниц колоды для справочника написаний каждого раздела.

    Справочник со всей колоды подставлял в раздел имена с чужих слайдов
    («Уолли» вместо Alice, «JetBrains» вместо ЯДРО). Поэтому раздел получает
    только слайды, привязанные к нему по выравниванию (и inline, и галерея
    раздела — у обоих задан раздел), плюс соседние по номеру страницы (±1),
    если соседний слайд не привязан к другому разделу: слайд с искажённым ASR
    термином часто не привязывается сам, но лектор обычно показывает его рядом
    с привязанным. Раздел без привязанных слайдов получает пустой справочник.
    """
    assigned_sections_by_slide: dict[int, set[int]] = {}
    for assignment in assignments:
        if assignment.global_section_id is None:
            continue
        assigned_sections_by_slide.setdefault(assignment.slide_num, set()).add(
            assignment.global_section_id
        )

    bound: dict[int, set[int]] = {}
    for assignment in assignments:
        if assignment.global_section_id is None:
            continue
        section_id = assignment.global_section_id
        pages = bound.setdefault(section_id, set())
        if assignment.slide_num in catalog:
            pages.add(assignment.slide_num)
        for neighbor in (assignment.slide_num - 1, assignment.slide_num + 1):
            if neighbor not in catalog:
                continue
            owners = assigned_sections_by_slide.get(neighbor)
            if not owners or owners == {section_id}:
                pages.add(neighbor)
    return {section_id: sorted(pages) for section_id, pages in bound.items()}


async def _emit_progress(on_progress: ProgressCallback | None, value: int) -> None:
    if on_progress is None:
        return
    maybe_awaitable = on_progress(value)
    if inspect.isawaitable(maybe_awaitable):
        await maybe_awaitable


class GeminiStructurizer(Structurizer):
    """Реализация порта Structurizer: 4-этапный алгоритм на Gemini.

    Этапы: (1) split транскрипта на темы, (2) subsplit тем на подтемы,
    (3) slide match (грубый по темам + точный по подтемам), (4) render
    Markdown по каждой подтеме. Использует normalize_slide_mapping и
    backfill_missing_slides для чистой логики привязки слайдов.
    """

    def __init__(
        self,
        gemini_client: LlmClient,
        split_models: list[str],
        subsplit_models: list[str],
        render_models: list[str],
        concurrency_subsplit: int,
        concurrency_render: int,
        prompts_dir: Path,
        effort_split: str,
        effort_subsplit: str,
        effort_render: str,
        effort_slide_match: str = "low",
        slide_match_models: list[str] | None = None,
        slide_match_legacy_pass1_models: list[str] | None = None,
        slide_match_legacy_pass2_models: list[str] | None = None,
        slide_catalog_models: list[str] | None = None,
        slide_verify_models: list[str] | None = None,
        document_alignment_mode: str = "legacy",
        document_alignment_tuning: AlignmentTuning = AlignmentTuning(),
        compact_transcript: bool = False,
        quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
        render_profile: RenderProfile = "flash",
        render_lite_models: list[str] | None = None,
        effort_render_lite: str | None = None,
        unified_plan: bool = False,
        unified_plan_max_input_tokens: int = 120_000,
        paired_render: bool = False,
        paired_render_max_input_tokens: int = DEFAULT_PAIRED_MAX_INPUT_TOKENS,
        paired_render_max_section_input_tokens: int = DEFAULT_PAIRED_MAX_SECTION_INPUT_TOKENS,
        paired_render_max_output_tokens: int = DEFAULT_PAIRED_MAX_OUTPUT_TOKENS,
        paired_render_max_total_tokens: int = DEFAULT_PAIRED_MAX_TOTAL_TOKENS,
    ) -> None:
        self._gemini = gemini_client
        self._split_models = split_models
        self._subsplit_models = subsplit_models
        self._render_models = render_models
        self._render_profile: RenderProfile = render_profile
        self._render_lite_models = (
            list(render_lite_models)
            if render_lite_models is not None
            else list(DEFAULT_RENDER_LITE_MODELS)
        )
        self._concurrency_subsplit = concurrency_subsplit
        self._concurrency_render = concurrency_render
        self._prompts_dir = Path(prompts_dir)
        self._effort_split = effort_split
        self._effort_subsplit = effort_subsplit
        self._effort_render = effort_render
        self._effort_render_lite = (
            effort_render_lite.strip()
            if isinstance(effort_render_lite, str) and effort_render_lite.strip()
            else effort_render
        )
        self._effort_slide_match = effort_slide_match
        self._document_alignment_mode = document_alignment_mode
        self._compact_transcript = compact_transcript
        self._unified_plan = unified_plan
        self._unified_plan_max_input_tokens = max(1000, int(unified_plan_max_input_tokens))
        self._paired_render = bool(paired_render)
        self._paired_render_budget = PairedRenderBudget(
            max_input_tokens=max(1000, int(paired_render_max_input_tokens)),
            max_section_input_tokens=max(500, int(paired_render_max_section_input_tokens)),
            max_output_tokens=max(1000, int(paired_render_max_output_tokens)),
            max_total_tokens=max(2000, int(paired_render_max_total_tokens)),
        )
        self._quality_policy_version = quality_policy_version
        shared_slide_models = slide_match_models or subsplit_models
        self._slide_match_legacy_pass1_models = (
            slide_match_legacy_pass1_models or shared_slide_models
        )
        self._slide_match_legacy_pass2_models = (
            slide_match_legacy_pass2_models or shared_slide_models
        )
        resolved_catalog_models = slide_catalog_models or shared_slide_models
        resolved_verify_models = slide_verify_models or shared_slide_models
        self._document_alignment = DocumentAlignmentService(
            llm=gemini_client,
            models=resolved_catalog_models,
            catalog_models=resolved_catalog_models,
            verify_models=resolved_verify_models,
            effort=effort_slide_match,
            prompts_dir=self._prompts_dir,
            tuning=document_alignment_tuning,
            quality_policy_version=quality_policy_version,
        )

    def _read_prompt(self, filename: str) -> str:
        return (self._prompts_dir / filename).read_text(encoding="utf-8")

    def _resolve_prompt_filename(self, raw_filename: str, compact_filename: str) -> str:
        return compact_filename if self._compact_transcript else raw_filename

    def structurize_fingerprint_inputs(self) -> dict[str, Any]:
        """Параметры конфигурации structurize для отпечатка final_structure."""
        split_file = self._resolve_prompt_filename(
            "split_topics_v1.md", "split_topics_compact_v1.md"
        )
        subsplit_file = self._resolve_prompt_filename("split_v1.md", "split_compact_v1.md")
        render_file = self._resolve_prompt_filename("section_v1.md", "section_compact_v1.md")
        result: dict[str, Any] = {
            "compact_transcript": bool(self._compact_transcript),
            "document_alignment_mode": self._document_alignment_mode,
            "quality_policy_version": self._quality_policy_version,
            "effort_split": self._effort_split.strip().lower(),
            "effort_subsplit": self._effort_subsplit.strip().lower(),
            "effort_render": self._effort_render.strip().lower(),
            "split_models": canonical_models_set(self._split_models),
            "subsplit_models": canonical_models_set(self._subsplit_models),
            "render_models": canonical_models_set(self._render_models),
            "prompts": {
                "split": [split_file, sha256_text(self._read_prompt(split_file))],
                "subsplit": [subsplit_file, sha256_text(self._read_prompt(subsplit_file))],
                "render": [render_file, sha256_text(self._read_prompt(render_file))],
            },
        }
        if self._render_profile != "flash":
            result["render_profile"] = self._render_profile
            result["render_lite_models"] = canonical_models_set(self._render_lite_models)
            result["effort_render_lite"] = self._effort_render_lite.strip().lower()
        if self._unified_plan:
            unified_file = self._resolve_prompt_filename(
                "unified_plan_v1.md", "unified_plan_compact_v1.md"
            )
            result["unified_plan"] = True
            result["prompts"]["unified_plan"] = [
                unified_file,
                sha256_text(self._read_prompt(unified_file)),
            ]
        return result

    async def _split_topic_into_sections_with_meta(
        self,
        topic_index: int,
        topic_data: dict[str, Any],
        srt_content: str,
        split_prompt_template: str,
        on_usage: UsageCallback | None = None,
        ordered_cues: Sequence[TranscriptBlock] | None = None,
        representation: TranscriptRepresentationInfo | None = None,
        fragment: str | None = None,
        capture_model_from_usage: bool = False,
    ) -> tuple[int, list[dict[str, Any]], str | None, str | None, bool]:
        """Разбивает одну тему на подтемы по 3-5 минут и возвращает метаданные модели/effort."""
        start = str(topic_data["start"])
        end = str(topic_data["end"])
        if fragment is None:
            if self._compact_transcript and ordered_cues is not None:
                fragment = extract_compact_planning_fragment(ordered_cues, start, end)
            else:
                fragment = extract_srt_fragment(srt_content, start, end)

        captured_model: str | None = None

        async def _capture_usage(payload: dict) -> None:
            nonlocal captured_model
            model_val = payload.get("model")
            if isinstance(model_val, str) and model_val.strip():
                captured_model = model_val.strip()
            if on_usage is not None:
                maybe = on_usage(payload)
                if inspect.isawaitable(maybe):
                    await maybe

        effective_on_usage = _capture_usage if capture_model_from_usage else on_usage

        def _parse_and_validate(raw_text: str) -> list[dict[str, str]]:
            parsed = _parse_json(raw_text)
            return validate_subsplit_sections(
                parsed,
                topic_start=start,
                topic_end=end,
                ordered_cues=ordered_cues,
            )

        with llm_operation(
            stage="subsplit",
            work_unit=f"topic:{topic_index}",
            transcript_representation=representation.version if representation else None,
            representation_fingerprint=(representation.fingerprint if representation else None),
        ) as op:
            raw = await self._gemini.call(
                prompt=f"{split_prompt_template}\n{fragment}",
                models=self._subsplit_models,
                on_usage=effective_on_usage,
                effort=self._effort_subsplit,
            )
            actual_model = (
                captured_model
                or op.current_model
                or (self._subsplit_models[0] if self._subsplit_models else None)
            )
            actual_effort = op.effort or self._effort_subsplit
            try:
                sections = _parse_and_validate(raw)
                op.accept()
                return (topic_index, sections, actual_model, actual_effort, False)
            except (
                json.JSONDecodeError,
                SubsplitDefectError,
                ValueError,
                TypeError,
                KeyError,
            ) as error:
                defect_reason = (
                    error.reason
                    if isinstance(error, SubsplitDefectError)
                    else (
                        "invalid_json"
                        if isinstance(error, json.JSONDecodeError)
                        else "schema_error"
                    )
                )
                op.reject(defect_reason)
                # Локальный дефект исправляется только в затронутой теме: при наличии
                # альтернативной модели (например, Flash-резерв после Lite) делаем один
                # точечный повтор этой темы в пределах бюджета; ошибки квоты (LlmCallError)
                # при этом пробрасываются и никогда не принимаются за валидное разбиение.
                excluded_models = {
                    m for m in (actual_model, op.current_model, op.requested_model) if m
                }
                repair_models = [m for m in self._subsplit_models if m not in excluded_models]
                can_retry_locally = bool(repair_models) and (
                    op.remaining_attempts is None or op.remaining_attempts > 0
                )
                if can_retry_locally:
                    logger.warning(
                        "subsplit темы #%d имеет локальный дефект (%s: %s), "
                        "выполняем точечный повтор на резервном маршруте %s",
                        topic_index,
                        defect_reason,
                        error,
                        repair_models,
                    )
                    captured_model = None
                    op.set_next_route_change_reason(f"subsplit_defect:{defect_reason}")
                    repair_raw = await self._gemini.call(
                        prompt=f"{split_prompt_template}\n{fragment}",
                        models=repair_models,
                        on_usage=effective_on_usage,
                        effort=self._effort_subsplit,
                    )
                    repaired_model = (
                        captured_model
                        or op.current_model
                        or (repair_models[0] if repair_models else actual_model)
                    )
                    repaired_effort = op.effort or self._effort_subsplit
                    try:
                        repaired_sections = _parse_and_validate(repair_raw)
                        op.accept()
                        return (
                            topic_index,
                            repaired_sections,
                            repaired_model,
                            repaired_effort,
                            False,
                        )
                    except (
                        json.JSONDecodeError,
                        SubsplitDefectError,
                        ValueError,
                        TypeError,
                        KeyError,
                    ) as repair_error:
                        repair_reason = (
                            repair_error.reason
                            if isinstance(repair_error, SubsplitDefectError)
                            else (
                                "invalid_json"
                                if isinstance(repair_error, json.JSONDecodeError)
                                else "schema_error"
                            )
                        )
                        op.reject(repair_reason)
                        logger.warning(
                            "повтор subsplit темы #%d также вернул дефект (%s: %s), "
                            "fallback в одну секцию",
                            topic_index,
                            repair_reason,
                            repair_error,
                        )
                        actual_model = repaired_model
                        actual_effort = repaired_effort
                        defect_reason = repair_reason
                        raw = repair_raw
                else:
                    # Fallback в одну секцию только при локальном дефекте ответа модели;
                    # транспортные/квотные/auth ошибки LLM пробрасываются и останавливают стадию.
                    logger.warning(
                        "subsplit темы #%d вернул дефектный ответ (%s: %s), fallback в одну секцию",
                        topic_index,
                        defect_reason,
                        error,
                    )
                if defect_reason in {"invalid_boundaries", "incomplete_coverage"}:
                    repairable = _extract_repairable_subsplit_sections(raw)
                    if repairable is not None:
                        return (
                            topic_index,
                            repairable,
                            actual_model,
                            actual_effort,
                            True,
                        )
                return (
                    topic_index,
                    [{"title": str(topic_data["title"]), "start": start, "end": end}],
                    actual_model,
                    actual_effort,
                    True,
                )

    async def _split_topic_into_sections(
        self,
        topic_index: int,
        topic_data: dict[str, Any],
        srt_content: str,
        split_prompt_template: str,
        on_usage: UsageCallback | None = None,
        ordered_cues: Sequence[TranscriptBlock] | None = None,
        representation: TranscriptRepresentationInfo | None = None,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Разбивает одну тему на подтемы по 3-5 минут."""
        idx, sections, _, _, _ = await self._split_topic_into_sections_with_meta(
            topic_index=topic_index,
            topic_data=topic_data,
            srt_content=srt_content,
            split_prompt_template=split_prompt_template,
            on_usage=on_usage,
            ordered_cues=ordered_cues,
            representation=representation,
        )
        return (idx, sections)

    async def _match_slides_for_topic_with_meta(
        self,
        topic_index: int,
        sections_data: list[dict[str, Any]],
        slide_bytes: list[bytes],
        slide_indices: list[int],
        on_usage: UsageCallback | None = None,
        capture_model_from_usage: bool = False,
    ) -> tuple[int, dict[int, list[int]], str | None, str | None, bool]:
        """Точный slide match для подтем одной темы с метаданными модели/effort."""
        if not slide_indices or not slide_bytes:
            return (topic_index, {}, None, None, False)

        topic_slide_bytes = [
            slide_bytes[idx - 1] for idx in slide_indices if 1 <= idx <= len(slide_bytes)
        ]
        if not topic_slide_bytes:
            return (topic_index, {}, None, None, False)

        prompt = self._read_prompt("slide_match_v1.md")
        prompt = f"{prompt}\n\nПодразделы темы:\n{json.dumps(sections_data, ensure_ascii=False)}"

        section_count = len(sections_data)
        slide_numbers_sorted = sorted(slide_indices)
        captured_model: str | None = None

        async def _capture_usage(payload: dict) -> None:
            nonlocal captured_model
            model_val = payload.get("model")
            if isinstance(model_val, str) and model_val.strip():
                captured_model = model_val.strip()
            if on_usage is not None:
                maybe = on_usage(payload)
                if inspect.isawaitable(maybe):
                    await maybe

        effective_on_usage = _capture_usage if capture_model_from_usage else on_usage

        with llm_operation(
            stage="slide_match_sections", work_unit=f"topic:{topic_index}", optional=True
        ) as op:
            raw = await self._gemini.call(
                prompt=prompt,
                models=self._slide_match_legacy_pass2_models,
                images=topic_slide_bytes,
                on_usage=effective_on_usage,
                effort=self._effort_subsplit,
            )
            actual_model = (
                captured_model
                or op.current_model
                or (
                    self._slide_match_legacy_pass2_models[0]
                    if self._slide_match_legacy_pass2_models
                    else None
                )
            )
            actual_effort = op.effort or self._effort_subsplit
            try:
                parsed = _parse_json(raw)
                if not isinstance(parsed, dict):
                    op.reject("schema_error")
                    return (topic_index, {}, actual_model, actual_effort, False)

                # Преобразуем локальные индексы слайдов в глобальные
                llm_global: dict[int, list[int]] = {}
                for section_key, local_slide_list in parsed.items():
                    if not isinstance(local_slide_list, list):
                        continue
                    global_slides = []
                    for local_idx in local_slide_list:
                        local_pos = int(local_idx) - 1
                        if 0 <= local_pos < len(slide_indices):
                            global_slides.append(slide_indices[local_pos])
                    llm_global[int(section_key)] = global_slides

                mapping = normalize_slide_mapping(llm_global, section_count, slide_numbers_sorted)
                op.accept()
                return (topic_index, mapping, actual_model, actual_effort, True)
            except (json.JSONDecodeError, ValueError, TypeError, KeyError) as error:
                reason = (
                    "invalid_json" if isinstance(error, json.JSONDecodeError) else "schema_error"
                )
                op.reject(reason)
                logger.warning(
                    "slide match темы #%d вернул невалидный ответ (%s), слайды не привязаны",
                    topic_index,
                    error,
                )
                return (topic_index, {}, actual_model, actual_effort, False)

    async def _match_slides_for_topic(
        self,
        topic_index: int,
        sections_data: list[dict[str, Any]],
        slide_bytes: list[bytes],
        slide_indices: list[int],
        on_usage: UsageCallback | None = None,
    ) -> tuple[int, dict[int, list[int]]]:
        """Точный slide match для подтем одной темы."""
        idx, mapping, _, _, _ = await self._match_slides_for_topic_with_meta(
            topic_index=topic_index,
            sections_data=sections_data,
            slide_bytes=slide_bytes,
            slide_indices=slide_indices,
            on_usage=on_usage,
        )
        return (idx, mapping)

    async def _render_section_with_meta(
        self,
        global_index: int,
        section_data: dict[str, Any],
        srt_content: str,
        section_prompt_template: str,
        slide_indices: list[int],
        slide_bytes: list[bytes],
        slide_context: str = "",
        on_usage: UsageCallback | None = None,
        cue_range: tuple[int, int] | None = None,
        ordered_cues: Sequence[TranscriptBlock] | None = None,
        representation: TranscriptRepresentationInfo | None = None,
        fragment: str | None = None,
        related_images: list[bytes] | None = None,
        capture_model_from_usage: bool = False,
        validate_content: bool = False,
        prior_attempts: int = 0,
        checkpoints: TaskCheckpointSession | None = None,
        route: SectionRenderRoute | None = None,
        record_route: bool = True,
    ) -> tuple[int, Section, str | None, str | None]:
        title = str(section_data["title"])
        start = str(section_data["start"])
        end = str(section_data["end"])

        if fragment is None:
            if self._compact_transcript and ordered_cues is not None:
                if cue_range is not None:
                    fragment = format_compact_render_transcript(ordered_cues, cue_range=cue_range)
                else:
                    fragment = extract_compact_render_fragment(ordered_cues, start, end)
            elif cue_range is not None:
                fragment = extract_srt_cue_range(srt_content, *cue_range)
            else:
                fragment = extract_srt_fragment(srt_content, start, end)
        if route is None:
            route = select_section_render_route(
                profile=self._render_profile,
                fragment=fragment,
                flash_models=self._render_models,
                lite_models=self._render_lite_models,
                flash_effort=self._effort_render,
                lite_effort=self._effort_render_lite,
                title=title,
                slide_context=slide_context,
            )
        prompt = section_prompt_template.format(title=title, start=start, end=end)
        prompt = f"{prompt}\n{fragment}"
        # Справочник идёт после фрагмента речи: шаблон кончается заголовком транскрипта,
        # и блок между ним и репликами модель прочла бы как речь лектора.
        if slide_context:
            prompt = f"{prompt}\n{slide_context}"

        if related_images is None:
            related_images = [
                slide_bytes[idx - 1] for idx in slide_indices if 1 <= idx <= len(slide_bytes)
            ]

        captured_model: str | None = None

        async def _capture_usage(payload: dict) -> None:
            nonlocal captured_model
            model_val = payload.get("model")
            if isinstance(model_val, str) and model_val.strip():
                captured_model = model_val.strip()
            if on_usage is not None:
                maybe = on_usage(payload)
                if inspect.isawaitable(maybe):
                    await maybe

        effective_on_usage = _capture_usage if capture_model_from_usage else on_usage
        max_attempts_budget = int(getattr(self._gemini, "_max_attempts_required", 3))
        primary_models = list(route.models)
        primary_effort = route.effort

        with llm_operation(
            stage="render",
            work_unit=f"section:{global_index}",
            transcript_representation=representation.version if representation else None,
            representation_fingerprint=representation.fingerprint if representation else None,
        ) as op:
            if record_route:
                op.record_render_route(
                    route=route.route,
                    model=primary_models[0] if primary_models else None,
                    effort=primary_effort,
                    complexity=route.complexity.complexity,
                    complexity_signals=route.complexity.signals,
                )
            if prior_attempts > 0:
                op.attempts_used = prior_attempts
                if prior_attempts >= max_attempts_budget:
                    op.reject("budget_exhausted")
                    raise LlmCallError(
                        f"Бюджет попыток для section:{global_index} исчерпан "
                        f"({prior_attempts}/{max_attempts_budget}) после неопределённого исхода",
                        outcome="budget_exhausted",
                        attempts_used=prior_attempts,
                        indeterminate=True,
                    )
            try:
                content = await self._gemini.call(
                    prompt=prompt,
                    models=primary_models,
                    images=related_images if related_images else None,
                    on_usage=effective_on_usage,
                    effort=primary_effort,
                )
            except LlmCallError as exc:
                if exc.indeterminate and checkpoints is not None:
                    with contextlib.suppress(Exception):
                        await checkpoints.record_indeterminate_unit(
                            stage="render",
                            work_unit=f"section:{global_index}",
                            reason=exc.outcome or "llm_indeterminate",
                            attempts_delta=max(1, exc.attempts_used - prior_attempts),
                            model=captured_model
                            or op.current_model
                            or (primary_models[0] if primary_models else None),
                            effort=op.effort or primary_effort,
                        )
                raise
            actual_model = (
                captured_model
                or op.current_model
                or (primary_models[0] if primary_models else None)
            )
            actual_effort = op.effort or primary_effort
            quality = evaluate_rendered_section_quality(content, source_fragment=fragment)
            all_quality_signals = quality.hard_defects + quality.signals

            if route.uses_lite and quality.needs_escalation:
                remaining_attempts = op.remaining_attempts
                remaining_s = op.remaining_seconds()
                can_repair = (
                    bool(route.repair_models)
                    and (remaining_attempts is None or remaining_attempts > 0)
                    and (remaining_s is None or remaining_s > 0)
                )
                if not can_repair:
                    reason = all_quality_signals[0] if all_quality_signals else "quality_defect"
                    op.record_render_quality_signal(
                        model=actual_model,
                        outcome="rejected",
                        quality_signals=all_quality_signals,
                    )
                    op.reject(reason)
                    raise LlmOutputError(
                        f"Раздел #{global_index} не прошёл проверку качества Lite "
                        f"({', '.join(all_quality_signals)}), "
                        "исправление на Flash недоступно в бюджете",
                        reason=reason,
                    )

                op.record_render_quality_signal(
                    model=actual_model,
                    outcome="escalated_to_flash",
                    quality_signals=all_quality_signals,
                )
                op.set_next_route_change_reason("quality_escalation")
                captured_model = None
                repair_models = list(route.repair_models)
                try:
                    repaired_content = await self._gemini.call(
                        prompt=prompt,
                        models=repair_models,
                        images=related_images if related_images else None,
                        on_usage=effective_on_usage,
                        effort=route.repair_effort,
                    )
                except LlmCallError as exc:
                    if exc.indeterminate and checkpoints is not None:
                        with contextlib.suppress(Exception):
                            await checkpoints.record_indeterminate_unit(
                                stage="render",
                                work_unit=f"section:{global_index}",
                                reason=exc.outcome or "llm_indeterminate",
                                attempts_delta=max(1, exc.attempts_used - prior_attempts),
                                model=captured_model
                                or op.current_model
                                or (repair_models[0] if repair_models else None),
                                effort=op.effort or route.repair_effort,
                            )
                    raise
                actual_model = (
                    captured_model
                    or op.current_model
                    or (repair_models[0] if repair_models else None)
                )
                actual_effort = op.effort or route.repair_effort
                repaired_quality = evaluate_rendered_section_quality(
                    repaired_content, source_fragment=fragment
                )
                if not repaired_quality.passed:
                    repaired_signals = repaired_quality.hard_defects + repaired_quality.signals
                    reason = repaired_quality.hard_defects[0]
                    op.record_render_quality_signal(
                        model=actual_model,
                        outcome="rejected",
                        quality_signals=repaired_signals,
                    )
                    op.reject(reason)
                    raise LlmOutputError(
                        f"Раздел #{global_index} не прошёл проверку качества после "
                        f"исправления на Flash: {', '.join(repaired_quality.hard_defects)}",
                        reason=reason,
                    )
                if repaired_quality.signals:
                    op.record_render_quality_signal(
                        model=actual_model,
                        outcome="warning",
                        quality_signals=repaired_quality.signals,
                    )
                cleaned_content = repaired_quality.cleaned_content
            else:
                if not quality.passed:
                    reason = quality.hard_defects[0]
                    op.record_render_quality_signal(
                        model=actual_model,
                        outcome="rejected",
                        quality_signals=all_quality_signals,
                    )
                    op.reject(reason)
                    raise LlmOutputError(
                        f"Раздел #{global_index} не прошёл проверку полноты: "
                        f"{', '.join(quality.hard_defects)}",
                        reason=reason,
                    )
                if validate_content:
                    try:
                        cleaned_content = validate_rendered_section_content(content)
                    except ValueError as err:
                        op.reject("incomplete_section")
                        raise LlmOutputError(
                            f"Раздел #{global_index} не прошёл проверку полноты: {err}",
                            reason="incomplete_section",
                        ) from err
                else:
                    cleaned_content = quality.cleaned_content
                if quality.signals:
                    op.record_render_quality_signal(
                        model=actual_model,
                        outcome="warning",
                        quality_signals=quality.signals,
                    )
            op.accept()
        return (
            global_index,
            Section(
                title=title,
                # Модель может скопировать полный SRT-таймкод (ЧЧ:ММ:СС,МСС);
                # ридер веба принимает только ЧЧ:ММ:СС — нормализуем на границе.
                start=format_time(start),
                end=format_time(end),
                content=cleaned_content,
                slide_indices=slide_indices,
            ),
            actual_model,
            actual_effort,
        )

    async def _render_section(
        self,
        global_index: int,
        section_data: dict[str, Any],
        srt_content: str,
        section_prompt_template: str,
        slide_indices: list[int],
        slide_bytes: list[bytes],
        slide_context: str = "",
        on_usage: UsageCallback | None = None,
        cue_range: tuple[int, int] | None = None,
        ordered_cues: Sequence[TranscriptBlock] | None = None,
        representation: TranscriptRepresentationInfo | None = None,
    ) -> tuple[int, Section]:
        idx, section, _, _ = await self._render_section_with_meta(
            global_index=global_index,
            section_data=section_data,
            srt_content=srt_content,
            section_prompt_template=section_prompt_template,
            slide_indices=slide_indices,
            slide_bytes=slide_bytes,
            slide_context=slide_context,
            on_usage=on_usage,
            cue_range=cue_range,
            ordered_cues=ordered_cues,
            representation=representation,
        )
        return (idx, section)

    async def _reserve_required_budget(
        self,
        task_id: str,
        stage_demands: Sequence[tuple[list[str], int]],
    ) -> None:
        """Оценить и зарезервировать суточный бюджет RPD для оставшихся обязательных стадий."""
        pacer = getattr(self._gemini, "pacer", None)
        if pacer is None or not hasattr(self._gemini, "reserve_task_budget"):
            return
        key_id = getattr(self._gemini, "_quota_key_id", None)
        project_group = getattr(self._gemini, "_quota_project_group", None)
        grouped_counts: dict[str, int] = {}
        grouped_models: dict[str, list[str]] = {}
        for models, count in stage_demands:
            if not models or count <= 0:
                continue
            primary_scope = pacer.policy.resolve_scope(
                models[0],
                key_id=key_id,
                project_group=project_group,
            ).key
            grouped_counts[primary_scope] = grouped_counts.get(primary_scope, 0) + count
            if primary_scope not in grouped_models:
                grouped_models[primary_scope] = list(models)
        for scope_key, total_required in grouped_counts.items():
            await self._gemini.reserve_task_budget(
                task_id=task_id,
                models=grouped_models[scope_key],
                required_requests=total_required,
            )

    async def release_task_budget(self, task_id: str) -> int:
        """Освободить неиспользованный суточный резерв задачи в диспетчере квот."""
        if not hasattr(self._gemini, "release_task_reservation"):
            return 0
        return await self._gemini.release_task_reservation(task_id=task_id)

    async def structurize(
        self,
        srt_path: Path,
        output_dir: Path,
        slide_assets: list[SlideAsset] | None = None,
        context: StructurizeContext | None = None,
        on_progress: ProgressCallback | None = None,
        on_usage: UsageCallback | None = None,
        slide_images: list[Path] | None = None,
        checkpoints: TaskCheckpointSession | None = None,
    ) -> StructurizeResult:
        pacer = getattr(self._gemini, "pacer", None)
        budget_enabled = (
            pacer is not None
            and hasattr(self._gemini, "reserve_task_budget")
            and hasattr(self._gemini, "release_task_reservation")
        )
        existing_task_id = current_task_id()
        if existing_task_id:
            budget_task_id = existing_task_id
            task_ctx: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
        else:
            checkpoint_task_id = getattr(checkpoints, "task_id", None) if checkpoints else None
            budget_task_id = (
                str(checkpoint_task_id) if checkpoint_task_id else f"structurize:{uuid4().hex[:12]}"
            )
            task_ctx = (
                bind_task_telemetry(budget_task_id, current_telemetry_sink())
                if budget_enabled
                else contextlib.nullcontext()
            )
        with task_ctx:
            try:
                return await self._structurize_impl(
                    srt_path=srt_path,
                    output_dir=output_dir,
                    slide_assets=slide_assets,
                    context=context,
                    on_progress=on_progress,
                    on_usage=on_usage,
                    slide_images=slide_images,
                    checkpoints=checkpoints,
                    budget_task_id=budget_task_id if budget_enabled else None,
                )
            finally:
                if budget_enabled:
                    await self.release_task_budget(budget_task_id)

    async def _plan_two_stage(
        self,
        *,
        srt_content: str,
        ordered_cues: Sequence[TranscriptBlock],
        cue_count: int,
        srt_sha256: str,
        representation: TranscriptRepresentationInfo,
        split_topics_prompt_file: str,
        subsplit_prompt_file: str,
        on_progress: ProgressCallback | None,
        on_usage: UsageCallback | None,
        checkpoints: TaskCheckpointSession | None,
        budget_task_id: str | None,
    ) -> tuple[
        list[dict[str, Any]],
        list[list[dict[str, Any]]],
        list[tuple[int, int]] | None,
        str,
        str,
        str,
    ]:
        """Классическое двухэтапное планирование: split_topics -> subsplit -> section_plan."""
        # ── Этап 1: Topic split (0% → 10%) ─────────────────────────
        split_topics_template = self._read_prompt(split_topics_prompt_file)
        topics_plan_fp = compute_topics_plan_fingerprint(
            srt_sha256=srt_sha256,
            cue_count=cue_count,
            compact_transcript=self._compact_transcript,
            representation_version=representation.version,
            prompt_file=split_topics_prompt_file,
            prompt_sha256=sha256_text(split_topics_template),
            effort=self._effort_split,
            models=self._split_models,
            quality_policy_version=self._quality_policy_version,
        )
        loaded_topics_plan = (
            await checkpoints.load_topics_plan(
                fingerprint=topics_plan_fp,
                srt_sha256=srt_sha256,
                allowed_models=self._split_models,
            )
            if checkpoints is not None
            else None
        )
        if loaded_topics_plan is not None:
            topics_data: list[dict[str, Any]] = [dict(t) for t in loaded_topics_plan.topics_data]
            plan_id = loaded_topics_plan.plan_id
            record_checkpoint_hit(
                stage="split_topics",
                work_unit="lecture",
                model=loaded_topics_plan.ref.model,
                effort=loaded_topics_plan.ref.effort,
                transcript_representation=representation.version,
                representation_fingerprint=representation.fingerprint,
            )
            await _emit_progress(on_progress, 10)
        else:
            if budget_task_id is not None:
                await self._reserve_required_budget(
                    budget_task_id,
                    [
                        (self._split_models, 1),
                        (self._subsplit_models, 1),
                        (self._render_models, 1),
                    ],
                )
            await _emit_progress(on_progress, 2)
            split_topics_input = (
                format_compact_planning_transcript(ordered_cues)
                if self._compact_transcript
                else srt_content
            )
            split_topics_prompt = f"{split_topics_template}\n{split_topics_input}"
            split_captured_model: str | None = None

            async def _capture_split_usage(payload: dict) -> None:
                nonlocal split_captured_model
                model_val = payload.get("model")
                if isinstance(model_val, str) and model_val.strip():
                    split_captured_model = model_val.strip()
                if on_usage is not None:
                    maybe = on_usage(payload)
                    if inspect.isawaitable(maybe):
                        await maybe

            with llm_operation(
                stage="split_topics",
                work_unit="lecture",
                transcript_representation=representation.version,
                representation_fingerprint=representation.fingerprint,
            ) as op:
                split_raw = await self._gemini.call(
                    prompt=split_topics_prompt,
                    models=self._split_models,
                    on_usage=_capture_split_usage if checkpoints is not None else on_usage,
                    effort=self._effort_split,
                )
                split_actual_model = (
                    split_captured_model
                    or op.current_model
                    or (self._split_models[0] if self._split_models else None)
                )
                split_actual_effort = op.effort or self._effort_split
                topics_data = _parse_json(split_raw)
                if not isinstance(topics_data, list):
                    op.reject("schema_error")
                    raise LlmOutputError(
                        "Ответ split_topics должен быть JSON-массивом",
                        reason="schema_error",
                    )
                if checkpoints is not None:
                    try:
                        if not topics_data:
                            raise ValueError(
                                "Ответ split_topics должен быть непустым JSON-массивом"
                            )
                        _repair_section_timeline([topics_data], srt_content)
                        validated_topics = validate_topics_data(topics_data)
                        topics_data = [dict(t) for t in validated_topics]
                    except (ValueError, KeyError, TypeError) as err:
                        op.reject("schema_error")
                        raise LlmOutputError(
                            f"Некорректная схема ответа split_topics: {err}",
                            reason="schema_error",
                        ) from err
                op.accept()
            if checkpoints is not None:
                plan_id = compute_plan_id(topics_plan_fp, topics_data)
                await checkpoints.save_topics_plan(
                    plan_id=plan_id,
                    fingerprint=topics_plan_fp,
                    srt_sha256=srt_sha256,
                    topics_data=topics_data,
                    model=split_actual_model,
                    effort=split_actual_effort,
                    quality_policy_version=self._quality_policy_version,
                    stage_progress_pct=10,
                )
            else:
                # Конец темы нужен уже для нарезки фрагмента под subsplit.
                _repair_section_timeline([topics_data], srt_content)
                plan_id = compute_plan_id(topics_plan_fp, topics_data) if topics_data else ""
                await _emit_progress(on_progress, 10)

        # ── Этап 2: Subsplit (10% → 30%) ───────────────────────────
        split_section_prompt = self._read_prompt(subsplit_prompt_file)
        subsplit_prompt_sha256 = sha256_text(split_section_prompt)
        resolved_subsplits: dict[int, list[dict[str, Any]]] = {}
        subsplit_deps: dict[int, tuple[int, str, str]] = {}
        pending_subsplit_items: list[tuple[int, dict[str, Any], str, str]] = []

        for topic_idx, topic in enumerate(topics_data):
            start = str(topic["start"])
            end = str(topic["end"])
            if self._compact_transcript:
                fragment = extract_compact_planning_fragment(ordered_cues, start, end)
            else:
                fragment = extract_srt_fragment(srt_content, start, end)
            subsplit_fp = compute_topic_subsplit_fingerprint(
                plan_id=plan_id,
                plan_fingerprint=topics_plan_fp,
                topic_index=topic_idx,
                topic_title=str(topic["title"]),
                topic_start=start,
                topic_end=end,
                fragment_sha256=sha256_text(fragment),
                srt_sha256=srt_sha256,
                compact_transcript=self._compact_transcript,
                representation_version=representation.version,
                prompt_file=subsplit_prompt_file,
                prompt_sha256=subsplit_prompt_sha256,
                effort=self._effort_subsplit,
                models=self._subsplit_models,
                quality_policy_version=self._quality_policy_version,
            )
            loaded_subsplit = (
                await checkpoints.load_topic_subsplit(
                    plan_id=plan_id,
                    topic_index=topic_idx,
                    fingerprint=subsplit_fp,
                    srt_sha256=srt_sha256,
                    allowed_models=self._subsplit_models,
                )
                if checkpoints is not None
                else None
            )
            if loaded_subsplit is not None:
                resolved_subsplits[topic_idx] = [dict(s) for s in loaded_subsplit.sections]
                subsplit_deps[topic_idx] = (
                    topic_idx,
                    subsplit_fp,
                    loaded_subsplit.ref.artifact.sha256,
                )
                record_checkpoint_hit(
                    stage="subsplit",
                    work_unit=f"topic:{topic_idx}",
                    model=loaded_subsplit.ref.model,
                    effort=loaded_subsplit.ref.effort,
                    transcript_representation=representation.version,
                    representation_fingerprint=representation.fingerprint,
                )
            else:
                pending_subsplit_items.append((topic_idx, topic, subsplit_fp, fragment))

        total_topics = max(len(topics_data), 1)
        subsplit_done = len(resolved_subsplits)
        if subsplit_done > 0 and not pending_subsplit_items:
            await _emit_progress(on_progress, 30)

        async def _subsplit_worker(
            item: tuple[int, dict[str, Any], str, str],
        ) -> tuple[int, list[dict[str, Any]], str | None, str | None, bool]:
            topic_idx, topic, _subsplit_fp, fragment = item
            return await self._split_topic_into_sections_with_meta(
                topic_index=topic_idx,
                topic_data=topic,
                srt_content=srt_content,
                split_prompt_template=split_section_prompt,
                on_usage=on_usage,
                ordered_cues=ordered_cues,
                representation=representation,
                fragment=fragment,
                capture_model_from_usage=checkpoints is not None,
            )

        async def _on_subsplit_done(
            item: tuple[int, dict[str, Any], str, str],
            res: tuple[int, list[dict[str, Any]], str | None, str | None, bool],
        ) -> None:
            nonlocal subsplit_done
            topic_idx, topic, subsplit_fp, _fragment = item
            idx, sections, used_model, used_effort, fallback_used = res
            subsplit_done += 1
            pct = 10 + int((subsplit_done / total_topics) * 20)
            if checkpoints is not None:
                topic_end_s: float | None = None
                try:
                    topic_end_s = parse_srt_time(str(topic["end"]))
                except (ValueError, TypeError):
                    topic_end_s = None
                try:
                    repaired = [dict(s) for s in sections]
                    _repair_section_timeline([repaired], srt_content, default_end=topic_end_s)
                    validated_sections = validate_topic_sections(repaired)
                except (ValueError, KeyError, TypeError) as err:
                    logger.warning(
                        "subsplit темы #%d не прошёл валидацию (%s), fallback в одну секцию",
                        topic_idx,
                        err,
                    )
                    validated_sections = validate_topic_sections(
                        [
                            {
                                "title": str(topic["title"]),
                                "start": str(topic["start"]),
                                "end": str(topic["end"]),
                            }
                        ]
                    )
                    fallback_used = True
                ref = await checkpoints.save_topic_subsplit(
                    plan_id=plan_id,
                    topic_index=idx,
                    fingerprint=subsplit_fp,
                    srt_sha256=srt_sha256,
                    sections=validated_sections,
                    model=used_model,
                    effort=used_effort,
                    quality_policy_version=self._quality_policy_version,
                    fallback_used=fallback_used,
                    stage_progress_pct=pct,
                )
                resolved_subsplits[idx] = [dict(s) for s in validated_sections]
                subsplit_deps[idx] = (idx, subsplit_fp, ref.artifact.sha256)
            else:
                resolved_subsplits[idx] = sections
                await _emit_progress(on_progress, pct)

        if pending_subsplit_items:
            if budget_task_id is not None:
                await self._reserve_required_budget(
                    budget_task_id,
                    [
                        (self._subsplit_models, len(pending_subsplit_items)),
                        (self._render_models, max(len(topics_data), 1)),
                    ],
                )
            await run_bounded_stage(
                pending_subsplit_items,
                _subsplit_worker,
                concurrency=self._concurrency_subsplit,
                on_item_done=_on_subsplit_done,
            )

        section_plan_fp = ""
        if checkpoints is not None:
            section_plan_fp = compute_section_plan_fingerprint(
                plan_id=plan_id,
                plan_fingerprint=topics_plan_fp,
                srt_sha256=srt_sha256,
                cue_count=cue_count,
                subsplit_deps=[subsplit_deps[i] for i in range(len(topics_data))],
            )
            loaded_section_plan = await checkpoints.load_section_plan(
                plan_id=plan_id,
                fingerprint=section_plan_fp,
                srt_sha256=srt_sha256,
                cue_count=cue_count,
                expected_topic_count=len(topics_data),
            )
            if loaded_section_plan is not None:
                topics_sections: list[list[dict[str, Any]]] = [
                    [dict(s) for s in secs] for secs in loaded_section_plan.topics_sections
                ]
                cue_ranges = loaded_section_plan.cue_ranges
                record_checkpoint_hit(
                    stage="section_plan",
                    work_unit="lecture",
                    model=None,
                    effort=None,
                    transcript_representation=representation.version,
                    representation_fingerprint=representation.fingerprint,
                )
            else:
                topics_sections = [
                    [dict(s) for s in resolved_subsplits[i]] for i in range(len(topics_data))
                ]
                _repair_section_timeline(topics_sections, srt_content)
                cue_ranges = snap_sections_to_cues(topics_sections, srt_content)
                validated_plan = validate_plan_boundaries(topics_sections, cue_ranges, cue_count)
                await checkpoints.save_section_plan(
                    plan_id=plan_id,
                    fingerprint=section_plan_fp,
                    srt_sha256=srt_sha256,
                    topics_sections=validated_plan,
                    cue_ranges=cue_ranges,
                    cue_count=cue_count,
                    stage_progress_pct=30,
                )
                topics_sections = [[dict(s) for s in secs] for secs in validated_plan]
        else:
            topics_sections = [resolved_subsplits[i] for i in range(len(topics_data))]
            _repair_section_timeline(topics_sections, srt_content)
            cue_ranges = snap_sections_to_cues(topics_sections, srt_content)

        return (topics_data, topics_sections, cue_ranges, plan_id, topics_plan_fp, section_plan_fp)

    async def _plan_unified_or_fallback(
        self,
        *,
        srt_content: str,
        ordered_cues: Sequence[TranscriptBlock],
        cue_count: int,
        srt_sha256: str,
        representation: TranscriptRepresentationInfo,
        split_topics_prompt_file: str,
        subsplit_prompt_file: str,
        on_progress: ProgressCallback | None,
        on_usage: UsageCallback | None,
        checkpoints: TaskCheckpointSession | None,
        budget_task_id: str | None,
    ) -> tuple[
        list[dict[str, Any]],
        list[list[dict[str, Any]]],
        list[tuple[int, int]] | None,
        str,
        str,
        str,
    ]:
        """Единый план (темы и разделы за один проход) с точечным ремонтом и одним fallback."""
        unified_prompt_file = self._resolve_prompt_filename(
            "unified_plan_v1.md", "unified_plan_compact_v1.md"
        )
        unified_template = self._read_prompt(unified_prompt_file)
        unified_prompt_sha256 = sha256_text(unified_template)
        unified_plan_fp = compute_unified_plan_fingerprint(
            srt_sha256=srt_sha256,
            cue_count=cue_count,
            compact_transcript=self._compact_transcript,
            representation_version=representation.version,
            prompt_file=unified_prompt_file,
            prompt_sha256=unified_prompt_sha256,
            effort=self._effort_split,
            models=self._split_models,
            quality_policy_version=self._quality_policy_version,
        )

        loaded_unified_topics = (
            await checkpoints.load_topics_plan(
                fingerprint=unified_plan_fp,
                srt_sha256=srt_sha256,
                allowed_models=self._split_models,
                processing_version=UNIFIED_PLAN_PROCESSING_VERSION,
            )
            if checkpoints is not None
            else None
        )

        # Если единый план ранее откатился в двухэтапный plan_v1 (или уже сохранён
        # совместимый двухэтапный план с тем же SRT, представлением, моделями и effort),
        # на resume переиспользуем его вместо повторного unified_plan и инвалидации секций.
        if loaded_unified_topics is None and checkpoints is not None:
            split_topics_template = self._read_prompt(split_topics_prompt_file)
            two_stage_topics_fp = compute_topics_plan_fingerprint(
                srt_sha256=srt_sha256,
                cue_count=cue_count,
                compact_transcript=self._compact_transcript,
                representation_version=representation.version,
                prompt_file=split_topics_prompt_file,
                prompt_sha256=sha256_text(split_topics_template),
                effort=self._effort_split,
                models=self._split_models,
                quality_policy_version=self._quality_policy_version,
            )
            loaded_fallback_topics = await checkpoints.load_topics_plan(
                fingerprint=two_stage_topics_fp,
                srt_sha256=srt_sha256,
                allowed_models=self._split_models,
            )
            if loaded_fallback_topics is not None:
                logger.info(
                    "Найден совместимый чекпоинт двухэтапного плана (plan_id=%s): "
                    "продолжаем с него без повторного вызова unified_plan",
                    loaded_fallback_topics.plan_id,
                )
                return await self._plan_two_stage(
                    srt_content=srt_content,
                    ordered_cues=ordered_cues,
                    cue_count=cue_count,
                    srt_sha256=srt_sha256,
                    representation=representation,
                    split_topics_prompt_file=split_topics_prompt_file,
                    subsplit_prompt_file=subsplit_prompt_file,
                    on_progress=on_progress,
                    on_usage=on_usage,
                    checkpoints=checkpoints,
                    budget_task_id=budget_task_id,
                )

        split_section_prompt = self._read_prompt(subsplit_prompt_file)
        subsplit_prompt_sha256 = sha256_text(split_section_prompt)

        resolved_subsplits: dict[int, list[dict[str, Any]]] = {}
        resolved_cue_ranges: dict[int, list[tuple[int, int]]] = {}
        subsplit_deps: dict[int, tuple[int, str, str]] = {}
        pending_repair_items: list[
            tuple[int, dict[str, Any], str, str, tuple[int, int] | None]
        ] = []

        if loaded_unified_topics is not None:
            topics_data: list[dict[str, Any]] = [dict(t) for t in loaded_unified_topics.topics_data]
            plan_id = loaded_unified_topics.plan_id
            inferred_topic_bounds = infer_topic_cue_bounds(topics_data, ordered_cues)
            record_checkpoint_hit(
                stage="unified_plan",
                work_unit="lecture",
                model=loaded_unified_topics.ref.model,
                effort=loaded_unified_topics.ref.effort,
                transcript_representation=representation.version,
                representation_fingerprint=representation.fingerprint,
            )
            await _emit_progress(on_progress, 10)

            for topic_idx, topic in enumerate(topics_data):
                topic_bounds = (
                    inferred_topic_bounds[topic_idx]
                    if inferred_topic_bounds is not None and topic_idx < len(inferred_topic_bounds)
                    else None
                )
                start = str(topic["start"])
                end = str(topic["end"])
                if self._compact_transcript:
                    fragment = extract_compact_planning_fragment(ordered_cues, start, end)
                else:
                    fragment = extract_srt_fragment(srt_content, start, end)
                frag_sha = sha256_text(fragment)
                unified_topic_fp = compute_topic_subsplit_fingerprint(
                    plan_id=plan_id,
                    plan_fingerprint=unified_plan_fp,
                    topic_index=topic_idx,
                    topic_title=str(topic["title"]),
                    topic_start=start,
                    topic_end=end,
                    fragment_sha256=frag_sha,
                    srt_sha256=srt_sha256,
                    compact_transcript=self._compact_transcript,
                    representation_version=representation.version,
                    prompt_file=unified_prompt_file,
                    prompt_sha256=unified_prompt_sha256,
                    effort=self._effort_split,
                    models=self._split_models,
                    processing_version=UNIFIED_PLAN_PROCESSING_VERSION,
                    quality_policy_version=self._quality_policy_version,
                )
                repair_fp = compute_topic_subsplit_fingerprint(
                    plan_id=plan_id,
                    plan_fingerprint=unified_plan_fp,
                    topic_index=topic_idx,
                    topic_title=str(topic["title"]),
                    topic_start=start,
                    topic_end=end,
                    fragment_sha256=frag_sha,
                    srt_sha256=srt_sha256,
                    compact_transcript=self._compact_transcript,
                    representation_version=representation.version,
                    prompt_file=subsplit_prompt_file,
                    prompt_sha256=subsplit_prompt_sha256,
                    effort=self._effort_subsplit,
                    models=self._subsplit_models,
                    processing_version=TOPIC_SUBSPLIT_PROCESSING_VERSION,
                    quality_policy_version=self._quality_policy_version,
                )
                loaded_sub = await checkpoints.load_topic_subsplit(
                    plan_id=plan_id,
                    topic_index=topic_idx,
                    fingerprint=unified_topic_fp,
                    srt_sha256=srt_sha256,
                    allowed_models=self._split_models,
                    processing_version=UNIFIED_PLAN_PROCESSING_VERSION,
                )
                if loaded_sub is not None:
                    loaded_sections = [dict(s) for s in loaded_sub.sections]
                    resolved_subsplits[topic_idx] = loaded_sections
                    if topic_bounds is not None:
                        _, snapped_ranges = snap_repaired_topic_sections_to_cues(
                            loaded_sections,
                            topic_first_cue=topic_bounds[0],
                            topic_last_cue=topic_bounds[1],
                            ordered_cues=ordered_cues,
                            fallback_title=str(topic["title"]),
                        )
                        if len(snapped_ranges) == len(loaded_sections):
                            resolved_cue_ranges[topic_idx] = snapped_ranges
                    subsplit_deps[topic_idx] = (
                        topic_idx,
                        unified_topic_fp,
                        loaded_sub.ref.artifact.sha256,
                    )
                    record_checkpoint_hit(
                        stage="unified_plan",
                        work_unit=f"topic:{topic_idx}",
                        model=loaded_sub.ref.model,
                        effort=loaded_sub.ref.effort,
                        transcript_representation=representation.version,
                        representation_fingerprint=representation.fingerprint,
                    )
                    continue
                loaded_repaired = await checkpoints.load_topic_subsplit(
                    plan_id=plan_id,
                    topic_index=topic_idx,
                    fingerprint=repair_fp,
                    srt_sha256=srt_sha256,
                    allowed_models=self._subsplit_models,
                    processing_version=TOPIC_SUBSPLIT_PROCESSING_VERSION,
                )
                if loaded_repaired is not None:
                    loaded_sections = [dict(s) for s in loaded_repaired.sections]
                    resolved_subsplits[topic_idx] = loaded_sections
                    if topic_bounds is not None:
                        _, snapped_ranges = snap_repaired_topic_sections_to_cues(
                            loaded_sections,
                            topic_first_cue=topic_bounds[0],
                            topic_last_cue=topic_bounds[1],
                            ordered_cues=ordered_cues,
                            fallback_title=str(topic["title"]),
                        )
                        if len(snapped_ranges) == len(loaded_sections):
                            resolved_cue_ranges[topic_idx] = snapped_ranges
                    subsplit_deps[topic_idx] = (
                        topic_idx,
                        repair_fp,
                        loaded_repaired.ref.artifact.sha256,
                    )
                    record_checkpoint_hit(
                        stage="subsplit",
                        work_unit=f"topic:{topic_idx}",
                        model=loaded_repaired.ref.model,
                        effort=loaded_repaired.ref.effort,
                        transcript_representation=representation.version,
                        representation_fingerprint=representation.fingerprint,
                    )
                    continue
                pending_repair_items.append((topic_idx, topic, repair_fp, fragment, topic_bounds))
        else:
            unified_input = (
                format_compact_planning_transcript(ordered_cues)
                if self._compact_transcript
                else srt_content
            )
            unified_prompt = f"{unified_template}\n{unified_input}"
            estimated_tokens = estimate_input_tokens(prompt=unified_prompt).total_tokens
            if cue_count == 0 or estimated_tokens > self._unified_plan_max_input_tokens:
                skip_reason = "empty_transcript" if cue_count == 0 else "input_too_large"
                logger.warning(
                    "unified_plan пропущен (%s: cues=%d, estimated_tokens=%d > %d), "
                    "переход на двухэтапное планирование",
                    skip_reason,
                    cue_count,
                    estimated_tokens,
                    self._unified_plan_max_input_tokens,
                )
                record_skipped_operation(
                    stage="unified_plan",
                    work_unit="lecture",
                    reason=skip_reason,
                )
                return await self._plan_two_stage(
                    srt_content=srt_content,
                    ordered_cues=ordered_cues,
                    cue_count=cue_count,
                    srt_sha256=srt_sha256,
                    representation=representation,
                    split_topics_prompt_file=split_topics_prompt_file,
                    subsplit_prompt_file=subsplit_prompt_file,
                    on_progress=on_progress,
                    on_usage=on_usage,
                    checkpoints=checkpoints,
                    budget_task_id=budget_task_id,
                )

            if budget_task_id is not None:
                await self._reserve_required_budget(
                    budget_task_id,
                    [
                        (self._split_models, 1),
                        (self._render_models, 1),
                    ],
                )
            await _emit_progress(on_progress, 2)

            unified_captured_model: str | None = None

            async def _capture_unified_usage(payload: dict) -> None:
                nonlocal unified_captured_model
                model_val = payload.get("model")
                if isinstance(model_val, str) and model_val.strip():
                    unified_captured_model = model_val.strip()
                if on_usage is not None:
                    maybe = on_usage(payload)
                    if inspect.isawaitable(maybe):
                        await maybe

            fallback_reason: str | None = None
            validation = None
            unified_actual_model: str | None = None
            unified_actual_effort: str | None = None

            with llm_operation(
                stage="unified_plan",
                work_unit="lecture",
                transcript_representation=representation.version,
                representation_fingerprint=representation.fingerprint,
            ) as op:
                try:
                    unified_raw = await self._gemini.call(
                        prompt=unified_prompt,
                        models=self._split_models,
                        on_usage=_capture_unified_usage if checkpoints is not None else on_usage,
                        effort=self._effort_split,
                    )
                except LlmCallError as exc:
                    if exc.outcome == "tpm_oversized":
                        op.reject("tpm_oversized")
                        fallback_reason = "tpm_oversized"
                    else:
                        # Исчерпание квоты, auth, deadline и транспортные отказы НЕ вызывают
                        # дополнительное двухэтапное планирование.
                        raise
                else:
                    unified_actual_model = (
                        unified_captured_model
                        or op.current_model
                        or (self._split_models[0] if self._split_models else None)
                    )
                    unified_actual_effort = op.effort or self._effort_split
                    try:
                        parsed = _parse_json(unified_raw)
                        validation = parse_and_validate_unified_plan(parsed, ordered_cues)
                    except (
                        json.JSONDecodeError,
                        UnifiedPlanFatalError,
                        ValueError,
                        TypeError,
                        KeyError,
                    ) as err:
                        fallback_reason = (
                            err.reason
                            if isinstance(err, UnifiedPlanFatalError)
                            else (
                                "invalid_json"
                                if isinstance(err, json.JSONDecodeError)
                                else "schema_error"
                            )
                        )
                        op.reject(fallback_reason)
                    else:
                        op.accept()

            if fallback_reason is not None or validation is None:
                logger.warning(
                    "unified_plan непригоден целиком (%s), один переход на двухэтапный путь",
                    fallback_reason,
                )
                return await self._plan_two_stage(
                    srt_content=srt_content,
                    ordered_cues=ordered_cues,
                    cue_count=cue_count,
                    srt_sha256=srt_sha256,
                    representation=representation,
                    split_topics_prompt_file=split_topics_prompt_file,
                    subsplit_prompt_file=subsplit_prompt_file,
                    on_progress=on_progress,
                    on_usage=on_usage,
                    checkpoints=checkpoints,
                    budget_task_id=budget_task_id,
                )

            topics_data = [dict(t) for t in validation.topics_data]
            plan_id = compute_plan_id(unified_plan_fp, topics_data)
            if checkpoints is not None:
                await checkpoints.save_topics_plan(
                    plan_id=plan_id,
                    fingerprint=unified_plan_fp,
                    srt_sha256=srt_sha256,
                    topics_data=topics_data,
                    model=unified_actual_model,
                    effort=unified_actual_effort,
                    quality_policy_version=self._quality_policy_version,
                    processing_version=UNIFIED_PLAN_PROCESSING_VERSION,
                    stage_progress_pct=10,
                )
            else:
                await _emit_progress(on_progress, 10)

            for topic_idx, topic in enumerate(topics_data):
                start = str(topic["start"])
                end = str(topic["end"])
                if self._compact_transcript:
                    fragment = extract_compact_planning_fragment(ordered_cues, start, end)
                else:
                    fragment = extract_srt_fragment(srt_content, start, end)
                frag_sha = sha256_text(fragment)
                valid_topic_sections = validation.topics_sections[topic_idx]
                valid_topic_ranges = validation.topic_section_cue_ranges[topic_idx]

                if valid_topic_sections is not None and valid_topic_ranges is not None:
                    resolved_subsplits[topic_idx] = [dict(s) for s in valid_topic_sections]
                    resolved_cue_ranges[topic_idx] = list(valid_topic_ranges)
                    if checkpoints is not None:
                        unified_topic_fp = compute_topic_subsplit_fingerprint(
                            plan_id=plan_id,
                            plan_fingerprint=unified_plan_fp,
                            topic_index=topic_idx,
                            topic_title=str(topic["title"]),
                            topic_start=start,
                            topic_end=end,
                            fragment_sha256=frag_sha,
                            srt_sha256=srt_sha256,
                            compact_transcript=self._compact_transcript,
                            representation_version=representation.version,
                            prompt_file=unified_prompt_file,
                            prompt_sha256=unified_prompt_sha256,
                            effort=self._effort_split,
                            models=self._split_models,
                            processing_version=UNIFIED_PLAN_PROCESSING_VERSION,
                            quality_policy_version=self._quality_policy_version,
                        )
                        ref = await checkpoints.save_topic_subsplit(
                            plan_id=plan_id,
                            topic_index=topic_idx,
                            fingerprint=unified_topic_fp,
                            srt_sha256=srt_sha256,
                            sections=valid_topic_sections,
                            model=unified_actual_model,
                            effort=unified_actual_effort,
                            quality_policy_version=self._quality_policy_version,
                            processing_version=UNIFIED_PLAN_PROCESSING_VERSION,
                            stage_progress_pct=20,
                        )
                        subsplit_deps[topic_idx] = (
                            topic_idx,
                            unified_topic_fp,
                            ref.artifact.sha256,
                        )
                else:
                    logger.warning(
                        "unified_plan: локальный дефект темы #%d (%s), точечный пересчёт",
                        topic_idx,
                        validation.defective_topics.get(topic_idx, "unknown"),
                    )
                    repair_fp = compute_topic_subsplit_fingerprint(
                        plan_id=plan_id,
                        plan_fingerprint=unified_plan_fp,
                        topic_index=topic_idx,
                        topic_title=str(topic["title"]),
                        topic_start=start,
                        topic_end=end,
                        fragment_sha256=frag_sha,
                        srt_sha256=srt_sha256,
                        compact_transcript=self._compact_transcript,
                        representation_version=representation.version,
                        prompt_file=subsplit_prompt_file,
                        prompt_sha256=subsplit_prompt_sha256,
                        effort=self._effort_subsplit,
                        models=self._subsplit_models,
                        processing_version=TOPIC_SUBSPLIT_PROCESSING_VERSION,
                        quality_policy_version=self._quality_policy_version,
                    )
                    pending_repair_items.append(
                        (
                            topic_idx,
                            topic,
                            repair_fp,
                            fragment,
                            validation.topic_cue_bounds[topic_idx],
                        )
                    )

        total_topics = max(len(topics_data), 1)
        repair_done = len(resolved_subsplits)
        if repair_done > 0 and not pending_repair_items:
            await _emit_progress(on_progress, 30)

        async def _repair_worker(
            item: tuple[int, dict[str, Any], str, str, tuple[int, int] | None],
        ) -> tuple[int, list[dict[str, Any]], str | None, str | None, bool]:
            topic_idx, topic, _repair_fp, fragment, _bounds = item
            return await self._split_topic_into_sections_with_meta(
                topic_index=topic_idx,
                topic_data=topic,
                srt_content=srt_content,
                split_prompt_template=split_section_prompt,
                on_usage=on_usage,
                ordered_cues=ordered_cues,
                representation=representation,
                fragment=fragment,
                capture_model_from_usage=checkpoints is not None,
            )

        async def _on_repair_done(
            item: tuple[int, dict[str, Any], str, str, tuple[int, int] | None],
            res: tuple[int, list[dict[str, Any]], str | None, str | None, bool],
        ) -> None:
            nonlocal repair_done
            topic_idx, topic, repair_fp, _fragment, bounds = item
            idx, sections, used_model, used_effort, fallback_used = res
            repair_done += 1
            pct = 10 + int((repair_done / total_topics) * 20)

            topic_end_s: float | None = None
            try:
                topic_end_s = parse_srt_time(str(topic["end"]))
            except (ValueError, TypeError):
                topic_end_s = None
            repaired = [dict(s) for s in sections]
            _repair_section_timeline([repaired], srt_content, default_end=topic_end_s)

            if bounds is not None:
                snapped_titles, snapped_ranges = snap_repaired_topic_sections_to_cues(
                    repaired,
                    topic_first_cue=bounds[0],
                    topic_last_cue=bounds[1],
                    ordered_cues=ordered_cues,
                    fallback_title=str(topic["title"]),
                )
                built_single, _ = build_section_timeline_from_cue_ranges(
                    [snapped_titles], [snapped_ranges], ordered_cues
                )
                repaired = built_single[0]
                resolved_cue_ranges[idx] = snapped_ranges

            if checkpoints is not None:
                try:
                    validated_sections = validate_topic_sections(repaired)
                except (ValueError, KeyError, TypeError) as err:
                    logger.warning(
                        "ремонт темы #%d не прошёл валидацию (%s), fallback в одну секцию",
                        topic_idx,
                        err,
                    )
                    validated_sections = validate_topic_sections(
                        [
                            {
                                "title": str(topic["title"]),
                                "start": str(topic["start"]),
                                "end": str(topic["end"]),
                            }
                        ]
                    )
                    fallback_used = True
                    if bounds is not None:
                        resolved_cue_ranges[idx] = [bounds]
                ref = await checkpoints.save_topic_subsplit(
                    plan_id=plan_id,
                    topic_index=idx,
                    fingerprint=repair_fp,
                    srt_sha256=srt_sha256,
                    sections=validated_sections,
                    model=used_model,
                    effort=used_effort,
                    quality_policy_version=self._quality_policy_version,
                    fallback_used=fallback_used,
                    processing_version=TOPIC_SUBSPLIT_PROCESSING_VERSION,
                    stage_progress_pct=pct,
                )
                resolved_subsplits[idx] = [dict(s) for s in validated_sections]
                subsplit_deps[idx] = (idx, repair_fp, ref.artifact.sha256)
            else:
                resolved_subsplits[idx] = repaired
                await _emit_progress(on_progress, pct)

        if pending_repair_items:
            if budget_task_id is not None:
                await self._reserve_required_budget(
                    budget_task_id,
                    [
                        (self._subsplit_models, len(pending_repair_items)),
                        (self._render_models, max(len(topics_data), 1)),
                    ],
                )
            await run_bounded_stage(
                pending_repair_items,
                _repair_worker,
                concurrency=self._concurrency_subsplit,
                on_item_done=_on_repair_done,
            )

        have_exact_ranges = len(resolved_cue_ranges) == len(topics_data) and len(topics_data) > 0

        section_plan_fp = ""
        if checkpoints is not None:
            section_plan_fp = compute_section_plan_fingerprint(
                plan_id=plan_id,
                plan_fingerprint=unified_plan_fp,
                srt_sha256=srt_sha256,
                cue_count=cue_count,
                subsplit_deps=[subsplit_deps[i] for i in range(len(topics_data))],
            )
            loaded_section_plan = await checkpoints.load_section_plan(
                plan_id=plan_id,
                fingerprint=section_plan_fp,
                srt_sha256=srt_sha256,
                cue_count=cue_count,
                expected_topic_count=len(topics_data),
            )
            if loaded_section_plan is not None:
                topics_sections: list[list[dict[str, Any]]] = [
                    [dict(s) for s in secs] for secs in loaded_section_plan.topics_sections
                ]
                cue_ranges = loaded_section_plan.cue_ranges
                record_checkpoint_hit(
                    stage="section_plan",
                    work_unit="lecture",
                    model=None,
                    effort=None,
                    transcript_representation=representation.version,
                    representation_fingerprint=representation.fingerprint,
                )
            else:
                if have_exact_ranges:
                    built_sections, cue_ranges = build_section_timeline_from_cue_ranges(
                        [resolved_subsplits[i] for i in range(len(topics_data))],
                        [resolved_cue_ranges[i] for i in range(len(topics_data))],
                        ordered_cues,
                    )
                    topics_sections = [[dict(s) for s in secs] for secs in built_sections]
                else:
                    topics_sections = [
                        [dict(s) for s in resolved_subsplits[i]] for i in range(len(topics_data))
                    ]
                    _repair_section_timeline(topics_sections, srt_content)
                    cue_ranges = snap_sections_to_cues(topics_sections, srt_content)
                validated_plan = validate_plan_boundaries(topics_sections, cue_ranges, cue_count)
                await checkpoints.save_section_plan(
                    plan_id=plan_id,
                    fingerprint=section_plan_fp,
                    srt_sha256=srt_sha256,
                    topics_sections=validated_plan,
                    cue_ranges=cue_ranges,
                    cue_count=cue_count,
                    stage_progress_pct=30,
                )
                topics_sections = [[dict(s) for s in secs] for secs in validated_plan]
        else:
            if have_exact_ranges:
                built_sections, cue_ranges = build_section_timeline_from_cue_ranges(
                    [resolved_subsplits[i] for i in range(len(topics_data))],
                    [resolved_cue_ranges[i] for i in range(len(topics_data))],
                    ordered_cues,
                )
                topics_sections = [[dict(s) for s in secs] for secs in built_sections]
            else:
                topics_sections = [resolved_subsplits[i] for i in range(len(topics_data))]
                _repair_section_timeline(topics_sections, srt_content)
                cue_ranges = snap_sections_to_cues(topics_sections, srt_content)

        return (
            topics_data,
            topics_sections,
            cue_ranges,
            plan_id,
            unified_plan_fp,
            section_plan_fp,
        )

    async def _structurize_impl(
        self,
        srt_path: Path,
        output_dir: Path,
        slide_assets: list[SlideAsset] | None = None,
        context: StructurizeContext | None = None,
        on_progress: ProgressCallback | None = None,
        on_usage: UsageCallback | None = None,
        slide_images: list[Path] | None = None,
        checkpoints: TaskCheckpointSession | None = None,
        budget_task_id: str | None = None,
    ) -> StructurizeResult:
        if slide_assets is None:
            slide_assets = [
                SlideAsset(
                    slide_num=index,
                    path=path,
                    origin="document",
                    extracted_text="",
                    native_text_quality="none",
                )
                for index, path in enumerate(slide_images or [], start=1)
            ]
        context = context or StructurizeContext(source_kind="audio")
        output_dir.mkdir(parents=True, exist_ok=True)
        srt_content = srt_path.read_text(encoding="utf-8")
        ordered_cues = parse_ordered_cues(srt_content)
        cue_count = len(ordered_cues)
        split_topics_prompt_file = self._resolve_prompt_filename(
            "split_topics_v1.md", "split_topics_compact_v1.md"
        )
        subsplit_prompt_file = self._resolve_prompt_filename("split_v1.md", "split_compact_v1.md")
        render_prompt_file = self._resolve_prompt_filename("section_v1.md", "section_compact_v1.md")
        prompt_versions = {
            "split_topics": split_topics_prompt_file,
            "subsplit": subsplit_prompt_file,
            "render": render_prompt_file,
        }
        if self._unified_plan:
            prompt_versions["unified_plan"] = self._resolve_prompt_filename(
                "unified_plan_v1.md", "unified_plan_compact_v1.md"
            )
        representation = build_transcript_representation_info(
            compact_enabled=self._compact_transcript,
            prompt_versions=prompt_versions,
            srt_content=srt_content,
            cue_count=cue_count,
        )
        srt_sha256 = representation.source_srt_sha256
        slide_bytes = [asset.path.read_bytes() for asset in slide_assets]

        if self._unified_plan:
            (
                topics_data,
                topics_sections,
                cue_ranges,
                plan_id,
                topics_plan_fp,
                section_plan_fp,
            ) = await self._plan_unified_or_fallback(
                srt_content=srt_content,
                ordered_cues=ordered_cues,
                cue_count=cue_count,
                srt_sha256=srt_sha256,
                representation=representation,
                split_topics_prompt_file=split_topics_prompt_file,
                subsplit_prompt_file=subsplit_prompt_file,
                on_progress=on_progress,
                on_usage=on_usage,
                checkpoints=checkpoints,
                budget_task_id=budget_task_id,
            )
        else:
            (
                topics_data,
                topics_sections,
                cue_ranges,
                plan_id,
                topics_plan_fp,
                section_plan_fp,
            ) = await self._plan_two_stage(
                srt_content=srt_content,
                ordered_cues=ordered_cues,
                cue_count=cue_count,
                srt_sha256=srt_sha256,
                representation=representation,
                split_topics_prompt_file=split_topics_prompt_file,
                subsplit_prompt_file=subsplit_prompt_file,
                on_progress=on_progress,
                on_usage=on_usage,
                checkpoints=checkpoints,
                budget_task_id=budget_task_id,
            )

        v2_assignments: tuple[SlideAssignment, ...] = ()
        v2_catalog: dict[int, SlideCatalogEntry] = {}
        if slide_assets and self._document_alignment_mode in {"shadow", "v2"}:
            try:
                align_kwargs: dict[str, Any] = {
                    "assets": slide_assets,
                    "section_layout": topics_sections,
                    "srt_content": srt_content,
                    "on_usage": on_usage,
                }
                align_params = inspect.signature(self._document_alignment.align).parameters
                accepts_var_kw = any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in align_params.values()
                )
                for key, value in (
                    ("checkpoints", checkpoints),
                    ("plan_id", plan_id),
                    ("slide_windows", context.slide_windows),
                ):
                    if accepts_var_kw or key in align_params:
                        align_kwargs[key] = value
                alignment = await self._document_alignment.align(**align_kwargs)
                v2_assignments = alignment.assignments
                v2_catalog = alignment.catalog
            except TaskOwnershipLost:
                raise
            except Exception as error:  # noqa: BLE001 - explicit outer fail-safe
                logger.exception(
                    "document alignment %s failed: %s",
                    self._document_alignment_mode,
                    error,
                )
                if self._document_alignment_mode == "v2":
                    v2_assignments = tuple(
                        SlideAssignment(
                            asset.slide_num,
                            "unmentioned",
                            None,
                            (),
                            None,
                            "unresolved",
                            0.0,
                            "alignment_error",
                            status_reason="alignment_failed",
                        )
                        for asset in slide_assets
                    )

        # ── Этап 3: Slide match (30% → 50%) ────────────────────────
        topic_slide_mapping: list[dict[int, list[int]]] = [{} for _ in topics_data]

        if slide_assets and self._document_alignment_mode != "v2":
            slide_images_sha256 = [hashlib.sha256(b).hexdigest() for b in slide_bytes]

            # 3a. Грубый match: темы → слайды (1 вызов)
            rough_prompt_file = "slide_match_topics_v1.md"
            rough_prompt_template = self._read_prompt(rough_prompt_file)
            rough_fp = (
                compute_legacy_slide_match_topics_fingerprint(
                    plan_id=plan_id,
                    plan_fingerprint=topics_plan_fp,
                    srt_sha256=srt_sha256,
                    topics_data=topics_data,
                    slide_images_sha256=slide_images_sha256,
                    prompt_file=rough_prompt_file,
                    prompt_sha256=sha256_text(rough_prompt_template),
                    effort=self._effort_subsplit,
                    models=self._slide_match_legacy_pass1_models,
                    quality_policy_version=self._quality_policy_version,
                )
                if checkpoints is not None
                else ""
            )
            loaded_rough = (
                await checkpoints.load_legacy_slide_match_topics(
                    plan_id=plan_id,
                    fingerprint=rough_fp,
                    srt_sha256=srt_sha256,
                    expected_topic_count=len(topics_data),
                    allowed_models=self._slide_match_legacy_pass1_models,
                )
                if checkpoints is not None
                else None
            )
            if loaded_rough is not None:
                topic_slides: list[list[int]] = [list(item) for item in loaded_rough.topic_slides]
                record_checkpoint_hit(
                    stage="slide_match_topics",
                    work_unit="lecture",
                    model=loaded_rough.ref.model,
                    effort=loaded_rough.ref.effort,
                )
            else:
                topics_json = json.dumps(topics_data, ensure_ascii=False)
                rough_prompt = f"{rough_prompt_template}\n\nТемы лекции:\n{topics_json}"
                rough_captured_model: str | None = None

                async def _capture_rough_usage(payload: dict) -> None:
                    nonlocal rough_captured_model
                    model_val = payload.get("model")
                    if isinstance(model_val, str) and model_val.strip():
                        rough_captured_model = model_val.strip()
                    if on_usage is not None:
                        maybe = on_usage(payload)
                        if inspect.isawaitable(maybe):
                            await maybe

                rough_accepted = False
                with llm_operation(stage="slide_match_topics", work_unit="lecture") as op:
                    rough_raw = await self._gemini.call(
                        prompt=rough_prompt,
                        models=self._slide_match_legacy_pass1_models,
                        images=slide_bytes,
                        on_usage=_capture_rough_usage if checkpoints is not None else on_usage,
                        effort=self._effort_subsplit,
                    )
                    rough_actual_model = (
                        rough_captured_model
                        or op.current_model
                        or (
                            self._slide_match_legacy_pass1_models[0]
                            if self._slide_match_legacy_pass1_models
                            else None
                        )
                    )
                    rough_actual_effort = op.effort or self._effort_subsplit
                    rough_mapping = _parse_json(rough_raw)
                    if not isinstance(rough_mapping, dict):
                        op.reject("schema_error")
                        rough_mapping = {}
                    else:
                        op.accept()
                        rough_accepted = True

                topic_slides = []
                for i in range(len(topics_data)):
                    raw_list = rough_mapping.get(str(i), rough_mapping.get(i, []))
                    if isinstance(raw_list, list):
                        try:
                            topic_slides.append([int(x) for x in raw_list])
                        except (TypeError, ValueError) as exc:
                            raise LlmOutputError(
                                f"Некорректный индекс слайда в ответе slide_match_topics: {exc}",
                                reason="schema_error",
                            ) from exc
                    else:
                        topic_slides.append([])

                if checkpoints is not None and rough_accepted:
                    await checkpoints.save_legacy_slide_match_topics(
                        plan_id=plan_id,
                        fingerprint=rough_fp,
                        srt_sha256=srt_sha256,
                        topic_slides=topic_slides,
                        model=rough_actual_model,
                        effort=rough_actual_effort,
                        quality_policy_version=self._quality_policy_version,
                        stage_progress_pct=40,
                    )

            await _emit_progress(on_progress, 40)

            # 3b. Точный match: подтемы → слайды (N вызовов)
            fine_prompt_file = "slide_match_v1.md"
            fine_prompt_sha256 = sha256_text(self._read_prompt(fine_prompt_file))
            pending_fine_items: list[tuple[int, str]] = []
            fine_done = 0
            total_fine_topics = max(len(topics_data), 1)

            for topic_idx in range(len(topics_data)):
                t_slide_indices = topic_slides[topic_idx]
                if not t_slide_indices or not slide_bytes:
                    topic_slide_mapping[topic_idx] = {}
                    fine_done += 1
                    continue
                fine_fp = ""
                if checkpoints is not None:
                    t_slide_hashes = [
                        slide_images_sha256[idx - 1]
                        for idx in t_slide_indices
                        if 1 <= idx <= len(slide_images_sha256)
                    ]
                    fine_fp = compute_legacy_slide_match_section_fingerprint(
                        plan_id=plan_id,
                        section_plan_fingerprint=section_plan_fp,
                        srt_sha256=srt_sha256,
                        topic_index=topic_idx,
                        sections_data=topics_sections[topic_idx],
                        slide_indices=t_slide_indices,
                        slide_images_sha256=t_slide_hashes,
                        prompt_file=fine_prompt_file,
                        prompt_sha256=fine_prompt_sha256,
                        effort=self._effort_subsplit,
                        models=self._slide_match_legacy_pass2_models,
                        quality_policy_version=self._quality_policy_version,
                    )
                    loaded_fine = await checkpoints.load_legacy_slide_match_section(
                        plan_id=plan_id,
                        topic_index=topic_idx,
                        fingerprint=fine_fp,
                        srt_sha256=srt_sha256,
                        allowed_models=self._slide_match_legacy_pass2_models,
                    )
                    if loaded_fine is not None:
                        topic_slide_mapping[topic_idx] = {
                            k: list(v) for k, v in loaded_fine.mapping.items()
                        }
                        fine_done += 1
                        record_checkpoint_hit(
                            stage="slide_match_sections",
                            work_unit=f"topic:{topic_idx}",
                            model=loaded_fine.ref.model,
                            effort=loaded_fine.ref.effort,
                        )
                        continue
                pending_fine_items.append((topic_idx, fine_fp))

            async def _fine_worker(
                item: tuple[int, str],
            ) -> tuple[int, dict[int, list[int]], str | None, str | None, bool]:
                topic_idx, _fine_fp = item
                return await self._match_slides_for_topic_with_meta(
                    topic_index=topic_idx,
                    sections_data=topics_sections[topic_idx],
                    slide_bytes=slide_bytes,
                    slide_indices=topic_slides[topic_idx],
                    on_usage=on_usage,
                    capture_model_from_usage=checkpoints is not None,
                )

            async def _on_fine_done(
                item: tuple[int, str],
                result: tuple[int, dict[int, list[int]], str | None, str | None, bool],
            ) -> None:
                nonlocal fine_done
                _topic_idx, fine_fp = item
                idx, mapping, used_model, used_effort, accepted = result
                topic_slide_mapping[idx] = mapping
                fine_done += 1
                fine_pct = 40 + int((fine_done / total_fine_topics) * 10)
                if checkpoints is not None and accepted:
                    await checkpoints.save_legacy_slide_match_section(
                        plan_id=plan_id,
                        topic_index=idx,
                        fingerprint=fine_fp,
                        srt_sha256=srt_sha256,
                        mapping=mapping,
                        model=used_model,
                        effort=used_effort,
                        quality_policy_version=self._quality_policy_version,
                        stage_progress_pct=fine_pct,
                    )
                else:
                    await _emit_progress(on_progress, fine_pct)

            if pending_fine_items:
                await run_bounded_stage(
                    pending_fine_items,
                    _fine_worker,
                    concurrency=self._concurrency_subsplit,
                    on_item_done=_on_fine_done,
                )

        await _emit_progress(on_progress, 50)

        if self._document_alignment_mode == "v2":
            for assignment in v2_assignments:
                if assignment.match_status != "discussed" or assignment.global_section_id is None:
                    continue
                global_id = 0
                for topic_index, sections in enumerate(topics_sections):
                    for local_index, _section in enumerate(sections):
                        if global_id == assignment.global_section_id:
                            topic_slide_mapping[topic_index].setdefault(local_index, []).append(
                                assignment.slide_num
                            )
                        global_id += 1

        # ── Этап 4: Render (50% → 100%) ────────────────────────────
        section_prompt_template = self._read_prompt(render_prompt_file)
        render_prompt_sha256 = sha256_text(section_prompt_template)

        section_spelling_slides = _section_spelling_slides(v2_assignments, v2_catalog)

        render_specs: list[tuple[int, dict[str, Any], list[int]]] = []
        global_idx = 0
        index_map: list[tuple[int, int]] = []

        for topic_idx, sections_list in enumerate(topics_sections):
            slide_map = topic_slide_mapping[topic_idx]
            for section_idx, section_data in enumerate(sections_list):
                section_slides = slide_map.get(section_idx, [])
                render_specs.append((global_idx, section_data, section_slides))
                index_map.append((topic_idx, section_idx))
                global_idx += 1

        total_renders = len(render_specs)
        rendered: dict[int, Section] = {}
        effective_slide_bytes = slide_bytes if self._document_alignment_mode != "v2" else []
        pending_render_items: list[
            tuple[int, dict[str, Any], list[int], str, str, list[bytes], str, SectionRenderRoute]
        ] = []

        for gidx, sec_data, sec_slides in render_specs:
            sec_start = str(sec_data["start"])
            sec_end = str(sec_data["end"])
            sec_cue_range = cue_ranges[gidx] if cue_ranges else None
            if self._compact_transcript:
                if sec_cue_range is not None:
                    sec_fragment = format_compact_render_transcript(
                        ordered_cues, cue_range=sec_cue_range
                    )
                else:
                    sec_fragment = extract_compact_render_fragment(ordered_cues, sec_start, sec_end)
            elif sec_cue_range is not None:
                sec_fragment = extract_srt_cue_range(srt_content, *sec_cue_range)
            else:
                sec_fragment = extract_srt_fragment(srt_content, sec_start, sec_end)

            sec_slide_context = _slide_context_block(
                [v2_catalog[num] for num in section_spelling_slides.get(gidx, ())]
            )
            sec_related_images = [
                effective_slide_bytes[idx - 1]
                for idx in sec_slides
                if 1 <= idx <= len(effective_slide_bytes)
            ]
            sec_route = select_section_render_route(
                profile=self._render_profile,
                fragment=sec_fragment,
                flash_models=self._render_models,
                lite_models=self._render_lite_models,
                flash_effort=self._effort_render,
                lite_effort=self._effort_render_lite,
                title=str(sec_data["title"]),
                slide_context=sec_slide_context,
            )
            sec_cp_models = list(dict.fromkeys([*sec_route.models, *sec_route.repair_models]))
            sec_fp = ""
            if checkpoints is not None:
                sec_fp = compute_rendered_section_fingerprint(
                    plan_id=plan_id,
                    section_plan_fingerprint=section_plan_fp,
                    srt_sha256=srt_sha256,
                    section_index=gidx,
                    title=str(sec_data["title"]),
                    start=sec_start,
                    end=sec_end,
                    cue_range=sec_cue_range,
                    fragment_sha256=sha256_text(sec_fragment),
                    compact_transcript=self._compact_transcript,
                    representation_version=representation.version,
                    slide_context_sha256=sha256_text(sec_slide_context)
                    if sec_slide_context
                    else "",
                    images_sha256=[hashlib.sha256(img).hexdigest() for img in sec_related_images],
                    prompt_file=render_prompt_file,
                    prompt_sha256=render_prompt_sha256,
                    effort=sec_route.effort,
                    models=sec_cp_models,
                    quality_policy_version=self._quality_policy_version,
                )
                loaded_sec = await checkpoints.load_rendered_section(
                    plan_id=plan_id,
                    section_index=gidx,
                    fingerprint=sec_fp,
                    srt_sha256=srt_sha256,
                    allowed_models=sec_cp_models,
                )
                if loaded_sec is not None:
                    rendered[gidx] = Section(
                        title=str(sec_data["title"]),
                        start=format_time(sec_start),
                        end=format_time(sec_end),
                        content=loaded_sec.content,
                        slide_indices=list(sec_slides),
                    )
                    record_checkpoint_hit(
                        stage="render",
                        work_unit=f"section:{gidx}",
                        model=loaded_sec.ref.model,
                        effort=loaded_sec.ref.effort,
                        transcript_representation=representation.version,
                        representation_fingerprint=representation.fingerprint,
                    )
                    continue
            pending_render_items.append(
                (
                    gidx,
                    sec_data,
                    sec_slides,
                    sec_fragment,
                    sec_slide_context,
                    sec_related_images,
                    sec_fp,
                    sec_route,
                )
            )

        render_done = len(rendered)
        if render_done > 0:
            init_pct = 50 + int((render_done / max(total_renders, 1)) * 50)
            await _emit_progress(
                on_progress, min(init_pct, 99) if checkpoints is not None else init_pct
            )

        async def _persist_rendered_section(
            item: tuple[
                int, dict[str, Any], list[int], str, str, list[bytes], str, SectionRenderRoute
            ],
            result: tuple[int, Section, str | None, str | None],
        ) -> None:
            nonlocal render_done
            gidx, _sec_data, _sec_slides, _frag, _ctx, _imgs, sec_fp, _sec_route = item
            idx, section, used_model, used_effort = result
            if idx in rendered:
                return
            render_done += 1
            pct = 50 + int((render_done / max(total_renders, 1)) * 50)
            if checkpoints is not None:
                try:
                    await checkpoints.save_rendered_section(
                        plan_id=plan_id,
                        section_index=idx,
                        fingerprint=sec_fp,
                        srt_sha256=srt_sha256,
                        title=section.title,
                        start=section.start,
                        end=section.end,
                        content=section.content,
                        model=used_model,
                        effort=used_effort,
                        quality_policy_version=self._quality_policy_version,
                        stage_progress_pct=min(pct, 99),
                    )
                except TaskOwnershipLost:
                    raise
                except Exception:
                    # Ответ LLM получен, но долговечная фиксация не удалась:
                    # фиксируем неопределённый исход и не запускаем бесконтрольный повтор.
                    record_indeterminate_outcome(
                        stage="render",
                        work_unit=f"section:{gidx}",
                        outcome="checkpoint_save_failed",
                        model=used_model,
                        effort=used_effort,
                        transcript_representation=representation.version,
                        representation_fingerprint=representation.fingerprint,
                    )
                    with contextlib.suppress(Exception):
                        await checkpoints.record_indeterminate_unit(
                            stage="render",
                            work_unit=f"section:{gidx}",
                            reason="checkpoint_save_failed",
                            model=used_model,
                            effort=used_effort,
                        )
                    raise
                rendered[idx] = section
            else:
                rendered[idx] = section
                await _emit_progress(on_progress, pct)

        if pending_render_items:
            await self._execute_render_units(
                pending_render_items=pending_render_items,
                index_map=index_map,
                srt_content=srt_content,
                ordered_cues=ordered_cues,
                representation=representation,
                section_prompt_template=section_prompt_template,
                effective_slide_bytes=effective_slide_bytes,
                cue_ranges=cue_ranges,
                on_usage=on_usage,
                checkpoints=checkpoints,
                budget_task_id=budget_task_id,
                persist_section=_persist_rendered_section,
            )

        # Собираем результат: list[Topic]
        result: list[Topic] = []
        for topic_idx, topic_data in enumerate(topics_data):
            topic_sections: list[Section] = []
            topic_slide_idxs: list[int] = []
            for gidx, (tidx, _sidx) in enumerate(index_map):
                if tidx == topic_idx:
                    section = rendered[gidx]
                    topic_sections.append(section)
                    topic_slide_idxs.extend(section.slide_indices)

            if not topic_sections:
                # Все подтемы схлопнулись при сдвиге к границам реплик.
                continue

            seen: set[int] = set()
            unique_slides: list[int] = []
            for s in topic_slide_idxs:
                if s not in seen:
                    seen.add(s)
                    unique_slides.append(s)
            unique_slides.sort()

            result.append(
                Topic(
                    title=str(topic_data["title"]),
                    # Нормализуем таймкод до ЧЧ:ММ:СС (см. Section выше).
                    start=format_time(str(topic_data["start"])),
                    end=format_time(str(topic_data["end"])),
                    sections=topic_sections,
                    slide_indices=unique_slides,
                )
            )

        # ── Страховка: вставляем слайды, потерянные LLM ──────
        if slide_assets and self._document_alignment_mode != "v2":
            backfill_missing_slides(result, len(slide_assets))

        await _emit_progress(on_progress, 100)
        if self._document_alignment_mode == "v2":
            placements: list[SlidePlacement] = []
            assets_by_num = {asset.slide_num: asset for asset in slide_assets}
            # Колонтитулы колоды не различают слайды — как и в каталоге выравнивания.
            boilerplate = detect_boilerplate_lines(slide_assets)
            flat_sections = [section for topic in result for section in topic.sections]
            # Реплики-доказательства указывают, какой абзац раздела пересказывает
            # момент показа слайда; номера — те же, что дал выравниванию parse_srt_blocks.
            cue_text = {block.block_id: block.text for block in parse_srt_blocks(srt_content)}
            for assignment in v2_assignments:
                if assignment.match_status == "duplicate":
                    placements.append(
                        SlidePlacement(
                            assignment.slide_num,
                            "suppressed",
                            None,
                            anchor_confidence="none",
                            fallback_reason=assignment.reason_code,
                        )
                    )
                    continue
                entry_result = native_text_fallback(
                    assets_by_num[assignment.slide_num], boilerplate=boilerplate
                )
                if assignment.global_section_id is not None and assignment.global_section_id < len(
                    flat_sections
                ):
                    section = flat_sections[assignment.global_section_id]
                    section.content, placement = anchor_assignment(
                        assignment,
                        entry_result.entry,
                        section.content,
                        evidence_text=" ".join(
                            cue_text.get(block_id, "") for block_id in assignment.evidence_block_ids
                        ),
                    )
                else:
                    placement = SlidePlacement(
                        assignment.slide_num,
                        "appendix",
                        None,
                        anchor_confidence="none",
                        fallback_reason=assignment.reason_code,
                    )
                placements.append(placement)
            for section_id, section in enumerate(flat_sections):
                section.slide_indices = sorted(
                    placement.slide_num
                    for placement in placements
                    if placement.global_section_id == section_id
                    and placement.output_kind in {"inline", "section_gallery"}
                )
            for topic in result:
                topic.slide_indices = sorted(
                    {slide for section in topic.sections for slide in section.slide_indices}
                )
            try:
                write_diagnostic(
                    output_dir / "document-slide-alignment.json",
                    mode=self._document_alignment_mode,
                    assignments=v2_assignments,
                    placements=tuple(placements),
                    prompt_versions={
                        "catalog": "native-text-v1",
                        "alignment": "dp-v1",
                        "transcript_representation": representation.version,
                        "representation_fingerprint": representation.fingerprint,
                    },
                )
            except Exception as error:  # noqa: BLE001 - diagnostics must never fail processing
                logger.warning("document alignment diagnostics write failed: %s", error)
            return StructurizeResult(
                result,
                v2_assignments,
                tuple(placements),
                representation=representation,
            )

        assignments: list[SlideAssignment] = []
        placements: list[SlidePlacement] = []
        by_slide = {
            slide_num: global_section_id
            for global_section_id, section in enumerate(
                section for topic in result for section in topic.sections
            )
            for slide_num in section.slide_indices
        }
        for asset in slide_assets:
            global_section_id = by_slide.get(asset.slide_num)
            if global_section_id is None:
                assignments.append(
                    SlideAssignment(
                        asset.slide_num,
                        "unmentioned",
                        None,
                        (),
                        None,
                        "unresolved",
                        0.0,
                        "legacy_unassigned",
                        status_reason="legacy_mode",
                    )
                )
                placements.append(
                    SlidePlacement(
                        asset.slide_num,
                        "appendix",
                        None,
                        anchor_confidence="none",
                        fallback_reason="legacy_unassigned",
                    )
                )
            else:
                assignments.append(
                    SlideAssignment(
                        asset.slide_num,
                        "discussed",
                        global_section_id,
                        (),
                        None,
                        "probable",
                        0.0,
                        "legacy_mapping",
                    )
                )
                placements.append(
                    SlidePlacement(
                        asset.slide_num,
                        "section_gallery",
                        global_section_id,
                        gallery_position="before_content",
                        anchor_confidence="fallback",
                        fallback_reason="legacy_mapping",
                    )
                )
        if self._document_alignment_mode == "shadow":
            try:
                write_diagnostic(
                    output_dir / "document-slide-alignment.json",
                    mode=self._document_alignment_mode,
                    assignments=v2_assignments,
                    placements=tuple(placements),
                    prompt_versions={
                        "catalog": "native-text-v1",
                        "alignment": "dp-v1",
                        "transcript_representation": representation.version,
                        "representation_fingerprint": representation.fingerprint,
                    },
                )
            except Exception as error:  # noqa: BLE001 - diagnostics must never fail processing
                logger.warning("document alignment diagnostics write failed: %s", error)
        return StructurizeResult(
            result,
            tuple(assignments),
            tuple(placements),
            representation=representation,
        )

    async def _execute_render_units(
        self,
        *,
        pending_render_items: list[
            tuple[int, dict[str, Any], list[int], str, str, list[bytes], str, SectionRenderRoute]
        ],
        index_map: Sequence[tuple[int, int]],
        srt_content: str,
        ordered_cues: Sequence[TranscriptBlock],
        representation: TranscriptRepresentationInfo,
        section_prompt_template: str,
        effective_slide_bytes: list[bytes],
        cue_ranges: Sequence[tuple[int, int]] | None,
        on_usage: UsageCallback | None,
        checkpoints: TaskCheckpointSession | None,
        budget_task_id: str | None,
        persist_section: Callable[
            [
                tuple[
                    int, dict[str, Any], list[int], str, str, list[bytes], str, SectionRenderRoute
                ],
                tuple[int, Section, str | None, str | None],
            ],
            Awaitable[None],
        ],
    ) -> None:
        """Выполнить рендер отложенных разделов (одиночных и парных) с общими гарантиями."""

        async def _render_single_item(
            item: tuple[
                int, dict[str, Any], list[int], str, str, list[bytes], str, SectionRenderRoute
            ],
            *,
            prior_attempts_override: int | None = None,
            route_override: SectionRenderRoute | None = None,
            record_route: bool = True,
        ) -> tuple[int, Section, str | None, str | None]:
            (
                gidx,
                sec_data,
                sec_slides,
                sec_fragment,
                sec_slide_context,
                sec_related_images,
                _sec_fp,
                sec_route,
            ) = item
            prior_attempts = (
                checkpoints.get_indeterminate_attempts(stage="render", work_unit=f"section:{gidx}")
                if checkpoints is not None
                else 0
            )
            if prior_attempts_override is not None:
                prior_attempts = max(prior_attempts, prior_attempts_override)
            return await self._render_section_with_meta(
                global_index=gidx,
                section_data=sec_data,
                srt_content=srt_content,
                section_prompt_template=section_prompt_template,
                slide_indices=sec_slides,
                slide_bytes=effective_slide_bytes,
                slide_context=sec_slide_context,
                on_usage=on_usage,
                cue_range=cue_ranges[gidx] if cue_ranges else None,
                ordered_cues=ordered_cues,
                representation=representation,
                fragment=sec_fragment,
                related_images=sec_related_images,
                capture_model_from_usage=checkpoints is not None,
                validate_content=checkpoints is not None,
                prior_attempts=prior_attempts,
                checkpoints=checkpoints,
                route=route_override or sec_route,
                record_route=record_route,
            )

        item_by_gidx = {item[0]: item for item in pending_render_items}
        pair_prompt_template: str | None = None
        effective_pair_budget = self._paired_render_budget
        if self._paired_render:
            pair_prompt_file = self._resolve_prompt_filename(
                "section_pair_v1.md", "section_pair_compact_v1.md"
            )
            pair_prompt_template = self._read_prompt(pair_prompt_file)
            prompt_overhead = (
                estimate_input_tokens(
                    prompt=pair_prompt_template,
                    response_schema=PAIRED_RENDER_RESPONSE_SCHEMA,
                    response_schema_name="paired_section_render",
                ).total_tokens
                + 64
            )
            llm_max_tokens = int(getattr(self._gemini, "_max_tokens", 65536))
            effective_pair_budget = PairedRenderBudget(
                max_input_tokens=self._paired_render_budget.max_input_tokens,
                max_section_input_tokens=self._paired_render_budget.max_section_input_tokens,
                max_output_tokens=min(self._paired_render_budget.max_output_tokens, llm_max_tokens),
                max_total_tokens=self._paired_render_budget.max_total_tokens,
                prompt_overhead_tokens=prompt_overhead,
            )

        pair_candidates: list[PairedSectionCandidate] = []
        for item in pending_render_items:
            (
                gidx,
                sec_data,
                _sec_slides,
                sec_fragment,
                sec_slide_context,
                sec_related_images,
                _sec_fp,
                sec_route,
            ) = item
            tidx, sidx = index_map[gidx]
            sec_input_tokens = estimate_input_tokens(
                prompt=f"{sec_data['title']}\n{sec_fragment}\n{sec_slide_context}",
                images=sec_related_images if sec_related_images else None,
            ).total_tokens
            sec_speech_tokens = estimate_input_tokens(prompt=sec_fragment).text_tokens
            pair_candidates.append(
                PairedSectionCandidate(
                    global_index=gidx,
                    topic_index=tidx,
                    section_index=sidx,
                    input_tokens=sec_input_tokens,
                    speech_tokens=sec_speech_tokens,
                    route=sec_route,
                    has_legacy_images=bool(sec_related_images),
                )
            )

        planned_units = plan_paired_render_units(
            pair_candidates,
            enabled=self._paired_render,
            budget=effective_pair_budget,
        )
        max_attempts_budget = int(getattr(self._gemini, "_max_attempts_required", 3))
        _splittable_call_outcomes = frozenset(
            {"length_limit", "truncated_response", "recitation", "empty_content"}
        )

        def _build_section_from_item(
            item: tuple[
                int, dict[str, Any], list[int], str, str, list[bytes], str, SectionRenderRoute
            ],
            content: str,
        ) -> Section:
            _gidx, sec_data, sec_slides, *_rest = item
            return Section(
                title=str(sec_data["title"]),
                start=format_time(str(sec_data["start"])),
                end=format_time(str(sec_data["end"])),
                content=content,
                slide_indices=list(sec_slides),
            )

        def _repair_route_for_failed_lite(route: SectionRenderRoute) -> SectionRenderRoute:
            if not route.uses_lite or not route.repair_models:
                return route
            return SectionRenderRoute(
                route="flash_control",
                models=route.repair_models,
                effort=route.repair_effort,
                uses_lite=False,
                complexity=route.complexity,
                repair_models=(),
                repair_effort=route.repair_effort,
            )

        async def _render_pair_unit(unit: PairedRenderUnit) -> None:
            assert pair_prompt_template is not None
            cand_a, cand_b = unit.items
            item_a = item_by_gidx[cand_a.global_index]
            item_b = item_by_gidx[cand_b.global_index]
            gidx_a, sec_a, _, frag_a, ctx_a, _, _, route_a = item_a
            gidx_b, sec_b, _, frag_b, ctx_b, _, _, route_b = item_b
            id_a = f"sec_{gidx_a}"
            id_b = f"sec_{gidx_b}"
            input_a = PairedSectionInput(
                section_id=id_a,
                title=str(sec_a["title"]),
                start=str(sec_a["start"]),
                end=str(sec_a["end"]),
                fragment=frag_a,
                slide_context=ctx_a,
            )
            input_b = PairedSectionInput(
                section_id=id_b,
                title=str(sec_b["title"]),
                start=str(sec_b["start"]),
                end=str(sec_b["end"]),
                fragment=frag_b,
                slide_context=ctx_b,
            )
            pair_prompt = build_paired_render_prompt(
                pair_prompt_template,
                input_a,
                input_b,
                compact_transcript=self._compact_transcript,
            )
            prior_a = (
                checkpoints.get_indeterminate_attempts(
                    stage="render", work_unit=f"section:{gidx_a}"
                )
                if checkpoints is not None
                else 0
            )
            prior_b = (
                checkpoints.get_indeterminate_attempts(
                    stage="render", work_unit=f"section:{gidx_b}"
                )
                if checkpoints is not None
                else 0
            )
            pair_prior = max(prior_a, prior_b)

            captured_model: str | None = None

            async def _capture_pair_usage(payload: dict) -> None:
                nonlocal captured_model
                model_val = payload.get("model")
                if isinstance(model_val, str) and model_val.strip():
                    captured_model = model_val.strip()
                if on_usage is not None:
                    maybe = on_usage(payload)
                    if inspect.isawaitable(maybe):
                        await maybe

            effective_on_usage = _capture_pair_usage if checkpoints is not None else on_usage
            primary_models = list(route_a.models)
            primary_effort = route_a.effort

            split_after_call_error: int | None = None
            raw_response: str | None = None
            pair_attempts_used = pair_prior
            actual_model: str | None = None
            actual_effort: str | None = None

            with llm_operation(
                stage="render",
                work_unit=f"pair:{gidx_a}-{gidx_b}",
                transcript_representation=representation.version,
                representation_fingerprint=representation.fingerprint,
            ) as op:
                for sec_route in (route_a, route_b):
                    op.record_render_route(
                        route=sec_route.route,
                        model=primary_models[0] if primary_models else None,
                        effort=primary_effort,
                        complexity=sec_route.complexity.complexity,
                        complexity_signals=sec_route.complexity.signals,
                    )
                if pair_prior > 0:
                    op.attempts_used = pair_prior
                    if pair_prior >= max_attempts_budget:
                        op.reject("budget_exhausted")
                        raise LlmCallError(
                            f"Бюджет попыток для пары {id_a}/{id_b} исчерпан "
                            f"({pair_prior}/{max_attempts_budget})",
                            outcome="budget_exhausted",
                            attempts_used=pair_prior,
                            indeterminate=True,
                        )
                _terminal_pair_call_outcomes = frozenset(
                    {
                        "quota_blocked",
                        "rpd_zero_limit",
                        "auth_error",
                        "tpm_oversized",
                        "deadline_expired",
                        "all_models_blocked",
                        "unknown_probes_exhausted",
                        "budget_exhausted",
                        "cancelled",
                    }
                )
                try:
                    # Ограничиваем каждый вызов пары +1 попыткой, чтобы обрыв длины
                    # (finish_reason=length / truncated_response / recitation / empty_content)
                    # немедленно переводил пару в одиночные запросы до исчерпания retry-бюджета,
                    # не отменяя при этом повторы пары на транзиентных 503/429.
                    while True:
                        attempts_before = op.attempts_used
                        step_cap = attempts_before + 1
                        op.max_attempts = step_cap
                        try:
                            raw_response = await self._gemini.call(
                                prompt=pair_prompt,
                                models=primary_models,
                                response_schema=PAIRED_RENDER_RESPONSE_SCHEMA,
                                response_schema_name="paired_section_render",
                                on_usage=effective_on_usage,
                                effort=primary_effort,
                                retries=step_cap,
                            )
                            break
                        except LlmCallError as exc:
                            actual_attempts = max(op.attempts_used, exc.attempts_used)
                            op.attempts_used = actual_attempts
                            if (
                                exc.outcome in _splittable_call_outcomes
                                and actual_attempts < max_attempts_budget
                            ):
                                op.reject(exc.outcome or "pair_truncated")
                                split_after_call_error = max(actual_attempts, pair_prior + 1)
                                break
                            remaining_s = op.remaining_seconds()
                            can_retry_pair = (
                                exc.outcome not in _splittable_call_outcomes
                                and exc.outcome not in _terminal_pair_call_outcomes
                                and not exc.rpd_deferrable
                                and actual_attempts > attempts_before
                                and actual_attempts < max_attempts_budget
                                and (remaining_s is None or remaining_s > 0)
                            )
                            if can_retry_pair:
                                continue
                            if exc.indeterminate and checkpoints is not None:
                                delta = max(1, actual_attempts - pair_prior)
                                err_model = (
                                    captured_model
                                    or op.current_model
                                    or (primary_models[0] if primary_models else None)
                                )
                                for gidx_err in (gidx_a, gidx_b):
                                    with contextlib.suppress(Exception):
                                        await checkpoints.record_indeterminate_unit(
                                            stage="render",
                                            work_unit=f"section:{gidx_err}",
                                            reason=exc.outcome or "llm_indeterminate",
                                            attempts_delta=delta,
                                            model=err_model,
                                            effort=op.effort or primary_effort,
                                        )
                            raise
                finally:
                    op.max_attempts = max_attempts_budget

                if split_after_call_error is None:
                    assert raw_response is not None
                    pair_attempts_used = max(op.attempts_used, pair_prior + 1)
                    actual_model = (
                        captured_model
                        or op.current_model
                        or (primary_models[0] if primary_models else None)
                    )
                    actual_effort = op.effort or primary_effort
                    validation = validate_paired_render_response(
                        raw_response,
                        input_a,
                        input_b,
                        uses_lite=route_a.uses_lite,
                        validate_checkpoint_content=checkpoints is not None,
                    )
                    for sid in (id_a, id_b):
                        report = validation.quality_reports.get(sid)
                        if sid in validation.valid_contents:
                            if report is not None and report.signals:
                                op.record_render_quality_signal(
                                    model=actual_model,
                                    outcome="warning",
                                    quality_signals=report.signals,
                                )
                        elif sid in validation.failed_ids:
                            failed_signals = (
                                (report.hard_defects + report.signals)
                                if report is not None
                                else validation.section_errors.get(sid, ())
                            )
                            if not failed_signals and validation.pair_error:
                                failed_signals = (validation.pair_error,)
                            can_escalate_lite = (
                                route_a.uses_lite
                                and bool(route_a.repair_models)
                                and pair_attempts_used < max_attempts_budget
                            )
                            if failed_signals:
                                op.record_render_quality_signal(
                                    model=actual_model,
                                    outcome=(
                                        "escalated_to_flash" if can_escalate_lite else "rejected"
                                    ),
                                    quality_signals=failed_signals,
                                )
                    if (
                        validation.status == "both_invalid"
                        and not validation.failed_ids
                        and validation.pair_error
                    ):
                        can_escalate_lite = (
                            route_a.uses_lite
                            and bool(route_a.repair_models)
                            and pair_attempts_used < max_attempts_budget
                        )
                        op.record_render_quality_signal(
                            model=actual_model,
                            outcome=("escalated_to_flash" if can_escalate_lite else "rejected"),
                            quality_signals=(validation.pair_error,),
                        )
                    if validation.status == "both_valid":
                        op.accept()
                    elif validation.status == "partial_valid":
                        failed_id = validation.failed_ids[0]
                        failed_reasons = validation.section_errors.get(failed_id, ())
                        op.reject(
                            f"partial_defect:{failed_reasons[0]}"
                            if failed_reasons
                            else "partial_defect"
                        )
                    else:
                        op.reject(validation.pair_error or "pair_invalid")

            # Одноуровневый переход к одиночным запросам при обрыве пары на уровне вызова.
            if split_after_call_error is not None:
                for single_item in (item_a, item_b):
                    single_res = await _render_single_item(
                        single_item,
                        prior_attempts_override=split_after_call_error,
                        record_route=False,
                    )
                    await persist_section(single_item, single_res)
                return

            assert raw_response is not None
            if validation.status == "both_valid":
                await persist_section(
                    item_a,
                    (
                        gidx_a,
                        _build_section_from_item(item_a, validation.valid_contents[id_a]),
                        actual_model,
                        actual_effort,
                    ),
                )
                await persist_section(
                    item_b,
                    (
                        gidx_b,
                        _build_section_from_item(item_b, validation.valid_contents[id_b]),
                        actual_model,
                        actual_effort,
                    ),
                )
                return

            if validation.status == "partial_valid":
                # Немедленно фиксируем валидный раздел в чекпоинт и результат
                # до восстановления дефектного (гарантия не повторять его после рестарта).
                item_by_sid = {id_a: item_a, id_b: item_b}
                for valid_sid, valid_md in validation.valid_contents.items():
                    v_item = item_by_sid[valid_sid]
                    await persist_section(
                        v_item,
                        (
                            v_item[0],
                            _build_section_from_item(v_item, valid_md),
                            actual_model,
                            actual_effort,
                        ),
                    )
                failed_sid = validation.failed_ids[0]
                failed_item = item_by_sid[failed_sid]
                failed_prior = max(
                    prior_a if failed_sid == id_a else prior_b,
                    pair_attempts_used,
                )
                if failed_prior >= max_attempts_budget:
                    failed_reasons = validation.section_errors.get(failed_sid, ())
                    reason = failed_reasons[0] if failed_reasons else "pair_partial_defect"
                    raise LlmOutputError(
                        f"Раздел {failed_sid} из пары не прошёл проверку ({reason}), "
                        f"бюджет попыток исчерпан ({failed_prior}/{max_attempts_budget})",
                        reason=reason,
                    )
                recovery_route = _repair_route_for_failed_lite(failed_item[7])
                recovered = await _render_single_item(
                    failed_item,
                    prior_attempts_override=failed_prior,
                    route_override=recovery_route,
                    record_route=False,
                )
                await persist_section(failed_item, recovered)
                return

            # both_invalid: сомнительный текст не принимается, один переход к одиночным
            # запросам в остатке бюджета (без рекурсивного дробления).
            if pair_attempts_used >= max_attempts_budget:
                reason = validation.pair_error or "pair_invalid"
                raise LlmOutputError(
                    f"Пара разделов {id_a}/{id_b} отклонена ({reason}), "
                    f"бюджет попыток исчерпан ({pair_attempts_used}/{max_attempts_budget})",
                    reason=reason,
                )
            for single_item in (item_a, item_b):
                recovery_route = _repair_route_for_failed_lite(single_item[7])
                single_res = await _render_single_item(
                    single_item,
                    prior_attempts_override=pair_attempts_used,
                    route_override=recovery_route,
                    record_route=False,
                )
                await persist_section(single_item, single_res)

        async def _unit_worker(unit: PairedRenderUnit) -> None:
            if unit.is_pair:
                await _render_pair_unit(unit)
                return
            single_item = item_by_gidx[unit.items[0].global_index]
            single_res = await _render_single_item(single_item)
            await persist_section(single_item, single_res)

        if budget_task_id is not None:
            render_demands = [(list(unit.route.models), 1) for unit in planned_units]
            await self._reserve_required_budget(budget_task_id, render_demands)
        await run_bounded_stage(
            planned_units,
            _unit_worker,
            concurrency=self._concurrency_render,
        )

    async def render_planned_sections(
        self,
        *,
        topics_sections: Sequence[Sequence[dict[str, Any]]],
        srt_content: str,
        ordered_cues: Sequence[TranscriptBlock],
        representation: TranscriptRepresentationInfo,
        section_prompt_template: str,
        slide_indices_by_section: dict[int, list[int]] | None = None,
        slide_bytes_by_num: dict[int, bytes] | None = None,
        slide_context_by_section: dict[int, str] | None = None,
        cue_ranges: Sequence[tuple[int, int]] | None = None,
        pre_rendered: dict[int, Section] | None = None,
        on_section_rendered: Callable[[int, Section], Any] | None = None,
        on_usage: UsageCallback | None = None,
    ) -> dict[int, Section]:
        """Отрендерить заранее спланированные разделы (включая парный рендер, если он включён)."""
        rendered: dict[int, Section] = dict(pre_rendered or {})
        index_map: list[tuple[int, int]] = []
        pending_render_items: list[
            tuple[int, dict[str, Any], list[int], str, str, list[bytes], str, SectionRenderRoute]
        ] = []
        slide_bytes_lookup = slide_bytes_by_num or {}

        gidx = 0
        for tidx, topic_secs in enumerate(topics_sections):
            for sidx, sec_data in enumerate(topic_secs):
                index_map.append((tidx, sidx))
                if gidx not in rendered:
                    sec_start = str(sec_data["start"])
                    sec_end = str(sec_data["end"])
                    sec_cue_range = cue_ranges[gidx] if cue_ranges else None
                    if self._compact_transcript:
                        if sec_cue_range is not None:
                            sec_fragment = format_compact_render_transcript(
                                ordered_cues, cue_range=sec_cue_range
                            )
                        else:
                            sec_fragment = extract_compact_render_fragment(
                                ordered_cues, sec_start, sec_end
                            )
                    elif sec_cue_range is not None:
                        sec_fragment = extract_srt_cue_range(srt_content, *sec_cue_range)
                    else:
                        sec_fragment = extract_srt_fragment(srt_content, sec_start, sec_end)

                    sec_slides = list(
                        (slide_indices_by_section or {}).get(
                            gidx, [int(n) for n in sec_data.get("slide_indices", [])]
                        )
                    )
                    sec_related_images = [
                        slide_bytes_lookup[n] for n in sec_slides if n in slide_bytes_lookup
                    ]
                    sec_slide_context = (slide_context_by_section or {}).get(gidx, "")
                    sec_route = select_section_render_route(
                        profile=self._render_profile,
                        fragment=sec_fragment,
                        flash_models=self._render_models,
                        lite_models=self._render_lite_models,
                        flash_effort=self._effort_render,
                        lite_effort=self._effort_render_lite,
                        title=str(sec_data["title"]),
                        slide_context=sec_slide_context,
                    )
                    pending_render_items.append(
                        (
                            gidx,
                            sec_data,
                            sec_slides,
                            sec_fragment,
                            sec_slide_context,
                            sec_related_images,
                            "",
                            sec_route,
                        )
                    )
                gidx += 1

        async def _persist_direct(
            _item: tuple[
                int, dict[str, Any], list[int], str, str, list[bytes], str, SectionRenderRoute
            ],
            result: tuple[int, Section, str | None, str | None],
        ) -> None:
            idx, section, _m, _e = result
            if idx in rendered:
                return
            rendered[idx] = section
            if on_section_rendered is not None:
                maybe = on_section_rendered(idx, section)
                if inspect.isawaitable(maybe):
                    await maybe

        if pending_render_items:
            await self._execute_render_units(
                pending_render_items=pending_render_items,
                index_map=index_map,
                srt_content=srt_content,
                ordered_cues=ordered_cues,
                representation=representation,
                section_prompt_template=section_prompt_template,
                effective_slide_bytes=[],
                cue_ranges=cue_ranges,
                on_usage=on_usage,
                checkpoints=None,
                budget_task_id=None,
                persist_section=_persist_direct,
            )

        return rendered
