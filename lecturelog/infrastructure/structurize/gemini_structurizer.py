from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lecturelog.domain.exceptions import LlmOutputError
from lecturelog.domain.models import Section, Topic
from lecturelog.domain.ports import ProgressCallback, Structurizer, UsageCallback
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
from lecturelog.infrastructure.llm.telemetry import llm_operation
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

logger = logging.getLogger(__name__)


def _repair_section_timeline(topics_sections: list[list[dict[str, Any]]], srt_content: str) -> None:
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

        repaired = next(
            (
                candidate
                for candidate in (
                    *(parse_srt_time(str(item["start"])) for item in flat[index + 1 :]),
                    transcript_end,
                )
                if candidate > start
            ),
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
    раздела — у обоих задан раздел), плюс соседние по номеру страницы (±1):
    слайд с искажённым ASR термином часто не привязывается сам, но лектор
    обычно показывает его рядом с привязанным. Раздел без привязанных слайдов
    получает пустой справочник.
    """
    bound: dict[int, set[int]] = {}
    for assignment in assignments:
        if assignment.global_section_id is None:
            continue
        pages = bound.setdefault(assignment.global_section_id, set())
        for num in (assignment.slide_num - 1, assignment.slide_num, assignment.slide_num + 1):
            if num in catalog:
                pages.add(num)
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
    ) -> None:
        self._gemini = gemini_client
        self._split_models = split_models
        self._subsplit_models = subsplit_models
        self._render_models = render_models
        self._concurrency_subsplit = concurrency_subsplit
        self._concurrency_render = concurrency_render
        self._prompts_dir = Path(prompts_dir)
        self._effort_split = effort_split
        self._effort_subsplit = effort_subsplit
        self._effort_render = effort_render
        self._effort_slide_match = effort_slide_match
        self._document_alignment_mode = document_alignment_mode
        self._compact_transcript = compact_transcript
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
        )

    def _read_prompt(self, filename: str) -> str:
        return (self._prompts_dir / filename).read_text(encoding="utf-8")

    def _resolve_prompt_filename(self, raw_filename: str, compact_filename: str) -> str:
        if self._compact_transcript and (self._prompts_dir / compact_filename).is_file():
            return compact_filename
        return raw_filename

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
        start = str(topic_data["start"])
        end = str(topic_data["end"])
        if self._compact_transcript and ordered_cues is not None:
            fragment = extract_compact_planning_fragment(ordered_cues, start, end)
        else:
            fragment = extract_srt_fragment(srt_content, start, end)

        with llm_operation(
            stage="subsplit",
            work_unit=f"topic:{topic_index}",
            transcript_representation=representation.version if representation else None,
            representation_fingerprint=(representation.fingerprint if representation else None),
        ) as op:
            raw = await self._gemini.call(
                prompt=f"{split_prompt_template}\n{fragment}",
                models=self._subsplit_models,
                on_usage=on_usage,
                effort=self._effort_subsplit,
            )
            try:
                sections = _parse_json(raw)
                if not isinstance(sections, list) or not sections:
                    op.reject("schema_error")
                    raise ValueError("Ответ subsplit должен быть непустым JSON-массивом")
                op.accept()
            except (json.JSONDecodeError, ValueError, TypeError, KeyError) as error:
                # Fallback в одну секцию только при невалидном JSON/схеме ответа модели;
                # транспортные/квотные/auth ошибки LLM пробрасываются и останавливают стадию.
                logger.warning(
                    "subsplit темы #%d вернул невалидный ответ (%s), fallback в одну секцию",
                    topic_index,
                    error,
                )
                return (
                    topic_index,
                    [{"title": topic_data["title"], "start": start, "end": end}],
                )
        return (topic_index, sections)

    async def _match_slides_for_topic(
        self,
        topic_index: int,
        sections_data: list[dict[str, Any]],
        slide_bytes: list[bytes],
        slide_indices: list[int],
        on_usage: UsageCallback | None = None,
    ) -> tuple[int, dict[int, list[int]]]:
        """Точный slide match для подтем одной темы."""
        if not slide_indices or not slide_bytes:
            return (topic_index, {})

        topic_slide_bytes = [
            slide_bytes[idx - 1] for idx in slide_indices if 1 <= idx <= len(slide_bytes)
        ]
        if not topic_slide_bytes:
            return (topic_index, {})

        prompt = self._read_prompt("slide_match_v1.md")
        prompt = f"{prompt}\n\nПодразделы темы:\n{json.dumps(sections_data, ensure_ascii=False)}"

        section_count = len(sections_data)
        slide_numbers_sorted = sorted(slide_indices)

        with llm_operation(
            stage="slide_match_sections", work_unit=f"topic:{topic_index}", optional=True
        ) as op:
            raw = await self._gemini.call(
                prompt=prompt,
                models=self._slide_match_legacy_pass2_models,
                images=topic_slide_bytes,
                on_usage=on_usage,
                effort=self._effort_subsplit,
            )
            try:
                parsed = _parse_json(raw)
                if not isinstance(parsed, dict):
                    op.reject("schema_error")
                    return (topic_index, {})
                op.accept()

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
                return (topic_index, mapping)
            except (json.JSONDecodeError, ValueError, TypeError, KeyError) as error:
                logger.warning(
                    "slide match темы #%d вернул невалидный ответ (%s), слайды не привязаны",
                    topic_index,
                    error,
                )
                return (topic_index, {})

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
        title = str(section_data["title"])
        start = str(section_data["start"])
        end = str(section_data["end"])

        if self._compact_transcript and ordered_cues is not None:
            if cue_range is not None:
                fragment = format_compact_render_transcript(ordered_cues, cue_range=cue_range)
            else:
                fragment = extract_compact_render_fragment(ordered_cues, start, end)
        elif cue_range is not None:
            fragment = extract_srt_cue_range(srt_content, *cue_range)
        else:
            fragment = extract_srt_fragment(srt_content, start, end)
        prompt = section_prompt_template.format(title=title, start=start, end=end)
        prompt = f"{prompt}\n{fragment}"
        # Справочник идёт после фрагмента речи: шаблон кончается заголовком транскрипта,
        # и блок между ним и репликами модель прочла бы как речь лектора.
        if slide_context:
            prompt = f"{prompt}\n{slide_context}"

        related_images = [
            slide_bytes[idx - 1] for idx in slide_indices if 1 <= idx <= len(slide_bytes)
        ]

        with llm_operation(
            stage="render",
            work_unit=f"section:{global_index}",
            transcript_representation=representation.version if representation else None,
            representation_fingerprint=representation.fingerprint if representation else None,
        ) as op:
            content = await self._gemini.call(
                prompt=prompt,
                models=self._render_models,
                images=related_images if related_images else None,
                on_usage=on_usage,
                effort=self._effort_render,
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
                content=content.strip(),
                slide_indices=slide_indices,
            ),
        )

    async def structurize(
        self,
        srt_path: Path,
        output_dir: Path,
        slide_assets: list[SlideAsset] | None = None,
        context: StructurizeContext | None = None,
        on_progress: ProgressCallback | None = None,
        on_usage: UsageCallback | None = None,
        slide_images: list[Path] | None = None,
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
        split_topics_prompt_file = self._resolve_prompt_filename(
            "split_topics_v1.md", "split_topics_compact_v1.md"
        )
        subsplit_prompt_file = self._resolve_prompt_filename("split_v1.md", "split_compact_v1.md")
        render_prompt_file = self._resolve_prompt_filename("section_v1.md", "section_compact_v1.md")
        representation = build_transcript_representation_info(
            compact_enabled=self._compact_transcript,
            prompt_versions={
                "split_topics": split_topics_prompt_file,
                "subsplit": subsplit_prompt_file,
                "render": render_prompt_file,
            },
            srt_content=srt_content,
            cue_count=len(ordered_cues),
        )
        slide_bytes = [asset.path.read_bytes() for asset in slide_assets]

        # ── Этап 1: Topic split (0% → 10%) ─────────────────────────
        await _emit_progress(on_progress, 2)
        split_topics_input = (
            format_compact_planning_transcript(ordered_cues)
            if self._compact_transcript
            else srt_content
        )
        split_topics_prompt = f"{self._read_prompt(split_topics_prompt_file)}\n{split_topics_input}"
        with llm_operation(
            stage="split_topics",
            work_unit="lecture",
            transcript_representation=representation.version,
            representation_fingerprint=representation.fingerprint,
        ) as op:
            split_raw = await self._gemini.call(
                prompt=split_topics_prompt,
                models=self._split_models,
                on_usage=on_usage,
                effort=self._effort_split,
            )
            topics_data = _parse_json(split_raw)
            if not isinstance(topics_data, list):
                op.reject("schema_error")
                raise LlmOutputError(
                    "Ответ split_topics должен быть JSON-массивом",
                    reason="schema_error",
                )
            op.accept()
        # Конец темы нужен уже для нарезки фрагмента под subsplit.
        _repair_section_timeline([topics_data], srt_content)
        await _emit_progress(on_progress, 10)

        # ── Этап 2: Subsplit (10% → 30%) ───────────────────────────
        split_section_prompt = self._read_prompt(subsplit_prompt_file)
        subsplit_items = list(enumerate(topics_data))
        subsplit_done = 0

        async def _subsplit_worker(
            item: tuple[int, dict[str, Any]],
        ) -> tuple[int, list[dict[str, Any]]]:
            topic_idx, topic = item
            return await self._split_topic_into_sections(
                topic_index=topic_idx,
                topic_data=topic,
                srt_content=srt_content,
                split_prompt_template=split_section_prompt,
                on_usage=on_usage,
                ordered_cues=ordered_cues,
                representation=representation,
            )

        async def _on_subsplit_done(
            _item: tuple[int, dict[str, Any]],
            _res: tuple[int, list[dict[str, Any]]],
        ) -> None:
            nonlocal subsplit_done
            subsplit_done += 1
            await _emit_progress(
                on_progress, 10 + int((subsplit_done / max(len(subsplit_items), 1)) * 20)
            )

        subsplit_results = await run_bounded_stage(
            subsplit_items,
            _subsplit_worker,
            concurrency=self._concurrency_subsplit,
            on_item_done=_on_subsplit_done,
        )
        subsplit_results.sort(key=lambda x: x[0])

        topics_sections: list[list[dict[str, Any]]] = [sections for _, sections in subsplit_results]
        _repair_section_timeline(topics_sections, srt_content)
        cue_ranges = snap_sections_to_cues(topics_sections, srt_content)

        v2_assignments: tuple[SlideAssignment, ...] = ()
        v2_catalog: dict[int, SlideCatalogEntry] = {}
        if slide_assets and self._document_alignment_mode in {"shadow", "v2"}:
            try:
                alignment = await self._document_alignment.align(
                    assets=slide_assets,
                    section_layout=topics_sections,
                    srt_content=srt_content,
                    on_usage=on_usage,
                )
                v2_assignments = alignment.assignments
                v2_catalog = alignment.catalog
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
            # 3a. Грубый match: темы → слайды (1 вызов)
            rough_prompt = self._read_prompt("slide_match_topics_v1.md")
            topics_json = json.dumps(topics_data, ensure_ascii=False)
            rough_prompt = f"{rough_prompt}\n\nТемы лекции:\n{topics_json}"
            with llm_operation(stage="slide_match_topics", work_unit="lecture") as op:
                rough_raw = await self._gemini.call(
                    prompt=rough_prompt,
                    models=self._slide_match_legacy_pass1_models,
                    images=slide_bytes,
                    on_usage=on_usage,
                    effort=self._effort_subsplit,
                )
                rough_mapping = _parse_json(rough_raw)
                if not isinstance(rough_mapping, dict):
                    op.reject("schema_error")
                    rough_mapping = {}
                else:
                    op.accept()

            topic_slides: list[list[int]] = []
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

            await _emit_progress(on_progress, 40)

            # 3b. Точный match: подтемы → слайды (N вызовов)
            fine_indices = list(range(len(topics_data)))
            fine_done = 0

            async def _fine_worker(topic_idx: int) -> tuple[int, dict[int, list[int]]]:
                return await self._match_slides_for_topic(
                    topic_index=topic_idx,
                    sections_data=topics_sections[topic_idx],
                    slide_bytes=slide_bytes,
                    slide_indices=topic_slides[topic_idx],
                    on_usage=on_usage,
                )

            async def _on_fine_done(
                _topic_idx: int, result: tuple[int, dict[int, list[int]]]
            ) -> None:
                nonlocal fine_done
                idx, mapping = result
                topic_slide_mapping[idx] = mapping
                fine_done += 1
                fine_pct = 40 + int((fine_done / max(len(fine_indices), 1)) * 10)
                await _emit_progress(on_progress, fine_pct)

            await run_bounded_stage(
                fine_indices,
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
        render_done = 0

        async def _render_worker(
            spec: tuple[int, dict[str, Any], list[int]],
        ) -> tuple[int, Section]:
            gidx, sec_data, sec_slides = spec
            return await self._render_section(
                global_index=gidx,
                section_data=sec_data,
                srt_content=srt_content,
                section_prompt_template=section_prompt_template,
                slide_indices=sec_slides,
                slide_bytes=slide_bytes if self._document_alignment_mode != "v2" else [],
                slide_context=_slide_context_block(
                    [v2_catalog[num] for num in section_spelling_slides.get(gidx, ())]
                ),
                on_usage=on_usage,
                cue_range=cue_ranges[gidx] if cue_ranges else None,
                ordered_cues=ordered_cues,
                representation=representation,
            )

        async def _on_render_done(
            _spec: tuple[int, dict[str, Any], list[int]],
            result: tuple[int, Section],
        ) -> None:
            nonlocal render_done
            gidx, section = result
            rendered[gidx] = section
            render_done += 1
            await _emit_progress(on_progress, 50 + int((render_done / max(total_renders, 1)) * 50))

        await run_bounded_stage(
            render_specs,
            _render_worker,
            concurrency=self._concurrency_render,
            on_item_done=_on_render_done,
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
