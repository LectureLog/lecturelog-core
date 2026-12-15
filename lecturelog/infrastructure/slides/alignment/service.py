from __future__ import annotations

import hashlib
import inspect
import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from lecturelog.domain.checkpoints import (
    DEFAULT_QUALITY_POLICY_VERSION,
    compute_slide_catalog_batch_fingerprint,
    compute_slide_semantic_recheck_fingerprint,
    compute_slide_semantic_verify_fingerprint,
    sha256_text,
)
from lecturelog.domain.exceptions import TaskOwnershipLost
from lecturelog.domain.slides import (
    SectionRef,
    SlideAsset,
    SlideAssignment,
    SlideCandidate,
    SlideCatalogEntry,
    TranscriptBlock,
)
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.telemetry import (
    llm_operation,
    record_checkpoint_hit,
    record_skipped_operation,
    skip_reason_for,
)
from lecturelog.infrastructure.llm.token_estimator import (
    estimate_input_tokens,
    split_work_items_once,
)
from lecturelog.infrastructure.slides.alignment.catalog import (
    catalog_batches,
    detect_boilerplate_lines,
    detect_exact_duplicates,
    detect_progressive_builds,
    native_text_fallback,
    parse_catalog_response,
)
from lecturelog.infrastructure.slides.alignment.grounding import (
    evidence_matches_entry,
    evidence_specificity,
)
from lecturelog.infrastructure.slides.alignment.retrieval import generate_candidates
from lecturelog.infrastructure.slides.alignment.schemas import (
    CatalogBatchResponse,
    SemanticMatchResponse,
    strict_json_schema,
)
from lecturelog.infrastructure.slides.alignment.semantic import (
    parse_semantic_match,
    validate_semantic_response,
)
from lecturelog.infrastructure.slides.alignment.sequence import (
    AlignmentWeights,
    align_sequence,
    candidate_score,
)
from lecturelog.infrastructure.srt import parse_srt_blocks, parse_srt_time

if TYPE_CHECKING:
    from lecturelog.application.checkpoints import TaskCheckpointSession

logger = logging.getLogger(__name__)
_NON_MATCHABLE_ROLES = {"blank"}

# Порядок значений semantic_tier (см. SemanticMatchResponse в schemas.py) от
# слабого к сильному. Задан одним кортежем, чтобы сравнение силы вердикта
# судьи не расползлось по коду в виде строковых литералов.
_SEMANTIC_TIER_STRENGTH: tuple[str, ...] = ("none", "weak", "strong", "explicit")


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _filter_by_window(
    sections: tuple[SectionRef, ...],
    blocks: list[TranscriptBlock],
    window: tuple[float, float] | None,
) -> tuple[tuple[SectionRef, ...], list[TranscriptBlock]]:
    """Ограничить разделы и реплики установленным окном слайда (ADR-0001)."""
    if window is None:
        return sections, blocks
    win_start_s, win_end_s = float(window[0]), float(window[1])
    if win_end_s <= win_start_s:
        win_sections = tuple(sec for sec in sections if sec.start_s <= win_start_s <= sec.end_s)
        win_blocks = [blk for blk in blocks if blk.start_s <= win_start_s <= blk.end_s]
    else:
        win_sections = tuple(
            sec for sec in sections if sec.end_s > win_start_s and sec.start_s < win_end_s
        )
        win_blocks = [blk for blk in blocks if blk.end_s > win_start_s and blk.start_s < win_end_s]
    return win_sections, win_blocks


def _tier_at_least(tier: str, threshold: str) -> bool:
    """Вердикт судьи не слабее порога — сравнение по позиции, а не литералом.

    Судья может не просто подтвердить strong-вердикт, а повысить его до
    explicit: такой результат сильнее порога и должен подтверждать раздел,
    а не отбрасываться в пользу лексической догадки.
    """
    return _SEMANTIC_TIER_STRENGTH.index(tier) >= _SEMANTIC_TIER_STRENGTH.index(threshold)


def _field_has_content(value: object) -> bool:
    """Поле записи описывает страницу: непробельная строка или непустой кортеж строк."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, tuple):
        return any(_field_has_content(item) for item in value)
    return bool(value)


def normalize_empty_entry(entry: SlideCatalogEntry) -> SlideCatalogEntry:
    """Пустую запись модели считаем утверждением «на странице ничего нет».

    Роль blank уводит слайд в приложение сразу, вместо того чтобы держать его
    в content и безрезультатно искать доказательства по пустому payload.

    Пустой `visible_text` сам по себе страницу не обнуляет: у страницы с одной
    фотографией или схемой текста закономерно нет, а её содержание модель
    описывает в `source_concepts`, `transcript_language_terms`, `formulas` и
    `visual_summary` — по ним retrieval и grounding работают ровно так же.
    Поэтому blank ставится только когда пусты все содержательные поля.
    """
    # Перечень содержательных полей задан здесь одним явным списком: при
    # добавлении поля в SlideCatalogEntry видно, где его нужно учесть.
    content_fields: tuple[object, ...] = (
        entry.title,
        entry.visible_text,
        entry.source_concepts,
        entry.transcript_language_terms,
        entry.visual_summary,
        entry.formulas,
        entry.proper_nouns,
    )
    if any(_field_has_content(value) for value in content_fields):
        return entry
    return replace(entry, role="blank")


@dataclass(frozen=True)
class AlignmentTuning:
    candidate_limit: int = 5
    neighbor_radius: int = 1
    deck_min_supported_ratio: float = 0.08
    deck_min_supported_slides: int = 1
    weights: AlignmentWeights = AlignmentWeights()


@dataclass(frozen=True)
class AlignmentResult:
    """Назначения плюс каталог: рендеру он нужен как справочник написаний.

    ASR искажает имена собственные («Мониак» вместо ENIAC), а на слайде они
    записаны верно — без каталога рендер такое исправить не может.
    """

    assignments: tuple[SlideAssignment, ...]
    catalog: dict[int, SlideCatalogEntry]


_skip_reason_for = skip_reason_for


class DocumentAlignmentService:
    """Evidence-grounded document alignment with fail-closed LLM enrichment."""

    def __init__(
        self,
        *,
        llm: LlmClient | None = None,
        models: list[str] | None = None,
        catalog_models: list[str] | None = None,
        verify_models: list[str] | None = None,
        effort: str | None = None,
        prompts_dir: Path | None = None,
        tuning: AlignmentTuning = AlignmentTuning(),
        quality_policy_version: str = DEFAULT_QUALITY_POLICY_VERSION,
    ) -> None:
        self._llm = llm
        self._models = list(models) if models else []
        self._catalog_models = (
            list(catalog_models) if catalog_models is not None else list(self._models)
        )
        self._verify_models = (
            list(verify_models) if verify_models is not None else list(self._models)
        )
        self._effort = effort
        self._prompts_dir = prompts_dir
        self._tuning = tuning
        self._quality_policy_version = quality_policy_version

    async def align(
        self,
        *,
        assets: list[SlideAsset],
        section_layout: list[list[dict[str, object]]],
        srt_content: str,
        on_usage=None,
        checkpoints: TaskCheckpointSession | None = None,
        plan_id: str = "",
        slide_windows: dict[int, tuple[float, float]] | None = None,
    ) -> AlignmentResult:
        blocks = parse_srt_blocks(srt_content)
        sections = self._section_refs(section_layout, blocks)
        srt_sha256 = sha256_text(srt_content)
        section_layout_sha256 = _canonical_sha256(section_layout)
        catalog_llm_state: dict[str, object] = {"unavailable": False, "reason": None}
        entries, verified_catalog_slides = await self._catalog(
            assets,
            on_usage,
            llm_state=catalog_llm_state,
            checkpoints=checkpoints,
        )
        candidates: dict[int, tuple[SlideCandidate, ...]] = {}
        same_route = bool(self._verify_models) and set(self._verify_models).issubset(
            set(self._catalog_models)
        )
        verify_llm_state: dict[str, object] = {
            "unavailable": bool(catalog_llm_state["unavailable"] and same_route),
            "reason": catalog_llm_state["reason"] if same_route else None,
        }
        for asset in assets:
            entry = entries.get(asset.slide_num)
            if entry is None or entry.role in _NON_MATCHABLE_ROLES:
                candidates[asset.slide_num] = ()
                continue
            slide_window = slide_windows.get(asset.slide_num) if slide_windows is not None else None
            win_sections, win_blocks = _filter_by_window(sections, blocks, slide_window)
            retrieved = generate_candidates(
                entry,
                win_sections,
                win_blocks,
                limit=self._tuning.candidate_limit,
                neighbor_radius=self._tuning.neighbor_radius,
                weights=self._tuning.weights,
            )
            candidates[asset.slide_num] = await self._verify(
                entry,
                retrieved,
                win_blocks,
                win_sections,
                on_usage,
                catalog_verified=asset.slide_num in verified_catalog_slides,
                llm_state=verify_llm_state,
                checkpoints=checkpoints,
                plan_id=plan_id,
                srt_sha256=srt_sha256,
                section_layout_sha256=section_layout_sha256,
                slide_window=slide_window,
            )

        relations = (
            *detect_exact_duplicates(assets),
            *detect_progressive_builds(assets),
        )
        assignments = align_sequence(
            [asset.slide_num for asset in assets],
            candidates,
            tuple(relations),
            self._tuning.weights,
        )
        assignments = self._decorate_roles(assignments, entries)
        assignments = self._downgrade_evidence_collisions(assignments, relations)
        supported = sum(item.match_status == "discussed" for item in assignments)
        content_count = sum(entry.role not in _NON_MATCHABLE_ROLES for entry in entries.values())
        required = max(
            self._tuning.deck_min_supported_slides,
            int(content_count * self._tuning.deck_min_supported_ratio + 0.999),
        )
        if content_count and supported < required:
            # Колода признана посторонней: её написания не должны попадать в
            # справочник рендера, иначе чужие имена собственные подставляются
            # в конспект как исправление опечатки ASR.
            return AlignmentResult(
                tuple(
                    item
                    if item.match_status == "duplicate"
                    else SlideAssignment(
                        item.slide_num,
                        "deck_mismatch",
                        None,
                        (),
                        None,
                        "unresolved",
                        item.score,
                        "deck_guard_insufficient_grounded_coverage",
                        status_reason="deck_mismatch",
                    )
                    for item in assignments
                ),
                {},
            )
        return AlignmentResult(assignments, entries)

    async def _catalog(
        self,
        assets: list[SlideAsset],
        on_usage,
        *,
        llm_state: dict[str, object] | None = None,
        checkpoints: TaskCheckpointSession | None = None,
    ) -> tuple[dict[int, SlideCatalogEntry], set[int]]:
        result: dict[int, SlideCatalogEntry] = {}
        verified: set[int] = set()
        # Колонтитулы колоды одинаковы на всех страницах и не различают слайды.
        boilerplate = detect_boilerplate_lines(assets)
        llm_unavailable = bool(llm_state.get("unavailable")) if llm_state else False
        unavailable_reason = str(llm_state.get("reason") or "") if llm_state else ""
        catalog_prompt_file = "document_slide_catalog_v3.md"
        for batch in catalog_batches(assets):
            parsed: list[SlideCatalogEntry | None] | None = None
            expected = [asset.slide_num for asset in batch]
            work_unit = "slides:" + ",".join(str(n) for n in expected)
            can_use_llm = (
                self._llm is not None
                and bool(self._catalog_models)
                and all(_is_supported_image(asset.path) for asset in batch)
            )
            if can_use_llm:
                assert self._llm is not None
                base_prompt = self._prompt(catalog_prompt_file)
                base_prompt_sha256 = sha256_text(base_prompt)
                schema = strict_json_schema(CatalogBatchResponse)
                images = [asset.path.read_bytes() for asset in batch]
                images_sha256 = [hashlib.sha256(img).hexdigest() for img in images]
                getter = getattr(self._llm, "effective_tpm_for", None)
                max_tpm = getter(self._catalog_models) if callable(getter) else None
                try:
                    if isinstance(max_tpm, int) and max_tpm > 0:

                        def _estimate_subbatch(
                            idxs,
                            _imgs=images,
                            _b=batch,
                            _bp=base_prompt,
                            _sch=schema,
                        ) -> int:
                            return estimate_input_tokens(
                                prompt=(
                                    _bp
                                    + "\nslide_num в порядке изображений: "
                                    + json.dumps([_b[i].slide_num for i in idxs])
                                ),
                                images=[_imgs[i] for i in idxs],
                                response_json=True,
                                response_schema=_sch,
                                response_schema_name="slide_catalog",
                            ).total_tokens

                        sub_groups = split_work_items_once(
                            list(range(len(batch))),
                            estimate_tokens=_estimate_subbatch,
                            max_tokens=max_tpm,
                            work_name=f"slide_catalog:{work_unit}",
                        )
                    else:
                        sub_groups = [list(range(len(batch)))]
                except TaskOwnershipLost:
                    raise
                except Exception as error:  # noqa: BLE001 — native fallback for oversized batch
                    reason = _skip_reason_for(error)
                    logger.warning(
                        "LLM slide catalog batch exceeds TPM window (%s), native fallback: %s",
                        reason,
                        error,
                    )
                    record_skipped_operation(
                        stage="slide_catalog",
                        work_unit=work_unit,
                        reason=reason,
                    )
                    sub_groups = []

                parsed_by_num: dict[int, SlideCatalogEntry] = {}
                for sub_idx, idxs in enumerate(sub_groups):
                    sub_expected = [batch[i].slide_num for i in idxs]
                    sub_work_unit = (
                        work_unit if len(sub_groups) == 1 else f"{work_unit}:part{sub_idx + 1}"
                    )
                    sub_pages = [
                        {
                            "slide_num": batch[i].slide_num,
                            "image_sha256": images_sha256[i],
                            "extracted_text_sha256": sha256_text(batch[i].extracted_text or ""),
                            "native_text_quality": batch[i].native_text_quality or "none",
                        }
                        for i in idxs
                    ]
                    batch_fp = (
                        compute_slide_catalog_batch_fingerprint(
                            work_unit=sub_work_unit,
                            pages=sub_pages,
                            prompt_file=catalog_prompt_file,
                            prompt_sha256=base_prompt_sha256,
                            effort=self._effort,
                            models=self._catalog_models,
                            quality_policy_version=self._quality_policy_version,
                        )
                        if checkpoints is not None
                        else ""
                    )
                    if checkpoints is not None:
                        loaded_batch = await checkpoints.load_slide_catalog_batch(
                            work_unit=sub_work_unit,
                            expected_slide_nums=sub_expected,
                            fingerprint=batch_fp,
                            allowed_models=self._catalog_models,
                        )
                        if loaded_batch is not None:
                            for entry in loaded_batch.entries:
                                parsed_by_num[entry.slide_num] = entry
                            verified.update(entry.slide_num for entry in loaded_batch.entries)
                            record_checkpoint_hit(
                                stage="slide_catalog",
                                work_unit=sub_work_unit,
                                model=loaded_batch.ref.model,
                                effort=loaded_batch.ref.effort,
                            )
                            continue

                    if llm_unavailable:
                        record_skipped_operation(
                            stage="slide_catalog",
                            work_unit=sub_work_unit,
                            reason=unavailable_reason or "llm_unavailable",
                        )
                        continue

                    prompt = (
                        base_prompt
                        + "\nslide_num в порядке изображений: "
                        + json.dumps(sub_expected)
                    )
                    sub_images = [images[i] for i in idxs]
                    captured_model: str | None = None

                    async def _capture_catalog_usage(payload: dict) -> None:
                        nonlocal captured_model
                        model_val = payload.get("model")
                        if isinstance(model_val, str) and model_val.strip():
                            captured_model = model_val.strip()
                        if on_usage is not None:
                            maybe = on_usage(payload)
                            if inspect.isawaitable(maybe):
                                await maybe

                    sub_parsed_ok: list[SlideCatalogEntry] | None = None
                    actual_model: str | None = None
                    actual_effort: str | None = None
                    # Один повтор с текстом ошибки только при невалидном JSON/схеме полученного
                    # ответа и наличии остатка бюджета; транспортный/квотный отказ LLM не
                    # запускает schema_repair и переводит оставшиеся батчи на native fallback.
                    with llm_operation(
                        stage="slide_catalog", work_unit=sub_work_unit, optional=True
                    ) as op:
                        while True:
                            try:
                                raw = await self._llm.call(
                                    prompt=prompt,
                                    models=self._catalog_models,
                                    images=sub_images,
                                    response_json=True,
                                    response_schema=schema,
                                    response_schema_name="slide_catalog",
                                    effort=self._effort,
                                    temperature=0,
                                    on_usage=(
                                        _capture_catalog_usage
                                        if checkpoints is not None
                                        else on_usage
                                    ),
                                )
                            except TaskOwnershipLost:
                                raise
                            except Exception as error:  # noqa: BLE001 — native fallback for optional stage
                                unavailable_reason = _skip_reason_for(error)
                                logger.warning(
                                    "LLM slide catalog unavailable (%s), skipping remaining "
                                    "batches (native fallback): %s",
                                    unavailable_reason,
                                    error,
                                )
                                llm_unavailable = True
                                if llm_state is not None:
                                    llm_state["unavailable"] = True
                                    llm_state["reason"] = unavailable_reason
                                break
                            try:
                                sub_parsed = parse_catalog_response(raw, sub_expected)
                                for entry in sub_parsed:
                                    parsed_by_num[entry.slide_num] = entry
                                verified.update(entry.slide_num for entry in sub_parsed)
                                sub_parsed_ok = sub_parsed
                                actual_model = (
                                    captured_model
                                    or op.current_model
                                    or (self._catalog_models[0] if self._catalog_models else None)
                                )
                                actual_effort = op.effort or self._effort
                                op.accept()
                                break
                            except (json.JSONDecodeError, ValueError, KeyError, TypeError) as error:
                                reason = (
                                    "invalid_json"
                                    if isinstance(error, json.JSONDecodeError)
                                    else "schema_error"
                                )
                                op.reject(reason)
                                if op.can_repair_schema():
                                    op.consume_schema_repair()
                                    logger.warning(
                                        "LLM slide catalog schema failed, repairing: %s", error
                                    )
                                    op.set_next_route_change_reason("schema_repair")
                                    prompt += (
                                        "\nПредыдущий ответ отклонён валидацией со следующей "
                                        "ошибкой. Верни строго корректный JSON по схеме, не "
                                        f"повторяя ошибку:\n{error}"
                                    )
                                    continue
                                logger.warning(
                                    "LLM slide catalog schema failed, native fallback: %s", error
                                )
                                break
                    if checkpoints is not None and sub_parsed_ok is not None:
                        try:
                            await checkpoints.save_slide_catalog_batch(
                                work_unit=sub_work_unit,
                                fingerprint=batch_fp,
                                entries=sub_parsed_ok,
                                model=actual_model,
                                effort=actual_effort,
                                quality_policy_version=self._quality_policy_version,
                            )
                        except TaskOwnershipLost:
                            raise
                        except Exception as save_err:  # noqa: BLE001
                            logger.warning(
                                "Failed to save slide catalog checkpoint %s: %s",
                                sub_work_unit,
                                save_err,
                            )
                if parsed_by_num:
                    parsed = [parsed_by_num.get(asset.slide_num) for asset in batch]
            for asset, entry in zip(batch, parsed or [None] * len(batch), strict=True):
                fallback = native_text_fallback(asset, boilerplate=boilerplate)
                selected = entry or fallback.entry
                if selected is not None:
                    result[asset.slide_num] = normalize_empty_entry(selected)
        return result, verified

    async def _verify(
        self,
        entry: SlideCatalogEntry,
        candidates: tuple[SlideCandidate, ...],
        blocks: list[TranscriptBlock],
        sections: tuple[SectionRef, ...],
        on_usage,
        *,
        catalog_verified: bool,
        llm_state: dict[str, object] | None = None,
        checkpoints: TaskCheckpointSession | None = None,
        plan_id: str = "",
        srt_sha256: str = "",
        section_layout_sha256: str = "",
        slide_window: tuple[float, float] | None = None,
    ) -> tuple[SlideCandidate, ...]:
        if not candidates:
            return ()
        if self._llm is None or not self._verify_models or not catalog_verified:
            grounded = self._lexical_ground(entry, candidates, blocks, self._tuning.weights)
            return (grounded,) if grounded else ()
        payload = {
            "slide": {
                "slide_num": entry.slide_num,
                "title": entry.title,
                "visible_text": entry.visible_text,
                "source_concepts": entry.source_concepts,
                "transcript_language_terms": entry.transcript_language_terms,
                "formulas": entry.formulas,
                # Описание картинки уже оплачено каталогом: для схемы без текста
                # это единственное содержание страницы, которое видит судья.
                "visual_summary": entry.visual_summary,
            },
            "candidates": [
                {
                    "global_section_id": candidate.global_section_id,
                    "evidence_blocks": [
                        {"block_id": block.block_id, "text": block.text}
                        for block in blocks
                        if block.block_id in candidate.evidence_block_ids
                    ],
                }
                for candidate in candidates
            ],
        }
        verify_prompt_file = "document_slide_semantic_match_v1.md"
        prompt_template = self._prompt(verify_prompt_file)
        prompt = prompt_template + "\n" + json.dumps(payload, ensure_ascii=False)

        verify_fp = ""
        if checkpoints is not None:
            catalog_entry_sha256 = _canonical_sha256(
                {
                    "slide_num": entry.slide_num,
                    "role": entry.role,
                    "title": entry.title,
                    "visible_text": entry.visible_text,
                    "source_concepts": list(entry.source_concepts),
                    "transcript_language_terms": list(entry.transcript_language_terms),
                    "visual_summary": entry.visual_summary,
                    "formulas": list(entry.formulas),
                    "proper_nouns": list(entry.proper_nouns),
                }
            )
            candidates_payload_sha256 = _canonical_sha256(payload["candidates"])
            verify_fp = compute_slide_semantic_verify_fingerprint(
                plan_id=plan_id,
                section_layout_sha256=section_layout_sha256,
                srt_sha256=srt_sha256,
                slide_num=entry.slide_num,
                catalog_entry_sha256=catalog_entry_sha256,
                candidates_payload_sha256=candidates_payload_sha256,
                slide_window=slide_window,
                prompt_file=verify_prompt_file,
                prompt_sha256=sha256_text(prompt_template),
                effort=self._effort,
                models=self._verify_models,
                quality_policy_version=self._quality_policy_version,
            )

        try:
            first: SlideCandidate | None = None
            first_verdict: SemanticMatchResponse | None = None
            first_from_checkpoint = False

            if checkpoints is not None:
                loaded_verify = await checkpoints.load_slide_semantic_verify(
                    plan_id=plan_id,
                    slide_num=entry.slide_num,
                    fingerprint=verify_fp,
                    srt_sha256=srt_sha256,
                    allowed_models=self._verify_models,
                )
                if loaded_verify is not None:
                    try:
                        reval_first = validate_semantic_response(
                            loaded_verify.raw_response,
                            entry=entry,
                            candidates=candidates,
                            blocks=blocks,
                        )
                        reval_verdict = (
                            parse_semantic_match(loaded_verify.raw_response)
                            if reval_first is None
                            else None
                        )
                        expected_decision = (
                            "explicit"
                            if reval_first is not None
                            else (
                                "strong_pending_recheck"
                                if reval_verdict is not None
                                and reval_verdict.semantic_tier == "strong"
                                else "not_strong"
                            )
                        )
                        if expected_decision == loaded_verify.decision:
                            first = reval_first
                            first_verdict = reval_verdict
                            first_from_checkpoint = True
                            record_checkpoint_hit(
                                stage="slide_semantic_verify",
                                work_unit=f"slide:{entry.slide_num}",
                                model=loaded_verify.ref.model,
                                effort=loaded_verify.ref.effort,
                            )
                    except Exception as err:  # noqa: BLE001
                        logger.warning(
                            "slide_semantic_verify checkpoint revalidation failed for slide %d "
                            "(%s), recomputing",
                            entry.slide_num,
                            err,
                        )

            if not first_from_checkpoint:
                if llm_state is not None and llm_state.get("unavailable"):
                    record_skipped_operation(
                        stage="slide_semantic_verify",
                        work_unit=f"slide:{entry.slide_num}",
                        reason=str(llm_state.get("reason") or "llm_unavailable"),
                    )
                    grounded = self._lexical_ground(entry, candidates, blocks, self._tuning.weights)
                    return (grounded,) if grounded else ()

                verify_captured_model: str | None = None

                async def _capture_verify_usage(payload_usage: dict) -> None:
                    nonlocal verify_captured_model
                    model_val = payload_usage.get("model")
                    if isinstance(model_val, str) and model_val.strip():
                        verify_captured_model = model_val.strip()
                    if on_usage is not None:
                        maybe = on_usage(payload_usage)
                        if inspect.isawaitable(maybe):
                            await maybe

                with llm_operation(
                    stage="slide_semantic_verify",
                    work_unit=f"slide:{entry.slide_num}",
                    optional=True,
                ) as op:
                    try:
                        raw = await self._llm.call(
                            prompt=prompt,
                            models=self._verify_models,
                            response_json=True,
                            response_schema=strict_json_schema(SemanticMatchResponse),
                            response_schema_name="slide_semantic_match",
                            effort=self._effort,
                            temperature=0,
                            on_usage=(
                                _capture_verify_usage if checkpoints is not None else on_usage
                            ),
                        )
                    except TaskOwnershipLost:
                        raise
                    except Exception as error:
                        if llm_state is not None:
                            llm_state["unavailable"] = True
                            llm_state["reason"] = _skip_reason_for(error)
                        raise
                    try:
                        first = validate_semantic_response(
                            raw, entry=entry, candidates=candidates, blocks=blocks
                        )
                        first_verdict = parse_semantic_match(raw) if first is None else None
                    except (json.JSONDecodeError, ValueError, TypeError, KeyError) as error:
                        op.reject(_semantic_defect_reason(error))
                        raise
                    verify_actual_model = (
                        verify_captured_model
                        or op.current_model
                        or (self._verify_models[0] if self._verify_models else None)
                    )
                    verify_actual_effort = op.effort or self._effort
                    op.accept()

                if checkpoints is not None:
                    decision = (
                        "explicit"
                        if first is not None
                        else (
                            "strong_pending_recheck"
                            if first_verdict is not None and first_verdict.semantic_tier == "strong"
                            else "not_strong"
                        )
                    )
                    try:
                        await checkpoints.save_slide_semantic_verify(
                            plan_id=plan_id,
                            slide_num=entry.slide_num,
                            decision=decision,
                            fingerprint=verify_fp,
                            srt_sha256=srt_sha256,
                            raw_response=raw,
                            first_verdict_section_id=(
                                first_verdict.global_section_id
                                if first_verdict is not None
                                else (first.global_section_id if first is not None else None)
                            ),
                            first_verdict_tier=(
                                first_verdict.semantic_tier
                                if first_verdict is not None
                                else (first.semantic_tier if first is not None else None)
                            ),
                            model=verify_actual_model,
                            effort=verify_actual_effort,
                            quality_policy_version=self._quality_policy_version,
                        )
                    except TaskOwnershipLost:
                        raise
                    except Exception as save_err:  # noqa: BLE001
                        logger.warning(
                            "Failed to save slide_semantic_verify checkpoint for slide %d: %s",
                            entry.slide_num,
                            save_err,
                        )

            # Strong evidence is accepted only after an independent second pass.
            if first is None:
                assert first_verdict is not None
                if first_verdict.semantic_tier != "strong":
                    return self._global_recovery(entry, sections, blocks)

                second: SlideCandidate | None = None
                recheck_from_checkpoint = False
                recheck_fp = ""
                if checkpoints is not None:
                    recheck_fp = compute_slide_semantic_recheck_fingerprint(
                        verify_fingerprint=verify_fp,
                        first_verdict_section_id=first_verdict.global_section_id,
                        first_verdict_tier=first_verdict.semantic_tier,
                        effort=self._effort,
                        models=self._verify_models,
                        quality_policy_version=self._quality_policy_version,
                    )
                    loaded_recheck = await checkpoints.load_slide_semantic_recheck(
                        plan_id=plan_id,
                        slide_num=entry.slide_num,
                        fingerprint=recheck_fp,
                        verify_fingerprint=verify_fp,
                        srt_sha256=srt_sha256,
                        allowed_models=self._verify_models,
                    )
                    if loaded_recheck is not None:
                        try:
                            reval_second = validate_semantic_response(
                                loaded_recheck.raw_response,
                                entry=entry,
                                candidates=candidates,
                                blocks=blocks,
                                strong_judge_agrees=True,
                            )
                            reval_confirmed = bool(
                                reval_second is not None
                                and reval_second.global_section_id
                                == first_verdict.global_section_id
                                and _tier_at_least(reval_second.semantic_tier, "strong")
                            )
                            if reval_confirmed == loaded_recheck.confirmed:
                                second = reval_second
                                recheck_from_checkpoint = True
                                record_checkpoint_hit(
                                    stage="slide_semantic_recheck",
                                    work_unit=f"slide:{entry.slide_num}",
                                    model=loaded_recheck.ref.model,
                                    effort=loaded_recheck.ref.effort,
                                )
                        except Exception as err:  # noqa: BLE001
                            logger.warning(
                                "slide_semantic_recheck checkpoint revalidation failed for "
                                "slide %d (%s), recomputing",
                                entry.slide_num,
                                err,
                            )

                if not recheck_from_checkpoint:
                    if llm_state is not None and llm_state.get("unavailable"):
                        record_skipped_operation(
                            stage="slide_semantic_recheck",
                            work_unit=f"slide:{entry.slide_num}",
                            reason=str(llm_state.get("reason") or "llm_unavailable"),
                        )
                        return self._global_recovery(entry, sections, blocks)

                    recheck_captured_model: str | None = None

                    async def _capture_recheck_usage(payload_usage: dict) -> None:
                        nonlocal recheck_captured_model
                        model_val = payload_usage.get("model")
                        if isinstance(model_val, str) and model_val.strip():
                            recheck_captured_model = model_val.strip()
                        if on_usage is not None:
                            maybe = on_usage(payload_usage)
                            if inspect.isawaitable(maybe):
                                await maybe

                    with llm_operation(
                        stage="slide_semantic_recheck",
                        work_unit=f"slide:{entry.slide_num}",
                        optional=True,
                    ) as recheck_op:
                        try:
                            second_raw = await self._llm.call(
                                prompt=prompt + "\nНезависимо перепроверь strong verdict.",
                                models=self._verify_models,
                                response_json=True,
                                response_schema=strict_json_schema(SemanticMatchResponse),
                                response_schema_name="slide_semantic_match",
                                effort=self._effort,
                                temperature=0,
                                on_usage=(
                                    _capture_recheck_usage if checkpoints is not None else on_usage
                                ),
                            )
                        except TaskOwnershipLost:
                            raise
                        except Exception as error:
                            if llm_state is not None:
                                llm_state["unavailable"] = True
                                llm_state["reason"] = _skip_reason_for(error)
                            raise
                        try:
                            second = validate_semantic_response(
                                second_raw,
                                entry=entry,
                                candidates=candidates,
                                blocks=blocks,
                                strong_judge_agrees=True,
                            )
                        except (json.JSONDecodeError, ValueError, TypeError, KeyError) as error:
                            recheck_op.reject(_semantic_defect_reason(error))
                            raise
                        recheck_actual_model = (
                            recheck_captured_model
                            or recheck_op.current_model
                            or (self._verify_models[0] if self._verify_models else None)
                        )
                        recheck_actual_effort = recheck_op.effort or self._effort
                        recheck_op.accept()

                    if checkpoints is not None:
                        confirmed = bool(
                            second is not None
                            and second.global_section_id == first_verdict.global_section_id
                            and _tier_at_least(second.semantic_tier, "strong")
                        )
                        try:
                            await checkpoints.save_slide_semantic_recheck(
                                plan_id=plan_id,
                                slide_num=entry.slide_num,
                                confirmed=confirmed,
                                fingerprint=recheck_fp,
                                verify_fingerprint=verify_fp,
                                srt_sha256=srt_sha256,
                                raw_response=second_raw,
                                model=recheck_actual_model,
                                effort=recheck_actual_effort,
                                quality_policy_version=self._quality_policy_version,
                            )
                        except TaskOwnershipLost:
                            raise
                        except Exception as save_err:  # noqa: BLE001
                            logger.warning(
                                "Failed to save slide_semantic_recheck checkpoint for slide %d: %s",
                                entry.slide_num,
                                save_err,
                            )
                # Подтверждением считается только тот же раздел: судья, уехавший
                # в другой раздел, не перепроверил вердикт первого прохода, а
                # выдал свой собственный — независимой проверки у такого раздела
                # нет, и принимать его наравне с дважды подтверждённым нельзя.
                if (
                    second
                    and second.global_section_id == first_verdict.global_section_id
                    and _tier_at_least(second.semantic_tier, "strong")
                ):
                    return (self._with_competition(second, candidates, self._tuning.weights),)
                return self._global_recovery(entry, sections, blocks)
            return (self._with_competition(first, candidates, self._tuning.weights),)
        except TaskOwnershipLost:
            raise
        except Exception as error:
            logger.warning(
                "semantic verification failed closed for slide %d: %s",
                entry.slide_num,
                error,
            )
            return self._global_recovery(entry, sections, blocks)

    @staticmethod
    def _lexical_ground(
        entry, candidates, blocks, weights: AlignmentWeights
    ) -> SlideCandidate | None:
        """Детерминированная привязка без судьи: для офлайн-режима и тестов.

        Берёт блок раздела, текст которого подтверждает страницу, и ставит
        потолок `strong`: модель совпадение не подтверждала.
        """
        by_id = {block.block_id: block for block in blocks}
        matches = []
        for candidate in candidates:
            if candidate_score(candidate, weights, with_verdict=False) <= 1.0:
                continue
            for block_id in candidate.evidence_block_ids:
                block = by_id[block_id]
                if evidence_matches_entry(block.text, entry):
                    matches.append(
                        (
                            evidence_specificity(block.text, entry),
                            candidate.lexical_score,
                            -block.start_s,
                            candidate,
                            block,
                        )
                    )
        if matches:
            _, _, _, candidate, block = max(matches, key=lambda item: item[:3])
            grounded = SlideCandidate(
                candidate.slide_num,
                candidate.global_section_id,
                (block.block_id,),
                block.text,
                block.start_s,
                block.end_s,
                candidate.lexical_score,
                # Потолок чисто лексического доказательства — strong: модель
                # это совпадение не подтверждала. explicit довёл бы страницу с
                # неподтверждённым каталогом до anchor_confidence="verified", а
                # verified снимает в anchoring проверку специфичности абзаца.
                "strong",
                candidate.visual_score,
            )
            return DocumentAlignmentService._with_competition(grounded, candidates, weights)
        return None

    @staticmethod
    def _with_competition(candidate, candidates, weights: AlignmentWeights):
        competitors = tuple(
            item for item in candidates if item.global_section_id != candidate.global_section_id
        )
        # Отрыв считается по силе совпадения с речью — лексика плюс описание
        # картинки, — без бонуса вердикта: у конкурентов судьи не было.
        margin = (
            candidate_score(candidate, weights, with_verdict=False)
            - max(candidate_score(item, weights, with_verdict=False) for item in competitors)
            if competitors
            else None
        )
        return replace(candidate, competition_margin=margin, competitors=competitors)

    def _global_recovery(self, entry, sections, blocks):
        recovered_pool = generate_candidates(
            entry,
            sections,
            blocks,
            limit=len(sections),
            neighbor_radius=0,
            weights=self._tuning.weights,
        )
        recovered = self._lexical_ground(entry, recovered_pool, blocks, self._tuning.weights)
        if recovered is None:
            return ()
        # Тот же потолок, что и у `_lexical_ground`: без участия модели вердикт
        # не поднимается выше strong. Понижение оставлено явным, чтобы правило
        # держалось и в этом пути, если лексический путь когда-то изменят.
        return (replace(recovered, semantic_tier="strong"),)

    @staticmethod
    def _decorate_roles(assignments, entries):
        result = []
        for item in assignments:
            entry = entries.get(item.slide_num)
            if entry and entry.role == "blank" and item.match_status != "duplicate":
                result.append(
                    SlideAssignment(
                        item.slide_num,
                        "unmentioned",
                        None,
                        (),
                        None,
                        "unresolved",
                        item.score,
                        f"service_role:{entry.role}",
                        status_reason="service_role",
                    )
                )
            else:
                result.append(item)
        return tuple(result)

    @staticmethod
    def _downgrade_evidence_collisions(assignments, relations):
        # Пара слайдов на одном доказательстве законна только если это одна и
        # та же страница в двух видах: progressive build или дубль. Любая другая
        # пара означает, что как минимум один слайд не про эту реплику.
        #
        # Связь попарная, поэтому и считается по парам: связь с одной страницей
        # не оправдывает коллизию с любой другой. Внутри group_id связь замкнута
        # (три одинаковых страницы попадают в одну группу дублей, все шаги одной
        # сборки — в группу её первого шага), поэтому участники группы связаны
        # друг с другом все со всеми.
        groups: dict[str, set[int]] = {}
        for relation in relations:
            groups.setdefault(relation.group_id, set()).update(
                (relation.slide_num, relation.canonical_slide_num)
            )
        related: dict[int, set[int]] = {}
        for members in groups.values():
            for slide_num in members:
                related.setdefault(slide_num, set()).update(members - {slide_num})
        by_evidence: dict[int, list[int]] = {}
        for item in assignments:
            if item.match_status != "discussed":
                continue
            for block_id in item.evidence_block_ids:
                by_evidence.setdefault(block_id, []).append(item.slide_num)
        conflicted = {
            slide_num
            for slide_nums in by_evidence.values()
            for slide_num in slide_nums
            # Понижаем слайд, если на этом блоке есть хотя бы один сосед, с
            # которым он не связан. Связанная пара, оказавшаяся на блоке одна,
            # остаётся verified.
            if any(
                other != slide_num and other not in related.get(slide_num, frozenset())
                for other in slide_nums
            )
        }
        return tuple(
            replace(
                item,
                assignment_confidence="probable",
                reason_code=f"{item.reason_code}:evidence_collision",
            )
            if item.slide_num in conflicted and item.assignment_confidence == "verified"
            else item
            for item in assignments
        )

    def _prompt(self, name: str) -> str:
        if self._prompts_dir is None:
            raise RuntimeError("prompts_dir is required for LLM alignment")
        return (self._prompts_dir / name).read_text(encoding="utf-8")

    @staticmethod
    def _section_refs(section_layout, blocks) -> tuple[SectionRef, ...]:
        refs: list[SectionRef] = []
        previous_end = -1.0
        transcript_end = max((block.end_s for block in blocks), default=0.0)
        for topic_index, sections in enumerate(section_layout):
            for local_index, section in enumerate(sections):
                start = parse_srt_time(str(section["start"]))
                end = parse_srt_time(str(section["end"]))
                if start < 0 or end <= start:
                    raise ValueError("invalid section timeline")
                # Subsplit responses commonly overlap adjacent boundaries by a
                # few seconds. Repair an advancing range instead of throwing
                # away alignment for the whole deck. A range that ends before
                # the previous section remains genuinely non-monotonic.
                if start < previous_end:
                    if end <= previous_end:
                        raise ValueError("non-progressing section timeline")
                    start = previous_end
                if transcript_end and end > transcript_end + 5.0:
                    raise ValueError("section timeline exceeds transcript")
                refs.append(SectionRef(len(refs), topic_index, local_index, start, end))
                previous_end = end
        if not refs:
            raise ValueError("section timeline is empty")
        return tuple(refs)


def _semantic_defect_reason(error: Exception) -> str:
    if isinstance(error, json.JSONDecodeError):
        return "invalid_json"
    lowered = str(error).lower()
    if "quote" in lowered or "evidence" in lowered:
        return "ungrounded_evidence"
    return "schema_error"


def _is_supported_image(path: Path) -> bool:
    prefix = path.read_bytes()[:12]
    return prefix.startswith(b"\x89PNG") or prefix.startswith(b"\xff\xd8")
