from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path

from lecturelog.domain.slides import (
    SectionRef,
    SlideAsset,
    SlideAssignment,
    SlideCandidate,
    SlideCatalogEntry,
)
from lecturelog.infrastructure.llm.llm_client import LlmClient
from lecturelog.infrastructure.llm.telemetry import (
    llm_operation,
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

logger = logging.getLogger(__name__)
_NON_MATCHABLE_ROLES = {"blank"}

# Порядок значений semantic_tier (см. SemanticMatchResponse в schemas.py) от
# слабого к сильному. Задан одним кортежем, чтобы сравнение силы вердикта
# судьи не расползлось по коду в виде строковых литералов.
_SEMANTIC_TIER_STRENGTH: tuple[str, ...] = ("none", "weak", "strong", "explicit")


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

    async def align(
        self,
        *,
        assets: list[SlideAsset],
        section_layout: list[list[dict[str, object]]],
        srt_content: str,
        on_usage=None,
    ) -> AlignmentResult:
        blocks = parse_srt_blocks(srt_content)
        sections = self._section_refs(section_layout, blocks)
        catalog_llm_state: dict[str, object] = {"unavailable": False, "reason": None}
        entries, verified_catalog_slides = await self._catalog(
            assets, on_usage, llm_state=catalog_llm_state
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
            retrieved = generate_candidates(
                entry,
                sections,
                blocks,
                limit=self._tuning.candidate_limit,
                neighbor_radius=self._tuning.neighbor_radius,
                weights=self._tuning.weights,
            )
            candidates[asset.slide_num] = await self._verify(
                entry,
                retrieved,
                blocks,
                sections,
                on_usage,
                catalog_verified=asset.slide_num in verified_catalog_slides,
                llm_state=verify_llm_state,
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
    ) -> tuple[dict[int, SlideCatalogEntry], set[int]]:
        result: dict[int, SlideCatalogEntry] = {}
        verified: set[int] = set()
        # Колонтитулы колоды одинаковы на всех страницах и не различают слайды.
        boilerplate = detect_boilerplate_lines(assets)
        llm_unavailable = bool(llm_state.get("unavailable")) if llm_state else False
        unavailable_reason = str(llm_state.get("reason") or "") if llm_state else ""
        for batch in catalog_batches(assets):
            parsed: list[SlideCatalogEntry | None] | None = None
            expected = [asset.slide_num for asset in batch]
            work_unit = "slides:" + ",".join(str(n) for n in expected)
            can_use_llm = (
                self._llm is not None
                and bool(self._catalog_models)
                and all(_is_supported_image(asset.path) for asset in batch)
            )
            if llm_unavailable and can_use_llm:
                record_skipped_operation(
                    stage="slide_catalog",
                    work_unit=work_unit,
                    reason=unavailable_reason or "llm_unavailable",
                )
            elif can_use_llm:
                assert self._llm is not None
                base_prompt = self._prompt("document_slide_catalog_v3.md")
                schema = strict_json_schema(CatalogBatchResponse)
                images = [asset.path.read_bytes() for asset in batch]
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
                    prompt = (
                        base_prompt
                        + "\nslide_num в порядке изображений: "
                        + json.dumps(sub_expected)
                    )
                    sub_images = [images[i] for i in idxs]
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
                                    on_usage=on_usage,
                                )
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
                    if llm_unavailable:
                        break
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
        entry,
        candidates,
        blocks,
        sections,
        on_usage,
        *,
        catalog_verified: bool,
        llm_state: dict[str, object] | None = None,
    ) -> tuple[SlideCandidate, ...]:
        if not candidates:
            return ()
        if self._llm is None or not self._verify_models or not catalog_verified:
            grounded = self._lexical_ground(entry, candidates, blocks, self._tuning.weights)
            return (grounded,) if grounded else ()
        if llm_state is not None and llm_state.get("unavailable"):
            record_skipped_operation(
                stage="slide_semantic_verify",
                work_unit=f"slide:{entry.slide_num}",
                reason=str(llm_state.get("reason") or "llm_unavailable"),
            )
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
        prompt = self._prompt("document_slide_semantic_match_v1.md")
        prompt += "\n" + json.dumps(payload, ensure_ascii=False)
        try:
            with llm_operation(
                stage="slide_semantic_verify", work_unit=f"slide:{entry.slide_num}", optional=True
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
                        on_usage=on_usage,
                    )
                except Exception as error:
                    if llm_state is not None:
                        llm_state["unavailable"] = True
                        llm_state["reason"] = _skip_reason_for(error)
                    raise
                first = validate_semantic_response(
                    raw, entry=entry, candidates=candidates, blocks=blocks
                )
                first_verdict = parse_semantic_match(raw) if first is None else None
                op.accept()
            # Strong evidence is accepted only after an independent second pass.
            if first is None:
                assert first_verdict is not None
                if first_verdict.semantic_tier != "strong":
                    return self._global_recovery(entry, sections, blocks)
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
                            on_usage=on_usage,
                        )
                    except Exception as error:
                        if llm_state is not None:
                            llm_state["unavailable"] = True
                            llm_state["reason"] = _skip_reason_for(error)
                        raise
                    second = validate_semantic_response(
                        second_raw,
                        entry=entry,
                        candidates=candidates,
                        blocks=blocks,
                        strong_judge_agrees=True,
                    )
                    recheck_op.accept()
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


def _is_supported_image(path: Path) -> bool:
    prefix = path.read_bytes()[:12]
    return prefix.startswith(b"\x89PNG") or prefix.startswith(b"\xff\xd8")
