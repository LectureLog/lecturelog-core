from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from lecturelog.infrastructure.srt import format_srt_seconds, parse_srt_blocks, parse_srt_time

UNKNOWN = "unknown"

VALID_SPLITS = ("development", "validation")
VALID_MODES = (
    "audio_only",
    "video",
    "document_pdf",
    "document_pptx",
    "video_with_deck_pdf",
    "video_with_deck_pptx",
)
REQUIRED_COVERAGE_TAGS = (
    "narrative_speech",
    "technical_speech",
    "formulas",
    "numbers",
    "negations",
    "proper_names",
    "asr_errors",
)
REQUIRED_MODALITIES = ("audio_only", "video", "pdf", "pptx")

# Запрещённые маркеры закрытого holdout: попадание в development/validation блокируется.
FORBIDDEN_HOLDOUT_MARKERS = (
    "holdout",
    "compilers-riscv",
    "db-2026-10-07",
    "komp3",
)

_SECRET_PATTERNS = (
    re.compile(r"sk-or-v1-[A-Za-z0-9]{16,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"gsk_[A-Za-z0-9]{16,}"),
    re.compile(r"https?://[^/\s:@]+:[^/\s@]+@"),
    re.compile(r"socks5h?://[^/\s:@]+:[^/\s@]+@"),
)

_BLIND_METADATA_COMMENT_RE = re.compile(
    r"<!--\s*(?:run_id|model|revision|profile|task_id|candidate_meta):.*?-->\s*",
    re.IGNORECASE | re.DOTALL,
)


def sha256_file(path: Path) -> str:
    """Посчитать SHA-256 файла потоково."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class InputArtifact(BaseModel):
    """Контрольная сумма и метаданные одного входного файла лекции."""

    role: str
    relative_path: str
    sha256: str
    size_bytes: int = Field(ge=0)


class RunMetadata(BaseModel):
    """Паспорт прогона; отсутствующие измерения явно помечаются 'unknown'."""

    run_id: str
    revision: str = UNKNOWN
    mode: str = UNKNOWN
    alignment_mode: str = UNKNOWN
    settings: dict[str, Any] | Literal["unknown"] = UNKNOWN
    models: dict[str, str] | Literal["unknown"] = UNKNOWN
    timings_s: dict[str, float | str] | Literal["unknown"] = UNKNOWN
    usage: dict[str, int | float | str] | Literal["unknown"] = UNKNOWN
    artifact_hashes: dict[str, str] = Field(default_factory=dict)
    notes: str = ""


class LectureEntry(BaseModel):
    """Запись об одной лекции в контрольной выборке."""

    lecture_id: str
    split: Literal["development", "validation"]
    title: str
    lecturer: str
    source_origin: str
    language: str
    duration_s: int | Literal["unknown"] = UNKNOWN
    modality: Literal[
        "audio_only",
        "video",
        "document_pdf",
        "document_pptx",
        "video_with_deck_pdf",
        "video_with_deck_pptx",
    ]
    coverage_tags: list[str] = Field(default_factory=list)
    inputs: list[InputArtifact] = Field(default_factory=list)
    saved_runs: list[RunMetadata] = Field(default_factory=list)
    locked_at: str = UNKNOWN
    notes: str = ""


class BaselineManifest(BaseModel):
    """Воспроизводимый манифест контрольной выборки качества (без исходников и секретов)."""

    schema_version: str = "1.0"
    created_at: str
    dataset_root_note: str
    holdout_policy: str
    excluded_holdout_refs: list[str] = Field(default_factory=list)
    lectures: list[LectureEntry] = Field(default_factory=list)
    historical_development_runs: list[dict[str, Any]] = Field(default_factory=list)
    coverage_gaps: list[str] = Field(default_factory=list)


def _contains_holdout_marker(text: str) -> str | None:
    lowered = text.lower()
    for marker in FORBIDDEN_HOLDOUT_MARKERS:
        if marker in lowered:
            return marker
    return None


def _contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def _modality_buckets(modality: str) -> set[str]:
    buckets: set[str] = set()
    if modality == "audio_only":
        buckets.add("audio_only")
    if modality in {"video", "video_with_deck_pdf", "video_with_deck_pptx"}:
        buckets.add("video")
    if modality in {"document_pdf", "video_with_deck_pdf"}:
        buckets.add("pdf")
    if modality in {"document_pptx", "video_with_deck_pptx"}:
        buckets.add("pptx")
    return buckets


def compute_coverage_summary(manifest: BaselineManifest) -> dict[str, Any]:
    """Свести матрицу покрытия выборки по сплитам, режимам, тегам и лекторам."""
    by_split: dict[str, list[str]] = {split: [] for split in VALID_SPLITS}
    by_modality: dict[str, list[str]] = {mod: [] for mod in REQUIRED_MODALITIES}
    by_tag: dict[str, list[str]] = {tag: [] for tag in REQUIRED_COVERAGE_TAGS}
    lecturers: set[str] = set()

    for lec in manifest.lectures:
        by_split[lec.split].append(lec.lecture_id)
        lecturers.add(lec.lecturer)
        for bucket in _modality_buckets(lec.modality):
            by_modality[bucket].append(lec.lecture_id)
        for tag in lec.coverage_tags:
            if tag in by_tag:
                by_tag[tag].append(lec.lecture_id)

    missing_modalities = [m for m, ids in by_modality.items() if not ids]
    missing_tags = [t for t, ids in by_tag.items() if not ids]

    return {
        "total_lectures": len(manifest.lectures),
        "splits": {k: len(v) for k, v in by_split.items()},
        "split_lectures": by_split,
        "unique_lecturers": len(lecturers),
        "lecturers": sorted(lecturers),
        "modalities": by_modality,
        "coverage_tags": by_tag,
        "missing_modalities": missing_modalities,
        "missing_tags": missing_tags,
    }


def validate_manifest(
    manifest: BaselineManifest,
    dataset_root: Path | None = None,
) -> list[str]:
    """Проверить инварианты манифеста: сплиты, holdout, секреты, контрольные суммы."""
    errors: list[str] = []

    serialized = manifest.model_dump_json()
    if _contains_secret(serialized):
        errors.append("Обнаружен паттерн секрета или учётных данных внутри манифеста.")

    seen_ids: set[str] = set()
    for lec in manifest.lectures:
        if lec.lecture_id in seen_ids:
            errors.append(f"Дублирующийся lecture_id: {lec.lecture_id}")
        seen_ids.add(lec.lecture_id)

        marker = _contains_holdout_marker(f"{lec.lecture_id} {lec.title} {lec.source_origin}")
        if marker is not None:
            errors.append(
                f"Лекция {lec.lecture_id} содержит запрещённый маркер holdout ({marker})."
            )

        if not lec.inputs:
            errors.append(f"Лекция {lec.lecture_id} не содержит входных артефактов с хешами.")

        for artifact in lec.inputs:
            if len(artifact.sha256) != 64 or not re.fullmatch(r"[0-9a-f]{64}", artifact.sha256):
                errors.append(
                    f"Некорректный SHA-256 у {lec.lecture_id}/{artifact.relative_path}: "
                    f"{artifact.sha256}"
                )
            path_marker = _contains_holdout_marker(artifact.relative_path)
            if path_marker is not None:
                errors.append(
                    f"Путь артефакта {artifact.relative_path} ссылается на holdout ({path_marker})."
                )
            if dataset_root is not None:
                full_path = dataset_root / artifact.relative_path
                if not full_path.is_file():
                    errors.append(f"Файл отсутствует на диске: {full_path}")
                else:
                    actual_hash = sha256_file(full_path)
                    if actual_hash != artifact.sha256:
                        errors.append(
                            f"Несовпадение SHA-256 для {artifact.relative_path}: "
                            f"ожидалось {artifact.sha256}, фактически {actual_hash}"
                        )

    return errors


@dataclass(frozen=True)
class SectionSpan:
    """Плоское представление подраздела из structure.json с временными границами."""

    section_id: str
    topic_title: str
    title: str
    start_s: float
    end_s: float
    content_md: str
    slide_nums: tuple[int, ...]


def extract_sections_from_structure(structure: dict[str, Any]) -> list[SectionSpan]:
    """Развернуть дерево structure.json в плоский список подразделов."""
    spans: list[SectionSpan] = []
    idx = 0
    for topic_idx, topic in enumerate(structure.get("sections", []), start=1):
        topic_title = str(topic.get("title", f"Тема {topic_idx}"))
        for sub_idx, sub in enumerate(topic.get("subtopics", []), start=1):
            idx += 1
            media = sub.get("media") or {}
            start_raw = media.get("start") or sub.get("start") or "00:00:00"
            end_raw = media.get("end") or sub.get("end") or start_raw
            spans.append(
                SectionSpan(
                    section_id=f"S{idx:02d}",
                    topic_title=topic_title,
                    title=str(sub.get("title", f"Раздел {topic_idx}.{sub_idx}")),
                    start_s=parse_srt_time(str(start_raw)),
                    end_s=parse_srt_time(str(end_raw)),
                    content_md=str(sub.get("content_md", "")),
                    slide_nums=tuple(int(n) for n in sub.get("slide_nums", [])),
                )
            )
    return spans


class SpeechSegmentComparison(BaseModel):
    """Участок речи с привязкой к репликам и перекрывающимся разделам обоих кандидатов."""

    segment_id: str
    label: str
    start_s: float
    end_s: float
    time_range: str
    cue_ids: list[int]
    transcript_excerpt: str
    candidate_a_sections: list[str]
    candidate_b_sections: list[str]
    boundary_differs: bool


def _overlapping_sections(
    sections: list[SectionSpan],
    start_s: float,
    end_s: float,
) -> list[SectionSpan]:
    return [sec for sec in sections if sec.end_s > start_s and sec.start_s < end_s]


def align_notes_by_speech_segments(
    srt_text: str,
    structure_a: dict[str, Any],
    structure_b: dict[str, Any],
    segment_specs: list[dict[str, Any]] | None = None,
) -> list[SpeechSegmentComparison]:
    """Сопоставить два конспекта по общим участкам речи даже при разных границах разделов."""
    blocks = parse_srt_blocks(srt_text)
    sections_a = extract_sections_from_structure(structure_a)
    sections_b = extract_sections_from_structure(structure_b)

    if segment_specs is None:
        points: set[float] = set()
        for sec in sections_a + sections_b:
            points.add(sec.start_s)
            points.add(sec.end_s)
        if not points and blocks:
            points = {blocks[0].start_s, blocks[-1].end_s}
        ordered = sorted(points)
        segment_specs = [
            {
                "segment_id": f"seg-{i:02d}",
                "label": f"Участок {i}",
                "start_s": ordered[i - 1],
                "end_s": ordered[i],
            }
            for i in range(1, len(ordered))
            if ordered[i] > ordered[i - 1]
        ]

    comparisons: list[SpeechSegmentComparison] = []
    for spec in segment_specs:
        start_s = float(spec["start_s"])
        end_s = float(spec["end_s"])
        seg_blocks = [b for b in blocks if b.end_s > start_s and b.start_s < end_s]
        cue_ids = [b.block_id for b in seg_blocks]
        excerpt = " ".join(b.text for b in seg_blocks[:3])
        if len(excerpt) > 260:
            excerpt = excerpt[:257].rstrip() + "..."

        secs_a = _overlapping_sections(sections_a, start_s, end_s)
        secs_b = _overlapping_sections(sections_b, start_s, end_s)

        boundaries_a = [(s.start_s, s.end_s) for s in secs_a]
        boundaries_b = [(s.start_s, s.end_s) for s in secs_b]
        boundary_differs = boundaries_a != boundaries_b

        comparisons.append(
            SpeechSegmentComparison(
                segment_id=str(spec["segment_id"]),
                label=str(spec.get("label", spec["segment_id"])),
                start_s=start_s,
                end_s=end_s,
                time_range=(
                    f"{format_srt_seconds(start_s).split(',')[0]}"
                    f"–{format_srt_seconds(end_s).split(',')[0]}"
                ),
                cue_ids=cue_ids,
                transcript_excerpt=excerpt,
                candidate_a_sections=[
                    f"{s.section_id} ({s.title}, "
                    f"{format_srt_seconds(s.start_s).split(',')[0]}–"
                    f"{format_srt_seconds(s.end_s).split(',')[0]})"
                    for s in secs_a
                ],
                candidate_b_sections=[
                    f"{s.section_id} ({s.title}, "
                    f"{format_srt_seconds(s.start_s).split(',')[0]}–"
                    f"{format_srt_seconds(s.end_s).split(',')[0]})"
                    for s in secs_b
                ],
                boundary_differs=boundary_differs,
            )
        )
    return comparisons


def _sanitize_note_for_pass_a(note_md: str) -> str:
    """Убрать служебные комментарии с идентификаторами прогона/модели перед слепой оценкой."""
    return _BLIND_METADATA_COMMENT_RE.sub("", note_md).strip() + "\n"


def prepare_blind_pair(
    *,
    lecture_id: str,
    run_left: dict[str, Any],
    run_right: dict[str, Any],
    output_dir: Path,
    seed: int = 42,
    segment_specs: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Собрать воспроизводимый слепой пакет для двух прогонов одной лекции.

    Проверяет равенство SHA-256 исходников (transcript.srt и колоды слайдов, если есть),
    разделяет материалы на Pass A (без диагностики) и Pass B (диагностика привязки/размещения),
    а ключ слепого сопоставления сохраняет отдельно от рабочего каталога судьи.
    """
    left_hashes = run_left["source_hashes"]
    right_hashes = run_right["source_hashes"]
    if left_hashes != right_hashes:
        raise ValueError(
            "Контрольные суммы исходников двух прогонов не совпадают: "
            f"left={left_hashes} != right={right_hashes}"
        )

    rng = random.Random(seed)
    swap = rng.choice([False, True])
    cand_a, cand_b = (run_right, run_left) if swap else (run_left, run_right)

    judge_dir = output_dir / "judge_workspace"
    pass_a_dir = judge_dir / "pass_a"
    pass_b_dir = judge_dir / "pass_b_diagnostics"
    pass_a_dir.mkdir(parents=True, exist_ok=True)
    pass_b_dir.mkdir(parents=True, exist_ok=True)

    srt_text = str(cand_a["transcript_srt"])
    (pass_a_dir / "transcript.srt").write_text(srt_text, encoding="utf-8")
    (pass_a_dir / "candidate_A_note.md").write_text(
        _sanitize_note_for_pass_a(str(cand_a["note_md"])),
        encoding="utf-8",
    )
    (pass_a_dir / "candidate_B_note.md").write_text(
        _sanitize_note_for_pass_a(str(cand_b["note_md"])),
        encoding="utf-8",
    )

    segments = align_notes_by_speech_segments(
        srt_text,
        cand_a["structure"],
        cand_b["structure"],
        segment_specs=segment_specs,
    )
    (pass_a_dir / "speech_segments.json").write_text(
        json.dumps([seg.model_dump() for seg in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (pass_a_dir / "source_hashes.json").write_text(
        json.dumps(
            {
                "lecture_id": lecture_id,
                "source_hashes": left_hashes,
                "pass_a_rule": (
                    "Не открывать каталог pass_b_diagnostics до завершения Pass A "
                    "(фиксации содержания, дефектов речи и доказательств по транскрипту)."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    (pass_b_dir / "candidate_A_diagnostics.json").write_text(
        json.dumps(cand_a.get("alignment_diagnostics", {}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (pass_b_dir / "candidate_B_diagnostics.json").write_text(
        json.dumps(cand_b.get("alignment_diagnostics", {}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    blinding_key_path = output_dir / "blinding_key.json"
    blinding_key_path.write_text(
        json.dumps(
            {
                "lecture_id": lecture_id,
                "seed": seed,
                "source_hashes": left_hashes,
                "mapping": {
                    "candidate_A": cand_a["metadata"],
                    "candidate_B": cand_b["metadata"],
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "judge_workspace": judge_dir,
        "pass_a": pass_a_dir,
        "pass_b_diagnostics": pass_b_dir,
        "blinding_key": blinding_key_path,
    }


class RatioMetric(BaseModel):
    """Метрика в виде дроби с явным числителем, знаменателем и числом исключённых unknown."""

    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    excluded_unknown: int = Field(default=0, ge=0)

    @property
    def percent(self) -> float | None:
        if self.denominator == 0:
            return None
        return round((self.numerator / self.denominator) * 100.0, 1)

    def format(self) -> str:
        if self.denominator == 0:
            return f"unknown (0/0; исключено unknown: {self.excluded_unknown})"
        return (
            f"{self.numerator}/{self.denominator} ({self.percent:.1f}%); "
            f"исключено unknown: {self.excluded_unknown}"
        )


class PassAContentFinding(BaseModel):
    """Дефект содержания, зафиксированный на Pass A до открытия диагностики."""

    segment_id: str
    candidate: Literal["candidate_A", "candidate_B"]
    defect_type: Literal[
        "omitted_example",
        "meaning_distortion",
        "missing_negation",
        "wrong_number_or_formula",
        "asr_miscorrection",
        "instruction_leak",
        "other",
    ]
    severity: Literal["critical", "major", "warning", "info"]
    cue_range: str
    transcript_quote: str
    note_quote: str
    expected_content: str
    reader_impact: str


class PassBSlideAuditRow(BaseModel):
    """Строка раздельного аудита привязки и видимого размещения (Pass B)."""

    slide_num: int
    role: str
    pass_a_discussion_status: Literal["discussed", "partially_discussed", "unmentioned", "unknown"]
    candidate: Literal["candidate_A", "candidate_B"]
    predicted_status: Literal["discussed", "unmentioned", "unknown"]
    semantic_binding_verdict: Literal["correct", "reasonable_range", "incorrect", "unknown"]
    visible_placement_verdict: Literal["correct", "reasonable_range", "incorrect", "unknown"]
    rendered_location: Literal["inline", "section_gallery", "appendix", "omitted", "unknown"]
    confidence: Literal["verified", "probable", "fallback", "unresolved", "unknown"]
    evidence_strength: Literal["direct", "composite", "broad_topic_only", "unrelated", "unknown"]
    regret: Literal["none", "small", "major", "unknown"] = "none"
    collapsed: bool = False
    duplicate_marker: bool = False
    missing_marker: bool = False
    evidence: str


class BlindAuditInput(BaseModel):
    """Полный вход для расчёта метрик и генерации отчёта двухфазного слепого сравнения."""

    lecture_id: str
    source_hashes: dict[str, str]
    is_debug_example: bool = False
    debug_disclaimer: str = ""
    pass_a_completed_before_pass_b: bool = True
    speech_segments: list[SpeechSegmentComparison]
    pass_a_findings: list[PassAContentFinding] = Field(default_factory=list)
    pass_b_slide_rows: list[PassBSlideAuditRow] = Field(default_factory=list)
    missing_measurements: list[str] = Field(default_factory=list)


def compute_candidate_metrics(
    audit: BlindAuditInput,
    candidate: Literal["candidate_A", "candidate_B"],
) -> dict[str, Any]:
    """Детерминированно посчитать метрики содержания (Pass A) и слайдов (Pass B)."""
    seg_ids = {s.segment_id for s in audit.speech_segments}
    cand_findings = [f for f in audit.pass_a_findings if f.candidate == candidate]
    omitted_example_segs = {
        f.segment_id for f in cand_findings if f.defect_type == "omitted_example"
    }
    meaning_distortion_segs = {
        f.segment_id
        for f in cand_findings
        if f.defect_type in {"meaning_distortion", "missing_negation"}
    }
    any_major_segs = {f.segment_id for f in cand_findings if f.severity in {"critical", "major"}}

    rows = [r for r in audit.pass_b_slide_rows if r.candidate == candidate]

    # Discussion detection (partially_discussed засчитывается как обсуждаемый в основной метрике).
    known_disc_rows = [
        r
        for r in rows
        if r.pass_a_discussion_status != "unknown" and r.predicted_status != "unknown"
    ]
    disc_excluded = len(rows) - len(known_disc_rows)
    actually_discussed = [
        r
        for r in known_disc_rows
        if r.pass_a_discussion_status in {"discussed", "partially_discussed"}
    ]
    predicted_discussed = [r for r in known_disc_rows if r.predicted_status == "discussed"]
    true_pos = [
        r
        for r in predicted_discussed
        if r.pass_a_discussion_status in {"discussed", "partially_discussed"}
    ]
    false_neg = [r for r in actually_discussed if r.predicted_status == "unmentioned"]

    # Semantic binding (привязка) и visible placement (видимое размещение) считаются раздельно.
    binding_known = [r for r in actually_discussed if r.semantic_binding_verdict != "unknown"]
    binding_excluded = len(actually_discussed) - len(binding_known)
    binding_acceptable = [
        r for r in binding_known if r.semantic_binding_verdict in {"correct", "reasonable_range"}
    ]
    binding_wrong = [r for r in binding_known if r.semantic_binding_verdict == "incorrect"]

    placement_known = [r for r in rows if r.visible_placement_verdict != "unknown"]
    placement_excluded = len(rows) - len(placement_known)
    placement_acceptable = [
        r for r in placement_known if r.visible_placement_verdict in {"correct", "reasonable_range"}
    ]
    binding_ok_placement_wrong = [
        r
        for r in rows
        if r.semantic_binding_verdict in {"correct", "reasonable_range"}
        and r.visible_placement_verdict == "incorrect"
    ]

    # Галерея разделов и приложение.
    gallery_rows = [r for r in rows if r.rendered_location == "section_gallery"]
    gallery_correct = [
        r for r in gallery_rows if r.visible_placement_verdict in {"correct", "reasonable_range"}
    ]
    appendix_rows = [r for r in rows if r.rendered_location == "appendix"]
    appendix_false_positives = [
        r
        for r in appendix_rows
        if r.pass_a_discussion_status in {"discussed", "partially_discussed"}
    ]

    # Калибровка уверенности.
    verified_rows = [
        r for r in rows if r.confidence == "verified" and r.semantic_binding_verdict != "unknown"
    ]
    verified_correct = [
        r
        for r in verified_rows
        if r.semantic_binding_verdict in {"correct", "reasonable_range"}
        and r.pass_a_discussion_status in {"discussed", "partially_discussed"}
    ]
    high_conf_rows = [
        r
        for r in rows
        if r.confidence in {"verified", "probable"} and r.semantic_binding_verdict != "unknown"
    ]
    high_conf_errors = [
        r
        for r in high_conf_rows
        if r.semantic_binding_verdict == "incorrect" or r.pass_a_discussion_status == "unmentioned"
    ]

    return {
        "pass_a": {
            "segments_without_omitted_examples": RatioMetric(
                numerator=len(seg_ids - omitted_example_segs),
                denominator=len(seg_ids),
                excluded_unknown=0,
            ),
            "segments_without_meaning_distortion": RatioMetric(
                numerator=len(seg_ids - meaning_distortion_segs),
                denominator=len(seg_ids),
                excluded_unknown=0,
            ),
            "segments_without_major_defects": RatioMetric(
                numerator=len(seg_ids - any_major_segs),
                denominator=len(seg_ids),
                excluded_unknown=0,
            ),
            "critical_major_defect_count": sum(
                1 for f in cand_findings if f.severity in {"critical", "major"}
            ),
        },
        "pass_b": {
            "discussed_precision": RatioMetric(
                numerator=len(true_pos),
                denominator=len(predicted_discussed),
                excluded_unknown=disc_excluded,
            ),
            "discussed_recall": RatioMetric(
                numerator=len(true_pos),
                denominator=len(actually_discussed),
                excluded_unknown=disc_excluded,
            ),
            "unmentioned_false_negative_rate": RatioMetric(
                numerator=len(false_neg),
                denominator=len(actually_discussed),
                excluded_unknown=disc_excluded,
            ),
            "semantic_binding_accuracy": RatioMetric(
                numerator=len(binding_acceptable),
                denominator=len(binding_known),
                excluded_unknown=binding_excluded,
            ),
            "wrong_topic_rate": RatioMetric(
                numerator=len(binding_wrong),
                denominator=len(binding_known),
                excluded_unknown=binding_excluded,
            ),
            "visible_placement_accuracy": RatioMetric(
                numerator=len(placement_acceptable),
                denominator=len(placement_known),
                excluded_unknown=placement_excluded,
            ),
            "section_gallery_accuracy": RatioMetric(
                numerator=len(gallery_correct),
                denominator=len(gallery_rows),
                excluded_unknown=0,
            ),
            "verified_precision": RatioMetric(
                numerator=len(verified_correct),
                denominator=len(verified_rows),
                excluded_unknown=sum(
                    1
                    for r in rows
                    if r.confidence == "verified" and r.semantic_binding_verdict == "unknown"
                ),
            ),
            "high_confidence_error_rate": RatioMetric(
                numerator=len(high_conf_errors),
                denominator=len(high_conf_rows),
                excluded_unknown=sum(
                    1
                    for r in rows
                    if r.confidence in {"verified", "probable"}
                    and r.semantic_binding_verdict == "unknown"
                ),
            ),
            "collapsed_slide_rate": RatioMetric(
                numerator=sum(1 for r in rows if r.collapsed),
                denominator=len(rows),
                excluded_unknown=0,
            ),
            "binding_ok_placement_wrong_count": len(binding_ok_placement_wrong),
            "appendix_false_positive_count": len(appendix_false_positives),
            "duplicate_marker_count": sum(1 for r in rows if r.duplicate_marker),
            "missing_marker_count": sum(1 for r in rows if r.missing_marker),
        },
    }


def render_blind_comparison_report(audit: BlindAuditInput) -> str:
    """Сформировать воспроизводимый Markdown-отчёт слепого сравнения (Pass A -> Pass B)."""
    if not audit.pass_a_completed_before_pass_b:
        raise ValueError("Нарушен двухфазный протокол: Pass A обязан завершиться до Pass B.")

    metrics_a = compute_candidate_metrics(audit, "candidate_A")
    metrics_b = compute_candidate_metrics(audit, "candidate_B")

    lines: list[str] = [f"# Слепое сравнение конспектов: `{audit.lecture_id}`", ""]

    if audit.is_debug_example:
        disclaimer = (
            audit.debug_disclaimer
            or "Пример предназначен только для отладки и калибровки формата отчёта; "
            "он НЕ является подтверждением качества какой-либо модели."
        )
        lines.extend(
            [
                f"> **ВНИМАНИЕ (отладочный пример):** {disclaimer}",
                "",
            ]
        )

    lines.extend(
        [
            "## 1. Идентификация входов и протокол",
            "",
            "- Двухфазный порядок соблюдён: `Pass A` (содержание и доказательства по речи) "
            "зафиксирован до открытия диагностики `Pass B`.",
            "- Контрольные суммы одинаковых исходников (SHA-256):",
        ]
    )
    for key, val in sorted(audit.source_hashes.items()):
        lines.append(f"  - `{key}`: `{val}`")

    if audit.missing_measurements:
        lines.append("- Пропущенные измерения (`unknown`):")
        for item in audit.missing_measurements:
            lines.append(f"  - `{item}`: `unknown`")

    lines.extend(
        [
            "",
            "## 2. Pass A — Сопоставление по участкам речи (до диагностики)",
            "",
            "| Участок | Время | Реплики | Разделы candidate_A | Разделы candidate_B | "
            "Границы отличаются |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for seg in audit.speech_segments:
        cues = f"{seg.cue_ids[0]}–{seg.cue_ids[-1]}" if seg.cue_ids else "none"
        sec_a = "; ".join(seg.candidate_a_sections) or "—"
        sec_b = "; ".join(seg.candidate_b_sections) or "—"
        diff = "да" if seg.boundary_differs else "нет"
        lines.append(
            f"| `{seg.segment_id}` ({seg.label}) | {seg.time_range} | {cues} | "
            f"{sec_a} | {sec_b} | {diff} |"
        )

    lines.extend(["", "### Зафиксированные дефекты содержания (Pass A)", ""])
    if not audit.pass_a_findings:
        lines.append("Дефекты содержания в проверенных участках не обнаружены.")
    else:
        for idx, finding in enumerate(audit.pass_a_findings, start=1):
            lines.extend(
                [
                    f"{idx}. **`{finding.candidate}` · `{finding.defect_type}` "
                    f"(`{finding.severity}`)** — участок `{finding.segment_id}`, "
                    f"реплики `{finding.cue_range}`",
                    f"   - Цитата транскрипта: «{finding.transcript_quote}»",
                    f"   - В конспекте: «{finding.note_quote}»",
                    f"   - Ожидаемое содержание: {finding.expected_content}",
                    f"   - Влияние на читателя: {finding.reader_impact}",
                ]
            )

    lines.extend(
        [
            "",
            "## 3. Pass B — Раздельный аудит привязки, видимого размещения, галерей и приложения",
            "",
            "| Кандидат | Слайд | Роль | Pass A статус | Предсказано | Привязка (binding) | "
            "Видимое размещение | Расположение | Уверенность | Доказательство |",
            "| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in audit.pass_b_slide_rows:
        lines.append(
            f"| `{row.candidate}` | {row.slide_num} | {row.role} | "
            f"{row.pass_a_discussion_status} | {row.predicted_status} | "
            f"{row.semantic_binding_verdict} | {row.visible_placement_verdict} | "
            f"`{row.rendered_location}` | `{row.confidence}` | {row.evidence} |"
        )

    lines.extend(
        [
            "",
            "## 4. Сводные метрики (числители, знаменатели и исключения)",
            "",
            "| Метрика | `candidate_A` | `candidate_B` |",
            "| --- | --- | --- |",
        ]
    )

    metric_rows: list[tuple[str, str, str]] = [
        (
            "Pass A: участки без пропуска примеров",
            metrics_a["pass_a"]["segments_without_omitted_examples"].format(),
            metrics_b["pass_a"]["segments_without_omitted_examples"].format(),
        ),
        (
            "Pass A: участки без искажения смысла",
            metrics_a["pass_a"]["segments_without_meaning_distortion"].format(),
            metrics_b["pass_a"]["segments_without_meaning_distortion"].format(),
        ),
        (
            "Pass A: участки без critical/major дефектов",
            metrics_a["pass_a"]["segments_without_major_defects"].format(),
            metrics_b["pass_a"]["segments_without_major_defects"].format(),
        ),
        (
            "Pass B: точность обсуждаемых слайдов (discussed precision)",
            metrics_a["pass_b"]["discussed_precision"].format(),
            metrics_b["pass_b"]["discussed_precision"].format(),
        ),
        (
            "Pass B: полнота обсуждаемых слайдов (discussed recall)",
            metrics_a["pass_b"]["discussed_recall"].format(),
            metrics_b["pass_b"]["discussed_recall"].format(),
        ),
        (
            "Pass B: ложные пропуски (unmentioned FN rate)",
            metrics_a["pass_b"]["unmentioned_false_negative_rate"].format(),
            metrics_b["pass_b"]["unmentioned_false_negative_rate"].format(),
        ),
        (
            "Pass B: точность смысловой привязки (binding)",
            metrics_a["pass_b"]["semantic_binding_accuracy"].format(),
            metrics_b["pass_b"]["semantic_binding_accuracy"].format(),
        ),
        (
            "Pass B: доля неверной темы (wrong-topic rate)",
            metrics_a["pass_b"]["wrong_topic_rate"].format(),
            metrics_b["pass_b"]["wrong_topic_rate"].format(),
        ),
        (
            "Pass B: точность видимого размещения (placement)",
            metrics_a["pass_b"]["visible_placement_accuracy"].format(),
            metrics_b["pass_b"]["visible_placement_accuracy"].format(),
        ),
        (
            "Pass B: корректность галерей разделов",
            metrics_a["pass_b"]["section_gallery_accuracy"].format(),
            metrics_b["pass_b"]["section_gallery_accuracy"].format(),
        ),
        (
            "Pass B: точность `verified` (verified precision)",
            metrics_a["pass_b"]["verified_precision"].format(),
            metrics_b["pass_b"]["verified_precision"].format(),
        ),
        (
            "Pass B: ошибки высокой уверенности",
            metrics_a["pass_b"]["high_confidence_error_rate"].format(),
            metrics_b["pass_b"]["high_confidence_error_rate"].format(),
        ),
        (
            "Pass B: привязка верна, но размещение неверно",
            str(metrics_a["pass_b"]["binding_ok_placement_wrong_count"]),
            str(metrics_b["pass_b"]["binding_ok_placement_wrong_count"]),
        ),
        (
            "Pass B: ложные попадания в приложение (appendix FP)",
            str(metrics_a["pass_b"]["appendix_false_positive_count"]),
            str(metrics_b["pass_b"]["appendix_false_positive_count"]),
        ),
        (
            "Pass B: дублирующиеся / пропущенные маркеры",
            f"{metrics_a['pass_b']['duplicate_marker_count']} / "
            f"{metrics_a['pass_b']['missing_marker_count']}",
            f"{metrics_b['pass_b']['duplicate_marker_count']} / "
            f"{metrics_b['pass_b']['missing_marker_count']}",
        ),
    ]
    for label, val_a, val_b in metric_rows:
        lines.append(f"| {label} | {val_a} | {val_b} |")

    lines.append("")
    return "\n".join(lines)


def build_synthetic_demo_pair(output_dir: Path) -> dict[str, Any]:
    """Построить воспроизводимый синтетический пример слепого сравнения для отладки формата.

    Пример намеренно включает:
    - разные границы разделов у двух прогонов на одном транскрипте;
    - пропуск конкретного числового примера в одном кандидате;
    - искажение смысла (потеря отрицания «не гарантирует») в том же кандидате;
    - раздельную оценку привязки, видимого размещения, галереи раздела и приложения.
    """
    srt_text = "\n\n".join(
        [
            "1\n00:00:00,000 --> 00:00:40,000\n"
            "Сегодня разберём протокол Raft и границы применимости слабой согласованности.",
            "2\n00:00:40,000 --> 00:01:30,000\n"
            "Диего Онгаро и Джон Аустерхаут сформулировали Raft как понятную замену Paxos.",
            "3\n00:01:30,000 --> 00:02:20,000\n"
            "Для кворума из N = 5 узлов требуется подтверждение минимум от 3 узлов.",
            "4\n00:02:20,000 --> 00:03:10,000\n"
            "Рассмотрим пример: кластер из 5 узлов теряет 2 узла в зоне A, "
            "но 3 оставшихся узла продолжают принимать запись.",
            "5\n00:03:10,000 --> 00:04:00,000\n"
            "Если падает третий узел, кворума больше нет и запись останавливается.",
            "6\n00:04:00,000 --> 00:04:50,000\n"
            "Важно: асинхронная репликация НЕ гарантирует сохранность "
            "последней подтверждённой транзакции при аварии мастера.",
            "7\n00:04:50,000 --> 00:05:40,000\n"
            "В таблице на слайде 3 сведены задержки и RPO для синхронного и асинхронного режимов.",
            "8\n00:05:40,000 --> 00:06:30,000\n"
            "На слайде 4 показана схема выбора лидера с таймером 150–300 миллисекунд.",
        ]
    )
    srt_hash = hashlib.sha256(srt_text.encode("utf-8")).hexdigest()
    deck_hash = hashlib.sha256(b"synthetic-raft-deck-v1").hexdigest()
    source_hashes = {"transcript.srt": srt_hash, "slides.pdf": deck_hash}

    # Прогон 1 (baseline): 3 раздела.
    run_left = {
        "source_hashes": source_hashes,
        "transcript_srt": srt_text,
        "note_md": (
            "<!-- run_id: synthetic-baseline-3sec model: unknown -->\n"
            "# Протокол Raft и репликация\n\n"
            "## Введение и кворум\n"
            "Диего Онгаро и Джон Аустерхаут предложили Raft. Для N = 5 кворум равен 3.\n"
            "<!-- slide:1 -->\n\n"
            "## Пример отказа двух узлов\n"
            "В кластере из 5 узлов потеря 2 узлов в зоне A не останавливает запись, "
            "а потеря третьего узла лишает кворума.\n"
            "<!-- slide:2 -->\n\n"
            "## Асинхронная репликация и выбор лидера\n"
            "Асинхронная репликация не гарантирует сохранность последней транзакции "
            "при аварии мастера. Выбор лидера использует таймер 150–300 мс.\n"
            "<!-- slide:4 -->\n"
        ),
        "structure": {
            "source": {"title": "Synthetic Raft", "kind": "audio", "duration": "00:06:30"},
            "sections": [
                {
                    "title": "Протокол Raft",
                    "subtopics": [
                        {
                            "title": "Введение и кворум",
                            "media": {"start": "00:00:00", "end": "00:02:20"},
                            "slide_nums": [1],
                            "content_md": "...",
                        },
                        {
                            "title": "Пример отказа двух узлов",
                            "media": {"start": "00:02:20", "end": "00:04:00"},
                            "slide_nums": [2],
                            "content_md": "...",
                        },
                        {
                            "title": "Асинхронная репликация и выбор лидера",
                            "media": {"start": "00:04:00", "end": "00:06:30"},
                            "slide_nums": [3, 4],
                            "content_md": "...",
                        },
                    ],
                }
            ],
        },
        "alignment_diagnostics": {
            "slides": [
                {"slide_num": 1, "status": "discussed", "location": "inline", "conf": "verified"},
                {"slide_num": 2, "status": "discussed", "location": "inline", "conf": "verified"},
                {
                    "slide_num": 3,
                    "status": "discussed",
                    "location": "section_gallery",
                    "conf": "probable",
                },
                {"slide_num": 4, "status": "discussed", "location": "inline", "conf": "verified"},
                {
                    "slide_num": 5,
                    "status": "unmentioned",
                    "location": "appendix",
                    "conf": "unresolved",
                },
            ]
        },
        "metadata": {
            "run_id": "synthetic-baseline-3sec",
            "revision": "synthetic-demo",
            "mode": "document_pdf",
            "models": UNKNOWN,
            "settings": {"section_granularity": "3_sections"},
        },
    }

    # Прогон 2 (candidate): 2 раздела (иные границы!), пропуск примера, потеря отрицания,
    # и дефекты Pass B (слайд 3: верная привязка, но сломанное видимое размещение;
    # слайд 4: ложно отправлен в приложение).
    run_right = {
        "source_hashes": source_hashes,
        "transcript_srt": srt_text,
        "note_md": (
            "<!-- run_id: synthetic-candidate-2sec model: unknown -->\n"
            "# Протокол Raft и репликация\n\n"
            "## Кворум в Raft\n"
            "Диего Онгаро и Джон Аустерхаут предложили Raft. Для N = 5 кворум равен 3.\n"
            "<!-- slide:1 -->\n\n"
            "## Репликация и таймеры\n"
            "Асинхронная репликация гарантирует сохранность последней транзакции "
            "при аварии мастера. Выбор лидера использует таймер 150–300 мс.\n"
        ),
        "structure": {
            "source": {"title": "Synthetic Raft", "kind": "audio", "duration": "00:06:30"},
            "sections": [
                {
                    "title": "Протокол Raft",
                    "subtopics": [
                        {
                            "title": "Кворум в Raft",
                            "media": {"start": "00:00:00", "end": "00:03:10"},
                            "slide_nums": [1, 2],
                            "content_md": "...",
                        },
                        {
                            "title": "Репликация и таймеры",
                            "media": {"start": "00:03:10", "end": "00:06:30"},
                            "slide_nums": [3],
                            "content_md": "...",
                        },
                    ],
                }
            ],
        },
        "alignment_diagnostics": {
            "slides": [
                {"slide_num": 1, "status": "discussed", "location": "inline", "conf": "verified"},
                {"slide_num": 2, "status": "discussed", "location": "inline", "conf": "verified"},
                {
                    "slide_num": 3,
                    "status": "discussed",
                    "location": "omitted",
                    "conf": "probable",
                },
                {
                    "slide_num": 4,
                    "status": "unmentioned",
                    "location": "appendix",
                    "conf": "unresolved",
                },
                {
                    "slide_num": 5,
                    "status": "unmentioned",
                    "location": "appendix",
                    "conf": "unresolved",
                },
            ]
        },
        "metadata": {
            "run_id": "synthetic-candidate-2sec",
            "revision": "synthetic-demo",
            "mode": "document_pdf",
            "models": UNKNOWN,
            "settings": {"section_granularity": "2_sections"},
        },
    }

    segment_specs = [
        {"segment_id": "seg-01", "label": "Введение и формула кворума", "start_s": 0, "end_s": 140},
        {
            "segment_id": "seg-02",
            "label": "Пример отказа 2 из 5 узлов",
            "start_s": 140,
            "end_s": 240,
        },
        {
            "segment_id": "seg-03",
            "label": "Отрицание про асинхронную репликацию",
            "start_s": 240,
            "end_s": 290,
        },
        {
            "segment_id": "seg-04",
            "label": "Таблица RPO и выбор лидера",
            "start_s": 290,
            "end_s": 390,
        },
    ]

    bundle = prepare_blind_pair(
        lecture_id="synthetic-raft-debug-pair",
        run_left=run_left,
        run_right=run_right,
        output_dir=output_dir,
        seed=0,
        segment_specs=segment_specs,
    )

    blinding_key = json.loads(bundle["blinding_key"].read_text(encoding="utf-8"))
    defect_candidate: Literal["candidate_A", "candidate_B"] = (
        "candidate_A"
        if blinding_key["mapping"]["candidate_A"]["run_id"] == "synthetic-candidate-2sec"
        else "candidate_B"
    )
    clean_candidate: Literal["candidate_A", "candidate_B"] = (
        "candidate_B" if defect_candidate == "candidate_A" else "candidate_A"
    )

    segments = [
        SpeechSegmentComparison.model_validate(item)
        for item in json.loads((bundle["pass_a"] / "speech_segments.json").read_text("utf-8"))
    ]

    audit = BlindAuditInput(
        lecture_id="synthetic-raft-debug-pair",
        source_hashes=source_hashes,
        is_debug_example=True,
        debug_disclaimer=(
            "Синтетический пример для отладки протокола слепого сравнения и проверки расчёта "
            "метрик. Не использовать как подтверждение качества какой-либо модели."
        ),
        pass_a_completed_before_pass_b=True,
        speech_segments=segments,
        pass_a_findings=[
            PassAContentFinding(
                segment_id="seg-02",
                candidate=defect_candidate,
                defect_type="omitted_example",
                severity="major",
                cue_range="4–5 (00:02:20–00:04:00)",
                transcript_quote=(
                    "Рассмотрим пример: кластер из 5 узлов теряет 2 узла в зоне A, "
                    "но 3 оставшихся узла продолжают принимать запись. Если падает третий узел, "
                    "кворума больше нет и запись останавливается."
                ),
                note_quote="(пример с отказом 2 и 3 узлов в зоне A полностью отсутствует)",
                expected_content=(
                    "Сохранить конкретный пример с кластером из 5 узлов, потерей 2 узлов в зоне A "
                    "и остановкой записи при отказе 3-го узла."
                ),
                reader_impact="Читатель теряет практический разбор границы отказоустойчивости.",
            ),
            PassAContentFinding(
                segment_id="seg-03",
                candidate=defect_candidate,
                defect_type="meaning_distortion",
                severity="critical",
                cue_range="6 (00:04:00–00:04:50)",
                transcript_quote=(
                    "Важно: асинхронная репликация НЕ гарантирует сохранность "
                    "последней подтверждённой транзакции при аварии мастера."
                ),
                note_quote=(
                    "Асинхронная репликация гарантирует сохранность последней транзакции "
                    "при аварии мастера."
                ),
                expected_content=(
                    "Сохранить отрицание: асинхронная репликация НЕ гарантирует сохранность "
                    "последней подтверждённой транзакции при аварии мастера."
                ),
                reader_impact="Прямое искажение смысла на противоположный (потеря отрицания).",
            ),
        ],
        pass_b_slide_rows=[
            # Clean candidate rows
            PassBSlideAuditRow(
                slide_num=1,
                role="title",
                pass_a_discussion_status="discussed",
                candidate=clean_candidate,
                predicted_status="discussed",
                semantic_binding_verdict="correct",
                visible_placement_verdict="correct",
                rendered_location="inline",
                confidence="verified",
                evidence_strength="direct",
                evidence="Титульный слайд в начале введения (cue 1–2).",
            ),
            PassBSlideAuditRow(
                slide_num=2,
                role="visual_example",
                pass_a_discussion_status="discussed",
                candidate=clean_candidate,
                predicted_status="discussed",
                semantic_binding_verdict="correct",
                visible_placement_verdict="correct",
                rendered_location="inline",
                confidence="verified",
                evidence_strength="direct",
                evidence="Схема отказа 2 из 5 узлов рядом с примером (cue 4–5).",
            ),
            PassBSlideAuditRow(
                slide_num=3,
                role="reference_or_table",
                pass_a_discussion_status="discussed",
                candidate=clean_candidate,
                predicted_status="discussed",
                semantic_binding_verdict="correct",
                visible_placement_verdict="correct",
                rendered_location="section_gallery",
                confidence="probable",
                evidence_strength="composite",
                evidence="Справочная таблица RPO корректно размещена в галерее раздела (cue 7).",
            ),
            PassBSlideAuditRow(
                slide_num=4,
                role="content",
                pass_a_discussion_status="discussed",
                candidate=clean_candidate,
                predicted_status="discussed",
                semantic_binding_verdict="correct",
                visible_placement_verdict="correct",
                rendered_location="inline",
                confidence="verified",
                evidence_strength="direct",
                evidence="Схема выбора лидера 150–300 мс размещена inline (cue 8).",
            ),
            PassBSlideAuditRow(
                slide_num=5,
                role="appendix",
                pass_a_discussion_status="unmentioned",
                candidate=clean_candidate,
                predicted_status="unmentioned",
                semantic_binding_verdict="unknown",
                visible_placement_verdict="correct",
                rendered_location="appendix",
                confidence="unresolved",
                evidence_strength="unrelated",
                evidence="Неупомянутый дополнительный слайд корректно вынесен в приложение.",
            ),
            # Defect candidate rows
            PassBSlideAuditRow(
                slide_num=1,
                role="title",
                pass_a_discussion_status="discussed",
                candidate=defect_candidate,
                predicted_status="discussed",
                semantic_binding_verdict="correct",
                visible_placement_verdict="correct",
                rendered_location="inline",
                confidence="verified",
                evidence_strength="direct",
                evidence="Титульный слайд в начале введения (cue 1–2).",
            ),
            PassBSlideAuditRow(
                slide_num=2,
                role="visual_example",
                pass_a_discussion_status="discussed",
                candidate=defect_candidate,
                predicted_status="discussed",
                semantic_binding_verdict="reasonable_range",
                visible_placement_verdict="incorrect",
                rendered_location="omitted",
                confidence="verified",
                evidence_strength="broad_topic_only",
                missing_marker=True,
                evidence="Привязан к укрупнённому разделу, но маркер в тексте отсутствует.",
            ),
            PassBSlideAuditRow(
                slide_num=3,
                role="reference_or_table",
                pass_a_discussion_status="discussed",
                candidate=defect_candidate,
                predicted_status="discussed",
                semantic_binding_verdict="correct",
                visible_placement_verdict="incorrect",
                rendered_location="omitted",
                confidence="probable",
                evidence_strength="composite",
                missing_marker=True,
                evidence=(
                    "Смысловая привязка к разделу верна, но слайд не отрендерен ни inline, "
                    "ни в галерее раздела."
                ),
            ),
            PassBSlideAuditRow(
                slide_num=4,
                role="content",
                pass_a_discussion_status="discussed",
                candidate=defect_candidate,
                predicted_status="unmentioned",
                semantic_binding_verdict="incorrect",
                visible_placement_verdict="incorrect",
                rendered_location="appendix",
                confidence="unresolved",
                evidence_strength="unrelated",
                evidence=(
                    "Ложный пропуск (appendix FP): слайд 4 прямо обсуждается в cue 8 "
                    "(таймер 150–300 мс), но отправлен в приложение."
                ),
            ),
            PassBSlideAuditRow(
                slide_num=5,
                role="appendix",
                pass_a_discussion_status="unmentioned",
                candidate=defect_candidate,
                predicted_status="unmentioned",
                semantic_binding_verdict="unknown",
                visible_placement_verdict="correct",
                rendered_location="appendix",
                confidence="unresolved",
                evidence_strength="unrelated",
                evidence="Неупомянутый дополнительный слайд корректно вынесен в приложение.",
            ),
        ],
        missing_measurements=["models", "generation_wall_time_s", "input_tokens", "http_attempts"],
    )

    audit_path = output_dir / "audit_input.json"
    audit_path.write_text(audit.model_dump_json(indent=2), encoding="utf-8")

    report_md = render_blind_comparison_report(audit)
    report_path = output_dir / "blind_comparison_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    return {
        "bundle": bundle,
        "audit_path": audit_path,
        "report_path": report_path,
        "report_md": report_md,
    }
