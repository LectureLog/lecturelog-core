from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from lecturelog.benchmarks.quality_baseline import (
    UNKNOWN,
    BaselineManifest,
    BlindAuditInput,
    InputArtifact,
    LectureEntry,
    PassAContentFinding,
    PassBSlideAuditRow,
    RunMetadata,
    SpeechSegmentComparison,
    align_notes_by_speech_segments,
    build_synthetic_demo_pair,
    compute_candidate_metrics,
    compute_coverage_summary,
    prepare_blind_pair,
    render_blind_comparison_report,
    sha256_file,
    validate_manifest,
)


def _sample_manifest(tmp_path: Path) -> tuple[BaselineManifest, Path]:
    media = tmp_path / "development" / "dev-01" / "media.m4a"
    media.parent.mkdir(parents=True, exist_ok=True)
    media.write_bytes(b"audio-bytes")

    val_pdf = tmp_path / "validation" / "val-01" / "slides.pdf"
    val_pdf.parent.mkdir(parents=True, exist_ok=True)
    val_pdf.write_bytes(b"%PDF-1.4 sample")

    val_pptx = tmp_path / "validation" / "val-02" / "slides.pptx"
    val_pptx.parent.mkdir(parents=True, exist_ok=True)
    val_pptx.write_bytes(b"PK\x03\x04 sample pptx")

    manifest = BaselineManifest(
        created_at="2026-12-15T12:00:00Z",
        dataset_root_note="/external/dataset",
        holdout_policy="holdout untouched",
        excluded_holdout_refs=["compilers-riscv", "db-2026-10-07"],
        lectures=[
            LectureEntry(
                lecture_id="dev-01-narrative",
                split="development",
                title="Лекция по истории",
                lecturer="Лектор А",
                source_origin="open-youtube",
                language="ru",
                duration_s=1800,
                modality="audio_only",
                coverage_tags=["narrative_speech", "numbers", "negations", "proper_names"],
                inputs=[
                    InputArtifact(
                        role="audio",
                        relative_path="development/dev-01/media.m4a",
                        sha256=sha256_file(media),
                        size_bytes=media.stat().st_size,
                    )
                ],
                saved_runs=[RunMetadata(run_id="r1", mode="audio_only")],
            ),
            LectureEntry(
                lecture_id="val-01-pdf",
                split="validation",
                title="Базы данных",
                lecturer="Лектор Б",
                source_origin="open-university",
                language="en",
                duration_s=3600,
                modality="video_with_deck_pdf",
                coverage_tags=["technical_speech", "formulas", "asr_errors"],
                inputs=[
                    InputArtifact(
                        role="slides_pdf",
                        relative_path="validation/val-01/slides.pdf",
                        sha256=sha256_file(val_pdf),
                        size_bytes=val_pdf.stat().st_size,
                    )
                ],
                locked_at="2026-12-15T12:00:00Z",
            ),
            LectureEntry(
                lecture_id="val-02-pptx",
                split="validation",
                title="Введение в C",
                lecturer="Лектор В",
                source_origin="open-university",
                language="en",
                duration_s=4200,
                modality="document_pptx",
                coverage_tags=["technical_speech", "numbers"],
                inputs=[
                    InputArtifact(
                        role="slides_pptx",
                        relative_path="validation/val-02/slides.pptx",
                        sha256=sha256_file(val_pptx),
                        size_bytes=val_pptx.stat().st_size,
                    )
                ],
                locked_at="2026-12-15T12:00:00Z",
            ),
        ],
    )
    return manifest, tmp_path


def test_manifest_validation_and_coverage_summary(tmp_path: Path) -> None:
    manifest, root = _sample_manifest(tmp_path)
    assert validate_manifest(manifest, dataset_root=root) == []

    # Пропущенные измерения в RunMetadata должны быть явно помечены unknown.
    saved_run = manifest.lectures[0].saved_runs[0]
    assert saved_run.revision == UNKNOWN
    assert saved_run.models == UNKNOWN
    assert saved_run.timings_s == UNKNOWN
    assert saved_run.usage == UNKNOWN

    coverage = compute_coverage_summary(manifest)
    assert coverage["total_lectures"] == 3
    assert coverage["splits"] == {"development": 1, "validation": 2}
    assert coverage["unique_lecturers"] == 3
    assert coverage["missing_modalities"] == []
    assert coverage["missing_tags"] == []


def test_manifest_rejects_holdout_leak_and_secrets_and_bad_hash(tmp_path: Path) -> None:
    manifest, root = _sample_manifest(tmp_path)
    manifest.lectures[0].lecture_id = "dev-compilers-riscv-leak"
    manifest.lectures[0].notes = "leaked key sk-or-v1-1234567890abcdef123456"
    manifest.lectures[1].inputs[0].sha256 = "0" * 64

    errors = validate_manifest(manifest, dataset_root=root)
    joined = "\n".join(errors)
    assert "holdout" in joined
    assert "секрета" in joined
    assert "Несовпадение SHA-256" in joined


def test_align_notes_across_differing_section_boundaries() -> None:
    srt = (
        "1\n00:00:00,000 --> 00:01:00,000\nВведение в тему.\n\n"
        "2\n00:01:00,000 --> 00:02:00,000\nОсновной пример с числом 42.\n\n"
        "3\n00:02:00,000 --> 00:03:00,000\nОграничение: алгоритм не сходится.\n"
    )
    struct_a = {
        "sections": [
            {
                "title": "Тема",
                "subtopics": [
                    {"title": "Часть 1", "media": {"start": "00:00:00", "end": "00:01:00"}},
                    {"title": "Часть 2", "media": {"start": "00:01:00", "end": "00:03:00"}},
                ],
            }
        ]
    }
    struct_b = {
        "sections": [
            {
                "title": "Тема",
                "subtopics": [
                    {"title": "Сплошной блок", "media": {"start": "00:00:00", "end": "00:02:00"}},
                    {"title": "Ограничения", "media": {"start": "00:02:00", "end": "00:03:00"}},
                ],
            }
        ]
    }

    segments = align_notes_by_speech_segments(srt, struct_a, struct_b)
    assert len(segments) == 3
    assert all(seg.boundary_differs for seg in segments)
    assert segments[1].cue_ids == [2]
    assert "Часть 2" in segments[1].candidate_a_sections[0]
    assert "Сплошной блок" in segments[1].candidate_b_sections[0]


def test_prepare_blind_pair_enforces_identical_hashes_and_strips_hints(tmp_path: Path) -> None:
    srt = "1\n00:00:00,000 --> 00:00:30,000\nТестовая реплика.\n"
    srt_hash = hashlib.sha256(srt.encode("utf-8")).hexdigest()
    struct = {
        "sections": [
            {
                "title": "T1",
                "subtopics": [
                    {"title": "S1", "media": {"start": "00:00:00", "end": "00:00:30"}},
                ],
            }
        ]
    }
    run_left = {
        "source_hashes": {"transcript.srt": srt_hash},
        "transcript_srt": srt,
        "note_md": "<!-- run_id: secret-flash model: gemini-3.8-flash -->\n# Конспект\nТекст A",
        "structure": struct,
        "alignment_diagnostics": {"slides": [{"slide_num": 1, "conf": "verified"}]},
        "metadata": {"run_id": "left", "models": {"section": "gemini-3.8-flash"}},
    }
    run_right = {
        "source_hashes": {"transcript.srt": srt_hash},
        "transcript_srt": srt,
        "note_md": "<!-- run_id: secret-lite model: gemini-3.5-flash-lite -->\n# Конспект\nТекст B",
        "structure": struct,
        "alignment_diagnostics": {"slides": [{"slide_num": 1, "conf": "probable"}]},
        "metadata": {"run_id": "right", "models": {"section": "gemini-3.5-flash-lite"}},
    }

    bundle = prepare_blind_pair(
        lecture_id="lec-1",
        run_left=run_left,
        run_right=run_right,
        output_dir=tmp_path,
        seed=7,
    )

    note_a = (bundle["pass_a"] / "candidate_A_note.md").read_text(encoding="utf-8")
    note_b = (bundle["pass_a"] / "candidate_B_note.md").read_text(encoding="utf-8")
    assert "gemini-3.8-flash" not in note_a
    assert "gemini-3.5-flash-lite" not in note_b
    assert "secret-flash" not in note_a
    assert (bundle["pass_b_diagnostics"] / "candidate_A_diagnostics.json").is_file()
    assert bundle["blinding_key"].parent == tmp_path

    # Несовпадение контрольных сумм должно блокировать слепое сравнение.
    run_right_bad = {**run_right, "source_hashes": {"transcript.srt": "f" * 64}}
    with pytest.raises(ValueError, match="Контрольные суммы исходников"):
        prepare_blind_pair(
            lecture_id="lec-1",
            run_left=run_left,
            run_right=run_right_bad,
            output_dir=tmp_path / "bad",
        )


def test_synthetic_demo_pair_reports_omitted_example_distortion_and_pass_b_separation(
    tmp_path: Path,
) -> None:
    demo = build_synthetic_demo_pair(tmp_path / "demo")
    report = demo["report_md"]

    # Явное предупреждение, что отладочный пример не является подтверждением качества модели.
    assert "ВНИМАНИЕ (отладочный пример)" in report
    assert "Не использовать как подтверждение качества какой-либо модели" in report

    # Разные границы разделов отражены в таблице Pass A.
    assert "## 2. Pass A — Сопоставление по участкам речи" in report
    assert "| да |" in report

    # Зафиксированы оба дефекта (пропуск примера и искажение смысла) с участками и репликами.
    assert "omitted_example" in report
    assert "meaning_distortion" in report
    assert "seg-02" in report
    assert "seg-03" in report
    assert "НЕ гарантирует сохранность" in report

    # Pass B разделяет привязку, видимое размещение, галереи и приложение, и печатает дроби.
    assert "## 3. Pass B — Раздельный аудит привязки" in report
    assert "section_gallery" in report
    assert "appendix" in report
    assert "исключено unknown:" in report

    # Проверка метрик напрямую по сохранённому audit_input.json.
    audit = BlindAuditInput.model_validate_json(demo["audit_path"].read_text(encoding="utf-8"))
    blinding_key = json.loads(demo["bundle"]["blinding_key"].read_text(encoding="utf-8"))
    defect_cand = (
        "candidate_A"
        if blinding_key["mapping"]["candidate_A"]["run_id"] == "synthetic-candidate-2sec"
        else "candidate_B"
    )
    clean_cand = "candidate_B" if defect_cand == "candidate_A" else "candidate_A"

    clean_m = compute_candidate_metrics(audit, clean_cand)
    defect_m = compute_candidate_metrics(audit, defect_cand)

    assert clean_m["pass_a"]["segments_without_omitted_examples"].numerator == 4
    assert clean_m["pass_a"]["segments_without_meaning_distortion"].numerator == 4
    assert defect_m["pass_a"]["segments_without_omitted_examples"].numerator == 3
    assert defect_m["pass_a"]["segments_without_meaning_distortion"].numerator == 3
    assert clean_m["pass_b"]["appendix_false_positive_count"] == 0
    assert defect_m["pass_b"]["appendix_false_positive_count"] == 1
    assert defect_m["pass_b"]["binding_ok_placement_wrong_count"] == 2
    assert clean_m["pass_b"]["section_gallery_accuracy"].numerator == 1
    assert clean_m["pass_b"]["section_gallery_accuracy"].denominator == 1


def test_render_report_rejects_pass_b_before_pass_a() -> None:
    audit = BlindAuditInput(
        lecture_id="bad-order",
        source_hashes={"transcript.srt": "a" * 64},
        pass_a_completed_before_pass_b=False,
        speech_segments=[
            SpeechSegmentComparison(
                segment_id="seg-01",
                label="s1",
                start_s=0.0,
                end_s=10.0,
                time_range="00:00:00–00:00:10",
                cue_ids=[1],
                transcript_excerpt="текст",
                candidate_a_sections=["S01"],
                candidate_b_sections=["S01"],
                boundary_differs=False,
            )
        ],
        pass_a_findings=[
            PassAContentFinding(
                segment_id="seg-01",
                candidate="candidate_A",
                defect_type="other",
                severity="info",
                cue_range="1",
                transcript_quote="q",
                note_quote="n",
                expected_content="e",
                reader_impact="i",
            )
        ],
        pass_b_slide_rows=[
            PassBSlideAuditRow(
                slide_num=1,
                role="title",
                pass_a_discussion_status="discussed",
                candidate="candidate_A",
                predicted_status="discussed",
                semantic_binding_verdict="correct",
                visible_placement_verdict="correct",
                rendered_location="inline",
                confidence="verified",
                evidence_strength="direct",
                evidence="ok",
            )
        ],
    )
    with pytest.raises(ValueError, match="Pass A обязан завершиться до Pass B"):
        render_blind_comparison_report(audit)
