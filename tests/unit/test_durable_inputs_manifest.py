from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from lecturelog.domain.durable_inputs import (
    INPUT_MANIFEST_VERSION,
    StoredArtifactRef,
    TaskInputManifest,
    VideoUrlDescriptor,
    captured_video_key,
    deck_input_key,
    media_input_key,
    safe_input_filename,
    sanitize_video_url,
    task_artifacts_prefix,
    video_source_descriptor_key,
)
from lecturelog.domain.models import Task
from lecturelog.infrastructure.persistence.orm import Base, row_to_task, task_to_row
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository


def test_sanitize_video_url_strips_userinfo_query_and_fragment():
    raw = "https://alice:s3cr3t@CDN.Example.com:443/path/lecture.mp4?token=abc&X-Amz-Signature=deadbeef#t=12"
    safe = sanitize_video_url(raw)
    assert safe == "https://cdn.example.com/path/lecture.mp4"
    assert "alice" not in safe
    assert "s3cr3t" not in safe
    assert "token" not in safe
    assert "deadbeef" not in safe
    assert "#t=" not in safe


def test_sanitize_video_url_preserves_non_default_port():
    raw = "http://media.local:8080/v/1?sig=secret"
    assert sanitize_video_url(raw) == "http://media.local:8080/v/1"


def test_safe_input_filename_prevents_path_traversal():
    assert safe_input_filename("../../etc/passwd", default="media.bin") == "passwd"
    assert safe_input_filename(r"C:\tmp\slides.pptx", default="slides.bin") == "slides.pptx"
    assert safe_input_filename("", default="media.bin") == "media.bin"
    assert safe_input_filename("..", default="media.bin") == "media.bin"


def test_storage_keys_are_isolated_from_results_and_uploads():
    tid = "a" * 32
    assert task_artifacts_prefix(tid) == f"tasks/{tid}/"
    assert media_input_key(tid, "lec.mp3") == f"tasks/{tid}/inputs/media/lec.mp3"
    assert captured_video_key(tid, "video.mp4") == f"tasks/{tid}/inputs/captured/video.mp4"
    assert deck_input_key(tid, "deck.pdf") == f"tasks/{tid}/inputs/deck/deck.pdf"
    assert video_source_descriptor_key(tid) == f"tasks/{tid}/inputs/source/video-url.json"
    for key in (
        media_input_key(tid, "lec.mp3"),
        captured_video_key(tid, "video.mp4"),
        deck_input_key(tid, "deck.pdf"),
        video_source_descriptor_key(tid),
    ):
        assert not key.startswith("results/")
        assert not key.startswith("results-tmp/")
        assert not key.startswith("uploads/")


def test_manifest_diagnostic_dict_omits_secrets_keys_and_hashes():
    manifest = TaskInputManifest(
        source_kind="video_url",
        media_kind="video",
        slides_mode="document",
        no_slides=False,
        deck_artifact=StoredArtifactRef(
            key="tasks/t1/inputs/deck/slides.pdf",
            filename="slides.pdf",
            sha256="b" * 64,
            size_bytes=512,
        ),
        original_s3_key="uploads/u1/secret-name.mp4",
        video_source=VideoUrlDescriptor(
            safe_url="https://cdn.example.com/lecture.mp4",
            url_kind="generic",
            url_sha256="c" * 64,
            descriptor_artifact=StoredArtifactRef(
                key="tasks/t1/inputs/source/video-url.json",
                filename="video-url.json",
                sha256="d" * 64,
                size_bytes=80,
            ),
        ),
    )
    diag = manifest.diagnostic_dict()
    serialized = str(diag)
    assert diag["schema_version"] == INPUT_MANIFEST_VERSION
    assert diag["source_kind"] == "video_url"
    assert diag["slides_mode"] == "document"
    assert diag["safe_video_url"] == "https://cdn.example.com/lecture.mp4"
    assert "b" * 64 not in serialized
    assert "c" * 64 not in serialized
    assert "d" * 64 not in serialized
    assert "tasks/t1/" not in serialized
    assert "uploads/u1/" not in serialized


def test_orm_round_trip_preserves_input_manifest_and_null_legacy():
    manifest = TaskInputManifest(
        source_kind="audio",
        media_kind="audio",
        slides_mode="none",
        no_slides=False,
        media_artifact=StoredArtifactRef(
            key="tasks/t1/inputs/media/a.mp3",
            filename="a.mp3",
            sha256="e" * 64,
            size_bytes=12,
        ),
    ).model_dump(mode="json")
    task = Task(task_id="t1", source_kind="audio", input_manifest=manifest)
    restored = row_to_task(task_to_row(task))
    assert restored.input_manifest == manifest

    legacy = Task(task_id="old", source_kind="audio")
    assert row_to_task(task_to_row(legacy)).input_manifest is None


@pytest.mark.asyncio
async def test_repository_persists_and_updates_input_manifest():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    repo = PostgresTaskRepository(session_factory=factory)
    try:
        initial = TaskInputManifest(
            source_kind="video_url",
            media_kind="video",
            slides_mode="video_frames",
            no_slides=False,
        ).model_dump(mode="json")
        task = Task(task_id="v1", source_kind="video_url", input_manifest=initial)
        await repo.create(task)
        fetched = await repo.get("v1")
        assert fetched is not None
        assert fetched.input_manifest == initial

        updated_manifest = dict(initial)
        updated_manifest["media_artifact"] = StoredArtifactRef(
            key="tasks/v1/inputs/captured/video.mp4",
            filename="video.mp4",
            sha256="f" * 64,
            size_bytes=1024,
        ).model_dump(mode="json")
        fetched.input_manifest = updated_manifest
        await repo.update(fetched)

        reloaded = await repo.get("v1")
        assert reloaded is not None
        assert reloaded.input_manifest["media_artifact"]["sha256"] == "f" * 64
    finally:
        await engine.dispose()
