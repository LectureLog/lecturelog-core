from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path

import aioboto3
import httpx
import pytest
from aiobotocore.config import AioConfig
from sqlalchemy import text

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.durable_inputs import TaskInputStore
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.exceptions import InputIntegrityError
from lecturelog.domain.media_source import AudioSource, VideoFileSource, VideoUrlSource
from lecturelog.infrastructure.persistence.engine import make_engine, make_session_factory
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from lecturelog.infrastructure.storage.s3_storage import S3Storage

_REQUIRED_ENV = (
    "TEST_PG_URL",
    "TEST_MINIO_ENDPOINT",
    "TEST_MINIO_ACCESS_KEY",
    "TEST_MINIO_SECRET_KEY",
    "TEST_MINIO_BUCKET",
)


def _missing_env() -> list[str]:
    return [name for name in _REQUIRED_ENV if not os.environ.get(name)]


pytestmark = [
    pytest.mark.skipif(
        bool(_missing_env()),
        reason="PG+MinIO integration test requires TEST_PG_URL and TEST_MINIO_* env vars",
    ),
    pytest.mark.asyncio,
]


class _RecordingWorker:
    def __init__(self) -> None:
        self.jobs = []

    async def enqueue(self, job) -> None:
        self.jobs.append(job)


def _dummy_frames_factory(video_path: Path, output_dir: Path):
    return ("frames_provider", video_path, output_dir)


async def _ensure_bucket(*, endpoint: str, access_key: str, secret_key: str, bucket: str) -> None:
    session = aioboto3.Session()
    cfg = AioConfig(signature_version="s3v4", s3={"addressing_style": "path"})
    async with session.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="us-east-1",
        config=cfg,
    ) as client:
        existing = await client.list_buckets()
        names = {b["Name"] for b in existing.get("Buckets", [])}
        if bucket not in names:
            await client.create_bucket(Bucket=bucket)


def _run_alembic_upgrade(pg_url: str) -> None:
    env = os.environ.copy()
    env["DATABASE_URL"] = pg_url
    proc = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"alembic upgrade head failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.fixture
async def pg_minio_env(tmp_path: Path):
    pg_url = os.environ["TEST_PG_URL"]
    endpoint = os.environ["TEST_MINIO_ENDPOINT"]
    access_key = os.environ["TEST_MINIO_ACCESS_KEY"]
    secret_key = os.environ["TEST_MINIO_SECRET_KEY"]
    bucket = os.environ["TEST_MINIO_BUCKET"]

    _run_alembic_upgrade(pg_url)
    await _ensure_bucket(
        endpoint=endpoint,
        access_key=access_key,
        secret_key=secret_key,
        bucket=bucket,
    )

    engine = make_engine(pg_url)
    session_factory = make_session_factory(engine)
    repo = PostgresTaskRepository(session_factory)
    storage = S3Storage(
        internal_endpoint=endpoint,
        public_endpoint=endpoint,
        bucket=bucket,
        access_key=access_key,
        secret_key=secret_key,
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    worker = _RecordingWorker()

    app = create_app()
    app.dependency_overrides[deps.get_repository] = lambda: repo
    app.dependency_overrides[deps.get_worker] = lambda: worker
    app.dependency_overrides[deps.get_work_dir] = lambda: work_dir
    app.dependency_overrides[deps.get_storage] = lambda: storage
    app.state.repository = repo
    app.state.worker = worker
    app.state.work_dir = work_dir
    app.state.storage = storage
    app.state.llm = object()
    app.state.prompts_dir = tmp_path
    app.state.frames_provider_factory = _dummy_frames_factory

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield {
            "client": client,
            "repo": repo,
            "storage": storage,
            "work_dir": work_dir,
            "worker": worker,
            "engine": engine,
            "tmp_path": tmp_path,
        }

    await engine.dispose()


async def test_migrated_pg_reads_legacy_rows_without_input_manifest(pg_minio_env):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    storage: S3Storage = pg_minio_env["storage"]
    engine = pg_minio_env["engine"]
    tmp_path: Path = pg_minio_env["tmp_path"]

    legacy_id = f"legacy{uuid.uuid4().hex[:24]}"
    # Вставляем строку прежнего формата (без input_manifest), как до миграции 0006.
    async with engine.begin() as conn:
        await conn.execute(
            text(
                """
                INSERT INTO tasks (
                    task_id, source_kind, source_key, status, stage, progress_pct,
                    error, error_code, result_path, usage,
                    created_at, updated_at
                ) VALUES (
                    :task_id, 'audio', NULL, 'done', NULL, 100,
                    NULL, NULL, :result_path, '{}'::json,
                    NOW(), NOW()
                )
                """
            ),
            {"task_id": legacy_id, "result_path": f"results/{legacy_id}/"},
        )

    notes_file = tmp_path / "legacy_notes.md"
    notes_file.write_text("# legacy lecture notes", encoding="utf-8")
    await storage.upload_file(notes_file, f"results/{legacy_id}/output/конспект.md")

    try:
        loaded = await repo.get(legacy_id)
        assert loaded is not None
        assert loaded.input_manifest is None
        assert loaded.status == TaskStatus.DONE

        status_resp = await client.get(f"/api/v1/tasks/{legacy_id}")
        assert status_resp.status_code == 200
        status_json = status_resp.json()
        assert status_json["task_id"] == legacy_id
        assert status_json["progress_pct"] == 100
        assert status_json["result_path"] == f"results/{legacy_id}/"

        result_resp = await client.get(f"/api/v1/tasks/{legacy_id}/result")
        assert result_resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(result_resp.content)) as zf:
            assert set(zf.namelist()) == {"output/конспект.md"}
            assert zf.read("output/конспект.md") == b"# legacy lecture notes"

        url_resp = await client.get(f"/api/v1/tasks/{legacy_id}/result-url")
        assert url_resp.status_code == 200
        assert url_resp.json()["url"]
    finally:
        del_resp = await client.delete(f"/api/v1/tasks/{legacy_id}")
        assert del_resp.status_code == 204
        assert await repo.get(legacy_id) is None


async def test_all_four_intake_modes_restore_after_work_dir_loss(pg_minio_env):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    storage: S3Storage = pg_minio_env["storage"]
    work_dir: Path = pg_minio_env["work_dir"]
    tmp_path: Path = pg_minio_env["tmp_path"]
    store = TaskInputStore(storage)

    created_ids: list[str] = []
    try:
        # 1. Audio + PDF slides.
        audio_bytes = b"RIFF-audio-payload-" + uuid.uuid4().bytes
        pdf_bytes = b"%PDF-1.4\nlecture-deck-" + uuid.uuid4().bytes
        r_audio = await client.post(
            "/api/v1/tasks",
            files={
                "audio": ("lecture.mp3", audio_bytes, "audio/mpeg"),
                "slides": ("slides.pdf", pdf_bytes, "application/pdf"),
            },
        )
        assert r_audio.status_code == 200
        audio_tid = r_audio.json()["task_id"]
        created_ids.append(audio_tid)

        # 2. Video + PPTX slides.
        video_bytes = b"\x00\x00\x00\x18ftypmp42-video-" + uuid.uuid4().bytes
        pptx_bytes = b"PK\x03\x04pptx-deck-" + uuid.uuid4().bytes
        r_video_pptx = await client.post(
            "/api/v1/tasks",
            files={
                "video": ("lecture.mp4", video_bytes, "video/mp4"),
                "slides": (
                    "deck.pptx",
                    pptx_bytes,
                    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                ),
            },
        )
        assert r_video_pptx.status_code == 200
        video_pptx_tid = r_video_pptx.json()["task_id"]
        created_ids.append(video_pptx_tid)

        # 3. Video + no_slides=true и Video без слайдов (video_frames).
        r_video_no_slides = await client.post(
            "/api/v1/tasks",
            data={"no_slides": "true"},
            files={"video": ("noslides.mp4", b"video-no-slides-bytes", "video/mp4")},
        )
        assert r_video_no_slides.status_code == 200
        video_no_slides_tid = r_video_no_slides.json()["task_id"]
        created_ids.append(video_no_slides_tid)

        r_video_frames = await client.post(
            "/api/v1/tasks",
            files={"video": ("frames.mp4", b"video-frames-bytes", "video/mp4")},
        )
        assert r_video_frames.status_code == 200
        video_frames_tid = r_video_frames.json()["task_id"]
        created_ids.append(video_frames_tid)

        # 4. s3_object + последующее удаление оригинала из uploads/.
        upload_uuid = uuid.uuid4().hex
        s3_key = f"uploads/{upload_uuid}/remote.mp3"
        s3_bytes = b"s3-source-audio-" + uuid.uuid4().bytes
        seed_s3 = tmp_path / "seed_s3.mp3"
        seed_s3.write_bytes(s3_bytes)
        await storage.upload_file(seed_s3, s3_key)

        r_s3 = await client.post(
            "/api/v1/tasks",
            data={"s3_key": s3_key, "media": "audio"},
        )
        assert r_s3.status_code == 200
        s3_tid = r_s3.json()["task_id"]
        created_ids.append(s3_tid)

        # Удаляем исходник в uploads/, имитируя очистку временных загрузок.
        await storage.delete_prefix(f"uploads/{upload_uuid}/")
        assert await storage.list_keys(f"uploads/{upload_uuid}/") == []

        # 5. video_url с секретными query-параметрами.
        raw_url = (
            "https://user:top-secret-pass@cdn.example.com/lectures/rec.mp4"
            "?token=SUPER_SECRET_TOKEN&sig=abc123"
        )
        r_url = await client.post("/api/v1/tasks", data={"video_url": raw_url})
        assert r_url.status_code == 200
        url_tid = r_url.json()["task_id"]
        created_ids.append(url_tid)

        url_task_pre = await repo.get(url_tid)
        assert url_task_pre is not None
        assert "top-secret-pass" not in str(url_task_pre.input_manifest)
        assert "SUPER_SECRET_TOKEN" not in str(url_task_pre.input_manifest)

        # Полная потеря локального work_dir.
        shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        # Восстановление 1: audio + PDF.
        audio_task = await repo.get(audio_tid)
        assert audio_task is not None
        restored_audio = await store.restore_inputs(
            audio_task, work_dir=work_dir, frames_provider_factory=_dummy_frames_factory
        )
        assert restored_audio.task.task_id == audio_tid
        assert restored_audio.manifest.source_kind == "audio"
        assert restored_audio.manifest.slides_mode == "document"
        assert isinstance(restored_audio.source, AudioSource)
        assert restored_audio.source.path.read_bytes() == audio_bytes
        assert restored_audio.deck_path is not None
        assert restored_audio.deck_path.read_bytes() == pdf_bytes
        assert restored_audio.slide_provider is not None
        assert restored_audio.video_slide_provider_factory is None

        # Восстановление 2: video + PPTX.
        video_pptx_task = await repo.get(video_pptx_tid)
        assert video_pptx_task is not None
        restored_vp = await store.restore_inputs(
            video_pptx_task, work_dir=work_dir, frames_provider_factory=_dummy_frames_factory
        )
        assert restored_vp.task.task_id == video_pptx_tid
        assert restored_vp.manifest.source_kind == "video_file"
        assert restored_vp.manifest.slides_mode == "document"
        assert isinstance(restored_vp.source, VideoFileSource)
        assert restored_vp.source.path.read_bytes() == video_bytes
        assert restored_vp.deck_path is not None
        assert restored_vp.deck_path.read_bytes() == pptx_bytes
        assert restored_vp.slide_provider is not None

        # Восстановление 3a: video + no_slides=true.
        vns_task = await repo.get(video_no_slides_tid)
        assert vns_task is not None
        restored_vns = await store.restore_inputs(
            vns_task, work_dir=work_dir, frames_provider_factory=_dummy_frames_factory
        )
        assert restored_vns.manifest.no_slides is True
        assert restored_vns.manifest.slides_mode == "disabled"
        assert restored_vns.slide_provider is None
        assert restored_vns.video_slide_provider_factory is None

        # Восстановление 3b: video без слайдов -> video_frames.
        vf_task = await repo.get(video_frames_tid)
        assert vf_task is not None
        restored_vf = await store.restore_inputs(
            vf_task, work_dir=work_dir, frames_provider_factory=_dummy_frames_factory
        )
        assert restored_vf.manifest.slides_mode == "video_frames"
        assert restored_vf.video_slide_provider_factory is _dummy_frames_factory

        # Восстановление 4: s3_object после удаления оригинала из uploads/.
        s3_task = await repo.get(s3_tid)
        assert s3_task is not None
        restored_s3 = await store.restore_inputs(
            s3_task, work_dir=work_dir, frames_provider_factory=_dummy_frames_factory
        )
        assert restored_s3.task.task_id == s3_tid
        assert restored_s3.manifest.source_kind == "s3_object"
        assert isinstance(restored_s3.source, AudioSource)
        assert restored_s3.source.path.read_bytes() == s3_bytes

        # Восстановление 5a: video_url до фиксации видео -> исходный URL из защищённого дескриптора.
        restored_url_pre = await store.restore_inputs(
            url_task_pre, work_dir=work_dir, frames_provider_factory=_dummy_frames_factory
        )
        assert isinstance(restored_url_pre.source, VideoUrlSource)
        assert restored_url_pre.source.url == raw_url

        # Фиксация скачанного видео по ссылке до первой генерации + повторная потеря work_dir.
        captured_bytes = b"captured-url-video-bytes-" + uuid.uuid4().bytes
        captured_local = tmp_path / "captured.mp4"
        captured_local.write_bytes(captured_bytes)
        await store.capture_video_url_media(url_task_pre, captured_local)
        await repo.update(url_task_pre)

        # Попытка подменить уже зафиксированный вход другой записью должна отклоняться.
        tampered_local = tmp_path / "tampered.mp4"
        tampered_local.write_bytes(b"different-recording")
        with pytest.raises(InputIntegrityError):
            await store.capture_video_url_media(url_task_pre, tampered_local)

        shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        # Восстановление 5b: после фиксации используется VideoFileSource без повторного скачивания.
        url_task_post = await repo.get(url_tid)
        assert url_task_post is not None
        restored_url_post = await store.restore_inputs(
            url_task_post, work_dir=work_dir, frames_provider_factory=_dummy_frames_factory
        )
        assert restored_url_post.task.task_id == url_tid
        assert isinstance(restored_url_post.source, VideoFileSource)
        assert restored_url_post.source.path.read_bytes() == captured_bytes
    finally:
        for tid in created_ids:
            await client.delete(f"/api/v1/tasks/{tid}")


async def test_isolation_result_boundary_and_delete_cleanup_on_pg_minio(pg_minio_env):
    client: httpx.AsyncClient = pg_minio_env["client"]
    repo: PostgresTaskRepository = pg_minio_env["repo"]
    storage: S3Storage = pg_minio_env["storage"]
    work_dir: Path = pg_minio_env["work_dir"]
    tmp_path: Path = pg_minio_env["tmp_path"]
    store = TaskInputStore(storage)

    identical_audio = b"same-audio-content-across-tasks"
    identical_pdf = b"%PDF-1.4 same-slides-content"

    r1 = await client.post(
        "/api/v1/tasks",
        files={
            "audio": ("same.mp3", identical_audio, "audio/mpeg"),
            "slides": ("same.pdf", identical_pdf, "application/pdf"),
        },
    )
    r2 = await client.post(
        "/api/v1/tasks",
        files={
            "audio": ("same.mp3", identical_audio, "audio/mpeg"),
            "slides": ("same.pdf", identical_pdf, "application/pdf"),
        },
    )
    assert r1.status_code == 200
    assert r2.status_code == 200
    tid1 = r1.json()["task_id"]
    tid2 = r2.json()["task_id"]
    assert tid1 != tid2

    try:
        t1 = await repo.get(tid1)
        t2 = await repo.get(tid2)
        assert t1 is not None and t2 is not None
        key1 = t1.input_manifest["media_artifact"]["key"]
        key2 = t2.input_manifest["media_artifact"]["key"]
        assert key1 != key2
        assert key1.startswith(f"tasks/{tid1}/inputs/")
        assert key2.startswith(f"tasks/{tid2}/inputs/")

        # До публикации результата промежуточные входы не выдаются через /result и /result-url.
        assert (await client.get(f"/api/v1/tasks/{tid1}/result")).status_code == 404
        assert (await client.get(f"/api/v1/tasks/{tid1}/result-url")).status_code == 404

        status_body = (await client.get(f"/api/v1/tasks/{tid1}")).json()
        assert "input_manifest" not in status_body
        assert f"tasks/{tid1}/" not in str(status_body)

        # Публикуем результат для tid1 и проверяем, что ZIP содержит только results/<tid1>/.
        result_file = tmp_path / "res_notes.md"
        result_file.write_text("# published summary", encoding="utf-8")
        await storage.upload_file(result_file, f"results/{tid1}/output/конспект.md")
        t1.status = TaskStatus.DONE
        t1.result_path = f"results/{tid1}/"
        await repo.update(t1)

        res_zip = await client.get(f"/api/v1/tasks/{tid1}/result")
        assert res_zip.status_code == 200
        with zipfile.ZipFile(io.BytesIO(res_zip.content)) as zf:
            names = set(zf.namelist())
        assert names == {"output/конспект.md"}
        assert all("inputs" not in n and "same.mp3" not in n and "same.pdf" not in n for n in names)

        # Удаляем tid1: чистятся БД, results/<tid1>/ и tasks/<tid1>/, но tid2 полностью цела.
        del1 = await client.delete(f"/api/v1/tasks/{tid1}")
        assert del1.status_code == 204
        assert await repo.get(tid1) is None
        assert await storage.list_keys(f"tasks/{tid1}/") == []
        assert await storage.list_keys(f"results/{tid1}/") == []
        assert await storage.list_keys(f"results-tmp/{tid1}/") == []

        # Задача tid2 не затронута и полностью восстанавливается после потери work_dir.
        shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        t2_fresh = await repo.get(tid2)
        assert t2_fresh is not None
        restored_t2 = await store.restore_inputs(t2_fresh, work_dir=work_dir)
        assert restored_t2.task.task_id == tid2
        assert isinstance(restored_t2.source, AudioSource)
        assert restored_t2.source.path.read_bytes() == identical_audio
        assert restored_t2.deck_path is not None
        assert restored_t2.deck_path.read_bytes() == identical_pdf
    finally:
        await client.delete(f"/api/v1/tasks/{tid1}")
        await client.delete(f"/api/v1/tasks/{tid2}")
        assert await storage.list_keys(f"tasks/{tid2}/") == []
