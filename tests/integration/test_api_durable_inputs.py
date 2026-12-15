from __future__ import annotations

import io
import logging
import zipfile

from fastapi.testclient import TestClient

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.models import Task
from tests.support.fake_storage import FakeStorage


class InMemoryRepo:
    def __init__(self, *, fail_create: bool = False):
        self.tasks: dict[str, Task] = {}
        self.fail_create = fail_create

    async def create(self, task: Task) -> None:
        if self.fail_create:
            raise RuntimeError("db unavailable")
        self.tasks[task.task_id] = task

    async def get(self, tid: str) -> Task | None:
        return self.tasks.get(tid)

    async def update(self, task: Task) -> None:
        self.tasks[task.task_id] = task

    async def mark_stale_as_interrupted(self) -> int:
        return 0

    async def delete(self, tid: str) -> None:
        self.tasks.pop(tid, None)


class RecordingWorker:
    def __init__(self, *, fail_enqueue: bool = False):
        self.jobs = []
        self.fail_enqueue = fail_enqueue

    async def enqueue(self, job) -> None:
        if self.fail_enqueue:
            raise RuntimeError("worker queue full")
        self.jobs.append(job)


def _make_client(tmp_path, *, repo=None, storage=None, worker=None, frames_factory=None):
    app = create_app()
    repo = repo or InMemoryRepo()
    storage = storage or FakeStorage(public=True)
    worker = worker or RecordingWorker()
    app.dependency_overrides[deps.get_repository] = lambda: repo
    app.dependency_overrides[deps.get_worker] = lambda: worker
    app.dependency_overrides[deps.get_work_dir] = lambda: tmp_path
    app.dependency_overrides[deps.get_storage] = lambda: storage
    app.state.repository = repo
    app.state.worker = worker
    app.state.work_dir = tmp_path
    app.state.storage = storage
    app.state.llm = object()
    app.state.prompts_dir = tmp_path
    app.state.frames_provider_factory = frames_factory
    client = TestClient(app)
    client._repo = repo
    client._storage = storage
    client._worker = worker
    return client


def test_intake_storage_failure_returns_503_with_no_orphans_or_db_row(tmp_path):
    storage = FakeStorage()
    calls = {"uploads": 0}
    orig_upload = storage.upload_file

    async def fail_second_upload(local_path, key):
        calls["uploads"] += 1
        if calls["uploads"] >= 2:
            raise RuntimeError("minio write boom")
        await orig_upload(local_path, key)

    storage.upload_file = fail_second_upload
    client = _make_client(tmp_path, storage=storage)

    r = client.post(
        "/api/v1/tasks",
        files={
            "audio": ("lecture.mp3", b"audio-content", "audio/mpeg"),
            "slides": ("deck.pdf", b"%PDF-1.4 deck", "application/pdf"),
        },
    )
    assert r.status_code == 503
    assert "task_id" not in r.json()
    # Компенсирующая очистка убрала первый загруженный файл, строка БД не создана, воркер пуст.
    assert storage.objects == {}
    assert client._repo.tasks == {}
    assert client._worker.jobs == []
    assert [p for p in tmp_path.iterdir() if p.is_dir()] == []


def test_intake_db_failure_cleans_up_uploaded_storage_artifacts(tmp_path):
    storage = FakeStorage()
    repo = InMemoryRepo(fail_create=True)
    client = _make_client(tmp_path, repo=repo, storage=storage)

    r = client.post(
        "/api/v1/tasks",
        files={"video": ("lecture.mp4", b"video-bytes", "video/mp4")},
    )
    assert r.status_code == 503
    assert storage.objects == {}
    assert repo.tasks == {}
    assert client._worker.jobs == []
    assert [p for p in tmp_path.iterdir() if p.is_dir()] == []


def test_intake_enqueue_failure_rolls_back_db_and_storage(tmp_path):
    storage = FakeStorage()
    repo = InMemoryRepo()
    worker = RecordingWorker(fail_enqueue=True)
    client = _make_client(tmp_path, repo=repo, storage=storage, worker=worker)

    r = client.post(
        "/api/v1/tasks",
        files={"audio": ("lecture.mp3", b"audio-bytes", "audio/mpeg")},
    )
    assert r.status_code == 503
    assert storage.objects == {}
    assert repo.tasks == {}
    assert [p for p in tmp_path.iterdir() if p.is_dir()] == []


def test_intake_missing_s3_object_returns_400_without_creating_task(tmp_path):
    storage = FakeStorage()
    client = _make_client(tmp_path, storage=storage)

    r = client.post(
        "/api/v1/tasks",
        data={"s3_key": "uploads/ghost/missing.mp3", "media": "audio"},
    )
    assert r.status_code == 400
    assert storage.objects == {}
    assert client._repo.tasks == {}
    assert client._worker.jobs == []


def test_s3_key_cannot_reference_tasks_inputs_namespace(tmp_path):
    storage = FakeStorage()
    storage.objects["tasks/other/inputs/media/secret.mp3"] = b"private"
    client = _make_client(tmp_path, storage=storage)

    r = client.post(
        "/api/v1/tasks",
        data={"s3_key": "tasks/other/inputs/media/secret.mp3", "media": "audio"},
    )
    assert r.status_code == 400
    assert client._repo.tasks == {}


def test_intermediate_inputs_are_not_exposed_via_result_or_status_api(tmp_path):
    storage = FakeStorage(public=True)
    client = _make_client(tmp_path, storage=storage)

    r = client.post(
        "/api/v1/tasks",
        files={
            "audio": ("lecture.mp3", b"raw-input-audio", "audio/mpeg"),
            "slides": ("deck.pdf", b"%PDF-raw-deck", "application/pdf"),
        },
    )
    assert r.status_code == 200
    task_id = r.json()["task_id"]

    # Пока результата нет — /result и /result-url дают 404, несмотря на наличие tasks/<id>/inputs/.
    assert client.get(f"/api/v1/tasks/{task_id}/result").status_code == 404
    assert client.get(f"/api/v1/tasks/{task_id}/result-url").status_code == 404

    # GET /tasks/{id} не отдаёт input_manifest и ключи хранилища.
    status_body = client.get(f"/api/v1/tasks/{task_id}").json()
    assert "input_manifest" not in status_body
    assert f"tasks/{task_id}/" not in str(status_body)

    # Когда результат готов, в ZIP попадают только объекты results/<task_id>/, но не inputs/.
    storage.objects[f"results/{task_id}/output/конспект.md"] = b"# notes"
    client._repo.tasks[task_id].status = TaskStatus.DONE
    client._repo.tasks[task_id].result_path = f"results/{task_id}/"

    res = client.get(f"/api/v1/tasks/{task_id}/result")
    assert res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = set(zf.namelist())
    assert names == {"output/конспект.md"}
    assert all("inputs" not in n and "lecture.mp3" not in n and "deck.pdf" not in n for n in names)


def test_video_url_intake_keeps_secrets_out_of_db_manifest_and_logs(tmp_path, caplog):
    storage = FakeStorage()
    client = _make_client(tmp_path, storage=storage)
    secret_url = (
        "https://alice:super-secret-pass@cdn.example.com/lectures/01.mp4"
        "?token=VERY_SECRET_TOKEN&X-Amz-Signature=deadbeef12345"
    )

    with caplog.at_level(logging.DEBUG):
        r = client.post("/api/v1/tasks", data={"video_url": secret_url})

    assert r.status_code == 200
    task_id = r.json()["task_id"]
    task = client._repo.tasks[task_id]
    manifest_str = str(task.input_manifest)
    logs_str = "\n".join(rec.getMessage() for rec in caplog.records)

    for forbidden in ("super-secret-pass", "VERY_SECRET_TOKEN", "deadbeef12345", "alice"):
        assert forbidden not in manifest_str
        assert forbidden not in logs_str


def test_legacy_completed_task_without_input_manifest_continues_working(tmp_path):
    storage = FakeStorage(public=True)
    client = _make_client(tmp_path, storage=storage)
    client._repo.tasks["legacy"] = Task(
        task_id="legacy",
        source_kind="audio",
        status=TaskStatus.DONE,
        result_path="results/legacy/",
        input_manifest=None,
    )
    storage.objects["results/legacy/output/конспект.md"] = b"# old notes"

    assert client.get("/api/v1/tasks/legacy").status_code == 200
    res = client.get("/api/v1/tasks/legacy/result")
    assert res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        assert set(zf.namelist()) == {"output/конспект.md"}
    assert client.get("/api/v1/tasks/legacy/result-url").status_code == 200
    assert client.delete("/api/v1/tasks/legacy").status_code == 204
    assert "legacy" not in client._repo.tasks
