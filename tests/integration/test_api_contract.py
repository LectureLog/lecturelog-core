import pytest
from fastapi.testclient import TestClient

from lecturelog.api import dependencies as deps
from lecturelog.api.app import create_app
from lecturelog.application.usage_accumulator import UsageAccumulator
from lecturelog.domain.enums import PipelineStage, TaskStatus
from lecturelog.domain.models import Task
from tests.support.fake_storage import FakeStorage


class InMemoryRepo:
    def __init__(self):
        self.tasks = {}

    async def create(self, t):
        self.tasks[t.task_id] = t

    async def get(self, tid):
        return self.tasks.get(tid)

    async def update(self, t):
        self.tasks[t.task_id] = t

    async def mark_stale_as_interrupted(self):
        return 0

    async def delete(self, tid):
        self.tasks.pop(tid, None)


class NoopWorker:
    def __init__(self):
        self.jobs = []

    async def enqueue(self, job):
        self.jobs.append(job)


@pytest.fixture
def repo():
    return InMemoryRepo()


def _build_client(repo, tmp_path, storage):
    # Собираем приложение без реального lifespan: вешаем зависимости
    # через dependency_overrides, чтобы тест проверял HTTP-контракт,
    # а не реальную обработку (Groq/Gemini/Postgres).
    app = create_app()
    worker = NoopWorker()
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
    app.state.frames_provider_factory = None
    client = TestClient(app)
    client._worker = worker
    client._storage = storage
    return client


@pytest.fixture
def client(repo, tmp_path):
    # Дефолт автономии: public=False (presigned наружу выключен).
    return _build_client(repo, tmp_path, FakeStorage(public=False))


@pytest.fixture
def client_public(repo, tmp_path):
    # Платформенный режим: public=True (presigned PUT/GET доступны).
    return _build_client(repo, tmp_path, FakeStorage(public=True))


def test_health_ok(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_create_requires_exactly_one_source(client):
    r = client.post("/api/v1/tasks")  # ни одного источника
    assert r.status_code == 400


def test_create_audio_returns_task_id(client):
    r = client.post("/api/v1/tasks", files={"audio": ("a.mp3", b"data", "audio/mpeg")})
    assert r.status_code == 200
    assert "task_id" in r.json()


def test_create_with_s3_key_creates_s3_object_source(client):
    client._storage.objects["uploads/abc/lecture.mp3"] = b"audio-bytes"
    r = client.post(
        "/api/v1/tasks",
        data={"s3_key": "uploads/abc/lecture.mp3", "media": "audio"},
    )
    assert r.status_code == 200
    task_id = r.json()["task_id"]
    job = client._worker.jobs[-1]
    assert job.source.kind == "s3_object"
    assert job.source.key == f"tasks/{task_id}/inputs/media/lecture.mp3"
    assert job.source.media == "audio"
    assert client._storage.objects[job.source.key] == b"audio-bytes"


def test_create_with_s3_key_persists_source_key(client, repo):
    client._storage.objects["uploads/abc/lecture.mp3"] = b"audio-bytes"
    r = client.post(
        "/api/v1/tasks",
        data={"s3_key": "uploads/abc/lecture.mp3", "media": "audio"},
    )
    assert r.status_code == 200
    task_id = r.json()["task_id"]
    assert repo.tasks[task_id].source_key == "uploads/abc/lecture.mp3"


def test_create_audio_has_no_source_key(client, repo):
    r = client.post("/api/v1/tasks", files={"audio": ("a.mp3", b"d", "audio/mpeg")})
    task_id = r.json()["task_id"]
    assert repo.tasks[task_id].source_key is None


def test_create_with_s3_key_video(client):
    client._storage.objects["uploads/abc/lec.mp4"] = b"video-bytes"
    r = client.post(
        "/api/v1/tasks",
        data={"s3_key": "uploads/abc/lec.mp4", "media": "video"},
    )
    assert r.status_code == 200
    job = client._worker.jobs[-1]
    assert job.source.kind == "s3_object"
    assert job.source.media == "video"


def test_s3_key_and_file_together_is_400(client):
    r = client.post(
        "/api/v1/tasks",
        data={"s3_key": "uploads/abc/lecture.mp3", "media": "audio"},
        files={"audio": ("a.mp3", b"d", "audio/mpeg")},
    )
    assert r.status_code == 400


def test_s3_key_invalid_media_is_400(client):
    r = client.post(
        "/api/v1/tasks",
        data={"s3_key": "uploads/abc/lecture.mp3", "media": "doc"},
    )
    assert r.status_code == 400


def test_s3_key_outside_uploads_is_400(client):
    # IDOR: чужой результат вне uploads/ нельзя протащить в источник.
    r = client.post(
        "/api/v1/tasks",
        data={"s3_key": "results/other/result.zip", "media": "audio"},
    )
    assert r.status_code == 400
    assert "uploads/" in r.json()["detail"]
    assert client._worker.jobs == []


def test_s3_key_with_traversal_is_400(client):
    # Path traversal: сегмент .. позволяет выйти за пределы uploads/.
    r = client.post(
        "/api/v1/tasks",
        data={"s3_key": "uploads/../results/x", "media": "audio"},
    )
    assert r.status_code == 400
    assert "uploads/" in r.json()["detail"]
    assert client._worker.jobs == []


def test_uploads_returns_presigned_put(client_public):
    r = client_public.post("/api/v1/uploads", json={"filename": "lecture.mp3"})
    assert r.status_code == 200
    body = r.json()
    assert body["key"].startswith("uploads/")
    assert body["key"].endswith("/lecture.mp3")
    assert body["url"].startswith("https://fake/")
    assert body["key"] in body["url"]
    assert "expires_in" in body


def test_uploads_409_without_public(client):
    r = client.post("/api/v1/uploads", json={"filename": "lecture.mp3"})
    assert r.status_code == 409


def test_status_404_for_unknown(client):
    r = client.get("/api/v1/tasks/nonexistent")
    assert r.status_code == 404
    assert r.json()["detail"] == "Task not found"


def test_status_returns_fields(client, repo):
    repo.tasks["t"] = Task(
        task_id="t",
        source_kind="audio",
        status=TaskStatus.PROCESSING,
        stage=PipelineStage.STRUCTURIZE,
        progress_pct=55,
        usage={"transcribe": {"audio_seconds": 90, "provider": "groq", "raw": {}}},
    )
    r = client.get("/api/v1/tasks/t")
    assert r.status_code == 200
    body = r.json()
    assert body["task_id"] == "t"
    assert body["stage"] == "structurize"
    assert body["progress_pct"] == 55
    assert body["usage"] == {"transcribe": {"audio_seconds": 90, "provider": "groq", "raw": {}}}


def test_status_usage_wire_identical_to_accumulator(client, repo):
    # Реальный выход аккумулятора: transcribe пишет "model": None ВСЕГДА,
    # structurize по by_model, total с осями режима. GET /tasks/{id} обязан
    # отдавать usage БАЙТ-В-БАЙТ как он лежит в task.usage (как делал старый роут,
    # отдававший task.usage напрямую). В частности transcribe.model:null НЕ должен
    # пропадать из-за response_model_exclude_none.
    acc = UsageAccumulator()
    acc.set_mode("audio", "document")
    # provider/model без явного model -> payload.get("model") == None.
    acc.record_transcribe({"audio_seconds": 120, "provider": "groq"})
    acc.record_llm("structurize", {"model": "gemini-3", "prompt": 100, "output": 40})
    acc.compute_total()
    expected_usage = acc.usage
    # Инвариант реального выхода: ключ model присутствует и равен None.
    assert expected_usage["transcribe"]["model"] is None

    repo.tasks["t"] = Task(
        task_id="t",
        source_kind="audio",
        status=TaskStatus.PROCESSING,
        stage=PipelineStage.STRUCTURIZE,
        usage=expected_usage,
    )
    r = client.get("/api/v1/tasks/t")
    assert r.status_code == 200
    # Тело usage идентично исходному dict аккумулятора, включая "model": null.
    assert r.json()["usage"] == expected_usage


def test_status_empty_usage_is_empty_object(client, repo):
    # Пустой usage ({}) должен сериализоваться как пустой объект (как раньше),
    # а не как Usage() со всеми None/дефолтными ключами.
    repo.tasks["t"] = Task(task_id="t", source_kind="audio", usage={})
    r = client.get("/api/v1/tasks/t")
    assert r.status_code == 200
    assert r.json()["usage"] == {}


def test_transcript_invalid_format_400(client):
    r = client.get("/api/v1/tasks/whatever/transcript?format=pdf")
    assert r.status_code == 400
    assert r.json() == {"error": "invalid_format", "allowed": ["srt", "txt"]}


def test_transcript_task_not_found_404(client):
    r = client.get("/api/v1/tasks/missing/transcript")
    assert r.status_code == 404
    assert r.json() == {"error": "task_not_found"}


def test_transcript_failed_on_transcribe_409(client, repo):
    repo.tasks["t"] = Task(
        task_id="t",
        source_kind="audio",
        status=TaskStatus.FAILED,
        stage=PipelineStage.TRANSCRIBE,
        error="groq down",
    )
    r = client.get("/api/v1/tasks/t/transcript")
    assert r.status_code == 409
    assert r.json()["error"] == "transcribe_failed"


def test_transcript_failed_without_transcript_410(client, repo):
    """Упавшая после транскрипции задача, workspace которой убран: транскрипта нет и не будет."""
    repo.tasks["t"] = Task(
        task_id="t",
        source_kind="audio",
        status=TaskStatus.FAILED,
        stage=PipelineStage.STRUCTURIZE,
        error="llm down",
    )
    r = client.get("/api/v1/tasks/t/transcript")
    assert r.status_code == 410
    assert r.json() == {"error": "transcript_unavailable", "detail": "llm down"}


def test_transcript_in_progress_202(client, repo):
    repo.tasks["t"] = Task(
        task_id="t",
        source_kind="audio",
        status=TaskStatus.PROCESSING,
        stage=PipelineStage.TRANSCRIBE,
        progress_pct=10,
    )
    r = client.get("/api/v1/tasks/t/transcript")
    assert r.status_code == 202
    assert r.json()["status"] == "in_progress"


def test_transcript_srt_ready(client, repo, tmp_path):
    repo.tasks["t"] = Task(
        task_id="t",
        source_kind="audio",
        status=TaskStatus.PROCESSING,
        stage=PipelineStage.STRUCTURIZE,
    )
    srt_dir = tmp_path / "t" / "transcribe"
    srt_dir.mkdir(parents=True)
    (srt_dir / "transcript.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8"
    )
    r = client.get("/api/v1/tasks/t/transcript?format=srt")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/x-subrip")


def test_done_transcript_is_downloaded_from_result_storage(client, repo):
    repo.tasks["t"] = Task(
        task_id="t",
        source_kind="audio",
        status=TaskStatus.DONE,
        stage=PipelineStage.EXPORT,
        result_path="results/t/",
    )
    client._storage.objects["results/t/output/transcript.srt"] = (
        b"1\n00:00:00,000 --> 00:00:01,000\nhi\n"
    )

    r = client.get("/api/v1/tasks/t/transcript?format=txt")

    assert r.status_code == 200
    assert r.text == "hi"


def test_result_not_ready_404(client, repo):
    repo.tasks["t"] = Task(task_id="t", source_kind="audio")
    r = client.get("/api/v1/tasks/t/result")
    assert r.status_code == 404
    assert r.json()["detail"] == "Result is not ready"


def _put_result_objects(storage, task_id="t"):
    # Раскладываем папку результата объектами (как pipeline после export).
    storage.objects[f"results/{task_id}/output/конспект.md"] = b"# md"
    storage.objects[f"results/{task_id}/output/audio/01-a.mp3"] = b"audio"
    storage.objects[f"results/{task_id}/output/structure.json"] = b"{}"


def _done_task(task_id="t"):
    return Task(
        task_id=task_id,
        source_kind="audio",
        status=TaskStatus.DONE,
        result_path=f"results/{task_id}/",
    )


def test_result_assembles_zip_from_objects(client, repo):
    # result_path — префикс папки; эндпоинт листит объекты, скачивает и собирает zip на лету.
    import io
    import zipfile

    _put_result_objects(client._storage)
    repo.tasks["t"] = _done_task()
    r = client.get("/api/v1/tasks/t/result")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        names = set(zf.namelist())
    assert "output/конспект.md" in names
    assert "output/audio/01-a.mp3" in names
    assert "output/structure.json" in names


def test_result_cleans_up_tmp_dir(client, repo, tmp_path):
    # Disk leak: временные каталоги сборки zip должны подчищаться после отдачи.
    _put_result_objects(client._storage)
    repo.tasks["t"] = _done_task()
    results_tmp = tmp_path / "results_tmp"
    for _ in range(3):
        r = client.get("/api/v1/tasks/t/result")
        assert r.status_code == 200
    leftover = list(results_tmp.rglob("*")) if results_tmp.exists() else []
    assert [p for p in leftover if p.is_file()] == []


def test_result_cleans_up_tmp_dir_on_assembly_error(client, repo, tmp_path):
    # Disk leak на пути ошибки: если download_file падает в середине сборки zip
    # (уже создан tmp-каталог с частью объектов), временный каталог не должен
    # оставаться на диске — на ошибке чистим сразу, не дожидаясь BackgroundTask.
    storage = client._storage
    _put_result_objects(storage)
    repo.tasks["t"] = _done_task()

    original_download = storage.download_file
    calls = {"n": 0}

    async def failing_download(key, local_path):
        # Первый объект скачиваем (tmp-каталог наполняется), на втором — падаем.
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("download boom")
        await original_download(key, local_path)

    storage.download_file = failing_download

    # Поведение ошибки для клиента не меняем: исключение пробрасывается.
    with pytest.raises(RuntimeError, match="download boom"):
        client.get("/api/v1/tasks/t/result")

    results_tmp = tmp_path / "results_tmp"
    leftover = list(results_tmp.rglob("*")) if results_tmp.exists() else []
    assert [p for p in leftover if p.is_file()] == []


def test_result_not_ready_no_objects_404(client, repo):
    # result_path есть, но объектов под префиксом нет -> 404.
    repo.tasks["t"] = _done_task()
    r = client.get("/api/v1/tasks/t/result")
    assert r.status_code == 404
    assert r.json()["detail"] == "Result is not ready"


def test_result_url_assembles_and_presigns_tmp_object(client_public, repo):
    _put_result_objects(client_public._storage)
    repo.tasks["t"] = _done_task()
    r = client_public.get("/api/v1/tasks/t/result-url?filename=Лекция")
    assert r.status_code == 200
    body = r.json()
    assert body["url"].startswith("https://fake/")
    assert body["expires_in"] == 3600
    tmp_keys = [
        k
        for k in client_public._storage.objects
        if k.startswith("results-tmp/t/") and k.endswith(".zip")
    ]
    assert len(tmp_keys) == 1
    assert tmp_keys[0] in body["url"]
    assert "Лекция.zip" in body["url"]


def test_result_url_409_without_public(client, repo):
    _put_result_objects(client._storage)
    repo.tasks["t"] = _done_task()
    r = client.get("/api/v1/tasks/t/result-url?filename=Лекция")
    assert r.status_code == 409


def test_result_url_404_no_result(client_public, repo):
    repo.tasks["t"] = Task(task_id="t", source_kind="audio")
    r = client_public.get("/api/v1/tasks/t/result-url?filename=X")
    assert r.status_code == 404


def test_result_url_unique_tmp_key_per_request(client_public, repo):
    _put_result_objects(client_public._storage)
    repo.tasks["t"] = _done_task()
    client_public.get("/api/v1/tasks/t/result-url?filename=X")
    client_public.get("/api/v1/tasks/t/result-url?filename=X")
    tmp_keys = [
        k
        for k in client_public._storage.objects
        if k.startswith("results-tmp/t/") and k.endswith(".zip")
    ]
    assert len(tmp_keys) == 2


def test_delete_existing_returns_204_and_cleans_all(client, repo):
    repo.tasks["t"] = Task(
        task_id="t",
        source_kind="s3_object",
        source_key="uploads/u/lec.mp3",
        status=TaskStatus.DONE,
        result_path="results/t/",
    )
    client._storage.objects["results/t/output/конспект.md"] = b"md"
    client._storage.objects["results/t/output/audio/0.mp3"] = b"m"
    client._storage.objects["results-tmp/t/abc.zip"] = b"tmp"
    client._storage.objects["tasks/t/inputs/media/lec.mp3"] = b"durable-src"
    client._storage.objects["tasks/t/inputs/deck/slides.pdf"] = b"deck"
    client._storage.objects["uploads/u/lec.mp3"] = b"src"

    r = client.delete("/api/v1/tasks/t")
    assert r.status_code == 204
    assert r.content == b""
    assert client._storage.objects == {}
    assert "t" not in repo.tasks


def test_delete_is_idempotent_returns_204_on_repeat(client, repo):
    repo.tasks["t"] = Task(task_id="t", source_kind="audio")
    client._storage.objects["results/t/output/конспект.md"] = b"md"
    assert client.delete("/api/v1/tasks/t").status_code == 204
    # Повтор на уже удалённую задачу: 204, НЕ 404/500.
    assert client.delete("/api/v1/tasks/t").status_code == 204


def test_delete_unknown_task_returns_204(client):
    # Никогда не создавалась -> всё равно 2xx (платформенный ретрай безопасен).
    r = client.delete("/api/v1/tasks/never-existed")
    assert r.status_code == 204


def test_delete_audio_task_keeps_foreign_uploads(client, repo):
    repo.tasks["t"] = Task(task_id="t", source_kind="audio")  # без source_key
    client._storage.objects["results/t/output/конспект.md"] = b"md"
    client._storage.objects["uploads/other/keep.mp3"] = b"keep"
    assert client.delete("/api/v1/tasks/t").status_code == 204
    assert "results/t/output/конспект.md" not in client._storage.objects
    assert "uploads/other/keep.mp3" in client._storage.objects


@pytest.mark.parametrize(
    "status",
    [TaskStatus.PROCESSING, TaskStatus.WAITING_QUOTA, TaskStatus.FAILED, TaskStatus.INTERRUPTED],
)
def test_dirty_result_path_is_masked_and_blocked_outside_done(client_public, repo, status):
    tid = f"dirty-{status.value}"
    repo.tasks[tid] = Task(
        task_id=tid,
        source_kind="audio",
        status=status,
        result_path=f"results/{tid}/attempts/1-stale/",
    )
    client_public._storage.objects[f"results/{tid}/attempts/1-stale/output/конспект.md"] = (
        b"# stale"
    )

    st = client_public.get(f"/api/v1/tasks/{tid}")
    assert st.status_code == 200
    assert st.json()["result_path"] is None

    assert client_public.get(f"/api/v1/tasks/{tid}/result").status_code == 404
    assert client_public.get(f"/api/v1/tasks/{tid}/result-url").status_code == 404


def test_failed_task_transcript_fallback_verified_gone_and_transcribe_conflict(client, repo):
    import hashlib

    srt_bytes = b"1\n00:00:00,000 --> 00:00:02,000\nhello world\n"
    sha = hashlib.sha256(srt_bytes).hexdigest()

    # 1) FAILED после STT с валидным чекпоинтом в MinIO -> 200.
    tid_ok = "failed-with-cp"
    cp_key = f"tasks/{tid_ok}/checkpoints/transcribe/transcript.srt"
    client._storage.objects[cp_key] = srt_bytes
    repo.tasks[tid_ok] = Task(
        task_id=tid_ok,
        source_kind="audio",
        status=TaskStatus.FAILED,
        stage=PipelineStage.STRUCTURIZE,
        error="llm boom",
        checkpoints={
            "version": 1,
            "transcript": {
                "fingerprint": "fp-1",
                "srt_sha256": sha,
                "cue_count": 1,
                "duration_seconds": 2.0,
                "created_at": "2026-12-15T10:00:00+00:00",
                "artifact": {
                    "key": cp_key,
                    "filename": "transcript.srt",
                    "sha256": sha,
                    "size_bytes": len(srt_bytes),
                },
            },
        },
    )
    r_ok = client.get(f"/api/v1/tasks/{tid_ok}/transcript?format=txt")
    assert r_ok.status_code == 200
    assert "hello world" in r_ok.text

    # 2) FAILED с битым (wrong sha256) чекпоинтом -> 410 Gone.
    tid_bad = "failed-corrupt-cp"
    bad_key = f"tasks/{tid_bad}/checkpoints/transcribe/transcript.srt"
    client._storage.objects[bad_key] = b"corrupted"
    repo.tasks[tid_bad] = Task(
        task_id=tid_bad,
        source_kind="audio",
        status=TaskStatus.FAILED,
        stage=PipelineStage.STRUCTURIZE,
        error="llm boom",
        checkpoints={
            "version": 1,
            "transcript": {
                "fingerprint": "fp-1",
                "srt_sha256": sha,
                "cue_count": 1,
                "duration_seconds": 2.0,
                "created_at": "2026-12-15T10:00:00+00:00",
                "artifact": {
                    "key": bad_key,
                    "filename": "transcript.srt",
                    "sha256": sha,
                    "size_bytes": len(srt_bytes),
                },
            },
        },
    )
    assert client.get(f"/api/v1/tasks/{tid_bad}/transcript").status_code == 410

    # 3) FAILED без чекпоинта (удалён по TTL) -> 410 Gone.
    tid_gone = "failed-no-cp"
    repo.tasks[tid_gone] = Task(
        task_id=tid_gone,
        source_kind="audio",
        status=TaskStatus.FAILED,
        stage=PipelineStage.STRUCTURIZE,
        error="llm boom",
    )
    assert client.get(f"/api/v1/tasks/{tid_gone}/transcript").status_code == 410

    # 4) FAILED на стадии TRANSCRIBE -> 409 Conflict.
    tid_tr = "failed-transcribe"
    repo.tasks[tid_tr] = Task(
        task_id=tid_tr,
        source_kind="audio",
        status=TaskStatus.FAILED,
        stage=PipelineStage.TRANSCRIBE,
        error="stt boom",
    )
    assert client.get(f"/api/v1/tasks/{tid_tr}/transcript").status_code == 409


def test_result_zip_and_transcript_support_attempt_prefix_and_legacy_isolation(client_public, repo):
    import io
    import zipfile

    # Новый префикс попытки: /result, /result-url, /transcript отдают строго артефакты победителя.
    tid = "attempt-win"
    win_prefix = f"results/{tid}/attempts/2-abc123/"
    repo.tasks[tid] = Task(
        task_id=tid,
        source_kind="audio",
        status=TaskStatus.DONE,
        result_path=win_prefix,
    )
    client_public._storage.objects[f"{win_prefix}output/конспект.md"] = b"# winner"
    client_public._storage.objects[f"{win_prefix}output/transcript.srt"] = (
        b"1\n00:00:00,000 --> 00:00:01,000\nwinner line\n"
    )
    client_public._storage.objects[f"results/{tid}/attempts/1-stale/output/конспект.md"] = (
        b"# stale"
    )

    r_zip = client_public.get(f"/api/v1/tasks/{tid}/result")
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
        assert sorted(zf.namelist()) == ["output/transcript.srt", "output/конспект.md"]
        assert zf.read("output/конспект.md") == b"# winner"

    r_url = client_public.get(f"/api/v1/tasks/{tid}/result-url")
    assert r_url.status_code == 200
    assert "url" in r_url.json()

    r_tr = client_public.get(f"/api/v1/tasks/{tid}/transcript?format=txt")
    assert r_tr.status_code == 200
    assert "winner line" in r_tr.text

    # Legacy префикс results/<id>/: ZIP листит строго output/ и не подхватывает чужие attempts/.
    leg = "legacy-iso"
    repo.tasks[leg] = Task(
        task_id=leg,
        source_kind="audio",
        status=TaskStatus.DONE,
        result_path=f"results/{leg}/",
    )
    client_public._storage.objects[f"results/{leg}/output/конспект.md"] = b"# legacy"
    client_public._storage.objects[f"results/{leg}/attempts/9-extra/output/extra.md"] = b"# extra"

    r_leg = client_public.get(f"/api/v1/tasks/{leg}/result")
    assert r_leg.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_leg.content)) as zf:
        assert zf.namelist() == ["output/конспект.md"]
