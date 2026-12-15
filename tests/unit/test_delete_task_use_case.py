from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from lecturelog.application.use_cases.delete_task import DeleteTaskUseCase
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.models import Task
from lecturelog.infrastructure.persistence.orm import Base, TaskRow
from lecturelog.infrastructure.persistence.task_repository import PostgresTaskRepository
from tests.support.fake_storage import FakeStorage


class _Repo:
    def __init__(self):
        self.tasks: dict[str, Task] = {}

    async def get(self, tid):
        return self.tasks.get(tid)

    async def delete(self, tid):
        self.tasks.pop(tid, None)


class _FlakyDeleteStorage(FakeStorage):
    def __init__(self, fail_once_prefix: str) -> None:
        super().__init__()
        self._fail_once_prefix = fail_once_prefix
        self.failed_once = False
        self.delete_calls: list[str] = []

    async def delete_prefix(self, prefix: str) -> None:
        self.delete_calls.append(prefix)
        if prefix == self._fail_once_prefix and not self.failed_once:
            self.failed_once = True
            raise RuntimeError(f"transient s3 error on {prefix}")
        await super().delete_prefix(prefix)


@pytest.fixture
async def pg_repo():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield PostgresTaskRepository(session_factory=factory), factory
    await engine.dispose()


def _put(storage: FakeStorage, key: str) -> None:
    storage.objects[key] = b"x"


@pytest.mark.asyncio
async def test_deletes_results_uploads_and_row():
    repo = _Repo()
    storage = FakeStorage()
    repo.tasks["t"] = Task(task_id="t", source_kind="s3_object", source_key="uploads/u/lec.mp3")
    _put(storage, "results/t/output/конспект.md")
    _put(storage, "results/t/output/audio/0.mp3")
    _put(storage, "uploads/u/lec.mp3")

    await DeleteTaskUseCase(repository=repo, storage=storage).execute("t")

    assert storage.objects == {}  # оба префикса вычищены
    assert await repo.get("t") is None


@pytest.mark.asyncio
async def test_clears_results_tmp_prefix():
    # /result-url заливает временный zip в results-tmp/<id>/ — DELETE должен его чистить.
    repo = _Repo()
    storage = FakeStorage()
    repo.tasks["t"] = Task(task_id="t", source_kind="audio")
    _put(storage, "results/t/output/конспект.md")
    _put(storage, "results-tmp/t/abc.zip")
    _put(storage, "results-tmp/other/keep.zip")

    await DeleteTaskUseCase(repository=repo, storage=storage).execute("t")

    assert "results/t/output/конспект.md" not in storage.objects
    assert "results-tmp/t/abc.zip" not in storage.objects
    assert "results-tmp/other/keep.zip" in storage.objects  # чужой tmp не тронут


@pytest.mark.asyncio
async def test_idempotent_with_tmp():
    # Повтор DELETE при наличии results-tmp не падает.
    repo = _Repo()
    storage = FakeStorage()
    repo.tasks["t"] = Task(task_id="t", source_kind="audio")
    _put(storage, "results-tmp/t/abc.zip")
    uc = DeleteTaskUseCase(repository=repo, storage=storage)
    await uc.execute("t")
    await uc.execute("t")


@pytest.mark.asyncio
async def test_idempotent_on_unknown_task():
    repo = _Repo()
    storage = FakeStorage()
    # Несуществующая задача -> чистим results/<id>/ по префиксу, строки нет, не падаем.
    await DeleteTaskUseCase(repository=repo, storage=storage).execute("ghost")
    assert await repo.get("ghost") is None


@pytest.mark.asyncio
async def test_no_source_key_skips_uploads():
    repo = _Repo()
    storage = FakeStorage()
    repo.tasks["t"] = Task(task_id="t", source_kind="audio")  # source_key None
    _put(storage, "results/t/output/конспект.md")
    _put(storage, "uploads/other/keep.mp3")

    await DeleteTaskUseCase(repository=repo, storage=storage).execute("t")

    assert "results/t/output/конспект.md" not in storage.objects
    assert "uploads/other/keep.mp3" in storage.objects  # чужой upload не тронут


@pytest.mark.asyncio
async def test_repeat_delete_does_not_raise():
    repo = _Repo()
    storage = FakeStorage()
    repo.tasks["t"] = Task(task_id="t", source_kind="s3_object", source_key="uploads/u/lec.mp3")
    _put(storage, "results/t/output/конспект.md")
    _put(storage, "uploads/u/lec.mp3")

    uc = DeleteTaskUseCase(repository=repo, storage=storage)
    await uc.execute("t")
    await uc.execute("t")  # повтор -> no-op, без исключений


@pytest.mark.asyncio
async def test_mark_deleting_revokes_lease_before_cancel_and_cleans_local_work_dir(
    pg_repo, tmp_path
):
    repo, _ = pg_repo
    storage = FakeStorage()
    tid = "a" * 32
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    await repo.create(
        Task(
            task_id=tid,
            source_kind="s3_object",
            source_key="uploads/u1/lec.mp3",
            input_manifest={"schema_version": 1, "source_kind": "s3_object"},
        )
    )
    claimed = await repo.try_claim(tid, "worker-1", timedelta(seconds=60), now=now)
    assert claimed is not None

    task_dir = tmp_path / tid
    task_dir.mkdir(parents=True)
    (task_dir / "scratch.tmp").write_bytes(b"tmp")
    _put(storage, f"results/{tid}/output/конспект.md")
    _put(storage, f"tasks/{tid}/inputs/media/lec.mp3")
    _put(storage, "uploads/u1/lec.mp3")

    events: list[str] = []

    async def cancel_running(target_id: str) -> None:
        # На момент cancel_running аренда уже отозвана через mark_deleting.
        assert target_id == tid
        assert await repo.get(tid) is None
        assert not await repo.is_lease_active(
            tid, owner_id="worker-1", lease_token=claimed.lease_token, now=now
        )
        events.append("cancelled")

    uc = DeleteTaskUseCase(
        repository=repo,
        storage=storage,
        cancel_running=cancel_running,
        work_dir=tmp_path,
    )
    await uc.execute(tid)

    assert events == ["cancelled"]
    assert not task_dir.exists()
    assert storage.objects == {}
    assert await repo.get(tid) is None


@pytest.mark.asyncio
async def test_partial_storage_failure_keeps_tombstone_and_retry_finishes_cleanup(
    pg_repo, tmp_path
):
    repo, session_factory = pg_repo
    tid = "b" * 32
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    await repo.create(
        Task(
            task_id=tid,
            source_kind="s3_object",
            source_key="uploads/u2/lec.mp3",
            input_manifest={"schema_version": 1, "source_kind": "s3_object"},
        )
    )
    claimed = await repo.try_claim(tid, "worker-1", timedelta(seconds=60), now=now)
    assert claimed is not None

    storage = _FlakyDeleteStorage(fail_once_prefix="uploads/u2/")
    _put(storage, f"results/{tid}/output/конспект.md")
    _put(storage, f"results-tmp/{tid}/tmp.zip")
    _put(storage, f"tasks/{tid}/inputs/media/lec.mp3")
    _put(storage, "uploads/u2/lec.mp3")

    uc = DeleteTaskUseCase(repository=repo, storage=storage, work_dir=tmp_path)
    with pytest.raises(RuntimeError, match="transient s3 error"):
        await uc.execute(tid)

    # Остальные префиксы уже вычищены, а проблемный остался до повтора.
    assert f"results/{tid}/output/конспект.md" not in storage.objects
    assert f"results-tmp/{tid}/tmp.zip" not in storage.objects
    assert f"tasks/{tid}/inputs/media/lec.mp3" not in storage.objects
    assert "uploads/u2/lec.mp3" in storage.objects

    # Задача скрыта от API и заблокирована для воркеров, но tombstone-строка сохраняет source_key.
    assert await repo.get(tid) is None
    assert await repo.claim_next_recoverable("worker-2", timedelta(seconds=60), now=now) is None
    claimed.status = TaskStatus.DONE
    assert not await repo.update_fenced(
        claimed, owner_id="worker-1", lease_token=claimed.lease_token, now=now
    )
    async with session_factory() as session:
        raw_row = await session.get(TaskRow, tid)
        assert raw_row is not None
        assert raw_row.deleted_at is not None
        assert raw_row.source_key == "uploads/u2/lec.mp3"

    # Повторный DELETE дочищает оставшийся префикс uploads/u2/ и окончательно удаляет строку БД.
    await uc.execute(tid)
    assert storage.objects == {}
    async with session_factory() as session:
        assert await session.get(TaskRow, tid) is None


@pytest.mark.asyncio
async def test_delete_skips_unsafe_local_work_dir_symlink(pg_repo, tmp_path):
    repo, _ = pg_repo
    storage = FakeStorage()
    tid = "c" * 32
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "keep.txt"
    marker.write_text("safe", encoding="utf-8")

    work_root = tmp_path / "work"
    work_root.mkdir()
    (work_root / tid).symlink_to(outside)

    await DeleteTaskUseCase(repository=repo, storage=storage, work_dir=work_root).execute(tid)

    assert marker.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unsafe_source_key",
    [
        "uploads/file.mp3",
        "uploads/u1/../file.mp3",
        "/uploads/u1/file.mp3",
        "other/u1/file.mp3",
        "uploads/./file.mp3",
    ],
)
async def test_delete_does_not_wipe_uploads_on_unsafe_source_key(unsafe_source_key: str):
    repo = _Repo()
    storage = FakeStorage()
    repo.tasks["t"] = Task(task_id="t", source_kind="s3_object", source_key=unsafe_source_key)
    _put(storage, "results/t/output/конспект.md")
    _put(storage, "uploads/file.mp3")
    _put(storage, "uploads/other-user/keep.mp3")

    await DeleteTaskUseCase(repository=repo, storage=storage).execute("t")

    assert "results/t/output/конспект.md" not in storage.objects
    # Ни корень uploads/, ни соседние загрузки не удалены.
    assert "uploads/file.mp3" in storage.objects
    assert "uploads/other-user/keep.mp3" in storage.objects
    assert await repo.get("t") is None


@pytest.mark.asyncio
async def test_delete_logs_warning_on_local_rmtree_oserror(tmp_path, monkeypatch, caplog):
    repo = _Repo()
    storage = FakeStorage()
    tid = "d" * 32
    task_dir = tmp_path / tid
    task_dir.mkdir()
    (task_dir / "scratch.tmp").write_bytes(b"tmp")

    def boom(path):
        raise PermissionError(f"cannot remove {path}")

    monkeypatch.setattr("lecturelog.application.use_cases.delete_task.shutil.rmtree", boom)

    with caplog.at_level("WARNING"):
        await DeleteTaskUseCase(repository=repo, storage=storage, work_dir=tmp_path).execute(tid)

    assert any("не удалось очистить локальный work_dir" in rec.message for rec in caplog.records)
