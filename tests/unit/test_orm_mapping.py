from datetime import UTC, datetime

from lecturelog.domain.enums import ErrorCode, PipelineStage, TaskStatus
from lecturelog.domain.models import Task
from lecturelog.infrastructure.persistence.orm import row_to_task, task_to_row


def test_domain_to_row_and_back_preserves_fields():
    task = Task(
        task_id="abc",
        source_kind="audio",
        status=TaskStatus.PROCESSING,
        stage=PipelineStage.TRANSCRIBE,
        progress_pct=15,
        error=None,
        result_path=None,
    )
    row = task_to_row(task)
    restored = row_to_task(row)
    assert restored.task_id == "abc"
    assert restored.status == TaskStatus.PROCESSING
    assert restored.stage == PipelineStage.TRANSCRIBE
    assert restored.progress_pct == 15


def test_round_trip_preserves_usage():
    task = Task(
        task_id="u",
        source_kind="audio",
        usage={"transcribe": {"audio_seconds": 120, "provider": "groq"}},
    )
    restored = row_to_task(task_to_row(task))
    assert restored.usage == {"transcribe": {"audio_seconds": 120, "provider": "groq"}}


def test_row_to_task_handles_null_usage():
    # legacy-строки могут иметь usage=None -> должен превратиться в {}
    row = task_to_row(Task(task_id="n", source_kind="audio"))
    row.usage = None
    assert row_to_task(row).usage == {}


def test_round_trip_preserves_error_and_result():
    task = Task(
        task_id="x",
        source_kind="video_file",
        status=TaskStatus.FAILED,
        stage=None,
        progress_pct=42,
        error="boom",
        result_path="/r.zip",
    )
    restored = row_to_task(task_to_row(task))
    assert restored.error == "boom"
    assert restored.result_path == "/r.zip"
    assert restored.stage is None


def test_round_trip_preserves_error_code():
    task = Task(
        task_id="ec",
        source_kind="audio",
        status=TaskStatus.FAILED,
        error="boom",
        error_code=ErrorCode.RATE_LIMIT,
    )
    restored = row_to_task(task_to_row(task))
    assert restored.error_code is ErrorCode.RATE_LIMIT


def test_round_trip_error_code_none():
    restored = row_to_task(task_to_row(Task(task_id="n", source_kind="audio")))
    assert restored.error_code is None


def test_round_trip_preserves_quota_defer_fields():
    t0 = datetime(2026, 12, 15, 14, 0, tzinfo=UTC)
    retry_at = datetime(2026, 12, 16, 8, 0, tzinfo=UTC)
    deadline_at = datetime(2026, 12, 17, 14, 0, tzinfo=UTC)
    task = Task(
        task_id="wq",
        source_kind="audio",
        status=TaskStatus.WAITING_QUOTA,
        stage=PipelineStage.STRUCTURIZE,
        progress_pct=55,
        defer_reason="rpd_exhausted",
        deferred_quota_scope="default::gemini-3.6-flash",
        next_retry_at=retry_at,
        defer_count=2,
        first_deferred_at=t0,
        wait_deadline_at=deadline_at,
    )
    restored = row_to_task(task_to_row(task))
    assert restored.status is TaskStatus.WAITING_QUOTA
    assert restored.defer_reason == "rpd_exhausted"
    assert restored.deferred_quota_scope == "default::gemini-3.6-flash"
    assert restored.next_retry_at == retry_at
    assert restored.defer_count == 2
    assert restored.first_deferred_at == t0
    assert restored.wait_deadline_at == deadline_at
