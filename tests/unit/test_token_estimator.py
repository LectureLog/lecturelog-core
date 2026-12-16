from __future__ import annotations

import struct

import pytest

from lecturelog.domain.exceptions import LlmCallError
from lecturelog.infrastructure.llm.token_estimator import (
    estimate_image_tokens,
    estimate_input_tokens,
    split_work_items_once,
)


def _fake_png(width: int, height: int) -> bytes:
    header = b"\x89PNG\r\n\x1a\n"
    ihdr_len = struct.pack(">I", 13)
    ihdr_body = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return header + ihdr_len + b"IHDR" + ihdr_body + b"\x00\x00\x00\x00"


def test_estimate_input_tokens_includes_text_instructions_schema_and_images():
    schema = {
        "type": "object",
        "properties": {
            "topics": {"type": "array", "items": {"type": "string"}},
            "summary": {"type": "string"},
        },
        "required": ["topics", "summary"],
    }
    small_png = _fake_png(320, 240)
    hd_png = _fake_png(1280, 720)

    est = estimate_input_tokens(
        prompt="Лекция по распределённым системам и консенсусу Raft.",
        system_instruction="Ты строгий технический редактор конспектов.",
        developer_instruction="Возвращай только валидный JSON по схеме.",
        response_schema=schema,
        response_schema_name="lecture_plan",
        images=[small_png, hd_png],
    )

    assert est.text_tokens > 0
    assert est.instruction_tokens > 0
    assert est.schema_tokens > 0
    assert est.image_count == 2
    # 320x240 -> 1 tile (258), 1280x720 -> ceil(1280/768)*ceil(720/768) = 2*1 = 2 tiles (516).
    assert estimate_image_tokens(small_png) == 258
    assert estimate_image_tokens(hd_png) == 516
    assert est.image_tokens == 258 + 516
    assert est.total_tokens > (
        est.text_tokens + est.instruction_tokens + est.schema_tokens + est.image_tokens
    )


def test_estimate_input_tokens_from_messages_with_system_and_developer_roles():
    est = estimate_input_tokens(
        messages=[
            {"role": "system", "content": "System policy."},
            {"role": "developer", "content": "Developer rules."},
            {"role": "user", "content": "Hello lecture!"},
        ],
        response_json=True,
    )
    assert est.instruction_tokens > 0
    assert est.text_tokens > 0
    assert est.schema_tokens > 0
    assert est.image_count == 0


def test_split_work_items_once_splits_at_most_one_level_or_fails_finitely():
    # Укладывается целиком — без дробления.
    chunks = split_work_items_once(
        [100, 100, 100],
        estimate_tokens=lambda xs: sum(xs),
        max_tokens=300,
    )
    assert chunks == [[100, 100, 100]]

    # Превышает окно, но две половины укладываются — ровно одно разбиение по границам.
    chunks = split_work_items_once(
        [120, 120, 120, 120],
        estimate_tokens=lambda xs: sum(xs),
        max_tokens=300,
    )
    assert chunks == [[120, 120], [120, 120]]

    # После 1 уровня половины всё ещё слишком велики — рекурсивного дробления нет, конечный отказ.
    with pytest.raises(LlmCallError) as exc_info:
        split_work_items_once(
            [200, 200, 200, 200],
            estimate_tokens=lambda xs: sum(xs),
            max_tokens=300,
            work_name="qc_batch",
        )
    assert exc_info.value.outcome == "tpm_oversized"
    assert exc_info.value.attempts_used == 0

    # Неделимый одиночный элемент больше окна — немедленный конечный отказ.
    with pytest.raises(LlmCallError) as single_exc:
        split_work_items_once(
            [500],
            estimate_tokens=lambda xs: sum(xs),
            max_tokens=300,
        )
    assert single_exc.value.outcome == "tpm_oversized"
