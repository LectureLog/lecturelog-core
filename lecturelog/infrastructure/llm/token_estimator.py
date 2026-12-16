"""Консервативный прогноз входных токенов и одноуровневое разбиение под окно TPM.

Учитывает все составляющие запроса к Gemini через OpenRouter:
- текст пользователя (`prompt` / `messages`);
- системные и developer-инструкции (`system` / `developer`);
- JSON-схему ответа (`response_format` / `json_schema` / `json_object`);
- изображения (по размерам PNG/JPEG с тайлингом Gemini 768x768, 258 токенов/тайл).
"""

from __future__ import annotations

import base64
import json
import math
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from lecturelog.domain.exceptions import LlmCallError

_BASE_MESSAGE_OVERHEAD = 16
_SCHEMA_OVERHEAD = 32
_JSON_OBJECT_OVERHEAD = 16
_GEMINI_TILE_TOKENS = 258
_GEMINI_SMALL_IMAGE_MAX_SIDE = 384
_GEMINI_TILE_SIDE = 768


@dataclass(frozen=True)
class InputTokenEstimate:
    """Разбитый по компонентам локальный прогноз входных токенов."""

    total_tokens: int
    text_tokens: int
    instruction_tokens: int
    schema_tokens: int
    image_tokens: int
    image_count: int


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    # Консервативная оценка: кириллица/UTF-8 в SentencePiece даёт ~1.5-2 символа на токен,
    # латиница/код ~3-4 символа на токен.
    return max(1, math.ceil(ascii_chars / 3.5 + non_ascii_chars / 1.8))


def _probe_png_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < 24 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    if data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", data[16:24])
    if width > 0 and height > 0:
        return width, height
    return None


def _probe_jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < 4 or not data.startswith(b"\xff\xd8"):
        return None
    idx = 2
    size = len(data)
    while idx + 4 <= size:
        if data[idx] != 0xFF:
            idx += 1
            continue
        while idx < size and data[idx] == 0xFF:
            idx += 1
        if idx >= size:
            break
        marker = data[idx]
        idx += 1
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if idx + 2 > size:
            break
        seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
        if seg_len < 2 or idx + seg_len > size:
            break
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if seg_len >= 7:
                height, width = struct.unpack(">HH", data[idx + 3 : idx + 7])
                if width > 0 and height > 0:
                    return width, height
            return None
        idx += seg_len
    return None


def estimate_image_tokens(image_bytes: bytes) -> int:
    """Оценить число входных токенов одного изображения по правилам тайлинга Gemini."""
    dims = _probe_png_dimensions(image_bytes) or _probe_jpeg_dimensions(image_bytes)
    if dims is not None:
        width, height = dims
        if width <= _GEMINI_SMALL_IMAGE_MAX_SIDE and height <= _GEMINI_SMALL_IMAGE_MAX_SIDE:
            return _GEMINI_TILE_TOKENS
        tiles = math.ceil(width / _GEMINI_TILE_SIDE) * math.ceil(height / _GEMINI_TILE_SIDE)
        return max(_GEMINI_TILE_TOKENS, tiles * _GEMINI_TILE_TOKENS)
    # Неизвестный формат или синтетические байты: минимум один тайл + небольшой запас по размеру.
    extra = max(0, (len(image_bytes) - 65_536) // 4096)
    return _GEMINI_TILE_TOKENS + extra


def _decode_data_url_bytes(url: str) -> bytes | None:
    if not url.startswith("data:") or ";base64," not in url:
        return None
    payload = url.split(";base64,", 1)[1]
    try:
        return base64.b64decode(payload, validate=False)
    except Exception:
        return None


def estimate_input_tokens(
    *,
    prompt: str = "",
    messages: list[dict[str, Any]] | None = None,
    system_instruction: str | None = None,
    developer_instruction: str | None = None,
    response_schema: dict[str, Any] | None = None,
    response_schema_name: str = "response",
    response_json: bool = False,
    images: list[bytes] | None = None,
) -> InputTokenEstimate:
    """Построить консервативный локальный прогноз входных токенов запроса."""
    text_tokens = 0
    instruction_tokens = 0
    image_tokens = 0
    image_count = 0

    if system_instruction:
        instruction_tokens += _estimate_text_tokens(system_instruction)
    if developer_instruction:
        instruction_tokens += _estimate_text_tokens(developer_instruction)

    if messages is not None:
        for msg in messages:
            role = str(msg.get("role") or "user").lower()
            content = msg.get("content")
            is_inst = role in ("system", "developer")
            if isinstance(content, str):
                toks = _estimate_text_tokens(content)
                if is_inst:
                    instruction_tokens += toks
                else:
                    text_tokens += toks
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    part_type = part.get("type")
                    if part_type == "text":
                        toks = _estimate_text_tokens(str(part.get("text") or ""))
                        if is_inst:
                            instruction_tokens += toks
                        else:
                            text_tokens += toks
                    elif part_type == "image_url":
                        img_obj = part.get("image_url")
                        url = img_obj.get("url", "") if isinstance(img_obj, dict) else ""
                        raw_img = _decode_data_url_bytes(str(url))
                        image_tokens += (
                            estimate_image_tokens(raw_img)
                            if raw_img is not None
                            else _GEMINI_TILE_TOKENS
                        )
                        image_count += 1
    else:
        text_tokens += _estimate_text_tokens(prompt)
        if images:
            for img in images:
                image_tokens += estimate_image_tokens(img)
                image_count += 1

    schema_tokens = 0
    if response_schema is not None:
        serialized = json.dumps(response_schema, ensure_ascii=False, separators=(",", ":"))
        schema_tokens = (
            _estimate_text_tokens(serialized)
            + _estimate_text_tokens(response_schema_name)
            + _SCHEMA_OVERHEAD
        )
    elif response_json:
        schema_tokens = _JSON_OBJECT_OVERHEAD

    has_payload = text_tokens > 0 or instruction_tokens > 0 or schema_tokens > 0 or image_tokens > 0
    overhead = _BASE_MESSAGE_OVERHEAD if has_payload else 0
    total = text_tokens + instruction_tokens + schema_tokens + image_tokens + overhead
    return InputTokenEstimate(
        total_tokens=total,
        text_tokens=text_tokens,
        instruction_tokens=instruction_tokens,
        schema_tokens=schema_tokens,
        image_tokens=image_tokens,
        image_count=image_count,
    )


def split_work_items_once[T](
    items: Sequence[T],
    *,
    estimate_tokens: Callable[[Sequence[T]], int],
    max_tokens: int,
    work_name: str = "batch",
) -> list[list[T]]:
    """Безопасно разбить батч по границам элементов максимум на 1 уровень (без рекурсии).

    Если исходный батч укладывается в `max_tokens` — возвращает его целиком.
    Если превышает и содержит >= 2 элементов — делит ровно один раз пополам.
    Если элемент неделим или любая из двух половин всё равно больше `max_tokens`,
    возвращает диагностируемый конечный отказ `LlmCallError(outcome="tpm_oversized")`.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens должен быть > 0")
    item_list = list(items)
    if not item_list:
        return []
    total_est = int(estimate_tokens(item_list))
    if total_est <= max_tokens:
        return [item_list]
    if len(item_list) < 2:
        raise LlmCallError(
            f"Запрос ({work_name}) на {total_est} входных токенов превышает допустимое окно "
            f"TPM ({max_tokens}) и неделим по границам работы",
            outcome="tpm_oversized",
            attempts_used=0,
            indeterminate=False,
            quota_kind="tpm_oversized",
        )
    mid = len(item_list) // 2
    left = item_list[:mid]
    right = item_list[mid:]
    left_est = int(estimate_tokens(left))
    right_est = int(estimate_tokens(right))
    if left_est > max_tokens or right_est > max_tokens:
        raise LlmCallError(
            f"Запрос ({work_name}) на {total_est} входных токенов превышает допустимое окно "
            f"TPM ({max_tokens}) даже после одноуровневого разбиения "
            f"(половины: {left_est} и {right_est} токенов); рекурсивное дробление запрещено",
            outcome="tpm_oversized",
            attempts_used=0,
            indeterminate=False,
            quota_kind="tpm_oversized",
        )
    return [left, right]
