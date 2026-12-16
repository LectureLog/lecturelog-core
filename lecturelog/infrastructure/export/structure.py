from __future__ import annotations

from pathlib import Path

from lecturelog.domain.models import Topic


def task_results_prefix(task_id: str) -> str:
    """Корневой префикс результатов задачи в хранилище."""
    return f"results/{task_id}/"


def attempt_results_prefix(task_id: str, attempt_id: str) -> str:
    """Изолированный неизменяемый префикс публикации конкретной попытки."""
    return f"results/{task_id}/attempts/{attempt_id}/"


def is_valid_task_result_prefix(task_id: str, result_path: str | None) -> bool:
    """Проверить, что result_path указывает на legacy-префикс или попытку этой задачи."""
    if not result_path:
        return False
    base = task_results_prefix(task_id)
    if result_path == base:
        return True
    attempts_base = f"{base}attempts/"
    if not result_path.startswith(attempts_base) or not result_path.endswith("/"):
        return False
    attempt_id = result_path[len(attempts_base) : -1]
    return bool(
        attempt_id
        and "/" not in attempt_id
        and "\\" not in attempt_id
        and attempt_id not in (".", "..")
    )


def result_key(
    path: Path,
    output_root: Path,
    task_id: str,
    *,
    result_prefix: str | None = None,
) -> str:
    """ЕДИНАЯ формула ключа MinIO для объекта результата.

    Один источник истины для заливки объектов и для structure.json —
    ключи в дереве обязаны совпадать с реально залитыми объектами.
    """
    rel = Path(path).relative_to(output_root).as_posix()
    prefix = (result_prefix or task_results_prefix(task_id)).rstrip("/")
    return f"{prefix}/output/{rel}"


def transcript_result_key(task_id: str, *, result_prefix: str | None = None) -> str:
    """Ключ SRT в постоянном результате задачи.

    После успешной обработки worker удаляет локальный workspace, поэтому
    endpoint транскрипта для завершённой задачи читает этот объект из MinIO.
    """
    prefix = (result_prefix or task_results_prefix(task_id)).rstrip("/")
    return f"{prefix}/output/transcript.srt"


def structure_result_key(task_id: str, *, result_prefix: str | None = None) -> str:
    """Ключ structure.json (канонический указатель для читального зала или внутри попытки)."""
    prefix = (result_prefix or task_results_prefix(task_id)).rstrip("/")
    return f"{prefix}/output/structure.json"


def build_structure(
    topics: list[Topic],
    media_targets: list[Path],
    slide_targets: dict[int, Path] | list[Path],
    output_root: Path,
    task_id: str,
    media_kind: str,
    metadata: dict[str, object] | None = None,
    *,
    result_prefix: str | None = None,
) -> dict:
    """Сериализовать домен Topic/Section в нейтральное дерево structure.json.

    ЛОВУШКА УРОВНЕЙ:
      - structure.sections  <- topics      (домен Topic, ВЕРХНИЙ уровень)
      - subtopics           <- topic.sections (домен Section)
    media.key / slide_keys строятся ТОЙ ЖЕ формулой ключа (result_key),
    что и реальная заливка -> 100% совпадение с объектами MinIO.
    content_md = Section.content (markdown, как вставляется в конспект.md).
    """
    # Плоский список секций в порядке обхода — для сопоставления с media_targets
    # (медиа нумеруются глобально по плоскому списку секций, как в exporter).
    all_sections = [s for t in topics for s in t.sections]

    # source.duration — end последней секции; пустые темы/секции -> None.
    duration = all_sections[-1].end if all_sections else None

    sections_tree: list[dict] = []
    global_idx = 0
    for topic in topics:
        # Уровень структуры sections == домен Topic.
        subtopics: list[dict] = []
        for section in topic.sections:
            # Уровень subtopics == домен Section.
            media = None
            if global_idx < len(media_targets):
                media = {
                    "kind": media_kind,
                    "start": section.start,
                    "end": section.end,
                    "key": result_key(
                        media_targets[global_idx],
                        output_root,
                        task_id,
                        result_prefix=result_prefix,
                    ),
                }

            # slide_nums[i] соответствует slide_keys[i] — глобальный номер кадра,
            # тот же N, что в маркерах <!-- slide:N --> внутри content_md.
            slide_keys: list[str] = []
            slide_nums: list[int] = []
            for slide_idx in section.slide_indices:
                target = (
                    slide_targets.get(slide_idx)
                    if isinstance(slide_targets, dict)
                    else slide_targets[slide_idx - 1]
                    if 0 < slide_idx <= len(slide_targets)
                    else None
                )
                if target is not None:
                    slide_keys.append(
                        result_key(
                            target,
                            output_root,
                            task_id,
                            result_prefix=result_prefix,
                        )
                    )
                    slide_nums.append(slide_idx)

            subtopics.append(
                {
                    "title": section.title,
                    "media": media,
                    "slide_keys": slide_keys,
                    "slide_nums": slide_nums,
                    "content_md": section.content,
                }
            )
            global_idx += 1

        sections_tree.append({"title": topic.title, "subtopics": subtopics})

    result: dict = {
        "source": {"title": None, "kind": media_kind, "duration": duration},
        "sections": sections_tree,
    }
    if metadata is not None:
        result["metadata"] = metadata
    return result
