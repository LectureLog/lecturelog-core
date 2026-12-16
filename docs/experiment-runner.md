# Воспроизводимый стенд сравнительных прогонов

Модуль [`lecturelog/benchmarks/experiment_runner.py`](../lecturelog/benchmarks/experiment_runner.py) и CLI [`scripts/experiment_runner.py`](../scripts/experiment_runner.py) реализуют воспроизводимые сравнительные прогоны (контроль против опыта) на зафиксированных входах и реальных компонентах ядра (`LlmClient`, `GlobalQuotaPacer`, `RouterTelemetryRegistry`, `GeminiStructurizer`, `ObsidianExporter`).

> **Безопасность данных:** исходные лекции, SRT, PDF/PPTX, `manifest.json` с локальными путями, каталоги прогонов, `blinding_key.json` и API-ключи хранятся **строго вне Git**. Закрытый `holdout` (`compilers-riscv`, `db-2026-10-07`, `komp3`) программно блокируется.

## 1. Режимы выполнения (сеть выключена по умолчанию)

- **`mock` (по умолчанию)** — полностью offline, без внешних HTTP-запросов и API-ключей. Запросы идут через реальный `openai.AsyncOpenAI`, `LlmClient`, `GlobalQuotaPacer` и `MockOpenRouterTransport`. Метрики помечаются `measurement_kind="mock"` и **не считаются** подтверждением качества модели.
- **`replay`** — полностью offline-воспроизведение заранее записанных ответов (`replay_file`). Метрики помечаются `measurement_kind="replayed"`.
- **`live` (только по явному флагу `--live` / `allow_live=True`)** — живой прогон через Google AI Studio BYOK:
  1. Перед первым запросом обязательно подтверждение условий BYOK (тикет 23): `scripts/check_byok.py --live-probe` (`ready_for_live_run=True` для всех моделей эксперимента).
  2. Все запросы идут строго последовательно через действующий `GlobalQuotaPacer` (тикет 09) и `LlmClient` — обход диспетчера отдельным клиентом запрещён.
  3. Все повторы учитываются в лимите серии (`budget.max_requests`, `budget.max_input_tokens`) с защитным резервом (`reserve_requests`, `reserve_input_tokens`). При достижении лимита серия останавливается **до** превышения резерва, сохраняет прогресс в `state.json` со статусом `incomplete_budget` и помечает проверку как **не пройденную** (`verification_passed=False`).

## 2. Стадии и изоляция кеша

Параметр `stage` в конфигурации задаёт область сравнения без перезапуска независимых дорогих операций:

- `plan` — только планирование (`split_topics` + `subsplit`) на фиксированном SRT; сохраняет `plan.json`, не запускает оформление.
- `subsplit` — только разбиение тем на разделы по фиксированным `srt_path` и `topics_path`.
- `render` — только оформление разделов по фиксированным `srt_path` и `plan_path` (и опциональным слайдам), без повторного `split`/`subsplit`.
- `full` — полный путь `GeminiStructurizer.structurize` + экспорт `structure.json` и `конспект.md`.

Параметр `cache_mode` разделяет замеры:
- `cold` — холодная генерация (изолированный пустой кеш, `checkpoint_hits=0`).
- `warm_resume` — возобновление на предзаполненном изолированном кеше; метрики `cold` и `warm_resume` выводятся в отчёте раздельно.

Каждый прогон фиксирует в `state.json`: `git_revision`, контрольные суммы всех входов (`input_checksums`), версии промптов (`prompt_versions`), списки моделей, `effort`, опции, режим, `cache_namespace`, причины пропусков и телеметрию.

## 3. Повторение прогона, возобновление и отчёт

### Быстрый offline-демо прогон (без ключей и сети)

```bash
uv run python scripts/experiment_runner.py demo --output-dir /path/outside-git/demo-exp
```

### Запуск серии по конфигурации (offline по умолчанию)

```bash
uv run python scripts/experiment_runner.py run /path/outside-git/experiment.json
```

Если серия прервалась по бюджету или ошибке, повторный запуск той же команды с тем же `output_dir` (при необходимости с увеличенным бюджетом) автоматически пропустит уже подтверждённые прогоны без дублирования результатов.

### Живой прогон (после подтверждения BYOK)

1. Подтвердите маршрут BYOK:
   ```bash
   uv run python scripts/check_byok.py --live-probe
   ```
2. Запустите серию с явным флагом `--live` и заданным `budget`:
   ```bash
   uv run python scripts/experiment_runner.py run /path/outside-git/experiment.json --live
   ```

### Повторное формирование отчёта

```bash
uv run python scripts/experiment_runner.py report /path/outside-git/exp_out/state.json \
  --output /path/outside-git/exp_out/comparison_report.md \
  --json-output /path/outside-git/exp_out/comparison_report.json
```

Отчёт показывает:
- попытки (HTTP), входные/выходные токены, оценки (`estimated_input_tokens`), медианную задержку генерации, время ожидания квоты (`pacing_wait_ms`), долю завершения;
- стоимость в запросах и токенах **на одно завершение с учётом всех сбоев и повторов** (при нуле завершений — абсолютный расход);
- исходные измерения каждой пары `(контроль, опыт)` по каждой лекции;
- явную маркировку типа данных (`measured` / `mock` / `replayed` / `estimated`) и полноты серии.

### Подготовка анонимизированного комплекта для слепого судьи

```bash
uv run python scripts/experiment_runner.py prepare-blind /path/outside-git/experiment.json \
  --output-dir /path/outside-git/blind_bundles
```

Для каждой завершённой пары создаётся:
- `<output_dir>/<lecture_id>/judge_workspace/pass_a/` — `transcript.srt`, `candidate_A_note.md`, `candidate_B_note.md`, `speech_segments.json`, `source_hashes.json` (без имён профилей, моделей и подсказок);
- `<output_dir>/<lecture_id>/judge_workspace/pass_b_diagnostics/` — санитизированная диагностика;
- `<output_dir>/<lecture_id>/blinding_key.json` — таблица соответствия (`mapping`), хранящаяся **строго за пределами** `judge_workspace/`.

Передайте судье только каталог `judge_workspace/`. Отчёты сравнения, слепые оценки и зафиксированные ограничения передаются в живую приёмку (тикет 22).
