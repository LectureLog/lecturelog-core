# Процедура проверки Google AI Studio BYOK до живого запуска

LectureLog Core разрешает генерацию только через **Google AI Studio BYOK** в OpenRouter:

- каждый HTTP-запрос отправляется с `provider: {"only": ["google-ai-studio"], "allow_fallbacks": false}`;
- разрешены только модели `google/gemini-*` без Hydrogen/Pro (`gemini-*-pro`, `hydrogen`), без `gemma`, без сторонних провайдеров и без OpenRouter-суффиксов (`:free`, `:nitro`, `:floor`);
- прежние настройки со смешанными списками (например, содержащими Hydrogen/Pro или `gemma`) санитизируются на старте с предупреждением в лог; если безопасных кандидатов не остаётся, запуск падает до первого HTTP-запроса;
- в рантайме `LlmClient.call` дополнительно проверяет `usage`: при `usage.is_byok=false` или списанной стоимости `usage.cost` / `usage.total_cost > 0` без подтверждения `is_byok=true` вызов немедленно останавливается ошибкой нарушения политики BYOK без повторов на другие модели;
- продовые настройки в `deploy/` не изменяются автоматически.

## 1. Настройка OpenRouter и отключение shared capacity

Перед живым запуском проверьте в панели OpenRouter (**Settings → Integrations → Google AI Studio**):

1. Ключ вашего проекта Google AI Studio (BYOK) подключён и находится в секции **Prioritized** (не *Fallback*).
2. Включён тумблер **`Never use shared capacity`** — при исчерпании квоты или ошибке BYOK-ключа OpenRouter обязан вернуть ошибку, а не переключить запрос на общую оплачиваемую ёмкость OpenRouter (shared capacity / OpenRouter credits).
3. Лимиты RPM/TPM/RPD проверены в [Google AI Studio Rate Limits](https://aistudio.google.com/rate-limit) для того же проекта.

## 2. Независимые маршруты по стадиям

Каждая стадия задаётся своей переменной окружения. Смена маршрута одной стадии не переключает прочие. Контрольный профиль оформления (`LLM_MODELS_RENDER`) по умолчанию остаётся на Flash (без Lite).

| Стадия | Переменная окружения | Наследование при пустом значении |
| --- | --- | --- |
| Разбиение на темы | `LLM_MODELS_SPLIT` | `google/gemini-3.6-flash,google/gemini-3.8-flash` |
| Разбиение тем на разделы | `LLM_MODELS_SUBSPLIT` | `google/gemini-3.6-flash,google/gemini-3.8-flash` |
| Оформление разделов (контроль Flash) | `LLM_MODELS_RENDER` | `google/gemini-3.6-flash,google/gemini-3.8-flash` |
| Общий резерв стадий слайдов (совместимость) | `LLM_MODELS_SLIDE_MATCH` | `google/gemini-3.6-flash,google/gemini-3.8-flash` |
| Привязка слайдов legacy, проход 1 (темы) | `LLM_MODELS_SLIDE_MATCH_LEGACY_PASS1` | `LLM_MODELS_SLIDE_MATCH` |
| Привязка слайдов legacy, проход 2 (разделы) | `LLM_MODELS_SLIDE_MATCH_LEGACY_PASS2` | `LLM_MODELS_SLIDE_MATCH` |
| Каталог слайдов v2 | `LLM_MODELS_SLIDE_CATALOG` | `LLM_MODELS_SLIDE_MATCH` |
| Проверка / grounding v2 | `LLM_MODELS_SLIDE_VERIFY` | `LLM_MODELS_SLIDE_MATCH` |
| Классификация режимов видео | `LLM_MODELS_FRAMES_CLASSIFY` | `google/gemini-3.6-flash,google/gemini-3.8-flash` |
| QC и подписи кадров | `LLM_MODELS_VIDEO_SLIDES` | `google/gemini-3.5-flash-lite,google/gemini-3.6-flash,google/gemini-3.8-flash` |

## 3. Двухшаговая preflight-проверка до живого запуска

### Локальная проверка конфигурации (`--dry-run`)

```bash
uv run python scripts/check_byok.py --dry-run
```

Проверяет политику моделей и печатает итоговые списки по всем стадиям без сетевых запросов.
**Важно:** `--dry-run` возвращает `route_confirmed: false`, `ready_for_live_run: false` и **не является разрешением на живой прогон**.

### Шаг 1. Безопасная read-only проверка (по умолчанию, 0 вызовов `/chat/completions`)

```bash
uv run python scripts/check_byok.py
```

Не тратит квоты и деньги, не отправляет `/chat/completions`:

1. Запрашивает `GET /api/v1/key` и проверяет валидность ключа OpenRouter (выводит только обезличенные параметры `is_free_tier`, `limit`, `limit_remaining`, `include_byok_in_limit`, без секрета).
2. Для каждой уникальной модели запрашивает `GET /api/v1/models/{author}/{slug}/endpoints` и проверяет наличие эндпоинта с тегом `google-ai-studio`, активный статус `status == 0` и поддержку `structured_outputs`.
3. Завершается с кодом `0` только если и конфигурация, и `/api/v1/key`, и все эндпоинты `google-ai-studio` прошли проверку.

**Важно:** в read-only режиме `route_confirmed: false` и `ready_for_live_run: false`, так как UI-тумблер **`Never use shared capacity`** и живой BYOK-маршрут не подтверждались пробой.

### Шаг 2. Opt-in подтверждение живого маршрута BYOK (`--live-probe`)

```bash
uv run python scripts/check_byok.py --live-probe
```

Сначала выполняет read-only проверки из шага 1, и **только после их успешного прохождения** для каждой уникальной модели:

1. Отправляет минимальный запрос в `POST /chat/completions` с `provider: {"only": ["google-ai-studio"], "allow_fallbacks": false}`.
2. Запрашивает `GET /generation?id=<id>` и проверяет `is_byok == true`, `provider_name == "Google AI Studio"` и отсутствие списанной стоимости OpenRouter (`cost == 0` / `total_cost == 0`, если поле присутствует).
3. Завершается с кодом `0` и статусом `READY FOR LIVE RUN` **только** если подтверждены все модели.

Если хотя бы одна модель вернула `401`/`403`/`404`, не подтвердила `is_byok=true`, списала положительный `cost`/`total_cost` или ушла на другого провайдера, скрипт завершается с кодом `1` (`NOT READY FOR LIVE RUN`). Неподтверждённый маршрут запрещает живой прогон до устранения причины.
