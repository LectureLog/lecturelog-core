# Процедура проверки Google AI Studio BYOK до живого запуска

LectureLog Core разрешает генерацию только через **Google AI Studio BYOK** в OpenRouter:

- каждый HTTP-запрос отправляется с `provider: {"only": ["google-ai-studio"], "allow_fallbacks": false}`;
- разрешены только модели `google/gemini-*` без Hydrogen/Pro (`gemini-*-pro`, `hydrogen`), без `gemma`, без сторонних провайдеров и без OpenRouter-суффиксов (`:free`, `:nitro`, `:floor`);
- прежние настройки со смешанными списками (например, содержащими Hydrogen/Pro или `gemma`) санитизируются на старте с предупреждением в лог; если безопасных кандидатов не остаётся, запуск падает до первого HTTP-запроса;
- продовые настройки в `deploy/` не изменяются автоматически.

## 1. Настройка OpenRouter и отключение shared capacity

Перед живым запуском проверьте в панели OpenRouter (**Settings → Integrations → Google AI Studio**):

1. Подключён ключ вашего проекта Google AI Studio (BYOK).
2. Включён режим **Always use this key** и **отключён fallback на общую оплачиваемую ёмкость OpenRouter (shared capacity / OpenRouter credits)** — при исчерпании квоты или ошибке ключа OpenRouter обязан вернуть ошибку, а не переключить запрос на чужую/платную ёмкость.
3. Лимиты RPM/TPM/RPD проверены в [Google AI Studio Rate Limits](https://aistudio.google.com/rate-limit) для того же проекта.

## 2. Независимые маршруты по стадиям

Каждая стадия задаётся своей переменной окружения. Смена маршрута одной стадии не переключает прочие. Контрольный профиль оформления (`LLM_MODELS_RENDER`) по умолчанию остаётся на Flash (без Lite).

| Стадия | Переменная окружения | Наследование при пустом значении |
| --- | --- | --- |
| Разбиение на темы | `LLM_MODELS_SPLIT` | `google/gemini-3.6-flash,google/gemini-3.5-flash` |
| Разбиение тем на разделы | `LLM_MODELS_SUBSPLIT` | `google/gemini-3.6-flash,google/gemini-3.5-flash` |
| Оформление разделов (контроль Flash) | `LLM_MODELS_RENDER` | `google/gemini-3.6-flash,google/gemini-3.5-flash` |
| Общий резерв стадий слайдов (совместимость) | `LLM_MODELS_SLIDE_MATCH` | `google/gemini-3.6-flash,google/gemini-3.5-flash` |
| Привязка слайдов legacy, проход 1 (темы) | `LLM_MODELS_SLIDE_MATCH_LEGACY_PASS1` | `LLM_MODELS_SLIDE_MATCH` |
| Привязка слайдов legacy, проход 2 (разделы) | `LLM_MODELS_SLIDE_MATCH_LEGACY_PASS2` | `LLM_MODELS_SLIDE_MATCH` |
| Каталог слайдов v2 | `LLM_MODELS_SLIDE_CATALOG` | `LLM_MODELS_SLIDE_MATCH` |
| Проверка / grounding v2 | `LLM_MODELS_SLIDE_VERIFY` | `LLM_MODELS_SLIDE_MATCH` |
| Классификация режимов видео | `LLM_MODELS_FRAMES_CLASSIFY` | `google/gemini-3.6-flash,google/gemini-3.5-flash` |
| QC и подписи кадров | `LLM_MODELS_VIDEO_SLIDES` | `google/gemini-3.5-flash-lite,google/gemini-3.6-flash,google/gemini-3.5-flash` |

## 3. Preflight-проверка до живого запуска

### Локальная проверка конфигурации (dry-run)

```bash
uv run python scripts/check_byok.py --dry-run
```

Проверяет политику моделей и печатает итоговые списки по всем стадиям без сетевых запросов.
**Важно:** `--dry-run` возвращает `ready_for_live_run: false` и **не является разрешением на живой прогон**.

### Подтверждение живого маршрута BYOK

```bash
uv run python scripts/check_byok.py
```

Для каждой уникальной модели из конфигурации скрипт:

1. Отправляет минимальный запрос в `/chat/completions` с `provider: {"only": ["google-ai-studio"], "allow_fallbacks": false}`.
2. Запрашивает `/generation?id=<id>` и проверяет `is_byok == true` и `provider_name == "Google AI Studio"`.
3. Завершается с кодом `0` и статусом `READY FOR LIVE RUN` **только** если подтверждены все модели.

Если хотя бы одна модель вернула `401`/`403`/`404`, не подтвердила `is_byok=true` или ушла на другого провайдера, скрипт завершается с кодом `1` (`NOT READY FOR LIVE RUN`). Неподтверждённый маршрут запрещает живой прогон до устранения причины.
