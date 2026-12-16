from __future__ import annotations

from functools import cached_property, lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from lecturelog.config.model_policy import (
    DEFAULT_FLASH_MODELS,
    DEFAULT_RENDER_LITE_MODELS,
    DEFAULT_VIDEO_QC_MODELS,
    apply_lite_toggle,
    sanitize_stage_models,
)
from lecturelog.config.quota_policy import QuotaPacingPolicy, build_pacing_policy_from_env

_BASE = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
_YOUTUBE_PROXY_SCHEMES = frozenset({"http", "https", "socks4", "socks4a", "socks5", "socks5h"})
_DEFAULT_FLASH_CSV = ",".join(DEFAULT_FLASH_MODELS)
_DEFAULT_RENDER_LITE_CSV = ",".join(DEFAULT_RENDER_LITE_MODELS)
_DEFAULT_VIDEO_QC_CSV = ",".join(DEFAULT_VIDEO_QC_MODELS)


def _split_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


class TranscribeConfig(BaseSettings):
    model_config = _BASE
    provider: Literal["groq", "deepgram"] = Field("groq", alias="TRANSCRIBE_PROVIDER")
    groq_api_keys_raw: str = Field("", alias="GROQ_API_KEYS")
    deepgram_api_key: SecretStr | None = Field(None, alias="DEEPGRAM_API_KEY")
    deepgram_base_url: str = Field("https://api.deepgram.com", alias="DEEPGRAM_BASE_URL")
    deepgram_model: str = Field("nova-3", alias="DEEPGRAM_MODEL")
    deepgram_language: str = Field("ru", alias="DEEPGRAM_LANGUAGE")
    deepgram_detect_language: bool = Field(False, alias="DEEPGRAM_DETECT_LANGUAGE")
    deepgram_utt_split: float = Field(0.8, alias="DEEPGRAM_UTT_SPLIT", gt=0)
    # Кеш транскриптов для перезапуска без повторной оплаты STT. Пусто — каталог
    # transcript_cache внутри WORK_DIR (вне workspace отдельных задач).
    cache_dir: Path | None = Field(None, alias="TRANSCRIPT_CACHE_DIR")

    @model_validator(mode="after")
    def validate_provider(self) -> TranscribeConfig:
        parts = urlsplit(self.deepgram_base_url)
        allowed_hosts = {
            "api.deepgram.com",
            "api.eu.deepgram.com",
            "api.au.deepgram.com",
        }
        if (
            parts.scheme != "https"
            or parts.hostname not in allowed_hosts
            or parts.username is not None
            or parts.password is not None
            or parts.query
            or parts.fragment
            or parts.path not in ("", "/")
        ):
            raise ValueError("DEEPGRAM_BASE_URL должен быть официальным HTTPS endpoint Deepgram")
        self.deepgram_base_url = self.deepgram_base_url.rstrip("/")
        if self.provider == "groq" and not self.groq_keys:
            raise ValueError("GROQ_API_KEYS обязателен при TRANSCRIBE_PROVIDER=groq")
        if self.provider == "deepgram" and (
            self.deepgram_api_key is None or not self.deepgram_api_key.get_secret_value().strip()
        ):
            raise ValueError("DEEPGRAM_API_KEY обязателен при TRANSCRIBE_PROVIDER=deepgram")
        return self

    @property
    def groq_keys(self) -> list[str]:
        return _split_csv(self.groq_api_keys_raw)


class LlmConfig(BaseSettings):
    # Транспорт LLM работает только через OpenRouter Google AI Studio BYOK:
    # один ключ и base_url. Модели указываются с префиксом `google/gemini-*`
    # без Hydrogen/Pro и без суффиксов маршрутизации OpenRouter.
    model_config = _BASE
    openrouter_key: str = Field(alias="OPENROUTER_API_KEY")
    base_url: str = Field("https://openrouter.ai/api/v1", alias="OPENROUTER_BASE_URL")

    models_split: str = Field(_DEFAULT_FLASH_CSV, alias="LLM_MODELS_SPLIT")
    models_subsplit: str = Field(_DEFAULT_FLASH_CSV, alias="LLM_MODELS_SUBSPLIT")
    # Контрольный профиль оформления остаётся на Flash (эксперименты Lite здесь
    # не включаются по умолчанию и задаются оператором явно при необходимости).
    models_render: str = Field(_DEFAULT_FLASH_CSV, alias="LLM_MODELS_RENDER")
    # Независимый профиль оформления разделов:
    # - flash (по умолчанию): текущий проверенный Flash без Lite и без эвристики;
    # - lite: одиночный Lite с ограниченным исправлением дефектов на Flash;
    # - complexity: локальный выбор по сложности (обычный раздел -> Lite, сложный -> Flash).
    render_profile: Literal["flash", "lite", "complexity"] = Field(
        "flash", alias="LLM_RENDER_PROFILE"
    )
    models_render_lite: str = Field(_DEFAULT_RENDER_LITE_CSV, alias="LLM_MODELS_RENDER_LITE")
    # Потолок ответа (включая reasoning-токены). Обрезанный JSON рвал каталог
    # слайдов молча, поэтому по умолчанию берём предел самих моделей Gemini.
    max_tokens: int = Field(65536, alias="LLM_MAX_TOKENS")
    # Единый бюджет HTTP-отправок на одну логическую операцию (по всем моделям вместе):
    # обязательные стадии получают 3 попытки, опциональные (QC, каталог, верификация) — 2.
    retry_budget_required: int = Field(3, alias="LLM_RETRY_BUDGET_REQUIRED", ge=1)
    retry_budget_optional: int = Field(2, alias="LLM_RETRY_BUDGET_OPTIONAL", ge=1)
    # Общий срок одной логической операции (включает ожидания и сами HTTP-запросы)
    # и таймаут одного HTTP-запроса (ограничивается остатком срока операции).
    operation_deadline_s: float = Field(300.0, alias="LLM_OPERATION_DEADLINE_S", gt=0)
    request_timeout_s: float = Field(120.0, alias="LLM_REQUEST_TIMEOUT_S", gt=0)
    concurrency_subsplit: int = Field(2, alias="LLM_CONCURRENCY_SUBSPLIT")
    concurrency_render: int = Field(5, alias="LLM_CONCURRENCY_RENDER")
    # reasoning effort по стадиям: контентные стадии — medium; на low модель
    # эпизодически игнорирует инструкции промпта (реальный кейс — английские
    # заголовки/секции вопреки требованию русского)
    effort_split: str = Field("medium", alias="LLM_EFFORT_SPLIT")
    effort_subsplit: str = Field("medium", alias="LLM_EFFORT_SUBSPLIT")
    effort_render: str = Field("medium", alias="LLM_EFFORT_RENDER")
    # Отдельный effort для Lite-оформления (пусто — наследует LLM_EFFORT_RENDER).
    effort_render_lite: str = Field("", alias="LLM_EFFORT_RENDER_LITE")
    # Сопоставление слайдов идёт строго структурированными ответами: с ростом
    # reasoning модель хуже держит схему (пропускает обязательные поля), поэтому
    # у матчера свой effort, независимый от контентных стадий.
    effort_slide_match: str = Field("low", alias="LLM_EFFORT_SLIDE_MATCH")
    # Компактное представление транскрипта (планирование с короткими ориентирами,
    # оформление без лишней SRT-разметки). Выключено по умолчанию до живой проверки.
    compact_transcript: bool = Field(False, alias="LLM_COMPACT_TRANSCRIPT")
    # Единый план (темы и разделы за один проход с восстановлением времени по репликам).
    # Выключено по умолчанию до сравнения качества; включается независимо от compact_transcript.
    unified_plan: bool = Field(False, alias="LLM_UNIFIED_PLAN")
    unified_plan_max_input_tokens: int = Field(
        120_000, alias="LLM_UNIFIED_PLAN_MAX_INPUT_TOKENS", ge=1000
    )
    # Оформление разделов парами (до 2 соседних подходящих разделов одной темы за запрос).
    # Выключено по умолчанию до живой проверки полноты; отключение не теряет готовые разделы.
    paired_render: bool = Field(False, alias="LLM_PAIRED_RENDER")
    paired_render_max_input_tokens: int = Field(
        16_000, alias="LLM_PAIRED_RENDER_MAX_INPUT_TOKENS", ge=1000
    )
    paired_render_max_section_input_tokens: int = Field(
        6_000, alias="LLM_PAIRED_RENDER_MAX_SECTION_INPUT_TOKENS", ge=500
    )
    paired_render_max_output_tokens: int = Field(
        32_768, alias="LLM_PAIRED_RENDER_MAX_OUTPUT_TOKENS", ge=1000
    )
    paired_render_max_total_tokens: int = Field(
        48_000, alias="LLM_PAIRED_RENDER_MAX_TOTAL_TOKENS", ge=2000
    )
    # Общий fallback-список для стадий привязки слайдов (обратная совместимость
    # со старыми установками). Пусто — берётся разрешённый Flash-профиль, а не
    # LLM_MODELS_SUBSPLIT, чтобы смена subsplit не переключала привязку неявно.
    models_slide_match: str = Field("", alias="LLM_MODELS_SLIDE_MATCH")
    # Независимые списки для обоих проходов привязки legacy и стадий v2.
    # Пустое значение наследует совместимый разрешённый профиль из
    # LLM_MODELS_SLIDE_MATCH (или дефолтный Flash-профиль, если он тоже пуст).
    models_slide_match_legacy_pass1: str = Field("", alias="LLM_MODELS_SLIDE_MATCH_LEGACY_PASS1")
    models_slide_match_legacy_pass2: str = Field("", alias="LLM_MODELS_SLIDE_MATCH_LEGACY_PASS2")
    models_slide_catalog: str = Field("", alias="LLM_MODELS_SLIDE_CATALOG")
    models_slide_verify: str = Field("", alias="LLM_MODELS_SLIDE_VERIFY")
    # Независимые переключатели Lite (google/gemini-3.5-flash-lite) для массовых
    # вспомогательных операций. Все выключены по умолчанию до живой проверки:
    # отключение одного варианта не затрагивает остальные и не меняет split/render.
    lite_subsplit: bool = Field(False, alias="LLM_LITE_SUBSPLIT")
    lite_slide_match_legacy: bool = Field(False, alias="LLM_LITE_SLIDE_MATCH_LEGACY")
    lite_slide_match_legacy_pass1: bool = Field(False, alias="LLM_LITE_SLIDE_MATCH_LEGACY_PASS1")
    lite_slide_match_legacy_pass2: bool = Field(False, alias="LLM_LITE_SLIDE_MATCH_LEGACY_PASS2")
    lite_slide_catalog: bool = Field(False, alias="LLM_LITE_SLIDE_CATALOG")
    lite_slide_verify: bool = Field(False, alias="LLM_LITE_SLIDE_VERIFY")
    # Общий темп запросов (A2): область лимита = (project_group, model_group).
    # Числовые RPM берутся строго из настроек проекта AI Studio; пусто — явная диагностика
    # без автоматического повышения нагрузки.
    quota_project_group: str = Field("default", alias="LLM_QUOTA_PROJECT_GROUP")
    quota_rpm_utilization: float = Field(0.8, alias="LLM_QUOTA_RPM_UTILIZATION", gt=0, le=1.0)
    quota_tpm_utilization: float = Field(0.8, alias="LLM_QUOTA_TPM_UTILIZATION", gt=0, le=1.0)
    quota_global_max_inflight: int = Field(2, alias="LLM_QUOTA_GLOBAL_MAX_INFLIGHT", ge=1)
    quota_scarce_max_inflight: int = Field(1, alias="LLM_QUOTA_SCARCE_MAX_INFLIGHT", ge=1)
    quota_limits_json: str = Field("", alias="LLM_QUOTA_LIMITS_JSON")
    quota_model_aliases_json: str = Field("", alias="LLM_QUOTA_MODEL_ALIASES_JSON")
    quota_key_projects_json: str = Field("", alias="LLM_QUOTA_KEY_PROJECTS_JSON")
    quota_scarce_models_raw: str = Field("", alias="LLM_QUOTA_SCARCE_MODELS")
    quota_permit_ttl_s: float = Field(30.0, alias="LLM_QUOTA_PERMIT_TTL_S", gt=0)
    quota_permit_heartbeat_s: float = Field(10.0, alias="LLM_QUOTA_PERMIT_HEARTBEAT_S", gt=0)

    @model_validator(mode="after")
    def validate_and_sanitize_models(self) -> LlmConfig:
        if not self.openrouter_key.strip():
            raise ValueError("OPENROUTER_API_KEY обязателен и не может быть пустым")
        split = sanitize_stage_models(
            _split_csv(self.models_split),
            stage="LLM_MODELS_SPLIT",
            fallback_on_empty=DEFAULT_FLASH_MODELS,
        )
        subsplit = apply_lite_toggle(
            sanitize_stage_models(
                _split_csv(self.models_subsplit),
                stage="LLM_MODELS_SUBSPLIT",
                fallback_on_empty=DEFAULT_FLASH_MODELS,
            ),
            enabled=self.lite_subsplit,
            stage="LLM_MODELS_SUBSPLIT",
        )
        render = sanitize_stage_models(
            _split_csv(self.models_render),
            stage="LLM_MODELS_RENDER",
            fallback_on_empty=DEFAULT_FLASH_MODELS,
        )
        render_lite = sanitize_stage_models(
            _split_csv(self.models_render_lite),
            stage="LLM_MODELS_RENDER_LITE",
            fallback_on_empty=DEFAULT_RENDER_LITE_MODELS,
        )
        slide_match = sanitize_stage_models(
            _split_csv(self.models_slide_match),
            stage="LLM_MODELS_SLIDE_MATCH",
            fallback_on_empty=DEFAULT_FLASH_MODELS,
        )
        legacy_pass1 = apply_lite_toggle(
            sanitize_stage_models(
                _split_csv(self.models_slide_match_legacy_pass1),
                stage="LLM_MODELS_SLIDE_MATCH_LEGACY_PASS1",
                fallback_on_empty=slide_match,
            ),
            enabled=self.lite_slide_match_legacy or self.lite_slide_match_legacy_pass1,
            stage="LLM_MODELS_SLIDE_MATCH_LEGACY_PASS1",
        )
        legacy_pass2 = apply_lite_toggle(
            sanitize_stage_models(
                _split_csv(self.models_slide_match_legacy_pass2),
                stage="LLM_MODELS_SLIDE_MATCH_LEGACY_PASS2",
                fallback_on_empty=slide_match,
            ),
            enabled=self.lite_slide_match_legacy or self.lite_slide_match_legacy_pass2,
            stage="LLM_MODELS_SLIDE_MATCH_LEGACY_PASS2",
        )
        catalog = apply_lite_toggle(
            sanitize_stage_models(
                _split_csv(self.models_slide_catalog),
                stage="LLM_MODELS_SLIDE_CATALOG",
                fallback_on_empty=slide_match,
            ),
            enabled=self.lite_slide_catalog,
            stage="LLM_MODELS_SLIDE_CATALOG",
        )
        verify = apply_lite_toggle(
            sanitize_stage_models(
                _split_csv(self.models_slide_verify),
                stage="LLM_MODELS_SLIDE_VERIFY",
                fallback_on_empty=slide_match,
            ),
            enabled=self.lite_slide_verify,
            stage="LLM_MODELS_SLIDE_VERIFY",
        )
        self.models_split = ",".join(split)
        self.models_subsplit = ",".join(subsplit)
        self.models_render = ",".join(render)
        self.models_render_lite = ",".join(render_lite)
        self.models_slide_match = ",".join(slide_match)
        self.models_slide_match_legacy_pass1 = ",".join(legacy_pass1)
        self.models_slide_match_legacy_pass2 = ",".join(legacy_pass2)
        self.models_slide_catalog = ",".join(catalog)
        self.models_slide_verify = ",".join(verify)
        if self.quota_permit_heartbeat_s >= self.quota_permit_ttl_s:
            raise ValueError(
                "LLM_QUOTA_PERMIT_HEARTBEAT_S должен быть строго меньше LLM_QUOTA_PERMIT_TTL_S"
            )
        # Валидируем политику квот сразу при старте, чтобы опечатки в JSON/RPM
        # ловились до запуска воркера.
        _ = self.pacing_policy
        return self

    @property
    def split_models(self) -> list[str]:
        return _split_csv(self.models_split)

    @property
    def subsplit_models(self) -> list[str]:
        return _split_csv(self.models_subsplit)

    @property
    def render_models(self) -> list[str]:
        return _split_csv(self.models_render)

    @property
    def render_lite_models(self) -> list[str]:
        return _split_csv(self.models_render_lite)

    @property
    def effort_render_lite_resolved(self) -> str:
        return self.effort_render_lite.strip() or self.effort_render

    @property
    def slide_match_models(self) -> list[str]:
        return _split_csv(self.models_slide_match)

    @property
    def slide_match_legacy_pass1_models(self) -> list[str]:
        return _split_csv(self.models_slide_match_legacy_pass1)

    @property
    def slide_match_legacy_pass2_models(self) -> list[str]:
        return _split_csv(self.models_slide_match_legacy_pass2)

    @property
    def slide_catalog_models(self) -> list[str]:
        return _split_csv(self.models_slide_catalog)

    @property
    def slide_verify_models(self) -> list[str]:
        return _split_csv(self.models_slide_verify)

    @property
    def pacing_policy(self) -> QuotaPacingPolicy:
        return build_pacing_policy_from_env(
            default_project_group=self.quota_project_group,
            rpm_utilization=self.quota_rpm_utilization,
            tpm_utilization=self.quota_tpm_utilization,
            global_max_inflight=self.quota_global_max_inflight,
            scarce_max_inflight=self.quota_scarce_max_inflight,
            limits_json=self.quota_limits_json,
            model_aliases_json=self.quota_model_aliases_json,
            key_projects_json=self.quota_key_projects_json,
            scarce_models=_split_csv(self.quota_scarce_models_raw),
        )


class FramesConfig(BaseSettings):
    # Стадия извлечения кадров из видео (дизайн 2026-07-05-video-frames-design.md).
    # Модели VLM — обычный fallback-список через ModelCooldown; QC по умолчанию на Flash,
    # Lite включается явным переключателем LLM_LITE_VIDEO_SLIDES=true.
    model_config = _BASE
    enabled: bool = Field(True, alias="FRAMES_ENABLED")
    models_raw: str = Field(_DEFAULT_VIDEO_QC_CSV, alias="LLM_MODELS_VIDEO_SLIDES")
    lite_qc: bool = Field(False, alias="LLM_LITE_VIDEO_SLIDES")
    effort: str = Field("medium", alias="LLM_EFFORT_VIDEO_SLIDES")
    # Классификация режимов — 1-2 вызова на лекцию, но её решения (тип, bbox,
    # board_kind) самые нагруженные: тяжёлая модель + high почти бесплатны.
    # На medium модель недетерминированно путала слайды с доской (реальный
    # кейс: ч/б board-рендер слайдовых сегментов). QC — на дешёвом списке выше.
    classify_models_raw: str = Field(_DEFAULT_FLASH_CSV, alias="LLM_MODELS_FRAMES_CLASSIFY")
    classify_effort: str = Field("high", alias="LLM_EFFORT_FRAMES_CLASSIFY")

    @model_validator(mode="after")
    def validate_and_sanitize_models(self) -> FramesConfig:
        qc = apply_lite_toggle(
            sanitize_stage_models(
                _split_csv(self.models_raw),
                stage="LLM_MODELS_VIDEO_SLIDES",
                fallback_on_empty=DEFAULT_VIDEO_QC_MODELS,
            ),
            enabled=self.lite_qc,
            stage="LLM_MODELS_VIDEO_SLIDES",
        )
        classify = sanitize_stage_models(
            _split_csv(self.classify_models_raw),
            stage="LLM_MODELS_FRAMES_CLASSIFY",
            fallback_on_empty=DEFAULT_FLASH_MODELS,
        )
        self.models_raw = ",".join(qc)
        self.classify_models_raw = ",".join(classify)
        return self

    @property
    def models(self) -> list[str]:
        return _split_csv(self.models_raw)

    @property
    def classify_models(self) -> list[str]:
        return _split_csv(self.classify_models_raw)


class DocumentSlidesConfig(BaseSettings):
    model_config = _BASE
    alignment_mode: Literal["legacy", "shadow", "v2"] = Field(
        "legacy", alias="DOCUMENT_SLIDE_ALIGNMENT_MODE"
    )
    candidate_limit: int = Field(5, ge=1, le=12, alias="DOCUMENT_SLIDE_CANDIDATE_LIMIT")
    neighbor_radius: int = Field(1, ge=0, le=3, alias="DOCUMENT_SLIDE_NEIGHBOR_RADIUS")
    deck_min_supported_ratio: float = Field(
        0.08, ge=0.0, le=1.0, alias="DOCUMENT_SLIDE_DECK_MIN_SUPPORTED_RATIO"
    )


class DatabaseConfig(BaseSettings):
    model_config = _BASE
    url: str = Field(alias="DATABASE_URL")


class S3Config(BaseSettings):
    # Два endpoint'а на один MinIO: internal — движок внутри docker-сети;
    # public (опц.) — хост для presigned в браузер. Без public presigned наружу не выдаётся.
    model_config = _BASE
    internal_endpoint: str = Field(alias="S3_INTERNAL_ENDPOINT")
    public_endpoint: str | None = Field(None, alias="S3_PUBLIC_ENDPOINT")
    bucket: str = Field(alias="S3_BUCKET")
    access_key: str = Field(alias="S3_ACCESS_KEY")
    secret_key: str = Field(alias="S3_SECRET_KEY")
    region: str = Field("us-east-1", alias="S3_REGION")
    presign_expiry: int = Field(3600, alias="S3_PRESIGN_EXPIRY")


class WorkerConfig(BaseSettings):
    model_config = _BASE
    max_concurrent_tasks: int = Field(2, alias="MAX_CONCURRENT_TASKS")
    # TTL-очистка workspace упавших задач (см. docs/plans/2026-07-15-disk-cleanup-design.md).
    cleanup_enabled: bool = Field(True, alias="WORK_DIR_CLEANUP_ENABLED")
    failed_retention_hours: float = Field(
        24, alias="WORK_DIR_FAILED_RETENTION_HOURS", ge=0, le=24 * 3650
    )
    sweep_interval_minutes: float = Field(
        60, alias="WORK_DIR_SWEEP_INTERVAL_MINUTES", gt=0, le=60 * 24 * 365
    )
    # Срок хранения неиспользуемой записи кеша транскриптов (по mtime записи).
    # Не меньше срока workspace упавшей задачи: кеш для того и нужен, чтобы
    # перезапуск после удаления workspace не платил за STT повторно.
    transcript_cache_retention_days: float = Field(
        30, alias="TRANSCRIPT_CACHE_RETENTION_DAYS", gt=0, le=365
    )
    # Исключительное владение задачей (lease + heartbeat + автоподбор после рестарта).
    lease_seconds: float = Field(60.0, alias="TASK_LEASE_SECONDS", gt=0)
    heartbeat_interval_seconds: float = Field(20.0, alias="TASK_HEARTBEAT_INTERVAL_SECONDS", gt=0)
    recovery_poll_interval_seconds: float = Field(
        5.0, alias="TASK_RECOVERY_POLL_INTERVAL_SECONDS", gt=0
    )
    task_deadline_hours: float = Field(48.0, alias="TASK_DEADLINE_HOURS", gt=0)
    # Автоматическое откладывание и возобновление после исчерпания дневной квоты (RPD).
    quota_defer_enabled: bool = Field(True, alias="TASK_QUOTA_DEFER_ENABLED")
    quota_wait_deadline_hours: float = Field(48.0, alias="TASK_QUOTA_WAIT_DEADLINE_HOURS", gt=0)
    quota_wakeup_stagger_seconds: float = Field(
        5.0, alias="TASK_QUOTA_WAKEUP_STAGGER_SECONDS", ge=0
    )

    @model_validator(mode="after")
    def validate_cache_retention(self) -> WorkerConfig:
        if self.transcript_cache_retention_days * 24 < self.failed_retention_hours:
            raise ValueError(
                "TRANSCRIPT_CACHE_RETENTION_DAYS (в часах) не может быть меньше "
                "WORK_DIR_FAILED_RETENTION_HOURS"
            )
        if self.heartbeat_interval_seconds >= self.lease_seconds:
            raise ValueError(
                "TASK_HEARTBEAT_INTERVAL_SECONDS должен быть строго меньше TASK_LEASE_SECONDS"
            )
        return self


class MediaConfig(BaseSettings):
    model_config = _BASE
    target_resolution: str = Field("720", alias="VIDEO_TARGET_RESOLUTION")
    # Прокси только для YouTube: датацентровый IP сервера ловит LOGIN_REQUIRED,
    # поэтому трафик YouTube уводится наружу, а остальные источники качаются напрямую.
    youtube_proxy: str | None = Field(None, alias="YOUTUBE_PROXY")

    @field_validator("youtube_proxy")
    @classmethod
    def normalize_youtube_proxy(cls, value: str | None) -> str | None:
        # Пустая/пробельная переменная — это «прокси не настроен», а не URL:
        # иначе в yt-dlp уедет невалидный --proxy.
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            return None
        if any(ch.isspace() for ch in normalized):
            raise ValueError("YOUTUBE_PROXY не должен содержать пробельные символы")
        if normalized.startswith("-"):
            raise ValueError("YOUTUBE_PROXY не может начинаться с '-'")

        has_scheme = "://" in normalized
        candidate = normalized if has_scheme else f"http://{normalized}"
        try:
            parsed = urlsplit(candidate)
            port = parsed.port
        except ValueError as exc:
            raise ValueError(
                "YOUTUBE_PROXY должен быть корректным URL прокси или host:port"
            ) from exc

        if has_scheme and parsed.scheme.lower() not in _YOUTUBE_PROXY_SCHEMES:
            raise ValueError(
                "YOUTUBE_PROXY поддерживает только схемы "
                "http, https, socks4, socks4a, socks5, socks5h"
            )
        hostport = parsed.netloc.rpartition("@")[2]
        if not parsed.hostname or hostport.endswith(":"):
            raise ValueError("YOUTUBE_PROXY должен содержать корректный хост и порт")
        if not has_scheme and port is None:
            raise ValueError("YOUTUBE_PROXY без схемы должен быть в формате host:port")
        if port is not None and not 1 <= port <= 65535:
            raise ValueError("YOUTUBE_PROXY: порт должен быть в диапазоне 1..65535")
        return normalized

    @field_validator("target_resolution")
    @classmethod
    def validate_target_resolution(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized == "best":
            return normalized
        try:
            resolution = int(normalized)
        except ValueError as exc:
            raise ValueError(
                "VIDEO_TARGET_RESOLUTION должен быть best или числом 144..4320"
            ) from exc
        if not 144 <= resolution <= 4320:
            raise ValueError("VIDEO_TARGET_RESOLUTION должен быть в диапазоне 144..4320")
        return str(resolution)


class WebhookConfig(BaseSettings):
    # Оба поля опциональны: режим вебхука включается только при заданном callback_url.
    # Без URL движок работает автономно (поллинг-эндпоинты), поведение не меняется.
    model_config = _BASE
    callback_url: str | None = Field(None, alias="PLATFORM_CALLBACK_URL")
    secret: str | None = Field(None, alias="LECTURELOG_WEBHOOK_SECRET")


class AppConfig(BaseSettings):
    # Сборка под-конфигов как computed-полей: каждый блок сам читает env,
    # поэтому AppConfig не объявляет собственных env-полей и ничего не валидирует напрямую.
    model_config = _BASE

    def model_post_init(self, __context: object) -> None:
        # Форсируем создание под-конфигов сразу, чтобы ключ выбранного
        # STT-провайдера и остальные required-поля проверялись при построении AppConfig.
        _ = (
            self.transcribe,
            self.llm,
            self.database,
            self.s3,
            self.worker,
            self.media,
            self.webhook,
            self.frames,
            self.document_slides,
        )

    @computed_field  # type: ignore[prop-decorator]
    @cached_property
    def transcribe(self) -> TranscribeConfig:
        return TranscribeConfig()

    @computed_field  # type: ignore[prop-decorator]
    @cached_property
    def llm(self) -> LlmConfig:
        return LlmConfig()

    @computed_field  # type: ignore[prop-decorator]
    @cached_property
    def database(self) -> DatabaseConfig:
        return DatabaseConfig()

    @computed_field  # type: ignore[prop-decorator]
    @cached_property
    def s3(self) -> S3Config:
        return S3Config()

    @computed_field  # type: ignore[prop-decorator]
    @cached_property
    def worker(self) -> WorkerConfig:
        return WorkerConfig()

    @computed_field  # type: ignore[prop-decorator]
    @cached_property
    def media(self) -> MediaConfig:
        return MediaConfig()

    @computed_field  # type: ignore[prop-decorator]
    @cached_property
    def webhook(self) -> WebhookConfig:
        return WebhookConfig()

    @computed_field  # type: ignore[prop-decorator]
    @cached_property
    def frames(self) -> FramesConfig:
        return FramesConfig()

    @computed_field  # type: ignore[prop-decorator]
    @cached_property
    def document_slides(self) -> DocumentSlidesConfig:
        return DocumentSlidesConfig()


@lru_cache
def get_config() -> AppConfig:
    return AppConfig()
