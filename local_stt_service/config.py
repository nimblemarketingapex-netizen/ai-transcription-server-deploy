from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    HOST: str = "0.0.0.0"
    PORT: int = 8088
    REDIS_URL: str = "redis://127.0.0.1:6379/0"
    QUEUE_NAME: str = "stt"
    QUEUE_SHORT: str = "stt-short"
    QUEUE_MID: str = "stt-mid"
    QUEUE_LONG: str = "stt-long"
    SHORT_MAX_MINUTES: int = 10
    MID_MAX_MINUTES: int = 40
    AUTH_TOKEN: str = "change-me"

    DATA_DIR: Path = Path("/var/lib/nimble-stt")
    INBOX_DIR: Path | None = None
    MODEL_DIR: Path | None = None

    MODEL_NAME: str = "turbo"
    DEVICE: str = "cuda"
    COMPUTE_TYPE: str = "float16"
    PRELOAD_MODEL_ON_START: bool = True
    BATCHING_ENABLED: bool = False
    BATCH_SIZE: int = 2
    BEAM_SIZE: int = 5
    TEMPERATURE: float = 0.0
    MAX_TEMPERATURE: float = 1.0
    OOM_RETRY_ENABLED: bool = True
    NORMALIZE_SKIP_IF_PCM16K_MONO_WAV: bool = True

    LANGUAGE: str = "ru"
    VAD: bool = True
    VAD_MIN_SILENCE_MS: int = 500
    VAD_SPEECH_PAD_MS: int = 200
    QUALITY_RETRY_ENABLED: bool = True
    QUALITY_RETRY_MAX_AUDIO_MINUTES: float = 8.0
    QUALITY_RETRY_BEAM_SIZE: int = 8
    QUALITY_RETRY_TEMPERATURE: float = 0.0
    QUALITY_RETRY_VAD: bool = False
    PROGRESS_CALLBACK_INTERVAL_SEC: float = 2.5
    SALAD_STT_PROGRESS_CALLBACK_URL: str | None = None
    SALAD_STT_CALLBACK_TOKEN: str | None = None
    SALAD_STT_PROVIDER_NAME: str = "salad_queue"
    SALAD_STT_PRICING_PROFILE: str = "salad_rtx3060_batch_v1"
    SALAD_STT_HOURLY_RATE_USD: float = 0.084

    LOG_LEVEL: str = "INFO"

    @property
    def inbox_dir(self) -> Path:
        if self.INBOX_DIR:
            return self.INBOX_DIR
        return self.DATA_DIR / "inbox"

    @property
    def model_dir(self) -> Path:
        if self.MODEL_DIR:
            return self.MODEL_DIR
        return self.DATA_DIR / "models"


settings = Settings()
