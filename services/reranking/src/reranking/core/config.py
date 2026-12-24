from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "reranking-service"
    environment: str = "development"

    model_path: Path = Path(
        "models/gte-reranker-modernbert-base"
    )

    model_file: str = "model_int8.onnx"

    max_sequence_length: int = 512
    max_candidates: int = 64

    # Thread tuning for CPU-bound ONNX Runtime execution.
    intra_op_num_threads: int = 6
    inter_op_num_threads: int = 1

    # Limits parallel inference calls to prevent CPU thread oversubscription.
    max_concurrent_inferences: int = 1


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so `.env` is parsed once per process."""
    return Settings()