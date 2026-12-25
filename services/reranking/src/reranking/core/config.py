from functools import lru_cache
from pathlib import Path
import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = os.getenv("APP_NAME") or "reranking-service"
    environment: str = os.getenv("ENVIRONMENT") or "development"

    model_path: Path = Path(
        os.getenv("MODEL_PATH") or "models/gte-reranker-modernbert-base"
    )

    model_file: str = os.getenv("MODEL_FILE") or "model_int8.onnx"

    max_sequence_length: int = int(os.getenv("MAX_SEQUENCE_LENGTH") or 512)
    max_candidates: int = int(os.getenv("MAX_CANDIDATES") or 64)

    # Thread tuning for CPU-bound ONNX Runtime execution.
    intra_op_num_threads: int = int(os.getenv("INTRA_OP_NUM_THREADS") or 6)
    inter_op_num_threads: int = int(os.getenv("INTER_OP_NUM_THREADS") or 1)

    # Limits parallel inference calls to prevent CPU thread oversubscription.
    max_concurrent_inferences: int = int(os.getenv("MAX_CONCURRENT_INFERENCES") or 1)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so `.env` is parsed once per process."""
    return Settings()
