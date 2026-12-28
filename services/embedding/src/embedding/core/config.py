from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the embedding service."""

    model_config = SettingsConfigDict(
        env_prefix="EMBEDDING_",
        env_file=".env",
        extra="ignore",
    )

    model_name: str = "Qwen/Qwen3-Embedding-0.6B"

    model_path: Path = Path(
        "models/qwen3-embedding-0.6b/onnx/model_quantized.onnx"
    )

    tokenizer_path: Path = Path(
        "models/qwen3-embedding-0.6b/tokenizer.json"
    )

    idle_timeout: int = 300
    idle_check_interval: int = 5
    inference_workers: int = 1
    intra_op_num_threads: int = 4
