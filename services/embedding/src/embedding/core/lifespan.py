from contextlib import asynccontextmanager

from fastapi import FastAPI

from embedding.application.model_lifecycle import ModelLifecycleManager
from embedding.core.config import Settings
from embedding.core.constants import QUERY_INSTRUCTION
from embedding.infrastructure.inference.engine import EmbeddingEngine
from embedding.infrastructure.inference.tokenizer import TokenizerManager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load tokenizer and wire the lazy-loading lifecycle manager on startup."""
    settings = Settings()

    tokenizer = TokenizerManager(
        tokenizer_path=settings.tokenizer_path,
        query_instruction=QUERY_INSTRUCTION,
    )

    tokenizer.load()

    engine = EmbeddingEngine(
        model_path=settings.model_path,
        tokenizer=tokenizer,
        intra_op_num_threads=settings.intra_op_num_threads,
    )

    manager = ModelLifecycleManager(
        engine=engine,
        idle_timeout=settings.idle_timeout,
        inference_workers=settings.inference_workers,
        idle_check_interval=settings.idle_check_interval,
    )

    app.state.embedding_manager = manager
    app.state.settings = settings

    await manager.start()

    try:
        yield
    finally:
        await manager.close()
