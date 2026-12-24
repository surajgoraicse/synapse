from contextlib import asynccontextmanager

from fastapi import FastAPI

from reranking.application.reranking import (
    RerankingService,
)
from reranking.core.config import get_settings
from reranking.infrastructure.inference.engine import (
    ONNXReranker,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the ONNX reranker on startup and release it on shutdown."""
    settings = get_settings()

    # Load model & tokenizer once at startup so /health/ready reflects readiness.
    engine = ONNXReranker(
        model_path=settings.model_path,
        model_file=settings.model_file,
        max_sequence_length=settings.max_sequence_length,
        intra_op_num_threads=settings.intra_op_num_threads,
        inter_op_num_threads=settings.inter_op_num_threads,
        max_concurrent_inferences=(settings.max_concurrent_inferences),
    )

    app.state.reranking_service = RerankingService(engine)

    yield

    # Allow GC of the ONNX session and tokenizer during graceful shutdown.
    app.state.reranking_service = None
