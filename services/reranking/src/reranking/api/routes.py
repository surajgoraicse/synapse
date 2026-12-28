from fastapi import APIRouter, HTTPException, Request

from reranking.api.schemas import (
    RerankRequest,
    RerankResponse,
    RankedResult,
)
from reranking.application.reranking import Candidate
from reranking.core.config import get_settings


router = APIRouter()


@router.get("/health/live")
def liveness():
    """Lightweight liveness probe confirming the API process is up."""
    return {"status": "alive"}


@router.get("/health/ready")
def readiness(request: Request):
    """Readiness probe verifying the ONNX reranking service is initialized."""
    if not getattr(request.app.state, "reranking_service", None):
        raise HTTPException(
            status_code=503,
            detail="Model not initialized",
        )

    return {"status": "ready"}


@router.post(
    "/v1/rerank",
    response_model=RerankResponse,
)
def rerank(
    payload: RerankRequest,
    request: Request,
):
    """Rerank candidates for a query; sync handler runs in FastAPI's threadpool."""
    service = request.app.state.reranking_service

    candidates = [
        Candidate(
            chunk_id=item.chunk_id,
            text=item.text,
        )
        for item in payload.candidates
    ]

    results = service.rerank(
        query=payload.query,
        candidates=candidates,
        top_k=payload.top_k,
    )

    # settings = get_settings()

    return RerankResponse(
        model="gte-reranker-modernbert-base",
        results=[
            RankedResult(
                chunk_id=item.chunk_id,
                score=item.score,
                original_rank=item.original_rank,
            )
            for item in results
        ],
    )