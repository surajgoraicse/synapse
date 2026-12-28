from fastapi import APIRouter, HTTPException, Request

from embedding.api.schemas import (
    EmbeddingItem,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUsage,
)
from embedding.core.exceptions import (
    ModelLoadError,
    ModelUnavailableError,
)

router = APIRouter()


@router.post("/v1/embeddings", response_model=EmbeddingResponse)
async def create_embeddings(
    payload: EmbeddingRequest,
    request: Request,
) -> EmbeddingResponse:

    manager = request.app.state.embedding_manager
    settings = request.app.state.settings

    try:
        result = await manager.embed(
            texts=payload.input,
            input_type=payload.input_type,
        )
    except (ModelLoadError, ModelUnavailableError) as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    embeddings = [
        EmbeddingItem(
            index=index,
            embedding=vector.tolist(),
        )
        for index, vector in enumerate(result.embeddings)
    ]

    total_tokens = result.total_tokens

    return EmbeddingResponse(
        model=settings.model_name,
        dimensions=result.embeddings.shape[1],
        normalized=True,
        data=embeddings,
        usage=EmbeddingUsage(
            prompt_tokens=total_tokens,
            total_tokens=total_tokens,
        ),
    )


@router.get("/health")
async def health(request: Request):
    manager = request.app.state.embedding_manager

    return {
        "status": "ok",
        "model_state": manager.state.value,
    }


@router.get("/health/live")
async def liveness():
    return {"status": "alive"}


@router.get("/health/ready")
async def readiness(request: Request):
    manager = request.app.state.embedding_manager

    if manager._closing:
        raise HTTPException(
            status_code=503,
            detail="Service is shutting down",
        )

    return {
        "status": "ready",
        "model_state": manager.state.value,
    }
