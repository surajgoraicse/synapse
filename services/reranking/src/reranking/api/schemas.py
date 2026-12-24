from pydantic import BaseModel, Field


class CandidateInput(BaseModel):
    """Single text chunk submitted for relevance scoring."""

    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class RerankRequest(BaseModel):
    """Request payload for reranking a bounded batch of candidates."""

    query: str = Field(min_length=1)
    # Cap batch size to keep per-request CPU latency predictable.
    candidates: list[CandidateInput] = Field(
        min_length=1,
        max_length=64,
    )
    top_k: int = Field(default=5, ge=1, le=64)


class RankedResult(BaseModel):
    """Reranked candidate with raw logit score and 1-based pre-rerank position."""

    chunk_id: str
    score: float
    original_rank: int


class RerankResponse(BaseModel):
    """Reranking response; scores are unnormalized cross-encoder logits."""

    model: str
    score_type: str = "raw_logit"
    results: list[RankedResult]
