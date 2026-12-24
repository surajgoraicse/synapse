from pydantic import BaseModel, Field


class CandidateInput(BaseModel):
    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class RerankRequest(BaseModel):
    query: str = Field(min_length=1)
    candidates: list[CandidateInput] = Field(
        min_length=1,
        max_length=64,
    )
    top_k: int = Field(default=5, ge=1, le=64)


class RankedResult(BaseModel):
    chunk_id: str
    score: float
    original_rank: int


class RerankResponse(BaseModel):
    model: str
    score_type: str = "raw_logit"
    results: list[RankedResult]
