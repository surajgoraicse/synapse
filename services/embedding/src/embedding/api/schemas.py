from typing import Literal

from pydantic import BaseModel, Field


class EmbeddingRequest(BaseModel):
    input: list[str] = Field(
        min_length=1,
        max_length=32,
        description="Texts to generate embeddings for",
    )
    input_type: Literal["query", "document"]


class EmbeddingItem(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[float]


class EmbeddingUsage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingResponse(BaseModel):
    object: Literal["list"] = "list"
    model: str
    dimensions: int
    normalized: bool
    data: list[EmbeddingItem]
    usage: EmbeddingUsage
