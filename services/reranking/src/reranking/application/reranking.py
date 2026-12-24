from dataclasses import dataclass

from reranking.infrastructure.inference.engine import (
    ONNXReranker,
)


@dataclass(frozen=True)
class Candidate:
    """Input document candidate to be scored against a query."""

    chunk_id: str
    text: str


@dataclass(frozen=True)
class RankedCandidate:
    """Scored candidate with its 1-based rank prior to reranking."""

    chunk_id: str
    score: float
    original_rank: int


class RerankingService:
    """Application service coordinating candidate scoring and top-k selection."""

    def __init__(self, engine: ONNXReranker):
        self.engine = engine

    def rerank(
        self,
        query: str,
        candidates: list[Candidate],
        top_k: int,
    ) -> list[RankedCandidate]:
        """Score all candidates, sort descending by relevance, and return top_k."""

        if not candidates:
            return []

        scores = self.engine.score(
            query=query,
            documents=[candidate.text for candidate in candidates],
        )

        ranked = [
            RankedCandidate(
                chunk_id=candidate.chunk_id,
                score=score,
                original_rank=index + 1,
            )
            for index, (candidate, score) in enumerate(
                zip(candidates, scores, strict=True)
            )
        ]

        ranked.sort(
            key=lambda item: item.score,
            reverse=True,
        )

        return ranked[:top_k]
