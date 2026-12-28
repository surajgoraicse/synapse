import numpy as np

from embedding.application.model_lifecycle import ModelState
from embedding.infrastructure.inference.schemas import EmbeddingResult


class FakeEmbeddingManager:
    def __init__(self):
        self.calls = []
        self.state = ModelState.UNLOADED
        self._closing = False
        self.exception_to_raise: Exception | None = None

    async def embed(
        self,
        texts: list[str],
        input_type: str,
    ) -> EmbeddingResult:
        if self.exception_to_raise is not None:
            raise self.exception_to_raise

        self.calls.append({
            "texts": texts,
            "input_type": input_type,
        })

        embeddings = np.zeros(
            (len(texts), 768),
            dtype=np.float32,
        )

        # Produce valid normalized vectors for testing.
        embeddings[:, 0] = 1.0

        return EmbeddingResult(
            embeddings=embeddings,
            token_counts=[5] * len(texts),
        )