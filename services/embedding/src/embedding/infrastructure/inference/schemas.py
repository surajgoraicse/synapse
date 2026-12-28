from dataclasses import dataclass

import numpy as np


@dataclass
class EmbeddingResult:
    embeddings: np.ndarray
    token_counts: list[int]

    @property
    def total_tokens(self) -> int:
        return sum(self.token_counts)