from pathlib import Path

import numpy as np
import onnxruntime as ort

from embedding.core.constants import EMBEDDING_DIMENSIONS
from embedding.infrastructure.inference.tokenizer import TokenizerManager
from embedding.infrastructure.inference.schemas import EmbeddingResult


class EmbeddingEngine:
    def __init__(
        self,
        model_path: Path,
        tokenizer: TokenizerManager,
        intra_op_num_threads: int = 4,
    ) -> None:
        self.model_path = model_path
        self.tokenizer = tokenizer
        self.intra_op_num_threads = intra_op_num_threads

        self._session: ort.InferenceSession | None = None

    def load(self) -> None:
        if self._session is not None:
            return

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.intra_op_num_threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def unload(self) -> None:
        self._session = None

    def embed(
        self,
        texts: list[str],
        input_type: str,
    ) -> EmbeddingResult:
        if self._session is None:
            raise RuntimeError("Embedding model has not been loaded")

        tokenized = self.tokenizer.encode(
            texts=texts,
            input_type=input_type,
        )

        outputs = self._session.run(
            ["last_hidden_state"],
            {
                "input_ids": tokenized["input_ids"],
                "attention_mask": tokenized["attention_mask"],
            },
        )

        last_hidden_state = outputs[0]

        # Last-token pooling.
        embeddings = last_hidden_state[:, -1, :]

        # Matryoshka dimension truncation.
        embeddings = embeddings[:, :EMBEDDING_DIMENSIONS]

        # L2 normalization.
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-12)

        return EmbeddingResult(
            embeddings=embeddings,
            token_counts=tokenized["token_counts"].tolist(),
        )
