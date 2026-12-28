
from pathlib import Path

import numpy as np
import pytest

from embedding.core.constants import QUERY_INSTRUCTION
from embedding.infrastructure.inference.engine import EmbeddingEngine
from embedding.infrastructure.inference.tokenizer import TokenizerManager


MODEL_DIR = Path("models/qwen3-embedding-0.6b")


@pytest.fixture
def engine():
    tokenizer = TokenizerManager(
        tokenizer_path=MODEL_DIR / "tokenizer.json",
        query_instruction=QUERY_INSTRUCTION,
    )
    tokenizer.load()

    engine = EmbeddingEngine(
        model_path=MODEL_DIR / "onnx/model_quantized.onnx",
        tokenizer=tokenizer,
        intra_op_num_threads=4,
    )
    engine.load()

    yield engine

    engine.unload()


def test_embedding_shape(engine):
    result = engine.embed(
        texts=[
            "PostgreSQL uses MVCC.",
            "Vector search finds semantically similar text.",
        ],
        input_type="document",
    )

    assert result.embeddings.shape == (2, 768)
    assert len(result.token_counts) == 2


def test_embeddings_are_normalized(engine):
    result = engine.embed(
        texts=[
            "PostgreSQL uses MVCC.",
            "Vector search finds semantically similar text.",
        ],
        input_type="document",
    )

    norms = np.linalg.norm(result.embeddings, axis=1)

    np.testing.assert_allclose(norms, np.ones(2), atol=1e-5)


def test_embeddings_are_finite(engine):
    result = engine.embed(
        texts=["How does PostgreSQL handle concurrency?"],
        input_type="query",
    )

    assert np.isfinite(result.embeddings).all()


def test_embed_before_load_raises():
    tokenizer = TokenizerManager(
        tokenizer_path=MODEL_DIR / "tokenizer.json",
        query_instruction=QUERY_INSTRUCTION,
    )
    tokenizer.load()

    engine = EmbeddingEngine(
        model_path=MODEL_DIR / "onnx/model_quantized.onnx",
        tokenizer=tokenizer,
    )

    with pytest.raises(RuntimeError, match="not been loaded"):
        engine.embed(["Hello"], input_type="document")
