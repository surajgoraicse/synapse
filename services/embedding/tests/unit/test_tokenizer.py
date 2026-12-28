from pathlib import Path

import numpy as np
from embedding.infrastructure.inference.tokenizer import TokenizerManager

MODEL_DIR = Path("models/qwen3-embedding-0.6b")


def test_tokenizer_batch_encoding():
    manager = TokenizerManager(
        tokenizer_path=MODEL_DIR / "tokenizer.json",
        query_instruction=(
            "Given a question about a personal knowledge base, "
            "retrieve relevant notes and passages that answer the question"
        ),
    )

    manager.load()

    result = manager.encode(
        texts=[
            "PostgreSQL uses MVCC.",
            "What is MVCC?",
        ],
        input_type="document",
    )

    assert result["input_ids"].dtype == np.int64
    assert result["attention_mask"].dtype == np.int64

    assert result["input_ids"].shape == result["attention_mask"].shape
    assert result["input_ids"].shape[0] == 2


def test_query_instruction_is_applied():
    manager = TokenizerManager(
        tokenizer_path=MODEL_DIR / "tokenizer.json",
        query_instruction="Retrieve relevant personal knowledge base notes",
    )

    manager.load()

    result = manager.encode(
        texts=["What is MVCC?"],
        input_type="query",
    )

    assert result["input_ids"].shape[0] == 1
