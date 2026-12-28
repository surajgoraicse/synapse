from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Padding, Tokenizer


MODEL_DIR = Path("models/qwen3-embedding-0.6b")
MODEL_PATH = MODEL_DIR / "onnx" / "model_quantized.onnx"

OUTPUT_DIMENSIONS = 768

QUERY_INSTRUCTION = (
    "Given a question about a personal knowledge base, "
    "retrieve relevant notes and passages that answer the question"
)


def load_tokenizer():
    """Load and configure the Qwen3 tokenizer."""

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    pad_token = "<|endoftext|>"
    pad_token_id = 151643

    tokenizer.padding = Padding(
        direction="left",
        pad_id=pad_token_id,
        pad_token=pad_token,
    )

    return tokenizer.compile()


def prepare_inputs(tokenizer, document: str, query: str):
    """Format and tokenize document and query."""

    formatted_query = f"Instruct: {QUERY_INSTRUCTION}\nQuery: {query}"

    texts = [
        document,
        formatted_query,
    ]

    encodings = tokenizer.encode_batch(texts)

    input_ids = np.asarray(
        [encoding.ids for encoding in encodings],
        dtype=np.int64,
    )

    attention_mask = np.asarray(
        [encoding.attention_mask for encoding in encodings],
        dtype=np.int64,
    )

    return input_ids, attention_mask


def pool_last_token(last_hidden_state: np.ndarray) -> np.ndarray:
    """Extract the hidden state at the final sequence position."""

    return last_hidden_state[:, -1, :]


def truncate_and_normalize(
    vectors: np.ndarray,
    dimensions: int,
) -> np.ndarray:
    """Apply Matryoshka truncation followed by L2 normalization."""

    vectors = vectors[:, :dimensions]

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True,
    )

    if np.any(norms == 0):
        raise ValueError("Cannot normalize a zero-length vector")

    return vectors / norms


def test_batch_consistency(
    tokenizer,
    session,
    document: str,
    batch_embedding: np.ndarray,
):
    print("\n=== BATCH CONSISTENCY TEST ===")

    # Process the same document independently.
    single_ids, single_mask = prepare_inputs(
        tokenizer,
        document,
        "How does PostgreSQL handle concurrent transactions?",
    )

    # prepare_inputs creates a document + query batch.
    # Instead, tokenize only the document for this test.
    single_encoding = tokenizer.encode(document)

    single_ids = np.asarray(
        [single_encoding.ids],
        dtype=np.int64,
    )

    single_mask = np.asarray(
        [single_encoding.attention_mask],
        dtype=np.int64,
    )

    single_output = session.run(
        ["last_hidden_state"],
        {
            "input_ids": single_ids,
            "attention_mask": single_mask,
        },
    )[0]

    single_vector = single_output[:, -1, :]
    single_vector = truncate_and_normalize(
        single_vector,
        OUTPUT_DIMENSIONS,
    )[0]

    # Compare against the document embedding from the original batch.
    cosine_similarity = float(np.dot(single_vector, batch_embedding))

    max_difference = float(np.max(np.abs(single_vector - batch_embedding)))

    print("Single input shape:", single_ids.shape)
    print("Original batch embedding shape:", batch_embedding.shape)
    print("Cosine similarity:", cosine_similarity)
    print("Maximum absolute difference:", max_difference)

    print(
        "Consistent:",
        np.allclose(
            single_vector,
            batch_embedding,
            rtol=1e-4,
            atol=1e-5,
        ),
    )


def main():
    document = (
        "PostgreSQL uses Multi-Version Concurrency Control (MVCC) "
        "to manage concurrent transactions. Instead of making readers "
        "and writers block each other in most cases, PostgreSQL "
        "maintains multiple versions of rows."
    )

    query = "How does PostgreSQL handle concurrent transactions?"

    # 1. Load tokenizer
    print("Loading tokenizer...")
    tokenizer = load_tokenizer()

    # 2. Prepare model inputs
    print("Preparing inputs...")
    input_ids, attention_mask = prepare_inputs(
        tokenizer,
        document,
        query,
    )

    print("\n=== TOKENIZED INPUTS ===")
    print("Input IDs shape:", input_ids.shape)
    print("Attention mask shape:", attention_mask.shape)
    print("Input IDs dtype:", input_ids.dtype)
    print("Attention mask dtype:", attention_mask.dtype)

    # 3. Load ONNX model
    print("\nLoading ONNX model...")
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )

    print("Providers:", session.get_providers())

    # 4. Run inference
    print("\nRunning inference...")

    outputs = session.run(
        ["last_hidden_state"],
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        },
    )

    last_hidden_state = outputs[0]

    print("\n=== ONNX OUTPUT ===")
    print("Output shape:", last_hidden_state.shape)
    print("Output dtype:", last_hidden_state.dtype)
    print("All finite:", np.isfinite(last_hidden_state).all())

    # 5. Last-token pooling
    sentence_vectors = pool_last_token(last_hidden_state)

    print("\n=== AFTER POOLING ===")
    print("Shape:", sentence_vectors.shape)

    # 6. Truncate to 768 dimensions and normalize
    embeddings = truncate_and_normalize(
        sentence_vectors,
        OUTPUT_DIMENSIONS,
    )

    print("\n=== FINAL EMBEDDINGS ===")
    print("Shape:", embeddings.shape)
    print("Dtype:", embeddings.dtype)
    print("All finite:", np.isfinite(embeddings).all())

    norms = np.linalg.norm(embeddings, axis=1)

    print("Vector norms:", norms)
    print("First 10 values of document:", embeddings[0, :10])
    print("First 10 values of query:", embeddings[1, :10])

    # 7. Basic correctness checks
    assert embeddings.shape == (2, OUTPUT_DIMENSIONS)
    assert np.isfinite(embeddings).all()
    assert np.allclose(norms, 1.0, atol=1e-5)

    test_batch_consistency(
        tokenizer,
        session,
        document,
        embeddings[0],
    )

    print("\nAll inference checks passed!")


if __name__ == "__main__":
    main()
