
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Padding, Tokenizer


MODEL_DIR = Path("models/qwen3-embedding-0.6b")
MODEL_PATH = MODEL_DIR / "onnx" / "model_quantized.onnx"

QUERY_INSTRUCTION = (
    "Given a question about a personal knowledge base, "
    "retrieve relevant notes and passages that answer the question"
)


def main():
    # 1. Tokenizer loading
    start = time.perf_counter()

    tokenizer = Tokenizer.from_file(
        str(MODEL_DIR / "tokenizer.json")
    )

    tokenizer.padding = Padding(
        direction="left",
        pad_id=151643,
        pad_token="<|endoftext|>",
    )

    tokenizer = tokenizer.compile()

    tokenizer_load_time = time.perf_counter() - start

    # 2. Prepare a representative document and query.
    document = (
        "PostgreSQL uses Multi-Version Concurrency Control (MVCC) "
        "to manage concurrent transactions. Each transaction sees "
        "a consistent snapshot of database rows. PostgreSQL maintains "
        "multiple row versions so readers and writers can operate "
        "concurrently without unnecessary blocking."
    )

    query = (
        f"Instruct: {QUERY_INSTRUCTION}\n"
        "Query: How does PostgreSQL handle concurrent transactions?"
    )

    encodings = tokenizer.encode_batch([document, query])

    input_ids = np.asarray(
        [e.ids for e in encodings],
        dtype=np.int64,
    )

    attention_mask = np.asarray(
        [e.attention_mask for e in encodings],
        dtype=np.int64,
    )

    inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }

    # 3. ONNX model loading
    start = time.perf_counter()

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )

    model_load_time = time.perf_counter() - start

    print("=== LOAD TIMES ===")
    print(f"Tokenizer loading: {tokenizer_load_time:.3f}s")
    print(f"ONNX model loading: {model_load_time:.3f}s")

    # 4. Warm-up
    print("\nRunning warm-up...")

    for _ in range(3):
        session.run(["last_hidden_state"], inputs)

    # 5. Measure repeated inference
    iterations = 10
    latencies = []

    print(f"Running {iterations} benchmark iterations...")

    for _ in range(iterations):
        start = time.perf_counter()

        session.run(["last_hidden_state"], inputs)

        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

    latencies_ms = np.asarray(latencies) * 1000

    print("\n=== INFERENCE LATENCY ===")
    print(f"Batch size: {input_ids.shape[0]}")
    print(f"Sequence length: {input_ids.shape[1]}")
    print(f"Iterations: {iterations}")
    print(f"Mean: {np.mean(latencies_ms):.2f} ms")
    print(f"Median: {np.median(latencies_ms):.2f} ms")
    print(f"Min: {np.min(latencies_ms):.2f} ms")
    print(f"Max: {np.max(latencies_ms):.2f} ms")
    print(f"P95: {np.percentile(latencies_ms, 95):.2f} ms")


if __name__ == "__main__":
    main()
