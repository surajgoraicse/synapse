
# import gc
# import time
# from pathlib import Path

# import numpy as np
# import onnxruntime as ort
# from tokenizers import Padding, Tokenizer


# MODEL_DIR = Path("models/qwen3-embedding-0.6b")
# MODEL_PATH = MODEL_DIR / "onnx" / "model_quantized.onnx"

# THREAD_COUNTS = [1, 2, 4, 6, 8]
# WARMUP_ITERATIONS = 5
# BENCHMARK_ITERATIONS = 20


# def prepare_inputs():
#     tokenizer = Tokenizer.from_file(
#         str(MODEL_DIR / "tokenizer.json")
#     )

#     tokenizer.padding = Padding(
#         direction="left",
#         pad_id=151643,
#         pad_token="<|endoftext|>",
#     )

#     tokenizer = tokenizer.compile()

#     texts = [
#         "PostgreSQL uses MVCC to manage concurrent transactions.",
#         (
#             "Instruct: Given a question about a personal knowledge base, "
#             "retrieve relevant notes and passages that answer the question\n"
#             "Query: How does PostgreSQL handle concurrent transactions?"
#         ),
#     ]

#     encodings = tokenizer.encode_batch(texts)

#     return {
#         "input_ids": np.asarray(
#             [e.ids for e in encodings],
#             dtype=np.int64,
#         ),
#         "attention_mask": np.asarray(
#             [e.attention_mask for e in encodings],
#             dtype=np.int64,
#         ),
#     }


# def benchmark_thread_count(inputs, thread_count):
#     options = ort.SessionOptions()

#     options.intra_op_num_threads = thread_count
#     options.inter_op_num_threads = 1
#     options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

#     start = time.perf_counter()

#     session = ort.InferenceSession(
#         str(MODEL_PATH),
#         sess_options=options,
#         providers=["CPUExecutionProvider"],
#     )

#     load_time = time.perf_counter() - start

#     # Warm-up
#     for _ in range(WARMUP_ITERATIONS):
#         session.run(["last_hidden_state"], inputs)

#     latencies = []

#     for _ in range(BENCHMARK_ITERATIONS):
#         start = time.perf_counter()

#         session.run(["last_hidden_state"], inputs)

#         latencies.append(
#             (time.perf_counter() - start) * 1000
#         )

#     latencies = np.asarray(latencies)

#     result = {
#         "threads": thread_count,
#         "load_ms": load_time * 1000,
#         "mean_ms": np.mean(latencies),
#         "median_ms": np.median(latencies),
#         "p95_ms": np.percentile(latencies, 95),
#         "min_ms": np.min(latencies),
#     }

#     del session
#     gc.collect()

#     return result


# def main():
#     print("Preparing inputs...")
#     inputs = prepare_inputs()

#     print("Input shape:", inputs["input_ids"].shape)

#     print("\n=== THREAD BENCHMARK ===")

#     results = []

#     for thread_count in THREAD_COUNTS:
#         print(f"\nTesting {thread_count} intra-op threads...")

#         result = benchmark_thread_count(
#             inputs,
#             thread_count,
#         )

#         results.append(result)

#         print(
#             f"Mean: {result['mean_ms']:.2f} ms | "
#             f"Median: {result['median_ms']:.2f} ms | "
#             f"P95: {result['p95_ms']:.2f} ms | "
#             f"Load: {result['load_ms']:.2f} ms"
#         )

#     print("\n=== FINAL COMPARISON ===")
#     print(
#         f"{'Threads':<10}"
#         f"{'Mean (ms)':<14}"
#         f"{'Median (ms)':<14}"
#         f"{'P95 (ms)':<14}"
#         f"{'Load (ms)':<14}"
#     )

#     for result in results:
#         print(
#             f"{result['threads']:<10}"
#             f"{result['mean_ms']:<14.2f}"
#             f"{result['median_ms']:<14.2f}"
#             f"{result['p95_ms']:<14.2f}"
#             f"{result['load_ms']:<14.2f}"
#         )


# if __name__ == "__main__":
#     main()
