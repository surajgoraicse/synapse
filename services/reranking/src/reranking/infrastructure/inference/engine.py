from pathlib import Path
from threading import BoundedSemaphore

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer


class ONNXReranker:
    """CPU cross-encoder reranker backed by an exported ONNX Runtime session."""

    def __init__(
        self,
        model_path: Path,
        model_file: str,
        max_sequence_length: int = 512,
        intra_op_num_threads: int = 6,
        inter_op_num_threads: int = 1,
        max_concurrent_inferences: int = 1,
    ):
        self.model_path = model_path
        self.max_sequence_length = max_sequence_length

        # Gate concurrent session.run calls to avoid CPU thread contention.
        self._inference_semaphore = BoundedSemaphore(
            max_concurrent_inferences
        )

        model_file_path = model_path / model_file

        if not model_file_path.exists():
            raise FileNotFoundError(model_file_path)

        # Load tokenizer once from disk to avoid network calls at runtime.
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True,
        )

        # Configure ONNX Runtime.
        options = ort.SessionOptions()

        options.intra_op_num_threads = intra_op_num_threads
        options.inter_op_num_threads = inter_op_num_threads

        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        self.session = ort.InferenceSession(
            str(model_file_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        self.input_metadata = {
            item.name: item
            for item in self.session.get_inputs()
        }

        self.output_names = [
            item.name for item in self.session.get_outputs()
        ]

        if "input_ids" not in self.input_metadata:
            raise RuntimeError("ONNX model missing input_ids")

        if not self.output_names:
            raise RuntimeError("ONNX model has no outputs")

    def score(
        self,
        query: str,
        documents: list[str],
    ) -> list[float]:
        """Compute raw relevance logits for each (query, document) pair."""

        if not documents:
            return []

        queries = [query] * len(documents)

        # Tokenize all query-document pairs together.
        encoded = self.tokenizer(
            queries,
            documents,
            padding=True,
            truncation=True,
            max_length=self.max_sequence_length,
            return_tensors="np",
        )

        # Only feed inputs expected by the ONNX graph and match its integer dtypes.
        feed = {}

        for name, metadata in self.input_metadata.items():
            if name not in encoded:
                raise RuntimeError(
                    f"Tokenizer did not produce required input: {name}"
                )

            value = encoded[name]

            if metadata.type == "tensor(int32)":
                value = value.astype(np.int32)
            elif metadata.type == "tensor(int64)":
                value = value.astype(np.int64)

            feed[name] = value

        # Bound concurrent execution.
        with self._inference_semaphore:
            outputs = self.session.run(
                self.output_names,
                feed,
            )

        # GTE reranker outputs one relevance logit per pair.
        logits = np.asarray(outputs[0]).reshape(-1)

        if len(logits) != len(documents):
            raise RuntimeError(
                "Unexpected model output size"
            )

        return logits.astype(np.float32).tolist()