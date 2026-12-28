
import threading
import time

import numpy as np


class FakeEmbeddingEngine:
    def __init__(self) -> None:
        self.load_count = 0
        self.unload_count = 0
        self.embed_count = 0

        self.should_fail_loading = False

        self.inference_started = threading.Event()
        self.allow_inference_to_finish = threading.Event()

        self.block_inference = False

    def load(self) -> None:
        self.load_count += 1

        if self.should_fail_loading:
            raise RuntimeError("Fake model loading failed")

    def unload(self) -> None:
        self.unload_count += 1

    def embed(
        self,
        texts: list[str],
        input_type: str,
    ) -> np.ndarray:
        self.embed_count += 1
        self.inference_started.set()

        if self.block_inference:
            self.allow_inference_to_finish.wait(timeout=5)

        time.sleep(0.01)

        return np.zeros((len(texts), 768), dtype=np.float32)
