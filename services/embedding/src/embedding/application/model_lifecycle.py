
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from enum import Enum

import numpy as np

from embedding.infrastructure.inference.engine import EmbeddingEngine


class ModelState(str, Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    READY = "ready"
    UNLOADING = "unloading"
    FAILED = "failed"


class ModelLifecycleManager:
    def __init__(
        self,
        engine: EmbeddingEngine,
        idle_timeout: float = 300,
        inference_workers: int = 1,
    ) -> None:
        self.engine = engine
        self.idle_timeout = idle_timeout

        self.state = ModelState.UNLOADED
        self.last_used_at: float | None = None
        self.active_inferences = 0

        self._lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=inference_workers,
            thread_name_prefix="embedding-inference",
        )

        self._idle_task: asyncio.Task | None = None

    async def start(self) -> None:
        self._idle_task = asyncio.create_task(self._idle_monitor())

    async def close(self) -> None:
        if self._idle_task is not None:
            self._idle_task.cancel()

            try:
                await self._idle_task
            except asyncio.CancelledError:
                pass

        async with self._lock:
            if self.state == ModelState.READY:
                self.state = ModelState.UNLOADING
                await asyncio.to_thread(self.engine.unload)
                self.state = ModelState.UNLOADED

        await asyncio.to_thread(
            self._executor.shutdown,
            wait=True,
            cancel_futures=True,
        )

    async def embed(
        self,
        texts: list[str],
        input_type: str,
    ) -> np.ndarray:
        async with self._lock:
            if self.state != ModelState.READY:
                await self._load_model()

            self.active_inferences += 1
            self.last_used_at = time.monotonic()

        loop = asyncio.get_running_loop()

        try:
            return await loop.run_in_executor(
                self._executor,
                self.engine.embed,
                texts,
                input_type,
            )
        finally:
            async with self._lock:
                self.active_inferences -= 1
                self.last_used_at = time.monotonic()

    async def _load_model(self) -> None:
        self.state = ModelState.LOADING

        try:
            await asyncio.to_thread(self.engine.load)
            self.state = ModelState.READY
            self.last_used_at = time.monotonic()
        except Exception:
            self.state = ModelState.FAILED
            raise

    async def _idle_monitor(self) -> None:
        while True:
            await asyncio.sleep(5)

            async with self._lock:
                if self.state != ModelState.READY:
                    continue

                if self.active_inferences > 0:
                    continue

                if self.last_used_at is None:
                    continue

                idle_duration = time.monotonic() - self.last_used_at

                if idle_duration < self.idle_timeout:
                    continue

                self.state = ModelState.UNLOADING

                try:
                    await asyncio.to_thread(self.engine.unload)
                    self.state = ModelState.UNLOADED
                    self.last_used_at = None
                except Exception:
                    self.state = ModelState.FAILED
                    raise
