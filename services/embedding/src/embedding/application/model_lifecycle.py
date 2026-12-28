import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from enum import Enum

import numpy as np

from embedding.core.exceptions import ModelLoadError, ModelUnavailableError
from embedding.infrastructure.inference.engine import EmbeddingEngine
from embedding.infrastructure.inference.schemas import EmbeddingResult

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
        idle_check_interval: float = 5,
    ) -> None:
        self.engine = engine
        self.idle_timeout = idle_timeout
        self.idle_check_interval = idle_check_interval
        self._closing = False

        self.state = ModelState.UNLOADED
        self.last_used_at: float | None = None
        self.active_inferences = 0

        self._lock = asyncio.Lock()
        self._idle_condition = asyncio.Condition(self._lock)
        self._executor = ThreadPoolExecutor(
            max_workers=inference_workers,
            thread_name_prefix="embedding-inference",
        )

        self._idle_task: asyncio.Task | None = None

    async def start(self) -> None:
        self._idle_task = asyncio.create_task(self._idle_monitor())

    async def close(self) -> None:
        async with self._lock:
            self._closing = True

        if self._idle_task is not None:
            self._idle_task.cancel()

            try:
                await self._idle_task
            except asyncio.CancelledError:
                pass

        async with self._idle_condition:
            _ = await self._idle_condition.wait_for(lambda: self.active_inferences == 0)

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
    ) -> EmbeddingResult:
        if self._closing:
            raise ModelUnavailableError(
                "Model lifecycle manager is shutting down"
            )

        async with self._lock:
            if self.state != ModelState.READY:
                await self._load_model()

            self.active_inferences += 1
            self.last_used_at = time.monotonic()

        loop = asyncio.get_running_loop()

        inference_future = loop.run_in_executor(
            self._executor,
            self.engine.embed,
            texts,
            input_type,
        )

        try:
            return await asyncio.shield(inference_future)
        finally:
            # The worker thread may continue after the caller is cancelled.
            # Wait for the actual inference operation before releasing its
            # active-inference count.
            try:
                await inference_future
            except Exception:
                pass

            async with self._idle_condition:
                self.active_inferences -= 1
                self.last_used_at = time.monotonic()
                self._idle_condition.notify_all()

    async def _load_model(self) -> None:
        self.state = ModelState.LOADING

        try:
            await asyncio.to_thread(self.engine.load)
            self.state = ModelState.READY
            self.last_used_at = time.monotonic()
        except Exception as exc:
            self.state = ModelState.FAILED
            raise ModelLoadError("Failed to load embedding model") from exc

    async def _idle_monitor(self) -> None:
        while True:
            await asyncio.sleep(self.idle_check_interval)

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
