
import asyncio

import pytest
import pytest_asyncio

from embedding.application.model_lifecycle import (
    ModelLifecycleManager,
    ModelState,
)
from embedding.core.exceptions import ModelLoadError
from tests.fakes.fake_engine import FakeEmbeddingEngine


@pytest.fixture
def fake_engine():
    return FakeEmbeddingEngine()


@pytest_asyncio.fixture
async def manager(fake_engine):
    lifecycle = ModelLifecycleManager(
        engine=fake_engine,
        idle_timeout=0.1,
        inference_workers=2,
        idle_check_interval=0.01,
    )

    await lifecycle.start()

    yield lifecycle

    await lifecycle.close()


async def wait_for_state(manager, expected_state, timeout=2):
    async def check():
        while manager.state != expected_state:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(check(), timeout=timeout)


@pytest.mark.asyncio
async def test_model_loads_only_once(manager, fake_engine):
    requests = [
        manager.embed(
            texts=[f"document {i}"],
            input_type="document",
        )
        for i in range(10)
    ]

    results = await asyncio.gather(*requests)

    assert len(results) == 10
    assert fake_engine.load_count == 1
    assert fake_engine.embed_count == 10
    assert manager.state == ModelState.READY


@pytest.mark.asyncio
async def test_model_unloads_after_idle_timeout(
    manager,
    fake_engine,
):
    await manager.embed(
        texts=["PostgreSQL uses MVCC"],
        input_type="document",
    )

    assert manager.state == ModelState.READY

    await wait_for_state(manager, ModelState.UNLOADED)

    assert fake_engine.unload_count == 1


@pytest.mark.asyncio
async def test_model_does_not_unload_during_inference(
    manager,
    fake_engine,
):
    fake_engine.block_inference = True

    inference_task = asyncio.create_task(
        manager.embed(
            texts=["A long-running inference"],
            input_type="document",
        )
    )

    # Wait until the worker thread enters inference.
    started = await asyncio.to_thread(
        fake_engine.inference_started.wait,
        2,
    )

    assert started

    # Wait longer than the idle timeout.
    await asyncio.sleep(0.2)

    # Inference is still running, so the model must remain loaded.
    assert manager.state == ModelState.READY
    assert fake_engine.unload_count == 0

    # Allow inference to complete.
    fake_engine.allow_inference_to_finish.set()

    await inference_task

    await wait_for_state(manager, ModelState.UNLOADED)

    assert fake_engine.unload_count == 1


@pytest.mark.asyncio
async def test_failed_model_load_sets_failed_state(fake_engine):
    fake_engine.should_fail_loading = True

    lifecycle = ModelLifecycleManager(
        engine=fake_engine,
        idle_timeout=0.1,
        idle_check_interval=0.01,
    )

    await lifecycle.start()

    try:
        with pytest.raises(
            ModelLoadError,
            match="Failed to load embedding model",
        ):
            await lifecycle.embed(
                texts=["Hello"],
                input_type="document",
            )

        assert lifecycle.state == ModelState.FAILED
        assert fake_engine.load_count == 1

    finally:
        await lifecycle.close()



@pytest.mark.asyncio
async def test_cancelled_request_does_not_release_active_inference(
    manager,
    fake_engine,
):
    fake_engine.block_inference = True

    task = asyncio.create_task(
        manager.embed(
            texts=["Cancellation test"],
            input_type="document",
        )
    )

    started = await asyncio.to_thread(
        fake_engine.inference_started.wait,
        2,
    )

    assert started
    assert manager.active_inferences == 1

    task.cancel()

    # Give cancellation time to reach the coroutine.
    await asyncio.sleep(0.05)

    # The inference worker is still running.
    assert manager.active_inferences == 1
    assert fake_engine.unload_count == 0

    fake_engine.allow_inference_to_finish.set()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert manager.active_inferences == 0
