from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from embedding.api.routes import router
from embedding.application.model_lifecycle import ModelState
from embedding.core.exceptions import ModelLoadError
from tests.fakes.fake_manager import FakeEmbeddingManager


@pytest.fixture
def client():
    app = FastAPI()
    manager = FakeEmbeddingManager()

    app.state.embedding_manager = manager
    app.state.settings = SimpleNamespace(
        model_name="Qwen/Qwen3-Embedding-0.6B"
    )

    app.include_router(router)

    with TestClient(app) as test_client:
        yield test_client, manager


def test_create_document_embeddings(client):
    test_client, manager = client

    response = test_client.post(
        "/v1/embeddings",
        json={
            "input": [
                "PostgreSQL uses MVCC.",
                "Vector search finds semantically similar text.",
            ],
            "input_type": "document",
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["object"] == "list"
    assert body["model"] == "Qwen/Qwen3-Embedding-0.6B"
    assert body["dimensions"] == 768
    assert body["normalized"] is True

    assert len(body["data"]) == 2
    assert len(body["data"][0]["embedding"]) == 768
    assert len(body["data"][1]["embedding"]) == 768

    assert body["data"][0]["index"] == 0
    assert body["data"][1]["index"] == 1

    assert body["usage"]["prompt_tokens"] == 10
    assert body["usage"]["total_tokens"] == 10

    assert manager.calls[0]["input_type"] == "document"


def test_create_query_embeddings(client):
    test_client, manager = client

    response = test_client.post(
        "/v1/embeddings",
        json={
            "input": ["How does PostgreSQL handle concurrency?"],
            "input_type": "query",
        },
    )

    assert response.status_code == 200
    assert len(response.json()["data"]) == 1
    assert manager.calls[0]["input_type"] == "query"


def test_invalid_input_type_returns_422(client):
    test_client, manager = client

    response = test_client.post(
        "/v1/embeddings",
        json={
            "input": ["Some text"],
            "input_type": "invalid",
        },
    )

    assert response.status_code == 422
    assert manager.calls == []


def test_empty_input_returns_422(client):
    test_client, manager = client

    response = test_client.post(
        "/v1/embeddings",
        json={
            "input": [],
            "input_type": "document",
        },
    )

    assert response.status_code == 422
    assert manager.calls == []


def test_health_endpoint(client):
    test_client, _ = client

    response = test_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_state": ModelState.UNLOADED.value,
    }


def test_liveness_endpoint(client):
    test_client, _ = client

    response = test_client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness_endpoint_when_unloaded(client):
    test_client, _ = client

    response = test_client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "model_state": ModelState.UNLOADED.value,
    }


def test_readiness_endpoint_during_shutdown(client):
    test_client, manager = client
    manager._closing = True

    response = test_client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["detail"] == "Service is shutting down"


def test_model_load_error_returns_503(client):
    test_client, manager = client
    manager.exception_to_raise = ModelLoadError("Failed to load embedding model")

    response = test_client.post(
        "/v1/embeddings",
        json={
            "input": ["Some text"],
            "input_type": "document",
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Failed to load embedding model"


def test_unexpected_error_is_not_converted_to_503():
    app = FastAPI()
    manager = FakeEmbeddingManager()
    manager.exception_to_raise = RuntimeError("Unexpected bug")

    app.state.embedding_manager = manager
    app.state.settings = SimpleNamespace(
        model_name="Qwen/Qwen3-Embedding-0.6B"
    )
    app.include_router(router)

    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.post(
            "/v1/embeddings",
            json={
                "input": ["Some text"],
                "input_type": "document",
            },
        )

    assert response.status_code == 500