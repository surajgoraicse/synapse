from fastapi import FastAPI

from reranking.api.routes import router
from reranking.core.config import get_settings
from reranking.core.lifespan import lifespan

settings = get_settings()

# Lifespan eagerly loads the ONNX reranker on startup and clears it on shutdown.
app = FastAPI(
    title="Reranking Service",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)
