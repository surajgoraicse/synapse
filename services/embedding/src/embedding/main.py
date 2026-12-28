from fastapi import FastAPI

from embedding.api.routes import router
from embedding.core.lifespan import lifespan

app = FastAPI(
    title="Embedding Service",
    description="Local embedding inference service for obsidian-chat",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)