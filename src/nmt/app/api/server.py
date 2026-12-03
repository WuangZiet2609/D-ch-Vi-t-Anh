"""FastAPI application factory with lifespan model warmup, CORS, and Uvicorn entrypoint."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from nmt.app.api.model_manager import ModelManager
from nmt.app.api.routes import router
from nmt.config.loader import load_config
from nmt.config.schemas import AppConfig
from nmt.utils.logging import configure_logging


def create_app(
    config: AppConfig | None = None,
    model_manager: ModelManager | None = None,
) -> FastAPI:
    """Create and configure the FastAPI translation application."""
    resolved_config = config or load_config(
        config_paths=[
            p
            for p in (
                Path("configs/models/envit5_base.yaml"),
                Path("configs/app/serving.yaml"),
            )
            if p.exists()
        ]
    )
    configure_logging(resolved_config.log_level)
    manager = model_manager or ModelManager(resolved_config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if model_manager is None:
            manager.preload_default()
        try:
            yield
        finally:
            if model_manager is None:
                manager.unload_all()

    app = FastAPI(
        title="English-Vietnamese Neural Machine Translation API",
        version="0.1.0",
        description="Modular Seq2Seq En->Vi translation service supporting single, batch, file, and side-by-side model comparison.",
        lifespan=lifespan,
    )
    app.state.config = resolved_config
    app.state.model_manager = manager

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_config.serving.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app
