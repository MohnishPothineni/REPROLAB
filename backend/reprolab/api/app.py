"""FastAPI application factory with CORS configuration."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from reprolab.api.routes import router
from reprolab.config import Settings, get_settings


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    app = FastAPI(
        title="ReproLab Backend API (Person 1)",
        version="0.1.0",
        description=(
            "PDF ODE extraction, safe SymPy mathematical validation/compilation, "
            "preview simulation, curated benchmarks, and Jupyter notebook export."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
