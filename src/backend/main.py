"""FastAPI application factory."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI

from src.backend.routes import router
from src.database.db import (
    DEFAULT_DATABASE_PATH,
    initialize_database,
    resolve_database_path,
)
from src.database.seed import seed_database_if_empty


def create_app(
    database_path: str | Path | None = None,
) -> FastAPI:
    """Create the API app with an optional isolated SQLite database path."""
    resolved_database_path = resolve_database_path(database_path)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        initialize_database(resolved_database_path)
        if Path(resolved_database_path).resolve() == DEFAULT_DATABASE_PATH.resolve():
            seed_database_if_empty(resolved_database_path)
        yield

    application = FastAPI(
        title="Student Achievement Intelligence Platform",
        lifespan=lifespan,
    )
    application.state.database_path = resolved_database_path
    application.include_router(router)

    @application.get("/health")
    def health_check() -> dict[str, str]:
        """Report that the API process is responsive."""
        return {"status": "ok"}

    return application


app = create_app()
