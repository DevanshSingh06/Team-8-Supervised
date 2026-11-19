"""FastAPI application factory."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import AsyncIterator, Callable

from fastapi import FastAPI

from src.backend.routes import router
from src.database.db import initialize_database

DEFAULT_DATABASE_PATH = Path(__file__).resolve().parents[2] / "data" / "achievements.sqlite3"
Predictor = Callable[[str], dict[str, str | float]]


def create_app(
    database_path: str | Path | None = None,
    predictor: Predictor | None = None,
) -> FastAPI:
    """Create the API app with an optional real ML predictor."""
    resolved_database_path = Path(
        database_path or os.environ.get("ACHIEVEMENT_DB_PATH", DEFAULT_DATABASE_PATH)
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        initialize_database(resolved_database_path)
        yield

    application = FastAPI(
        title="Student Achievement Intelligence Platform",
        lifespan=lifespan,
    )
    application.state.database_path = resolved_database_path
    application.state.predictor = predictor
    application.include_router(router)

    @application.get("/health")
    def health_check() -> dict[str, str]:
        """Report that the API process is responsive."""
        return {"status": "ok"}

    return application


app = create_app()
