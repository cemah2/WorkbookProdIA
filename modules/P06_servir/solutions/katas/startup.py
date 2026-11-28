"""P06 · Load the model once, when the application starts (P06.10, reference)."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request

Loader = Callable[[], tuple[Any, str]]


def create_app(loader: Loader) -> FastAPI:
    """Return a FastAPI application whose lifespan loads the model with loader() (see the stub)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Runs once per process, before the first request: a failure here stops the
        # start-up (fail fast) instead of serving errors.
        model, version = loader()
        app.state.model = model
        app.state.model_version = version
        yield  # the application serves requests here
        # (nothing to release when the application stops)

    app = FastAPI(title="TriVision digits", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        """Liveness: the process answers, and which model it serves."""
        return {"status": "ok", "model_version": request.app.state.model_version}

    return app
