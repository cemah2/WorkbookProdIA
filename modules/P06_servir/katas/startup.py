"""P06 · Load the model once, when the application starts (P06.10).

Complete create_app in YOUR copy (mon_travail/P06_servir/katas/startup.py), then run:

    python -m pytest modules/P06_servir/tests/test_startup.py -q
"""

from collections.abc import Callable
from typing import Any

from fastapi import FastAPI

# A loader takes no argument and returns (model, model_version), for example
# (a RandomForestClassifier, "trivision-digits/2"). The lab gives the real one
# (model_loader.py); the tests give a fake one that counts its calls.
Loader = Callable[[], tuple[Any, str]]


def create_app(loader: Loader) -> FastAPI:
    """Return a FastAPI application that loads its model with loader(), once, at startup.

    Contract:
    - create_app itself does NOT call loader(): creating the application object must stay
      instantaneous (it happens when Python imports the module);
    - the application is FastAPI(title="TriVision digits", lifespan=...): the title appears
      in the documentation (/docs, /openapi.json);
    - its *lifespan* (an async context manager, P06 §3) calls
      loader() exactly once, when the server starts, before the first request; it stores
      the model in app.state.model and the version in app.state.model_version;
    - if loader() raises, the exception propagates: the server refuses to start (fail
      fast) instead of answering errors;
    - GET /health returns 200 and {"status": "ok", "model_version": <the version>};
    - no global variable: two applications created with two loaders keep their own model.

    In the tests, `with TestClient(app) as client:` starts the application (and runs its
    lifespan) like a real server would.
    """
    raise NotImplementedError("P06.10")
