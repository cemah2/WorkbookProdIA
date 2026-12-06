"""Load shedding: refuse at once what the API cannot serve in time (J3).

When requests arrive faster than the model computes, they wait: in the queue of the server,
then in the pool of threads that run ONNX Runtime. Each one waits longer than the previous
one, and soon EVERY answer is late, the memory grows, and the clients time out and resend.
Shedding keeps at most ``limit`` requests in flight: one more is answered ``503 Service
Unavailable`` immediately, with a ``Retry-After`` header (the client may try again later),
and the requests that are accepted keep a short latency. The API protects ``POST /predict``
this way, never its probes nor ``/metrics`` (cahier des charges, J3: why).

Used by the API as a FastAPI dependency of the prediction route::

    limiter = InFlightLimiter(8)

    @app.post("/predict", dependencies=[Depends(limiter.admission)])
    async def predict(...): ...
"""

from collections.abc import AsyncIterator

from fastapi import HTTPException  # noqa: F401 (for the code you write)


class InFlightLimiter:
    """At most ``limit`` requests in flight; the next ones are refused at once.

    Attributes (read by the API's metrics and by the tests):
        limit: the largest number of requests in flight.
        in_flight: the requests admitted and not yet finished.
        admitted: how many requests were admitted since the start.
        shed: how many requests were refused since the start.

    The API runs in ONE event loop (asyncio): between two ``await``, nothing else runs, so
    plain integers are enough, without a lock, as long as checking and incrementing
    ``in_flight`` happen without an ``await`` in between.
    """

    def __init__(self, limit: int, retry_after_s: int = 1) -> None:
        """Raises ValueError if ``limit < 1`` or ``retry_after_s < 1``."""
        raise NotImplementedError("PJ3 J3")

    def try_acquire(self) -> bool:
        """Admit one more request if fewer than ``limit`` are in flight: ``in_flight`` and
        ``admitted`` go up by one, return True. Otherwise ``shed`` goes up by one, return
        False (``in_flight`` does not change)."""
        raise NotImplementedError("PJ3 J3")

    def release(self) -> None:
        """One admitted request is finished: ``in_flight`` goes down by one.

        Raises RuntimeError if no request is in flight (a release without an acquire is a
        bug that would let more than ``limit`` requests in)."""
        raise NotImplementedError("PJ3 J3")

    async def admission(self) -> AsyncIterator[None]:
        """FastAPI dependency (``Depends(limiter.admission)``), a generator with ONE ``yield``:

        - if ``try_acquire()`` refuses: raise ``HTTPException(503, detail=..., headers=...)``
          with ``detail = f"overloaded: {limit} requests in flight, retry later"`` and the
          header ``Retry-After`` set to ``str(retry_after_s)`` (the endpoint never runs);
        - otherwise ``yield`` (the endpoint runs), and ``release()`` when it is over, even
          if the endpoint raised an exception (``try`` / ``finally``).
        """
        raise NotImplementedError("PJ3 J3")
        yield  # makes this function an async generator, as FastAPI expects; never reached
