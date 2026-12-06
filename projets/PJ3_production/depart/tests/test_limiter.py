"""Contract of the load shedding: InFlightLimiter and its FastAPI dependency (J3)."""

import asyncio

import httpx2
import pytest
from fastapi import Depends, FastAPI

from trivision_serve.limiter import InFlightLimiter


def test_acquire_release_and_counters():
    limiter = InFlightLimiter(2)
    assert (limiter.limit, limiter.in_flight, limiter.admitted, limiter.shed) == (2, 0, 0, 0)
    assert limiter.try_acquire() and limiter.try_acquire()
    assert not limiter.try_acquire(), "a third request with a limit of 2 must be refused"
    assert (limiter.in_flight, limiter.admitted, limiter.shed) == (2, 2, 1)
    limiter.release()
    assert limiter.in_flight == 1
    assert limiter.try_acquire()
    assert (limiter.in_flight, limiter.admitted, limiter.shed) == (2, 3, 1)


def test_invalid_settings_and_release_without_acquire():
    for limit, retry in ((0, 1), (-3, 1), (2, 0)):
        with pytest.raises(ValueError):
            InFlightLimiter(limit, retry)
    limiter = InFlightLimiter(1)
    with pytest.raises(RuntimeError):
        limiter.release()
    assert limiter.in_flight == 0


def slow_app(limiter: InFlightLimiter) -> FastAPI:
    """/slow waits 0.3 s behind the limiter; /fail raises behind it; /free is not limited."""
    app = FastAPI()

    @app.get("/slow", dependencies=[Depends(limiter.admission)])
    async def slow() -> dict:
        await asyncio.sleep(0.3)
        return {"ok": True}

    @app.get("/fail", dependencies=[Depends(limiter.admission)])
    async def fail() -> dict:
        raise RuntimeError("boom")

    @app.get("/free")
    async def free() -> dict:
        return {"free": True}

    return app


async def burst(app: FastAPI, path: str, n: int) -> list[httpx2.Response]:
    """``n`` requests at the same time (one event loop: they overlap during the sleep)."""
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        return await asyncio.gather(*(client.get(path) for _ in range(n)))


def test_a_burst_beyond_the_limit_is_shed_at_once():
    limiter = InFlightLimiter(3, retry_after_s=2)
    answers = asyncio.run(burst(slow_app(limiter), "/slow", 8))
    codes = sorted(answer.status_code for answer in answers)
    assert codes == [200] * 3 + [503] * 5, f"expected 3 answers 200 and 5 answers 503, got {codes}"
    refused = next(answer for answer in answers if answer.status_code == 503)
    assert refused.headers.get("Retry-After") == "2", "a 503 must say when to retry: Retry-After"
    assert refused.json() == {"detail": "overloaded: 3 requests in flight, retry later"}
    assert (limiter.in_flight, limiter.admitted, limiter.shed) == (0, 3, 5)


def test_requests_one_after_the_other_are_never_shed():
    limiter = InFlightLimiter(1)

    async def one_by_one():
        transport = httpx2.ASGITransport(app=slow_app(limiter))
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            return [(await client.get("/slow")).status_code for _ in range(3)]

    assert asyncio.run(one_by_one()) == [200, 200, 200]
    assert (limiter.in_flight, limiter.admitted, limiter.shed) == (0, 3, 0)


def test_released_even_when_the_endpoint_fails():
    limiter = InFlightLimiter(2)
    answers = asyncio.run(burst(slow_app(limiter), "/fail", 2))
    assert [answer.status_code for answer in answers] == [500, 500]
    assert limiter.in_flight == 0, "an exception in the endpoint must not keep its place"
    assert limiter.admitted == 2


def test_routes_without_the_dependency_are_not_limited():
    limiter = InFlightLimiter(1)
    answers = asyncio.run(burst(slow_app(limiter), "/free", 5))
    assert [answer.status_code for answer in answers] == [200] * 5
    assert (limiter.admitted, limiter.shed) == (0, 0)
