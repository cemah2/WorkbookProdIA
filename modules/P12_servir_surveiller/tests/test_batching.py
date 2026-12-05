"""Tests of the kata P12.9: the dynamic batching queue.

A fake model records the batches it receives; asyncio.run drives the concurrent calls.
"""

import asyncio
import threading
import time

import pytest


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


class FakeModel:
    """predict_batch: x -> 10 * x, recording the size of each batch (thread-safe)."""

    def __init__(self, seconds: float = 0.0, fail_on: int | None = None, short: bool = False):
        self.sizes: list[int] = []
        self.seconds, self.fail_on, self.short = seconds, fail_on, short
        self.lock = threading.Lock()

    def __call__(self, items: list) -> list:
        with self.lock:
            self.sizes.append(len(items))
        if self.seconds:
            time.sleep(self.seconds)
        if self.fail_on is not None and self.fail_on in items:
            raise RuntimeError(f"cannot predict {self.fail_on}")
        results = [10 * x for x in items]
        return results[:-1] if self.short else results


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=10))


def test_groups_concurrent_requests(kata):
    model = FakeModel()

    async def scenario():
        batcher = kata("batching").DynamicBatcher(model, max_batch_size=4, max_delay_s=0.05)
        results = await asyncio.gather(*(batcher.submit(i) for i in range(10)))
        await batcher.close()
        return results, batcher

    results, batcher = run(scenario())
    if results != [10 * i for i in range(10)]:
        fail(
            f"10 appels simultanés : attendu les résultats [0, 10, …, 90] dans l'ordre des "
            f"appels, obtenu {results}"
        )
    if model.sizes != [4, 4, 2]:
        fail(
            f"10 appels simultanés, max_batch_size=4 : attendu des lots de [4, 4, 2], obtenu "
            f"{model.sizes}"
        )
    if (batcher.batches, batcher.items) != (3, 10):
        fail(
            f"compteurs batches et items : attendu (3, 10), obtenu ({batcher.batches}, "
            f"{batcher.items})"
        )


def test_a_lone_request_waits_at_most_the_delay(kata):
    model = FakeModel()

    async def scenario():
        batcher = kata("batching").DynamicBatcher(model, max_batch_size=8, max_delay_s=0.1)
        started = time.perf_counter()
        result = await batcher.submit(3)
        elapsed = time.perf_counter() - started
        await batcher.close()
        return result, elapsed

    result, elapsed = run(scenario())
    if result != 30 or model.sizes != [1]:
        fail(
            f"un appel seul : attendu le résultat 30 dans un lot de 1, "
            f"obtenu {result} et {model.sizes}"
        )
    if not 0.09 <= elapsed < 0.5:
        fail(
            f"un appel seul avec max_delay_s=0.1 : attendu une attente d'environ 0,1 s, obtenu "
            f"{elapsed:.3f} s ; l'attente se compte depuis le premier élément du lot"
        )


def test_late_arrivals_join_the_batch_in_time(kata):
    model = FakeModel()

    async def scenario():
        batcher = kata("batching").DynamicBatcher(model, max_batch_size=8, max_delay_s=0.2)

        async def later(x, delay):
            await asyncio.sleep(delay)
            return await batcher.submit(x)

        results = await asyncio.gather(later(1, 0.0), later(2, 0.05), later(3, 0.4))
        await batcher.close()
        return results

    results = run(scenario())
    if results != [10, 20, 30] or model.sizes != [2, 1]:
        fail(
            f"appels à 0, 50 et 400 ms, max_delay_s=0.2 : attendu les lots [2, 1] (le 3e "
            f"arrive trop tard), obtenu {model.sizes}"
        )


def test_an_error_reaches_every_caller_of_the_batch(kata):
    model = FakeModel(fail_on=2)

    async def scenario():
        batcher = kata("batching").DynamicBatcher(model, max_batch_size=4, max_delay_s=0.05)
        first = await asyncio.gather(*(batcher.submit(i) for i in range(3)), return_exceptions=True)
        after = await batcher.submit(5)  # the worker must still be alive
        await batcher.close()
        return first, after

    first, after = run(scenario())
    if not all(isinstance(r, RuntimeError) for r in first):
        fail(
            f"predict_batch lève une exception : attendu RuntimeError pour chacun des 3 appels "
            f"du lot, obtenu {first}"
        )
    if after != 50:
        fail(
            f"un appel après le lot en erreur : attendu 50, obtenu {after!r} ; le worker "
            "doit continuer"
        )


def test_a_wrong_number_of_results_is_an_error(kata):
    model = FakeModel(short=True)

    async def scenario():
        batcher = kata("batching").DynamicBatcher(model, max_batch_size=4, max_delay_s=0.02)
        got = await asyncio.gather(*(batcher.submit(i) for i in range(3)), return_exceptions=True)
        await batcher.close()
        return got

    got = run(scenario())
    if not all(isinstance(r, ValueError) for r in got):
        fail(
            f"predict_batch rend 2 résultats pour 3 éléments : attendu ValueError pour chaque "
            f"appel, obtenu {got}"
        )


def test_the_model_runs_outside_the_event_loop(kata):
    """While the model computes for 0.3 s, a 50 ms asyncio sleep must not wait for it."""
    model = FakeModel(seconds=0.3)

    async def scenario():
        batcher = kata("batching").DynamicBatcher(model, max_batch_size=4, max_delay_s=0.0)
        slow = asyncio.create_task(batcher.submit(1))
        started = time.perf_counter()
        await asyncio.sleep(0.05)  # the model starts computing during this sleep
        tick = time.perf_counter() - started
        await slow
        await batcher.close()
        return tick

    tick = run(scenario())
    if tick > 0.2:
        fail(
            f"une attente de 50 ms pendant le calcul du modèle (0,3 s) : attendu environ "
            f"0,05 s, obtenu {tick:.2f} s ; le modèle bloque la boucle (asyncio.to_thread ?)"
        )


def test_the_delay_counts_from_the_first_item(kata):
    """Arrivals every 150 ms, max_delay_s=0.25: the deadline does not move with each arrival."""
    model = FakeModel()

    async def scenario():
        batcher = kata("batching").DynamicBatcher(model, max_batch_size=8, max_delay_s=0.25)

        async def later(x, delay):
            await asyncio.sleep(delay)
            return await batcher.submit(x)

        results = await asyncio.gather(*(later(i, 0.15 * i) for i in range(4)))
        await batcher.close()
        return results

    results = run(scenario())
    if results != [0, 10, 20, 30] or model.sizes != [2, 2]:
        fail(
            f"appels à 0, 150, 300 et 450 ms, max_delay_s=0.25 : attendu les lots [2, 2], "
            f"obtenu {model.sizes} ; l'échéance d'un lot se fixe une fois, à l'arrivée de son "
            f"premier élément"
        )


def test_waiting_items_are_taken_without_delay(kata):
    """With max_delay_s=0, the items already in the queue still form one batch."""
    model = FakeModel()

    async def scenario():
        batcher = kata("batching").DynamicBatcher(model, max_batch_size=8, max_delay_s=0.0)
        await asyncio.gather(*(batcher.submit(i) for i in range(5)))
        await batcher.close()

    run(scenario())
    if model.sizes != [5]:
        fail(
            f"5 appels simultanés, max_delay_s=0 : attendu un lot de 5 (les éléments déjà "
            f"en file sont pris sans attendre), obtenu {model.sizes}"
        )


@pytest.mark.parametrize("kwargs", [{"max_batch_size": 0}, {"max_delay_s": -0.1}])
def test_invalid_settings(kata, expect_error, kwargs):
    cls = kata("batching").DynamicBatcher
    expect_error(ValueError, lambda: cls(FakeModel(), **kwargs), f"DynamicBatcher({kwargs})")
