"""P12 · A dynamic batching queue, like Triton's (P12.9).

A model computes a batch of 8 images much faster than 8 images one by one. But the
requests of a service arrive one at a time. Dynamic batching waits a few milliseconds to
group the requests that arrive together, calls the model ONCE for the group, and sends
each caller its own answer. This kata writes the queue with asyncio; the lab's API uses it
when ``TRIVISION_BATCHING=1``, and you measure what it changes (P12.16).

Run the tests:
    python -m pytest modules/P12_servir_surveiller/tests/test_batching.py -q
"""

import asyncio  # noqa: F401 (you will need it)
import time  # noqa: F401 (you will need it)
from collections.abc import Callable
from typing import Any


class DynamicBatcher:
    """Group the concurrent calls of ``submit`` into calls of ``predict_batch``.

    Args:
        predict_batch: a BLOCKING function (it computes: ONNX Runtime, NumPy) that takes a
            list of items and returns a list of results, in the same order and of the same
            length.
        max_batch_size: the largest number of items given to one call of ``predict_batch``.
        max_delay_s: the longest time, in seconds, the FIRST item of a batch waits for
            others to join it, counted from the moment the worker takes it from the queue.

    Behavior:
    - ``await submit(item)`` puts ``(item, future)`` in an ``asyncio.Queue`` and waits for
      the future; the first call starts the worker task (``asyncio.create_task``), in the
      running event loop.
    - The worker loops: it waits for one item; then it fills the batch up to
      ``max_batch_size`` items: the items already waiting in the queue are taken at once
      (``queue.get_nowait()``), and it waits for new ones only while less than
      ``max_delay_s`` has passed since it took the first one
      (``asyncio.wait_for(queue.get(), remaining)``, the remaining time measured with
      ``time.perf_counter``); then it runs ``predict_batch`` in a thread
      (``asyncio.to_thread``), so that the event loop keeps accepting requests meanwhile;
      then it gives each future its result. Batches are processed one after the other.
    - ``self.batches`` and ``self.items`` count the batches given to ``predict_batch``
      and the items they contained (failed batches included): their ratio is the average
      batch size, that the API exposes to Prometheus. Two integers, not a list: a service
      runs for weeks, a list of every batch would grow without end.
    - If ``predict_batch`` raises, every future of that batch gets the exception; if it
      returns a result whose length differs from the batch, every future gets a
      ``ValueError``. In both cases the worker goes on with the next batch.
    - ``await close()`` cancels the worker task (if any) and waits for it to stop.

    Raises:
        ValueError: (constructor) if ``max_batch_size < 1`` or ``max_delay_s < 0``.
    """

    def __init__(
        self,
        predict_batch: Callable[[list[Any]], list[Any]],
        *,
        max_batch_size: int = 8,
        max_delay_s: float = 0.005,
    ) -> None:
        raise NotImplementedError("P12.9")

    async def submit(self, item: Any) -> Any:
        """The result of ``predict_batch`` for ``item``, computed in some batch."""
        raise NotImplementedError("P12.9")

    async def close(self) -> None:
        """Stop the worker task."""
        raise NotImplementedError("P12.9")
