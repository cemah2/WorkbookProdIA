"""P12 · A dynamic batching queue, like Triton's (P12.9).

A model computes a batch of 8 images much faster than 8 images one by one. But the
requests of a service arrive one at a time. Dynamic batching waits a few milliseconds to
group the requests that arrive together, calls the model ONCE for the group, and sends
each caller its own answer. This kata writes the queue with asyncio; the lab's API uses it
when ``TRIVISION_BATCHING=1``, and you measure what it changes (P12.16).

Run the tests:
    python -m pytest modules/P12_servir_surveiller/tests/test_batching.py -q
"""

import asyncio
import time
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
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be at least 1, got {max_batch_size}")
        if max_delay_s < 0:
            raise ValueError(f"max_delay_s must be >= 0, got {max_delay_s}")
        self.predict_batch = predict_batch
        self.max_batch_size = max_batch_size
        self.max_delay_s = max_delay_s
        self.batches = 0
        self.items = 0
        self._queue: asyncio.Queue | None = None
        self._worker: asyncio.Task | None = None

    async def submit(self, item: Any) -> Any:
        """The result of ``predict_batch`` for ``item``, computed in some batch."""
        if self._worker is None:
            self._queue = asyncio.Queue()
            self._worker = asyncio.create_task(self._run())
        future = asyncio.get_running_loop().create_future()
        await self._queue.put((item, future))
        return await future

    async def _collect(self) -> list[tuple[Any, asyncio.Future]]:
        """One batch: the first waiting item, then the ones that arrive in time."""
        batch = [await self._queue.get()]
        deadline = time.perf_counter() + self.max_delay_s
        while len(batch) < self.max_batch_size:
            if not self._queue.empty():  # already waiting: no reason to wait
                batch.append(self._queue.get_nowait())
                continue
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), remaining))
            except TimeoutError:
                break
        return batch

    async def _run(self) -> None:
        while True:
            batch = await self._collect()
            items = [item for item, _ in batch]
            try:
                results = await asyncio.to_thread(self.predict_batch, items)
                if len(results) != len(items):
                    raise ValueError(
                        f"predict_batch returned {len(results)} results for {len(items)} items"
                    )
            except Exception as error:  # noqa: BLE001 (every caller of the batch must know)
                for _, future in batch:
                    if not future.done():
                        future.set_exception(error)
            else:
                for (_, future), result in zip(batch, results, strict=True):
                    if not future.done():
                        future.set_result(result)
            self.batches += 1
            self.items += len(batch)

    async def close(self) -> None:
        """Stop the worker task."""
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None
