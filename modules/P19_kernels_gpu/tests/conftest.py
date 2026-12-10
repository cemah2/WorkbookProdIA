"""Shared by the P19 tests: the device, and the Triton errors that hide an unfinished kata.

Without a GPU, the katas run their kernels in Triton's interpreter, on the CPU: the tests then
take a few seconds instead of a few milliseconds. With a GPU (on Kaggle), the same tests
compile the kernels and run them on the GPU.
"""

from __future__ import annotations

import re

import pytest
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def device() -> str:
    """``"cuda"`` when a GPU is visible, else ``"cpu"`` (the kernels are then interpreted)."""
    return DEVICE


def _unfinished(error: BaseException) -> NotImplementedError | None:
    """The NotImplementedError of a kernel stub, which Triton wraps in its own errors.

    The interpreter re-raises it as an ``InterpreterError``; the compiler (on a GPU) refuses
    the ``raise`` with a ``CompilationError`` whose message quotes the stub's code.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, NotImplementedError):
            return current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    found = re.search(r"NotImplementedError\(\s*['\"](P19\.\d+)['\"]", str(error))
    if type(error).__name__ == "CompilationError" and found:
        return NotImplementedError(found.group(1))
    return None


SPARE_BYTES = 1 << 20  # 1 MiB of spare room behind each tensor that a kata creates on the CPU
ALLOCATORS = ("empty", "empty_like", "zeros", "zeros_like", "full", "full_like")
_empty = torch.empty  # the real one, kept before the fixture below replaces it


@pytest.fixture(autouse=True)
def spare_room(monkeypatch):
    """Give the tensors created on the CPU during a test some spare room behind them.

    In the interpreter, a kernel that writes past the end of its output (a forgotten mask)
    writes into the memory of the Python process: it can crash it on the spot, with no test
    report. With 1 MiB of spare room behind each tensor that the kata allocates, such writes
    land in the spare room; the tests ``*_stays_inside``, which pass their own buffers to the
    kernels, then say what is wrong. On a GPU, nothing is changed.
    """
    if DEVICE != "cpu":
        yield
        return

    def padded(original):
        def allocate(*args, **kwargs):
            tensor = original(*args, **kwargs)
            if tensor.device.type != "cpu" or tensor.requires_grad or not tensor.is_contiguous():
                return tensor
            spare = SPARE_BYTES // tensor.element_size()
            room = _empty(tensor.numel() + spare, dtype=tensor.dtype)
            view = room[: tensor.numel()].view(tensor.shape)
            view.copy_(tensor)
            return view

        return allocate

    for name in ALLOCATORS:
        monkeypatch.setattr(torch, name, padded(getattr(torch, name)))
    yield


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """Show a kernel left as a stub like any unfinished kata (⏳), not as a Triton error."""
    try:
        return (yield)
    except Exception as error:
        unfinished = _unfinished(error)
        if unfinished is not None and unfinished is not error:
            raise unfinished from None
        raise
