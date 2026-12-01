"""P09 · What a training step keeps in memory (P09.9).

Four things fill the memory of a training run: the parameters, their gradients, the state
of the optimizer (Adam keeps two values per parameter), and the activations that the
autograd saves for the backward pass (proportional to the batch size). The first three
depend only on the model and the optimizer; this kata estimates them, measures them, and
measures the activations with a hook of the autograd (P07 §5).

Run the tests:
    python -m pytest modules/P09_entrainer_vite/tests/test_memory.py -q
"""

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

STATES_PER_PARAMETER = {"sgd": 0, "sgd_momentum": 1, "adam": 2, "adamw": 2}


def tensor_bytes(t: torch.Tensor) -> int:
    """Bytes of the elements of ``t``: ``numel × element_size`` (``float32``: 4 bytes each)."""
    return t.numel() * t.element_size()


def parameter_bytes(model: nn.Module) -> int:
    """Bytes of all the parameters of ``model`` (a parameter shared by two layers counts once,
    as ``model.parameters()`` lists it once)."""
    return sum(tensor_bytes(p) for p in model.parameters())


def optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    """Bytes of every tensor in the optimizer's state (``optimizer.state``).

    For Adam and AdamW after one step: ``exp_avg`` and ``exp_avg_sq`` (each the size of its
    parameter) and ``step`` (a one-element tensor). 0 before the first step, and for plain
    SGD; SGD with momentum keeps one ``momentum_buffer`` per parameter. Values that are not
    tensors are ignored.
    """
    return sum(
        tensor_bytes(value)
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )


def estimate_training_bytes(
    n_params: int, optimizer: str, bytes_per_value: int = 4
) -> dict[str, int]:
    """Estimate the memory of parameters, gradients and optimizer state, without activations.

    Args:
        n_params: the number of parameters (values) of the model.
        optimizer: ``"sgd"``, ``"sgd_momentum"``, ``"adam"`` or ``"adamw"``
            (0, 1, 2 and 2 state values per parameter).
        bytes_per_value: 4 for float32 (the parameters, the gradients and the states are all
            stored in this type here).

    Returns:
        ``{"parameters": …, "gradients": …, "optimizer": …, "total": …}`` in bytes; the
        one-element ``step`` tensors of Adam are neglected.

    Raises:
        ValueError: for an unknown optimizer name.
    """
    if optimizer not in STATES_PER_PARAMETER:
        raise ValueError(
            f"unknown optimizer {optimizer!r}; expected one of {list(STATES_PER_PARAMETER)}"
        )
    parameters = n_params * bytes_per_value
    gradients = n_params * bytes_per_value
    states = STATES_PER_PARAMETER[optimizer] * n_params * bytes_per_value
    return {
        "parameters": parameters,
        "gradients": gradients,
        "optimizer": states,
        "total": parameters + gradients + states,
    }


def saved_activation_bytes(model: nn.Module, forward: Callable[[], Any]) -> int:
    """Bytes of the tensors the autograd saves for the backward pass during ``forward()``.

    ``forward`` runs the forward pass (for example ``lambda: model(x)``). While it runs,
    record every tensor that the autograd saves, with
    ``torch.autograd.graph.saved_tensors_hooks(pack, unpack)``: ``pack(t)`` is called with
    each saved tensor and must return it (``unpack`` returns its argument unchanged).
    Count each **storage** once (``t.untyped_storage()``: several saved tensors often share
    one; identify a storage by its ``data_ptr()``, its size by its ``nbytes()``), and leave
    out the storages of the model's parameters: they are kept anyway. Returns the total, in
    bytes. The output of ``forward`` is discarded.
    """
    parameters = {p.untyped_storage().data_ptr() for p in model.parameters()}
    storages: dict[int, int] = {}

    def pack(t: torch.Tensor) -> torch.Tensor:
        storage = t.untyped_storage()
        if storage.data_ptr() not in parameters:
            storages[storage.data_ptr()] = storage.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        forward()
    return sum(storages.values())
