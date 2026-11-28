"""P07 · Count the parameters of a model (P07.11).

Complete the functions in YOUR copy (mon_travail/P07_pytorch_capot/katas/count_params.py),
then run:

    python -m pytest modules/P07_pytorch_capot/tests/test_count_params.py -q

How many parameters, how many of them are trained, how much memory: the first questions to
ask about any model (P07 §6), and the formula of workbookIA ch. 16 to check them.
"""

from collections.abc import Sequence

from torch import nn


def mlp_parameter_count(sizes: Sequence[int], bias: bool = True) -> int:
    """Number of parameters of a dense network (MLP) with these layer sizes, by the formula.

    sizes = (n_0, n_1, ..., n_L): n_0 inputs, then the width of each layer. Each layer l has
    n_{l-1} * n_l weights, plus n_l biases if bias is True (workbookIA ch. 16).

    Example
    -------
    >>> mlp_parameter_count((784, 128, 10))     # 784*128 + 128 + 128*10 + 10
    101770
    """
    total = 0
    for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
        total += n_in * n_out + (n_out if bias else 0)
    return total


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of scalar parameters of the model.

    A parameter shared by several layers (the same nn.Parameter object, as in weight tying)
    is counted ONCE. With trainable_only=True, only parameters with requires_grad=True count
    (a frozen layer does not). Buffers are not parameters.
    """
    unique = {id(p): p for p in model.parameters()}  # parameters() already skips duplicates
    return sum(p.numel() for p in unique.values() if p.requires_grad or not trainable_only)


def parameters_by_child(model: nn.Module) -> dict[str, int]:
    """Number of parameters of each direct child of the model, by child name.

    Each child counts all the parameters below it (recursively). Parameters registered
    directly on the model itself, if any, are reported under the key "" (the empty string).
    A child without parameters appears with 0. (With shared parameters, the values may add up
    to more than count_parameters(model).)

    Example
    -------
    >>> parameters_by_child(nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 1)))
    {'0': 16, '1': 0, '2': 5}
    """
    result = {
        name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()
    }
    own = sum(p.numel() for p in model.parameters(recurse=False))
    if own:
        result[""] = own
    return result


def model_size_bytes(model: nn.Module, include_buffers: bool = True) -> int:
    """Memory taken by the model's tensors, in bytes: numel * element_size, summed.

    Shared parameters count once; buffers (running statistics...) count if include_buffers.
    A model converted to float16 or bfloat16 takes half the bytes of float32.
    """
    tensors = {id(p): p for p in model.parameters()}
    if include_buffers:
        tensors.update({id(b): b for b in model.buffers()})
    return sum(t.numel() * t.element_size() for t in tensors.values())
