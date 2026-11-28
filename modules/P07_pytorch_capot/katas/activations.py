"""P07 · A hook that records activations (P07.10).

Complete ActivationRecorder in YOUR copy (mon_travail/P07_pytorch_capot/katas/activations.py),
then run:

    python -m pytest modules/P07_pytorch_capot/tests/test_activations.py -q

Forward hooks let you look inside a model without changing its code (P07 §5): to extract
features, to watch for dead ReLUs or exploding values, to debug a NaN.
"""

from collections.abc import Iterable

import torch  # noqa: F401 (you will need it)
from torch import nn


class ActivationRecorder:
    """Record the output of chosen layers of a model, during a `with` block.

    Usage
    -----
    >>> with ActivationRecorder(model, ["0", "2"]) as rec:
    ...     model(x)
    >>> rec.activations["0"].shape

    Contract:
    - __init__(model, layer_names=None): layer_names are names given by
      model.named_modules() ("0", "encoder.fc1"...); None means every LEAF sub-module (a
      module without children; the model itself, named "", is excluded). An unknown name
      raises KeyError, before anything is registered;
    - __enter__ registers one forward hook per layer and returns the recorder itself;
    - each forward pass stores, in self.activations[name], a copy of the layer's output that
      is detached from the autograd graph AND independent of later in-place changes (a later
      nn.ReLU(inplace=True) must not modify what was recorded); a new forward pass replaces
      the previous record;
    - __exit__ removes every hook, even when the block raised an exception (which is then
      propagated); the recorded activations remain available afterwards;
    - stats() returns {name: {"mean": float, "std": float, "zero_fraction": float}} for
      every recorded layer, computed over ALL the elements of the recorded tensor: "std" is
      torch.std's default (unbiased: divided by n - 1), and zero_fraction is the share of
      elements exactly equal to 0 (a ReLU layer whose zero_fraction is close to 1 is "dead").
    """

    def __init__(self, model: nn.Module, layer_names: Iterable[str] | None = None) -> None:
        raise NotImplementedError("P07.10")

    def __enter__(self) -> "ActivationRecorder":
        raise NotImplementedError("P07.10")

    def __exit__(self, exc_type, exc, tb) -> None:
        raise NotImplementedError("P07.10")

    def stats(self) -> dict[str, dict[str, float]]:
        raise NotImplementedError("P07.10")
