"""P07 · A hook that records activations (P07.10).

Complete ActivationRecorder in YOUR copy (mon_travail/P07_pytorch_capot/katas/activations.py),
then run:

    python -m pytest modules/P07_pytorch_capot/tests/test_activations.py -q

Forward hooks let you look inside a model without changing its code (P07 §5): to extract
features, to watch for dead ReLUs or exploding values, to debug a NaN.
"""

from collections.abc import Iterable

import torch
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
        modules = dict(model.named_modules())
        if layer_names is None:
            names = [n for n, m in modules.items() if n and not any(True for _ in m.children())]
        else:
            names = list(layer_names)
            unknown = [n for n in names if n not in modules]
            if unknown:
                raise KeyError(f"no module named {unknown} in the model")
        self.model = model
        self.layers = {name: modules[name] for name in names}
        self.activations: dict[str, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _hook_for(self, name: str):
        def hook(module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            # detach: out of the graph; clone: safe from later in-place operations
            self.activations[name] = output.detach().clone()

        return hook

    def __enter__(self) -> "ActivationRecorder":
        for name, module in self.layers.items():
            self._handles.append(module.register_forward_hook(self._hook_for(name)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def stats(self) -> dict[str, dict[str, float]]:
        result = {}
        for name, recorded in self.activations.items():
            act = recorded.float()
            result[name] = {
                "mean": act.mean().item(),
                "std": act.std().item(),
                "zero_fraction": (act == 0).float().mean().item(),
            }
        return result
