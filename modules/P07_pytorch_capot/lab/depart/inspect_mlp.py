"""Look inside a small network with YOUR katas: parameters, activations, gradients (step F).

Needs P07.10 (ActivationRecorder) and P07.11 (count_parameters, parameters_by_child).
Run:  python inspect_mlp.py
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "katas"))  # your katas
from activations import ActivationRecorder  # noqa: E402
from count_params import count_parameters, model_size_bytes, parameters_by_child  # noqa: E402


def make_model(bias_of_layer_2: float | None) -> nn.Sequential:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(20, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    if bias_of_layer_2 is not None:  # a badly initialized layer
        with torch.no_grad():
            model[2].bias.fill_(bias_of_layer_2)
    return model


def inspect(model: nn.Module) -> None:
    g = torch.Generator().manual_seed(1)
    x = torch.randn(512, 20, generator=g)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()  # 3 classes

    # gradient norm of each weight matrix, caught by a hook on the parameter itself
    grad_norms: dict[str, float] = {}
    handles = [
        p.register_hook(lambda grad, n=name: grad_norms.__setitem__(n, grad.norm().item()))
        for name, p in model.named_parameters()
        if name.endswith("weight")
    ]
    with ActivationRecorder(model, ["1", "3"]) as recorder:
        loss = F.cross_entropy(model(x), y)
    loss.backward()
    for handle in handles:
        handle.remove()

    print(f"loss {loss.item():.3f}")
    for name, s in recorder.stats().items():
        print(
            f"activations after layer {name}: mean {s['mean']:.3f}, std {s['std']:.3f}, "
            f"zero fraction {s['zero_fraction']:.2f}"
        )
    for name, norm in grad_norms.items():
        print(f"gradient norm of {name:<9} {norm:.4f}")


def main() -> None:
    model = make_model(None)
    print(f"{count_parameters(model):,} parameters, {model_size_bytes(model):,} bytes")
    print(f"by child: {parameters_by_child(model)}")
    for title, bias in (("default initialization", None), ("bias of layer 2 set to -2", -2.0)):
        print(f"\n--- {title}")
        inspect(make_model(bias))


if __name__ == "__main__":
    main()
