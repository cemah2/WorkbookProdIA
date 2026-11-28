"""What autograd costs during a forward pass: memory and time (P07 lab, step E).

Run:  python bench_inference.py
"""

import time
from collections.abc import Callable

import torch
from torch import nn


def saved_activation_bytes(model: nn.Module, fn: Callable[[], torch.Tensor]) -> int:
    """Provided: size of the tensors autograd keeps for the backward pass, parameters excluded.

    torch.autograd.graph.saved_tensors_hooks calls `pack` on every tensor that an operation
    saves for its backward. The saved weights are the model's own parameters (no extra
    memory): we only add up the others, the activations.
    """
    parameters = {p.untyped_storage().data_ptr() for p in model.parameters()}
    total = 0

    def pack(t: torch.Tensor) -> torch.Tensor:
        nonlocal total
        if t.untyped_storage().data_ptr() not in parameters:
            total += t.nelement() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return total


def median_ms(fn: Callable[[], object], repeat: int = 20) -> float:
    for _ in range(3):
        fn()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2] * 1e3


def main() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(1024, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 10)
    )
    params = sum(p.numel() for p in model.parameters())
    print(f"MLP with {params:,} parameters ({params * 4 / 2**20:.1f} MiB in float32)\n")
    print(f"{'batch':>6}  {'forward pass':<24}{'time (ms)':>10}{'activations kept':>19}")
    for batch in (256, 1024):
        x = torch.randn(batch, 1024)

        def with_grad(x=x):
            return model(x)

        def with_no_grad(x=x):
            with torch.no_grad():
                return model(x)

        def with_inference_mode(x=x):
            with torch.inference_mode():
                return model(x)

        for label, fn in (
            ("autograd on", with_grad),
            ("torch.no_grad()", with_no_grad),
            ("torch.inference_mode()", with_inference_mode),
        ):
            kept = saved_activation_bytes(model, fn) / 2**20
            print(f"{batch:>6}  {label:<24}{median_ms(fn):>10.2f}{kept:>15.1f} MiB")


if __name__ == "__main__":
    main()
