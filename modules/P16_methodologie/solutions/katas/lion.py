"""P16 · The Lion optimizer, written from its formula (P16.9).

Reference implementation. Chen et al. 2023, "Symbolic Discovery of Optimization Algorithms"
(arXiv 2302.06675), Algorithm 2, for each parameter θ with gradient g and momentum m:

    c_t = β1 · m_{t-1} + (1 - β1) · g_t          the direction: an interpolation
    θ_t = θ_{t-1} - η · (sign(c_t) + λ · θ_{t-1})  a step of the same size η on every number
    m_t = β2 · m_{t-1} + (1 - β2) · g_t          the momentum, updated AFTER the step

Defaults of the paper: β1 = 0.9, β2 = 0.99. One state per parameter (the momentum), against
two for AdamW. Its learning rate is typically 3 to 10 times smaller than AdamW's, and its
weight decay λ 3 to 10 times larger (paper, §5).

Run the tests (a few seconds):
    python -m pytest modules/P16_methodologie/tests/test_lion.py -q
"""

from collections.abc import Callable, Iterable

import torch
from torch.optim import Optimizer


class Lion(Optimizer):
    """Lion (EvoLved Sign Momentum), a ``torch.optim.Optimizer``.

    Constructor: ``Lion(params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0)``, where
    ``params`` is ``model.parameters()`` or a list of parameter groups (dicts with
    ``"params"`` and, optionally, their own ``lr``, ``betas``, ``weight_decay``), as for every
    PyTorch optimizer.

    ``step(closure=None)``: for every parameter ``p`` of every group whose ``p.grad`` is not
    ``None``, with ``m = self.state[p]["exp_avg"]`` (created as ``torch.zeros_like(p)`` at the
    first step), in this order:

    1. ``c = β1 * m + (1 - β1) * grad``;
    2. ``p ← p - lr * (sign(c) + weight_decay * p)``, where ``torch.sign`` gives -1, 0 or +1
       and ``p`` on the right is its value before this step;
    3. ``m ← β2 * m + (1 - β2) * grad``, in place.

    It does not change ``p.grad``, and runs without building an autograd graph
    (``@torch.no_grad()``). If ``closure`` is given, it is called first (under
    ``torch.enable_grad()``) and its result is returned; otherwise ``step`` returns ``None``.
    Being an ``Optimizer``, it inherits ``zero_grad``, ``state_dict`` and ``load_state_dict``.

    Raises:
        ValueError: if ``lr`` < 0, ``weight_decay`` < 0, or a beta is not in [0, 1).
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0:
            raise ValueError(f"lr must be >= 0, got {lr}")
        if not all(0.0 <= beta < 1.0 for beta in betas):
            raise ValueError(f"betas must be in [0, 1), got {betas}")
        if weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
        super().__init__(params, {"lr": lr, "betas": betas, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (beta1, beta2), wd = group["lr"], group["betas"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(p)
                m = state["exp_avg"]
                c = beta1 * m + (1 - beta1) * grad  # the direction (a new tensor)
                p.mul_(1 - lr * wd)  # decoupled weight decay: - lr * wd * p (old p)
                p.add_(torch.sign(c), alpha=-lr)  # the same step size for every number
                m.mul_(beta2).add_(grad, alpha=1 - beta2)  # momentum, after the step
        return loss
