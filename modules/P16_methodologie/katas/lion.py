"""P16 · The Lion optimizer, written from its formula (P16.9).

Chen et al. 2023, "Symbolic Discovery of Optimization Algorithms"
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
        raise NotImplementedError("P16.9")  # validate, then super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        raise NotImplementedError("P16.9")
