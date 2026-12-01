"""Tests of the Fashion-MNIST training code (P08 lab, step C; P08 §5).

They use small random tensors, not the real images: no download, a few seconds in all.
Two of them use YOUR katas P08.8 (checkpoint) and P08.10 (overfit_check).

    python -m pytest test_fmnist.py -q
"""

import math
import sys
from pathlib import Path

import fmnist
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "katas"))  # your katas
from checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from overfit_check import overfit_one_batch  # noqa: E402


@pytest.fixture
def batch() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return torch.randn(16, 1, 28, 28, generator=g), torch.randint(0, 10, (16,), generator=g)


def test_output_shape_and_dtype(batch):
    torch.manual_seed(0)
    logits = fmnist.build_model()(batch[0])
    assert logits.shape == (16, 10) and logits.dtype == torch.float32


def test_initial_loss_is_close_to_ln_10(batch):
    torch.manual_seed(0)
    model = fmnist.build_model().eval()
    with torch.no_grad():
        loss = F.cross_entropy(model(batch[0]), batch[1]).item()
    assert abs(loss - math.log(10)) < 0.3, f"initial loss {loss:.3f}, expected about ln 10 = 2.303"


def test_every_parameter_gets_a_gradient(batch):
    torch.manual_seed(0)
    model = fmnist.build_model()
    F.cross_entropy(model(batch[0]), batch[1]).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not missing, f"no gradient for {missing}"


def test_examples_do_not_influence_each_other_in_eval_mode(batch):
    torch.manual_seed(0)
    model = fmnist.build_model().eval()
    with torch.no_grad():
        together = model(batch[0])
        alone = model(batch[0][3:4])
    torch.testing.assert_close(alone[0], together[3])


def test_model_overfits_one_batch(batch):
    torch.manual_seed(0)
    success, losses = overfit_one_batch(fmnist.build_model(), *batch, lr=1e-2, max_steps=300)
    assert success, f"loss still {losses[-1]:.3f} after {len(losses)} steps"


def test_resume_gives_the_same_weights(tmp_path):
    g = torch.Generator().manual_seed(1)
    data = TensorDataset(torch.randn(96, 1, 28, 28, generator=g), torch.randint(0, 10, (96,)))

    def setup():
        torch.manual_seed(0)
        model = fmnist.build_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)
        generator = torch.Generator().manual_seed(0)
        loader = DataLoader(data, batch_size=32, shuffle=True, generator=generator)
        return model, optimizer, scheduler, generator, loader

    def epochs(model, optimizer, scheduler, loader, n):
        for _ in range(n):
            fmnist.train_one_epoch(model, loader, optimizer)
            scheduler.step()

    model, optimizer, scheduler, generator, loader = setup()
    epochs(model, optimizer, scheduler, loader, 4)
    straight = model.state_dict()

    model, optimizer, scheduler, generator, loader = setup()
    epochs(model, optimizer, scheduler, loader, 2)
    parts = {"model": model, "optimizer": optimizer, "scheduler": scheduler,
             "loader_generator": generator}  # fmt: skip
    save_checkpoint(tmp_path / "last.pt", epoch=2, **parts)
    torch.manual_seed(123)  # a new process would start from other random states
    model, optimizer, scheduler, generator, loader = setup()
    parts = {"model": model, "optimizer": optimizer, "scheduler": scheduler,
             "loader_generator": generator}  # fmt: skip
    load_checkpoint(tmp_path / "last.pt", **parts)
    epochs(model, optimizer, scheduler, loader, 2)
    for name, value in model.state_dict().items():
        assert torch.equal(value, straight[name]), f"{name} differs after the resume"
