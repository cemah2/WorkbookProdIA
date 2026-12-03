"""My own tests, beyond the kit's contract tests: cases the kit does not check."""

import mlflow
import pytest
import torch
from mlflow import MlflowClient
from torchvision.models import resnet18

from trivision import evaluate, train
from trivision.augment import augment_batch
from trivision.checkpoint import load_checkpoint, save_checkpoint
from trivision.config import load_config
from trivision.schedule import lr_factor
from trivision.tracking import log_evaluation, log_run

from .conftest import fast_overrides


def test_shift_fills_the_gap_with_the_border_pixels():
    image = torch.zeros(1, 3, 6, 8, dtype=torch.uint8)
    image[..., 0] = 200  # a bright left column: a shift to the right repeats it
    for seed in range(20):
        out = augment_batch(image, torch.Generator().manual_seed(seed), flip=False, max_shift=2)
        assert set(out.unique().tolist()) <= {0, 200}, "no new value: the border is repeated"


def test_schedule_with_a_single_step():
    assert lr_factor(0, 1, 0) == 1.0


def test_resumed_optimizer_takes_the_same_next_step(tmp_path):
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    x = torch.randn(8, 4)
    for _ in range(3):
        optimizer.zero_grad()
        model(x).pow(2).mean().backward()
        optimizer.step()
    save_checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict()},
                    tmp_path / "c.pt")  # fmt: skip
    twin = torch.nn.Linear(4, 2)
    twin_opt = torch.optim.AdamW(twin.parameters(), lr=0.1)
    state = load_checkpoint(tmp_path / "c.pt")
    twin.load_state_dict(state["model"])
    twin_opt.load_state_dict(state["optimizer"])
    for m, opt in ((model, optimizer), (twin, twin_opt)):
        opt.zero_grad()
        m(x).pow(2).mean().backward()
        opt.step()
    assert torch.equal(model.weight, twin.weight)


def test_learning_rates_of_the_groups(tiny_root, tmp_path, config_path, monkeypatch):
    cfg = load_config(config_path, fast_overrides(tiny_root, tmp_path, "x"))
    parts = train.build(cfg, train.distributed.Dist(), steps_per_epoch=6)
    assert [g["initial_lr"] for g in parts["optimizer"].param_groups] == [3e-3]
    fake = tmp_path / "fake.pth"
    torch.save(resnet18(weights=None).state_dict(), fake)
    monkeypatch.setattr(train, "download_weights", lambda directory: fake)
    pretrained = {"model.name": "resnet18_pretrained"}
    cfg = load_config(config_path, fast_overrides(tiny_root, tmp_path, "y", **pretrained))
    parts = train.build(cfg, train.distributed.Dist(), steps_per_epoch=6)
    lrs = [g["initial_lr"] for g in parts["optimizer"].param_groups]
    assert lrs == pytest.approx([3e-4, 3e-3]), "backbone: lr x backbone_lr_factor"


def test_resume_refuses_overrides(tiny_root, tmp_path, config_path):
    run_dir = train.main(["--config", str(config_path), "--stop-after", "1",
                          *fast_overrides(tiny_root, tmp_path / "runs", "r")])  # fmt: skip
    with pytest.raises(SystemExit):
        train.main(["--resume", str(run_dir), "train.epochs=9"])


def test_test_metrics_join_the_same_mlflow_run(tiny_root, tmp_path, config_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment("pj2-extra", artifact_location=str(tmp_path / "artifacts"))
    run_dir = train.main(["--config", str(config_path),
                          *fast_overrides(tiny_root, tmp_path / "runs", "t")])  # fmt: skip
    run_id = log_run(run_dir, experiment="pj2-extra")
    evaluate.main([str(run_dir), "--split", "test"])
    log_evaluation(run_dir, "test")
    run = MlflowClient(uri).get_run(run_id)
    assert "test_accuracy" in run.data.metrics
    mlflow.set_tracking_uri(None)


def test_options_and_overrides_in_any_order(tiny_root, tmp_path, config_path):
    overrides = fast_overrides(tiny_root, tmp_path / "runs", "mixed")
    run_dir = train.main([*overrides[:3], "--stop-after", "1", *overrides[3:],
                          "--config", str(config_path)])  # fmt: skip
    assert load_checkpoint(run_dir / "last.pt")["epoch"] == 0
