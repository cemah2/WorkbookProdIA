"""Train the Fashion-MNIST CNN like a professional (P08 lab, steps E and F).

What this script adds to the fit() of chapter 23: a command line, a complete checkpoint at
every epoch (YOUR kata P08.8) and an exact resume, early stopping whose state survives a
resume, the gradient norm, and tracking in MLflow (the server of your homelab, P05).

    python train.py --run-name baseline                 # a full run
    python train.py --run-name resumed --stop-after 3   # "crashes" after epoch 3
    python train.py --run-name resumed --resume         # resumes at epoch 4
    python train.py --help                              # every option

MLflow: the runs go to $MLFLOW_TRACKING_URI (http://127.0.0.1:5001 through the SSH tunnel of
P05, lab step B), experiment "P08-fashion-mnist". --no-mlflow trains without it.
"""

import argparse
import contextlib
import math
import os
import sys
import time
from pathlib import Path

import fmnist
import mlflow
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "katas"))  # your katas
from checkpoint import load_checkpoint, save_checkpoint  # noqa: E402

EXPERIMENT = "P08-fashion-mnist"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", required=True, help="name of the run and of its folder")
    parser.add_argument("--data-root", default="/data/fashion-mnist")
    parser.add_argument("--ckpt-dir", default="ckpt", help="checkpoints go to ckpt-dir/run-name/")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-3, help="peak learning rate of AdamW")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=3, help="early stopping, in epochs")
    parser.add_argument("--train-size", type=int, default=None, help="fewer training images")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--stop-after", type=int, default=None, help="simulate a crash")
    parser.add_argument("--resume", action="store_true", help="resume from run-name/last.pt")
    parser.add_argument(
        "--forget-rng", action="store_true", help="resume WITHOUT the random states (step F4)"
    )
    parser.add_argument("--test", action="store_true", help="evaluate on the test set (final run)")
    parser.add_argument("--no-mlflow", action="store_true")
    return parser.parse_args(argv)


def save_weights(model, path: Path) -> None:
    """Save the weights atomically (P08 §3): a temporary file, then a rename."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)


def resume(args, run_dir: Path, parts: dict, state: dict) -> int:
    """Restore the checkpoint into the freshly built objects; return the next epoch."""
    epoch, extra = load_checkpoint(run_dir / "last.pt", **parts)
    state.update(extra)
    if args.forget_rng:  # what an incomplete checkpoint would give: fresh random states
        fmnist.set_seeds(args.seed + 1)
        parts["loader_generator"].manual_seed(args.seed + 1)
    print(f"resumed from {run_dir / 'last.pt'}: epoch {epoch} done, best val_loss "
          f"{state['best_val_loss']:.4f} (epoch {state['best_epoch']})")  # fmt: skip
    return epoch + 1


def open_run(args, state: dict):
    """The MLflow run: the same one after a resume, so that its curves continue."""
    if args.no_mlflow:
        return contextlib.nullcontext()
    mlflow.set_experiment(EXPERIMENT)
    if args.resume and state["mlflow_run_id"] and not args.forget_rng:
        return mlflow.start_run(run_id=state["mlflow_run_id"])
    return mlflow.start_run(run_name=args.run_name)


def finish(args, model, test_loader, run_dir: Path, state: dict, tracking: bool) -> None:
    """Keep the final weights, reload the best ones, log them; the test set only if asked."""
    save_weights(model, run_dir / "final_weights.pt")  # to compare runs
    model.load_state_dict(torch.load(run_dir / "best.pt", weights_only=True))
    print(f"best epoch {state['best_epoch']} (val_loss {state['best_val_loss']:.4f}), "
          f"weights in {run_dir / 'best.pt'}")  # fmt: skip
    if tracking:
        mlflow.log_metric("best_epoch", state["best_epoch"])
        mlflow.log_artifact(str(run_dir / "best.pt"))
    if args.test:  # the test set: once, for the final model, never to choose
        test = fmnist.evaluate(model, test_loader)
        print(f"test_loss {test['loss']:.4f}  test_acc {test['accuracy']:.4f}")
        if tracking:
            mlflow.log_metrics({"test_loss": test["loss"], "test_acc": test["accuracy"]})


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fmnist.set_seeds(args.seed)
    train_loader, val_loader, test_loader, generator = fmnist.build_loaders(
        args.data_root, args.batch_size, args.seed, args.num_workers, args.train_size
    )
    model = fmnist.build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    parts = {"model": model, "optimizer": optimizer, "scheduler": scheduler,
             "loader_generator": generator}  # fmt: skip
    run_dir = Path(args.ckpt_dir) / args.run_name
    state = {"best_val_loss": math.inf, "best_epoch": 0, "bad_epochs": 0, "mlflow_run_id": ""}
    start_epoch = resume(args, run_dir, parts, state) if args.resume else 1

    with open_run(args, state) as active:
        tracking = active is not None
        if tracking:
            state["mlflow_run_id"] = active.info.run_id
            if start_epoch == 1 or args.forget_rng:  # params are logged once per run
                mlflow.log_params({**vars(args), "torch": torch.__version__,
                                   "threads": torch.get_num_threads(),
                                   "train_examples": len(train_loader.dataset)})  # fmt: skip
        for epoch in range(start_epoch, args.epochs + 1):
            started = time.perf_counter()
            lr = scheduler.get_last_lr()[0]
            metrics = fmnist.train_one_epoch(model, train_loader, optimizer)
            val = fmnist.evaluate(model, val_loader)
            scheduler.step()  # once per epoch, after the optimizer steps
            metrics |= {"val_loss": val["loss"], "val_acc": val["accuracy"], "lr": lr,
                        "epoch_seconds": time.perf_counter() - started}  # fmt: skip
            if val["loss"] < state["best_val_loss"]:
                state |= {"best_val_loss": val["loss"], "best_epoch": epoch, "bad_epochs": 0}
                run_dir.mkdir(parents=True, exist_ok=True)
                save_weights(model, run_dir / "best.pt")
            else:
                state["bad_epochs"] += 1
            if tracking:
                mlflow.log_metrics(metrics, step=epoch)
            print(f"epoch {epoch}/{args.epochs}  train_loss {metrics['train_loss']:.4f}  "
                  f"val_loss {val['loss']:.4f}  val_acc {val['accuracy']:.4f}  lr {lr:.2e}  "
                  f"grad_norm {metrics['grad_norm']:.2f}  {metrics['epoch_seconds']:.1f} s",
                  flush=True)  # fmt: skip
            save_checkpoint(run_dir / "last.pt", epoch=epoch, extra=state, **parts)
            if epoch == args.stop_after:
                print(f"simulated crash after epoch {epoch}: resume with --resume")
                sys.exit(1)  # an exception: MLflow marks the run FAILED, as after a real crash
            if state["bad_epochs"] >= args.patience:
                print(f"early stopping: no improvement for {args.patience} epochs")
                break
        finish(args, model, test_loader, run_dir, state, tracking)
    return 0


if __name__ == "__main__":
    sys.exit(main())
