"""Profile a few training steps of a configuration (P09 §1-2): where does the time go?

    python -m trivision.profile model.name=trinet --steps 20
    python -m trivision.profile train.num_workers=2 train.channels_last=true

One process, the same data, model and optimizer as trivision.train. After a warm-up, the
``--steps`` next steps run under torch.profiler, each split into a "data" range (wait for the
batch, augment, move, normalize) and a "step" range (forward, loss, backward, optimizer). Prints
the 12 operators of largest self time, the median step and the share of data; writes the trace
(open it in https://ui.perfetto.dev, P09 §1).
"""

import argparse
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from trivision import distributed
from trivision.augment import augment_batch
from trivision.config import load_config
from trivision.data import normalize
from trivision.models import normalization
from trivision.train import build, make_loaders


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--config", type=Path, default=Path("conf/train.yaml"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("runs/profile"))
    args = parser.parse_intermixed_args(argv)
    cfg = load_config(args.config, args.overrides)
    d = distributed.setup(cfg.train.threads)
    loader, _, _ = make_loaders(cfg, d)
    parts = build(cfg, d, len(loader))
    model, optimizer, scheduler = parts["model"], parts["optimizer"], parts["scheduler"]
    mean, std = normalization(cfg.model.name)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.train.label_smoothing)
    generator = torch.Generator().manual_seed(cfg.seed)
    model.train()

    def batches():
        while True:
            yield from loader

    stream = batches()
    activities = [ProfilerActivity.CPU]
    if d.device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    data_times, step_times = [], []
    # the warm-up steps run but are not recorded: the table covers the --steps measured ones
    plan = schedule(wait=0, warmup=args.warmup, active=args.steps, repeat=1)
    with profile(activities=activities, schedule=plan, acc_events=True) as prof:
        for i in range(args.warmup + args.steps):
            t0 = time.perf_counter()
            with record_function("data"):
                images, labels = next(stream)
                if cfg.train.augment:
                    images = augment_batch(images, generator)
                x = normalize(images.to(d.device), mean, std)
                if cfg.train.channels_last:
                    x = x.contiguous(memory_format=torch.channels_last)
                y = labels.to(d.device)
            t1 = time.perf_counter()
            with record_function("step"):
                with torch.autocast(d.device.type, dtype=torch.float16, enabled=parts["amp"]):
                    loss = loss_fn(model(x), y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                if d.device.type == "cuda":
                    torch.cuda.synchronize()
            t2 = time.perf_counter()
            prof.step()
            if i >= args.warmup:
                data_times.append(t1 - t0)
                step_times.append(t2 - t1)
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=12))
    args.out.mkdir(parents=True, exist_ok=True)
    trace = args.out / f"trace_{cfg.model.name}_{cfg.data.size}_{time.strftime('%H%M%S')}.json"
    prof.export_chrome_trace(str(trace))
    data_ms, step_ms = 1e3 * statistics.median(data_times), 1e3 * statistics.median(step_times)
    result = {
        "data_ms": data_ms,
        "step_ms": step_ms,
        "data_share": sum(data_times) / (sum(data_times) + sum(step_times)),
        "images_per_second": cfg.train.batch_size / ((data_ms + step_ms) / 1e3),
    }
    print(f"{cfg.model.name} {cfg.data.size}, batch {cfg.train.batch_size}, "
          f"{torch.get_num_threads()} threads: data {data_ms:.1f} ms + step {step_ms:.1f} ms "
          f"(median of {args.steps}), data {100 * result['data_share']:.0f} % of the time, "
          f"{result['images_per_second']:.0f} images/s; trace: {trace}")  # fmt: skip
    return result


if __name__ == "__main__":
    main()
