# trivision-train

Training the material classifier of TriVision, a small recycling company: one photo of an object on the conveyor belt in, one of six materials out. A professional training pipeline in PyTorch: configuration files, exact resume, distributed training (DDP), profiling, experiment tracking in MLflow, an honest validation/test protocol.

**Result**: ResNet-18 pretrained on ImageNet, fine-tuned for 8 epochs at 128 × 96 on 2 CPU cores in under 4 minutes: **test accuracy 0.884** (334/378, Wilson 95 % interval 0.847 to 0.912), evaluated once.

> This is the reference solution of project PJ2 of [WorkbookProdIA](https://github.com/cemah2/WorkbookProdIA). Every number below is a real measurement on the generation machine: a VM with **2 vCPU** (`Intel(R) Xeon(R) Processor @ 2.30GHz`), Python 3.13, PyTorch 2.11.0 (CPU). Two parts of the project could not run there and are left to the learner: the 12-vCPU homelab VM `dev` and the two T4 GPUs of Kaggle (section [Not measured here](#not-measured-here)).

## The problem

A camera photographs each object on the belt; a robot arm then pushes it into the bin of its material: cardboard, glass, metal, paper, plastic, or trash (everything else). The team asked for:
- a validation accuracy of at least 0.85, and an honest estimate on unseen images (the test set, looked at once);
- a training run anyone can repeat identically, interrupt and resume without losing work, and follow in MLflow;
- what a training run costs, and what more processes or GPUs buy;
- a report: what works, what does not, and why.

The chosen model goes to production in the next project (PJ3: export, CPU serving on the belt's PC).

## The data

**TrashNet** (G. Thung and M. Yang, Stanford, 2016; MIT license), resized version (512 × 384), downloaded from the authors' Hugging Face page at a pinned revision (`94cd17eb…`) and checked by its SHA-256 (`c060e8ab…`). The archive holds 2,527 photos; three photos appear twice under two labels (e.g. `glass115` = `metal91`), so the six files are excluded: **2,521 images**. A fixed stratified split (`src/trivision/trivision_split.csv`, seed 2026) gives:

| part | cardboard | glass | metal | paper | plastic | trash | total |
|---|---|---|---|---|---|---|---|
| train | 283 | 348 | 287 | 416 | 336 | 95 | 1,765 |
| validation | 60 | 75 | 61 | 89 | 72 | 21 | 378 |
| test | 60 | 75 | 61 | 89 | 72 | 21 | 378 |

`trash` is rare (5.4 % of the images): its scores rest on 21 validation and 21 test images. The images are decoded once into a uint8 cache (`cache_128x96.pt`, shape `(2521, 3, 96, 128)`, 93 MB) and normalized on the fly.

![One training image per class (top row), then three augmented versions of each](figures/look.png)

The augmentation (`augment.py`) flips half of the images left-right and shifts each one by up to 8 pixels (edges repeated). It simulates an object placed anywhere on the belt, either way round; it does not simulate other lighting, other backgrounds, or several objects in one photo.

## How it is trained

```mermaid
flowchart LR
    C[(uint8 cache<br>SHA-256 in run.json)] --> S[DistributedSampler<br>set_epoch]
    S --> A[augment_batch<br>generator from seed, epoch, rank]
    A --> N[normalize<br>ImageNet mean/std]
    N --> M[ResNet-18<br>DDP over N processes]
    M --> K[last.pt: atomic, rank 0<br>best.pt: best validation]
    K --> R[runs/name/<br>config.yaml, run.json,<br>history.csv, summary.json]
    R --> F[trivision.tracking] --> ML[(MLflow<br>pj2-trivision)]
```

- **Configuration**: every hyperparameter is in `conf/train.yaml` or a command-line override (`train.epochs=15`), typed and checked (an unknown key or a wrong type stops the run). Each run saves its resolved configuration.
- **Exact resume**: all the randomness of training derives from `(seed, epoch, rank)`: the sampler's order (`set_epoch`) and a generator for the augmentation, recreated at each epoch. A run stopped at an epoch boundary and resumed ends bit-identical to a straight run, with no random state to save ([proof below](#exact-resume)).
- **Learning rate**: AdamW, linear warmup for one epoch, then cosine decay to 5 % of the peak; the peak follows the global batch (`scale_lr: sqrt`).
- **Transfer learning**: ImageNet weights (`IMAGENET1K_V1`, checked by SHA-256), new 6-class head, backbone learning rate × 0.1, ImageNet normalization; optionally a first epoch with the backbone frozen (`model.freeze_epochs`). DDP is built with every parameter trainable, then the backbone is frozen: parameters frozen before DDP is built would never be synchronized after unfreezing.
- **Deferred tracking**: a run writes its folder; `trivision.tracking` then sends it to MLflow (parameters, one value per epoch, tags: commit, dirty tree, cache hash, versions, device, ranks; `best.pt` and history as artifacts). A Kaggle run, which cannot reach the homelab, is downloaded and logged the same way.
- **Protocol**: models are compared on the validation set with Wilson intervals; the rule choosing the final model was written before the test was evaluated; `evaluate --split test` refuses a second evaluation without `--force`.

## Results

All runs: 128 × 96, batch 32, seed 0, 2 vCPU (`python -m trivision.compare runs/...`):

| run | model | size | device | ranks | global batch | epochs | best val accuracy [Wilson 95 %] | images/s | training time |
|---|---|---|---|---|---|---|---|---|---|
| r18p-128 | resnet18_pretrained | 128x96 | cpu: Intel(R) Xeon(R) Processor @ 2.30GHz | 1 | 32 | 8 | 0.878 [0.84, 0.91] | 65.9 | 200 s |
| trinet-128 | trinet | 128x96 | cpu: Intel(R) Xeon(R) Processor @ 2.30GHz | 1 | 32 | 15 | 0.735 [0.69, 0.78] | 206.2 | 128 s |
| r18-128 | resnet18 | 128x96 | cpu: Intel(R) Xeon(R) Processor @ 2.30GHz | 1 | 32 | 15 | 0.762 [0.72, 0.80] | 65.6 | 402 s |
| r18p-128-ddp2 | resnet18_pretrained | 128x96 | cpu: Intel(R) Xeon(R) Processor @ 2.30GHz | 2 | 64 | 8 | 0.860 [0.82, 0.89] | 63.9 | 204 s |
| r18p-128-nofreeze | resnet18_pretrained | 128x96 | cpu: Intel(R) Xeon(R) Processor @ 2.30GHz | 1 | 32 | 8 | 0.892 [0.86, 0.92] | 63.4 | 225 s |

![Validation accuracy and training loss per epoch](figures/curves.png)

- **Pretraining is what matters.** The small CNN (`trinet`, 220,254 parameters, lr 3e-3) and ResNet-18 from random weights (11.2 M parameters) stay below 0.77 after 15 epochs, with jagged validation curves; the same ResNet-18 starting from ImageNet passes 0.83 after its second epoch. Their intervals do not overlap: the gap (about 12 points) is far beyond the noise of 378 images. With 1,765 training images, a network learns better features from ImageNet than from scratch.
- **Ablation: freezing the backbone for the first epoch** (`r18p-128`, `freeze_epochs: 1`) against no freezing (`r18p-128-nofreeze`, `model.freeze_epochs=0`), nothing else changed. Prediction before the run: freezing protects the pretrained weights from the random head's first gradients, so it should help a little. Measured: 0.878 [0.84, 0.91] with freezing, 0.892 [0.86, 0.92] without. The intervals overlap widely: **this experiment does not separate the two recipes**, and does not confirm the prediction. A plausible reason: the backbone's learning rate is already 10 times smaller (1e-4) and warmed up, so the head's first gradients barely move it. Freezing still makes the first epoch three times faster (209 images/s instead of 59: no backward pass through the backbone).

**Rule for the final model, written before the test evaluation**: the run with the highest best validation accuracy among the compared runs; a tie goes to the shorter training. → **`r18p-128-nofreeze`** (0.892). The difference with `r18p-128` is not significant, but both are the same architecture: production cost is identical, and the rule was fixed in advance.

## Test set: what the final model gets right and wrong

`python -m trivision.evaluate runs/r18p-128-nofreeze --split test`, run once (a second call is refused):

```text
Accuracy on test: 334/378 = 0.884 (Wilson 95 %: 0.847 to 0.912)

| class | precision | recall [Wilson 95 %] | F1 | support |
|---|---|---|---|---|
| cardboard | 0.947 | 0.900 [0.80, 0.95] | 0.923 | 60 |
| glass | 0.865 | 0.853 [0.76, 0.92] | 0.859 | 75 |
| metal | 0.875 | 0.803 [0.69, 0.88] | 0.838 | 61 |
| paper | 0.905 | 0.966 [0.91, 0.99] | 0.935 | 89 |
| plastic | 0.823 | 0.903 [0.81, 0.95] | 0.861 | 72 |
| trash | 0.941 | 0.762 [0.55, 0.89] | 0.842 | 21 |
```

The test accuracy (0.884) is close to the validation accuracy that chose the model (0.892): little selection optimism, as expected when choosing among only five runs.

![Confusion matrix on the test set (rows: true class)](figures/confusion.png)

![Up to four test errors per true class: true -> predicted](figures/errors.png)

What the errors have in common:
- **Transparent and reflective objects** (glass ↔ plastic ↔ metal: 26 of the 44 errors). Clear bottles and jars are told apart by thickness and reflections that 128 × 96 pixels barely keep; crumpled aluminium trays look like plastic packaging. More resolution (224 × 168 on GPU) is the first thing to try.
- **Thin printed boxes** (cardboard → paper: 5 errors). Milk and yogurt cartons are folding boxboard: printed, thin, closer to paper than to the brown corrugated cardboard of most training images. The label itself is debatable; a recycling center would say which bin they go to.
- **Trash** has the lowest recall (16/21) and the widest interval (0.55 to 0.89): metallic chip bags and wrappers go to metal or paper. With 95 training images, the class is under-represented; more examples, or a class weight, would be the next experiment, measured on more than 21 test images.
- One `paper -> glass` error shows a dark, shiny object that looks more like a lid than paper: the dataset has some label noise, which also caps any accuracy.

## Speed

**Profile** of a fine-tuning step of ResNet-18 (`python -m trivision.profile`: 5 warm-up steps, then 20 measured steps, the whole network learning):

```text
                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg    # of Calls
                             aten::convolution_backward        50.89%        4.705s        51.86%        4.794s      11.986ms           400
                               aten::mkldnn_convolution        22.32%        2.063s        22.40%        2.070s       5.176ms           400
                                aten::native_batch_norm         4.65%     429.807ms         4.70%     434.200ms       1.085ms           400
                          aten::max_pool2d_with_indices         4.01%     370.591ms         4.01%     370.591ms      18.530ms            20
                       aten::native_batch_norm_backward         3.91%     361.734ms         3.96%     366.317ms     915.791us           400
resnet18_pretrained 128x96, batch 32, 2 threads: data 3.6 ms + step 451.9 ms (median of 20), data 1 % of the time, 70 images/s
```

The data takes 1 % of the time: the images are already decoded, and the augmentation works on whole uint8 batches. The 20 convolutions take three quarters of the time, backward twice as long as forward (gradients for both weights and inputs). The step is compute-bound: speed must come from fewer operations (smaller images, frozen layers) or more cores, not from the data pipeline.

**Tuning**, one change at a time, two measurements each (images/s of the profile):

| setting | measure 1 | measure 2 | kept? |
|---|---|---|---|
| default | 70 | 70 | — |
| `train.channels_last=true` | 68 | 69 | no: no gain on this CPU |
| `train.num_workers=2` | 66 | 68 | no: the data is 1 % of the time, and workers compete with the 2 compute threads |

**DDP on the same machine**: one process with 2 threads (`r18p-128`, 65.9 images/s) against 2 processes of 1 thread (`r18p-128-ddp2`, 63.9 images/s): speedup $S = 63.9 / 65.9 = 0.97$, efficiency $E = S / 2 = 48 \%$. Both use the same two cores: one process with two threads is already parallel, and DDP adds an all-reduce of 11.2 M gradients (45 MB) per step over gloo. DDP pays off with more cores than one process can use well, or more machines. The global batch doubles (64): the learning rate was raised by $\sqrt 2$ (1.41e-3) and the run makes half as many steps (27 per epoch instead of 55); its accuracy, 0.860 [0.82, 0.89], is within the noise of the single-process run.

### Not measured here

The generation machine has neither the 12 vCPU of the homelab VM `dev` nor a GPU. With the same commands (section [Reproduce](#reproduce)), the learner measures:
- `r18p-128` with 12 threads against `torchrun --nproc-per-node 2` with 6 threads each, on `dev` (and optionally on two VMs `worker-1` and `worker-2`);
- `kaggle-1gpu` and `kaggle-2gpu` on Kaggle's "GPU T4 x2": 224 × 168, `train.amp=true` (float16 autocast and `GradScaler`: the T4 has no native bfloat16, and FlashAttention 2 does not run on it), `train.num_workers=2`, 12 epochs; speedup and efficiency at 2 GPUs over NCCL.

## Reproduce

From a fresh clone, on Linux x86-64 with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked                                        # Python 3.13, PyTorch CPU, MLflow, tools
uv run pytest                                           # 61 tests, synthetic data, no network
uv run python -m trivision.data download --root data    # 43 MB, SHA-256 checked
uv run python -m trivision.data cache --root data --size 128x96
T="uv run python -m trivision.train data.root=data"
$T run.name=r18p-128                                    # conf/train.yaml: pretrained, 8 epochs
$T model.name=trinet train.lr=3e-3 train.epochs=15 run.name=trinet-128
$T model.name=resnet18 train.epochs=15 run.name=r18-128
$T model.freeze_epochs=0 run.name=r18p-128-nofreeze
uv run torchrun --standalone --nproc-per-node 2 -m trivision.train data.root=data run.name=r18p-128-ddp2
uv run python -m trivision.compare runs/r18p-128 runs/trinet-128 runs/r18-128 runs/r18p-128-ddp2 runs/r18p-128-nofreeze --plot figures/curves.png
uv run python -m trivision.evaluate runs/r18p-128-nofreeze                 # validation
uv run python -m trivision.evaluate runs/r18p-128-nofreeze --split test    # once
export MLFLOW_TRACKING_URI=http://localhost:5000        # your MLflow server
uv run python -m trivision.tracking runs/r18p-128-nofreeze
uv run python -m trivision.tracking runs/r18p-128-nofreeze --eval test
```

On Kaggle (Python 3.12 and its own PyTorch, nothing to install): `PYTHONPATH=src` in front of each command, `data.root=/kaggle/working/data data.size=224x168 train.amp=true train.num_workers=2 train.epochs=12`, and `torchrun --standalone --nproc-per-node 2` for the second run. Download the run folders without `last.pt` (`zip -r runs.zip runs -x "*/last.pt"`), unzip them into `runs/`, then log them with `trivision.tracking`.

Same configuration, same machine, same number of threads: same metrics. Changing the number of threads changes the order of floating-point additions, hence the last digits.

### Exact resume

```bash
$T --stop-after 3 run.name=r18p-128-cut      # stops after epoch 3, as after a crash
uv run python -m trivision.train --resume runs/r18p-128-cut
```

Comparing the `last.pt` of this run with the straight run `r18p-128` (2 vCPU): `122 tensors, identical: True`. The validation accuracies of epochs 4 to 8 are the same to the last digit (0.870, 0.876, 0.878, 0.860, 0.876).

### In MLflow

Every run above is in the experiment `pj2-trivision` (23 parameters, 8 metrics per epoch, tags, `best.pt`, `config.yaml`, `history.csv`, `run.json`, `summary.json`; `eval_test/` for the final run). For the reference, logged into a local server (SQLite store), the experiment sorted by `best_val_accuracy`:

```text
r18p-128-nofreeze 0.892 test 0.884
r18p-128-cut      0.878
r18p-128          0.878
r18p-128-ddp2     0.860
r18-128           0.762
trinet-128        0.735
```

These reference runs were made inside the workbook's repository before its commit, so their tag `git_dirty` is `true`; in a learner's repository, every compared run must come from committed code (`git_dirty` `false`).

## Limitations

- **A small test set.** 378 images give an interval of about ±3 points on the accuracy, and ±17 points on the recall of `trash` (21 images). Two models closer than that cannot be told apart; a per-class promise needs more data.
- **Photos far from the belt.** TrashNet shows one clean object on a white background, under the same light. On the belt (dirty, overlapping, moving objects, other lighting), accuracy will be lower by an unknown amount: PJ3 must measure it on real belt photos before trusting the model.
- **Low resolution.** 128 × 96 keeps training on a CPU, but loses the reflections and thickness that separate glass from plastic, the main source of errors.
- **One seed.** Every comparison rests on one run per recipe; the run-to-run spread from the seed is not measured, so differences smaller than the Wilson intervals mean nothing.
- **Pretrained weights license.** The ImageNet weights may carry the terms of ImageNet (non-commercial research): fine for this portfolio, to be checked with a lawyer before selling the model.
- **Not measured here**: the 12-vCPU homelab and the two T4 GPUs (section above): the speed claims of this report hold for 2 vCPU only.

## Licenses

- Code: MIT (choose yours).
- Data: TrashNet, MIT license, Copyright (c) 2017 Gary Thung. Neither the images nor the cache are in this repository.
- Pretrained weights: ResNet-18 `IMAGENET1K_V1` from torchvision (code under BSD-3-Clause). torchvision's documentation warns that pretrained weights may have their own terms, coming from the data they were trained on; ImageNet allows non-commercial research only. The weights are downloaded at run time, never committed.
