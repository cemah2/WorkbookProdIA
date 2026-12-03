# Model card: TriVision material classifier, run `r18p-128-nofreeze`

Written for the team that will serve this model (project PJ3), after Mitchell et al., "Model Cards for Model Reporting" (2019).

## Model details

- **Architecture**: ResNet-18 (torchvision), last layer replaced by a 6-class linear head: 11,179,590 parameters.
- **Starting weights**: ImageNet, `ResNet18_Weights.IMAGENET1K_V1` (`resnet18-f37072fd.pth`, SHA-256 `f37072fd…07ec`).
- **Training**: `conf/train.yaml` with the override `model.freeze_epochs=0`: AdamW (lr 1e-3 for the head, 1e-4 for the backbone, weight decay 0.05), one epoch of linear warmup then cosine decay, label smoothing 0.1, batch 32, 8 epochs, random flip and shift, seed 0. Weights of the epoch with the best validation accuracy (epoch 8).
- **Machine**: one process with 2 threads on a 2-vCPU VM (`Intel(R) Xeon(R) Processor @ 2.30GHz`), Python 3.13.18, PyTorch 2.11.0+cpu, torchvision 0.26.0+cpu; 225 s of training.
- **Traceability**: MLflow experiment `pj2-trivision`, run `r18p-128-nofreeze`; cache SHA-256 `c3ab8bc8…a41d` (`cache_128x96.pt`), split SHA-256 `f0990d05…a9ca`. The reference run was made before the commit of its code (`git_dirty` `true`).
- **File**: `best.pt`, a dictionary of tensors and plain values: the model's `state_dict` (key `model`), its epoch and the run's configuration. Load it with `load_checkpoint` (`torch.load(..., weights_only=True)`: no code can run from the file), build the architecture without downloading anything (`build_model("resnet18", 6)`: the same network as `resnet18_pretrained`), then `load_state_dict(state["model"])`, as `trivision.evaluate.load_best` does.
- **Input**: an RGB image resized to 128 × 96 (width × height), values in [0, 1] (uint8 / 255), then normalized per channel with the ImageNet mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225). Output: 6 logits in the order `cardboard, glass, metal, paper, plastic, trash`.

## Intended use

Sorting recyclable waste: **one photo of one object** on a light, uniform background, taken from above, in a recycling center, to suggest its bin. A wrong bin costs a sorting error, not a safety risk; low-confidence predictions should still go to a human check.

Not intended for: photos with several objects, dirty or overlapping objects, other backgrounds or lighting than those of TrashNet, materials outside the six classes (they will be forced into one of them), any decision without human control, any commercial product without checking the license of the ImageNet weights.

## Data

TrashNet (G. Thung and M. Yang, 2016; MIT license), resized version at a pinned revision, checked by SHA-256: 2,521 photos (six duplicate files excluded), six classes, split 1,765 / 378 / 378 by a fixed stratified split (seed 2026). `trash` is rare: 95 training images, 21 validation, 21 test. Images decoded once to 128 × 96; augmentation: random horizontal flip (half of the images), random shift of up to 8 pixels with repeated edges.

## Metrics

On the **test set** (378 images, evaluated once, after the choice of the model):

| | value |
|---|---|
| accuracy | **0.884** (334/378), Wilson 95 % interval 0.847 to 0.912 |
| loss (cross-entropy with label smoothing 0.1) | 0.396 |

| class | precision | recall [Wilson 95 %] | F1 | support |
|---|---|---|---|---|
| cardboard | 0.947 | 0.900 [0.80, 0.95] | 0.923 | 60 |
| glass | 0.865 | 0.853 [0.76, 0.92] | 0.859 | 75 |
| metal | 0.875 | 0.803 [0.69, 0.88] | 0.838 | 61 |
| paper | 0.905 | 0.966 [0.91, 0.99] | 0.935 | 89 |
| plastic | 0.823 | 0.903 [0.81, 0.95] | 0.861 | 72 |
| trash | 0.941 | 0.762 [0.55, 0.89] | 0.842 | 21 |

On the **validation set**, which chose this model among five runs: 0.892 (337/378), Wilson 95 % interval 0.856 to 0.919. The rule (highest best validation accuracy, ties to the shorter training) was written before the test evaluation.

## Where it fails

- Transparent and reflective materials: glass, plastic and metal are confused with one another (26 of the 44 test errors), e.g. clear jars predicted as plastic, crumpled aluminium trays as plastic.
- Thin printed boxes (milk, yogurt cartons): cardboard predicted as paper (5 errors).
- `trash` (metallic wrappers, chip bags) predicted as metal or paper: recall 0.76, with an interval from 0.55 to 0.89 on 21 images. Nothing finer than "trash recall is somewhere between poor and good" can be concluded from this test set.

## Limitations and recommendations

Before production (PJ3):
- measure the accuracy on **real photos of the belt** (other background, lighting, dirt, motion blur); expect a drop, of unknown size;
- measure the **latency** on the belt's PC (CPU) after export, with the same preprocessing (resize to 128 × 96, ImageNet normalization): a different resize or normalization silently degrades the predictions;
- **monitor** the distribution of predicted classes: a drift (e.g. far more `trash`) signals new kinds of objects or a camera problem;
- send low-confidence predictions to a human, and collect them: they are the next training data, especially for `trash`;
- train at a higher resolution (224 × 168, on GPU) and with several seeds before claiming per-class differences;
- check the license of the ImageNet weights for commercial use.
