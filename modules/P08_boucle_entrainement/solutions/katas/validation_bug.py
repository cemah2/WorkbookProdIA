"""P08 · The validation that changes from one call to the next (P08.13, debugging).

``evaluate`` measures a model on a validation loader. Called twice in a row on the same
model, it gives two different accuracies, and the model is not quite the same after the
call. Find and fix the bug in YOUR copy
(mon_travail/P08_boucle_entrainement/katas/validation_bug.py), then run:

    python -m pytest modules/P08_boucle_entrainement/tests/test_validation_bug.py -q
"""

import torch
import torch.nn.functional as F
from torch import nn


def evaluate(model: nn.Module, loader) -> tuple[float, float]:
    """Mean cross-entropy and accuracy of ``model`` over all the examples of ``loader``.

    ``loader`` yields ``(inputs, labels)``; ``model(inputs)`` returns logits ``(N, C)``.
    Means are over examples (the last batch can be smaller). The measure must not change
    the model (parameters, buffers) and must give the same result every time; afterwards,
    the model is back in the mode it was in before the call (train or eval).
    """
    was_training = model.training
    model.eval()  # dropout off; batch norm uses (and no longer updates) its running statistics
    total_loss, correct, count = 0.0, 0, 0
    try:
        with torch.inference_mode():
            for inputs, labels in loader:
                logits = model(inputs)
                total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
                correct += (logits.argmax(dim=1) == labels).sum().item()
                count += len(labels)
    finally:
        model.train(was_training)  # back to the caller's mode, even after an exception
    return total_loss / count, correct / count
