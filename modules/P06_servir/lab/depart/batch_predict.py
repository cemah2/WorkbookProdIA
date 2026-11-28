"""P06 lab, step E: offline batch inference, without any API, for comparison.

Score the 450 test images of samples.json in one call of model.predict, with the same
loader as the API, and write the predictions to a Parquet file (P04).
    python batch_predict.py
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from model_loader import local_loader

model, version = local_loader(Path("model"))()
samples = json.loads(Path("samples.json").read_text())
X = np.asarray(samples["images"], dtype=np.float64)
start = time.perf_counter()
predictions = model.predict(X)  # the whole batch, one call
elapsed = time.perf_counter() - start
# The version of the model goes with each prediction: which model said what (P06 §6).
pd.DataFrame(
    {"label": samples["labels"], "prediction": predictions, "model_version": version}
).to_parquet("predictions.parquet", index=False)
accuracy = float(np.mean(predictions == np.asarray(samples["labels"])))
print(
    f"{len(X)} images scored by {version} in {elapsed * 1000:.1f} ms "
    f"= {len(X) / elapsed:.0f} images/s; accuracy {accuracy:.4f}"
)
print("predictions.parquet written: label, prediction, model_version")
