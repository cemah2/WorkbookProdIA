"""P06 lab, step B: write samples.json, 450 test images and their labels, for the clients.

The load-testing tool (locust) runs in its own environment, without scikit-learn: it reads
the images from this file. These are the test images of P05 (same split, same seed).
"""

import json

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
_, X_test, _, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
samples = {"images": X_test.astype(int).tolist(), "labels": y_test.tolist()}
with open("samples.json", "w") as f:
    json.dump(samples, f)
print(f"samples.json: {len(samples['images'])} images of {len(samples['images'][0])} pixels")
