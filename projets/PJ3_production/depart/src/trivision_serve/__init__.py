"""TriVision in production: an optimized ONNX model under a CPU latency budget, served by an
API, deployed on k3s and watched by Prometheus (WorkbookProdIA, project PJ3)."""

import os

# ONNX Runtime 1.29 and later embed a usage-telemetry client on Linux too; a production
# service has no reason to keep it. Off before any module of the package imports ONNX Runtime
# (the variable must be set before ONNX Runtime starts).
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
SHAPE = (3, 96, 128)  # one camera image: uint8, channels first, 96 rows of 128 pixels
