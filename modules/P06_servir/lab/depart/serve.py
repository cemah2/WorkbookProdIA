"""P06 lab: the digits API of TriVision, assembled from your katas P06.10 and P06.7.

Run on the VM dev (from this folder):
    uvicorn serve:app --host 127.0.0.1 --port 8000
In the image of step D, the katas are copied next to this file.
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KATAS = HERE.parent / "katas"
if KATAS.is_dir():  # on the VM dev: mon_travail/P06_servir/katas
    sys.path.insert(0, str(KATAS))

# isort: off
from model_loader import local_loader  # noqa: E402 (the lab's loader)
from predict_api import router  # noqa: E402 (your kata P06.7)
from startup import create_app  # noqa: E402 (your kata P06.10)
# isort: on

app = create_app(local_loader(Path(os.environ.get("MODEL_DIR", HERE / "model"))))
app.include_router(router)
