"""P06 lab, step E: a load test of the API with locust.

Each simulated user sends POST /predict with one image, again and again, with no pause.
Run (headless, 16 users, 30 s, results in results_*.csv):
    locust -f locustfile.py --host http://127.0.0.1:8000 --headless -u 16 -r 16 -t 30s \
        --csv results --only-summary
"""

import json
import random
from pathlib import Path

from locust import HttpUser, constant, task

IMAGES = json.loads((Path(__file__).parent / "samples.json").read_text())["images"]


class DigitUser(HttpUser):
    # No "think time": the next request leaves as soon as the answer arrives.
    wait_time = constant(0)

    @task
    def predict_one(self) -> None:
        self.client.post("/predict", json={"images": [random.choice(IMAGES)]}, name="/predict")
