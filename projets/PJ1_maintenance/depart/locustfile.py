"""Load test of /predict (P06 §5): users that send one reading after the other, no pause.

Run: locust -f locustfile.py --headless -u 16 -r 4 -t 30s --host http://127.0.0.1:8010
"""

from locust import HttpUser, constant, task

READING = {
    "type": "L",
    "air_temperature_k": 302.0,
    "process_temperature_k": 310.5,
    "rotational_speed_rpm": 1400,
    "torque_nm": 60.0,
    "tool_wear_min": 220,
}


class Operator(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self) -> None:
        self.client.post("/predict", json={"readings": [READING]})
