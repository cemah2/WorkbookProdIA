"""Tests of the kata P12.12: the alerts that never fire (alerts_bug.yml).

Oracle: promtool, the checker shipped with Prometheus, run in the Prometheus image (the
same version as the lab). ``promtool check rules`` reads the file; ``promtool test rules``
replays the scenarios of ``alerts_test.yml`` (an incident, a quiet hour, a short burst)
and compares the alerts that fire with the expected ones.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

KATA = "alerts_bug.yml"
IMAGE = "quay.io/prometheus/prometheus:v3.13.5"
SCENARIOS = Path(__file__).resolve().parent / "alerts_test.yml"


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def promtool(folder: Path, *args: str) -> subprocess.CompletedProcess:
    command = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{folder}:/work:ro",
        "-w",
        "/work",
        "--entrypoint",
        "promtool",
        IMAGE,
        *args,
    ]
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    except subprocess.TimeoutExpired:
        fail(
            "promtool : attendu une réponse en moins de 3 minutes, obtenu un délai dépassé "
            f"(premier téléchargement de {IMAGE} ?)"
        )


@pytest.fixture
def folder(kata_file, tmp_path):
    shutil.copy(kata_file(KATA), tmp_path / "alerts.yml")
    shutil.copy(SCENARIOS, tmp_path / "alerts_test.yml")
    tmp_path.chmod(0o755)
    return tmp_path


@pytest.mark.docker
@pytest.mark.network
def test_the_alerts_fire_when_they_should(folder):
    check = promtool(folder, "check", "rules", "alerts.yml")
    if check.returncode != 0 or "SUCCESS: 3 rules found" not in check.stdout:
        fail(
            f"promtool check rules : attendu « SUCCESS: 3 rules found », obtenu "
            f"{(check.stdout + check.stderr).strip()[-400:]}"
        )
    proc = promtool(folder, "test", "rules", "alerts_test.yml")
    if proc.returncode != 0:
        report = (proc.stdout + proc.stderr).strip()
        missing = sorted(
            set(
                line.split("alertname: ")[1].split(",")[0]
                for line in report.splitlines()
                if "alertname: " in line
            )
        )
        fail(
            f"promtool test rules : attendu SUCCESS, obtenu un échec pour {missing or '?'} ; "
            f"la fin du rapport : {report[-600:]}"
        )
