"""Tests of the kata P12.11: the manifest that does not start (k8s_bug.yaml).

The checks are those that the cluster makes, one by one, in the lab (step G4): the API
server reads the Deployment, the kubelet runs the probes, the kernel enforces the memory
limit. They stay here in plain Python: no cluster is needed to run the tests.
"""

import re

import pytest
import yaml

KATA = "k8s_bug.yaml"
UNITS = {"": 1, "k": 1e3, "M": 1e6, "G": 1e9, "Ki": 2**10, "Mi": 2**20, "Gi": 2**30}


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def to_bytes(quantity) -> float:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([kMG]i?)?", str(quantity))
    if match is None:
        fail(f"quantité de mémoire {quantity!r} : attendu un nombre suivi de Ki, Mi, Gi…")
    return float(match[1]) * UNITS[match[2] or ""]


@pytest.fixture
def manifest(kata_file):
    docs = [d for d in yaml.safe_load_all(kata_file(KATA).read_text(encoding="utf-8")) if d]
    kinds = {d.get("kind"): d for d in docs}
    if set(kinds) != {"Deployment", "Service"}:
        fail(f"{KATA} : attendu un Deployment et un Service, obtenu {sorted(kinds)}")
    dep, svc = kinds["Deployment"], kinds["Service"]
    container = dep["spec"]["template"]["spec"]["containers"][0]
    got = (
        dep["metadata"]["name"],
        svc["metadata"]["name"],
        dep["spec"]["replicas"],
        container["image"],
    )
    want = ("trivision-bug", "trivision-bug", 2, "trivision-api:v1")
    if got != want:
        fail(
            f"noms, nombre de pods et image : attendu {want} (ne change que ce qui empêche "
            f"de démarrer), obtenu {got}"
        )
    return dep, svc, container


def test_the_api_server_accepts_it_and_the_service_finds_the_pods(manifest):
    dep, svc, _ = manifest
    labels = dep["spec"]["template"]["metadata"]["labels"]
    for owner, selector in (
        ("le Deployment", dep["spec"]["selector"]["matchLabels"]),
        ("le Service", svc["spec"]["selector"]),
    ):
        if not selector or any(labels.get(k) != v for k, v in selector.items()):
            fail(
                f"{owner} : attendu un sélecteur qui retrouve les étiquettes des pods {labels}, "
                f"obtenu {selector} (kubectl apply refuse un tel Deployment ; un tel Service "
                f"n'a aucun pod)"
            )


def test_the_pods_can_become_ready(manifest):
    _, _, container = manifest
    ports = {p["containerPort"] for p in container["ports"]} | {
        p["name"] for p in container["ports"] if "name" in p
    }
    for probe in ("readinessProbe", "livenessProbe"):
        port = container[probe]["httpGet"]["port"]
        if port not in ports:
            fail(
                f"{probe} : attendu un port déclaré par le conteneur (sa liste ports:), obtenu "
                f"{port!r} : la sonde échouerait, le pod ne serait jamais Ready"
            )


def test_the_pods_are_not_killed_at_start(manifest):
    _, _, container = manifest
    resources = container["resources"]
    limit = to_bytes(resources["limits"]["memory"])
    request = to_bytes(resources["requests"]["memory"])
    if limit < 256 * 2**20:
        fail(
            f"limite de mémoire : attendu de quoi charger Python, ONNX Runtime et le modèle, "
            f"avec une marge (voir l'en-tête et ta mesure du lab, étape D), obtenu "
            f"{resources['limits']['memory']} : le noyau tuerait le conteneur (OOMKilled) au "
            f"démarrage"
        )
    if request > limit:
        fail(
            f"mémoire demandée ({resources['requests']['memory']}) : attendu au plus la limite "
            f"({resources['limits']['memory']})"
        )
