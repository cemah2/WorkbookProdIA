"""Your deployment files, checked before the cluster sees them (J5 and J6).

They fail on the kit's TODO and pass once deploy/k8s/trivision.yaml (J5), deploy/k8s/canary.yaml
and monitoring/alerts.yml (J6) agree with conf/budget.yaml. The cluster checks the rest
(kubectl apply --dry-run=server), and promtool the rules (the CI job `rules`).
"""

import re
from pathlib import Path

import pytest
import yaml

from trivision_serve.config import load_budget, load_objectives

ROOT = Path(__file__).resolve().parent.parent
IMAGE = re.compile(r"ghcr\.io/[a-z0-9]([a-z0-9-]*[a-z0-9])?/trivision-serve:v[1-9][0-9]*")


def documents(name: str) -> dict:
    """{kind: document} of a manifest of deploy/k8s/."""
    docs = list(yaml.safe_load_all((ROOT / "deploy" / "k8s" / name).read_text()))
    return {doc["kind"]: doc for doc in docs if doc}


def env_of(container: dict) -> dict:
    return {item["name"]: item for item in container.get("env", [])}


def check_pod_template(deployment: dict, track: str) -> dict:
    """The checks shared by the stable and canary Deployments; returns the container."""
    spec = deployment["spec"]
    template = spec["template"]
    labels = template["metadata"]["labels"]
    assert spec["selector"]["matchLabels"] == {"app": "trivision-api", "track": track}
    assert labels == {"app": "trivision-api", "track": track}
    annotations = template["metadata"].get("annotations") or {}
    assert annotations.get("prometheus.io/scrape") == "true", (
        'the pods need the annotation prometheus.io/scrape: "true" (a string), or the '
        "cluster's Prometheus never scrapes them"
    )
    (container,) = template["spec"]["containers"]
    assert IMAGE.fullmatch(container["image"]), (
        f"expected an image ghcr.io/<login in lowercase>/trivision-serve:vN, got "
        f"{container['image']!r}"
    )
    assert container.get("imagePullPolicy") == "IfNotPresent"
    assert {"name": "http", "containerPort": 8080} in container["ports"]
    env = env_of(container)
    threads = str(load_budget(ROOT / "conf" / "budget.yaml").threads)
    assert env.get("TRIVISION_THREADS", {}).get("value") == threads, (
        f"TRIVISION_THREADS must be the threads of conf/budget.yaml, the string {threads!r}"
    )
    limit = env.get("TRIVISION_MAX_IN_FLIGHT", {}).get("value", "")
    assert limit.isdigit() and int(limit) >= 1, "TRIVISION_MAX_IN_FLIGHT: your limit (J3)"
    pod = env.get("POD_NAME", {}).get("valueFrom", {}).get("fieldRef", {})
    assert pod.get("fieldPath") == "metadata.name", "POD_NAME from the downward API"
    resources = container.get("resources") or {}
    requests, limits = resources.get("requests") or {}, resources.get("limits") or {}
    assert "cpu" in requests and "memory" in requests, "requests: cpu and memory"
    assert "memory" in limits, "limits: memory"
    assert container["readinessProbe"]["httpGet"]["path"] == "/health/ready"
    assert container["livenessProbe"]["httpGet"]["path"] == "/health/live"
    return container


def test_the_stable_deployment():
    docs = documents("trivision.yaml")
    assert set(docs) == {"Namespace", "Deployment", "Service"}
    deployment = docs["Deployment"]
    assert deployment["metadata"]["namespace"] == "trivision"
    assert deployment["spec"]["replicas"] >= 2
    assert deployment["spec"]["strategy"]["rollingUpdate"]["maxUnavailable"] == 0
    check_pod_template(deployment, "stable")


def test_the_service_reaches_stable_and_canary():
    service = documents("trivision.yaml")["Service"]
    assert service["spec"]["selector"] == {"app": "trivision-api"}
    assert service["spec"]["ports"][0]["nodePort"] == 30080
    assert service["spec"]["ports"][0]["targetPort"] == "http"


def test_the_canary_differs_by_its_version_only():
    stable = check_pod_template(documents("trivision.yaml")["Deployment"], "stable")
    canary_deployment = documents("canary.yaml")["Deployment"]
    assert canary_deployment["spec"]["replicas"] == 1
    canary = check_pod_template(canary_deployment, "canary")
    assert canary["image"].split(":")[0] == stable["image"].split(":")[0], "same image name"
    for key in ("env", "resources", "readinessProbe", "livenessProbe"):
        assert canary.get(key) == stable.get(key), f"the canary must have the same {key}"


def test_the_prometheus_of_the_cluster_reads_pods_only():
    docs = documents("prometheus.yaml")
    (rule,) = docs["Role"]["rules"]
    assert rule["resources"] == ["pods"] and rule["verbs"] == ["get", "list", "watch"]
    assert docs["Service"]["spec"]["ports"][0]["nodePort"] == 30090


def recording_rules() -> dict:
    groups = yaml.safe_load((ROOT / "monitoring" / "alerts.yml").read_text())["groups"]
    return {rule["record"]: rule["expr"] for group in groups for rule in group["rules"]
            if "record" in rule}  # fmt: skip


def test_the_objectives_of_the_rules_are_the_budget():
    objectives = load_objectives(ROOT / "conf" / "budget.yaml")
    rules = recording_rules()
    for name, value in (("availability", objectives.availability),
                        ("latency", objectives.latency_target)):  # fmt: skip
        expr = rules.get(f"trivision:{name}_objective", "").strip()
        assert expr == f"vector({value:g})", (
            f"trivision:{name}_objective must be vector({value:g}), from conf/budget.yaml; "
            f"got {expr!r}"
        )


@pytest.mark.parametrize("window", ["5m", "1h"])
def test_the_slow_ratio_uses_the_latency_of_the_budget(window):
    latency_s = load_objectives(ROOT / "conf" / "budget.yaml").latency_ms / 1000
    name = f"trivision:predict_slow_ratio:rate{window}"
    expr = recording_rules().get(name, "")
    assert expr, f"missing recording rule {name}"
    assert f'le="{latency_s:g}"' in expr and f"[{window}]" in expr, (
        f'{name} must read the bucket le="{latency_s:g}" (latency_ms of conf/budget.yaml) '
        f"over [{window}]"
    )


@pytest.mark.parametrize("window", ["5m", "30m", "1h", "6h"])
def test_the_error_ratio_of_every_window(window):
    rules = recording_rules()
    name = f"trivision:predict_error_ratio:rate{window}"
    assert name in rules, f"missing recording rule {name}"
    assert f"[{window}]" in rules[name], f"{name} must use the window [{window}]"
