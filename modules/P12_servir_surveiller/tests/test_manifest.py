"""Tests of the kata P12.10: checks of Kubernetes manifests.

A correct Deployment and Service (those of the lab) give no problem; each mutation, one
mistake at a time, must give exactly its code.
"""

import copy

import pytest

GOOD = """
apiVersion: apps/v1
kind: Deployment
metadata: {name: api, namespace: trivision}
spec:
  replicas: 3
  selector:
    matchLabels: {app: api, track: stable}
  template:
    metadata:
      labels: {app: api, track: stable, team: vision}
    spec:
      containers:
        - name: api
          image: registry.local:5000/trivision-api:v2
          ports:
            - {name: http, containerPort: 8080}
            - {containerPort: 9100}
          resources:
            requests: {cpu: 500m, memory: 384Mi}
            limits: {memory: 768Mi}
          readinessProbe:
            httpGet: {path: /health/ready, port: http}
          livenessProbe:
            tcpSocket: {port: 8080}
---
apiVersion: v1
kind: Service
metadata: {name: api, namespace: trivision}
spec:
  selector: {app: api}
  ports:
    - {name: http, port: 80, targetPort: http}
    - {name: metrics, port: 9100}
"""


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def docs(kata):
    return kata("manifest").load_manifests(GOOD)


def deployment(kata):
    return copy.deepcopy(docs(kata)[0])


def container(dep):
    return dep["spec"]["template"]["spec"]["containers"][0]


def test_correct_manifests_have_no_problem(kata):
    got = kata("manifest").check_manifests(docs(kata))
    if got != []:
        fail(f"les manifestes du lab, corrects : attendu [], obtenu {got}")


MUTATIONS = {
    "selector-mismatch": lambda d: d["spec"]["selector"]["matchLabels"].update(track="canary"),
    "image-tag": lambda d: container(d).update(image="registry.local:5000/trivision-api"),
    "no-resources": lambda d: container(d)["resources"].pop("limits"),
    "no-readiness": lambda d: container(d).pop("readinessProbe"),
    "probe-port": lambda d: container(d)["livenessProbe"]["tcpSocket"].update(port=8000),
}


@pytest.mark.parametrize("code", list(MUTATIONS))
def test_each_deployment_mistake_has_its_code(kata, code):
    dep = deployment(kata)
    MUTATIONS[code](dep)
    got = kata("manifest").check_deployment(dep)
    if got != [code]:
        fail(f"Deployment avec l'erreur {code!r} seule : attendu [{code!r}], obtenu {got}")


@pytest.mark.parametrize(
    "image, bad",
    [
        ("trivision-api:latest", True),
        ("trivision-api", True),
        ("localhost:5000/api", True),
        ("localhost:5000/api:v3", False),
        ("api@sha256:" + "a" * 64, False),
        ("python:3.13-slim", False),
    ],
)
def test_image_tags(kata, image, bad):
    dep = deployment(kata)
    container(dep)["image"] = image
    got = "image-tag" in kata("manifest").check_deployment(dep)
    if got != bad:
        fail(
            f"image {image!r} : attendu {'le' if bad else 'aucun'} code image-tag, obtenu "
            f"{kata('manifest').check_deployment(dep)}"
        )


def test_several_mistakes_in_the_documented_order(kata):
    dep = deployment(kata)
    for code in ("probe-port", "no-readiness", "selector-mismatch"):
        MUTATIONS[code](dep)
    got = kata("manifest").check_deployment(dep)
    want = ["selector-mismatch", "no-readiness", "probe-port"]
    if got != want:
        fail(
            f"sélecteur faux, sans readinessProbe, et liveness sur un port absent : attendu "
            f"{want} (l'ordre de la docstring, chaque code une fois), obtenu {got}"
        )


def test_missing_fields_do_not_crash(kata):
    got = kata("manifest").check_deployment({"kind": "Deployment", "metadata": {"name": "x"}})
    if "selector-mismatch" not in got:
        fail(
            f"un Deployment presque vide : attendu au moins ['selector-mismatch'] et aucune "
            f"KeyError, obtenu {got}"
        )


def test_service_checks(kata):
    manifest = kata("manifest")
    dep = deployment(kata)
    service = copy.deepcopy(docs(kata)[1])
    cases = []
    s = copy.deepcopy(service)
    s["spec"]["selector"] = {"app": "apii"}
    cases.append((s, ["no-endpoints"], "sélecteur qui ne trouve aucun pod"))
    s = copy.deepcopy(service)
    s["spec"]["selector"] = {}
    cases.append((s, ["no-endpoints"], "sélecteur vide"))
    s = copy.deepcopy(service)
    s["spec"]["ports"][0]["targetPort"] = 8000
    cases.append((s, ["target-port"], "targetPort 8000 que le conteneur n'ouvre pas"))
    s = copy.deepcopy(service)
    s["spec"]["ports"][1] = {"name": "metrics", "port": 9200}
    cases.append((s, ["target-port"], "port 9200 sans targetPort (donc 9200)"))
    cases.append(
        (service, [], "Service correct (targetPort par nom, et port 9100 sans targetPort)")
    )
    for svc, want, what in cases:
        got = manifest.check_service(svc, [dep])
        if got != want:
            fail(f"check_service, {what} : attendu {want}, obtenu {got}")


def test_check_manifests_prefixes_kind_and_name(kata):
    manifest = kata("manifest")
    all_docs = docs(kata)
    MUTATIONS["no-readiness"](all_docs[0])
    all_docs[1]["spec"]["selector"] = {"app": "nope"}
    all_docs.append({"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "trivision"}})
    got = manifest.check_manifests(all_docs)
    want = ["Deployment/api: no-readiness", "Service/api: no-endpoints"]
    if got != want:
        fail(f"check_manifests : attendu {want}, obtenu {got}")
