"""P12 · Check Kubernetes manifests before applying them (P12.10).

``kubectl apply`` accepts many manifests that will never serve a request: a probe on the
wrong port, a Service that selects no pod, an image ``:latest`` that changes behind your
back. This kata finds those mistakes in the YAML itself, before the cluster does. In the
lab, ``check_k8s.py`` runs YOUR checks before you apply a manifest, and the deployment
script (``deploy.sh``) runs them before every delivery.

Run the tests:
    python -m pytest modules/P12_servir_surveiller/tests/test_manifest.py -q
"""

from typing import Any

import yaml


def load_manifests(text: str) -> list[dict[str, Any]]:
    """Provided: the documents of a multi-document YAML text (``---`` between them), empty
    documents skipped."""
    return [doc for doc in yaml.safe_load_all(text) if doc]


def _matches(selector: dict[str, str], labels: dict[str, str]) -> bool:
    """True if every key/value of ``selector`` is in ``labels`` (and the selector is not
    empty: an empty selector would select everything)."""
    return bool(selector) and all(labels.get(k) == v for k, v in selector.items())


def _container_ports(container: dict[str, Any]) -> set[int | str]:
    """The ports of a container, by number and by name."""
    ports: set[int | str] = set()
    for port in container.get("ports") or []:
        ports.add(port.get("containerPort"))
        if port.get("name"):
            ports.add(port["name"])
    return ports


def _probe_port(probe: dict[str, Any]) -> int | str | None:
    for kind in ("httpGet", "tcpSocket", "grpc"):
        if kind in probe:
            return probe[kind].get("port")
    return None  # an exec probe has no port


def check_deployment(deployment: dict[str, Any]) -> list[str]:
    """The problems of a ``Deployment``, as codes, in this order (each code at most once):

    - ``"selector-mismatch"``: ``spec.selector.matchLabels`` is empty, or one of its
      key/value pairs is not in ``spec.template.metadata.labels`` (the API server refuses
      the manifest: ``selector`` does not match template ``labels``);
    - ``"image-tag"``: a container image has no tag, or the tag ``latest`` (an image
      pinned by digest, ``name@sha256:...``, is fine); the tag is what follows the last
      ``:`` after the last ``/`` (``registry:5000/api`` has no tag);
    - ``"no-resources"``: a container lacks ``resources.requests.cpu``,
      ``resources.requests.memory`` or ``resources.limits.memory``;
    - ``"no-readiness"``: a container has no ``readinessProbe`` (the Service would send
      traffic to a pod still loading its model);
    - ``"probe-port"``: the port of a ``readinessProbe`` or ``livenessProbe``
      (``httpGet``, ``tcpSocket`` or ``grpc``; a number or a port name) is not one of the
      container's ports (``containerPort`` numbers and ``name`` values).

    Containers are those of ``spec.template.spec.containers``. Missing fields count as
    absent (never a ``KeyError``). Returns ``[]`` for a correct Deployment.
    """
    spec = deployment.get("spec") or {}
    template = spec.get("template") or {}
    labels = (template.get("metadata") or {}).get("labels") or {}
    selector = (spec.get("selector") or {}).get("matchLabels") or {}
    containers = (template.get("spec") or {}).get("containers") or []
    found: list[str] = []
    if not _matches(selector, labels):
        found.append("selector-mismatch")
    for code, broken in (
        ("image-tag", _bad_image),
        ("no-resources", _no_resources),
        ("no-readiness", lambda c: "readinessProbe" not in c),
        ("probe-port", _bad_probe_port),
    ):
        if any(broken(c) for c in containers):
            found.append(code)
    return found


def _bad_image(container: dict[str, Any]) -> bool:
    image = container.get("image") or ""
    if "@sha256:" in image:
        return False
    last = image.rsplit("/", 1)[-1]
    tag = last.rsplit(":", 1)[1] if ":" in last else ""
    return tag in ("", "latest")


def _no_resources(container: dict[str, Any]) -> bool:
    resources = container.get("resources") or {}
    requests = resources.get("requests") or {}
    limits = resources.get("limits") or {}
    return not (requests.get("cpu") and requests.get("memory") and limits.get("memory"))


def _bad_probe_port(container: dict[str, Any]) -> bool:
    ports = _container_ports(container)
    for name in ("readinessProbe", "livenessProbe"):
        probe = container.get(name)
        if probe is not None:
            port = _probe_port(probe)
            if port is not None and port not in ports:
                return True
    return False


def check_service(service: dict[str, Any], deployments: list[dict[str, Any]]) -> list[str]:
    """The problems of a ``Service`` against the ``Deployment``s of the same files:

    - ``"no-endpoints"``: ``spec.selector`` is empty, or matches the pod labels
      (``spec.template.metadata.labels``) of none of the deployments: the Service would
      have no endpoint;
    - ``"target-port"``: a port of ``spec.ports`` has a ``targetPort`` (a number or a port
      name; when absent, it equals ``port``) that is not a port of the containers of the
      matched deployments (only checked when some deployment matches).

    Returns ``[]`` for a correct Service, the codes in this order otherwise.
    """
    selector = (service.get("spec") or {}).get("selector") or {}
    matched = [
        d
        for d in deployments
        if _matches(
            selector,
            (((d.get("spec") or {}).get("template") or {}).get("metadata") or {}).get("labels")
            or {},
        )
    ]
    if not matched:
        return ["no-endpoints"]
    ports: set[int | str] = set()
    for deployment in matched:
        for container in deployment["spec"]["template"].get("spec", {}).get("containers", []):
            ports |= _container_ports(container)
    for port in (service.get("spec") or {}).get("ports") or []:
        if port.get("targetPort", port.get("port")) not in ports:
            return ["target-port"]
    return []


def check_manifests(docs: list[dict[str, Any]]) -> list[str]:
    """All problems of a set of manifests, as ``"<Kind>/<name>: <code>"`` strings, in the
    order of the documents (``metadata.name``). Only ``Deployment`` and ``Service``
    documents are checked; a ``Service`` is checked against all the ``Deployment``s."""
    deployments = [d for d in docs if d.get("kind") == "Deployment"]
    problems = []
    for doc in docs:
        kind, name = doc.get("kind"), (doc.get("metadata") or {}).get("name")
        if kind == "Deployment":
            codes = check_deployment(doc)
        elif kind == "Service":
            codes = check_service(doc, deployments)
        else:
            continue
        problems += [f"{kind}/{name}: {code}" for code in codes]
    return problems
