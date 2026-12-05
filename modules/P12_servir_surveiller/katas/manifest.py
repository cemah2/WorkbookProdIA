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
    raise NotImplementedError("P12.10")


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
    raise NotImplementedError("P12.10")


def check_manifests(docs: list[dict[str, Any]]) -> list[str]:
    """All problems of a set of manifests, as ``"<Kind>/<name>: <code>"`` strings, in the
    order of the documents (``metadata.name``). Only ``Deployment`` and ``Service``
    documents are checked; a ``Service`` is checked against all the ``Deployment``s."""
    raise NotImplementedError("P12.10")
