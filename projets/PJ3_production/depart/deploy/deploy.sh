#!/usr/bin/env bash
# Ship a version of TriVision to k3s, or stop at the first problem and roll back (J6).
#   ./deploy/deploy.sh v2              (from the root of the repository, on the VM dev)
# The version must already be an image in GHCR: the release workflow built it from the
# GitHub Release vN (J4). Steps:
#   1. the manifest of the stable Deployment, checked BY THE CLUSTER (--dry-run=server: the
#      API server validates it against its schemas, and changes nothing);
#   2. the image exists in the registry (a typo in a tag stops here, not in the cluster);
#   3. rolling update of the stable Deployment, wait for every pod to be ready, or roll back;
#   4. smoke test through the Service (every answer from vN, no error), or roll back.
# Any other change of deploy/k8s/trivision.yaml (resources, env...) is applied by hand, with
# kubectl apply, after the same --dry-run=server.
set -euo pipefail                  # stop at the first error, unset variable, failed pipe

TAG="${1:?usage: ./deploy/deploy.sh <version, e.g. v2>}"
URL="${URL:-http://192.168.1.52:30080}"      # the Service, through a node
# Your GitHub login, in lowercase (GHCR refuses capitals), read from the git remote.
OWNER="${OWNER:-$(git remote get-url origin | sed -E 's#.*github\.com[:/]([^/]+)/.*#\1#' \
  | tr '[:upper:]' '[:lower:]')}"
IMAGE="ghcr.io/$OWNER/trivision-serve:$TAG"

echo "== 1. manifest checked by the cluster"
kubectl apply --dry-run=server -f deploy/k8s/trivision.yaml

echo "== 2. $IMAGE in the registry"
docker manifest inspect "$IMAGE" > /dev/null

echo "== 3. rolling update"
kubectl -n trivision set image deployment/trivision-api api="$IMAGE"
if ! kubectl -n trivision rollout status deployment/trivision-api --timeout=180s; then
  echo "rollout not finished in 180 s: rolling back"
  kubectl -n trivision rollout undo deployment/trivision-api
  exit 1
fi

echo "== 4. smoke test"
if ! uv run python -m trivision_serve.canary --url "$URL" --n 30 --expect "$TAG"; then
  echo "smoke test failed: rolling back"
  kubectl -n trivision rollout undo deployment/trivision-api
  exit 1
fi
DIGEST=$(kubectl -n trivision get pods -l track=stable \
  -o jsonpath='{.items[0].status.containerStatuses[0].imageID}')
echo "deployed $IMAGE ($DIGEST)"
