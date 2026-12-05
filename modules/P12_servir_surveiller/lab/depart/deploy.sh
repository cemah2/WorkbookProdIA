#!/usr/bin/env bash
# Ship a new version of the TriVision API to k3s, or stop at the first problem (step I).
#   ./deploy.sh v2                 (from mon_travail/P12_servir_surveiller/lab)
# The steps of a deployment pipeline, in the order a CI/CD system would run them:
#   1. check the manifests (YOUR kata P12.10) and run the tests of the katas the image uses;
#   2. build the image, tagged with the version (never :latest);
#   3. ship it to every node of the cluster (here, docker save | ssh ... ctr import: no
#      registry has to be opened on the network of the homelab);
#   4. roll it out (rolling update), wait for every pod to be ready, or roll back;
#   5. smoke test through the Service; roll back if it fails.
# Step 4 only changes the image of the Deployment (kubectl set image): any other change of
# k8s/trivision.yaml is applied by hand, with kubectl apply, after check_k8s.py.
# Step 3 runs sudo through ssh, without a terminal: it needs sudo without a password for
# that command on the nodes (lab, step F, the box "sudo through ssh").
set -euo pipefail                  # stop at the first error, unset variable, failed pipe

TAG="${1:?usage: ./deploy.sh <version tag, e.g. v2>}"
NODES="${NODES:-worker-1 worker-2}"          # SSH names of the nodes (~/.ssh/config)
URL="${URL:-http://192.168.1.52:30080}"      # the Service, through a node
cd "$(dirname "$0")"                          # the lab folder

echo "== 1. checks"
python check_k8s.py k8s/trivision.yaml
python -m pytest ../../../modules/P12_servir_surveiller/tests/test_metrics.py \
  ../../../modules/P12_servir_surveiller/tests/test_batching.py \
  ../../../modules/P12_servir_surveiller/tests/test_drift.py -q

echo "== 2. image trivision-api:$TAG"
docker build -q -f api/Dockerfile --build-arg MODEL_VERSION="$TAG" -t "trivision-api:$TAG" ..

echo "== 3. ship to $NODES"
for node in $NODES; do
  docker save "trivision-api:$TAG" | ssh "$node" sudo k3s ctr images import - >/dev/null
  echo "$node: imported"
done

echo "== 4. rolling update"
kubectl -n trivision set image deployment/trivision-api api="trivision-api:$TAG"
if ! kubectl -n trivision rollout status deployment/trivision-api --timeout=180s; then
  echo "rollout not finished in 180 s: rolling back"
  kubectl -n trivision rollout undo deployment/trivision-api
  exit 1
fi

echo "== 5. smoke test"
if ! python canary_check.py --url "$URL" --n 30 --expect "$TAG"; then
  echo "smoke test failed: rolling back"
  kubectl -n trivision rollout undo deployment/trivision-api
  exit 1
fi
echo "deployed trivision-api:$TAG"
