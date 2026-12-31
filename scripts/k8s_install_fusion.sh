#!/usr/bin/env bash
# Live fusion and Grafana next to the running camera stream (configs/kubernetes/overlays/laptop-fusion). Safe to run again.
# Before: scripts/k8s_install_streaming.sh, which also sets the Kafka user "fusion" and its rights.
#
#   set -a; . ./.env; set +a
#   scripts/k8s_install_fusion.sh
#
# LiDAR boxes need the GPU: scripts/run_lidar_detector.py on this machine, through
#   kubectl -n apcl-streaming port-forward kafka-0 9092
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

[[ "$(kubectl config current-context)" == "minikube" ]] || {
  echo "error: kubectl context is not 'minikube'" >&2; exit 1; }
for name in APCL_KAFKA_FUSION_PASSWORD APCL_GRAFANA_ADMIN_PASSWORD; do
  : "${!name:?run scripts/init_dev_env.py, then load .env}"
done
kubectl -n apcl-streaming rollout status statefulset/kafka --timeout=60s
kubectl -n apcl-serving get configmap apcl-kafka-ca >/dev/null

echo "== image"
(
  settings="$(minikube docker-env)"  # on its own line, so that a failure ends the script
  eval "$settings"
  docker build -q -f configs/docker/fusion.Dockerfile --build-arg GIT_COMMIT="$(git describe --always --dirty --abbrev=40)" \
    -t apcl/fusion:local .
)

echo "== passwords"
# Through stdin, so that no password is seen in the list of processes. stringData in JSON: any character may be in a password.
python3 - <<'PY' | kubectl apply --server-side -f - # server-side: a client-side apply would copy the passwords into an annotation
import json, os
for name, namespace, data in (
    ("apcl-live-fusion", "apcl-serving", {"APCL_KAFKA_FUSION_PASSWORD": os.environ["APCL_KAFKA_FUSION_PASSWORD"]}),
    ("apcl-grafana", "apcl-monitoring", {"admin-password": os.environ["APCL_GRAFANA_ADMIN_PASSWORD"]}),
):
    print(json.dumps({"apiVersion": "v1", "kind": "Secret", "metadata": {"name": name, "namespace": namespace}, "stringData": data}))
PY

echo "== live fusion and Grafana"
kubectl apply -k configs/kubernetes/mesh        # Grafana may ask Prometheus
kubectl apply -k configs/kubernetes/monitoring  # Prometheus reads live fusion
kubectl apply -k configs/kubernetes/overlays/laptop-fusion
kubectl -n apcl-monitoring rollout restart deployment/apcl-prometheus  # it reads its settings and the alert of live fusion when it starts
kubectl -n apcl-monitoring rollout status deployment/apcl-prometheus --timeout=180s
kubectl -n apcl-serving rollout restart deployment/apcl-live-fusion    # a new image, a new password
kubectl -n apcl-monitoring rollout restart deployment/apcl-grafana
kubectl -n apcl-serving rollout status deployment/apcl-live-fusion --timeout=180s
kubectl -n apcl-monitoring rollout status deployment/apcl-grafana --timeout=300s
