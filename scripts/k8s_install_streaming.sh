#!/usr/bin/env bash
# Kafka, the detector on the CPU, the camera stream, the monitors and the alerts on a running minikube
# (configs/kubernetes/overlays/laptop-cpu and monitoring).
# Safe to run again; with live fusion in the cluster it keeps overlays/laptop-fusion, and after new passwords
# scripts/k8s_install_fusion.sh must run again too. Before: scripts/k8s_install_s1.sh and k8s_install_istio.sh, the model in the cluster (benchmark_isvc.py
# load-model --device cpu), and the object store and MLflow in the cluster (scripts/apcl_store.sh cluster), with the accounts of the
# programs: after new passwords in .env run that again, and scripts/init_mlflow_users.py. For the alerts: the address of the Slack channel in the file APCL_SLACK_WEBHOOK_URL_FILE.
#
#   set -a; . ./.env; set +a             # the passwords, made by scripts/init_dev_env.py
#   scripts/k8s_install_streaming.sh
#
# Then a drive can be replayed from this machine:
#   kubectl -n apcl-streaming port-forward kafka-0 9092
#   python -m src.platform.ingestion.replay_producer --dataset kitti_tracking --root <folder> --sequence 0000
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ROLES=(admin replay gateway camera detector fusion monitor viewer)
KAFKA_IMAGE=confluentinc/cp-kafka:7.7.1  # as in configs/kubernetes/streaming/kafka.yaml

[[ "$(kubectl config current-context)" == "minikube" ]] || {
  echo "error: kubectl context is not 'minikube'" >&2; exit 1; }
password() { local name="APCL_KAFKA_${1^^}_PASSWORD"; printf %s "${!name:?run scripts/init_dev_env.py, then load .env}"; }
for role in "${ROLES[@]}"; do password "$role" >/dev/null; done
# Also when only ::1 has the port: the topics below would be made in that other Kafka, which has the same users.
for host in 127.0.0.1 ::1; do
  if (exec 3<>"/dev/tcp/$host/9092") 2>/dev/null; then
    echo "error: port 9092 is in use (Kafka of Docker Compose, or a port-forward?)" >&2; exit 1
  fi
done
for name in APCL_S3_READER_SECRET_KEY APCL_S3_SILVER_SECRET_KEY APCL_S3_DRIFT_SECRET_KEY APCL_MLFLOW_DRIFT_PASSWORD; do
  : "${!name:?run scripts/init_dev_env.py, then load .env}"
done
[[ -s "${APCL_SLACK_WEBHOOK_URL_FILE:-}" ]] || { echo "error: APCL_SLACK_WEBHOOK_URL_FILE names no file with the Slack address" >&2; exit 1; }

echo "== images"
in_cluster() { docker exec -i minikube docker "$@"; }
in_cluster image inspect "$KAFKA_IMAGE" >/dev/null 2>&1 || docker save "$KAFKA_IMAGE" | in_cluster load
(
  settings="$(minikube docker-env)"  # on its own line, so that a failure ends the script
  eval "$settings"
  for name in gateway monitor; do
    docker build -q -f "configs/docker/$name.Dockerfile" --build-arg GIT_COMMIT="$(git describe --always --dirty --abbrev=40)" \
      -t "apcl/$name:local" .
  done
)

echo "== namespaces and passwords"
kubectl apply -f configs/kubernetes/streaming/namespace.yaml
kubectl get namespace apcl-serving apcl-monitoring >/dev/null
version() { kubectl -n apcl-streaming get secret kafka-users -o jsonpath='{.metadata.resourceVersion}' --ignore-not-found; }
users_before="$(version)"
# Through stdin, so that no password is seen in the list of processes.
{
  printf '%s\n' 'apiVersion: v1' 'kind: Secret' 'metadata: {name: kafka-users, namespace: apcl-streaming}' 'stringData:' '  jaas: >-' \
    '    org.apache.kafka.common.security.plain.PlainLoginModule required' "    username=\"admin\" password=\"$(password admin)\""
  for role in "${ROLES[@]}"; do printf '    user_%s="%s"\n' "$role" "$(password "$role")"; done
  printf '    ;\n---\n'
  printf '%s\n' 'apiVersion: v1' 'kind: Secret' 'metadata: {name: apcl-camera-stream, namespace: apcl-serving}' 'stringData:' \
    "  APCL_KAFKA_CAMERA_PASSWORD: \"$(password camera)\"" "  APCL_S3_READER_SECRET_KEY: \"$APCL_S3_READER_SECRET_KEY\"" '---' \
    'apiVersion: v1' 'kind: Secret' 'metadata: {name: apcl-log-monitor, namespace: apcl-monitoring}' 'stringData:' \
    "  APCL_KAFKA_MONITOR_PASSWORD: \"$(password monitor)\"" "  APCL_S3_SILVER_SECRET_KEY: \"$APCL_S3_SILVER_SECRET_KEY\"" '---' \
    'apiVersion: v1' 'kind: Secret' 'metadata: {name: apcl-drift-monitor, namespace: apcl-monitoring}' 'stringData:' \
    "  APCL_S3_DRIFT_SECRET_KEY: \"$APCL_S3_DRIFT_SECRET_KEY\"" '  MLFLOW_TRACKING_USERNAME: apcl-drift' \
    "  MLFLOW_TRACKING_PASSWORD: \"$APCL_MLFLOW_DRIFT_PASSWORD\"" '---' \
    'apiVersion: v1' 'kind: Secret' 'metadata: {name: alertmanager-slack, namespace: apcl-monitoring}' 'stringData:' \
    "  slack-webhook-url: \"$(tr -d '[:space:]' < "$APCL_SLACK_WEBHOOK_URL_FILE")\""
} | kubectl apply --server-side -f - # server-side: a client-side apply would copy the passwords into an annotation

echo "== mesh rules, Kafka, detector, camera stream"
kubectl apply -k configs/kubernetes/mesh
kubectl apply -f configs/kubernetes/streaming/certificates.yaml
kubectl -n apcl-streaming wait --for=condition=Ready certificate/kafka --timeout=120s
for namespace in apcl-serving apcl-monitoring; do
  kubectl -n apcl-streaming get secret kafka-tls -o jsonpath='{.data.ca\.crt}' | base64 -d \
    | kubectl -n "$namespace" create configmap apcl-kafka-ca --from-file=ca.crt=/dev/stdin --dry-run=client -o yaml | kubectl apply -f -
done
kubectl apply -k configs/kubernetes/monitoring  # first: Prometheus gives up memory that the monitors need
overlay=laptop-cpu
# With live fusion or Grafana (scripts/k8s_install_fusion.sh) the quotas of laptop-cpu would refuse a pod that starts again.
if [[ -n "$(kubectl -n apcl-serving get deployment apcl-live-fusion --ignore-not-found -o name)" \
   || -n "$(kubectl -n apcl-monitoring get deployment apcl-grafana --ignore-not-found -o name)" ]]; then overlay=laptop-fusion; fi
kubectl apply -k "configs/kubernetes/overlays/$overlay"
[[ -z "$users_before" || "$users_before" == "$(version)" ]] || kubectl -n apcl-streaming rollout restart statefulset/kafka
kubectl -n apcl-streaming rollout status statefulset/kafka --timeout=240s
kubectl -n apcl-monitoring rollout restart deployment/apcl-prometheus deployment/apcl-alertmanager  # they read their settings when they start

echo "== topics and rights"
kubectl -n apcl-streaming port-forward --address 127.0.0.1 kafka-0 9092 >/dev/null &
forward=$!
trap 'kill "$forward" 2>/dev/null || true' EXIT
for _ in {1..20}; do (exec 3<>/dev/tcp/127.0.0.1/9092) 2>/dev/null && break; sleep 0.5; done
kill -0 "$forward"
python scripts/init_kafka_topics.py

# These take a new image, and rights set just now.
kubectl -n apcl-serving rollout restart deployment/apcl-camera-stream
kubectl -n apcl-monitoring rollout restart deployment/apcl-log-monitor deployment/apcl-drift-monitor
kubectl -n apcl-serving rollout status deployment/yolo11n-predictor --timeout=300s
kubectl -n apcl-serving rollout status deployment/apcl-camera-stream --timeout=180s
for name in prometheus alertmanager log-monitor drift-monitor; do
  kubectl -n apcl-monitoring rollout status "deployment/apcl-$name" --timeout=180s
done
