#!/usr/bin/env bash
# The object store (SeaweedFS) and MLflow run in one of two places, on the same data in APCL_STORE_DIR (.env):
#
#   scripts/apcl_store.sh cluster   # in minikube (configs/kubernetes/storage): the normal place, pods reach them there
#   scripts/apcl_store.sh laptop    # with Docker Compose: while minikube is stopped, for CARLA or a measurement on the GPU
#   scripts/apcl_store.sh up        # leave them alone if they answer, else start them where they were (make dev-up)
#   scripts/apcl_store.sh down      # stop them in both places (make dev-down)
#   scripts/apcl_store.sh status
#
# Programs on this machine use localhost:9000 and localhost:5000 in both. In the cluster two port-forwards, user services of systemd,
# do that; they come back by themselves, but not after a restart of the machine: run the command again.
# Before `minikube stop`: scripts/apcl_store.sh laptop. If it was forgotten, it can still be run afterwards.
# Both places take a lock on the data, so a second server stops instead of writing to it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

NS=apcl-storage
export APCL_MLRUNS_DIR="${APCL_MLRUNS_DIR:-$PWD/mlruns}" APCL_UID="${APCL_UID:-$(id -u)}" APCL_GID="${APCL_GID:-$(id -g)}"
compose() { docker compose --env-file .env -f configs/docker/seaweedfs-compose.yml -f configs/docker/mlflow-compose.yml "$@"; }
in_cluster() { [[ "$(kubectl config current-context 2>/dev/null)" == minikube ]] && kubectl get --raw /readyz >/dev/null 2>&1; }
answers() { curl -fsS -o /dev/null --max-time 3 "$1" 2>/dev/null; }
wait_for_both() {
  for _ in {1..60}; do
    answers http://127.0.0.1:9000/healthz && answers http://127.0.0.1:5000/health && return
    sleep 1
  done
  echo "error: no answer on localhost:9000 or localhost:5000" >&2; exit 1
}
dir=""
# Sets $dir to APCL_STORE_DIR as Compose reads it, with quotes and variables in .env. A missing password stops here too.
find_folder() {
  local config
  config="$(compose config --format json)"
  dir="$(python3 -c 'import json, os, sys
print(next(os.path.dirname(v["source"]) for v in json.load(sys.stdin)["services"]["seaweedfs"]["volumes"] if v["target"] == "/data"))' <<<"$config")"
  [[ "$dir" != *\$* ]] || { echo "error: APCL_STORE_DIR in .env has a \$ that stands for nothing" >&2; exit 1; }
}
# Made here, as this user: a folder made by Docker or Kubernetes would belong to root. Closed to other users of the machine.
make_folders() {
  if [[ -f "$APCL_MLRUNS_DIR/mlflow.db" && ! -L "$APCL_MLRUNS_DIR" && ! -e "$dir/mlflow/mlruns/mlflow.db" ]]; then
    echo "error: $APCL_MLRUNS_DIR has runs and $dir has none: move them to $dir/mlflow/mlruns first" >&2; exit 1
  fi
  mkdir -p "$dir/seaweedfs" "$dir/mlflow/mlruns" "$dir/mlflow/auth"
  chmod 700 "$dir" "$dir/mlflow/auth"
}
stop_forwards() {
  for name in seaweedfs mlflow; do
    systemctl --user stop "apcl-forward-$name" 2>/dev/null || true
    systemctl --user reset-failed "apcl-forward-$name" 2>/dev/null || true
  done
}
leave_cluster() {
  if [[ "$(docker inspect -f '{{.State.Running}}' minikube 2>/dev/null)" == true ]] && ! in_cluster; then
    echo "error: minikube runs but kubectl does not reach it: choose its context, or run minikube stop" >&2; exit 1
  fi
  stop_forwards
  if in_cluster; then
    kubectl -n "$NS" get deployment -o name | xargs -r kubectl -n "$NS" scale --replicas=0
    kubectl -n "$NS" delete pod --field-selector=status.phase=Failed --ignore-not-found  # an evicted pod would stay for ever
    kubectl -n "$NS" wait --for=delete pod --all --timeout=120s
  fi
}
serves_in_cluster() { in_cluster && [[ "$(kubectl -n "$NS" get deployment -o jsonpath='{.items[*].spec.replicas}')" == "1 1" ]]; }

start_forwards() {
  stop_forwards
  for pair in seaweedfs:9000 mlflow:5000; do
    systemd-run --user --quiet --unit="apcl-forward-${pair%:*}" --property=Restart=always --property=RestartSec=2 \
      --property=StartLimitIntervalSec=0 --setenv=KUBECONFIG="${KUBECONFIG:-$HOME/.kube/config}" \
      "$(command -v kubectl)" --context minikube -n "$NS" port-forward --address 127.0.0.1 "service/apcl-${pair%:*}" "${pair#*:}"
  done
}

command="${1:-}"
if [[ "$command" == up ]]; then
  if answers http://127.0.0.1:9000/healthz && answers http://127.0.0.1:5000/health; then
    echo "object store and MLflow: they run already. To apply changed settings: $0 laptop, or $0 cluster"; exit 0  # not restarted: a program may be writing to them
  fi
  command=laptop
  if serves_in_cluster; then command=cluster; fi
fi
case "$command" in
cluster)
  in_cluster || { echo "error: minikube is not running, or kubectl has another context" >&2; exit 1; }
  docker exec minikube test -d /apcl-store || {
    echo "error: the node has no /apcl-store: make the cluster with --mount-string=\"\$APCL_STORE_DIR:/apcl-store\"" >&2; exit 1; }
  # Without Istio the services would run, but every pod could reach them.
  kubectl -n istio-system rollout status daemonset/ztunnel --timeout=60s >/dev/null || {
    echo "error: Istio (ztunnel) is not running in the cluster, and it is what restricts who reaches the two services" >&2; exit 1; }
  [[ "$APCL_MLRUNS_DIR" =~ ^/[A-Za-z0-9._/-]+$ ]] || { echo "error: APCL_MLRUNS_DIR may have letters, digits and . _ / - only" >&2; exit 1; }
  [[ "$APCL_UID:$APCL_GID" == 1000:1000 ]] || { echo "error: configs/kubernetes/storage is written for user and group 1000" >&2; exit 1; }
  find_folder
  mounted="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/apcl-store"}}{{.Source}}{{end}}{{end}}' minikube)"
  [[ -n "$mounted" && "$(realpath "$mounted")" == "$(realpath "$dir")" ]] || {
    echo "error: the node has $mounted as /apcl-store, and APCL_STORE_DIR is $dir" >&2; exit 1; }
  make_folders
  # The settings come from the compose files, so that there is one copy of them. Asked first: a missing password stops here.
  settings="$(compose config --format json)"
  settings="${settings//\$\$/\$}"  # Compose prints every $ twice
  setting() { python3 -c 'import json, sys; d = json.load(sys.stdin)
for k in sys.argv[1:]: d = d[k]
sys.stdout.write(d)' "$@" <<<"$settings"; }

  for service in seaweedfs mlflow; do
    image="$(setting services "$service" image)"
    tag="${image%@*}"
    docker image inspect "$image" >/dev/null 2>&1 || docker pull -q "$image"
    if [[ "$(docker exec minikube docker image inspect -f '{{index .Config.Labels "apcl.digest"}}' "$tag" 2>/dev/null)" != "${image#*@}" ]]; then
      # An image loses its digest on the way into the node, so it is noted in a label.
      printf 'FROM %s\nLABEL apcl.digest=%s\n' "$image" "${image#*@}" | docker build -q -t "$tag" - >/dev/null
      docker save "$tag" | docker exec -i minikube docker load
    fi
  done
  kubectl apply -f configs/kubernetes/storage/namespace.yaml
  # Through stdin, so that no password is seen in the list of processes. JSON is YAML, and escapes what is in the texts.
  python3 -c 'import json, sys; d = json.load(sys.stdin); env = d["services"]["mlflow"]["environment"]
def secret(name, data): return {"apiVersion": "v1", "kind": "Secret", "metadata": {"name": name, "namespace": sys.argv[1]}, "stringData": data}
print(json.dumps({"apiVersion": "v1", "kind": "List", "items": [
    secret("apcl-s3-identities", {"s3.json": d["configs"]["s3_identities"]["content"]}),
    secret("apcl-mlflow", {k: env[k] for k in ("AWS_SECRET_ACCESS_KEY", "MLFLOW_AUTH_ADMIN_PASSWORD", "MLFLOW_FLASK_SERVER_SECRET_KEY")}),
    {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "apcl-mlflow-auth", "namespace": sys.argv[1]},
     "data": {"auth.ini": d["configs"]["mlflow_auth"]["content"]}}]}))' "$NS" <<<"$settings" \
    | kubectl apply --server-side -f -

  trap '[[ $? == 0 ]] || echo "error: the switch did not end; to go back: $0 laptop" >&2' EXIT
  stop_forwards
  compose stop mlflow seaweedfs  # both wait for what they are writing
  kubectl kustomize configs/kubernetes/storage | sed "s|/set-by-apcl-store|$APCL_MLRUNS_DIR|g" | kubectl apply -f -
  kubectl -n "$NS" rollout restart deployment/apcl-seaweedfs deployment/apcl-mlflow  # they read their secrets when they start
  for service in seaweedfs mlflow; do
    kubectl -n "$NS" rollout status "deployment/apcl-$service" --timeout=240s || {
      echo "error: apcl-$service does not start in the cluster" >&2; exit 1; }
  done
  start_forwards
  wait_for_both
  trap - EXIT
  ;;
laptop)
  find_folder
  make_folders  # first, so that a mistake in .env stops nothing
  leave_cluster
  docker network inspect apcl_network >/dev/null 2>&1 || docker network create apcl_network
  # New containers: one whose port was taken at its last start has lost its network, and would start without it.
  compose up -d --wait --force-recreate || { compose stop; exit 1; }  # else they would try again by themselves at any time
  wait_for_both
  ;;
down)
  leave_cluster
  compose down
  ;;
status)
  compose ps
  if in_cluster; then kubectl -n "$NS" get pods; fi
  systemctl --user --no-pager list-units 'apcl-forward-*'
  exit 0
  ;;
*) echo "usage: $0 cluster | laptop | up | down | status" >&2; exit 2 ;;
esac
echo "object store and MLflow: $command"
