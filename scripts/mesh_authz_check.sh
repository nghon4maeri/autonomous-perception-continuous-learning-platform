#!/usr/bin/env bash
# Istio ambient AuthN/AuthZ scenarios for the S1 slice (task 3.9, M3 §4). Needs a running cluster
# with configs/kubernetes/mesh applied. Creates short-lived curl pods, runs `kubectl exec curl`,
# compares each result with the expectation, writes the transcript to $1 (default stdout) and
# deletes the pods. Exit 1 if any scenario differs.
#
#   scripts/mesh_authz_check.sh /tmp/istio-authz-check.txt
#
# Pods: apcl-serving/authz-gateway  (SA apcl-isvc-loadgen: an allowed caller, with the rights of the gateway)
#       apcl-serving/authz-intruder (SA apcl-authz-intruder: in the mesh, not allowed)
#       default/authz-plaintext     (namespace not in the mesh: plaintext, no mTLS)
# The two apcl-serving pods use 0.2 CPU / 128Mi of the quota: do not run while a
# benchmark_isvc.py Job is running (predictor + waypoint + Job fill the quota).
# 403 on admin paths comes from the exact-path ALLOW already; the explicit DENY policy
# (defense in depth) is pinned statically by tests/kubernetes/test_mesh_policies.py.
set -euo pipefail

OUT="${1:-/dev/stdout}"
CURL_IMAGE="docker.io/curlimages/curl:8.24.0@sha256:7e4453d5b75226300a567e6b7b865d8c0da503d1550bbf5cd57849d69c8d9d4c"
SVC="http://yolo11n-predictor.apcl-serving.svc.cluster.local"
PROM="http://apcl-prometheus.apcl-monitoring.svc.cluster.local:9090"
INFER="$SVC/v2/models/yolo11n/infer"

[[ "$(kubectl config current-context)" == "minikube" ]] || {
  echo "error: kubectl context is not 'minikube'" >&2; exit 1; }

pod_json() {  # name namespace serviceaccount mount-pvc(yes|no)
  local vols="" mounts=""
  if [[ "$4" == yes ]]; then
    vols=',"volumes":[{"name":"repo","persistentVolumeClaim":{"claimName":"apcl-model-repo","readOnly":true}}]'
    mounts=',"volumeMounts":[{"name":"repo","mountPath":"/repo","readOnly":true}]'
  fi
  cat <<EOF
{"apiVersion":"v1","kind":"Pod","metadata":{"name":"$1","namespace":"$2","labels":{"app":"apcl-authz-check"}},
 "spec":{"serviceAccountName":"$3","automountServiceAccountToken":false,"restartPolicy":"Never",
  "securityContext":{"runAsNonRoot":true,"runAsUser":100,"seccompProfile":{"type":"RuntimeDefault"}},
  "containers":[{"name":"curl","image":"$CURL_IMAGE","command":["sleep","600"],
   "securityContext":{"allowPrivilegeEscalation":false,"capabilities":{"drop":["ALL"]}},
   "resources":{"requests":{"cpu":"50m","memory":"64Mi"},"limits":{"cpu":"100m","memory":"64Mi"}}$mounts}]$vols}}
EOF
}

cleanup() {  # waits, so a re-run never reuses a terminating pod
  kubectl -n apcl-serving delete pod authz-gateway authz-intruder --ignore-not-found --wait=true --timeout=120s >/dev/null
  kubectl -n default delete pod authz-plaintext --ignore-not-found --wait=true --timeout=120s >/dev/null
  kubectl -n apcl-serving delete sa apcl-authz-intruder --ignore-not-found >/dev/null
}
cleanup                              # strict before the run
trap 'cleanup || true' EXIT          # never masks the scenario exit code

kubectl -n apcl-serving create sa apcl-authz-intruder --dry-run=client -o yaml | kubectl apply -f - >/dev/null
pod_json authz-gateway apcl-serving apcl-isvc-loadgen yes | kubectl apply -f - >/dev/null
pod_json authz-intruder apcl-serving apcl-authz-intruder no | kubectl apply -f - >/dev/null
pod_json authz-plaintext default default no | kubectl apply -f - >/dev/null
kubectl -n apcl-serving wait --for=condition=Ready pod/authz-gateway pod/authz-intruder --timeout=180s >/dev/null
kubectl -n default wait --for=condition=Ready pod/authz-plaintext --timeout=180s >/dev/null
POD_IP="$(kubectl -n apcl-serving get pod -l serving.kserve.io/inferenceservice=yolo11n \
  --field-selector=status.phase=Running -o jsonpath='{.items[0].status.podIP}')"
WP_IP="$(kubectl -n apcl-serving get pod -l gateway.networking.k8s.io/gateway-name=apcl-serving-waypoint \
  --field-selector=status.phase=Running -o jsonpath='{.items[0].status.podIP}')"

# Request body for a real inference: KServe v2 JSON header + one pre-letterboxed FP32 tensor.
# Single quotes on purpose: the script runs inside the curl pod (shellcheck SC2016).
BUILD_REQ='f=$(ls /repo/bench/*.bin | head -1); n=$(wc -c < "$f");
h="{\"inputs\":[{\"name\":\"images\",\"shape\":[1,3,640,640],\"datatype\":\"FP32\",\"parameters\":{\"binary_data_size\":$n}}],\"outputs\":[{\"name\":\"output0\",\"parameters\":{\"binary_data\":true}}]}";
printf "%s" "$h" > /tmp/req; cat "$f" >> /tmp/req; printf "%s" "${#h}" > /tmp/hlen'
kubectl -n apcl-serving exec authz-gateway -- sh -c "$BUILD_REQ"

fail=0
run() {  # name ns pod expect(code or "reset") cmd...
  local name="$1" ns="$2" pod="$3" expect="$4"; shift 4
  local res code rc
  # fresh /tmp/body and /tmp/err per scenario (in the curl pod), printable characters only
  res="$(kubectl -n "$ns" exec "$pod" -- sh -c "rm -f /tmp/body /tmp/err; $* -o /tmp/body -w '%{http_code}' 2>/tmp/err; echo \" rc=\$?\"; [ -f /tmp/body ] && head -c 200 /tmp/body | tr -c ' -~' '.'; echo; head -c 200 /tmp/err" 2>&1 || true)"
  code="$(head -1 <<<"$res" | awk '{print $1}')"
  rc="$(head -1 <<<"$res" | sed -n 's/.*rc=\([0-9]*\).*/\1/p')"
  local verdict=PASS
  if [[ "$expect" == reset ]]; then
    # refused by ztunnel: connection reset / closed before any HTTP response (curl 56 or 52).
    # A timeout (28), DNS failure (6) or refused port (7) is NOT a policy denial -> FAIL.
    [[ "$code" == 000 && "$rc" =~ ^(52|56)$ ]] || verdict=FAIL
  else
    [[ "$code" == "$expect" ]] || verdict=FAIL
  fi
  [[ "$verdict" == PASS ]] || fail=1
  {
    echo "### $name"
    echo "\$ kubectl -n $ns exec $pod -- $*"
    echo "expect=$expect http_code=$code curl_exit=$rc -> $verdict"
    tail -n +2 <<<"$res" | sed 's/^/  | /'
    echo
  } >>"$OUT"
}

{
  echo "# mesh_authz_check $(date -u +%FT%TZ) — Istio 1.32.2 ambient, PeerAuthentication STRICT, waypoint apcl-serving-waypoint"
  echo "# predictor pod IP $POD_IP, waypoint pod IP $WP_IP"
  echo
} >"$OUT"
C="curl -sS --max-time 10"
# The three M3 scenarios
run "1. 403 — in-mesh SA not allowed (L7, waypoint)" apcl-serving authz-intruder 403 \
  "$C -X POST -H 'Content-Type: application/octet-stream' --data-binary 'x' $INFER"
run "2. reset — plaintext from outside the mesh (STRICT mTLS)" default authz-plaintext reset \
  "$C $SVC/v2/health/ready"
run "3. 200 — SA apcl-isvc-loadgen, real inference" apcl-serving authz-gateway 200 \
  "$C -X POST -H 'Content-Type: application/octet-stream' -H \"Inference-Header-Content-Length: \$(cat /tmp/hlen)\" --data-binary @/tmp/req $INFER"
# Extra checks (review 3.8 SR-3 / LOW-4)
run "4. 403 — allowed SA, Triton model-repository API (L7)" apcl-serving authz-gateway 403 \
  "$C -X POST $SVC/v2/repository/index"
run "5. 403 — allowed SA, shared-memory registration (L7)" apcl-serving authz-gateway 403 \
  "$C $SVC/v2/systemsharedmemory/status"
run "6. reset — allowed SA dialing the pod IP, skipping the waypoint (L4)" apcl-serving authz-gateway reset \
  "$C http://$POD_IP:8080/v2/health/ready"
run "7. reset — in-mesh SA to Triton metrics :8002 (L4, only Prometheus)" apcl-serving authz-intruder reset \
  "$C http://$POD_IP:8002/metrics"
run "8. reset — in-mesh SA to Prometheus :9090 (L4, only keda-operator)" apcl-serving authz-intruder reset \
  "$C $PROM/api/v1/query?query=up"
run "9. 200 — SA apcl-isvc-loadgen, readiness" apcl-serving authz-gateway 200 \
  "$C $SVC/v2/health/ready"
# Security review 3.9: path tricks against the L7 rules (exact ALLOW paths -> 403 either way)
run "10. 403 — allowed SA, double slash /v2//repository/index" apcl-serving authz-gateway 403 \
  "$C --path-as-is -X POST $SVC/v2//repository/index"
run "11. 403 — allowed SA, percent-encoded /v2/%72epository/index" apcl-serving authz-gateway 403 \
  "$C --path-as-is -X POST $SVC/v2/%72epository/index"
run "12. 403 — allowed SA, upper-case /V2/repository/index" apcl-serving authz-gateway 403 \
  "$C --path-as-is -X POST $SVC/V2/repository/index"
run "13. 403 — allowed SA, dot segment /v2/models/yolo11n/../../repository/index" apcl-serving authz-gateway 403 \
  "$C --path-as-is -X POST $SVC/v2/models/yolo11n/../../repository/index"
run "14. 403 — allowed SA, GET on the infer path (method not allowed)" apcl-serving authz-gateway 403 \
  "$C $INFER"
# Security review 3.9: the waypoint pod itself (HBONE port, Envoy admin/health ports)
run "15. reset — in-mesh SA straight to the waypoint pod :15008 (HBONE)" apcl-serving authz-intruder reset \
  "$C http://$WP_IP:15008/"
run "16. reset — in-mesh SA to the waypoint Envoy admin :15000" apcl-serving authz-intruder reset \
  "$C http://$WP_IP:15000/config_dump"
# KNOWN GAP (recorded, not a pass of the policy): ztunnel does not capture waypoint pods, so
# allow-nothing does not cover them, and the Envoy stats port 15020 (annotated for Prometheus
# scraping) answers any pod. Telemetry only, no data path. Closing it needs a NetworkPolicy and
# a CNI that enforces it; minikube's default bridge CNI does not.
run "17. 200 KNOWN GAP — in-mesh SA reads waypoint Envoy stats :15020" apcl-serving authz-intruder 200 \
  "$C http://$WP_IP:15020/stats/prometheus"

# The way of a drift alert to the retraining, once scripts/schedule_retraining.py has installed it
if kubectl -n apcl-monitoring get service apcl-retrain-trigger >/dev/null 2>&1; then
  run "18. reset — in-mesh SA to the retraining trigger (L4, only Alertmanager)" apcl-serving authz-intruder reset \
    "$C -X POST http://apcl-retrain-trigger.apcl-monitoring.svc.cluster.local:9096/webhook/retrain"
  run "19. reset — in-mesh SA to Kubeflow Pipelines (L4, only its namespace and the trigger)" apcl-serving authz-intruder reset \
    "$C http://ml-pipeline.kubeflow.svc.cluster.local:8888/apis/v2beta1/runs"
fi

# The object store and MLflow, once scripts/apcl_store.sh has started them in the cluster
if kubectl -n apcl-storage get service apcl-mlflow >/dev/null 2>&1; then
  run "20. reset — in-mesh SA to the object store (L4, only the programs that use it)" apcl-serving authz-intruder reset \
    "$C http://apcl-seaweedfs.apcl-storage.svc.cluster.local:9000/healthz"
  run "21. reset — in-mesh SA to MLflow (L4, only the programs that use it)" apcl-serving authz-intruder reset \
    "$C http://apcl-mlflow.apcl-storage.svc.cluster.local:5000/health"
  run "22. reset — plaintext from outside the mesh to MLflow (STRICT mTLS)" default authz-plaintext reset \
    "$C http://apcl-mlflow.apcl-storage.svc.cluster.local:5000/health"
fi

echo "# result: $([[ $fail == 0 ]] && echo 'all scenarios as expected' || echo 'MISMATCH')" >>"$OUT"
exit "$fail"
