#!/usr/bin/env bash
# Install Argo CD v3.6.7 on a running minikube and let it deploy the gateway from GitHub (configs/kubernetes/gitops).
# Idempotent. Before: scripts/k8s_install_streaming.sh, which brings the detector, Kafka and the mesh that the gateway uses.
#
#   set -a; . ./.env; set +a             # the Kafka password of the gateway, made by scripts/init_dev_env.py
#   scripts/k8s_install_gitops.sh            # install / upgrade
#   scripts/k8s_install_gitops.sh --render   # print the manifests, no cluster needed
#
# The access token of the gateway is made on the first run and stays in the cluster. To use the gateway:
#   kubectl -n apcl-gateway port-forward deployment/apcl-gateway 8080
#   kubectl -n apcl-gateway get secret apcl-gateway-token -o jsonpath='{.data.token}' | base64 -d
set -euo pipefail

ARGOCD_COMMIT=803c55c4f03d8800ec228b9c24dd302c23df2ec1  # v3.6.7
declare -A SHA256=(
  [namespace-install.yaml]=4085696c4a88727a8e7c3c8b6c847b34c894faf4fff01ec2c8f573474f17bdb7
  [crds/application-crd.yaml]=9fd0da3e7097ad6d1af614fabd5c960bc7ddb00d768c3ef485a2fda6e9460df8
  [crds/appproject-crd.yaml]=084150a2feccd188a1dee09cd8a3a259dfacecdfb7e10037df78900f60816482
)
K8S="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/configs/kubernetes"

render=""
case "$#:${1:-}" in
  0:) ;;
  1:--render) render=1 ;;
  *) echo "usage: $0 [--render]" >&2; exit 2 ;;
esac

work="$(mktemp -d)"
trap 'rm -r -- "$work"' EXIT
cp -r "$K8S/gitops" "$work/gitops"
mkdir "$work/gitops/argocd/upstream"
for file in "${!SHA256[@]}"; do
  out="$work/gitops/argocd/upstream/$(basename "$file")"
  curl -fsSL --retry 3 -o "$out" "https://raw.githubusercontent.com/argoproj/argo-cd/$ARGOCD_COMMIT/manifests/$file"
  echo "${SHA256[$file]}  $out" | sha256sum --check --quiet >&2 || { echo "error: $file changed" >&2; exit 1; }
done
kubectl kustomize "$work/gitops" >"$work/all.yaml"
if grep -E '^ *(- )?image: ' "$work/all.yaml" | grep -v '@sha256:'; then echo "error: image without a digest" >&2; exit 1; fi
if [[ -n "$render" ]]; then cat "$work/all.yaml"; exit 0; fi

[[ "$(kubectl config current-context)" == "minikube" ]] || {
  echo "error: kubectl context is not 'minikube'" >&2; exit 1; }

: "${APCL_KAFKA_GATEWAY_PASSWORD:?run scripts/init_dev_env.py, then load .env}"
ca="$(kubectl -n apcl-streaming get secret kafka-tls -o jsonpath='{.data.ca\.crt}' | base64 -d)" && [[ -n "$ca" ]] || {
  echo "error: no Kafka in the cluster (scripts/k8s_install_streaming.sh)" >&2; exit 1; }

echo "== namespaces, mesh rules, token and Kafka login"
kubectl apply --server-side --force-conflicts -f "$K8S/gitops/namespaces.yaml"
kubectl apply -k "$K8S/mesh/gateway"
kubectl -n apcl-gateway get secret apcl-gateway-token >/dev/null 2>&1 ||
  python3 -c "import secrets; print(secrets.token_urlsafe(32), end='')" |
  kubectl -n apcl-gateway create secret generic apcl-gateway-token --from-file=token=/dev/stdin
login() { kubectl -n apcl-gateway get secret/apcl-gateway-kafka configmap/apcl-kafka-ca -o jsonpath='{.items[*].metadata.resourceVersion}' 2>/dev/null || true; }
login_before="$(login)"
# Through stdin, so that the password is not seen in the list of processes. Server-side: no copy of it in an annotation.
printf %s "$APCL_KAFKA_GATEWAY_PASSWORD" |
  kubectl -n apcl-gateway create secret generic apcl-gateway-kafka --from-file=password=/dev/stdin --dry-run=client -o yaml |
  kubectl apply --server-side -f -
kubectl -n apcl-gateway create configmap apcl-kafka-ca --from-literal=ca.crt="$ca" --dry-run=client -o yaml | kubectl apply -f -
# A running gateway has read the old ones.
if [[ -n "$login_before" && "$login_before" != "$(login)" ]] && kubectl -n apcl-gateway get deployment apcl-gateway >/dev/null 2>&1; then
  kubectl -n apcl-gateway rollout restart deployment/apcl-gateway
fi

echo "== Argo CD"
kubectl apply --server-side -f "$work/gitops/argocd/upstream/application-crd.yaml" \
  -f "$work/gitops/argocd/upstream/appproject-crd.yaml"
kubectl wait --for=condition=Established --timeout=60s crd/applications.argoproj.io crd/appprojects.argoproj.io
# Changes made by hand in the cluster give way to the files.
kubectl apply --server-side --force-conflicts -f "$work/all.yaml"
kubectl -n argocd rollout status deployment/argocd-redis --timeout=300s
kubectl -n argocd rollout status deployment/argocd-repo-server --timeout=300s
kubectl -n argocd rollout status statefulset/argocd-application-controller --timeout=300s
echo "Installed. State of the gateway: kubectl -n argocd get application apcl-gateway"
