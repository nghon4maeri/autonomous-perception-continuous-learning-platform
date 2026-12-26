#!/usr/bin/env bash
# Install Argo CD v3.6.7 on a running minikube and let it deploy the gateway from GitHub (configs/kubernetes/gitops).
# Idempotent.
#
#   scripts/k8s_install_gitops.sh --model <best.onnx>   # install / upgrade, and copy the model into the cluster
#   scripts/k8s_install_gitops.sh                       # the same, the model is there already
#   scripts/k8s_install_gitops.sh --render              # print the manifests, no cluster needed
#
# The model goes to the folder that configs/kubernetes/gateway/gateway.yaml names. The access token of the gateway is
# made on the first run and stays in the cluster. To use the gateway:
#   kubectl -n apcl-gateway port-forward service/apcl-gateway 8080:80
#   kubectl -n apcl-gateway get secret apcl-gateway-token -o jsonpath='{.data.token}' | base64 -d
set -euo pipefail

ARGOCD_COMMIT=803c55c4f03d8800ec228b9c24dd302c23df2ec1  # v3.6.7
declare -A SHA256=(
  [namespace-install.yaml]=4085696c4a88727a8e7c3c8b6c847b34c894faf4fff01ec2c8f573474f17bdb7
  [crds/application-crd.yaml]=9fd0da3e7097ad6d1af614fabd5c960bc7ddb00d768c3ef485a2fda6e9460df8
  [crds/appproject-crd.yaml]=084150a2feccd188a1dee09cd8a3a259dfacecdfb7e10037df78900f60816482
)
HELPER_IMAGE=docker.io/library/busybox:1.37.0@sha256:5b0da975d434fb4475a57a353c505122dffbe8b066b7414a3a4391e20bc41028
K8S="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/configs/kubernetes"

model="" render=""
case "$#:${1:-}" in
  0:) ;;
  1:--render) render=1 ;;
  2:--model) model="$2"; [[ -f "$model" ]] || { echo "error: no such file: $model" >&2; exit 2; } ;;
  *) echo "usage: $0 [--render | --model <best.onnx>]" >&2; exit 2 ;;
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

echo "== namespaces, volume and token"
kubectl apply --server-side -f "$K8S/gitops/namespaces.yaml"
kubectl -n apcl-gateway get secret apcl-gateway-token >/dev/null 2>&1 ||
  python3 -c "import secrets; print(secrets.token_urlsafe(32), end='')" |
  kubectl -n apcl-gateway create secret generic apcl-gateway-token --from-file=token=/dev/stdin

if [[ -n "$model" ]]; then
  echo "== model"
  folder="$(sed -nE 's|.*--onnx=/model/([0-9a-f]{32})/best\.onnx$|\1|p' "$K8S/gateway/gateway.yaml")"
  [[ -n "$folder" ]] || { echo "error: no model folder in gateway.yaml" >&2; exit 1; }
  sum="$(sha256sum <"$model" | cut -d' ' -f1)"
  kubectl -n apcl-gateway delete pod model-copy --ignore-not-found
  kubectl -n apcl-gateway run model-copy --image="$HELPER_IMAGE" --restart=Never --stdin --quiet --rm --overrides='{"spec": {
    "automountServiceAccountToken": false,
    "securityContext": {"runAsNonRoot": true, "runAsUser": 65532, "runAsGroup": 65532, "fsGroup": 65532,
      "seccompProfile": {"type": "RuntimeDefault"}},
    "volumes": [{"name": "model", "persistentVolumeClaim": {"claimName": "apcl-gateway-model"}}],
    "containers": [{"name": "model-copy", "image": "'"$HELPER_IMAGE"'", "stdin": true, "stdinOnce": true,
      "command": ["sh", "-ec", "mkdir -p /model/'"$folder"'; cd /model/'"$folder"'; cat >new.onnx; echo \"'"$sum"'  new.onnx\" | sha256sum -c; mv new.onnx best.onnx"],
      "securityContext": {"allowPrivilegeEscalation": false, "capabilities": {"drop": ["ALL"]}},
      "resources": {"requests": {"cpu": "50m", "memory": "32Mi"}, "limits": {"cpu": "500m", "memory": "64Mi"}},
      "volumeMounts": [{"name": "model", "mountPath": "/model"}]}]}}' <"$model"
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
