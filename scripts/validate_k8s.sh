#!/usr/bin/env bash
# Render every Kustomize root under configs/kubernetes (base, overlays/*, storage, serving, gateway, monitoring, retraining, mesh, kfp, training, gitops)
# with `kubectl kustomize` and validate the output with kubeconform (strict, pinned image).
# KServe/KEDA/Istio/Gateway API kinds are checked against the schemas vendored in configs/kubernetes/crd-schemas
# (generated from the pinned CRDs, see SOURCES.yaml there). No -ignore-missing-schemas: a kind
# without a schema fails the run.
# Used by `make k8s-validate` and .github/workflows/k8s-manifests.yml. Needs kubectl + docker;
# no cluster. Server-side checks (`kubectl apply --dry-run=server -k ...`) need a cluster and
# are run by hand.
#
# KUBECONFORM_DNS: DNS server for the kubeconform container (schema download). Default
# 8.8.8.8 because this laptop's Docker daemon lists unreachable resolvers first; set it
# empty to use Docker's default.
set -euo pipefail

K8S_VERSION="${K8S_VERSION:-1.34.0}"
IMAGE="ghcr.io/yannh/kubeconform:v0.8.0@sha256:faffaf43f95aa6425306e1ab8d6fcad72acb9049158f38e574c085ea1ec0f64e"
DNS="${KUBECONFORM_DNS-8.8.8.8}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/configs/kubernetes"
SCHEMAS="$ROOT/crd-schemas"

dns_args=()
if [[ -n "$DNS" ]]; then dns_args=(--dns "$DNS"); fi

validate() {
  docker run --rm -i "${dns_args[@]}" -v "$SCHEMAS:/crd-schemas:ro" "$IMAGE" \
    -strict -summary -kubernetes-version "$K8S_VERSION" "$@" \
    -schema-location default \
    -schema-location '/crd-schemas/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json'
}

status=0
for dir in "$ROOT/base" "$ROOT"/overlays/*/ "$ROOT/storage" "$ROOT/serving" "$ROOT/gateway" "$ROOT/monitoring" "$ROOT/retraining" \
    "$ROOT/mesh" "$ROOT/mesh/gateway"; do
  dir="${dir%/}"
  [[ -f "$dir/kustomization.yaml" ]] || continue
  echo "== ${dir#"$ROOT"/}"
  if ! kubectl kustomize "$dir" | validate; then
    status=1
  fi
done
echo "== kfp (upstream manifests downloaded and checked by k8s_install_kfp.sh)"
# kubeconform has no schema for the CustomResourceDefinition kind itself.
if ! "$ROOT/../../scripts/k8s_install_kfp.sh" --render | validate -skip CustomResourceDefinition; then
  status=1
fi
echo "== training (JobSet, Trainer, Kueue: downloaded and checked by k8s_install_training.sh)"
if ! "$ROOT/../../scripts/k8s_install_training.sh" --render | validate -skip CustomResourceDefinition; then
  status=1
fi
echo "== gitops (Argo CD: downloaded and checked by k8s_install_gitops.sh)"
if ! "$ROOT/../../scripts/k8s_install_gitops.sh" --render | validate -skip CustomResourceDefinition; then
  status=1
fi
exit "$status"
