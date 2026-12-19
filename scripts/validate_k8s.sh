#!/usr/bin/env bash
# Render every Kustomize root under configs/kubernetes (base + overlays/*) with
# `kubectl kustomize` and validate the output with kubeconform (strict, pinned image).
# Used by `make k8s-validate` and .github/workflows/k8s-manifests.yml. Needs kubectl + docker;
# no cluster. Server-side checks (`kubectl apply --dry-run=server -k ...`) need a cluster and
# are run by hand (see references/tech-stack/kubernetes.md).
#
# KUBECONFORM_DNS: DNS server for the kubeconform container (schema download). Default
# 8.8.8.8 because this laptop's Docker daemon lists unreachable resolvers first; set it
# empty to use Docker's default.
set -euo pipefail

K8S_VERSION="${K8S_VERSION:-1.34.0}"
IMAGE="ghcr.io/yannh/kubeconform:v0.8.0@sha256:faffaf43f95aa6425306e1ab8d6fcad72acb9049158f38e574c085ea1ec0f64e"
DNS="${KUBECONFORM_DNS-8.8.8.8}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/configs/kubernetes"

dns_args=()
if [[ -n "$DNS" ]]; then dns_args=(--dns "$DNS"); fi

status=0
for dir in "$ROOT/base" "$ROOT"/overlays/*/; do
  dir="${dir%/}"
  [[ -f "$dir/kustomization.yaml" ]] || continue
  echo "== ${dir#"$ROOT"/}"
  if ! kubectl kustomize "$dir" \
      | docker run --rm -i "${dns_args[@]}" "$IMAGE" \
          -strict -summary -kubernetes-version "$K8S_VERSION"; then
    status=1
  fi
done
exit "$status"
