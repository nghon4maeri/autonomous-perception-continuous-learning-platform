#!/usr/bin/env bash
# Install the cluster add-ons of the laptop S1 slice (task 3.8) on a running minikube:
#   cert-manager v1.22.0 -> KServe v0.21.0 (Helm, Standard mode, no ingress) -> KEDA v2.21.2
# Every downloaded manifest is checked against a pinned sha256 and every Helm chart against a
# pinned OCI digest before anything is applied; a mismatch aborts. Idempotent (server-side
# apply / helm upgrade --install). Run as the minikube admin context — the add-ons install
# their own ClusterRoles; no APCL ServiceAccount gets cluster-wide rights.
#
#   scripts/k8s_install_s1.sh            # install / upgrade
#   scripts/k8s_install_s1.sh --print    # show pinned versions only
set -euo pipefail

CERT_MANAGER_VERSION=v1.22.0
CERT_MANAGER_SHA256=31988d40b809e2a07393c3fbcb954601bc262fb50e2c6bfb394f8acf57a348fd
KSERVE_VERSION=v0.21.0
KSERVE_CRD_CHART_DIGEST=sha256:c8cebeaa0ecda5afa63c2a7e11de8f1e0f9ff7665eec1930b086e94850937bf1
KSERVE_CHART_DIGEST=sha256:2d189c8c9d51e1ad658f9a973eaf9ea73b251305e7f93507adb1b559303f1e9a
KEDA_VERSION=2.21.2
KEDA_SHA256=92f869dfbc7f028cdde5f976dc6d3851d746783c47c2f8f68d8ff689f97c89e0
# The release manifests/charts reference their images by TAG. These are the digests that ran on
# 2026-12-19 (pod imageID); after install the script fails if any add-on pod runs another digest.
EXPECTED_IMAGES=(
  "ghcr.io/kedacore/keda@sha256:23a924c8e5af169e337d6dd2615428b568e7512aeafb09cf292805ddd623a9f0"
  "ghcr.io/kedacore/keda-admission-webhooks@sha256:6cdf87de6a64d0822bc575d6a630d77256ebc5ec64a8e4de3b3d021192ab8804"
  "ghcr.io/kedacore/keda-metrics-apiserver@sha256:312450410c89ef0e0aa0d3f93457f6ffa474d34931da2050d45e4ff63fe7c3ca"
  "kserve/kserve-controller@sha256:74c5de4f166f04a12e5926af37751554e8f4be900bdf3368d0a348abf5f7b0a6"
  "quay.io/brancz/kube-rbac-proxy@sha256:754ab2a723c8fc7ea8e09ae1224f8af5be91849b8b2f2a3735c6237f1c534187"
  "quay.io/jetstack/cert-manager-cainjector@sha256:bdadc8b553f396f148ad62586b573f8faf47a1e4fc4891114374e1ac387aa7ca"
  "quay.io/jetstack/cert-manager-controller@sha256:cf1702d844d598bb53e8a4dd4effe4f841b3794859283f82fb8f450dd0e46802"
  "quay.io/jetstack/cert-manager-webhook@sha256:22153db422d5069ee492b77d62891e4b8b9ab9dd11f18eaee0ff24d4af89ee5b"
)

if [[ "${1:-}" == "--print" ]]; then
  printf 'cert-manager %s\nkserve %s (crd %s, resources %s)\nkeda %s\n' \
    "$CERT_MANAGER_VERSION" "$KSERVE_VERSION" "$KSERVE_CRD_CHART_DIGEST" "$KSERVE_CHART_DIGEST" \
    "$KEDA_VERSION"
  exit 0
fi

[[ "$(kubectl config current-context)" == "minikube" ]] || {
  echo "error: kubectl context is not 'minikube'" >&2; exit 1; }

work="$(mktemp -d)"
trap 'rm -r -- "$work"' EXIT

fetch() {  # url sha256 out
  curl -fsSL --retry 3 -o "$3" "$1"
  echo "$2  $3" | sha256sum -c --quiet - || { echo "error: sha256 mismatch for $1" >&2; exit 1; }
}

chart() {  # oci-ref version digest out-dir
  local pulled
  pulled="$(helm pull "$1" --version "$2" --destination "$4" 2>&1)" || {
    echo "error: helm pull $1 $2 failed:" >&2; echo "$pulled" >&2; exit 1; }
  grep -qxF "Digest: $3" <<<"$pulled" || {
    echo "error: chart digest mismatch for $1 $2:" >&2; echo "$pulled" >&2; exit 1; }
}

echo "== cert-manager $CERT_MANAGER_VERSION"
fetch "https://github.com/cert-manager/cert-manager/releases/download/$CERT_MANAGER_VERSION/cert-manager.yaml" \
  "$CERT_MANAGER_SHA256" "$work/cert-manager.yaml"
kubectl apply --server-side -f "$work/cert-manager.yaml"
kubectl -n cert-manager wait --for=condition=Available deployment --all --timeout=300s

echo "== KServe $KSERVE_VERSION (Standard, ingress creation disabled)"
chart oci://ghcr.io/kserve/charts/kserve-crd "$KSERVE_VERSION" "$KSERVE_CRD_CHART_DIGEST" "$work"
chart oci://ghcr.io/kserve/charts/kserve-resources "$KSERVE_VERSION" "$KSERVE_CHART_DIGEST" "$work"
helm upgrade --install kserve-crd "$work/kserve-crd-$KSERVE_VERSION.tgz" \
  -n kserve --create-namespace --wait
# Standard = plain Deployment + Service (no Knative, no activator in the request path).
# disableIngressCreation: S1 calls the predictor in-cluster only; Istio ambient comes in 3.9.
helm upgrade --install kserve "$work/kserve-resources-$KSERVE_VERSION.tgz" -n kserve --wait \
  --set kserve.controller.deploymentMode=Standard \
  --set kserve.controller.gateway.disableIngressCreation=true

echo "== KEDA $KEDA_VERSION"
fetch "https://github.com/kedacore/keda/releases/download/v$KEDA_VERSION/keda-$KEDA_VERSION.yaml" \
  "$KEDA_SHA256" "$work/keda.yaml"
kubectl apply --server-side -f "$work/keda.yaml"
kubectl -n keda wait --for=condition=Available deployment --all --timeout=300s

echo "== installed images (image  imageID), checked against EXPECTED_IMAGES"
running="$(for ns in cert-manager kserve keda; do
  kubectl -n "$ns" get pods \
    -o jsonpath='{range .items[*].status.containerStatuses[*]}{.imageID}{"\n"}{end}'
done | sed 's|^docker-pullable://||' | sort -u)"
echo "$running"
drift=0
while IFS= read -r id; do
  [[ -z "$id" ]] && continue
  if ! printf '%s\n' "${EXPECTED_IMAGES[@]}" | grep -qxF "$id"; then
    echo "error: unexpected image digest running: $id" >&2; drift=1
  fi
done <<<"$running"
[[ "$drift" == 0 ]] || { echo "upstream tag moved? review, then update EXPECTED_IMAGES" >&2; exit 1; }
