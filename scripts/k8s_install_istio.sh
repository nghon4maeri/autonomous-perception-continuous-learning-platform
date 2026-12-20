#!/usr/bin/env bash
# Install Istio ambient for the laptop S1 slice (task 3.9) on a running minikube:
#   Gateway API v1.7.0 CRDs -> istio base -> istiod (ambient) -> istio-cni -> ztunnel   (Istio 1.32.2)
# Same pattern as k8s_install_s1.sh: every download is sha256-checked before it is applied, and
# after install every istio-system pod must run one of EXPECTED_IMAGES (fail on drift).
# Istio publishes no checksum for its Helm charts: the chart sha256 below were recorded on the
# first download from the official repo (2026-12-20, trust on first use).
#
# minikube docker driver: istio-cni needs global.platform=minikube (Istio platform prerequisites).
# Resource requests are lowered from the chart defaults (istiod 500m/2048Mi, ztunnel 200m/512Mi),
# sized for a one-node laptop cluster; usage is measured in references/tech-stack/istio.md.
set -euo pipefail

ISTIO_VERSION=1.32.2
ISTIO_REPO=https://blob.istio.io/istio-release/charts
declare -A CHART_SHA256=(
  [base]=0f03833c6bc321914a79f65a252f55c73b8e7ed8989d785bed863f9634a14a90
  [istiod]=a9dac4cecc539a40783b896ddca99f91de4293215a18ecab29aa09c64381c3c5
  [cni]=9cee366a57150eaddd86c48f78382f54ace408aeb6a846bff531de7aaafd2932
  [ztunnel]=bc9409fec307c9adda8b1c33aa5f7aa20b1d711a2b623969a119915851602239
)
GATEWAY_API_VERSION=v1.7.0   # the version Istio 1.32 is built and documented against
GATEWAY_API_SHA256=4e2602c4cbe1afbc394d86f4ac6522e1a5263b01133bba1e40a6d1a549e753a1
# Digests that ran on 2026-12-20 (pod imageID); proxyv2 = waypoint pods.
EXPECTED_IMAGES=(
  "istio/install-cni@sha256:b0bd3cd19a21eddb8c776d7a7f79d00eec00c71a78e4b996d7f6147f4e01e419"
  "istio/pilot@sha256:7cb5829019fb2deca57842492375d535e8b1167a2885e9de56c63b061f7d1e5c"
  "istio/ztunnel@sha256:eb7b0c68a2697bf5f95736e3a08271b26d56469e6116f47ebd3a4c4b85b5d114"
  "istio/proxyv2@sha256:20152bbfbfb0f07f1c7f97d9ad3ef3d8989ecf9dc25b6ce4ce0b1da7af391d65"
)

[[ "$(kubectl config current-context)" == "minikube" ]] || {
  echo "error: kubectl context is not 'minikube'" >&2; exit 1; }

work="$(mktemp -d)"
trap 'rm -r -- "$work"' EXIT

check() {  # sha256 file
  echo "$1  $2" | sha256sum -c --quiet - || { echo "error: sha256 mismatch for $2" >&2; exit 1; }
}

echo "== Gateway API $GATEWAY_API_VERSION (standard channel)"
curl -fsSL --retry 3 -o "$work/gateway-api.yaml" \
  "https://github.com/kubernetes-sigs/gateway-api/releases/download/$GATEWAY_API_VERSION/standard-install.yaml"
check "$GATEWAY_API_SHA256" "$work/gateway-api.yaml"
kubectl apply --server-side -f "$work/gateway-api.yaml"

for c in base istiod cni ztunnel; do
  out="$(helm pull "$c" --repo "$ISTIO_REPO" --version "$ISTIO_VERSION" --destination "$work" 2>&1)" || {
    echo "error: helm pull $c failed:" >&2; echo "$out" >&2; exit 1; }
  check "${CHART_SHA256[$c]}" "$work/$c-$ISTIO_VERSION.tgz"
done

echo "== Istio $ISTIO_VERSION ambient"
helm upgrade --install istio-base "$work/base-$ISTIO_VERSION.tgz" -n istio-system --create-namespace --wait
helm upgrade --install istiod "$work/istiod-$ISTIO_VERSION.tgz" -n istio-system --wait \
  --set profile=ambient \
  --set pilot.resources.requests.cpu=100m --set pilot.resources.requests.memory=256Mi
helm upgrade --install istio-cni "$work/cni-$ISTIO_VERSION.tgz" -n istio-system --wait \
  --set profile=ambient --set global.platform=minikube
helm upgrade --install ztunnel "$work/ztunnel-$ISTIO_VERSION.tgz" -n istio-system --wait \
  --set resources.requests.cpu=50m --set resources.requests.memory=128Mi

# KEDA's operator queries Prometheus in apcl-monitoring, which is mTLS STRICT: it needs a mesh
# identity (cluster.local/ns/keda/sa/keda-operator). keda stays PERMISSIVE (no PeerAuthentication)
# because kube-apiserver calls its admission/metrics endpoints in plaintext.
if kubectl get ns keda >/dev/null 2>&1; then
  kubectl label ns keda istio.io/dataplane-mode=ambient --overwrite
else
  echo "warning: namespace keda not found — after installing KEDA, re-run this script, or Prometheus" \
    "(apcl-monitoring, STRICT) will refuse the operator's queries" >&2
fi

echo "== installed images (imageID), checked against EXPECTED_IMAGES"
# istio-system pods + any waypoint pod (istiod creates those with proxyv2), init containers too.
# Note: this runs after the pods started — it detects a moved tag, it cannot prevent it.
ids='{range .items[*]}{range .status.initContainerStatuses[*]}{.imageID}{"\n"}{end}{range .status.containerStatuses[*]}{.imageID}{"\n"}{end}{end}'
running="$({ kubectl -n istio-system get pods -o jsonpath="$ids"
  kubectl get pods -A -l gateway.istio.io/managed=istio.io-mesh-controller -o jsonpath="$ids"; } \
  | sed 's|^docker-pullable://||' | sort -u)"
echo "$running"
drift=0
while IFS= read -r id; do
  [[ -z "$id" ]] && continue
  grep -qxF "$id" < <(printf '%s\n' "${EXPECTED_IMAGES[@]}") || {
    echo "error: unexpected image digest running: $id" >&2; drift=1; }
done <<<"$running"
[[ "$drift" == 0 ]] || { echo "upstream tag moved? review, then update EXPECTED_IMAGES" >&2; exit 1; }
