#!/usr/bin/env bash
# Install JobSet v0.13.0, Kubeflow Trainer v2.4.0 and Kueue v0.21.2 on a running minikube, then the APCL GPU queue
# (configs/kubernetes/training, overlays/laptop-s3). Idempotent.
#
#   scripts/k8s_install_training.sh           # install / upgrade
#   scripts/k8s_install_training.sh --render  # print the operator manifests, no cluster needed
#
# Before: the APCL namespaces (kubectl apply -k configs/kubernetes/overlays/laptop-s1).
# Upstream files are pinned by sha256, images by digest in the overlays.
set -euo pipefail

KUEUE_VERSION=v0.21.2
KUEUE_SHA256=ae04f2b736de3dca279bcb34d15ef5109dfd45599f573975ca6d04bb2226e910
JOBSET_VERSION=v0.13.0
JOBSET_SHA256=41b599b721eca22af5bcb7a1802b976c389933759aab510daeeb40afcc775a90
TRAINER_COMMIT=a7b05c24ff0f145368529b5d180c223baf965ef5  # v2.4.0
TRAINER_SHA256=89464fced7f4042f902ab5a3ecc15e23745ab6a9b2c21dde7e850c731120207d
K8S="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/configs/kubernetes"

[[ $# == 0 || "$*" == "--render" ]] || { echo "usage: $0 [--render]" >&2; exit 2; }

work="$(mktemp -d)"
trap 'rm -r -- "$work"' EXIT

fetch() { curl -fsSL --retry 3 -o "$2" "$1"; }
check() { [[ "$2" == "$3" ]] || { echo "error: $1 changed: sha256 $2" >&2; exit 1; }; }

cp -r "$K8S/training" "$work/training"
fetch "https://github.com/kubernetes-sigs/jobset/releases/download/$JOBSET_VERSION/manifests.yaml" \
  "$work/training/jobset/manifests.yaml"
check "JobSet $JOBSET_VERSION" "$(sha256sum <"$work/training/jobset/manifests.yaml" | cut -d' ' -f1)" "$JOBSET_SHA256"
fetch "https://github.com/kubernetes-sigs/kueue/releases/download/$KUEUE_VERSION/manifests.yaml" \
  "$work/training/kueue/manifests.yaml"
check "Kueue $KUEUE_VERSION" "$(sha256sum <"$work/training/kueue/manifests.yaml" | cut -d' ' -f1)" "$KUEUE_SHA256"
upstream="$work/training/upstream/trainer"
mkdir -p "$upstream"
fetch "https://codeload.github.com/kubeflow/trainer/tar.gz/$TRAINER_COMMIT" "$work/trainer.tgz"
tar -xzf "$work/trainer.tgz" -C "$upstream" --strip-components=1 --wildcards '*/manifests/*'
actual="$(cd "$upstream" && find manifests -type f | LC_ALL=C sort \
  | xargs -d '\n' sha256sum | sha256sum | cut -d' ' -f1)"  # the tarball itself may be recompressed by GitHub
check "Trainer manifests" "$actual" "$TRAINER_SHA256"

for c in jobset trainer kueue; do kubectl kustomize "$work/training/$c" >"$work/$c.yaml"; done
config_hash="$(sha256sum <"$K8S/training/kueue/kustomization.yaml" | cut -c1-16)"
sed -i "s/set-by-install-script/$config_hash/" "$work/kueue.yaml"
if grep -hE '^ *(- )?image: ' "$work"/{jobset,trainer,kueue}.yaml | grep -v '@sha256:'; then
  echo "error: image without a digest" >&2; exit 1
fi
hooks="$(grep -oE '^  name: [a-z]+\.kb\.io$' "$work/kueue.yaml" | awk '{print $2}' | LC_ALL=C sort | xargs)"
[[ "$hooks" == "mclusterqueue.kb.io mresourceflavor.kb.io mtrainjob.kb.io mworkload.kb.io vclusterqueue.kb.io \
vcohort.kb.io vresourceflavor.kb.io vtrainjob.kb.io vworkload.kb.io" ]] || {
  echo "error: unexpected Kueue webhooks: $hooks" >&2; exit 1; }
if [[ "${1:-}" == "--render" ]]; then
  for c in jobset trainer kueue; do cat "$work/$c.yaml"; echo "---"; done
  exit 0
fi

[[ "$(kubectl config current-context)" == "minikube" ]] || {
  echo "error: kubectl context is not 'minikube'" >&2; exit 1; }
kubectl get namespace apcl-training >/dev/null || {
  echo "error: apply configs/kubernetes/overlays/laptop-s1 first" >&2; exit 1; }

install() {  # component, namespace, deployment
  echo "== $1"
  kubectl apply --server-side -f "$work/$1.yaml"
  kubectl -n "$2" rollout status "deployment/$3" --timeout=300s
}
install jobset jobset-system jobset-controller-manager
install trainer kubeflow-system kubeflow-trainer-controller-manager
install kueue kueue-system kueue-controller-manager

echo "== GPU queue"
# Kueue reports Ready a few seconds before its webhook server listens.
for attempt in {1..20}; do
  kubectl apply --server-side -k "$K8S/overlays/laptop-s3" && break
  [[ $attempt -lt 20 ]] || { echo "error: the Kueue webhook never answered" >&2; exit 1; }
  sleep 3
done
kubectl wait --for=condition=Active --timeout=60s clusterqueue/apcl-gpu
