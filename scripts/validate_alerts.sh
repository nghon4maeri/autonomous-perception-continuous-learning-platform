#!/usr/bin/env bash
# `promtool check rules` on every *.rules.yml in configs/observability/alerts and its folder cluster, and `promtool test rules`
# on every configs/observability/alerts/tests/*.test.yml, using promtool from the Prometheus image
# pinned in configs/kubernetes/monitoring/prometheus.yaml (same version as the cluster).
# Used by `make alerts-validate`. Needs docker; runs offline (--network none), read-only mount.
set -euo pipefail

IMAGE="quay.io/prometheus/prometheus:v3.17.0@sha256:6f3b8b7ead4fb2d146b89503b5d244ee51dfa58316badee0fabbbca78c141438"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/configs/observability/alerts"

promtool() {
  local workdir=$1
  shift
  docker run --rm --network none -u "$(id -u):$(id -g)" -v "$DIR:/alerts:ro" \
    -w "/alerts/$workdir" --entrypoint promtool "$IMAGE" "$@"
}

command -v docker >/dev/null || { echo "error: docker is required" >&2; exit 1; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull -q "$IMAGE" >/dev/null

shopt -s nullglob
rules=()
for f in "$DIR"/*.rules.yml "$DIR"/cluster/*.rules.yml; do rules+=("${f#"$DIR"/}"); done
tests=()
for f in "$DIR"/tests/*.test.yml; do tests+=("$(basename "$f")"); done
[ "${#rules[@]}" -gt 0 ] || { echo "error: no *.rules.yml in $DIR" >&2; exit 1; }

promtool . check rules "${rules[@]}"
if [ "${#tests[@]}" -gt 0 ]; then
  promtool tests test rules "${tests[@]}"
fi
