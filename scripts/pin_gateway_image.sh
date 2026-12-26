#!/usr/bin/env bash
# Write the digest of the gateway image that CI published for a commit into configs/kubernetes/gateway. Commit and push
# the change, and Argo CD rolls it out. To go back to an older version, name the older commit.
#
#   scripts/pin_gateway_image.sh [commit]   # default: the newest commit of this branch that has an image
set -euo pipefail

IMAGE=nghon4maeri/apcl-gateway
cd "$(dirname "${BASH_SOURCE[0]}")/.."
FILE=configs/kubernetes/gateway/kustomization.yaml
TYPES="application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"

[[ $# -le 1 ]] || { echo "usage: $0 [commit]" >&2; exit 2; }
token="$(curl -fsS --retry 3 "https://ghcr.io/token?scope=repository:$IMAGE:pull" | sed -E 's/.*"token":"([^"]+)".*/\1/')"
# Sets digest to that of the image of a commit, or to nothing if there is none. Any other answer than yes or no ends it.
find_image() {
  local answer status
  answer="$(curl -sSI --retry 3 -H "Authorization: Bearer $token" -H "Accept: $TYPES" \
    "https://ghcr.io/v2/$IMAGE/manifests/$1" | tr -d '\r')"
  status="$(sed -nE '1s/^HTTP[^ ]* ([0-9]+).*/\1/p' <<<"$answer")"
  digest="$(sed -nE 's/^docker-content-digest: (sha256:[0-9a-f]{64})$/\1/Ip' <<<"$answer")"
  case "$status" in
    200) [[ -n "$digest" ]] || { echo "error: the registry gave no digest for $1" >&2; exit 1; } ;;
    404) digest="" ;;
    *) echo "error: the registry answered '$status' for $1" >&2; exit 1 ;;
  esac
}

if [[ $# == 1 ]]; then commits="$(git rev-parse --verify "$1^{commit}")"; else commits="$(git rev-list -n 30 HEAD)"; fi
for commit in $commits; do
  find_image "$commit"
  [[ -z "$digest" ]] || break
done
[[ -n "$digest" ]] || { echo "error: no published image for: ${1:-the last 30 commits}" >&2; exit 1; }
if [[ $# == 0 ]]; then
  # The files that go into the image, as the workflow that builds it lists them.
  mapfile -t inputs < <(sed -n '/paths: &inputs/,/pull_request:/ s/^ *- /:(glob)/p' .github/workflows/images.yml)
  [[ ${#inputs[@]} -gt 0 ]] || { echo "error: no input files found in images.yml" >&2; exit 1; }
  git diff --quiet "$commit" HEAD -- "${inputs[@]}" || {
    echo "error: the newest image is of commit ${commit:0:7}, and the code of the gateway has changed since. Push," \
      "wait for the images workflow and check that it passed, or name a commit." >&2; exit 1; }
fi
sed -Ei "s|^( +digest: ).*|\1$digest  # commit ${commit:0:7}|" "$FILE"
echo "$FILE: $digest (commit ${commit:0:7})"
