#!/usr/bin/env bash
# Build the onnxruntime-only Triton 26.11 image inside minikube's Docker with the official
# compose.py, then print the repo digest to pin in configs/kubernetes/serving/servingruntime-triton.yaml.
#
# Source: triton-inference-server/server, branch r26.11, docs/customization_guide/compose.md
#   python3 compose.py --backend onnxruntime --container-version 26.11
# compose.py copies bin/, lib/ and backends/onnxruntime from the full image and builds on the
# cuda-dl-base "min" image; both must already be in minikube's Docker under their tags (this script
# pulls them by the digests below and tags them, then runs compose.py with --skip-pull).
#
# Not bit-reproducible: the generated Dockerfile runs apt-get (and fetches cuda-keyring/DCGM) without
# pinned versions, so a rebuild gives a NEW digest; re-run the A/B benchmark
# (references/tech-stack/kserve.md 5.1) before re-pinning.
# Disk (measured 2026-12-20): full image 16.9 GB (9.1 GiB download) unless present; the one-off
# registry push needs ~3.6 GB on /home temporarily. Afterwards free the full image and its build
# cache (~10.6 GB): docker rmi "$FULL" && docker builder prune -af   (inside minikube docker-env).
#
# Usage: scripts/build_triton_onnxruntime.sh <work-dir>     (minikube must be running)
set -euo pipefail

TRITON_REF=1cd10fe364c72bf8c339979c2f06a491880c1906 # server r26.11 HEAD on 2026-12-20
FULL=nvcr.io/nvidia/tritonserver:26.11-py3
FULL_DIGEST=sha256:cdd351866b6dfbbae6abefee8bab47f2808cd0be33b6fb7825c6f591e5cb11e9
MIN=nvcr.io/nvidia/cuda-dl-base:26.11-cuda13.5-inference-runtime-ubuntu24.04
MIN_DIGEST=sha256:1346e4bc3c7e3e56f5020a4fc1e739f397db84f111ab5ec2569caf004ecb5109
REGISTRY_IMAGE=registry@sha256:a3d8aaa63ed8681a604f1dea0aa03f100d5895b6a58ace528858a7b332415373 # 2.8.3
REG=apcl-tmp-registry
NAME=apcl/tritonserver-onnxruntime:26.11
LOCAL=localhost:5001/${NAME}

work=${1:?usage: $0 <work-dir>}
mkdir -p "$work"
if [ ! -d "$work/server/.git" ]; then
  [ ! -e "$work/server" ] || { echo "error: $work/server exists but is not a git clone" >&2; exit 1; }
  git clone -q --branch r26.11 https://github.com/triton-inference-server/server.git "$work/server"
fi
git -C "$work/server" checkout -q "$TRITON_REF"
git -C "$work/server" diff --quiet HEAD || { echo "error: $work/server has local changes" >&2; exit 1; }

eval "$(minikube docker-env)"

# Base images by digest, tagged so compose.py (--skip-pull) uses exactly these.
for pair in "$FULL@$FULL_DIGEST" "$MIN@$MIN_DIGEST"; do
  tag=${pair%@*}
  ref="${tag%:*}@${pair#*@}"
  docker image inspect "$ref" >/dev/null 2>&1 || docker pull -q "$ref" >/dev/null
  docker tag "$ref" "$tag"
done

# compose.py runs `docker run $FULL bash -c "ls /usr/bin/"` without --rm; those exited containers
# would pin the full image. Remove only the ones created by this run (snapshot taken first).
before=$(docker ps -aq --no-trunc | sort)
cleanup() {
  docker stop "$REG" >/dev/null 2>&1 || true
  comm -13 <(printf '%s\n' "$before") \
    <(docker ps -aq --no-trunc -f ancestor="$FULL" -f status=exited | sort) |
    xargs -r docker rm >/dev/null 2>&1 || true
}
trap cleanup EXIT

(cd "$work/server" && python3 compose.py --backend onnxruntime --container-version 26.11 \
  --skip-pull --output-name "$NAME")

# One-off registry (loopback of the minikube node only) to obtain a repo digest; --rm drops its data.
docker rm -f "$REG" >/dev/null 2>&1 || true
docker run -d --rm --name "$REG" -p 127.0.0.1:5001:5000 "$REGISTRY_IMAGE" >/dev/null
ready=0
for _ in $(seq 1 30); do
  if minikube ssh -- curl -fs http://127.0.0.1:5001/v2/ >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
[ "$ready" = 1 ] || { echo "error: one-off registry not ready after 30 s" >&2; exit 1; }
docker tag "$NAME" "$LOCAL"
docker push -q "$LOCAL" >/dev/null
digest=$(docker inspect "$LOCAL" --format '{{range .RepoDigests}}{{println .}}{{end}}' |
  { grep "^localhost:5001/${NAME%:*}@" || true; } | head -1)
[ -n "$digest" ] || { echo "error: no localhost:5001 repo digest after push" >&2; exit 1; }
echo "image: ${LOCAL}@${digest#*@}"
echo "image id: $(docker inspect "$LOCAL" --format '{{.Id}}')"
