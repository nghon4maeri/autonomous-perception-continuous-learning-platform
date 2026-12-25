#!/usr/bin/env bash
# Build the training image inside minikube's Docker and print its tag: apcl/train:<commit>, with "-dirty" when the files
# that go into the image have uncommitted changes. TrainJobs use it with imagePullPolicy Never.
#
#   scripts/build_train_image.sh        # first build: about 2.6 GB of downloads; later builds only copy the code
set -euo pipefail
cd "$(dirname "$0")/.."

inputs=(src datasets/adapters configs/detection configs/training
        scripts/train_detection.py scripts/select_hard_cases.py scripts/gate_candidate.py scripts/retraining_step.py
        scripts/auto_label.py scripts/label_queue.py scripts/train_teacher.py
        requirements/train-cu121.txt requirements/pipeline.txt configs/docker/train.Dockerfile configs/docker/train.Dockerfile.dockerignore)
commit=$(git rev-parse HEAD)
suffix=""
[ -z "$(git status --porcelain -- "${inputs[@]}")" ] || suffix="-dirty"
image="apcl/train:${commit:0:12}${suffix}"

docker_env=$(minikube docker-env --shell bash)   # separate step: a failure here must stop the script
eval "$docker_env"
DOCKER_BUILDKIT=1 docker build --file configs/docker/train.Dockerfile \
  --build-arg GIT_COMMIT="${commit}${suffix}" --tag "$image" . >&2
echo "$image"
