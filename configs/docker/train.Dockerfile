# Training image for TrainJobs and for the steps of the retraining pipeline in minikube: the project's own lockfile versions on Python 3.12.
# Built by scripts/build_train_image.sh inside minikube's Docker, so it exists once on disk and is never pushed.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

# opencv-python needs these two; not version-pinned (Debian keeps only the newest build).
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# cpu: without the CUDA libraries, a third of the size. Enough for every step of the pipeline but the training on the GPU.
ARG TORCH=cu121
COPY requirements/train-${TORCH}.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --no-compile --require-hashes -r /tmp/requirements.txt

COPY requirements/pipeline.txt /tmp/pipeline.txt
RUN pip install --no-cache-dir --no-compile --require-hashes -r /tmp/pipeline.txt

WORKDIR /app
COPY src/ src/
COPY datasets/ datasets/
COPY configs/detection/ configs/detection/
COPY configs/training/ configs/training/
COPY scripts/ scripts/

# No network access is needed: weights and data are mounted, fonts and version checks are skipped.
# /work is an emptyDir in the pod (dataset index, checkpoints, caches).
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/work YOLO_CONFIG_DIR=/work/ultralytics MPLCONFIGDIR=/work/matplotlib YOLO_OFFLINE=true

# Last, so a new commit does not invalidate the layers above. The image has no .git; the trainer logs this value.
ARG GIT_COMMIT
ENV APCL_GIT_COMMIT=${GIT_COMMIT}
LABEL org.opencontainers.image.revision=${GIT_COMMIT}

USER 10001:10001
ENTRYPOINT ["python", "scripts/train_detection.py"]
