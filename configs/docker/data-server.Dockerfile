# 9p file server for the training data (scripts/run_trainjob.py). It replaces `minikube mount`, whose server has no
# login, ignores "ro" for other clients and lets them leave the shared directory with "..", so any pod could change the
# dataset and read the user's other files.
# The container sees nothing but the folders for the training, each through a read-only bind mount and as an export of its
# own (--export=<path>, appended by the script).
FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979
RUN apt-get update \
    && apt-get install -y --no-install-recommends diod \
    && rm -rf /var/lib/apt/lists/*
USER 10001:10001
ENTRYPOINT ["diod", "--foreground", "--no-auth", "--logdest=stderr", "--listen=0.0.0.0:5640"]
