# Libraries for the CARLA simulator. The simulator itself (about 20 GB) stays outside and is mounted.
FROM ubuntu:22.04@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f
RUN apt-get update \
    && apt-get install -y --no-install-recommends libegl1 libgl1 libomp5 libsdl2-2.0-0 libvulkan1 libxext6 xdg-user-dirs \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 carla
USER carla
WORKDIR /carla
