# Serving gateway (scripts/serve_gateway.py) with ONNX Runtime on the CPU, and the camera detector on Kafka
# (scripts/run_camera_detector.py), which shares nearly all of it.
# The image is public, so it holds code and libraries only. Mount the model and the token when it runs:
#   docker run --rm --read-only -p 127.0.0.1:8080:8080 -v <folder with best.onnx>:/model:ro -v <token file>:/run/token:ro \
#     -e APCL_GATEWAY_TOKEN_FILE=/run/token <image> --onnx /model/best.onnx
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS build
COPY requirements/gateway.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --no-compile --require-hashes -r /tmp/requirements.txt
COPY configs/docker/opencv_without_ffmpeg.py /tmp/
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
 && python /tmp/opencv_without_ffmpeg.py /usr/local/lib/python3.12/site-packages
# What the gateway never uses: installers, IDE and GUI parts of Python, face detection files, conversion tools.
RUN cd /usr/local/lib/python3.12 \
 && rm -rf ensurepip idlelib turtledemo tkinter lib2to3 pydoc_data config-3.12-* site-packages/pip site-packages/pip-*.dist-info \
      site-packages/cv2/data site-packages/onnxruntime/transformers site-packages/onnxruntime/tools \
      lib-dynload/_tkinter.* lib-dynload/_curses* lib-dynload/readline.* lib-dynload/_dbm.* lib-dynload/_gdbm.* lib-dynload/_sqlite3.* \
 && find . -type d \( -name tests -o -name __pycache__ \) -prune -exec rm -rf {} +
# The system libraries that Python needs and the final image lacks, with the package records that vulnerability scanners read.
RUN mkdir -p /extra/var/lib/dpkg/status.d && cd /extra \
 && for p in libbz2-1.0 libffi8 liblzma5 libuuid1 zlib1g; do \
      dpkg-query -s "$p" > "var/lib/dpkg/status.d/$p"; \
      dpkg-query -L "$p" | grep '\.so' | xargs -I{} cp -P --parents {} . ; \
    done

# No shell, package manager or pip; user 65532.
FROM gcr.io/distroless/cc-debian13:nonroot@sha256:147226966a55b5d45e282d5c504872f2b0abcc2ef2a3a7eba44f8e175f872bdd
COPY --from=build /extra/ /
COPY --from=build /usr/local/bin/python3.12 /usr/local/bin/
COPY --from=build /usr/local/lib/libpython3.12.so.1.0 /usr/local/lib/
COPY --from=build /usr/local/lib/python3.12/ /usr/local/lib/python3.12/

WORKDIR /app
COPY src/ src/
COPY datasets/ datasets/
COPY schemas/kafka/ schemas/kafka/
COPY scripts/serve_gateway.py scripts/run_camera_detector.py scripts/

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# A small file can hold a huge picture: OpenCV refuses more than 3840 x 2160 pixels instead of taking gigabytes.
ENV OPENCV_IO_MAX_IMAGE_PIXELS=8294400
ARG GIT_COMMIT
LABEL org.opencontainers.image.revision=${GIT_COMMIT}

EXPOSE 8080
# Behind a published port the gateway must listen on every address; it refuses to do that without a token.
ENTRYPOINT ["/usr/local/bin/python3.12", "scripts/serve_gateway.py", "--host", "0.0.0.0"]
