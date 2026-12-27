# Live fusion (scripts/run_live_fusion.py) on the CPU. It holds code and libraries only; the vehicle comes from a file:
#   docker compose -f configs/docker/fusion-compose.yml up -d --build
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS build
COPY requirements/fusion.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --no-compile --require-hashes -r /tmp/requirements.txt
# What it never uses: installers, IDE and GUI parts of Python.
RUN cd /usr/local/lib/python3.12 \
 && rm -rf ensurepip idlelib turtledemo tkinter lib2to3 pydoc_data config-3.12-* site-packages/pip site-packages/pip-*.dist-info \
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
COPY scripts/run_live_fusion.py scripts/

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ARG GIT_COMMIT
LABEL org.opencontainers.image.revision=${GIT_COMMIT}

ENTRYPOINT ["/usr/local/bin/python3.12", "scripts/run_live_fusion.py"]
