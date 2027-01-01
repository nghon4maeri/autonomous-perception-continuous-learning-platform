# APCL developer entry points. Run `make help` for the list.
# Hardware rule (hardware-constraints rules): `dev-up` starts only the
# lightweight data plane (Kafka + MinIO + MLflow). Never combine with CARLA/minikube/training.

SHELL := /bin/bash
PYTHON ?= python
COMPOSE := docker compose --env-file .env
# seaweedfs-compose.yml and mlflow-compose.yml: run as the host user, mlruns/ at its absolute path.
export APCL_UID ?= $(shell id -u)
export APCL_GID ?= $(shell id -g)
export APCL_MLRUNS_DIR ?= $(CURDIR)/mlruns
TORCH_INDEX := https://download.pytorch.org/whl/cu121
TORCH_CPU_INDEX := https://download.pytorch.org/whl/cpu

.DEFAULT_GOAL := help
.PHONY: help install install-locked lock lock-ci lock-train lock-det3d lock-gateway lock-fusion lock-monitor test test-fast lint fmt gate hooks doctor dev-up dev-down dev-ps k8s-validate alerts-validate

help:  ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## Editable install with dev + track extras (resolves fresh)
	$(PYTHON) -m pip install --extra-index-url $(TORCH_INDEX) -e ".[dev,track]"

install-locked:  ## Install exact hash-locked deps, then the package itself
	$(PYTHON) -m pip install --require-hashes -r requirements/dev-cu121.txt
	$(PYTHON) -m pip install --no-deps -e .

lock:  ## Regenerate requirements/dev-cu121.txt (hash-locked, needs uv)
	uv pip compile pyproject.toml --extra dev --extra track --extra serve --extra monitor \
		-c requirements/constraints-cu121.txt \
		--python-version 3.12 --python-platform x86_64-manylinux_2_28 --generate-hashes \
		--index-url https://pypi.org/simple --extra-index-url $(TORCH_INDEX) \
		--index-strategy unsafe-best-match --emit-index-url -o requirements/dev-cu121.txt

lock-ci:  ## Regenerate requirements/ci-cpu.txt (CPU torch for GitHub Actions; versions follow dev-cu121.txt)
	sed -nE '/^(torch|torchvision|triton|nvidia-)/!s/^([A-Za-z0-9._-]+==[^ ;]+).*/\1/p' requirements/dev-cu121.txt \
		> requirements/ci-versions.tmp
	uv pip compile pyproject.toml requirements/ci.in --extra dev --extra track --extra serve --extra monitor \
		-c requirements/ci-versions.tmp -c requirements/constraints-cpu.txt \
		--python-version 3.12 --python-platform x86_64-manylinux_2_28 --generate-hashes \
		--index-url https://pypi.org/simple --extra-index-url $(TORCH_CPU_INDEX) \
		--index-strategy unsafe-best-match --emit-index-url -o requirements/ci-cpu.txt
	rm requirements/ci-versions.tmp

lock-train:  ## Regenerate the lock files of the training image (CUDA, CPU, pipeline steps) from the versions in dev-cu121.txt
	uv pip compile requirements/train.in -c requirements/dev-cu121.txt \
		--python-version 3.12 --python-platform x86_64-manylinux_2_28 --generate-hashes \
		--index-url https://pypi.org/simple --extra-index-url $(TORCH_INDEX) \
		--index-strategy unsafe-best-match --emit-index-url -o requirements/train-cu121.txt
	sed -nE '/^pyarrow==/!s/^([A-Za-z0-9._-]+==[^ ;]+).*/\1/p' requirements/dev-cu121.txt > requirements/image-versions.tmp  # all but those of security.txt
	uv pip compile requirements/pipeline.in -c requirements/image-versions.tmp -c requirements/security.txt \
		--python-version 3.12 --python-platform x86_64-manylinux_2_28 --generate-hashes \
		--index-strategy unsafe-best-match -o requirements/pipeline.txt
	rm requirements/image-versions.tmp
	sed -nE '/^(torch|torchvision|triton|nvidia-)/!s/^([A-Za-z0-9._-]+==[^ ;]+).*/\1/p' requirements/dev-cu121.txt \
		> requirements/ci-versions.tmp
	uv pip compile requirements/train.in -c requirements/ci-versions.tmp -c requirements/constraints-cpu.txt \
		--python-version 3.12 --python-platform x86_64-manylinux_2_28 --generate-hashes \
		--index-url https://pypi.org/simple --extra-index-url $(TORCH_CPU_INDEX) \
		--index-strategy unsafe-best-match --emit-index-url -o requirements/train-cpu.txt
	rm requirements/ci-versions.tmp

lock-gateway:  ## Regenerate the lock file of the gateway image from the versions in ci-cpu.txt
	uv pip compile requirements/gateway.in -c requirements/ci-cpu.txt \
		--python-version 3.12 --python-platform x86_64-manylinux_2_28 --only-binary :all: --generate-hashes \
		--index-url https://pypi.org/simple --index-strategy unsafe-best-match -o requirements/gateway.txt

lock-fusion:  ## Regenerate the lock file of the image of live fusion from the versions in ci-cpu.txt
	uv pip compile requirements/fusion.in -c requirements/ci-cpu.txt \
		--python-version 3.12 --python-platform x86_64-manylinux_2_28 --only-binary :all: --generate-hashes \
		--index-url https://pypi.org/simple --index-strategy unsafe-best-match -o requirements/fusion.txt

lock-monitor:  ## Regenerate the lock file of the image of the monitors from the versions in ci-cpu.txt
	sed -nE '/^pyarrow==/!s/^([A-Za-z0-9._-]+==[^ ;]+).*/\1/p' requirements/ci-cpu.txt > requirements/image-versions.tmp  # all but those of security.txt
	uv pip compile requirements/monitor.in -c requirements/image-versions.tmp -c requirements/security.txt \
		--python-version 3.12 --python-platform x86_64-manylinux_2_28 --only-binary :all: --generate-hashes \
		--index-url https://pypi.org/simple --index-strategy unsafe-best-match -o requirements/monitor.txt
	rm requirements/image-versions.tmp

lock-det3d:  ## Regenerate the lock file of the 3D detector's environment (only resolves, installs nothing)
	uv pip compile requirements/det3d.in --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
		--only-binary :all: --generate-hashes --index-url https://pypi.org/simple --extra-index-url $(TORCH_INDEX) \
		--index-strategy unsafe-best-match --emit-index-url -o requirements/det3d-cu121.txt

test:  ## Full test suite
	$(PYTHON) -m pytest tests/

test-fast:  ## Stop at first failure, quiet, skip service-dependent tests
	$(PYTHON) -m pytest tests/ -x -q -m "not integration"

lint:  ## Ruff lint
	$(PYTHON) -m ruff check src/ datasets/ tests/ scripts/

fmt:  ## Ruff autofix
	$(PYTHON) -m ruff check --fix src/ datasets/ tests/ scripts/

gate:  ## Quality gate: lint + tests, stop on first failure
	$(PYTHON) -m ruff check src/ datasets/ tests/ scripts/ && $(PYTHON) -m pytest tests/ -x -q

hooks:  ## Install git pre-commit hooks (ruff, gitleaks, nbstripout)
	$(PYTHON) -m pre_commit install

doctor:  ## Check GPU/CUDA, RAM, ports, services before dev-up
	@if [ -f .env ]; then set -a; . ./.env; set +a; fi; $(PYTHON) scripts/verify_env.py

dev-up: .env  ## Start Kafka + S3 store (SeaweedFS, ADR-020) + MLflow (dev profile)
	docker network inspect apcl_network >/dev/null 2>&1 || docker network create apcl_network
	$(PYTHON) scripts/init_dev_env.py
	$(COMPOSE) -f configs/docker/kafka-compose.yml up -d --wait
	set -a; . ./.env; set +a; $(PYTHON) scripts/init_kafka_topics.py
	scripts/apcl_store.sh up
	set -a; . ./.env; set +a; $(PYTHON) scripts/init_object_store.py
	set -a; . ./.env; set +a; $(PYTHON) scripts/init_mlflow_users.py

dev-down:  ## Stop the data plane (keeps volumes)
	-scripts/apcl_store.sh down
	-$(COMPOSE) -f configs/docker/kafka-compose.yml down

k8s-validate:  ## kubectl kustomize + kubeconform for configs/kubernetes (no cluster needed)
	scripts/validate_k8s.sh

alerts-validate:  ## promtool check + unit-test configs/observability/alerts (docker, offline)
	scripts/validate_alerts.sh

dev-ps:  ## Show APCL containers and their memory use
	docker stats --no-stream --format 'table {{.Name}}\t{{.MemUsage}}' $$(docker ps -q --filter name=apcl-) 2>/dev/null || true

.env:
	@echo "Missing .env — copy .env.example to .env and set real values." >&2; exit 1
