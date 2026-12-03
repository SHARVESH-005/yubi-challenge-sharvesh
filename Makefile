# One command: `make run` (local venv) or `make docker-run` (container).
PY      ?= python3
VENV    := .venv
BIN     := $(VENV)/bin
IMAGE   := voiceguard:latest
export PYTHONPATH := src

.PHONY: run setup test bench eval audit docker-build docker-run docker-test clean

$(BIN)/python:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -q -r requirements-dev.txt

setup: $(BIN)/python

## generate -> evaluate (holdout/dev/generated) -> benchmark -> audit -> report
run: setup
	$(BIN)/python -m voiceguard all --out out

test: setup
	$(BIN)/python -m pytest

bench: setup
	$(BIN)/python -m voiceguard bench --n 100000 --out out

eval: setup
	$(BIN)/python -m voiceguard eval --split holdout

## make audit INPUT=path/to/calls.jsonl
audit: setup
	$(BIN)/python -m voiceguard audit --input $(INPUT) --out out

docker-build:
	docker build -t $(IMAGE) .

docker-run: docker-build
	mkdir -p out && chmod a+rwx out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE)

docker-test: docker-build
	docker run --rm $(IMAGE) python -m pytest -p no:cacheprovider

clean:
	rm -rf out data/sample .pytest_cache .hypothesis
