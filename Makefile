IMAGE ?= yubi-bond-engine:1.0.0
PY ?= python3.11

.PHONY: run build test bench local-install local-run local-test clean

## One command: build the image and run pricing + 100k-bond benchmark end to end
run: build
	docker run --rm $(IMAGE)

build:
	docker build -t $(IMAGE) .

## Full test suite (unit, edge-case, property-based invariants, QuantLib parity)
test: build
	docker run --rm --entrypoint python $(IMAGE) -m pytest

bench: build
	docker run --rm $(IMAGE) bench --n 100000

## Without Docker (needs Python 3.11)
local-install:
	$(PY) -m venv .venv && .venv/bin/pip install --require-hashes --no-deps -r requirements.lock

local-run:
	PYTHONPATH=src .venv/bin/python -m bondengine

local-test:
	PYTHONPATH=src .venv/bin/python -m pytest

clean:
	rm -rf out .venv
