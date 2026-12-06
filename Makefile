.PHONY: sync test lint check protocol-hash smoke-block1 run-block1 fetch-block2 run-block2

DATA_DIR ?= data/numerai
OUT_DIR ?= results/block1
BLOCK2_DATA_DIR ?= data/block2
BLOCK2_OUT_DIR ?= results/block2

sync:
	uv sync --extra dev --python 3.11

test:
	uv run pytest

lint:
	uv run ruff check src scripts tests

check: lint test

protocol-hash:
	uv run python scripts/verify_protocol_hash.py --data-dir "$(DATA_DIR)"

smoke-block1:
	uv run python scripts/run_block1_numerai.py --mode smoke --data-dir "$(DATA_DIR)" --out-dir "$(OUT_DIR)/smoke"

run-block1:
	uv run python scripts/run_block1_numerai.py --mode full --data-dir "$(DATA_DIR)" --out-dir "$(OUT_DIR)/full" --era-stride 8 --n-jobs 4 --resume

fetch-block2:
	uv run python scripts/fetch_block2_data.py --data-dir "$(BLOCK2_DATA_DIR)" --manifest-out "$(BLOCK2_OUT_DIR)/data_manifest.json"

run-block2:
	uv run python scripts/run_block2_factors.py --data-dir "$(BLOCK2_DATA_DIR)" --out-dir "$(BLOCK2_OUT_DIR)"
