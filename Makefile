.PHONY: help sync lint format format-check test check

help:
	@echo "sync          Install the locked core and development environment"
	@echo "lint          Check Python source"
	@echo "format        Format Python source"
	@echo "format-check  Check formatting"
	@echo "test          Run CPU tests"
	@echo "check         Run lint, formatting checks and tests"

sync:
	uv sync --locked

lint:
	uv run --locked ruff check .

format:
	uv run --locked ruff format .

format-check:
	uv run --locked ruff format --check .

test:
	CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked --extra prepare --extra analysis python -m unittest discover -s tests -v

check: lint format-check test
