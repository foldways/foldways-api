.PHONY: install install-dev setup deploy format typecheck test openapi release

export UV_FROZEN := 1

install:
	uv sync

install-dev:
	uv sync --extra dev

setup:
	uv run modal run setup_artifacts.py

deploy:
	uv run modal deploy app.py

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run pyright

test:
	uv run pytest

openapi:
	uv run python -m scripts.make_openapi

# Bump the version, commit, tag and push. BUMP is patch, minor or major.
release:
	uv run python -m scripts.make_release $(BUMP)
