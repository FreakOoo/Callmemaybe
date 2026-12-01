PY = uv run python

.PHONY: install run debug clean lint lint-strict test flamegraph

install:
	uv sync

run:
	$(PY) -m src

debug:
	$(PY) -m pdb -m src

clean:
	find . -name "__pycache__" -type d -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache data/output

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

test:
	$(PY) -m unittest discover -s tests

flamegraph:
	mkdir -p docs
	uv run --with py-spy py-spy record --format flamegraph --rate 50 \
		-o docs/flamegraph.svg -- python -m src --output /dev/null
