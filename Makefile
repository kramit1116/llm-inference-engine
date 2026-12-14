.PHONY: check lint type test
check: lint type test
lint:
	ruff check src tests benchmarks scripts kaggle
type:
	mypy src
test:
	pytest
