.PHONY: check lint type test
check: lint type test
lint:
	ruff check src tests benchmarks
type:
	mypy src
test:
	pytest
