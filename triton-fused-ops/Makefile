.PHONY: install test bench clean

install:
	pip install -e ".[dev]"

test:
	pytest -v

bench:
	python -m src.bench.roofline

clean:
	rm -rf build dist *.egg-info .pytest_cache roofline_results.png
	find . -type d -name "__pycache__" -exec rm -rf {} +
