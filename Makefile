.PHONY: help install test build run analyze all clean

help:
	@echo "Targets:"
	@echo "  install   - pip install -r requirements.txt"
	@echo "  test      - run pytest"
	@echo "  build     - build the FAISS vector store from the knowledge base"
	@echo "  run       - run the experiment (3 LLMs x 12 questions)"
	@echo "  analyze   - produce plots and the markdown report"
	@echo "  all       - build + run + analyze"
	@echo "  clean     - remove caches, results, and the vector store"

install:
	pip install -r requirements.txt

test:
	pytest -q tests/

build:
	python src/build_kb.py

run:
	python src/run_experiment.py

analyze:
	python src/analyze_results.py

all: build run analyze

clean:
	rm -rf results/*.png results/*.json results/*.md
	rm -rf vector_store/
	rm -rf src/__pycache__ tests/__pycache__ .pytest_cache
	find . -name "*.pyc" -delete
	@echo "✅  Clean."
