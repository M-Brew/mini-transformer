# Activate the virtual environment first. Override defaults on the command
# line, for example: make train CONFIG=experiments/configs/layers_2.yaml

CONFIG ?= configs/baseline.yaml
PROMPT ?= She could not help thinking that 
PORT ?= 8080

.DEFAULT_GOAL := help
.PHONY: help install lint test check prepare train evaluate plot generate \
	benchmark report api docker-up docker-down clean

help: ## Show this list
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | \
		awk -F ':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install: ## Install the package with development and API dependencies
	python -m pip install -e ".[dev]"

lint: ## Run Ruff
	ruff check .

test: ## Run the tests
	python -m pytest

check: lint test ## Run lint and tests, as CI does

prepare: ## Download, clean and tokenize the corpus
	python scripts/build_corpus.py --config $(CONFIG)
	python scripts/prepare_data.py --config $(CONFIG)

train: ## Train a model (needs: prepare)
	python scripts/train.py --config $(CONFIG)

evaluate: ## Score the full validation set (needs: train)
	python scripts/evaluate.py --config $(CONFIG)

plot: ## Plot the loss curve (needs: train)
	python scripts/plot_metrics.py

generate: ## Generate text (needs: train)
	python scripts/generate.py --config $(CONFIG) --prompt "$(PROMPT)"

benchmark: ## Measure generation speed with and without the cache (needs: train)
	python scripts/benchmark_inference.py --config $(CONFIG)

report: ## Record the environment and dataset fingerprints (needs: prepare)
	python scripts/environment_report.py
	python scripts/dataset_report.py --config $(CONFIG)

api: ## Serve the model locally (needs: train)
	MODEL_CONFIG=$(CONFIG) uvicorn service.main:app --port $(PORT)

docker-up: ## Build and start the container (needs: train, API_KEY)
	docker compose up -d --build --wait

docker-down: ## Stop the container
	docker compose down

clean: ## Remove caches (keeps data and trained models)
	rm -rf .pytest_cache .ruff_cache build dist
