.PHONY: install run test lint docker-build clean help

PYTHON     := python3
PIP        := pip
IMAGE_NAME := aether-worker-pool
IMAGE_TAG  := latest

##@ General

help: ## Display this help message
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n"} /^[a-zA-Z_0-9-]+:.*?##/ { printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

##@ Development

install: ## Install runtime and dev dependencies
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements-dev.txt

run: ## Start the worker pool (requires ANTHROPIC_API_KEY and REDIS_URL)
	$(PYTHON) main.py

##@ Testing

test: ## Run the full test suite with coverage
	pytest tests/ \
		--asyncio-mode=auto \
		--cov=. \
		--cov-report=term-missing \
		--cov-report=xml:coverage.xml \
		--cov-omit="tests/*,*/__init__.py" \
		-v

test-fast: ## Run tests without coverage (faster)
	pytest tests/ --asyncio-mode=auto -v

##@ Docker

docker-build: ## Build the Docker image
	docker build -t $(IMAGE_NAME):$(IMAGE_TAG) .

docker-run: ## Run the Docker container (requires .env file)
	docker run --rm \
		--env-file .env \
		--name $(IMAGE_NAME) \
		$(IMAGE_NAME):$(IMAGE_TAG)

##@ Cleanup

clean: ## Remove build artifacts and caches
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "coverage.xml" -delete
	find . -type d -name "htmlcov" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
