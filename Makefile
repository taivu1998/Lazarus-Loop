.PHONY: install install-dev verify test clean clean-all data train evaluate all help

# Default target - show help
help:
	@echo "Lazarus Loop - Makefile Commands"
	@echo "================================="
	@echo ""
	@echo "Setup:"
	@echo "  make install      Install core dependencies"
	@echo "  make install-dev  Install with development tools"
	@echo "  make verify       Verify installation and environment"
	@echo "  make test         Run the regression test suite"
	@echo ""
	@echo "Pipeline:"
	@echo "  make data         Generate training data (Day 1)"
	@echo "  make train        Train the model (Day 2)"
	@echo "  make evaluate     Evaluate the model (Day 3)"
	@echo "  make all          Run full pipeline (data -> train -> evaluate)"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean        Remove temporary files"
	@echo "  make clean-all    Remove all generated files (data, checkpoints)"
	@echo ""
	@echo "Quick Start:"
	@echo "  1. make install"
	@echo "  2. make verify"
	@echo "  3. export OPENAI_API_KEY='sk-...'"
	@echo "  4. make all"

# Install core dependencies
install:
	pip install --upgrade pip
	pip install -r requirements.txt
	@echo ""
	@echo "Installation complete! Run 'make verify' to check your setup."

# Install with development tools
install-dev: install
	pip install pytest black isort mypy

# Verify installation and environment
verify:
	python scripts/verify_setup.py

# Run the regression test suite
test:
	python -m unittest discover -s tests -p "test_*.py"

# Clean temporary files (keeps data and checkpoints)
clean:
	rm -rf logs/ __pycache__ src/__pycache__ scripts/__pycache__
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

# Clean everything including data and checkpoints
clean-all: clean
	rm -rf data/processed/* checkpoints/ wandb/
	@echo "Cleaned all generated files."

# Generate training data (Day 1)
# Requires OPENAI_API_KEY environment variable
data:
	@if [ -z "$$OPENAI_API_KEY" ]; then \
		echo "Error: OPENAI_API_KEY not set"; \
		echo ""; \
		echo "Set it with:"; \
		echo "  export OPENAI_API_KEY='sk-...'"; \
		echo ""; \
		exit 1; \
	fi
	@echo "Starting data generation (this may take a while)..."
	python scripts/generate_traces.py --config configs/config.yaml

# Train the model (Day 2)
train:
	@if [ ! -f "data/processed/lazarus_traces.json" ]; then \
		echo "Error: Training data not found."; \
		echo "Run 'make data' first to generate training data."; \
		exit 1; \
	fi
	@echo "Starting training..."
	python scripts/train.py --config configs/config.yaml

# Evaluate the model (Day 3)
evaluate:
	@if [ ! -d "checkpoints/final_model" ]; then \
		echo "Error: Trained model not found."; \
		echo "Run 'make train' first to train the model."; \
		exit 1; \
	fi
	@echo "Starting evaluation..."
	python scripts/evaluate.py --config configs/config.yaml

# Run the full pipeline
all: data train evaluate
	@echo ""
	@echo "================================="
	@echo "Pipeline complete!"
	@echo "================================="
	@echo "Results saved to: logs/evaluation_results.json"
