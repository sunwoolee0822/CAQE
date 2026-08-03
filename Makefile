.PHONY: help clean format fix all
.DEFAULT_GOAL := help

help:
	@echo "make clean"
	@echo "    Remove pyc/pycache files"
	@echo "make format"
	@echo "    Apply ruff formatting in place"
	@echo "make fix"
	@echo "    Apply ruff safe lint fixes in place"
	@echo "make all"
	@echo "    clean, then fix, then format"

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} +

format:
	# ruff format --check .
	ruff format .

fix:
	# ruff check .
	ruff check --fix .
	# ruff check --fix --show-fixes .

all: clean fix format
