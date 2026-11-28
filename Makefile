.PHONY: help test test-numpy-only compile smoke download clean

PY ?= python3

help:
	@echo "make test          run the full unit test suite (unittest)"
	@echo "make test-numpy-only  run tests with pandas/sklearn/xgboost/lightgbm blocked"
	@echo "make compile       byte-compile every module (syntax gate)"
	@echo "make smoke         end-to-end run on the built-in synthetic clinical dataset"
	@echo "make download      fetch every public dataset into data/raw"
	@echo "make clean         remove caches and generated figures"

test:
	$(PY) -m tests.run_tests

test-numpy-only:
	IMT_BLOCK_OPTIONAL=1 $(PY) -m tests.run_tests

compile:
	$(PY) -m compileall -q src run_experiment.py tests

smoke:
	$(PY) run_experiment.py --dataset synthetic --config configs/synthetic_smoke.yaml

download:
	$(PY) -m src.data.download --dataset all --data-dir data/raw

clean:
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
