.PHONY: help install install-gpu test lint validate check mutation smoke reproduce base gated ablations noise-floor diagnose clean

help:               ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install:            ## CPU: package + dev tools (tests, validation, CPU smoke run)
	pip install -e ".[dev]"

install-gpu:        ## GPU: everything needed to train
	pip install -e ".[train,dev]"

test:               ## CPU test suite, no model download
	python -m pytest

lint:               ## ruff
	ruff check src tests tools

validate:           ## reward properties + GRPO math checks (CPU, seconds)
	grpo validate

check:              ## full pipeline on the tiny CPU model (seconds; numbers meaningless)
	grpo run configs/cpu_smoke.yaml

mutation:           ## reintroduce every historical bug; the suite must fail for each (~40 min)
	python tools/mutation_test.py

smoke:              ## GPU, a few minutes: every stage on the real model
	grpo run configs/smoke.yaml

diagnose:           ## GPU, ~20 min: model commit, sampling gap, step speed, decoding effect
	grpo diagnose configs/run6.yaml

reproduce:          ## GPU: the first reported run (Run 6), known flaws included
	grpo run configs/run6.yaml

base:               ## GPU: the current method (configs/base.yaml)
	grpo run configs/base.yaml

gated:              ## GPU: correctness pays only in the required format (configs/gated.yaml)
	grpo run configs/gated.yaml

ablations:          ## GPU: base + reward and lambda ablations, then a summary table
	grpo sweep configs/base.yaml configs/ablations/*.yaml --no-probes

noise-floor:        ## GPU: base under 3 training seeds; the spread is the noise floor
	grpo sweep configs/base.yaml --seeds 1 2 3 --no-probes

clean:              ## delete results, builds and caches
	rm -rf results build dist .pytest_cache .ruff_cache src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
