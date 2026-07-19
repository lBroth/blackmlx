# blackmlx — reproducible entry points. Every published number has a command.
PY ?= python
CACHE ?= 30
MODEL_120B ?= mlx-community/gpt-oss-120b-MXFP4-Q4
MODEL_235B ?= mlx-community/Qwen3-235B-A22B-Instruct-2507-4bit

.PHONY: help demo verify bench bench-120b ab clean

help:
	@echo "blackmlx targets:"
	@echo "  make demo        stream the 120B once (one-command showcase)"
	@echo "  make verify      exactness: slot-remapped gather == full gather"
	@echo "  make bench       reproducible decode/prefill/TTFT, repeats + stddev"
	@echo "  make ab          A/B the speed levers (prefetch, lane) on 80B"
	@echo "  vars: PY=$(PY) CACHE=$(CACHE)"

demo:
	$(PY) demo/blackmlx_demo.py $(MODEL_120B) --cache-gb $(CACHE)

verify:
	$(PY) demo/test_mxfp4_gather.py

bench: bench-120b

bench-120b:
	$(PY) bench/bench.py $(MODEL_120B) --cache-gb $(CACHE) \
	    --tokens 200 --repeats 5 --warmup 1 --out bench/results_120b.json

ab:
	bash bench/ab_levers.sh

clean:
	rm -rf demo/__pycache__ m1/__pycache__ m2/__pycache__ bench/__pycache__
