.PHONY: setup capstone labs lint test render clean

PYTHON := uv run python

setup:
	uv sync

capstone:
	$(PYTHON) -m edge_android.capstone \
		--run-date "$$(date -u +%Y-%m-%d)" \
		--output-dir artifacts/capstone \
		--report-md reports/latest-release-gate.qmd \
		--force

labs:
	$(PYTHON) labs/lab01_roofline_and_graph_fusion.py
	$(PYTHON) labs/lab03_quantization_smoothquant_ort.py
	$(PYTHON) labs/lab05_slm_kv_cache_and_memory.py
	$(PYTHON) labs/lab07_release_gate_and_android_audit.py

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	MPLBACKEND=Agg uv run pytest -v

render:
	QUARTO_PYTHON=.venv/bin/python quarto render

clean:
	rm -rf artifacts _site .quarto .pytest_cache .ruff_cache
