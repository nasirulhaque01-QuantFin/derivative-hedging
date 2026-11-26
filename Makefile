PYTHON ?= python

.PHONY: test smoke benchmark reports

test:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) scripts/run_conference_benchmark.py --seeds 1 --episodes 60 --validation-paths 100 --test-paths 100 --output output/conference_smoke

benchmark:
	$(PYTHON) scripts/run_conference_benchmark.py --seeds 5 --episodes 1800 --validation-paths 3000 --test-paths 5000

reports:
	$(PYTHON) scripts/build_conference_outputs.py

