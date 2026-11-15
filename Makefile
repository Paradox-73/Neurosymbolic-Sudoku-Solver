PY ?= .venv/bin/python

.PHONY: test trace demo evaluate train clean

test:
	$(PY) -m pytest -q tests

trace:
	$(PY) scripts/trace_lecture_examples.py

demo:
	$(PY) scripts/demo.py --noise 0.4

evaluate:
	$(PY) scripts/evaluate.py --quick

train:
	$(PY) scripts/train_cnn.py

clean:
	find src scripts tests -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
