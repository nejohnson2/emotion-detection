PYTHON      ?= python3.12
VENV        := .venv
BIN         := $(VENV)/bin
PY          := $(BIN)/python

.PHONY: help setup models run demo scores test clean distclean

help:
	@echo "Targets:"
	@echo "  setup      Create .venv and install pinned dependencies"
	@echo "  models     Download the MediaPipe and HSEmotion model files"
	@echo "  run        Launch the live kiosk (default settings)"
	@echo "  demo       Launch full-screen-ish kiosk view, no FPS overlay"
	@echo "  scores     Launch with per-emotion probability bars (debugging)"
	@echo "  test       Headless pipeline self-test (no camera required)"
	@echo "  clean      Remove caches and __pycache__"
	@echo "  distclean  Also remove .venv and downloaded models"

setup: $(VENV)/.stamp

$(VENV)/.stamp: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt
	@touch $@

models: setup
	$(PY) scripts/download_models.py

run: models
	$(PY) -m emotion_detector.app

demo: models
	$(PY) -m emotion_detector.app --no-fps --max-faces 8

scores: models
	$(PY) -m emotion_detector.app --show-scores --log-level DEBUG

test: models
	$(PY) scripts/selftest.py

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	find . -name '*.pyc' -delete

distclean: clean
	rm -rf $(VENV) models
