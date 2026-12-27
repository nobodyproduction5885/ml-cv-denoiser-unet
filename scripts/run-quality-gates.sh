#!/usr/bin/env bash
set -euo pipefail

ruff format --check .
ruff check .
mypy --config-file pyproject.toml utils/config_schema.py utils/config_manager.py utils/optim_scheduler.py
mkdir -p reports
if pytest --help | grep -q -- '--cov'; then
  pytest \
    --cov=denoisy_image \
    --cov=utils \
    --cov-report=term \
    --cov-report=xml:reports/coverage.xml \
    --cov-fail-under=85
else
  pytest
fi
if command -v bandit >/dev/null 2>&1; then
  bandit -q -r denoisy_image
else
  echo "bandit not available; skipping" >&2
fi
pip-audit -r requirements-dev.txt || true
