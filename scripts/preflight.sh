#!/usr/bin/env bash
# CPU-only preflight. Called with bash scripts/preflight.sh after installing dependencies.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
python -m repro check --forward
python -m unittest discover -s tests -v
python -m repro plan --group pilot

