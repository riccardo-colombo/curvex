#!/usr/bin/env bash
# Linux / macOS launcher: creates a virtual environment on first run, then starts Curvex.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "First run: creating the Python environment..."
    python3 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
fi
exec .venv/bin/python curvex.py "$@"
