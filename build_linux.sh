#!/usr/bin/env bash
# Builds a standalone Linux app in dist/Curvex/ (run ./run_curvex.sh once first).
set -e
cd "$(dirname "$0")"
.venv/bin/python -m pip install pyinstaller
.venv/bin/python -m PyInstaller --noconfirm --windowed --name Curvex --collect-all OpenImageIO \
    --add-data "fonts:fonts" --add-data "assets:assets" curvex.py
echo "Done: dist/Curvex/Curvex"
