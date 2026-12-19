#!/usr/bin/env bash
# Run the whole pipeline with the example config.
# Run from the repo root
set -e

python -m cpmgld fes       scripts/example.py
python -m cpmgld run       scripts/example.py
python -m cpmgld check     scripts/example.py
python -m cpmgld prescreen scripts/example.py
python -m cpmgld fit       scripts/example.py
python -m cpmgld plot      scripts/example.py