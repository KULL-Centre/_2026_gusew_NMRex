#!/usr/bin/env bash
# Run the whole pipeline with the example config.
# Run from the repo root
set -e

python -m cpmgld fes       example.py
python -m cpmgld run       example.py
python -m cpmgld check     example.py
python -m cpmgld prescreen example.py
python -m cpmgld fit       example.py
python -m cpmgld plot      example.py