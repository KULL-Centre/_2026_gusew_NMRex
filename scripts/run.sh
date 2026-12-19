#!/usr/bin/env bash
# Run the whole pipeline with the example config.
# Run from the repo root
set -e

python -m cpmgld fes       configs/example.py
python -m cpmgld run       configs/example.py
python -m cpmgld check     configs/example.py
python -m cpmgld prescreen configs/example.py
python -m cpmgld fit       configs/example.py
python -m cpmgld plot      configs/example.py