#!/usr/bin/env bash
# Run all three experiments, then draw every paper figure and print the tables.
# Run from the repository root:  bash scripts/reproduce_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

python -m experiments.manufacturing.run
python -m experiments.portfolio.run
python -m experiments.fraud.run
python -m scripts.make_figures
python -m scripts.print_tables
