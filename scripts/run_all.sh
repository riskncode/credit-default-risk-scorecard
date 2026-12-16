#!/usr/bin/env bash
# Full run: tests -> pipeline on the Kaggle data -> walkthrough notebook. Run from the project root.
set -euo pipefail
DATA=${1:-data/raw}
export PYTHONPATH=src
python -m pytest -q --junitxml=outputs/test_results.xml
python -W ignore -m credit_risk.pipeline --data-dir "$DATA" --out-dir outputs --label "Home Credit Default Risk (Kaggle)" | tee outputs/run_log.txt
python scripts/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/credit_risk_walkthrough.ipynb --ExecutePreprocessor.timeout=3600
