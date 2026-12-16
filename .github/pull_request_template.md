## What and why

<!-- One paragraph: the change and the reason for it. -->

## Verification

- [ ] `python -m ruff check .` and `python -m ruff format --check .` pass
- [ ] `python -m pytest -q` passes
- [ ] Changes to `features.py` bureau logic have the matching change in `spark_features.py` (`tests/test_spark_parity.py`)
- [ ] If reported numbers moved: pipeline re-run on the Kaggle data, and `README.md` and `reports/` updated

## Results

<!-- Before / after holdout Gini, KS, calibration or PSI for anything that changes the models. -->
