# Contributing

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt ruff pre-commit
pre-commit install                      # optional
python scripts/make_standin_data.py     # synthetic tables with the Home Credit schema
```

For the real results, download the Kaggle tables into `data/raw/` (see `data/raw/README.md`) and run
`bash scripts/run_all.sh data/raw`. The PySpark parity check also needs Java 11+ and `pip install pyspark`.

## Before opening a pull request

```bash
python -m ruff check .
python -m ruff format --check .
PYTHONPATH=src python -m pytest -q
```

CI runs the same commands on Python 3.10, 3.11 and 3.12, a pipeline smoke run on stand-in data,
and the PySpark parity job.

## Ground rules

* **Never commit the Kaggle data** or row-level outputs derived from it (scored files). `.gitignore`
  excludes `data/raw/` and the scored CSVs; aggregate tables, figures and reports are fine.
* **No leakage.** Anything fitted (bins, caps, models) is fitted on the development sample only;
  the holdout is used for reporting.
* **Bureau logic has two implementations.** A change in `features.py` needs the matching change in
  `spark_features.py`; `tests/test_spark_parity.py` holds them equal.
* **Scorecard characteristics stay explainable**: monotonic WoE, negative coefficients, p < 0.05.
* **Report what moved.** If a change moves a reported number, re-run the pipeline and update
  `README.md` and `reports/` in the same pull request.
* Style: ruff (line length 120), type hints on public functions.
