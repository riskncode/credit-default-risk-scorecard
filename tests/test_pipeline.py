"""End-to-end smoke test on a small stand-in dataset."""

import json

import make_standin_data
import pandas as pd

from credit_risk.pipeline import run


def test_pipeline_end_to_end(tmp_path):
    data = tmp_path / "data"
    make_standin_data.main(data, 4000)
    out = tmp_path / "outputs"
    ctx = run(data, out, label="stand-in test", report=True)
    perf = pd.read_csv(out / "tables" / "model_performance.csv").set_index("model")
    assert perf.loc["Logistic scorecard", "gini"] > 0.2
    assert perf.loc["LightGBM", "gini"] > 0.2
    assert (out / "tables" / "dq_register.csv").exists()
    assert (out / "tables" / "scorecard_points.csv").exists()
    assert (tmp_path / "reports" / "model_report.md").exists()
    assert json.loads((out / "run_metadata.json").read_text())["n_applications"] == 4000
    assert len(ctx["sc"].features) >= 3
