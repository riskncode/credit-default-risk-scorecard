"""Compare PySpark and pandas bureau features on a full data directory.

Usage: python scripts/spark_parity_check.py data/raw
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from credit_risk.features import bureau_balance_per_loan, bureau_features  # noqa: E402
from credit_risk.spark_features import bureau_balance_per_loan_spark, bureau_features_spark  # noqa: E402

d = Path(sys.argv[1])
spark = (
    SparkSession.builder.master("local[*]")
    .config("spark.driver.memory", "6g")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)
bureau = pd.read_csv(d / "bureau.csv")
bb = pd.read_csv(d / "bureau_balance.csv", dtype={"STATUS": str})
bb = bb[bb["SK_ID_BUREAU"].isin(set(bureau["SK_ID_BUREAU"]))]
pdf = bureau_features(bureau, bureau_balance_per_loan(bb)).set_index("SK_ID_CURR").sort_index()
sb = spark.read.csv(str(d / "bureau.csv"), header=True, inferSchema=True)
sbb = spark.read.csv(str(d / "bureau_balance.csv"), header=True, inferSchema=True).withColumn(
    "STATUS", F.col("STATUS").cast("string")
)
sdf = bureau_features_spark(sb, bureau_balance_per_loan_spark(sbb)).toPandas().set_index("SK_ID_CURR").sort_index()
worst = max(
    np.nanmax(
        np.abs(pdf[c].astype(float).to_numpy() - sdf.loc[pdf.index, c].astype(float).to_numpy())
        / np.maximum(1, np.abs(pdf[c].astype(float).to_numpy())),
        initial=0,
    )
    for c in pdf.columns
)
nan_match = all((pdf[c].isna().to_numpy() == sdf.loc[pdf.index, c].isna().to_numpy()).all() for c in pdf.columns)
print(
    f"applicants {len(pdf):,}, columns {pdf.shape[1]}, max relative diff {worst:.2e}, "
    f"missing pattern identical: {nan_match}"
)
spark.stop()
