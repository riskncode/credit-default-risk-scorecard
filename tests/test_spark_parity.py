"""PySpark and pandas bureau features must agree column by column."""

import numpy as np
import pytest

pyspark = pytest.importorskip("pyspark")

from credit_risk.features import bureau_balance_per_loan, bureau_features  # noqa: E402
from credit_risk.spark_features import bureau_balance_per_loan_spark, bureau_features_spark  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    s = SparkSession.builder.master("local[2]").appName("parity").config("spark.ui.enabled", "false").getOrCreate()
    yield s
    s.stop()


def test_bureau_features_match(spark, tiny_tables):
    bureau, bb = tiny_tables["bureau"], tiny_tables["bureau_balance"]
    pdf = bureau_features(bureau, bureau_balance_per_loan(bb)).set_index("SK_ID_CURR").sort_index()
    sdf = bureau_features_spark(spark.createDataFrame(bureau), bureau_balance_per_loan_spark(spark.createDataFrame(bb)))
    sdf = sdf.toPandas().set_index("SK_ID_CURR").sort_index()
    for col in pdf.columns:
        a = pdf[col].astype(float).to_numpy()
        b = sdf.loc[pdf.index, col].astype(float).to_numpy()
        np.testing.assert_allclose(a, b, rtol=1e-9, equal_nan=True, err_msg=col)
