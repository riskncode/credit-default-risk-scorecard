"""PySpark version of the bureau feature pipeline (for Databricks / Spark clusters).

Produces the same BUR_* and BB_* columns as ``features.bureau_features`` so the scoring
code is unchanged; ``tests/test_spark_parity.py`` checks the two agree on every column.
At full Home Credit scale (27M monthly rows) this is the step worth distributing.

    spark = SparkSession.builder.getOrCreate()          # on Databricks: already defined
    bb = spark.read.csv(".../bureau_balance.csv", header=True, inferSchema=True)
    bureau = spark.read.csv(".../bureau.csv", header=True, inferSchema=True)
    feats = bureau_features_spark(bureau, bureau_balance_per_loan_spark(bb))
    feats.write.mode("overwrite").saveAsTable("risk.bureau_features")   # Delta table on Databricks
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def _dpd():
    """STATUS -> DPD bucket: C/0 -> 0, X -> null, 1..5 -> 1..5 (same mapping as features.DPD_MAP)."""
    return (
        F.when(F.col("STATUS").isin("C", "0"), F.lit(0))
        .when(F.col("STATUS") == "X", F.lit(None))
        .otherwise(F.col("STATUS").cast("int"))
    )


def bureau_balance_per_loan_spark(bb: DataFrame) -> DataFrame:
    df = _nan_to_null(bb).withColumn("DPD", _dpd().cast("double"))
    return df.groupBy("SK_ID_BUREAU").agg(
        F.count(F.lit(1)).alias("BB_MONTHS"),
        F.max("DPD").alias("BB_WORST_DPD"),
        F.sum(F.when(F.col("DPD") >= 1, 1).otherwise(0)).alias("BB_DPD_MONTHS"),
        F.sum(F.when(F.col("DPD") >= 2, 1).otherwise(0)).alias("BB_DPD30_MONTHS"),
        F.max(F.when(F.col("MONTHS_BALANCE") >= -12, F.col("DPD"))).alias("BB_WORST_DPD_12M"),
        F.max(F.when(F.col("DPD") >= 1, F.col("MONTHS_BALANCE"))).alias("BB_LAST_DPD_MONTH"),
    )


def _nan_to_null(df: DataFrame) -> DataFrame:
    """Spark keeps float NaN distinct from null and orders NaN above every number, so max() would return NaN.
    Frames built from pandas carry NaN for missing values; turn them into nulls to match pandas semantics."""
    floats = [f.name for f in df.schema.fields if f.dataType.typeName() in ("double", "float")]
    for c in floats:
        df = df.withColumn(c, F.when(F.isnan(F.col(c)), F.lit(None)).otherwise(F.col(c)))
    return df


def _div(a, b):
    return F.when((b.isNull()) | (b == 0), F.lit(None)).otherwise(a / b)


def bureau_features_spark(bureau: DataFrame, bb_loan: DataFrame | None = None) -> DataFrame:
    bureau = _nan_to_null(bureau)
    active = F.col("CREDIT_ACTIVE") == "Active"
    cc = F.col("CREDIT_TYPE") == "Credit card"
    flag = lambda c: F.sum(F.when(c, 1).otherwise(0))
    f = bureau.groupBy("SK_ID_CURR").agg(
        F.count(F.lit(1)).alias("BUR_N_LOANS"),
        flag(active).alias("BUR_N_ACTIVE"),
        flag(F.col("CREDIT_ACTIVE") == "Closed").alias("BUR_N_CLOSED"),
        flag(F.col("CREDIT_ACTIVE").isin("Bad debt", "Sold")).alias("BUR_N_BAD_DEBT_OR_SOLD"),
        flag(F.col("DAYS_CREDIT") >= -365).alias("BUR_N_LOANS_LAST_1Y"),
        F.countDistinct("CREDIT_TYPE").alias("BUR_N_CREDIT_TYPES"),
        flag(cc).alias("BUR_N_CREDIT_CARDS"),
        flag(F.coalesce(F.col("CREDIT_DAY_OVERDUE"), F.lit(0)) > 0).alias("BUR_N_OVERDUE_NOW"),
        (-F.max("DAYS_CREDIT")).alias("BUR_DAYS_SINCE_LAST_CREDIT"),
        (-F.min("DAYS_CREDIT")).alias("BUR_DAYS_SINCE_FIRST_CREDIT"),
        F.max("CREDIT_DAY_OVERDUE").alias("BUR_MAX_DAYS_OVERDUE"),
        F.max("AMT_CREDIT_MAX_OVERDUE").alias("BUR_MAX_OVERDUE_AMT"),
        F.coalesce(F.sum("AMT_CREDIT_SUM_OVERDUE"), F.lit(0.0)).alias("BUR_OVERDUE_SUM"),
        F.coalesce(F.sum("CNT_CREDIT_PROLONG"), F.lit(0)).alias("BUR_PROLONG_SUM"),
        F.sum(F.when(active, F.col("AMT_CREDIT_SUM_DEBT"))).alias("BUR_ACTIVE_DEBT_SUM"),
        F.sum(F.when(active, F.col("AMT_CREDIT_SUM"))).alias("BUR_ACTIVE_CREDIT_SUM"),
        F.sum(F.when(active & cc, F.col("AMT_CREDIT_SUM_LIMIT"))).alias("BUR_CC_LIMIT_SUM"),
        F.sum(F.when(active & cc, F.col("AMT_CREDIT_SUM_DEBT"))).alias("BUR_CC_DEBT_SUM"),
        F.max(F.when(active, F.col("DAYS_CREDIT_ENDDATE"))).alias("BUR_DAYS_TO_LAST_ENDDATE"),
        (-F.max("DAYS_CREDIT_UPDATE")).alias("BUR_DAYS_SINCE_UPDATE"),
    )
    f = (
        f.withColumn("BUR_ACTIVE_SHARE", _div(F.col("BUR_N_ACTIVE"), F.col("BUR_N_LOANS")))
        .withColumn("BUR_ACTIVE_UTILISATION", _div(F.col("BUR_ACTIVE_DEBT_SUM"), F.col("BUR_ACTIVE_CREDIT_SUM")))
        .withColumn(
            "BUR_CC_UTILISATION",
            _div(
                F.col("BUR_CC_DEBT_SUM"), F.col("BUR_CC_LIMIT_SUM") + F.coalesce(F.col("BUR_CC_DEBT_SUM"), F.lit(0.0))
            ),
        )
    )
    if bb_loan is not None:
        m = bureau.select("SK_ID_CURR", "SK_ID_BUREAU").join(bb_loan, "SK_ID_BUREAU", "inner")
        bbf = m.groupBy("SK_ID_CURR").agg(
            F.count(F.lit(1)).alias("BB_N_LOANS_WITH_HISTORY"),
            F.max("BB_WORST_DPD").alias("BB_WORST_DPD_EVER"),
            F.max("BB_WORST_DPD_12M").alias("BB_WORST_DPD_12M"),
            (F.sum("BB_DPD_MONTHS") / F.sum("BB_MONTHS")).alias("BB_DPD_MONTH_SHARE"),
            F.sum(F.when(F.col("BB_DPD30_MONTHS") > 0, 1).otherwise(0)).alias("BB_N_LOANS_EVER_DPD30"),
            (-F.max("BB_LAST_DPD_MONTH")).alias("BB_MONTHS_SINCE_LAST_DPD"),
        )
        f = f.join(bbf, "SK_ID_CURR", "left")
    return f
