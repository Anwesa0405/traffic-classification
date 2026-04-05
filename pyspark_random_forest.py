"""
pyspark_random_forest.py
Trains a PySpark RandomForestClassifier on the Traffic dataset using
normal, over-sampled, and under-sampled training data.
"""

from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassifier
from pyspark_utils import compute_metrics, oversample_spark, undersample_spark
from data_preparation import get_pyspark_data


def run_pyspark_rf(spark, filepath: str):
    data, valid, assembler = get_pyspark_data(spark, filepath)

    rf = RandomForestClassifier(
        labelCol="Actuals", featuresCol="features",
        numTrees=40, maxDepth=10
    )

    # Normal sampling
    print("=== PySpark RF - Normal Sampling ===")
    df_orig = data["features", "Actuals"]
    orig_model = rf.fit(df_orig)
    compute_metrics(orig_model.transform(valid))

    # Over-sampling
    print("=== PySpark RF - Over Sampling ===")
    OS_data = oversample_spark(data["features", "Actuals"], label_col="Actuals")
    os_model = rf.fit(OS_data)
    compute_metrics(os_model.transform(valid))

    # Under-sampling
    print("=== PySpark RF - Under Sampling ===")
    US_data = undersample_spark(data["features", "Actuals"], label_col="Actuals")
    us_model = rf.fit(US_data)
    compute_metrics(us_model.transform(valid))


if __name__ == "__main__":
    spark = SparkSession.builder.appName("RF_Traffic").getOrCreate()
    run_pyspark_rf(spark, "data/Traffic.csv")
    spark.stop()
