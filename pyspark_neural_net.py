"""
pyspark_neural_net.py
Trains a PySpark MultilayerPerceptronClassifier on the Traffic dataset
using normal, over-sampled, and under-sampled training data.
"""

from pyspark.sql import SparkSession
from pyspark.ml.classification import MultilayerPerceptronClassifier
from pyspark.ml.feature import MinMaxScaler
from pyspark_utils import compute_metrics, oversample_spark, undersample_spark
from data_preparation import get_pyspark_data


def run_pyspark_nn(spark, filepath: str):
    data, valid, assembler = get_pyspark_data(spark, filepath)

    # Scale features
    scaler  = MinMaxScaler(inputCol="features", outputCol="scaledfeatures")
    sm      = scaler.fit(data)
    sdata   = sm.transform(data)

    # Rename columns to match MultilayerPerceptronClassifier expectations
    train_nn = (sdata["scaledfeatures", "Actuals"]
                .withColumnRenamed("scaledfeatures", "features")
                .withColumnRenamed("Actuals", "label"))

    valid_scaled = (sm.transform(valid)["scaledfeatures", "Actuals"]
                    .withColumnRenamed("scaledfeatures", "features")
                    .withColumnRenamed("Actuals", "label"))

    layers = [4, 6, 3, 8, 4]
    mpc = MultilayerPerceptronClassifier(layers=layers, maxIter=200)

    # Normal sampling
    print("=== PySpark Neural Net - Normal Sampling ===")
    model = mpc.fit(train_nn)
    compute_metrics(model.transform(valid_scaled), label_col="label")

    # Over-sampling
    print("=== PySpark Neural Net - Over Sampling ===")
    OS_train = oversample_spark(train_nn, label_col="label")
    model = mpc.fit(OS_train)
    compute_metrics(model.transform(valid_scaled), label_col="label")

    # Under-sampling
    print("=== PySpark Neural Net - Under Sampling ===")
    US_train = undersample_spark(train_nn, label_col="label")
    model = mpc.fit(US_train)
    compute_metrics(model.transform(valid_scaled), label_col="label")


if __name__ == "__main__":
    spark = SparkSession.builder.appName("NN_Traffic").getOrCreate()
    run_pyspark_nn(spark, "data/Traffic.csv")
    spark.stop()
