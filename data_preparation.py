"""
data_preparation.py
Loads and prepares the Traffic dataset for sklearn and PySpark pipelines.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


def load_and_clean(filepath: str) -> pd.DataFrame:
    """Load Traffic.csv and drop unused columns."""
    traf = pd.read_csv(filepath)
    traf = traf.drop(columns=["Time", "Date", "Day of the week", "Total"])
    return traf


def get_sklearn_splits(traf: pd.DataFrame, test_size: float = 0.2, random_state: int = 0):
    """Return train/validation splits plus SMOTE and under-sampled variants."""
    X = traf[["CarCount", "BikeCount", "BusCount", "TruckCount"]]
    y = traf["Traffic Situation"]

    train_X, valid_X, train_y, valid_y = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    ov = SMOTE()
    ud = RandomUnderSampler()
    X_train_OV, y_train_OV = ov.fit_resample(train_X, train_y)
    X_train_US, y_train_US = ud.fit_resample(train_X, train_y)

    print("Over-sampled class distribution:")
    print(y_train_OV.value_counts())
    print("\nUnder-sampled class distribution:")
    print(y_train_US.value_counts())

    return train_X, valid_X, train_y, valid_y, X_train_OV, y_train_OV, X_train_US, y_train_US


def get_pyspark_data(spark, filepath: str):
    """Load and prepare data for PySpark pipelines."""
    from pyspark.ml.feature import StringIndexer, VectorAssembler

    traf = spark.read.csv(filepath, header=True, inferSchema=True)
    traf1 = traf.withColumnRenamed("Traffic Situation", "label")

    indexer = StringIndexer(inputCol="label", outputCol="Actuals")
    df = indexer.fit(traf1).transform(traf1)

    assembler = VectorAssembler(
        inputCols=["CarCount", "BikeCount", "TruckCount", "BusCount"],
        outputCol="features"
    )
    train, valid = df.randomSplit([0.8, 0.2])
    data = assembler.transform(train)
    valid = assembler.transform(valid)
    valid = valid["features", "Actuals"]

    return data, valid, assembler
