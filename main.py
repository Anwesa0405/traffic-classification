"""
main.py
Entry point — runs all sklearn and PySpark experiments end-to-end.
Pass --sklearn-only or --pyspark-only to run a subset.
"""

import argparse
from data_preparation import load_and_clean, get_sklearn_splits
from sklearn_models import run_bagging, run_boosting, run_random_forest
from sklearn_neural_net import run_sklearn_nn


def main(args):
    DATA_PATH = "data/Traffic.csv"

    if args.sklearn_only or not args.pyspark_only:
        print("\n" + "="*60)
        print("SKLEARN EXPERIMENTS")
        print("="*60)
        traf = load_and_clean(DATA_PATH)
        train_X, valid_X, train_y, valid_y, \
            X_OV, y_OV, X_US, y_US = get_sklearn_splits(traf)

        run_bagging(train_X, valid_X, train_y, valid_y, X_OV, y_OV, X_US, y_US)
        run_boosting(train_X, valid_X, train_y, valid_y, X_OV, y_OV, X_US, y_US)
        run_random_forest(train_X, valid_X, train_y, valid_y, X_OV, y_OV, X_US, y_US)
        run_sklearn_nn(train_X, valid_X, train_y, valid_y)

    if args.pyspark_only or not args.sklearn_only:
        print("\n" + "="*60)
        print("PYSPARK EXPERIMENTS")
        print("="*60)
        from pyspark.sql import SparkSession
        from pyspark_random_forest import run_pyspark_rf
        from pyspark_neural_net import run_pyspark_nn

        spark = SparkSession.builder.appName("TrafficClassification").getOrCreate()
        run_pyspark_rf(spark, DATA_PATH)
        run_pyspark_nn(spark, DATA_PATH)
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Traffic Classification Experiments")
    parser.add_argument("--sklearn-only",  action="store_true",
                        help="Run only sklearn models")
    parser.add_argument("--pyspark-only",  action="store_true",
                        help="Run only PySpark models")
    main(parser.parse_args())
