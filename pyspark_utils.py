"""
pyspark_utils.py
Shared helper functions for PySpark model evaluation and class rebalancing.
"""

from pyspark.sql.functions import col, explode, array, lit


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(predictions_df, label_col="Actuals", pred_col="prediction"):
    """
    Print per-class and overall accuracy, precision, recall, and specificity
    from a PySpark predictions DataFrame.
    """
    class_labels = (
        predictions_df.select(label_col)
        .distinct()
        .rdd.flatMap(lambda x: x)
        .collect()
    )

    tp = {l: predictions_df.filter((col(label_col)==l) & (col(pred_col)==l)).count() for l in class_labels}
    fp = {l: predictions_df.filter((col(label_col)!=l) & (col(pred_col)==l)).count() for l in class_labels}
    tn = {l: predictions_df.filter((col(label_col)!=l) & (col(pred_col)!=l)).count() for l in class_labels}
    fn = {l: predictions_df.filter((col(label_col)==l) & (col(pred_col)!=l)).count() for l in class_labels}

    overall_tp = sum(tp.values())
    overall_fp = sum(fp.values())
    overall_tn = sum(tn.values())
    overall_fn = sum(fn.values())
    overall_acc = (overall_tp + overall_tn) / (overall_tp + overall_tn + overall_fp + overall_fn) * 100
    print(f"Overall Accuracy: {round(overall_acc, 2)}%\n")

    for l in class_labels:
        precision    = round(tp[l] / (tp[l] + fp[l]) * 100, 2) if (tp[l] + fp[l]) > 0 else 0
        recall       = round(tp[l] / (tp[l] + fn[l]) * 100, 2) if (tp[l] + fn[l]) > 0 else 0
        specificity  = round(tn[l] / (tn[l] + fp[l]) * 100, 2) if (tn[l] + fp[l]) > 0 else 0
        print(f"Class {l}:  Precision={precision}%  Recall={recall}%  Specificity={specificity}%")
        print(f"          TP={tp[l]}  FP={fp[l]}  TN={tn[l]}  FN={fn[l]}\n")


# ── Resampling ────────────────────────────────────────────────────────────────

def oversample_spark(train_df, label_col="Actuals"):
    """Oversample minority classes to match the majority class count."""
    class_counts  = {row[label_col]: row["count"] for row in train_df.groupBy(label_col).count().collect()}
    majority_label = max(class_counts, key=class_counts.get)
    majority_count = class_counts[majority_label]
    majority_df    = train_df.filter(col(label_col) == majority_label)

    parts = [majority_df]
    for label, count in class_counts.items():
        if label == majority_label:
            continue
        ratio    = int(majority_count / count)
        minority = train_df.filter(col(label_col) == label)
        oversampled = minority.withColumn(
            "dummy", explode(array([lit(x) for x in range(ratio)]))
        ).drop("dummy")
        parts.append(oversampled)

    result = parts[0]
    for df in parts[1:]:
        result = result.unionAll(df)
    return result


def undersample_spark(train_df, label_col="Actuals"):
    """Undersample majority classes down to the minority class count."""
    class_counts  = {row[label_col]: row["count"] for row in train_df.groupBy(label_col).count().collect()}
    minority_label = min(class_counts, key=class_counts.get)
    minority_count = class_counts[minority_label]
    minority_df    = train_df.filter(col(label_col) == minority_label)

    parts = [minority_df]
    for label, count in class_counts.items():
        if label == minority_label:
            continue
        fraction   = minority_count / count
        sampled_df = train_df.filter(col(label_col) == label).sample(False, fraction)
        parts.append(sampled_df)

    result = parts[0]
    for df in parts[1:]:
        result = result.unionAll(df)
    return result
