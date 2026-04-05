"""
sklearn_models.py
Trains and evaluates Bagging, Boosting (AdaBoost), and Random Forest classifiers
using sklearn — with normal, over-sampled, and under-sampled training sets.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


# ── Bagging ──────────────────────────────────────────────────────────────────

def run_bagging(train_X, valid_X, train_y, valid_y,
                X_train_OV, y_train_OV, X_train_US, y_train_US):
    """Train BaggingClassifier on all three sampling strategies."""
    BG = BaggingClassifier(DecisionTreeClassifier(random_state=1),
                           n_estimators=100, random_state=1)

    print("=== Bagging - Normal Sampling ===")
    BG.fit(train_X, train_y)
    print(classification_report(valid_y, BG.predict(valid_X)))

    print("=== Bagging - Over Sampling ===")
    BG.fit(X_train_OV, y_train_OV)
    print(classification_report(valid_y, BG.predict(valid_X)))

    print("=== Bagging - Under Sampling ===")
    BG.fit(X_train_US, y_train_US)
    print(classification_report(valid_y, BG.predict(valid_X)))


# ── Boosting (AdaBoost) ───────────────────────────────────────────────────────

def run_boosting(train_X, valid_X, train_y, valid_y,
                 X_train_OV, y_train_OV, X_train_US, y_train_US):
    """Train AdaBoostClassifier on all three sampling strategies."""
    BT = AdaBoostClassifier(DecisionTreeClassifier(random_state=1),
                            n_estimators=100, random_state=1)

    print("=== Boosting - Normal Sampling ===")
    BT.fit(train_X, train_y)
    print(classification_report(valid_y, BT.predict(valid_X)))

    print("=== Boosting - Over Sampling ===")
    BT.fit(X_train_OV, y_train_OV)
    print(classification_report(valid_y, BT.predict(valid_X)))

    print("=== Boosting - Under Sampling ===")
    BT.fit(X_train_US, y_train_US)
    print(classification_report(valid_y, BT.predict(valid_X)))


# ── Random Forest ─────────────────────────────────────────────────────────────

def run_random_forest(train_X, valid_X, train_y, valid_y,
                      X_train_OV, y_train_OV, X_train_US, y_train_US):
    """Train RandomForestClassifier and plot feature importances."""
    RF      = RandomForestClassifier(n_estimators=500, random_state=1)
    RF_OV   = RandomForestClassifier(n_estimators=500, random_state=1)
    RF_US   = RandomForestClassifier(n_estimators=500, random_state=1)

    print("=== Random Forest - Normal Sampling ===")
    RF.fit(train_X, train_y)
    print(classification_report(valid_y, RF.predict(valid_X)))
    df1 = pd.DataFrame({"Features": train_X.columns,
                        "Importance": RF.feature_importances_}).sort_values("Importance")

    print("=== Random Forest - Over Sampling ===")
    RF_OV.fit(X_train_OV, y_train_OV)
    print(classification_report(valid_y, RF_OV.predict(valid_X)))
    df2 = pd.DataFrame({"Features": X_train_OV.columns,
                        "Importance": RF_OV.feature_importances_}).sort_values("Importance")

    print("=== Random Forest - Under Sampling ===")
    RF_US.fit(X_train_US, y_train_US)
    print(classification_report(valid_y, RF_US.predict(valid_X)))
    df3 = pd.DataFrame({"Features": X_train_US.columns,
                        "Importance": RF_US.feature_importances_}).sort_values("Importance")

    # Feature importance plot
    fig, ax = plt.subplots(figsize=(10, 6))
    df1.plot(kind="barh", color="purple",  x="Features", ax=ax)
    df2.plot(kind="barh", color="cyan",    x="Features", ax=ax)
    df3.plot(kind="barh", color="hotpink", x="Features", ax=ax)
    plt.legend(["Normal Sampling", "Over Sampling", "Under Sampling"])
    plt.title("Random Forest — Feature Importances")
    plt.tight_layout()
    plt.savefig("feature_importances.png", dpi=150)
    plt.show()
    print("Feature importance plot saved to feature_importances.png")
