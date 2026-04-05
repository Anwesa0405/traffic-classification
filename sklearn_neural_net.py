"""
sklearn_neural_net.py
Trains an MLPClassifier on the Traffic dataset using normal, over-sampled,
and under-sampled training data.
"""

import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


def scale_features(train_X, valid_X, feature_cols):
    """Min-max scale train and validation features."""
    scaler = MinMaxScaler()
    train_scaled = pd.DataFrame(scaler.fit_transform(train_X), columns=feature_cols)
    valid_scaled  = pd.DataFrame(scaler.transform(valid_X),    columns=feature_cols)
    return train_scaled, valid_scaled


def build_mlp():
    """Return a configured MLPClassifier."""
    return MLPClassifier(
        hidden_layer_sizes=(30, 25, 16, 13, 10, 3),
        activation="relu",
        solver="sgd",
        learning_rate="adaptive",
        learning_rate_init=0.05,
        max_iter=200,
        warm_start=True
    )


def run_sklearn_nn(train_X, valid_X, train_y, valid_y):
    """Train and evaluate MLP on all three sampling strategies."""
    feature_cols = train_X.columns.tolist()
    train_scaled, valid_scaled = scale_features(train_X, valid_X, feature_cols)

    nn = build_mlp()
    ov = SMOTE()
    ud = RandomUnderSampler()

    # Normal sampling
    print("=== Neural Net (sklearn) - Normal Sampling ===")
    model = nn.fit(train_scaled, train_y)
    preds = model.predict(valid_scaled)
    print(classification_report(valid_y, preds))
    print("Train performance (overfitting check):")
    print(classification_report(train_y, model.predict(train_scaled)))

    # Over-sampling
    print("=== Neural Net (sklearn) - Over Sampling ===")
    X_ov, y_ov = ov.fit_resample(train_scaled, train_y)
    model = nn.fit(X_ov, y_ov)
    print(classification_report(valid_y, model.predict(valid_scaled)))

    # Under-sampling
    print("=== Neural Net (sklearn) - Under Sampling ===")
    X_us, y_us = ud.fit_resample(train_scaled, train_y)
    model = nn.fit(X_us, y_us)
    print(classification_report(valid_y, model.predict(valid_scaled)))
