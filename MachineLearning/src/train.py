import os
import time
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


PROCESSED_DATA_DIR = "data/processed"
MODELS_DIR = "models"
RESULTS_DIR = "results"

TARGET_COL = "Class"


def ensure_dirs():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def load_processed_data():
    train_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train_clean.csv"))
    val_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "val_clean.csv"))
    test_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "test_clean.csv"))

    return train_df, val_df, test_df


def split_features_labels(df):
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y


def build_models():
    """
    构建多个多分类模型。

    logistic_regression、knn、svm 是课堂中讲过的算法；
    hist_gradient_boosting 是课堂外自学算法，用作重点扩展模型。
    """

    models = {
        "logistic_regression": Pipeline([
            ("scaler", RobustScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                solver="lbfgs",
                random_state=42
            ))
        ]),

        "knn": Pipeline([
            ("scaler", RobustScaler()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=7,
                weights="distance"
            ))
        ]),

        "svm": Pipeline([
            ("scaler", RobustScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                random_state=42
            ))
        ]),

        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            max_leaf_nodes=31,
            random_state=42
        )
    }

    return models


def evaluate_model(model, X, y):
    y_pred = model.predict(X)

    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision_macro": precision_score(
            y,
            y_pred,
            average="macro",
            zero_division=0
        ),
        "recall_macro": recall_score(
            y,
            y_pred,
            average="macro",
            zero_division=0
        ),
        "f1_macro": f1_score(
            y,
            y_pred,
            average="macro",
            zero_division=0
        )
    }

    return metrics


def measure_inference_time(model, X, repeat=10):
    """
    统计平均推理时间。
    单位：毫秒 / 样本
    """
    start_time = time.time()

    for _ in range(repeat):
        model.predict(X)

    end_time = time.time()

    total_time = end_time - start_time
    avg_time_per_sample_ms = total_time / (repeat * len(X)) * 1000

    return avg_time_per_sample_ms


def train_and_evaluate():
    ensure_dirs()

    print("\n===== Loading Processed Data =====")
    train_df, val_df, test_df = load_processed_data()

    X_train, y_train = split_features_labels(train_df)
    X_val, y_val = split_features_labels(val_df)
    X_test, y_test = split_features_labels(test_df)

    models = build_models()

    all_results = []

    print("\n===== Training Models =====")

    for model_name, model in models.items():
        print(f"\nTraining model: {model_name}")

        train_start = time.time()
        model.fit(X_train, y_train)
        train_end = time.time()

        fit_time = train_end - train_start

        train_metrics = evaluate_model(model, X_train, y_train)
        val_metrics = evaluate_model(model, X_val, y_val)
        test_metrics = evaluate_model(model, X_test, y_test)

        inference_time = measure_inference_time(model, X_test)

        overfitting_gap = train_metrics["accuracy"] - test_metrics["accuracy"]

        result = {
            "model": model_name,

            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"],
            "test_accuracy": test_metrics["accuracy"],

            "test_precision_macro": test_metrics["precision_macro"],
            "test_recall_macro": test_metrics["recall_macro"],
            "test_f1_macro": test_metrics["f1_macro"],

            "fit_time_seconds": fit_time,
            "inference_time_ms_per_sample": inference_time,
            "overfitting_gap": overfitting_gap
        }

        all_results.append(result)

        model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
        joblib.dump(model, model_path)

        print(f"Saved model to: {model_path}")
        print(f"Train Accuracy: {train_metrics['accuracy']:.4f}")
        print(f"Val Accuracy:   {val_metrics['accuracy']:.4f}")
        print(f"Test Accuracy:  {test_metrics['accuracy']:.4f}")
        print(f"Overfit Gap:    {overfitting_gap:.4f}")
        print(f"Inference Time: {inference_time:.6f} ms/sample")

    results_df = pd.DataFrame(all_results)

    metrics_path = os.path.join(RESULTS_DIR, "metrics.csv")
    results_df.to_csv(metrics_path, index=False)

    print("\n===== All Model Results =====")
    print(results_df)

    print(f"\nSaved metrics to {metrics_path}")


def run_training():
    train_and_evaluate()


if __name__ == "__main__":
    run_training()