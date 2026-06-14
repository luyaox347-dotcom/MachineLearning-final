import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)


PROCESSED_DATA_DIR = "data/processed"
MODELS_DIR = "models"
RESULTS_DIR = "results"
FIGURES_DIR = "results/figures"

TARGET_COL = "Class"


MODEL_NAMES = [
    "logistic_regression",
    "knn",
    "svm",
    "hist_gradient_boosting"
]


def ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)


def load_processed_data():
    train_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train_clean.csv"))
    val_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "val_clean.csv"))
    test_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "test_clean.csv"))
    return train_df, val_df, test_df


def split_features_labels(df):
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y


def load_model(model_name):
    model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    return joblib.load(model_path)


def plot_metric_bar(metrics_df, metric_col, title, ylabel, filename):
    plt.figure(figsize=(10, 5))
    plt.bar(metrics_df["model"], metrics_df[metric_col])
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=30, ha="right")

    for i, value in enumerate(metrics_df[metric_col]):
        plt.text(i, value, f"{value:.4f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, filename), dpi=300)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, labels, model_name):
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.colorbar()

    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha="right")
    plt.yticks(tick_marks, labels)

    threshold = cm.max() / 2

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center"
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()

    filename = f"confusion_matrix_{model_name}.png"
    plt.savefig(os.path.join(FIGURES_DIR, filename), dpi=300)
    plt.close()


def save_classification_report(y_true, y_pred, model_name):
    report_dict = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report_dict).transpose()

    output_path = os.path.join(
        RESULTS_DIR,
        f"classification_report_{model_name}.csv"
    )

    report_df.to_csv(output_path)


def evaluate_saved_models():
    ensure_dirs()

    print("\n===== Loading Processed Data =====")
    train_df, val_df, test_df = load_processed_data()

    X_train, y_train = split_features_labels(train_df)
    X_test, y_test = split_features_labels(test_df)

    labels = sorted(y_test.unique())

    summary_rows = []

    print("\n===== Evaluating Saved Models =====")

    for model_name in MODEL_NAMES:
        print(f"\nEvaluating model: {model_name}")

        model = load_model(model_name)

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        train_acc = accuracy_score(y_train, train_pred)
        test_acc = accuracy_score(y_test, test_pred)

        summary_rows.append({
            "model": model_name,
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "overfitting_gap": train_acc - test_acc
        })

        plot_confusion_matrix(y_test, test_pred, labels, model_name)
        save_classification_report(y_test, test_pred, model_name)

        print(f"Train Accuracy: {train_acc:.4f}")
        print(f"Test Accuracy:  {test_acc:.4f}")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        os.path.join(RESULTS_DIR, "evaluation_summary.csv"),
        index=False
    )

    print("\nSaved evaluation summary.")


def plot_training_metrics():
    metrics_path = os.path.join(RESULTS_DIR, "metrics.csv")

    if not os.path.exists(metrics_path):
        print("metrics.csv not found. Please run python -m src.train first.")
        return

    metrics_df = pd.read_csv(metrics_path)

    plot_metric_bar(
        metrics_df,
        "test_accuracy",
        "Test Accuracy Comparison",
        "Test Accuracy",
        "accuracy_comparison.png"
    )

    plot_metric_bar(
        metrics_df,
        "test_f1_macro",
        "Macro F1-score Comparison",
        "Macro F1-score",
        "f1_comparison.png"
    )

    plot_metric_bar(
        metrics_df,
        "inference_time_ms_per_sample",
        "Inference Speed Comparison",
        "Milliseconds per Sample",
        "inference_speed_comparison.png"
    )

    plot_metric_bar(
        metrics_df,
        "overfitting_gap",
        "Overfitting Gap Comparison",
        "Train Accuracy - Test Accuracy",
        "overfitting_gap_comparison.png"
    )

    print("Saved metric comparison figures.")


def run_evaluation():
    evaluate_saved_models()
    plot_training_metrics()
    print("\nEvaluation finished.")


if __name__ == "__main__":
    run_evaluation()