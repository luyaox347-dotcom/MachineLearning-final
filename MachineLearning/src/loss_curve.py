import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import log_loss, accuracy_score

from src.train import load_processed_data, split_features_labels


RESULTS_DIR = "results"
FIGURES_DIR = "results/figures"

RANDOM_STATE = 42


def ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)


def prepare_data():
    train_df, val_df, test_df = load_processed_data()

    X_train, y_train = split_features_labels(train_df)
    X_val, y_val = split_features_labels(val_df)

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_val_encoded = label_encoder.transform(y_val)

    return X_train_scaled, y_train_encoded, X_val_scaled, y_val_encoded, label_encoder


def train_logistic_loss_curve(X_train, y_train, X_val, y_val, classes, epochs=80):
    """
    使用 SGDClassifier 逐轮训练 Logistic 类模型，并记录 log loss。
    """
    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.0001,
        learning_rate="optimal",
        random_state=RANDOM_STATE
    )

    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    for epoch in range(epochs):
        model.partial_fit(X_train, y_train, classes=classes)

        train_proba = model.predict_proba(X_train)
        val_proba = model.predict_proba(X_val)

        train_loss = log_loss(y_train, train_proba, labels=classes)
        val_loss = log_loss(y_val, val_proba, labels=classes)

        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        train_acc = accuracy_score(y_train, train_pred)
        val_acc = accuracy_score(y_val, val_pred)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

    return {
        "model": "logistic_sgd",
        "train_loss": train_losses,
        "val_loss": val_losses,
        "train_accuracy": train_accuracies,
        "val_accuracy": val_accuracies
    }


def train_mlp_loss_curve(X_train, y_train, X_val, y_val, classes, epochs=80):
    """
    使用 MLPClassifier 的 partial_fit 逐轮训练，并记录 loss。
    """
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        learning_rate_init=0.001,
        random_state=RANDOM_STATE,
        max_iter=1
    )

    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    for epoch in range(epochs):
        model.partial_fit(X_train, y_train, classes=classes)

        train_proba = model.predict_proba(X_train)
        val_proba = model.predict_proba(X_val)

        train_loss = log_loss(y_train, train_proba, labels=classes)
        val_loss = log_loss(y_val, val_proba, labels=classes)

        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        train_acc = accuracy_score(y_train, train_pred)
        val_acc = accuracy_score(y_val, val_pred)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

    return {
        "model": "mlp",
        "train_loss": train_losses,
        "val_loss": val_losses,
        "train_accuracy": train_accuracies,
        "val_accuracy": val_accuracies
    }


def save_loss_results(results):
    rows = []

    for result in results:
        model_name = result["model"]

        for epoch in range(len(result["train_loss"])):
            rows.append({
                "model": model_name,
                "epoch": epoch + 1,
                "train_loss": result["train_loss"][epoch],
                "val_loss": result["val_loss"][epoch],
                "train_accuracy": result["train_accuracy"][epoch],
                "val_accuracy": result["val_accuracy"][epoch]
            })

    loss_df = pd.DataFrame(rows)

    output_path = os.path.join(RESULTS_DIR, "loss_curve_results.csv")
    loss_df.to_csv(output_path, index=False)

    print(f"Saved loss curve results to {output_path}")

    return loss_df


def plot_loss_curves(loss_df):
    plt.figure(figsize=(10, 6))

    for model_name in loss_df["model"].unique():
        sub_df = loss_df[loss_df["model"] == model_name]

        plt.plot(
            sub_df["epoch"],
            sub_df["train_loss"],
            label=f"{model_name} train loss"
        )

        plt.plot(
            sub_df["epoch"],
            sub_df["val_loss"],
            linestyle="--",
            label=f"{model_name} val loss"
        )

    plt.title("Training and Validation Loss Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Log Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_path = os.path.join(FIGURES_DIR, "loss_curve_comparison.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved loss curve figure to {output_path}")


def plot_accuracy_curves(loss_df):
    plt.figure(figsize=(10, 6))

    for model_name in loss_df["model"].unique():
        sub_df = loss_df[loss_df["model"] == model_name]

        plt.plot(
            sub_df["epoch"],
            sub_df["train_accuracy"],
            label=f"{model_name} train accuracy"
        )

        plt.plot(
            sub_df["epoch"],
            sub_df["val_accuracy"],
            linestyle="--",
            label=f"{model_name} val accuracy"
        )

    plt.title("Training and Validation Accuracy Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_path = os.path.join(FIGURES_DIR, "accuracy_curve_comparison.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved accuracy curve figure to {output_path}")


def run_loss_curve_analysis():
    ensure_dirs()

    print("\n===== Running Loss Curve Analysis =====")

    X_train, y_train, X_val, y_val, label_encoder = prepare_data()

    classes = np.unique(y_train)

    logistic_result = train_logistic_loss_curve(
        X_train,
        y_train,
        X_val,
        y_val,
        classes,
        epochs=80
    )

    mlp_result = train_mlp_loss_curve(
        X_train,
        y_train,
        X_val,
        y_val,
        classes,
        epochs=80
    )

    loss_df = save_loss_results([logistic_result, mlp_result])

    plot_loss_curves(loss_df)
    plot_accuracy_curves(loss_df)

    print("Loss curve analysis finished.")


if __name__ == "__main__":
    run_loss_curve_analysis()