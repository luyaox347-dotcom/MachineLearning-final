import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.metrics import accuracy_score

from src.train import (
    load_processed_data,
    split_features_labels,
    build_models
)


RESULTS_DIR = "results"
FIGURES_DIR = "results/figures"

RANDOM_STATE = 42


def ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)


def add_gaussian_noise(X, strength, random_state=RANDOM_STATE):
    """
    给训练特征加入高斯噪声。
    strength 表示噪声强度，例如 0.01、0.05、0.10。
    """
    if strength == 0:
        return X.copy()

    rng = np.random.default_rng(random_state)

    X_noisy = X.copy()
    feature_std = X_noisy.std(axis=0).replace(0, 1)

    noise = rng.normal(
        loc=0,
        scale=1,
        size=X_noisy.shape
    ) * feature_std.values * strength

    X_noisy = X_noisy + noise

    return X_noisy


def add_missing_noise(X, missing_rate, medians, random_state=RANDOM_STATE):
    """
    随机将部分训练特征置为缺失值，然后使用训练集中位数填充。
    """
    if missing_rate == 0:
        return X.copy()

    rng = np.random.default_rng(random_state)

    X_noisy = X.copy()

    mask = rng.random(X_noisy.shape) < missing_rate
    mask_df = pd.DataFrame(mask, index=X_noisy.index, columns=X_noisy.columns)

    X_noisy = X_noisy.mask(mask_df)
    X_noisy = X_noisy.fillna(medians)

    return X_noisy


def add_label_noise(y, noise_rate, random_state=RANDOM_STATE):
    """
    随机修改一部分训练标签，模拟标签污染。
    """
    if noise_rate == 0:
        return y.copy()

    rng = np.random.default_rng(random_state)

    y_noisy = y.copy()
    classes = np.array(sorted(y.unique()))

    n_noisy = int(len(y_noisy) * noise_rate)
    noisy_indices = rng.choice(len(y_noisy), size=n_noisy, replace=False)

    for idx in noisy_indices:
        current_label = y_noisy.iloc[idx]
        candidate_labels = classes[classes != current_label]
        y_noisy.iloc[idx] = rng.choice(candidate_labels)

    return y_noisy


def run_one_noise_experiment(
    noise_type,
    strength,
    X_train,
    y_train,
    X_test,
    y_test,
    medians,
    models
):
    """
    在指定噪声类型和强度下，重新训练所有模型，并在干净测试集上评估。
    """
    if noise_type == "gaussian_feature_noise":
        X_train_noisy = add_gaussian_noise(
            X_train,
            strength,
            random_state=RANDOM_STATE
        )
        y_train_noisy = y_train.copy()

    elif noise_type == "missing_feature_noise":
        X_train_noisy = add_missing_noise(
            X_train,
            strength,
            medians,
            random_state=RANDOM_STATE
        )
        y_train_noisy = y_train.copy()

    elif noise_type == "label_noise":
        X_train_noisy = X_train.copy()
        y_train_noisy = add_label_noise(
            y_train,
            strength,
            random_state=RANDOM_STATE
        )

    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    rows = []

    for model_name, base_model in models.items():
        print(f"Noise: {noise_type}, strength: {strength}, model: {model_name}")

        model = clone(base_model)
        model.fit(X_train_noisy, y_train_noisy)

        y_pred = model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)

        rows.append({
            "noise_type": noise_type,
            "noise_strength": strength,
            "model": model_name,
            "test_accuracy": test_accuracy
        })

    return rows


def add_accuracy_drop(results_df):
    """
    计算相对无噪声情况下的精度下降。
    """
    results_df = results_df.copy()
    results_df["accuracy_drop"] = 0.0

    for noise_type in results_df["noise_type"].unique():
        for model_name in results_df["model"].unique():
            mask = (
                (results_df["noise_type"] == noise_type) &
                (results_df["model"] == model_name)
            )

            sub_df = results_df[mask]

            baseline_acc = sub_df[sub_df["noise_strength"] == 0]["test_accuracy"].iloc[0]

            results_df.loc[mask, "accuracy_drop"] = (
                baseline_acc - results_df.loc[mask, "test_accuracy"]
            )

    return results_df


def plot_robustness_curves(results_df):
    """
    为每一种噪声类型画一张鲁棒性曲线图。
    """
    for noise_type in results_df["noise_type"].unique():
        plt.figure(figsize=(10, 6))

        sub_df = results_df[results_df["noise_type"] == noise_type]

        for model_name in sub_df["model"].unique():
            model_df = sub_df[sub_df["model"] == model_name].sort_values("noise_strength")

            plt.plot(
                model_df["noise_strength"],
                model_df["test_accuracy"],
                marker="o",
                label=model_name
            )

        plt.title(f"Robustness Analysis - {noise_type}")
        plt.xlabel("Noise Strength")
        plt.ylabel("Test Accuracy")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        filename = f"robustness_{noise_type}.png"
        plt.savefig(os.path.join(FIGURES_DIR, filename), dpi=300)
        plt.close()

        print(f"Saved {filename}")


def plot_accuracy_drop_curves(results_df):
    """
    画精度下降曲线，更直观体现鲁棒性。
    """
    for noise_type in results_df["noise_type"].unique():
        plt.figure(figsize=(10, 6))

        sub_df = results_df[results_df["noise_type"] == noise_type]

        for model_name in sub_df["model"].unique():
            model_df = sub_df[sub_df["model"] == model_name].sort_values("noise_strength")

            plt.plot(
                model_df["noise_strength"],
                model_df["accuracy_drop"],
                marker="o",
                label=model_name
            )

        plt.title(f"Accuracy Drop Under {noise_type}")
        plt.xlabel("Noise Strength")
        plt.ylabel("Accuracy Drop")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        filename = f"accuracy_drop_{noise_type}.png"
        plt.savefig(os.path.join(FIGURES_DIR, filename), dpi=300)
        plt.close()

        print(f"Saved {filename}")


def run_robustness():
    ensure_dirs()

    print("\n===== Loading Processed Data =====")
    train_df, val_df, test_df = load_processed_data()

    X_train, y_train = split_features_labels(train_df)
    X_test, y_test = split_features_labels(test_df)

    medians = X_train.median()

    models = build_models()

    experiment_settings = {
        "gaussian_feature_noise": [0, 0.01, 0.05, 0.10],
        "missing_feature_noise": [0, 0.05, 0.10, 0.20],
        "label_noise": [0, 0.05, 0.10, 0.20]
    }

    all_rows = []

    print("\n===== Running Robustness Experiments =====")

    for noise_type, strengths in experiment_settings.items():
        for strength in strengths:
            rows = run_one_noise_experiment(
                noise_type=noise_type,
                strength=strength,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                medians=medians,
                models=models
            )
            all_rows.extend(rows)

    results_df = pd.DataFrame(all_rows)
    results_df = add_accuracy_drop(results_df)

    output_path = os.path.join(RESULTS_DIR, "robustness_results.csv")
    results_df.to_csv(output_path, index=False)

    print(f"\nSaved robustness results to {output_path}")

    plot_robustness_curves(results_df)
    plot_accuracy_drop_curves(results_df)

    print("\nRobustness analysis finished.")


if __name__ == "__main__":
    run_robustness()