import os
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import (
    load_raw_data,
    clean_labels,
    clean_numeric_columns,
    TARGET_COL
)


RESULTS_DIR = "results"
FIGURES_DIR = "results/figures"
PROCESSED_DATA_DIR = "data/processed"


def ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)


def load_processed_data():
    train_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train_clean.csv"))
    val_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "val_clean.csv"))
    test_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "test_clean.csv"))
    return train_df, val_df, test_df


def save_dataset_overview(raw_train, raw_val, raw_test, clean_train, clean_val, clean_test):
    overview = pd.DataFrame({
        "dataset": ["train", "val", "test"],
        "raw_rows": [len(raw_train), len(raw_val), len(raw_test)],
        "clean_rows": [len(clean_train), len(clean_val), len(clean_test)],
        "columns": [raw_train.shape[1], raw_val.shape[1], raw_test.shape[1]]
    })

    overview.to_csv(os.path.join(RESULTS_DIR, "dataset_overview.csv"), index=False)
    print("Saved dataset overview.")


def save_missing_value_summary(raw_train):
    """
    统计原始训练集在数值清洗前后的缺失值情况。
    数值清洗后，'?'、'0.9 cm' 等污染会被进一步识别。
    """
    raw_missing = raw_train.isnull().sum()

    temp_train = clean_numeric_columns(raw_train)
    numeric_clean_missing = temp_train.isnull().sum()

    summary = pd.DataFrame({
        "missing_before_numeric_cleaning": raw_missing,
        "missing_after_numeric_cleaning": numeric_clean_missing
    })

    summary.to_csv(os.path.join(RESULTS_DIR, "missing_value_summary.csv"))
    print("Saved missing value summary.")

    plot_df = summary[summary["missing_after_numeric_cleaning"] > 0]

    if len(plot_df) > 0:
        plt.figure(figsize=(10, 5))
        plt.bar(plot_df.index, plot_df["missing_after_numeric_cleaning"])
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Missing Count")
        plt.title("Missing Values After Numeric Cleaning")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "missing_values.png"), dpi=300)
        plt.close()

        print("Saved missing values figure.")


def save_class_distribution(clean_train, clean_val, clean_test):
    train_dist = clean_train[TARGET_COL].value_counts().sort_index()
    val_dist = clean_val[TARGET_COL].value_counts().sort_index()
    test_dist = clean_test[TARGET_COL].value_counts().sort_index()

    class_dist = pd.DataFrame({
        "train": train_dist,
        "val": val_dist,
        "test": test_dist
    }).fillna(0).astype(int)

    class_dist.to_csv(os.path.join(RESULTS_DIR, "class_distribution.csv"))
    print("Saved class distribution.")

    plt.figure(figsize=(10, 5))
    class_dist["train"].plot(kind="bar")
    plt.ylabel("Sample Count")
    plt.title("Class Distribution in Training Set")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "class_distribution_train.png"), dpi=300)
    plt.close()

    print("Saved class distribution figure.")


def save_correlation_heatmap(clean_train):
    feature_cols = [col for col in clean_train.columns if col != TARGET_COL]
    corr = clean_train[feature_cols].corr()

    corr.to_csv(os.path.join(RESULTS_DIR, "feature_correlation.csv"))

    plt.figure(figsize=(12, 10))
    plt.imshow(corr, aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(feature_cols)), feature_cols, rotation=90)
    plt.yticks(range(len(feature_cols)), feature_cols)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "feature_correlation_heatmap.png"), dpi=300)
    plt.close()

    print("Saved correlation heatmap.")


def save_feature_boxplot(clean_train):
    feature_cols = [col for col in clean_train.columns if col != TARGET_COL]

    plt.figure(figsize=(14, 6))
    clean_train[feature_cols].boxplot(rot=90)
    plt.title("Feature Boxplot After Preprocessing")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "feature_boxplot.png"), dpi=300)
    plt.close()

    print("Saved feature boxplot.")


def save_duplicate_summary(raw_train):
    duplicate_count = raw_train.duplicated().sum()

    summary = pd.DataFrame({
        "item": ["duplicate_rows_in_raw_train"],
        "count": [duplicate_count]
    })

    summary.to_csv(os.path.join(RESULTS_DIR, "duplicate_summary.csv"), index=False)
    print("Saved duplicate summary.")


def run_data_analysis():
    ensure_dirs()

    print("\n===== Running Data Analysis =====")

    raw_train, raw_val, raw_test = load_raw_data()

    clean_train, clean_val, clean_test = load_processed_data()

    save_dataset_overview(
        raw_train, raw_val, raw_test,
        clean_train, clean_val, clean_test
    )

    save_missing_value_summary(raw_train)

    save_duplicate_summary(raw_train)

    save_class_distribution(clean_train, clean_val, clean_test)

    save_correlation_heatmap(clean_train)

    save_feature_boxplot(clean_train)

    print("Data analysis finished.")


if __name__ == "__main__":
    run_data_analysis()