import os
import re
import numpy as np
import pandas as pd


RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"

TRAIN_FILE = "Dry_Bean_Dataset_Dirty_train.csv"
VAL_FILE = "Dry_Bean_Dataset_Dirty_val.csv"
TEST_FILE = "Dry_Bean_Dataset_Dirty_test.csv"

TARGET_COL = "Class"


def load_raw_data():
    train_path = os.path.join(RAW_DATA_DIR, TRAIN_FILE)
    val_path = os.path.join(RAW_DATA_DIR, VAL_FILE)
    test_path = os.path.join(RAW_DATA_DIR, TEST_FILE)

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    return train_df, val_df, test_df


def clean_label(label):
    """
    清洗类别标签：
    处理大小写、空格、数字字符污染等问题。
    """
    if pd.isna(label):
        return np.nan

    label = str(label).strip().upper()

    replace_map = {
        "0": "O",
        "3": "E",
        "1": "I",
        "5": "S"
    }

    for old, new in replace_map.items():
        label = label.replace(old, new)

    valid_classes = {
        "SEKER",
        "BARBUNYA",
        "BOMBAY",
        "CALI",
        "DERMASON",
        "HOROZ",
        "SIRA"
    }

    if label in valid_classes:
        return label

    return label


def extract_number(value):
    """
    从数值字段中提取数字。
    例如：
    '0.929 cm' -> 0.929
    '?' -> NaN
    '' -> NaN
    """
    if pd.isna(value):
        return np.nan

    value = str(value).strip()

    if value in ["?", "NA", "N/A", "nan", "None", ""]:
        return np.nan

    match = re.search(r"-?\d+\.?\d*", value)

    if match:
        return float(match.group())

    return np.nan


def clean_numeric_columns(df):
    df = df.copy()

    feature_cols = [col for col in df.columns if col != TARGET_COL]

    for col in feature_cols:
        df[col] = df[col].apply(extract_number)

    return df


def clean_labels(df):
    df = df.copy()

    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].apply(clean_label)

    return df


def remove_duplicate_rows(train_df):
    before = len(train_df)
    train_df = train_df.drop_duplicates()
    after = len(train_df)

    print(f"Removed duplicate rows from train set: {before - after}")

    return train_df


def fill_missing_values(train_df, val_df, test_df):
    """
    只使用训练集统计量填充缺失值，避免数据泄露。
    """
    feature_cols = [col for col in train_df.columns if col != TARGET_COL]

    medians = train_df[feature_cols].median()

    train_df[feature_cols] = train_df[feature_cols].fillna(medians)
    val_df[feature_cols] = val_df[feature_cols].fillna(medians)
    test_df[feature_cols] = test_df[feature_cols].fillna(medians)

    return train_df, val_df, test_df


def clip_outliers(train_df, val_df, test_df):
    """
    使用训练集的1%和99%分位数进行异常值裁剪。
    """
    feature_cols = [col for col in train_df.columns if col != TARGET_COL]

    lower_bounds = train_df[feature_cols].quantile(0.01)
    upper_bounds = train_df[feature_cols].quantile(0.99)

    for col in feature_cols:
        train_df[col] = train_df[col].clip(lower_bounds[col], upper_bounds[col])
        val_df[col] = val_df[col].clip(lower_bounds[col], upper_bounds[col])
        test_df[col] = test_df[col].clip(lower_bounds[col], upper_bounds[col])

    return train_df, val_df, test_df


def save_processed_data(train_df, val_df, test_df):
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    train_df.to_csv(os.path.join(PROCESSED_DATA_DIR, "train_clean.csv"), index=False)
    val_df.to_csv(os.path.join(PROCESSED_DATA_DIR, "val_clean.csv"), index=False)
    test_df.to_csv(os.path.join(PROCESSED_DATA_DIR, "test_clean.csv"), index=False)

    print("Processed data saved to data/processed/")


def print_basic_info(train_df, val_df, test_df):
    print("\n===== Basic Data Information =====")
    print(f"Train shape: {train_df.shape}")
    print(f"Val shape:   {val_df.shape}")
    print(f"Test shape:  {test_df.shape}")

    print("\nTrain missing values:")
    print(train_df.isnull().sum())

    print("\nTrain class distribution:")
    print(train_df[TARGET_COL].value_counts())


def run_preprocessing():
    print("Loading raw data...")
    train_df, val_df, test_df = load_raw_data()

    print_basic_info(train_df, val_df, test_df)

    print("\nCleaning labels...")
    train_df = clean_labels(train_df)
    val_df = clean_labels(val_df)
    test_df = clean_labels(test_df)

    print("Cleaning numeric columns...")
    train_df = clean_numeric_columns(train_df)
    val_df = clean_numeric_columns(val_df)
    test_df = clean_numeric_columns(test_df)

    print("Removing duplicated rows in train set...")
    train_df = remove_duplicate_rows(train_df)

    print("Filling missing values...")
    train_df, val_df, test_df = fill_missing_values(train_df, val_df, test_df)

    print("Clipping outliers...")
    train_df, val_df, test_df = clip_outliers(train_df, val_df, test_df)

    print("\nAfter preprocessing:")
    print_basic_info(train_df, val_df, test_df)

    save_processed_data(train_df, val_df, test_df)