from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline

# 如果你后面想用 MICE/IterativeImputer，需要先启用这个实验特性
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer


RANDOM_STATE = 42
TARGET_COL = "Outcome"

# 这些列中的 0 在医学上通常不合理，视为“伪缺失”
PSEUDO_MISSING_COLS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]


@dataclass
class DataBundle:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_calib: pd.DataFrame
    y_calib: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def load_data(csv_path: str) -> pd.DataFrame:
    """读取数据并做基础检查。"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到文件: {csv_path}")

    df = pd.read_csv(csv_path)

    expected_cols = {
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
        "Outcome",
    }
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"数据缺少这些列: {missing_cols}")

    return df


def replace_pseudo_missing(df: pd.DataFrame) -> pd.DataFrame:
    """把医学上不合理的 0 转成 NaN。"""
    df = df.copy()

    for col in PSEUDO_MISSING_COLS:
        zero_count = (df[col] == 0).sum()
        print(f"[INFO] {col}: 0值数量 = {zero_count}, 将其替换为 NaN")
        df.loc[df[col] == 0, col] = np.nan

    return df


def stratified_split(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = 0.2,
    calib_size_within_train: float = 0.25,
    random_state: int = RANDOM_STATE,
) -> DataBundle:
    """
    分层划分成:
    - train: 60%
    - calib: 20%
    - test : 20%

    逻辑：
    1) 先划出 test = 20%
    2) 再从剩余 80% 中划出 calib = 25% of 80% = 20%
    """
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    X_train, X_calib, y_train, y_calib = train_test_split(
        X_train_full,
        y_train_full,
        test_size=calib_size_within_train,
        stratify=y_train_full,
        random_state=random_state,
    )

    print("\n[INFO] 数据划分结果")
    print(f"Train shape: {X_train.shape}, 正类比例: {y_train.mean():.4f}")
    print(f"Calib shape: {X_calib.shape}, 正类比例: {y_calib.mean():.4f}")
    print(f"Test  shape: {X_test.shape}, 正类比例: {y_test.mean():.4f}")

    return DataBundle(
        X_train=X_train,
        y_train=y_train,
        X_calib=X_calib,
        y_calib=y_calib,
        X_test=X_test,
        y_test=y_test,
    )


def build_imputers(random_state: int = RANDOM_STATE) -> Dict[str, Pipeline]:
    """
    返回三种缺失值填补器。
    后面我们会逐个对比它们对性能与不确定性的影响。
    """
    imputers = {
        "median": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        ),
        "knn": Pipeline(
            steps=[
                ("imputer", KNNImputer(n_neighbors=5, weights="distance")),
            ]
        ),
        "mice": Pipeline(
            steps=[
                (
                    "imputer",
                    IterativeImputer(
                        random_state=random_state,
                        max_iter=20,
                        initial_strategy="median",
                    ),
                ),
            ]
        ),
    }
    return imputers


def summarize_missing(df: pd.DataFrame) -> pd.DataFrame:
    """输出缺失情况统计。"""
    summary = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_ratio": df.isna().mean().round(4),
    }).sort_values(by="missing_count", ascending=False)
    return summary


def main() -> None:
    csv_path = "diabetes.csv"  # 如果文件不在当前目录，改成完整路径

    df = load_data(csv_path)

    print("[INFO] 原始数据形状:", df.shape)
    print("[INFO] 标签分布:")
    print(df[TARGET_COL].value_counts())

    df = replace_pseudo_missing(df)

    print("\n[INFO] 缺失值统计:")
    print(summarize_missing(df))

    data_bundle = stratified_split(df)

    imputers = build_imputers()

    # 试运行一次，确认填补器可以正常工作
    print("\n[INFO] 测试三种填补器是否可用...")
    for name, imputer in imputers.items():
        X_train_imp = imputer.fit_transform(data_bundle.X_train)
        X_calib_imp = imputer.transform(data_bundle.X_calib)
        X_test_imp = imputer.transform(data_bundle.X_test)

        print(
            f"[OK] {name:<6} | "
            f"train={X_train_imp.shape}, "
            f"calib={X_calib_imp.shape}, "
            f"test={X_test_imp.shape}"
        )

    print("\n[INFO] 第1步完成：数据已准备好，可以进入基线模型训练。")


if __name__ == "__main__":
    main()