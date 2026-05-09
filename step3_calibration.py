from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd

from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
)
from sklearn.model_selection import train_test_split

from step1_prepare_data import (
    RANDOM_STATE,
    load_data,
    replace_pseudo_missing,
    stratified_split,
)
from step2_baseline_cv import (
    set_seed,
    build_model_registry,
    build_pipeline,
    build_imputers,
)
CONFIG_PATH = "best_baseline_config.json"

@dataclass
class BinaryTemperatureScaler:
    temperature: float = 1.0

    @staticmethod
    def _clip_probs(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        return np.clip(probs, eps, 1 - eps)

    @staticmethod
    def _to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        probs = np.clip(probs, eps, 1 - eps)
        return np.log(probs / (1.0 - probs))

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "BinaryTemperatureScaler":
        probs = self._clip_probs(np.asarray(probs))
        y_true = np.asarray(y_true).astype(int)

        logits = self._to_logits(probs)

        candidate_temperatures = np.linspace(0.05, 5.0, 1000)
        best_t = 1.0
        best_loss = float("inf")

        for t in candidate_temperatures:
            scaled_probs = self._sigmoid(logits / t)
            loss = log_loss(y_true, scaled_probs, labels=[0, 1])
            if loss < best_loss:
                best_loss = loss
                best_t = float(t)

        self.temperature = best_t
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        probs = self._clip_probs(np.asarray(probs))
        logits = self._to_logits(probs)
        scaled_probs = self._sigmoid(logits / self.temperature)
        return self._clip_probs(scaled_probs)

    def fit_transform(self, probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        self.fit(probs, y_true)
        return self.transform(probs)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(probs, bins) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    ece = 0.0
    n = len(y_true)

    for b in range(n_bins):
        mask = bin_ids == b
        if np.sum(mask) == 0:
            continue
        acc = np.mean(y_true[mask])
        conf = np.mean(probs[mask])
        ece += (np.sum(mask) / n) * abs(acc - conf)

    return float(ece)


def evaluate_probs(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    probs = np.clip(np.asarray(probs), 1e-6, 1 - 1e-6)
    preds = (probs >= threshold).astype(int)

    return {
        "auc": float(roc_auc_score(y_true, probs)),
        "f1": float(f1_score(y_true, preds)),
        "recall": float(recall_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds)),
        "balanced_acc": float(balanced_accuracy_score(y_true, preds)),
        "brier": float(brier_score_loss(y_true, probs)),
        "logloss": float(log_loss(y_true, probs, labels=[0, 1])),
        "ece": float(compute_ece(y_true, probs)),
    }


def load_best_config(path: str) -> Dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到配置文件: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    set_seed(RANDOM_STATE)

    csv_path = "diabetes.csv"

    # 1) 重新按与前面一致的方式切分数据
    df = load_data(csv_path)
    df = replace_pseudo_missing(df)
    data_bundle = stratified_split(df)

    X_train = data_bundle.X_train
    y_train = data_bundle.y_train
    X_calib = data_bundle.X_calib
    y_calib = data_bundle.y_calib

    # 2) 读取配置
    best_cfg = load_best_config(CONFIG_PATH)
    best_imputer_name = best_cfg["imputer"]
    best_model_name = best_cfg["model"]

    config_stem = Path(CONFIG_PATH).stem.replace(".json", "")
    print("\n[INFO] 当前使用配置文件：", CONFIG_PATH)
    print("[INFO] 读取到的配置：")
    print(f" - imputer: {best_imputer_name}")
    print(f" - model  : {best_model_name}")

    # 3) 构建 pipeline 并在 train 上重新训练
    imputers = build_imputers()
    models = build_model_registry(y_train)

    if best_imputer_name not in imputers:
        raise ValueError(f"未知 imputer: {best_imputer_name}")
    if best_model_name not in models:
        raise ValueError(f"未知 model: {best_model_name}")

    best_pipeline = build_pipeline(
        imputer_pipeline=imputers[best_imputer_name],
        model_name=best_model_name,
        model=models[best_model_name],
    )

    best_pipeline.fit(X_train, y_train)
    print("[INFO] 基础模型已在 train 上重新训练完成。")

    # 4) 在 calib 上拿到原始概率
    calib_raw_probs = best_pipeline.predict_proba(X_calib)[:, 1]

    # 5) calib 再拆成两半：一半拟合校准器，一半检查校准效果
    (
        _X_calib_fit,
        _X_calib_check,
        y_calib_fit,
        y_calib_check,
        probs_fit,
        probs_check,
    ) = train_test_split(
        X_calib,
        y_calib,
        calib_raw_probs,
        test_size=0.3,
        stratify=y_calib,
        random_state=RANDOM_STATE,
    )

    print("\n[INFO] calib 二次划分结果：")
    print(f"calib_fit   : {len(y_calib_fit)}, positive rate: {np.mean(y_calib_fit):.4f}")
    print(f"calib_check : {len(y_calib_check)}, positive rate: {np.mean(y_calib_check):.4f}")

    # 6) 拟合两种校准器
    temp_scaler = BinaryTemperatureScaler()
    temp_scaler.fit(probs_fit, y_calib_fit)

    iso_reg = IsotonicRegression(out_of_bounds="clip")
    iso_reg.fit(probs_fit, y_calib_fit)

    print(f"\n[INFO] Temperature Scaling 学到的 temperature = {temp_scaler.temperature:.4f}")

    # 7) 在 calib_check 上检查校准效果
    raw_check_probs = np.clip(probs_check, 1e-6, 1 - 1e-6)
    temp_check_probs = temp_scaler.transform(probs_check)
    iso_check_probs = np.clip(iso_reg.predict(probs_check), 1e-6, 1 - 1e-6)

    rows = []

    raw_metrics = evaluate_probs(y_calib_check, raw_check_probs)
    raw_metrics["method"] = "raw"
    rows.append(raw_metrics)

    temp_metrics = evaluate_probs(y_calib_check, temp_check_probs)
    temp_metrics["method"] = "temperature_scaling"
    rows.append(temp_metrics)

    iso_metrics = evaluate_probs(y_calib_check, iso_check_probs)
    iso_metrics["method"] = "isotonic_regression"
    rows.append(iso_metrics)

    calib_check_df = pd.DataFrame(rows)[
        ["method", "auc", "f1", "recall", "precision", "balanced_acc", "brier", "logloss", "ece"]
    ].sort_values(by=["brier", "logloss", "ece"], ascending=True)

    print("\n========== Calibration Check Results (on calib_check) ==========")
    print(calib_check_df.to_string(index=False))

    calib_check_csv = f"calibration_check_results_{config_stem}.csv"
    calib_check_df.to_csv(calib_check_csv, index=False, encoding="utf-8-sig")
    print(f"\n[INFO] 已保存检查结果到 {calib_check_csv}")

    # 8) 用整个 calib 重新拟合最终校准器，供第4步 test 正式使用
    final_calib_raw_probs = best_pipeline.predict_proba(X_calib)[:, 1]

    final_temp_scaler = BinaryTemperatureScaler()
    final_temp_scaler.fit(final_calib_raw_probs, y_calib)

    final_iso_reg = IsotonicRegression(out_of_bounds="clip")
    final_iso_reg.fit(final_calib_raw_probs, y_calib)

    # 9) 保存工件
    artifact_dir = os.path.join("artifacts", config_stem)
    os.makedirs(artifact_dir, exist_ok=True)

    joblib.dump(best_pipeline, os.path.join(artifact_dir, "best_base_pipeline.joblib"))
    joblib.dump(final_temp_scaler, os.path.join(artifact_dir, "final_temperature_scaler.joblib"))
    joblib.dump(final_iso_reg, os.path.join(artifact_dir, "final_isotonic_regression.joblib"))

    summary = {
        "config_path": CONFIG_PATH,
        "best_imputer": best_imputer_name,
        "best_model": best_model_name,
        "temperature": final_temp_scaler.temperature,
    }
    with open(os.path.join(artifact_dir, "calibration_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n[INFO] 已保存以下文件：")
    print(f" - {artifact_dir}/best_base_pipeline.joblib")
    print(f" - {artifact_dir}/final_temperature_scaler.joblib")
    print(f" - {artifact_dir}/final_isotonic_regression.joblib")
    print(f" - {artifact_dir}/calibration_summary.json")


if __name__ == "__main__":
    main()