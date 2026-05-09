from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
)

from step1_prepare_data import (
    load_data,
    replace_pseudo_missing,
    stratified_split,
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


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    probs = np.clip(np.asarray(probs), 1e-6, 1 - 1e-6)
    return -(probs * np.log(probs) + (1 - probs) * np.log(1 - probs))


def confidence_score(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs)
    return np.maximum(probs, 1 - probs)


def uncertainty_score(probs: np.ndarray) -> np.ndarray:
    return 1.0 - confidence_score(probs)


def evaluate_selective_prediction(
    y_true: np.ndarray,
    probs: np.ndarray,
    reject_rates: List[float],
    method_name: str,
) -> pd.DataFrame:
    """
    拒绝最不确定的一部分样本，看剩余样本上的性能是否提升
    """
    probs = np.clip(np.asarray(probs), 1e-6, 1 - 1e-6)
    y_true = np.asarray(y_true).astype(int)

    unc = uncertainty_score(probs)
    order = np.argsort(-unc)  # 从最不确定到最确定

    rows = []
    n = len(y_true)

    for reject_rate in reject_rates:
        reject_n = int(round(n * reject_rate))
        keep_mask = np.ones(n, dtype=bool)

        if reject_n > 0:
            reject_idx = order[:reject_n]
            keep_mask[reject_idx] = False

        kept_y = y_true[keep_mask]
        kept_probs = probs[keep_mask]

        row = {
            "method": method_name,
            "reject_rate": reject_rate,
            "coverage": float(np.mean(keep_mask)),
            "kept_n": int(np.sum(keep_mask)),
        }

        if len(np.unique(kept_y)) < 2:
            row.update({
                "auc": np.nan,
                "f1": np.nan,
                "recall": np.nan,
                "precision": np.nan,
                "balanced_acc": np.nan,
                "brier": np.nan,
                "logloss": np.nan,
                "ece": np.nan,
            })
        else:
            row.update(evaluate_probs(kept_y, kept_probs))

        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    # 1) 重新切分数据，保证与前面一致
    df = load_data("diabetes.csv")
    df = replace_pseudo_missing(df)
    data_bundle = stratified_split(df)

    X_test = data_bundle.X_test
    y_test = data_bundle.y_test.to_numpy()

    config_stem = Path(CONFIG_PATH).stem.replace(".json", "")
    artifact_dir = os.path.join("artifacts", config_stem)

    base_model_path = os.path.join(artifact_dir, "best_base_pipeline.joblib")
    temp_path = os.path.join(artifact_dir, "final_temperature_scaler.joblib")
    iso_path = os.path.join(artifact_dir, "final_isotonic_regression.joblib")

    if not os.path.exists(base_model_path):
        raise FileNotFoundError(f"找不到基础模型文件: {base_model_path}")
    if not os.path.exists(temp_path):
        raise FileNotFoundError(f"找不到温度缩放文件: {temp_path}")
    if not os.path.exists(iso_path):
        raise FileNotFoundError(f"找不到 isotonic 文件: {iso_path}")

    # 2) 载入工件
    base_pipeline = joblib.load(base_model_path)
    temp_scaler = joblib.load(temp_path)
    iso_reg = joblib.load(iso_path)

    # 3) 三种概率输出
    raw_probs = np.clip(base_pipeline.predict_proba(X_test)[:, 1], 1e-6, 1 - 1e-6)
    temp_probs = np.clip(temp_scaler.transform(raw_probs), 1e-6, 1 - 1e-6)
    iso_probs = np.clip(iso_reg.predict(raw_probs), 1e-6, 1 - 1e-6)

    # 4) test 上最终评估
    final_rows = []

    raw_metrics = evaluate_probs(y_test, raw_probs)
    raw_metrics["method"] = "raw"
    final_rows.append(raw_metrics)

    temp_metrics = evaluate_probs(y_test, temp_probs)
    temp_metrics["method"] = "temperature_scaling"
    final_rows.append(temp_metrics)

    iso_metrics = evaluate_probs(y_test, iso_probs)
    iso_metrics["method"] = "isotonic_regression"
    final_rows.append(iso_metrics)

    final_df = pd.DataFrame(final_rows)[
        ["method", "auc", "f1", "recall", "precision", "balanced_acc", "brier", "logloss", "ece"]
    ].sort_values(by=["brier", "logloss", "ece"], ascending=True)

    print("\n========== Final Test Results ==========")
    print(final_df.to_string(index=False))

    final_csv = f"final_test_results_{config_stem}.csv"
    final_df.to_csv(final_csv, index=False, encoding="utf-8-sig")
    print(f"\n[INFO] 已保存最终 test 结果到: {final_csv}")

    # 5) 样本级预测结果
    sample_df = pd.DataFrame({
        "y_true": y_test,
        "raw_prob": raw_probs,
        "temp_prob": temp_probs,
        "iso_prob": iso_probs,
        "raw_confidence": confidence_score(raw_probs),
        "temp_confidence": confidence_score(temp_probs),
        "iso_confidence": confidence_score(iso_probs),
        "raw_uncertainty": uncertainty_score(raw_probs),
        "temp_uncertainty": uncertainty_score(temp_probs),
        "iso_uncertainty": uncertainty_score(iso_probs),
        "raw_entropy": predictive_entropy(raw_probs),
        "temp_entropy": predictive_entropy(temp_probs),
        "iso_entropy": predictive_entropy(iso_probs),
    })

    sample_csv = f"sample_level_predictions_{config_stem}.csv"
    sample_df.to_csv(sample_csv, index=False, encoding="utf-8-sig")
    print(f"[INFO] 已保存样本级预测到: {sample_csv}")

    # 6) 拒绝预测实验
    reject_rates = [0.0, 0.1, 0.2, 0.3]

    selective_raw = evaluate_selective_prediction(
        y_true=y_test,
        probs=raw_probs,
        reject_rates=reject_rates,
        method_name="raw",
    )
    selective_temp = evaluate_selective_prediction(
        y_true=y_test,
        probs=temp_probs,
        reject_rates=reject_rates,
        method_name="temperature_scaling",
    )
    selective_iso = evaluate_selective_prediction(
        y_true=y_test,
        probs=iso_probs,
        reject_rates=reject_rates,
        method_name="isotonic_regression",
    )

    selective_df = pd.concat(
        [selective_raw, selective_temp, selective_iso],
        axis=0,
        ignore_index=True,
    )

    print("\n========== Selective Prediction Results ==========")
    print(selective_df.to_string(index=False))

    selective_csv = f"selective_prediction_results_{config_stem}.csv"
    selective_df.to_csv(selective_csv, index=False, encoding="utf-8-sig")
    print(f"\n[INFO] 已保存拒绝预测结果到: {selective_csv}")



if __name__ == "__main__":
    main()