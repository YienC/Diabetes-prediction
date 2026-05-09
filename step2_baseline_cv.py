from __future__ import annotations

import json
import os
import random
import warnings
from typing import Dict, List

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from step1_prepare_data import (
    RANDOM_STATE,
    build_imputers,
    load_data,
    replace_pseudo_missing,
    stratified_split,
)

warnings.filterwarnings("ignore")

# =========================
# 可选第三方模型导入
# =========================
HAS_XGB = True
HAS_LGBM = True
HAS_CATBOOST = True
HAS_TORCH = True
HAS_TABPFN = True

TABPFN_IMPORT_ERROR = None

try:
    from xgboost import XGBClassifier
except Exception as e:
    HAS_XGB = False
    print(f"[WARN] xgboost 导入失败: {repr(e)}")

try:
    from lightgbm import LGBMClassifier
except Exception as e:
    HAS_LGBM = False
    print(f"[WARN] lightgbm 导入失败: {repr(e)}")

try:
    from catboost import CatBoostClassifier
except Exception as e:
    HAS_CATBOOST = False
    print(f"[WARN] catboost 导入失败: {repr(e)}")

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception as e:
    HAS_TORCH = False
    print(f"[WARN] torch 导入失败: {repr(e)}")

try:
    from tabpfn import TabPFNClassifier
except Exception as e:
    HAS_TABPFN = False
    TABPFN_IMPORT_ERROR = repr(e)
    print(f"[WARN] TabPFN 导入失败: {TABPFN_IMPORT_ERROR}")


# =========================
# 工具函数
# =========================
def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def has_tabpfn_token() -> bool:
    """是否提供了 TabPFN 所需的 token。"""
    token = os.getenv("TABPFN_TOKEN", "").strip()
    return len(token) > 0


# =========================
# 轻量 FT-Transformer
# =========================
if HAS_TORCH:
    class _SimpleFTTransformerNet(nn.Module):
        def __init__(
            self,
            n_features: int,
            d_token: int = 32,
            n_heads: int = 4,
            n_layers: int = 2,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.n_features = n_features
            self.d_token = d_token

            # 每个数值特征 -> 一个 token
            self.feature_weight = nn.Parameter(torch.randn(n_features, d_token) * 0.02)
            self.feature_bias = nn.Parameter(torch.zeros(n_features, d_token))

            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_token,
                nhead=n_heads,
                dim_feedforward=d_token * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                encoder_layer=encoder_layer,
                num_layers=n_layers,
            )

            self.norm = nn.LayerNorm(d_token)
            self.head = nn.Linear(d_token, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, F]
            tokens = x.unsqueeze(-1) * self.feature_weight.unsqueeze(0) + self.feature_bias.unsqueeze(0)
            cls = self.cls_token.expand(x.size(0), -1, -1)
            x_all = torch.cat([cls, tokens], dim=1)  # [B, 1+F, d_token]
            x_all = self.encoder(x_all)
            cls_out = self.norm(x_all[:, 0, :])
            logit = self.head(cls_out).squeeze(-1)
            return logit


    class SimpleFTTransformerClassifier(ClassifierMixin, BaseEstimator):
        _estimator_type = "classifier"

        def __init__(
            self,
            d_token: int = 32,
            n_heads: int = 4,
            n_layers: int = 2,
            dropout: float = 0.1,
            lr: float = 1e-3,
            weight_decay: float = 1e-4,
            batch_size: int = 64,
            max_epochs: int = 100,
            patience: int = 10,
            val_size: float = 0.15,
            device: str = "auto",
            random_state: int = RANDOM_STATE,
        ) -> None:
            self.d_token = d_token
            self.n_heads = n_heads
            self.n_layers = n_layers
            self.dropout = dropout
            self.lr = lr
            self.weight_decay = weight_decay
            self.batch_size = batch_size
            self.max_epochs = max_epochs
            self.patience = patience
            self.val_size = val_size
            self.device = device
            self.random_state = random_state

        def __sklearn_tags__(self):
            tags = super().__sklearn_tags__()
            tags.estimator_type = "classifier"
            return tags

        def _resolve_device(self) -> str:
            if self.device != "auto":
                return self.device
            if HAS_TORCH and torch.cuda.is_available():
                return "cuda"
            return "cpu"

        def fit(self, X, y):
            if not HAS_TORCH:
                raise ImportError("未安装 torch，无法使用 FT-Transformer。")

            set_seed(self.random_state)

            X = np.asarray(X, dtype=np.float32)
            y = np.asarray(y, dtype=np.float32)

            X_train, X_val, y_train, y_val = train_test_split(
                X,
                y,
                test_size=self.val_size,
                stratify=y,
                random_state=self.random_state,
            )

            self.n_features_in_ = X.shape[1]
            self.device_ = self._resolve_device()

            self.model_ = _SimpleFTTransformerNet(
                n_features=self.n_features_in_,
                d_token=self.d_token,
                n_heads=self.n_heads,
                n_layers=self.n_layers,
                dropout=self.dropout,
            ).to(self.device_)

            train_ds = TensorDataset(
                torch.tensor(X_train, dtype=torch.float32),
                torch.tensor(y_train, dtype=torch.float32),
            )
            val_ds = TensorDataset(
                torch.tensor(X_val, dtype=torch.float32),
                torch.tensor(y_val, dtype=torch.float32),
            )

            train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

            pos_count = max(float((y_train == 1).sum()), 1.0)
            neg_count = max(float((y_train == 0).sum()), 1.0)
            pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32).to(self.device_)

            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            optimizer = torch.optim.AdamW(
                self.model_.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
            )

            best_state = None
            best_val_loss = float("inf")
            wait = 0

            for _ in range(self.max_epochs):
                self.model_.train()
                for xb, yb in train_loader:
                    xb = xb.to(self.device_)
                    yb = yb.to(self.device_)

                    optimizer.zero_grad()
                    logits = self.model_(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    optimizer.step()

                self.model_.eval()
                val_losses = []
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb = xb.to(self.device_)
                        yb = yb.to(self.device_)
                        logits = self.model_(xb)
                        loss = criterion(logits, yb)
                        val_losses.append(loss.item())

                mean_val_loss = float(np.mean(val_losses))

                if mean_val_loss < best_val_loss:
                    best_val_loss = mean_val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break

            if best_state is not None:
                self.model_.load_state_dict(best_state)

            self.classes_ = np.array([0, 1], dtype=np.int64)
            self.is_fitted_ = True
            return self

        def predict_proba(self, X):
            if not getattr(self, "is_fitted_", False):
                raise RuntimeError("模型尚未训练，请先调用 fit。")

            X = np.asarray(X, dtype=np.float32)
            X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device_)

            self.model_.eval()
            with torch.no_grad():
                logits = self.model_(X_tensor)
                probs = torch.sigmoid(logits).cpu().numpy()

            probs = np.clip(probs, 1e-6, 1 - 1e-6)
            return np.column_stack([1 - probs, probs])

        def predict(self, X):
            probs = self.predict_proba(X)[:, 1]
            return (probs >= 0.5).astype(int)


# =========================
# TabPFN sklearn wrapper
# =========================
class TabPFNWrapper(ClassifierMixin, BaseEstimator):
    _estimator_type = "classifier"

    def __init__(
        self,
        device: str = "auto",
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.device = device
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        if HAS_TORCH and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def fit(self, X, y):
        if not HAS_TABPFN:
            raise ImportError(f"未安装或无法导入 tabpfn。原因: {TABPFN_IMPORT_ERROR}")
        if not has_tabpfn_token():
            raise ImportError(
                "未检测到环境变量 TABPFN_TOKEN。"
                "请先接受 TabPFN license，并设置 TABPFN_TOKEN 后再运行。"
            )

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)

        device = self._resolve_device()

        init_errors = []
        model = None

        for kwargs in [
            {"device": device, "N_ensemble_configurations": 16},
            {"device": device},
            {},
        ]:
            try:
                model = TabPFNClassifier(**kwargs)
                break
            except Exception as e:
                init_errors.append((kwargs, repr(e)))

        if model is None:
            raise RuntimeError(f"TabPFN 初始化失败: {init_errors}")

        self.model_ = model
        self.model_.fit(X, y)
        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.is_fitted_ = True
        return self

    def predict_proba(self, X):
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("模型尚未训练，请先调用 fit。")
        X = np.asarray(X, dtype=np.float32)
        probs = self.model_.predict_proba(X)
        probs = np.clip(probs, 1e-6, 1 - 1e-6)
        return probs

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)


# =========================
# 构建模型池
# =========================
def build_model_registry(y_train: pd.Series) -> Dict[str, object]:
    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    models: Dict[str, object] = {
        "logistic": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            solver="lbfgs",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    if HAS_XGB:
        models["xgboost"] = XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
        )

    if HAS_LGBM:
        models["lightgbm"] = LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )

    if HAS_CATBOOST:
        models["catboost"] = CatBoostClassifier(
            iterations=500,
            depth=4,
            learning_rate=0.05,
            loss_function="Logloss",
            eval_metric="AUC",
            auto_class_weights="Balanced",
            random_seed=RANDOM_STATE,
            verbose=False,
        )

    if HAS_TORCH:
        models["ft_transformer"] = SimpleFTTransformerClassifier(
            d_token=32,
            n_heads=4,
            n_layers=2,
            dropout=0.1,
            lr=1e-3,
            batch_size=64,
            max_epochs=100,
            patience=10,
            val_size=0.15,
            device="auto",
            random_state=RANDOM_STATE,
        )

    # 只有 tabpfn 可导入 且 token 已设置，才加入模型池
    if HAS_TABPFN and has_tabpfn_token():
        models["tabpfn"] = TabPFNWrapper(
            device="auto",
            random_state=RANDOM_STATE,
        )

    return models


def needs_scaling(model_name: str) -> bool:
    return model_name in {"logistic", "ft_transformer", "tabpfn"}


def build_pipeline(imputer_pipeline: Pipeline, model_name: str, model: object) -> Pipeline:
    if needs_scaling(model_name):
        return Pipeline(
            steps=[
                ("imputer", clone(imputer_pipeline)),
                ("scaler", StandardScaler()),
                ("model", clone(model)),
            ]
        )
    return Pipeline(
        steps=[
            ("imputer", clone(imputer_pipeline)),
            ("model", clone(model)),
        ]
    )


# =========================
# CV 评估
# =========================
def evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    imputers: Dict[str, Pipeline],
    models: Dict[str, object],
) -> pd.DataFrame:
    cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=2,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "balanced_acc": "balanced_accuracy",
    }

    modern_models = {"ft_transformer", "tabpfn"}
    rows = []

    for imp_name, imp in imputers.items():
        for model_name, model in models.items():
            print(f"[INFO] Running CV | imputer={imp_name:<6} | model={model_name}")

            pipeline = build_pipeline(
                imputer_pipeline=imp,
                model_name=model_name,
                model=model,
            )

            try:
                cv_result = cross_validate(
                    estimator=pipeline,
                    X=X_train,
                    y=y_train,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=1,
                    return_train_score=False,
                    error_score="raise",
                )

                row = {
                    "imputer": imp_name,
                    "model": model_name,
                    "is_modern_model": int(model_name in modern_models),
                    "auc_mean": float(np.mean(cv_result["test_auc"])),
                    "auc_std": float(np.std(cv_result["test_auc"])),
                    "f1_mean": float(np.mean(cv_result["test_f1"])),
                    "f1_std": float(np.std(cv_result["test_f1"])),
                    "recall_mean": float(np.mean(cv_result["test_recall"])),
                    "precision_mean": float(np.mean(cv_result["test_precision"])),
                    "balanced_acc_mean": float(np.mean(cv_result["test_balanced_acc"])),
                }
                rows.append(row)

            except Exception as e:
                print(f"[WARN] 组合失败: imputer={imp_name}, model={model_name}, error={repr(e)}")

    if len(rows) == 0:
        return pd.DataFrame(columns=[
            "imputer", "model", "is_modern_model", "auc_mean", "auc_std",
            "f1_mean", "f1_std", "recall_mean", "precision_mean", "balanced_acc_mean"
        ])

    results_df = pd.DataFrame(rows).sort_values(
        by=["auc_mean", "f1_mean", "balanced_acc_mean"],
        ascending=False,
    ).reset_index(drop=True)

    return results_df


def save_config(row: pd.Series, save_path: str) -> None:
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(row.to_dict(), f, indent=2, ensure_ascii=False)
    print(f"[INFO] 已保存配置到: {save_path}")


def main() -> None:
    set_seed(RANDOM_STATE)

    csv_path = "diabetes.csv"

    df = load_data(csv_path)
    df = replace_pseudo_missing(df)
    data_bundle = stratified_split(df)

    X_train = data_bundle.X_train
    y_train = data_bundle.y_train

    print("\n[INFO] 只在 train 集上做CV，本步不使用 calib/test。")
    print(f"[INFO] Train shape: {X_train.shape}, positive rate: {y_train.mean():.4f}")

    imputers = build_imputers()
    models = build_model_registry(y_train)

    print("\n[INFO] 可用模型列表:")
    for name in models.keys():
        print(f" - {name}")

    if HAS_TABPFN and not has_tabpfn_token():
        print(
            "\n[INFO] 已检测到安装了 tabpfn，但未设置 TABPFN_TOKEN，"
            "因此本次不会把 TabPFN 加入模型池。"
        )
    elif not HAS_TABPFN:
        print(f"\n[INFO] 当前 tabpfn 不可用，原因: {TABPFN_IMPORT_ERROR}")

    results_df = evaluate_models(
        X_train=X_train,
        y_train=y_train,
        imputers=imputers,
        models=models,
    )

    if len(results_df) == 0:
        print("\n[WARN] 没有任何成功结果，请先检查环境或模型导入错误。")
        return

    print("\n========== Upgraded Baseline CV Results ==========")
    print(results_df.to_string(index=False))

    results_df.to_csv("baseline_cv_results_upgraded.csv", index=False, encoding="utf-8-sig")
    print("\n[INFO] 结果已保存到 baseline_cv_results_upgraded.csv")

    best_overall = results_df.iloc[0]
    save_config(best_overall, "best_baseline_config.json")

    modern_df = results_df[results_df["is_modern_model"] == 1].copy()
    if len(modern_df) > 0:
        best_modern = modern_df.iloc[0]
        save_config(best_modern, "best_modern_config.json")
        print("\n[INFO] 现代模型最优组合：")
        print(best_modern.to_dict())
    else:
        print("\n[INFO] 当前没有可用的现代模型结果，因此未生成 best_modern_config.json")

    print("1) best_baseline_config.json -> 整体最优")
    print("2) best_modern_config.json   -> 现代模型最优（如果有）")


if __name__ == "__main__":
    main()