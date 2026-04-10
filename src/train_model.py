"""
train_model.py
--------------
Trains and evaluates the train delay prediction model.

Usage:
    python src/train_model.py                   # train + evaluate
    python src/train_model.py --evaluate        # load saved model + evaluate
    python src/train_model.py --predict         # interactive prediction
"""

import os
import sys
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

# Project-local imports
sys.path.insert(0, os.path.dirname(__file__))
from data_loader import load_raw_delay_dataset, save_processed
from features import engineer_delay_features

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


def find_target(df: pd.DataFrame) -> str:
    candidates = ["late", "is_late", "delayed", "is_delayed", "target", "label"]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(
        f"No target column found. Columns: {list(df.columns)}"
    )


def train(df: pd.DataFrame):
    print("\n[train_model] === TRAIN PHASE ===")

    target = find_target(df)
    print(f"[train_model] Target column: '{target}'")

    df = engineer_delay_features(df)
    save_processed(df, "delay_features.csv")

    # Re-locate target after feature engineering drops columns
    if target not in df.columns:
        raise ValueError(f"Target '{target}' lost during feature engineering!")

    X = df.drop(columns=[target])
    y = df[target]

    # Keep only numeric columns
    X = X.select_dtypes(include=[np.number]).fillna(0)
    print(f"[train_model] Feature matrix: {X.shape[0]:,} rows × {X.shape[1]} features")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = {}

    # ── Baseline: Logistic Regression ────────────────────────────────────────
    print("\n[train_model] Training Logistic Regression (baseline)...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    lr = LogisticRegression(max_iter=500, random_state=42, n_jobs=-1)
    lr.fit(X_train_s, y_train)
    results["LogisticRegression"] = _evaluate(lr, X_test_s, y_test, "LogisticRegression")

    # ── XGBoost ───────────────────────────────────────────────────────────────
    print("\n[train_model] Training XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    xgb_model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)],
                  verbose=False)
    results["XGBoost"] = _evaluate(xgb_model, X_test, y_test, "XGBoost")

    # ── LightGBM ──────────────────────────────────────────────────────────────
    print("\n[train_model] Training LightGBM...")
    lgb_model = lgb.LGBMClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    lgb_model.fit(X_train, y_train)
    results["LightGBM"] = _evaluate(lgb_model, X_test, y_test, "LightGBM")

    # ── Select best model ─────────────────────────────────────────────────────
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = {"LogisticRegression": lr, "XGBoost": xgb_model, "LightGBM": lgb_model}[best_name]
    print(f"\n[train_model] Best model: {best_name}  (ROC-AUC = {results[best_name]['roc_auc']:.4f})")

    # ── Save ──────────────────────────────────────────────────────────────────
    model_path = os.path.join(MODELS_DIR, "delay_model.pkl")
    meta = {"model": best_model, "features": list(X.columns), "scaler": scaler}
    joblib.dump(meta, model_path)
    print(f"[train_model] Model saved: {model_path}")

    # ── Feature importance plot ───────────────────────────────────────────────
    _plot_feature_importance(best_model, list(X.columns), best_name)
    _plot_comparison(results)

    return results


def _evaluate(model, X_test, y_test, name: str) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_prob)
    f1      = f1_score(y_test, y_pred, average="weighted")

    print(f"\n  [{name}] Results:")
    print(f"    Accuracy  : {acc:.4f}")
    print(f"    ROC-AUC   : {auc:.4f}")
    print(f"    F1 Score  : {f1:.4f}")
    print(f"\n  Classification Report:\n{classification_report(y_test, y_pred)}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.title(f"{name} — Confusion Matrix")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, f"cm_{name.lower()}.png")
    plt.savefig(path, dpi=150)
    plt.close()

    return {"accuracy": acc, "roc_auc": auc, "f1": f1}


def _plot_feature_importance(model, feature_names: list, name: str):
    if not hasattr(model, "feature_importances_"):
        return
    importances = model.feature_importances_
    idx = np.argsort(importances)[-20:]
    plt.figure(figsize=(10, 8))
    plt.barh([feature_names[i] for i in idx], importances[idx], color="#4C72B0")
    plt.xlabel("Importance")
    plt.title(f"{name} — Top 20 Feature Importances")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, f"feat_importance_{name.lower()}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[train_model] Feature importance plot saved: {path}")


def _plot_comparison(results: dict):
    metrics = ["accuracy", "roc_auc", "f1"]
    models  = list(results.keys())
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, model in enumerate(models):
        vals = [results[model][m] for m in metrics]
        ax.bar(x + i * width, vals, width, label=model)

    ax.set_xticks(x + width)
    ax.set_xticklabels(["Accuracy", "ROC-AUC", "F1 Score"])
    ax.set_ylim(0, 1)
    ax.set_title("Model Comparison — Train Delay Prediction")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[train_model] Comparison chart saved: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true", help="Evaluate saved model")
    parser.add_argument("--predict",  action="store_true", help="Run sample prediction")
    args = parser.parse_args()

    if args.predict:
        model_path = os.path.join(MODELS_DIR, "delay_model.pkl")
        if not os.path.exists(model_path):
            print("[ERROR] No saved model found. Run training first.")
            sys.exit(1)
        meta  = joblib.load(model_path)
        model = meta["model"]
        feats = meta["features"]
        sample = pd.DataFrame([{f: 0 for f in feats}])
        prob   = model.predict_proba(sample)[0][1]
        print(f"[predict] Sample prediction probability (late): {prob:.4f}")
    else:
        df = load_raw_delay_dataset()
        train(df)
