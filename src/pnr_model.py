"""
pnr_model.py
------------
Trains and evaluates the PNR / Waitlist confirmation model.
Target: Beat IRCTC baseline → Accuracy > 67.1%, ROC-AUC > 0.75

Usage:
    python src/pnr_model.py
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    classification_report, ConfusionMatrixDisplay, confusion_matrix
)
import xgboost as xgb
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import load_pnr_dataset, save_processed
from features import engineer_pnr_features

MODELS_DIR  = os.path.join(os.path.dirname(__file__), "..", "models")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# IRCTC official baseline to beat
IRCTC_ACCURACY = 0.671
IRCTC_AUC      = 0.75


def find_target(df: pd.DataFrame) -> str:
    candidates = ["confirmed", "is_confirmed", "status", "target", "label",
                  "confirmation_status", "will_confirm"]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"No target column found. Columns: {list(df.columns)}")


def train():
    print("\n[pnr_model] === PNR TRAIN PHASE ===")
    df = load_pnr_dataset()
    target = find_target(df)
    print(f"[pnr_model] Target column: '{target}'")

    df = engineer_pnr_features(df)
    save_processed(df, "pnr_features.csv")

    X = df.drop(columns=[c for c in [target] if c in df.columns])
    y = df[target]
    X = X.select_dtypes(include=[np.number]).fillna(0)

    print(f"[pnr_model] Feature matrix: {X.shape[0]:,} rows × {X.shape[1]} features")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Individual models ─────────────────────────────────────────────────────
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    xgbc = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        use_label_encoder=False, eval_metric="logloss",
        random_state=42, verbosity=0, n_jobs=-1
    )
    lgbc = lgb.LGBMClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        random_state=42, verbosity=-1, n_jobs=-1
    )

    # ── Ensemble (Voting) ─────────────────────────────────────────────────────
    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("xgb", xgbc), ("lgb", lgbc)],
        voting="soft",
        n_jobs=-1
    )

    print("[pnr_model] Fitting ensemble (RF + XGBoost + LightGBM)...")
    ensemble.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_pred = ensemble.predict(X_test)
    y_prob = ensemble.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    f1  = f1_score(y_test, y_pred, average="weighted")

    print(f"\n  [PNR Ensemble] Results:")
    print(f"    Accuracy : {acc:.4f}  (IRCTC baseline: {IRCTC_ACCURACY:.3f}  {'✓ BEAT' if acc > IRCTC_ACCURACY else '✗ not beat'})")
    print(f"    ROC-AUC  : {auc:.4f}  (IRCTC baseline: {IRCTC_AUC:.2f}      {'✓ BEAT' if auc > IRCTC_AUC else '✗ not beat'})")
    print(f"    F1 Score : {f1:.4f}")
    print(f"\n  Classification Report:\n{classification_report(y_test, y_pred)}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Greens")
    plt.title("PNR Ensemble — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "cm_pnr_ensemble.png"), dpi=150)
    plt.close()

    # Comparison with baseline
    _plot_baseline_comparison(acc, auc)

    # Save model
    model_path = os.path.join(MODELS_DIR, "pnr_model.pkl")
    joblib.dump({"model": ensemble, "features": list(X.columns)}, model_path)
    print(f"\n[pnr_model] Model saved: {model_path}")
    return {"accuracy": acc, "roc_auc": auc, "f1": f1}


def _plot_baseline_comparison(acc: float, auc: float):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (metric, our_val, base_val, label) in zip(axes, [
        ("Accuracy", acc, IRCTC_ACCURACY, "Accuracy"),
        ("ROC-AUC",  auc, IRCTC_AUC,     "ROC-AUC"),
    ]):
        bars = ax.bar(["AI IRCTC\n(ours)", "IRCTC\nBaseline"],
                      [our_val, base_val],
                      color=["#2ecc71" if our_val > base_val else "#e74c3c", "#95a5a6"])
        ax.set_ylim(0, 1)
        ax.set_title(f"PNR Confirmation — {label}")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{bar.get_height():.3f}",
                    ha="center", fontsize=12, fontweight="bold")
    plt.suptitle("AI IRCTC vs IRCTC Official Baseline", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "pnr_baseline_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[pnr_model] Baseline comparison chart saved: {path}")


if __name__ == "__main__":
    train()
