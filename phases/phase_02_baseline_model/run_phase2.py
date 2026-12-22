"""Phase 2 (Independent): Baseline Models (LogisticRegression & RandomForest).

Input contract (reads ONLY Phase 1 outputs):
  - ../phase_01_data_prep/outputs/train_ready_dataset.csv
  - ../phase_01_data_prep/outputs/feature_schema.json

Output contract (written to ./outputs/):
  - logreg_baseline.joblib
  - rf_baseline.joblib
  - oof_predictions_phase2.csv
  - phase2_metrics.json
  - phase2_confusion_matrices.png
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

PHASE_DIR = Path(__file__).resolve().parent
P1_OUT = PHASE_DIR.parent / "phase_01_data_prep" / "outputs"
OUT_DIR = PHASE_DIR / "outputs"
RANDOM_SEED = 42


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    y_oh = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))


def evaluate_oof(y_true: np.ndarray, probs: np.ndarray, class_names: list[str]) -> dict:
    n_classes = len(class_names)
    preds = np.argmax(probs, axis=1)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    pr_aucs = {
        class_names[i]: round(float(average_precision_score(y_bin[:, i], probs[:, i])), 5)
        for i in range(n_classes)
    }
    cls_rep = classification_report(
        y_true, preds, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, preds, labels=list(range(n_classes)))
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 5),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 5),
        "weighted_f1": round(float(f1_score(y_true, preds, average="weighted")), 5),
        "log_loss": round(float(log_loss(y_true, np.clip(probs, 1e-12, 1.0))), 5),
        "brier_score": round(multiclass_brier(y_true, probs, n_classes), 5),
        "macro_pr_auc": round(float(np.mean(list(pr_aucs.values()))), 5),
        "per_class_pr_auc": pr_aucs,
        "heat_stroke_recall": round(float(cls_rep["Heat_Stroke"]["recall"]), 5),
        "heat_stroke_precision": round(float(cls_rep["Heat_Stroke"]["precision"]), 5),
        "heat_stroke_f1": round(float(cls_rep["Heat_Stroke"]["f1-score"]), 5),
        "confusion_matrix": cm.tolist(),
    }


def make_logreg() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    C=1.0,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )


def plot_confusion_matrices(results: dict, class_names: list[str], save_path: Path) -> None:
    keys = ["logreg_full", "rf_full"]
    titles = ["LogisticRegression (11 features)", "RandomForest (11 features)"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, key, title in zip(axes, keys, titles):
        cm = np.array(results[key]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{title}\nMacro F1={results[key]['macro_f1']:.3f} | HS Recall={results[key]['heat_stroke_recall']:.3f}")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=25, ha="right")
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_cv_model(df: pd.DataFrame, features: list[str], target_col: str, fold_col: str, n_classes: int, factory):
    y = df[target_col].to_numpy(dtype=int)
    folds = df[fold_col].to_numpy(dtype=int)
    X = df[features]
    oof_probs = np.zeros((len(df), n_classes), dtype=float)
    for f in sorted(np.unique(folds)):
        tr_mask = folds != f
        va_mask = folds == f
        model = factory()
        model.fit(X.iloc[tr_mask], y[tr_mask])
        oof_probs[va_mask] = model.predict_proba(X.iloc[va_mask])
    return oof_probs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(P1_OUT / "train_ready_dataset.csv")
    schema = json.loads((P1_OUT / "feature_schema.json").read_text(encoding="utf-8"))

    core_feats = schema["core_features"]
    full_feats = schema["full_features"]
    target_col = schema["target_column"]
    fold_col = schema["fold_column"]
    class_names = [schema["class_names"][str(i)] for i in range(schema["n_classes"])]
    y = df[target_col].to_numpy(dtype=int)

    specs = [
        ("logreg_core", core_feats, make_logreg),
        ("logreg_full", full_feats, make_logreg),
        ("rf_core", core_feats, make_rf),
        ("rf_full", full_feats, make_rf),
    ]

    metrics = {}
    oof_df = df[["user_id", fold_col, target_col]].copy()
    for name, feats, factory in specs:
        oof_probs = run_cv_model(df, feats, target_col, fold_col, len(class_names), factory)
        res = evaluate_oof(y, oof_probs, class_names)
        res["feature_set"] = feats
        res["n_features"] = len(feats)
        metrics[name] = res
        for ci in range(len(class_names)):
            oof_df[f"{name}_p{ci}"] = oof_probs[:, ci]
        print(
            f"[{name:12s}] Acc={res['accuracy']:.4f} | MacroF1={res['macro_f1']:.4f} | "
            f"LogLoss={res['log_loss']:.4f} | Brier={res['brier_score']:.4f} | "
            f"PR-AUC={res['macro_pr_auc']:.4f} | HS_Recall={res['heat_stroke_recall']:.4f}"
        )

    # Fit final full-feature baseline artifacts on all 5,000 rows.
    logreg_final = make_logreg().fit(df[full_feats], y)
    rf_final = make_rf().fit(df[full_feats], y)
    joblib.dump({"model": logreg_final, "features": full_feats, "class_names": class_names}, OUT_DIR / "logreg_baseline.joblib")
    joblib.dump({"model": rf_final, "features": full_feats, "class_names": class_names}, OUT_DIR / "rf_baseline.joblib")

    oof_df.to_csv(OUT_DIR / "oof_predictions_phase2.csv", index=False)
    (OUT_DIR / "phase2_metrics.json").write_text(
        json.dumps({"phase": "phase_02_baseline_model", "models": metrics}, indent=2), encoding="utf-8"
    )
    plot_confusion_matrices(metrics, class_names, OUT_DIR / "phase2_confusion_matrices.png")
    print(f"=== PHASE 2 COMPLETE === Outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
