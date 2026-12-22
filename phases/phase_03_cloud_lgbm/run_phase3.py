"""Phase 3 (Independent): Main Cloud Model (LightGBM Multiclass + Temperature Calibration).

Input contract (reads ONLY Phase 1 outputs):
  - ../phase_01_data_prep/outputs/train_ready_dataset.csv
  - ../phase_01_data_prep/outputs/feature_schema.json

Output contract (written to ./outputs/):
  - lgbm_cloud_v1.joblib
  - lgbm_cloud_v1_calibrator.json
  - oof_predictions_phase3.csv
  - phase3_metrics.json
  - phase3_confusion_matrix.png
  - phase3_calibration_curve.png
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.preprocessing import label_binarize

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


def fit_temperature(raw_logits: np.ndarray, y_true: np.ndarray) -> float:
    """Single-scalar temperature scaling (portable to FastAPI / any runtime)."""

    def obj(t: float) -> float:
        p = softmax(raw_logits / t, axis=1)
        return float(log_loss(y_true, np.clip(p, 1e-12, 1.0)))

    res = minimize_scalar(obj, bounds=(0.25, 5.0), method="bounded")
    return float(res.x)


def cv_train_lgbm(
    df: pd.DataFrame,
    features: list[str],
    target_col: str,
    fold_col: str,
    n_classes: int,
    params: dict,
):
    y = df[target_col].to_numpy(dtype=int)
    folds = df[fold_col].to_numpy(dtype=int)
    X = df[features]

    oof_logits = np.zeros((len(df), n_classes), dtype=float)
    oof_probs = np.zeros((len(df), n_classes), dtype=float)
    best_iters = []
    gain_imps = np.zeros(len(features), dtype=float)

    for f in sorted(np.unique(folds)):
        tr_mask = folds != f
        va_mask = folds == f

        model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            class_weight="balanced",
            n_estimators=1200,
            random_state=RANDOM_SEED + int(f),
            n_jobs=-1,
            verbose=-1,
            **params,
        )
        model.fit(
            X.iloc[tr_mask],
            y[tr_mask],
            eval_set=[(X.iloc[va_mask], y[va_mask])],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        best_iter = int(model.best_iteration_ or model.n_estimators)
        best_iters.append(best_iter)
        oof_logits[va_mask] = model.predict(X.iloc[va_mask], raw_score=True)
        oof_probs[va_mask] = model.predict_proba(X.iloc[va_mask])
        gain_imps += model.booster_.feature_importance(importance_type="gain")

    gain_imps /= len(np.unique(folds))
    return oof_probs, oof_logits, best_iters, gain_imps


def plot_confusion_matrix(res: dict, class_names: list[str], title: str, save_path: Path) -> None:
    cm = np.array(res["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.8, 4.9))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_title(f"{title}\nMacro F1={res['macro_f1']:.3f} | HS Recall={res['heat_stroke_recall']:.3f}")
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
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_calibration(y_true: np.ndarray, p_raw: np.ndarray, p_cal: np.ndarray, class_names: list[str], save_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, cls_idx in zip(axes, [2, 3]):
        y_bin = (y_true == cls_idx).astype(int)
        pt_r, pp_r = calibration_curve(y_bin, p_raw[:, cls_idx], n_bins=10, strategy="uniform")
        pt_c, pp_c = calibration_curve(y_bin, p_cal[:, cls_idx], n_bins=10, strategy="uniform")
        ax.plot([0, 1], [0, 1], "k--", label="Perfect")
        ax.plot(pp_r, pt_r, "o-", label="Raw LightGBM")
        ax.plot(pp_c, pt_c, "s-", label="Temp-Calibrated")
        ax.set_title(f"Calibration: {class_names[cls_idx]} (class {cls_idx})")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.legend()
        ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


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

    configs = {
        "reg_shallow": {
            "learning_rate": 0.05,
            "num_leaves": 15,
            "max_depth": 5,
            "min_child_samples": 30,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
        },
        "balanced_mid": {
            "learning_rate": 0.04,
            "num_leaves": 31,
            "max_depth": 7,
            "min_child_samples": 20,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.2,
            "reg_lambda": 1.0,
        },
        "strong_reg": {
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 45,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
        },
    }

    all_results = {}
    best_key = None
    best_score = float("inf")
    best_bundle = None

    print("--- LightGBM Config & Feature Comparison (5-fold StratifiedGroupKFold) ---")
    for feat_label, feats in [("core", core_feats), ("full", full_feats)]:
        for cfg_name, params in configs.items():
            key = f"lgbm_{feat_label}_{cfg_name}"
            oof_p, oof_logits, best_iters, gain_imps = cv_train_lgbm(
                df, feats, target_col, fold_col, len(class_names), params
            )
            res = evaluate_oof(y, oof_p, class_names)
            res["params"] = params
            res["feature_set"] = feats
            res["median_best_iteration"] = int(np.median(best_iters))
            res["best_iterations_per_fold"] = best_iters
            res["gain_importance"] = {
                f: round(float(imp), 2)
                for f, imp in sorted(zip(feats, gain_imps), key=lambda kv: kv[1], reverse=True)
            }
            all_results[key] = res
            print(
                f"[{key:26s}] Acc={res['accuracy']:.4f} | MacroF1={res['macro_f1']:.4f} | "
                f"LogLoss={res['log_loss']:.4f} | Brier={res['brier_score']:.4f} | "
                f"PR-AUC={res['macro_pr_auc']:.4f} | HS_Recall={res['heat_stroke_recall']:.4f} | "
                f"iter={res['median_best_iteration']}"
            )
            if res["log_loss"] < best_score:
                best_score = res["log_loss"]
                best_key = key
                best_bundle = (feat_label, feats, params, oof_p, oof_logits, best_iters)

    feat_label, best_feats, best_params, best_oof_p, best_oof_logits, best_iters = best_bundle
    print(f"\nSelected best LightGBM config: {best_key} (OOF LogLoss={best_score:.5f})")

    # Fit portable out-of-fold temperature scaling.
    # Evaluate temperature scaling with nested fold-wise fit so metrics stay honest.
    folds = df[fold_col].to_numpy(dtype=int)
    oof_cal_p = np.zeros_like(best_oof_p)
    fold_temps = []
    for f in sorted(np.unique(folds)):
        tr_m = folds != f
        va_m = folds == f
        t_f = fit_temperature(best_oof_logits[tr_m], y[tr_m])
        fold_temps.append(t_f)
        oof_cal_p[va_m] = softmax(best_oof_logits[va_m] / t_f, axis=1)

    global_temp = fit_temperature(best_oof_logits, y)
    cal_res = evaluate_oof(y, oof_cal_p, class_names)
    cal_res["temperature_nested_mean"] = round(float(np.mean(fold_temps)), 4)
    cal_res["temperature_global_deploy"] = round(float(global_temp), 4)
    cal_res["fold_temperatures"] = [round(t, 4) for t in fold_temps]
    all_results["lgbm_best_calibrated"] = cal_res
    print(
        f"[{'lgbm_best_calibrated':26s}] Acc={cal_res['accuracy']:.4f} | MacroF1={cal_res['macro_f1']:.4f} | "
        f"LogLoss={cal_res['log_loss']:.4f} | Brier={cal_res['brier_score']:.4f} | "
        f"PR-AUC={cal_res['macro_pr_auc']:.4f} | HS_Recall={cal_res['heat_stroke_recall']:.4f} | "
        f"T={global_temp:.3f}"
    )

    # Also keep best core-only LightGBM trained for hardware-matched comparisons.
    best_core_key = min(
        (k for k in all_results if k.startswith("lgbm_core_")),
        key=lambda k: all_results[k]["log_loss"],
    )
    core_params = all_results[best_core_key]["params"]
    core_n_est = max(50, all_results[best_core_key]["median_best_iteration"])
    core_model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(class_names),
        class_weight="balanced",
        n_estimators=core_n_est,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
        **core_params,
    ).fit(df[core_feats], y)

    # Fit final production-prototype LightGBM on all 5,000 rows.
    final_n_est = max(50, int(np.median(best_iters)))
    final_model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(class_names),
        class_weight="balanced",
        n_estimators=final_n_est,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
        **best_params,
    ).fit(df[best_feats], y)

    joblib.dump(
        {
            "model": final_model,
            "features": best_feats,
            "class_names": class_names,
            "config_name": best_key,
            "n_estimators": final_n_est,
            "temperature": round(float(global_temp), 6),
        },
        OUT_DIR / "lgbm_cloud_v1.joblib",
    )
    final_model.booster_.save_model(str(OUT_DIR / "lgbm_cloud_v1.txt"))
    joblib.dump(
        {
            "model": core_model,
            "features": core_feats,
            "class_names": class_names,
            "config_name": best_core_key,
            "n_estimators": core_n_est,
        },
        OUT_DIR / "lgbm_cloud_v1_core7.joblib",
    )
    core_model.booster_.save_model(str(OUT_DIR / "lgbm_cloud_v1_core7.txt"))
    (OUT_DIR / "lgbm_cloud_v1_calibrator.json").write_text(
        json.dumps(
            {
                "method": "temperature_scaling_softmax",
                "formula": "softmax(raw_logits / temperature)",
                "temperature": round(float(global_temp), 6),
                "fold_temperatures": [round(t, 4) for t in fold_temps],
                "model_config": best_key,
                "features": best_feats,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    oof_df = df[["user_id", fold_col, target_col]].copy()
    for ci in range(len(class_names)):
        oof_df[f"lgbm_best_raw_p{ci}"] = best_oof_p[:, ci]
        oof_df[f"lgbm_best_cal_p{ci}"] = oof_cal_p[:, ci]
        oof_df[f"lgbm_best_raw_logit{ci}"] = best_oof_logits[:, ci]
    oof_df.to_csv(OUT_DIR / "oof_predictions_phase3.csv", index=False)

    (OUT_DIR / "phase3_metrics.json").write_text(
        json.dumps(
            {
                "phase": "phase_03_cloud_lgbm",
                "selected_best": best_key,
                "selected_best_core": best_core_key,
                "models": all_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_confusion_matrix(
        cal_res,
        class_names,
        f"LightGBM Calibrated ({best_key})",
        OUT_DIR / "phase3_confusion_matrix.png",
    )
    plot_calibration(
        y, best_oof_p, oof_cal_p, class_names, OUT_DIR / "phase3_calibration_curve.png"
    )
    print(f"=== PHASE 3 COMPLETE === Outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
