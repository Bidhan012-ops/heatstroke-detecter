"""Phase 4 (Independent): Evaluation Audit — Comparison, SHAP, Noise Stress Test, Dataset A Check.

Input contract:
  - ../phase_01_data_prep/outputs/{train_ready_dataset.csv, running_check_dataset.csv, feature_schema.json}
  - ../phase_02_baseline_model/outputs/{phase2_metrics.json, logreg_baseline.joblib, rf_baseline.joblib} (optional)
  - ../phase_03_cloud_lgbm/outputs/{phase3_metrics.json, lgbm_cloud_v1.joblib} (optional)

Output contract (written to ./outputs/):
  - phase4_audit_report.json
  - phase4_model_comparison.csv
  - phase4_shap_importance.png
  - phase4_noise_robustness.png
  - phase4_running_sanity_check.png
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score

PHASE_DIR = Path(__file__).resolve().parent
P1_OUT = PHASE_DIR.parent / "phase_01_data_prep" / "outputs"
P2_OUT = PHASE_DIR.parent / "phase_02_baseline_model" / "outputs"
P3_OUT = PHASE_DIR.parent / "phase_03_cloud_lgbm" / "outputs"
OUT_DIR = PHASE_DIR / "outputs"
RANDOM_SEED = 42


def build_comparison_table() -> pd.DataFrame:
    rows = []
    if (P2_OUT / "phase2_metrics.json").exists():
        m2 = json.loads((P2_OUT / "phase2_metrics.json").read_text(encoding="utf-8"))["models"]
        for k, v in m2.items():
            rows.append(
                {
                    "phase": "phase_02_baseline",
                    "model": k,
                    "n_features": v["n_features"],
                    "accuracy": v["accuracy"],
                    "macro_f1": v["macro_f1"],
                    "weighted_f1": v["weighted_f1"],
                    "log_loss": v["log_loss"],
                    "brier_score": v["brier_score"],
                    "macro_pr_auc": v["macro_pr_auc"],
                    "heat_stroke_recall": v["heat_stroke_recall"],
                    "heat_stroke_precision": v["heat_stroke_precision"],
                }
            )
    if (P3_OUT / "phase3_metrics.json").exists():
        p3 = json.loads((P3_OUT / "phase3_metrics.json").read_text(encoding="utf-8"))
        best_key = p3["selected_best"]
        best_core = p3["selected_best_core"]
        for k in dict.fromkeys([best_core, best_key, "lgbm_best_calibrated"]):
            v = p3["models"][k]
            rows.append(
                {
                    "phase": "phase_03_cloud_lgbm",
                    "model": k,
                    "n_features": len(v.get("feature_set", p3["models"][best_key]["feature_set"])),
                    "accuracy": v["accuracy"],
                    "macro_f1": v["macro_f1"],
                    "weighted_f1": v["weighted_f1"],
                    "log_loss": v["log_loss"],
                    "brier_score": v["brier_score"],
                    "macro_pr_auc": v["macro_pr_auc"],
                    "heat_stroke_recall": v["heat_stroke_recall"],
                    "heat_stroke_precision": v["heat_stroke_precision"],
                }
            )
    comp = pd.DataFrame(rows).sort_values("log_loss", ascending=True).reset_index(drop=True)
    return comp


def _predict_raw(booster: lgb.Booster, X_df: pd.DataFrame, features: list[str]) -> np.ndarray:
    arr = np.ascontiguousarray(X_df[features].to_numpy(dtype=np.float64))
    return booster.predict(arr, raw_score=True, num_threads=1)


def run_importance_audit(df: pd.DataFrame, booster: lgb.Booster, features: list[str], class_names: list[str], temperature: float, target_col: str, save_path: Path) -> dict:
    """Computes LightGBM Gain Importance + Exact TreeSHAP (pred_contrib) + Permutation Δ Log Loss."""
    arr_X = np.ascontiguousarray(df[features].to_numpy(dtype=np.float64))
    y = df[target_col].to_numpy(dtype=int)

    gain_raw = booster.feature_importance(importance_type="gain")
    gain_pct = 100.0 * gain_raw / max(gain_raw.sum(), 1e-12)

    base_logits = booster.predict(arr_X, raw_score=True, num_threads=1)
    base_probs = softmax(base_logits / temperature, axis=1)
    base_ll = float(log_loss(y, np.clip(base_probs, 1e-12, 1.0)))
    base_preds = np.argmax(base_probs, axis=1)
    base_hs_rec = float(recall_score((y == 3).astype(int), (base_preds == 3).astype(int), zero_division=0))

    rng = np.random.default_rng(RANDOM_SEED)
    perm_ll_drop = np.zeros(len(features), dtype=float)
    hs_drop = np.zeros(len(features), dtype=float)
    for fi in range(len(features)):
        lls, recs = [], []
        for _ in range(6):
            Xp = arr_X.copy()
            Xp[:, fi] = rng.permutation(Xp[:, fi])
            logits_p = booster.predict(Xp, raw_score=True, num_threads=1)
            probs_p = softmax(logits_p / temperature, axis=1)
            lls.append(float(log_loss(y, np.clip(probs_p, 1e-12, 1.0))) - base_ll)
            preds_p = np.argmax(probs_p, axis=1)
            recs.append(base_hs_rec - float(recall_score((y == 3).astype(int), (preds_p == 3).astype(int), zero_division=0)))
        perm_ll_drop[fi] = float(np.mean(lls))
        hs_drop[fi] = float(np.mean(recs))

    # Native LightGBM TreeSHAP contributions (fast & exact, single-threaded for Windows safety).
    sub_idx = rng.choice(len(arr_X), size=min(1000, len(arr_X)), replace=False)
    contrib = booster.predict(arr_X[sub_idx], pred_contrib=True, num_threads=1)
    # Shape: (N, C * (F + 1)) -> reshape to (N, C, F + 1), drop bias term
    n_classes = len(class_names)
    n_feats = len(features)
    contrib_3d = contrib.reshape(len(sub_idx), n_classes, n_feats + 1)[:, :, :n_feats]
    shap_overall = np.mean(np.abs(contrib_3d), axis=(0, 1))
    shap_hs = np.mean(np.abs(contrib_3d[:, 3, :]), axis=0)

    order_s = np.argsort(shap_overall)
    order_hs = np.argsort(shap_hs)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    axes[0].barh([features[i] for i in order_s], shap_overall[order_s], color="#2b8a3e")
    axes[0].set_title("Mean |TreeSHAP| — All 4 Risk Classes")
    axes[0].set_xlabel("Mean |SHAP value| (log-odds impact)")

    axes[1].barh([features[i] for i in order_hs], shap_hs[order_hs], color="#c92a2a")
    axes[1].set_title(f"Mean |TreeSHAP| — {class_names[3]} (Class 3)")
    axes[1].set_xlabel("Mean |SHAP value| (log-odds impact)")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    return {
        "method": "native_lightgbm_treeshap_plus_gain_and_permutation",
        "gain_pct": {
            features[i]: round(float(gain_pct[i]), 3)
            for i in np.argsort(gain_pct)[::-1]
        },
        "overall_mean_abs_shap": {
            features[i]: round(float(shap_overall[i]), 4)
            for i in np.argsort(shap_overall)[::-1]
        },
        "heat_stroke_mean_abs_shap": {
            features[i]: round(float(shap_hs[i]), 4)
            for i in np.argsort(shap_hs)[::-1]
        },
        "perm_delta_log_loss": {
            features[i]: round(float(perm_ll_drop[i]), 5)
            for i in np.argsort(perm_ll_drop)[::-1]
        },
        "perm_heat_stroke_recall_drop": {
            features[i]: round(float(hs_drop[i]), 5)
            for i in np.argsort(hs_drop)[::-1]
        },
    }


def run_noise_stress_test(df: pd.DataFrame, booster: lgb.Booster, features: list[str], temperature: float, target_col: str, save_path: Path) -> list[dict]:
    """Tests how sharply accuracy/recall drops when realistic wristband sensor noise is added."""
    rng = np.random.default_rng(RANDOM_SEED)
    y = df[target_col].to_numpy(dtype=int)

    levels = [
        ("Clean (0x)", {}),
        (
            "Light",
            {
                "body_temp_c": 0.15,
                "ambient_temp_c": 0.5,
                "temp_rise_rate_c_per_min": 0.01,
                "heart_rate_bpm": 2.0,
                "gps_speed_kmh": 0.3,
            },
        ),
        (
            "Moderate",
            {
                "body_temp_c": 0.30,
                "ambient_temp_c": 1.0,
                "temp_rise_rate_c_per_min": 0.02,
                "heart_rate_bpm": 5.0,
                "gps_speed_kmh": 0.6,
            },
        ),
        (
            "Heavy",
            {
                "body_temp_c": 0.50,
                "ambient_temp_c": 2.0,
                "temp_rise_rate_c_per_min": 0.04,
                "heart_rate_bpm": 10.0,
                "gps_speed_kmh": 1.2,
            },
        ),
        (
            "Extreme",
            {
                "body_temp_c": 0.80,
                "ambient_temp_c": 3.0,
                "temp_rise_rate_c_per_min": 0.06,
                "heart_rate_bpm": 15.0,
                "gps_speed_kmh": 2.0,
            },
        ),
    ]

    results = []
    X_base = df[features].copy()
    for label, sigmas in levels:
        Xn = X_base.copy()
        for col, sigma in sigmas.items():
            if col in Xn.columns:
                Xn[col] = Xn[col] + rng.normal(0.0, sigma, size=len(Xn))
        # Recompute derived hr_delta_bpm consistently after HR noise.
        if {"hr_delta_bpm", "heart_rate_bpm", "hr_baseline_bpm"}.issubset(Xn.columns):
            Xn["hr_delta_bpm"] = Xn["heart_rate_bpm"] - Xn["hr_baseline_bpm"]
        if "gps_speed_kmh" in Xn.columns:
            Xn["gps_speed_kmh"] = Xn["gps_speed_kmh"].clip(lower=0.0)

        logits = _predict_raw(booster, Xn, features)
        probs = softmax(logits / temperature, axis=1)
        preds = np.argmax(probs, axis=1)
        hs_rec = float(recall_score((y == 3).astype(int), (preds == 3).astype(int), zero_division=0))
        results.append(
            {
                "noise_level": label,
                "sigmas": sigmas,
                "accuracy": round(float(accuracy_score(y, preds)), 4),
                "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
                "heat_stroke_recall": round(hs_rec, 4),
                "log_loss": round(float(log_loss(y, np.clip(probs, 1e-12, 1.0))), 4),
            }
        )

    labels = [r["noise_level"] for r in results]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(labels, [r["accuracy"] for r in results], "o-", label="Accuracy")
    ax.plot(labels, [r["macro_f1"] for r in results], "s-", label="Macro F1")
    ax.plot(labels, [r["heat_stroke_recall"] for r in results], "^-", color="#c92a2a", label="Heat Stroke Recall (Class 3)")
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("LightGBM Robustness Under Wristband Sensor Noise\n(In-sample prototype check — expect lower scores on real human data)")
    ax.grid(alpha=0.25)
    ax.legend()
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return results


def run_dataset_a_sanity_check(run_df: pd.DataFrame, booster: lgb.Booster, features: list[str], temperature: float, save_path: Path) -> dict:
    """Reality-checks model monotonicity on real 10 km runners WITHOUT faking skin_temp as core temp."""
    corr_cols = ["kilometer", "speed", "wbgt", "dry_temp", "relative_humidity", "heart_rate", "skin_temp"]
    corr_matrix = run_df[corr_cols].corr().round(3)

    def probe_risk(body_temp_fixed: float | None, rise_rate: float) -> pd.DataFrame:
        probe = pd.DataFrame(index=run_df.index)
        probe["body_temp_c"] = run_df["skin_temp"] if body_temp_fixed is None else body_temp_fixed
        probe["ambient_temp_c"] = run_df["dry_temp"]
        probe["temp_rise_rate_c_per_min"] = rise_rate
        probe["heart_rate_bpm"] = run_df["heart_rate"]
        probe["hr_baseline_bpm"] = 67.0
        probe["hr_delta_bpm"] = probe["heart_rate_bpm"] - probe["hr_baseline_bpm"]
        probe["gps_speed_kmh"] = run_df["speed"]
        for c in ["Outdoor_Work", "Resting", "Running", "Walking"]:
            col_name = f"activity_{c}"
            if col_name in features:
                probe[col_name] = 1 if c == "Running" else 0
        logits = _predict_raw(booster, probe, features)
        probs = softmax(logits / temperature, axis=1)
        expected_risk = probs @ np.array([0.0, 1.0, 2.0, 3.0])
        out = pd.DataFrame(
            {
                "kilometer": run_df["kilometer"],
                "expected_risk_score": expected_risk,
                "p_elevated_2_3": probs[:, 2] + probs[:, 3],
            }
        )
        return out.groupby("kilometer").mean().reset_index()

    probe_375 = probe_risk(37.5, 0.05)
    probe_385 = probe_risk(38.5, 0.08)
    probe_skin_caveat = probe_risk(None, 0.05)

    # Check km 1 -> km 10 physiological averages on real runners.
    km_phys = run_df.groupby("kilometer")[["heart_rate", "skin_temp", "speed", "wbgt"]].mean().round(2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    axes[0].plot(km_phys.index, km_phys["heart_rate"], "o-", color="#d9480f", label="Real Mean HR (bpm)")
    axes[0].set_xlabel("Kilometer")
    axes[0].set_ylabel("Heart Rate (bpm)", color="#d9480f")
    axes[0].set_xticks(range(1, 11))
    axes[0].grid(alpha=0.25)
    ax_r = axes[0].twinx()
    ax_r.plot(km_phys.index, km_phys["skin_temp"], "s--", color="#1971c2", label="Real Mean Skin Temp (°C)")
    ax_r.set_ylabel("Skin Temp (°C) [≠ Core Temp]", color="#1971c2")
    axes[0].set_title("Dataset A: Real 10 km Hot-Weather Runners (n=70 trials)")

    axes[1].plot(probe_375["kilometer"], probe_375["expected_risk_score"], "o-", label="Held body_temp=37.5°C, rate=0.05")
    axes[1].plot(probe_385["kilometer"], probe_385["expected_risk_score"], "s-", label="Held body_temp=38.5°C, rate=0.08")
    axes[1].plot(probe_skin_caveat["kilometer"], probe_skin_caveat["expected_risk_score"], "x:", color="gray", label="Raw skin_temp (INVALID proxy!)")
    axes[1].set_xlabel("Kilometer")
    axes[1].set_ylabel("Mean Expected Risk Class (0–3)")
    axes[1].set_xticks(range(1, 11))
    axes[1].set_ylim(0, 3)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    axes[1].set_title("Counterfactual Sanity Probe on Dataset A\n(Tests HR/Heat trend without faking core temp)")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    return {
        "caveat": "Dataset A has NO clinical labels and only peripheral skin_temp. Probe holds body_temp_c constant solely to verify upward risk response to rising real running HR and ambient heat.",
        "real_correlations_with_heart_rate": corr_matrix["heart_rate"].to_dict(),
        "real_correlations_with_skin_temp": corr_matrix["skin_temp"].to_dict(),
        "km1_vs_km10_real_phys": {
            "km1": km_phys.loc[1].to_dict(),
            "km10": km_phys.loc[10].to_dict(),
        },
        "counterfactual_risk_km1_to_km10": {
            "held_37_5c_km1": round(float(probe_375.loc[probe_375["kilometer"] == 1, "expected_risk_score"].iloc[0]), 3),
            "held_37_5c_km10": round(float(probe_375.loc[probe_375["kilometer"] == 10, "expected_risk_score"].iloc[0]), 3),
            "held_38_5c_km1": round(float(probe_385.loc[probe_385["kilometer"] == 1, "expected_risk_score"].iloc[0]), 3),
            "held_38_5c_km10": round(float(probe_385.loc[probe_385["kilometer"] == 10, "expected_risk_score"].iloc[0]), 3),
            "invalid_skin_temp_proxy_km1": round(float(probe_skin_caveat.loc[probe_skin_caveat["kilometer"] == 1, "expected_risk_score"].iloc[0]), 3),
            "invalid_skin_temp_proxy_km10": round(float(probe_skin_caveat.loc[probe_skin_caveat["kilometer"] == 10, "expected_risk_score"].iloc[0]), 3),
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(P1_OUT / "train_ready_dataset.csv")
    run_df = pd.read_csv(P1_OUT / "running_check_dataset.csv")
    schema = json.loads((P1_OUT / "feature_schema.json").read_text(encoding="utf-8"))

    comp_df = build_comparison_table()
    comp_df.to_csv(OUT_DIR / "phase4_model_comparison.csv", index=False)
    print("=== MODEL COMPARISON (sorted by OOF Log Loss) ===")
    print(comp_df.to_string(index=False))

    audit = {
        "phase": "phase_04_evaluation_audit",
        "model_comparison": comp_df.to_dict(orient="records"),
    }

    lgbm_txt_path = P3_OUT / "lgbm_cloud_v1.txt"
    lgbm_path = P3_OUT / "lgbm_cloud_v1.joblib"
    if lgbm_path.exists():
        bundle = joblib.load(lgbm_path)
        features = bundle["features"]
        class_names = bundle["class_names"]
        temperature = float(bundle.get("temperature", 1.0))
        booster = lgb.Booster(model_file=str(lgbm_txt_path)) if lgbm_txt_path.exists() else bundle["model"].booster_

        audit["shap_audit"] = run_importance_audit(
            df, booster, features, class_names, temperature, schema["target_column"], OUT_DIR / "phase4_shap_importance.png"
        )
        audit["noise_stress_test"] = run_noise_stress_test(
            df, booster, features, temperature, schema["target_column"], OUT_DIR / "phase4_noise_robustness.png"
        )
        audit["dataset_a_sanity_check"] = run_dataset_a_sanity_check(
            run_df, booster, features, temperature, OUT_DIR / "phase4_running_sanity_check.png"
        )
        print("\n=== NOISE STRESS TEST ===")
        for r in audit["noise_stress_test"]:
            print(
                f"{r['noise_level']:10s} | Acc={r['accuracy']:.4f} | MacroF1={r['macro_f1']:.4f} | "
                f"HS_Recall={r['heat_stroke_recall']:.4f} | LogLoss={r['log_loss']:.4f}"
            )
        print("\n=== TOP 6 FEATURES (Exact TreeSHAP + Gain + Permutation) ===")
        for k, v in list(audit["shap_audit"]["overall_mean_abs_shap"].items())[:6]:
            print(
                f"  {k:26s}: SHAP={v:.4f} | Gain={audit['shap_audit']['gain_pct'][k]:.2f}% | "
                f"PermΔLL=+{audit['shap_audit']['perm_delta_log_loss'][k]:.4f}"
            )
        print("\n=== DATASET A COUNTERFACTUAL PROBE ===")
        print(json.dumps(audit["dataset_a_sanity_check"]["counterfactual_risk_km1_to_km10"], indent=2))
    else:
        print("Warning: Phase 3 LightGBM artifact not found; skipped SHAP/noise/Dataset A checks.")

    (OUT_DIR / "phase4_audit_report.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 4 COMPLETE === Outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
