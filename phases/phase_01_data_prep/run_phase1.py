"""Phase 1 (Independent): Data Validation, Leakage Removal, and Fixed User-Group Folds.

Input contract:
  - raw/heat_stroke_band__GOOD_dataset.xlsx (sheet: Sensor_Dataset, 5,000 rows x 22 cols)
  - raw/X-data1-1km.csv (700 rows x 12 cols, unlabeled real running field data)

Output contract (written to ./outputs/):
  - train_ready_dataset.csv   : Clean supervised table with safe features + target + user_id + fold
  - running_check_dataset.csv : Validated unlabeled running dataset (NOT merged with training data)
  - feature_schema.json       : Single source of truth for feature lists, class names, and dropped columns
  - phase1_report.json        : Automated integrity and leakage audit report
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PHASE_DIR = Path(__file__).resolve().parent
RAW_DIR = PHASE_DIR / "raw"
OUT_DIR = PHASE_DIR / "outputs"

XLSX_PATH = RAW_DIR / "heat_stroke_band__GOOD_dataset.xlsx"
RUNNING_CSV_PATH = RAW_DIR / "X-data1-1km.csv"

CORE_FEATURES = [
    "body_temp_c",
    "ambient_temp_c",
    "temp_rise_rate_c_per_min",
    "heart_rate_bpm",
    "hr_baseline_bpm",
    "hr_delta_bpm",
    "gps_speed_kmh",
]
ACTIVITY_COL = "activity_state"
ACTIVITY_CATEGORIES = ["Outdoor_Work", "Resting", "Running", "Walking"]
ACTIVITY_ONEHOT_COLS = [f"activity_{c}" for c in ACTIVITY_CATEGORIES]
FULL_FEATURES = CORE_FEATURES + ACTIVITY_ONEHOT_COLS

TARGET_COL = "heat_stroke_risk_label"
GROUP_COL = "user_id"
CLASS_NAMES = {
    "0": "Normal",
    "1": "Caution",
    "2": "Heat_Exhaustion",
    "3": "Heat_Stroke",
}

LEAKAGE_COLS = ["vibration_motor_mode", "display_message", "gps_sos_triggered"]
DUPLICATE_TARGET_COLS = ["risk_category"]
METADATA_AND_HW_COLS = [
    "record_id",
    "timestamp",
    "gps_latitude",
    "gps_longitude",
    "gps_satellites",
    "battery_voltage_v",
    "battery_percent",
    "is_charging",
]
DROPPED_COLS = LEAKAGE_COLS + DUPLICATE_TARGET_COLS + METADATA_AND_HW_COLS
N_FOLDS = 5
RANDOM_SEED = 42


def prepare_supervised_dataset() -> tuple[pd.DataFrame, dict]:
    df = pd.read_excel(XLSX_PATH, sheet_name="Sensor_Dataset")
    raw_shape = list(df.shape)
    null_count = int(df.isnull().sum().sum())
    dup_count = int(df.duplicated().sum())

    if null_count > 0:
        raise ValueError(f"Expected 0 nulls in Sensor_Dataset, found {null_count}")
    if dup_count > 0:
        raise ValueError(f"Expected 0 exact duplicates in Sensor_Dataset, found {dup_count}")

    required = set(CORE_FEATURES + [ACTIVITY_COL, TARGET_COL, GROUP_COL] + DROPPED_COLS)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing expected columns in Sensor_Dataset: {missing}")

    # Verify exact actuator leakage before dropping (documents why these MUST be excluded).
    leakage_audit = {}
    for col in LEAKAGE_COLS:
        ct = pd.crosstab(df[TARGET_COL], df[col])
        is_exact_1to1 = bool((ct > 0).sum(axis=1).eq(1).all() and (ct > 0).sum(axis=0).eq(1).all())
        leakage_audit[col] = {
            "exact_1to1_with_target": is_exact_1to1,
            "unique_values": sorted(str(v) for v in df[col].unique()),
        }

    # Check exact algebraic identity on hr_delta_bpm.
    hr_delta_max_err = float(
        (df["hr_delta_bpm"] - (df["heart_rate_bpm"] - df["hr_baseline_bpm"])).abs().max()
    )

    # Check unexpected activity categories.
    unexpected_act = sorted(set(df[ACTIVITY_COL].unique()) - set(ACTIVITY_CATEGORIES))
    if unexpected_act:
        raise ValueError(f"Unexpected activity_state categories: {unexpected_act}")

    # Keep only safe columns.
    out = df[[GROUP_COL, TARGET_COL, ACTIVITY_COL] + CORE_FEATURES].copy()
    out[TARGET_COL] = out[TARGET_COL].astype(int)

    # Explicit fixed one-hot encoding for activity_state (stable column order).
    for cat, col_name in zip(ACTIVITY_CATEGORIES, ACTIVITY_ONEHOT_COLS):
        out[col_name] = (out[ACTIVITY_COL] == cat).astype(int)

    # Deterministic 5-fold StratifiedGroupKFold grouped by user_id (zero user leakage).
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    out["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(out[FULL_FEATURES], out[TARGET_COL], out[GROUP_COL])):
        out.loc[val_idx, "fold"] = fold_idx

    if (out["fold"] < 0).any():
        raise RuntimeError("Some rows were not assigned a CV fold.")

    # Verify zero user overlap across folds.
    fold_users = {f: set(out.loc[out["fold"] == f, GROUP_COL].unique()) for f in range(N_FOLDS)}
    for i in range(N_FOLDS):
        for j in range(i + 1, N_FOLDS):
            overlap = fold_users[i] & fold_users[j]
            if overlap:
                raise RuntimeError(f"User leakage between folds {i} and {j}: {overlap}")

    # Verify no dropped column leaked into output.
    leaked_present = set(DROPPED_COLS) & set(out.columns)
    if leaked_present:
        raise RuntimeError(f"Leakage columns still present in output: {leaked_present}")

    # Fold class distribution summary.
    fold_summary = {}
    for f in range(N_FOLDS):
        sub = out[out["fold"] == f]
        fold_summary[f"fold_{f}"] = {
            "n_rows": int(len(sub)),
            "n_users": int(sub[GROUP_COL].nunique()),
            "class_counts": {str(k): int(v) for k, v in sub[TARGET_COL].value_counts().sort_index().items()},
        }

    # Check timestamp irregularity (documents why tabular models > sequence models here).
    ts_df = df[[GROUP_COL, "timestamp", TARGET_COL]].copy()
    ts_df["timestamp"] = pd.to_datetime(ts_df["timestamp"])
    jump_rates = []
    median_gaps_sec = []
    for _, grp in ts_df.groupby(GROUP_COL):
        g = grp.sort_values("timestamp")
        jump_rates.append(float((g[TARGET_COL].diff().abs() > 0).mean()))
        median_gaps_sec.append(float(g["timestamp"].diff().dt.total_seconds().dropna().median()))

    report = {
        "source_file": XLSX_PATH.name,
        "sheet": "Sensor_Dataset",
        "raw_shape": raw_shape,
        "clean_shape": list(out.shape),
        "null_count": null_count,
        "exact_duplicate_count": dup_count,
        "n_unique_users": int(out[GROUP_COL].nunique()),
        "class_counts": {str(k): int(v) for k, v in out[TARGET_COL].value_counts().sort_index().items()},
        "hr_delta_max_abs_error": round(hr_delta_max_err, 6),
        "leakage_audit": leakage_audit,
        "dropped_columns": DROPPED_COLS,
        "median_inter_sample_gap_sec_across_users": round(float(np.median(median_gaps_sec)), 1),
        "mean_label_jump_rate_across_users": round(float(np.mean(jump_rates)), 4),
        "cv_strategy": f"StratifiedGroupKFold(n_splits={N_FOLDS}, group={GROUP_COL}, shuffle=True, random_state={RANDOM_SEED})",
        "fold_summary": fold_summary,
        "all_checks_passed": True,
    }
    return out, report


def prepare_running_dataset() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(RUNNING_CSV_PATH)
    raw_shape = list(df.shape)
    null_count = int(df.isnull().sum().sum())
    dup_count = int(df.duplicated().sum())

    rename_map = {
        "vo2máx": "vo2max",
        "umidade_absoluta": "absolute_humidity",
        "column_Male": "is_male",
    }
    out = df.rename(columns=rename_map).copy()
    out["is_male"] = out["is_male"].astype(int)

    # Assign sequential trial_id based on kilometer resetting to 1.
    out["trial_id"] = (out["kilometer"] == 1).cumsum()
    n_trials = int(out["trial_id"].nunique())
    n_profiles = int(out.groupby(["age", "vo2max", "is_male"]).ngroups)

    report = {
        "source_file": RUNNING_CSV_PATH.name,
        "raw_shape": raw_shape,
        "clean_shape": list(out.shape),
        "null_count": null_count,
        "exact_duplicate_count": dup_count,
        "renamed_columns": rename_map,
        "n_trials": n_trials,
        "n_unique_runner_profiles": n_profiles,
        "has_target_label": False,
        "has_core_temp": False,
        "temperature_column_warning": "skin_temp is peripheral skin temperature (30.8-37.7 C), NOT core body_temp_c.",
        "numeric_ranges": {
            col: {
                "min": round(float(out[col].min()), 2),
                "mean": round(float(out[col].mean()), 2),
                "max": round(float(out[col].max()), 2),
            }
            for col in ["kilometer", "skin_temp", "heart_rate", "speed", "wbgt", "dry_temp", "relative_humidity"]
        },
        "male_trial_rows": int((out["is_male"] == 1).sum()),
        "female_trial_rows": int((out["is_male"] == 0).sum()),
    }
    return out, report


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df, sup_report = prepare_supervised_dataset()
    run_df, run_report = prepare_running_dataset()

    train_out = OUT_DIR / "train_ready_dataset.csv"
    run_out = OUT_DIR / "running_check_dataset.csv"
    schema_out = OUT_DIR / "feature_schema.json"
    report_out = OUT_DIR / "phase1_report.json"

    train_df.to_csv(train_out, index=False)
    run_df.to_csv(run_out, index=False)

    schema = {
        "core_features": CORE_FEATURES,
        "activity_column": ACTIVITY_COL,
        "activity_categories": ACTIVITY_CATEGORIES,
        "activity_onehot_columns": ACTIVITY_ONEHOT_COLS,
        "full_features": FULL_FEATURES,
        "target_column": TARGET_COL,
        "group_column": GROUP_COL,
        "fold_column": "fold",
        "n_folds": N_FOLDS,
        "n_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "dropped_columns": DROPPED_COLS,
        "data_warning": "Sensor_Dataset is simulated synthetic data for pipeline prototyping only. Re-calibrate on real human core-temp data before clinical/safety deployment.",
    }
    schema_out.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    full_report = {
        "phase": "phase_01_data_prep",
        "supervised_dataset": sup_report,
        "running_check_dataset": run_report,
    }
    report_out.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    print("=== PHASE 1 COMPLETE ===")
    print(f"train_ready_dataset.csv  : {train_df.shape} | users={sup_report['n_unique_users']} | folds={N_FOLDS}")
    print(f"running_check_dataset.csv: {run_df.shape} | trials={run_report['n_trials']} | profiles={run_report['n_unique_runner_profiles']}")
    print(f"Dropped leakage cols     : {LEAKAGE_COLS}")
    print(f"Mean label jump rate     : {sup_report['mean_label_jump_rate_across_users']:.3f} (median gap {sup_report['median_inter_sample_gap_sec_across_users']} s)")
    print(f"Outputs written to       : {OUT_DIR}")


if __name__ == "__main__":
    main()
