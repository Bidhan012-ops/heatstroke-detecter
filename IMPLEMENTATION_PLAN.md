# HeatGuard AI — Independent Phase-by-Phase Implementation Plan

Every phase below lives in its **own folder**, has its **own input/output contract**, and can be run, upgraded, replaced, or deleted **independently** without breaking other phases.

> **Important honesty note:** `Sensor_Dataset` (`heat_stroke_band__GOOD_dataset.xlsx`, 5,000 rows) is **simulated synthetic data** — ideal for building and testing the full HeatGuard AI ML pipeline (`Phase 1 → Phase 6`). Retrain/recalibrate on **real labeled human core-temperature + wearable data** (`Phase 7`) before any clinical or real-world safety deployment.

---

## Architecture Overview (Zero Hidden Dependencies)

```text
phase_01_data_prep        (Data contract: clean features + fixed 5-fold user split)
   ├──▶ phase_02_baseline_model     (LogReg + RandomForest — independent!)
   ├──▶ phase_03_cloud_lgbm         (LightGBM + calibration — independent!)
   ├──▶ phase_05_edge_tinyml        (Planned: Keras MLP -> INT8 TFLite / model.h — independent!)
   └──▶ phase_04_evaluation_audit   (Compares whichever trained phases exist + SHAP + noise + Dataset A check)
           └──▶ phase_06_backend_integration  (Planned: FastAPI /predict + alert state machine)
                    └──▶ phase_07_real_world_recalibration  (Planned: swap Phase 1 with real human data, re-run Phases 2–5)
```

- **Swappable:** Want to replace `LightGBM` with `CatBoost`? Edit only `phase_03_cloud_lgbm/` — Phases 1, 2, and 4 stay untouched.
- **Fair comparison:** Phases 2 and 3 both read the **exact same `fold` column** (`StratifiedGroupKFold(n_splits=5)` grouped by `user_id`) written by Phase 1.
- **Zero leakage:** `phase_01` verifies and drops exact actuator copies (`vibration_motor_mode`, `display_message`, `gps_sos_triggered`), duplicate text target (`risk_category`), and hardware/location metadata (`record_id`, `timestamp`, `gps_latitude`, `gps_longitude`, `gps_satellites`, `battery_voltage_v`, `battery_percent`, `is_charging`).

---

## Phase 1 — Data Prep & Fixed Folds (`phases/phase_01_data_prep/`)
- **Goal:** Turn raw uploaded files into a leak-free, reproducible contract.
- **Inputs:**
  - `raw/heat_stroke_band__GOOD_dataset.xlsx` (`Sensor_Dataset`, 5,000 rows × 22 cols)
  - `raw/X-data1-1km.csv` (700 rows × 12 cols, unlabeled real 10 km running data)
- **What it does:**
  1. Checks zero nulls, zero duplicates, expected column names.
  2. Audits and drops all 12 leakage/metadata/hardware columns.
  3. Builds 7 core features + 4 one-hot `activity_state` features (11 total).
  4. Assigns deterministic 5-fold `StratifiedGroupKFold` grouped by `user_id` (zero user overlap across folds).
  5. Validates `X-data1-1km.csv` separately (never mixes `skin_temp` into `body_temp_c` and never invents fake labels).
- **Outputs:** `train_ready_dataset.csv`, `running_check_dataset.csv`, `feature_schema.json`, `phase1_report.json`.
- **Run independently:** `python phases/phase_01_data_prep/run_phase1.py`

## Phase 2 — Baseline Models (`phases/phase_02_baseline_model/`)
- **Goal:** Establish honest minimum benchmark scores to beat.
- **Depends only on:** `phase_01_data_prep/outputs/`. *(Does NOT need Phase 3.)*
- **Models trained:** `LogisticRegression` (with `StandardScaler`) and `RandomForestClassifier`, both tested on `core` (7 features) and `full` (11 features).
- **Outputs:** `logreg_baseline.joblib`, `rf_baseline.joblib`, `oof_predictions_phase2.csv`, `phase2_metrics.json`, `phase2_confusion_matrices.png`.
- **Run independently:** `python phases/phase_02_baseline_model/run_phase2.py`

## Phase 3 — Main Cloud Model: LightGBM (`phases/phase_03_cloud_lgbm/`)
- **Goal:** Train the main calibrated 4-class cloud risk classifier.
- **Depends only on:** `phase_01_data_prep/outputs/`. *(Does NOT need Phase 2.)*
- **What it does:**
  1. Compares 3 regularized LightGBM configs on both `core` (7 features) and `full` (11 features) using exact early stopping on the 5 unseen-user folds.
  2. Selects best config by **OOF Log Loss** (proper scoring rule).
  3. Fits portable **temperature scaling** (`softmax(raw_logits / T)`) using nested fold-wise validation.
  4. Trains and exports final deployable prototype model on all 5,000 rows + separate `core7` model.
- **Outputs:** `lgbm_cloud_v1.joblib`, `lgbm_cloud_v1.txt` (portable native booster), `lgbm_cloud_v1_core7.joblib`, `lgbm_cloud_v1_core7.txt`, `lgbm_cloud_v1_calibrator.json`, `oof_predictions_phase3.csv`, `phase3_metrics.json`, `phase3_confusion_matrix.png`, `phase3_calibration_curve.png`.
- **Run independently:** `python phases/phase_03_cloud_lgbm/run_phase3.py`

### Verified Benchmark Results (Phases 2–3, 5-Fold Unseen-User CV, 5,000 rows)

| Phase | Model | Features | Accuracy | Macro F1 | Log Loss | Brier | Macro PR-AUC | Heat Stroke Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 3 | **`lgbm_full_strong_reg`** | 11 | **0.9854** | **0.9829** | **0.0450** | **0.0240** | **0.9981** | 0.9775 |
| Phase 3 | `lgbm_best_calibrated` (`T=1.000`) | 11 | **0.9854** | **0.9829** | 0.0451 | 0.0241 | **0.9981** | 0.9775 |
| Phase 3 | `lgbm_core_strong_reg` | 7 | 0.9848 | 0.9824 | 0.0462 | 0.0246 | 0.9980 | 0.9792 |
| Phase 2 | `logreg_full` | 11 | 0.9792 | 0.9778 | 0.0685 | 0.0335 | 0.9974 | 0.9810 |
| Phase 2 | `logreg_core` | 7 | 0.9796 | 0.9788 | 0.0715 | 0.0349 | 0.9971 | **0.9844** |
| Phase 2 | `rf_core` | 7 | 0.9830 | 0.9805 | 0.0776 | 0.0352 | 0.9975 | 0.9792 |
| Phase 2 | `rf_full` | 11 | 0.9824 | 0.9794 | 0.0803 | 0.0353 | 0.9977 | 0.9792 |

> **Windows deployment note:** With `lightgbm 4.7.0`, set `OMP_NUM_THREADS=1` (or `num_threads=1` on `predict`) and prefer loading the native text booster `lgbm_cloud_v1.txt` to avoid OpenMP access violations.

## Phase 4 — Evaluation Audit (`phases/phase_04_evaluation_audit/`)
- **Goal:** Prove the model is sane, explainable, and stress-tested — not just high accuracy.
- **Depends on:** `phase_01` + whichever of `phase_02` / `phase_03` outputs exist.
- **Checks:**
  1. **Head-to-head table** across LogReg, RandomForest, raw LightGBM, and calibrated LightGBM.
  2. **SHAP importance** across all 4 classes and specifically Class 3 (`Heat_Stroke`).
  3. **Sensor-noise stress test** (Clean → Light → Moderate → Heavy → Extreme Gaussian noise).
  4. **Real 10 km running sanity check** on `X-data1-1km.csv` (correlations + counterfactual probe holding `body_temp_c` fixed while real HR & heat rise km 1 → km 10 — clearly separated from invalid `skin_temp` substitution).
- **Outputs:** `phase4_audit_report.json`, `phase4_model_comparison.csv`, `phase4_shap_importance.png`, `phase4_noise_robustness.png`, `phase4_running_sanity_check.png`.
- **Run independently:** `python phases/phase_04_evaluation_audit/run_phase4.py`

### Key Audit Findings (Phase 4)

- **Top drivers (native TreeSHAP):** `body_temp_c` (`1.8188`, 71.9% gain) > `temp_rise_rate_c_per_min` (`0.6815`) > `ambient_temp_c` (`0.6601`) > `hr_delta_bpm` (`0.5239`) > `gps_speed_kmh` (`0.3447`) > `heart_rate_bpm` (`0.1345`).
- **Noise robustness (in-sample):** Heavy sensor noise (±0.50 °C body temp, ±10 bpm HR) drops accuracy to `0.8882` (Heat Stroke recall `0.9221`, Log Loss `0.3434`); extreme noise (±0.80 °C, ±15 bpm) drops accuracy to `0.7692`.
- **Dataset A (`X-data1-1km.csv`) check:** Passing raw `skin_temp` as `body_temp_c` yields mean risk `0.032 → 0.046` (dangerous false "Normal"!), confirming core-temp estimation is mandatory before deployment. Holding `body_temp_c=38.5 °C` trends upward `1.799 → 1.863` from km 1 to km 10.

## Phase 5 — Personal 20-Min Calibration & Safe Learning (`phases/phase_05_personal_calibration/`)
- **Goal:** Lock each wearer's resting baseline over 20 valid resting minutes, block heat-drift poisoning during daily adaptation, and log only human-verified feedback for future retraining.
- **Depends only on:** `phase_01` schema + `phase_03` (`lgbm_cloud_v1.txt`, `lgbm_cloud_v1_calibrator.json`).
- **Key modules:**
  - `calibration_engine.py`: `PersonalCalibrationEngine` (`CALIBRATING → ACTIVE_MONITORING`, pause-on-movement, PPG outlier rejection, hard safety override, thermal-gated daily EMA with `α=0.05`), `HeatGuardScorer`, `log_feedback_event`.
  - `run_phase5_demo.py`: 5-scenario self-test covering safety override, 20-min lock with walk pause & glitch rejection, live personalized scoring, 42 °C heat-drift blocking vs. 25 °C rest update, and verified feedback gating.
- **Outputs:** `user_profile_DEMO_01.json`, `feedback_log_DEMO_01.jsonl`, `phase5_demo_report.json`, `phase5_calibration_timeline.png`.
- **Run independently:** `python phases/phase_05_personal_calibration/run_phase5_demo.py`
- **Verified result:** **5/5 checks passed** — locked baseline `61.89 bpm` (true `62.0`) after pausing 18 walk samples & rejecting 3 PPG glitches; 42 °C heat-drift EMA **blocked** (`0/60`); 25 °C cool-rest EMA **accepted** (`61.89 → 61.696 bpm`).

## Phase 5B — Edge TinyML Model *(Planned — Optional, Independent)*
- **Goal:** Train a tiny ESP32-S3-compatible neural network (`MLP: 7/11 → 24 → 12 → 4 softmax`).
- **Depends only on:** `phase_01_data_prep/outputs/`.
- **Outputs:** `edge_mlp.keras`, `edge_mlp_int8.tflite`, `model.h`, `scaler.h`, INT8 vs FP32 accuracy diff report.

## Phase 6 — Integrated Pipeline: Best of Ours + `project2` (`phases/phase_06_integrated_pipeline/`)
- **Goal:** Fuse our **LightGBM multiclass model (`Phase 3`)** and **20-min personal calibration (`Phase 5`)** with the strongest engineering modules from `project2/patient-project-HeatGuard-AI` (`project2/` left untouched).
- **Integrated modules (copied to `vendor_p2/`):**
  - `dsp.py` — Streaming Butterworth band-pass + NLMS motion-artifact canceller + 3-phase IMU fall detector
  - `edge_mlp.py` + `edge_mlp_noise_aug.json` + `model_data.h` — 568-byte INT8-ready `5-24-12-1` noise-augmented Edge MLP (`99.91%` INT8/FP32 agreement)
  - `alert_engine.py` — Adaptive latency fusion (`alpha = 0.4 + 0.6*min(1, Lc/3s)`), EMA offset (`±0.15`), cloud-offline failover, 6 s confirm / 12 s hysteresis, 15 s dead-man, **26-byte CRC-16 SOS packet**
- **Outputs:** `phase6_integration_report.json`, `phase6_integration_timeline.png`.
- **Run independently:** `python phases/phase_06_integrated_pipeline/run_phase6_integration.py`
- **Verified result:** **6/6 checks passed** — NLMS PPG correlation `0.4558 → 0.9976`; Fall Detector `FALL_CONFIRMED (90.0°)`; LightGBM + EdgeMLP agreed on all 4 scenarios; cloud-offline failover kept high risk; 26-byte CRC-16 SOS packet round-tripped cleanly (`CRC=True`); cancel button aborted dead-man SOS.

## Phase 6B — FastAPI Cloud Backend (`phases/phase_06b_backend/`)
- **Goal:** Production-structured FastAPI REST API serving **our `lgbm_cloud_v1.txt`**, **Phase 5 20-min calibration + verified feedback**, and **`project2`'s `EdgeMLP` + `AlertEngine` + 26-byte CRC-16 SOS packet**.
- **Endpoints:**
  - `GET /health` — service status, model metadata, feature schema
  - `GET /users/{user_id}` / `POST /users/{user_id}/reset` — inspect/reset persisted user profile & alert state
  - `POST /calibrate` — ingests resting calibration samples, locks median baseline HR, runs safety fallback
  - `POST /predict` — runs LightGBM + EdgeMLP + AlertEngine fusion, offline failover, dead-man switch & SOS packet hex
  - `POST /feedback` — appends human-verified-only labels to per-user JSONL for future shadow retraining
  - `POST /sos/decode` — validates CRC-16 and decodes 26-byte hex SOS packets
- **Run server:** `uvicorn phases.phase_06b_backend.app:app --reload --port 8000`
- **Run tests:** `python phases/phase_06b_backend/test_phase6b_api.py`
- **Verified result:** **8/8 API tests passed** (health, 422 validation, 20-min baseline lock, locked-profile Normal scoring, offline failover `0.99981`, Stage 3 26-byte SOS pack/decode `CRC=True`, corrupted CRC rejection, verified-only feedback gating).
- **Ready-to-flash firmware:** `project2/patient-project-HeatGuard-AI/firmware/` (`platformio.ini`, `main.cpp`, `model_data.h`, `dsp_port.h`, `alert_engine_port.h`).

## Phase 7 — Real-World Data Upgrade *(Planned — Independent)*
- **Goal:** Replace `phase_01_data_prep/raw/` with real labeled human core-temperature + wearable data (or pilot ESP32-S3 sessions) and **re-run Phases 1 → 4** without changing downstream model code.
- **Acceptance checks:** Evaluate **PR-AUC**, **Recall at ≤0.5 false alarms/hour**, **lead time before hyperthermia**, and **Brier/ECE** across truly unseen human participants.
