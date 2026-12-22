"""Quick, easy script to test if the trained HeatGuard AI LightGBM model works.

Usage:
  1) Run automatic sanity tests (4 scenarios + math checks):
       python test_model.py

  2) Type your own sensor numbers to test live:
       python test_model.py --interactive
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
SCHEMA_PATH = ROOT / "phases" / "phase_01_data_prep" / "outputs" / "feature_schema.json"
MODEL_TXT_PATH = ROOT / "phases" / "phase_03_cloud_lgbm" / "outputs" / "lgbm_cloud_v1.txt"
CAL_PATH = ROOT / "phases" / "phase_03_cloud_lgbm" / "outputs" / "lgbm_cloud_v1_calibrator.json"


def load_model():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(MODEL_TXT_PATH))
    features = cal["features"]
    temperature = float(cal.get("temperature", 1.0))
    class_names = [schema["class_names"][str(i)] for i in range(schema["n_classes"])]
    return booster, features, temperature, class_names


def predict_one(
    booster: lgb.Booster,
    features: list[str],
    temperature: float,
    body_temp_c: float,
    ambient_temp_c: float,
    temp_rise_rate_c_per_min: float,
    heart_rate_bpm: float,
    hr_baseline_bpm: float,
    gps_speed_kmh: float,
    activity_state: str,
) -> tuple[int, np.ndarray, float]:
    hr_delta_bpm = heart_rate_bpm - hr_baseline_bpm
    row = {
        "body_temp_c": body_temp_c,
        "ambient_temp_c": ambient_temp_c,
        "temp_rise_rate_c_per_min": temp_rise_rate_c_per_min,
        "heart_rate_bpm": heart_rate_bpm,
        "hr_baseline_bpm": hr_baseline_bpm,
        "hr_delta_bpm": hr_delta_bpm,
        "gps_speed_kmh": gps_speed_kmh,
        "activity_Outdoor_Work": 1.0 if activity_state == "Outdoor_Work" else 0.0,
        "activity_Resting": 1.0 if activity_state == "Resting" else 0.0,
        "activity_Running": 1.0 if activity_state == "Running" else 0.0,
        "activity_Walking": 1.0 if activity_state == "Walking" else 0.0,
    }
    x = np.ascontiguousarray([[row[f] for f in features]], dtype=np.float64)
    t0 = time.perf_counter()
    logits = booster.predict(x, raw_score=True, num_threads=1)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    probs = softmax(logits / temperature, axis=1)[0]
    pred_cls = int(np.argmax(probs))
    return pred_cls, probs, latency_ms


def format_probs(probs: np.ndarray, class_names: list[str]) -> str:
    return " | ".join(f"{name}: {probs[i]*100:5.1f}%" for i, name in enumerate(class_names))


def run_auto_tests() -> None:
    booster, features, temperature, class_names = load_model()
    print("=== HEATGUARD AI MODEL SELF-TEST ===")
    print(f"Loaded model : {MODEL_TXT_PATH.name} ({booster.num_trees()} trees, {len(features)} features, T={temperature})\n")

    scenarios = [
        ("Cool Rest (Normal)", 0, dict(body_temp_c=36.7, ambient_temp_c=25.0, temp_rise_rate_c_per_min=0.00, heart_rate_bpm=70, hr_baseline_bpm=67, gps_speed_kmh=0.0, activity_state="Resting")),
        ("Hot Walk (Caution)", 1, dict(body_temp_c=37.9, ambient_temp_c=36.0, temp_rise_rate_c_per_min=0.05, heart_rate_bpm=110, hr_baseline_bpm=67, gps_speed_kmh=4.2, activity_state="Walking")),
        ("Hot Work (Heat Exhaustion)", 2, dict(body_temp_c=39.1, ambient_temp_c=41.0, temp_rise_rate_c_per_min=0.11, heart_rate_bpm=136, hr_baseline_bpm=67, gps_speed_kmh=1.5, activity_state="Outdoor_Work")),
        ("Critical Collapse (Heat Stroke)", 3, dict(body_temp_c=40.7, ambient_temp_c=44.0, temp_rise_rate_c_per_min=0.20, heart_rate_bpm=164, hr_baseline_bpm=67, gps_speed_kmh=0.2, activity_state="Resting")),
    ]

    passed = 0
    latencies = []
    for title, expected, inputs in scenarios:
        pred, probs, ms = predict_one(booster, features, temperature, **inputs)
        latencies.append(ms)
        ok_cls = pred == expected
        ok_sum = abs(float(np.sum(probs)) - 1.0) < 1e-6
        status = "PASS" if (ok_cls and ok_sum) else "FAIL"
        if ok_cls and ok_sum:
            passed += 1
        print(f"[{status}] {title}")
        print(f"       Expected: {expected} ({class_names[expected]}) | Got: {pred} ({class_names[pred]}) | {ms:.2f} ms")
        print(f"       Probs   : {format_probs(probs, class_names)}\n")

    # Monotonicity test: as body_temp rises 36.5 -> 41.0 C, expected risk score must climb.
    temps = [36.5, 37.8, 39.0, 40.8]
    risk_scores = []
    for bt in temps:
        _, probs, _ = predict_one(
            booster, features, temperature,
            body_temp_c=bt, ambient_temp_c=38.0, temp_rise_rate_c_per_min=0.06,
            heart_rate_bpm=125, hr_baseline_bpm=67, gps_speed_kmh=1.0, activity_state="Outdoor_Work"
        )
        risk_scores.append(float(probs @ np.array([0.0, 1.0, 2.0, 3.0])))
    mono_ok = all(risk_scores[i] < risk_scores[i + 1] for i in range(len(risk_scores) - 1))
    print(f"[{'PASS' if mono_ok else 'FAIL'}] Monotonic Risk Test (body_temp {temps})")
    print(f"       Risk scores (0-3): {[round(s, 3) for s in risk_scores]}")

    # Summary
    total_checks = len(scenarios) + 1
    total_passed = passed + int(mono_ok)
    print(f"\nRESULT: {total_passed}/{total_checks} checks passed | Avg latency: {np.mean(latencies):.2f} ms/prediction")
    if total_passed != total_checks:
        raise SystemExit(1)


def run_interactive() -> None:
    booster, features, temperature, class_names = load_model()
    print("=== HEATGUARD AI INTERACTIVE TESTER (Ctrl+C to quit) ===")
    activities = ["Resting", "Walking", "Outdoor_Work", "Running"]
    act_lookup = {a.lower(): a for a in activities}
    while True:
        try:
            bt = float(input("\nBody temp (°C) [e.g. 38.5]: ").strip())
            amb = float(input("Ambient temp (°C) [e.g. 38.0]: ").strip())
            rate = float(input("Temp rise rate (°C/min) [e.g. 0.08]: ").strip())
            hr = float(input("Heart rate (bpm) [e.g. 130]: ").strip())
            hr_base = float(input("Resting baseline HR (bpm) [default 67]: ").strip() or "67")
            spd = float(input("Speed (km/h) [e.g. 1.5]: ").strip())
            raw_act = input(f"Activity {activities} [default Resting]: ").strip()
            act = act_lookup.get(raw_act.lower(), "") if raw_act else "Resting"
            if not act:
                print(f"Unknown activity '{raw_act}', using 'Resting'.")
                act = "Resting"
            pred, probs, ms = predict_one(booster, features, temperature, bt, amb, rate, hr, hr_base, spd, act)
            print(f"\n>>> Prediction: Class {pred} — {class_names[pred]} ({ms:.2f} ms)")
            print(f"    {format_probs(probs, class_names)}")
        except (KeyboardInterrupt, EOFError):
            print("\nDone.")
            break
        except ValueError as e:
            print(f"Invalid number ({e}), try again.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test HeatGuard AI LightGBM cloud model.")
    parser.add_argument("--interactive", action="store_true", help="Enter custom sensor values manually.")
    args = parser.parse_args()
    if args.interactive:
        run_interactive()
    else:
        run_auto_tests()


if __name__ == "__main__":
    main()
