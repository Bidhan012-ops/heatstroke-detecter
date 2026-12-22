"""Phase 5 Demo & Self-Test: Proves 20-min calibration, pause-on-move, heat-drift blocking, live scoring & safe feedback.

Run independently:
  python phases/phase_05_personal_calibration/run_phase5_demo.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibration_engine import (
    CalibrationConfig,
    HeatGuardScorer,
    PersonalCalibrationEngine,
    SensorSample,
    log_feedback_event,
)

PHASE_DIR = Path(__file__).resolve().parent
OUT_DIR = PHASE_DIR / "outputs"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    scorer = HeatGuardScorer()
    cfg = CalibrationConfig(sample_interval_sec=10.0)
    engine = PersonalCalibrationEngine(user_id="DEMO_01", config=cfg, scorer=scorer)

    true_rest_hr = 62.0
    true_rest_bt = 36.7
    timeline_min = []
    timeline_hr = []
    timeline_action = []
    timeline_risk = []

    # Scenario 1: Hard safety override during CALIBRATING (must fire SOS before minute 20!).
    sos_sample = SensorSample(
        timestamp_sec=100.0,
        body_temp_c=40.2,
        ambient_temp_c=43.0,
        temp_rise_rate_c_per_min=0.22,
        heart_rate_bpm=168.0,
        imu_std_g=0.02,
        gps_speed_kmh=0.0,
        activity_state="Resting",
    )
    res_sos_early = engine.ingest(sos_sample)
    check1_pass = res_sos_early["action"] == "SAFETY_OVERRIDE_SOS"

    # Reset engine for full clean 20-min calibration simulation (every 10 s).
    engine = PersonalCalibrationEngine(user_id="DEMO_01", config=cfg, scorer=scorer)
    t = 0.0
    lock_event = None
    paused_walk_count = 0
    paused_spike_count = 0

    for step in range(210):  # 35 minutes total (10 s spacing)
        t = step * 10.0
        # 0-3 min: settling period (slightly elevated HR from sitting down)
        if t < 180:
            hr = 76.0 + rng.normal(0, 1.5)
            bt = 36.85 + rng.normal(0, 0.04)
            amb = 25.5
            imu = 0.03
            spd = 0.0
            act = "Resting"
            rate = 0.0
        # 10-13 min: user stands up and walks around -> calibration MUST PAUSE!
        elif 600 <= t < 780:
            hr = 98.0 + rng.normal(0, 2.0)
            bt = 36.9 + rng.normal(0, 0.04)
            amb = 26.0
            imu = 0.22
            spd = 4.0
            act = "Walking"
            rate = 0.01
        # 16:00-16:30: brief PPG motion glitch spike (above resting gate 110, below SOS 175) -> MUST BE REJECTED!
        elif 960 <= t < 990:
            hr = 142.0
            bt = 36.7
            amb = 25.5
            imu = 0.03
            spd = 0.0
            act = "Resting"
            rate = 0.0
        # Rest of calibration window (clean cool rest until locked)
        elif engine.profile.state == "CALIBRATING":
            hr = true_rest_hr + rng.normal(0, 1.8)
            bt = true_rest_bt + rng.normal(0, 0.04)
            amb = 25.0 + rng.normal(0, 0.3)
            imu = 0.02 + abs(rng.normal(0, 0.01))
            spd = 0.0
            act = "Resting"
            rate = 0.0
        # After lock: escalating outdoor heat stress scenario -> live LightGBM monitoring!
        else:
            frac = min(1.0, (step - 160) / 50.0)
            hr = 75.0 + 92.0 * frac + rng.normal(0, 1.5)
            bt = 36.8 + 4.0 * frac
            amb = 28.0 + 16.0 * frac
            imu = 0.18 if frac < 0.7 else 0.03  # slows down / collapses at critical heat
            spd = 3.8 * (1.0 - 0.92 * frac)
            act = "Outdoor_Work" if frac < 0.7 else "Resting"
            rate = 0.01 + 0.19 * frac

        s = SensorSample(t, bt, amb, rate, hr, imu, spd, act)
        res = engine.ingest(s)

        if res["action"] == "PAUSED_BAD_SAMPLE":
            if act == "Walking":
                paused_walk_count += 1
            elif hr >= 130:
                paused_spike_count += 1
        if res["action"] == "BASELINE_LOCKED":
            lock_event = {"locked_at_min": round(t / 60.0, 2), **res}

        timeline_min.append(t / 60.0)
        timeline_hr.append(hr)
        timeline_action.append(res["action"])
        timeline_risk.append(res.get("expected_risk_score", np.nan))

    assert engine.profile.hr_baseline_bpm is not None
    check2_pass = (
        lock_event is not None
        and paused_walk_count == 18  # 3 min * 6 samples/min
        and paused_spike_count == 3  # 30 s * 6 samples/min
        and abs(engine.profile.hr_baseline_bpm - true_rest_hr) <= 1.0
    )

    # Check 3: Live personalized risk progressed cleanly from Normal (0) -> Heat_Stroke (3).
    valid_risks = [r for r in timeline_risk if not np.isnan(r)]
    check3_pass = len(valid_risks) > 0 and min(valid_risks) < 0.2 and max(valid_risks) > 2.5

    # Scenario 4A: Heat-drift attack! 15-min rest in 42 C heat (HR=108, body_temp=38.3 C) -> MUST BLOCK EMA!
    before_heat = engine.profile.hr_baseline_bpm
    hot_window = [
        SensorSample(5000 + i * 10, 38.3, 42.0, 0.02, 108.0 + rng.normal(0, 1.5), 0.03, 0.0, "Resting")
        for i in range(90)
    ]
    ema_heat_res = engine.try_daily_ema_update(hot_window, current_ts_sec=6000.0)

    # Scenario 4B: Genuine cool rest after fitness improves (HR=58, 25 C, no recent alert) -> MUST ACCEPT EMA!
    cool_window = [
        SensorSample(9000 + i * 10, 36.6, 25.0, 0.0, 58.0 + rng.normal(0, 1.2), 0.02, 0.0, "Resting")
        for i in range(90)
    ]
    ema_cool_res = engine.try_daily_ema_update(cool_window, current_ts_sec=10000.0)
    check4_pass = (
        (not ema_heat_res["updated"])
        and engine.profile.hr_baseline_bpm != before_heat
        and ema_cool_res["updated"]
        and ema_cool_res["new_baseline_bpm"] < before_heat
    )

    # Scenario 5: Verified feedback logging (only human-verified labels eligible for retraining!).
    fb_path = OUT_DIR / "feedback_log_DEMO_01.jsonl"
    if fb_path.exists():
        fb_path.unlink()
    r1 = log_feedback_event(
        fb_path, "DEMO_01",
        SensorSample(10100, 36.8, 26.0, 0.0, 66.0, 0.02, 0.0, "Resting"),
        engine.profile.hr_baseline_bpm, model_pred_class=0,
        label_source="human_verified", user_feedback="confirmed_fine",
    )
    r2 = log_feedback_event(
        fb_path, "DEMO_01",
        SensorSample(10200, 39.2, 41.0, 0.11, 138.0, 0.15, 1.2, "Outdoor_Work"),
        engine.profile.hr_baseline_bpm, model_pred_class=2,
        label_source="human_verified", user_feedback="confirmed_heat_exhaustion",
    )
    r3 = log_feedback_event(
        fb_path, "DEMO_01",
        SensorSample(10300, 38.4, 37.0, 0.06, 122.0, 0.25, 4.5, "Running"),
        engine.profile.hr_baseline_bpm, model_pred_class=1,
        label_source="auto_model_prediction", user_feedback=None,
    )
    check5_pass = r1["eligible_for_retrain"] and r2["eligible_for_retrain"] and (not r3["eligible_for_retrain"])

    # Save profile & report.
    profile_path = OUT_DIR / "user_profile_DEMO_01.json"
    engine.profile.save(profile_path)

    # Plot timeline showing calibration, pause, baseline lock, and live risk escalation.
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    axes[0].plot(timeline_min, timeline_hr, color="#1971c2", linewidth=1.2, label="Heart Rate (bpm)")
    if lock_event:
        lock_m = lock_event["locked_at_min"]
        axes[0].axvline(lock_m, color="#2b8a3e", linestyle="--", linewidth=1.5, label=f"Baseline Locked ({lock_m:.1f} min)")
        axes[0].axhline(lock_event["hr_baseline_bpm"], color="#2b8a3e", linestyle=":", linewidth=1.3, label=f"Locked Baseline = {lock_event['hr_baseline_bpm']:.1f} bpm")
    axes[0].axvspan(0, 3, color="#dee2e6", alpha=0.5, label="Settling skip (0-3 min)")
    axes[0].axvspan(10, 13, color="#ffe066", alpha=0.45, label="Walk interruption (PAUSED)")
    axes[0].axvspan(16, 16.5, color="#ffa8a8", alpha=0.7, label="PPG spike (REJECTED)")
    axes[0].set_ylabel("HR (bpm)")
    axes[0].set_title("HeatGuard AI Phase 5: 20-Min Resting Calibration -> Locked Baseline -> Live Risk Monitoring")
    axes[0].legend(loc="upper left", fontsize=8, ncol=2)
    axes[0].grid(alpha=0.25)

    axes[1].plot(timeline_min, timeline_risk, color="#c92a2a", linewidth=1.8, label="Live Expected Risk Score (0-3)")
    axes[1].axhline(2.5, color="#c92a2a", linestyle=":", alpha=0.6, label="Critical Heat Stroke Zone")
    axes[1].set_ylim(-0.1, 3.1)
    axes[1].set_xlabel("Time (minutes)")
    axes[1].set_ylabel("Risk Class (0-3)")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "phase5_calibration_timeline.png", dpi=150)
    plt.close(fig)

    report = {
        "phase": "phase_05_personal_calibration",
        "checks": {
            "1_hard_safety_override_during_calibration": {"passed": check1_pass, "result": res_sos_early},
            "2_20min_baseline_lock_with_pauses_and_outlier_rejection": {
                "passed": check2_pass,
                "true_rest_hr": true_rest_hr,
                "locked_event": lock_event,
                "paused_walk_samples": paused_walk_count,
                "rejected_ppg_spike_samples": paused_spike_count,
            },
            "3_live_personalized_lgbm_risk_escalation": {
                "passed": check3_pass,
                "min_risk_score": round(float(min(valid_risks)), 3),
                "max_risk_score": round(float(max(valid_risks)), 3),
            },
            "4_gated_daily_ema_blocks_heat_and_accepts_cool_rest": {
                "passed": check4_pass,
                "baseline_before_ema": before_heat,
                "hot_42c_attempt": ema_heat_res,
                "cool_25c_attempt": ema_cool_res,
            },
            "5_verified_feedback_logging_blocks_self_poisoning": {
                "passed": check5_pass,
                "verified_eligible_count": sum([r1["eligible_for_retrain"], r2["eligible_for_retrain"], r3["eligible_for_retrain"]]),
                "unverified_auto_pred_blocked": not r3["eligible_for_retrain"],
            },
        },
        "all_passed": all([check1_pass, check2_pass, check3_pass, check4_pass, check5_pass]),
    }
    (OUT_DIR / "phase5_demo_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== PHASE 5 PERSONAL CALIBRATION SELF-TEST ===")
    for k, v in report["checks"].items():
        print(f"[{'PASS' if v['passed'] else 'FAIL'}] {k}")
    print(f"\nLocked Baseline HR : {lock_event['hr_baseline_bpm']} bpm (true {true_rest_hr}) at min {lock_event['locked_at_min']}")
    print(f"Paused walk samples: {paused_walk_count} | Rejected PPG spikes: {paused_spike_count}")
    print(f"EMA 42°C attempt   : updated={ema_heat_res['updated']} ({ema_heat_res['reason']})")
    print(f"EMA 25°C attempt   : updated={ema_cool_res['updated']} ({before_heat} -> {ema_cool_res['new_baseline_bpm']} bpm)")
    print(f"Outputs saved to   : {OUT_DIR}")
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
