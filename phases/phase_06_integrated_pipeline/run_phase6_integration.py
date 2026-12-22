"""Phase 6 (Integrated Pipeline): Combines OUR LightGBM + 20-Min Calibration with project2's DSP, Edge MLP, Alerts & 26-Byte SOS.

Integrated components (project2/ untouched):
  - OUR Phase 1 : feature_schema.json
  - OUR Phase 3 : lgbm_cloud_v1.txt (p_cloud = P(Heat_Exhaustion) + P(Heat_Stroke))
  - OUR Phase 5 : PersonalCalibrationEngine (locked 20-min median baseline)
  - project2 DSP: BandpassFilter + NLMSFilter + 3-phase IMU FallDetector (vendor_p2/dsp.py)
  - project2 Edge: Noise-augmented 5-24-12-1 EdgeMLP matching model_data.h (vendor_p2/edge_mlp_noise_aug.json)
  - project2 Alerts: AlertEngine (adaptive alpha fusion, offset EMA, 6s confirm, 12s hysteresis,
                     15s dead-man, 26-byte CRC-16 SOS packet) (vendor_p2/alert_engine.py)

Run independently:
  python phases/phase_06_integrated_pipeline/run_phase6_integration.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PHASE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = PHASE_DIR / "vendor_p2"
P5_DIR = PHASE_DIR.parent / "phase_05_personal_calibration"
OUT_DIR = PHASE_DIR / "outputs"

for p in [str(VENDOR_DIR), str(P5_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from alert_engine import (
    AlertEngine,
    AlertInput,
    AlertStage,
    unpack_sos_packet,
)
from calibration_engine import (
    CalibrationConfig,
    HeatGuardScorer,
    PersonalCalibrationEngine,
    SensorSample,
)
from dsp import (
    BandpassConfig,
    FallDetector,
    NLMSConfig,
    filter_ppg_with_accel,
)
from edge_mlp import EdgeMLP

# Exact scaler constants exported in project2/firmware/model_data.h (dev-users only!)
EDGE_SCALER_MEAN = np.array([37.93999686, 34.25547193, 0.05782032, 109.18805268, 41.69103167], dtype=np.float64)
EDGE_SCALER_STD = np.array([1.33386114, 6.27592799, 0.06364636, 30.00704064, 29.58705691], dtype=np.float64)


def load_edge_mlp() -> EdgeMLP:
    return EdgeMLP.from_json(VENDOR_DIR / "edge_mlp_noise_aug.json")


def predict_edge_prob(edge_model: EdgeMLP, sample: SensorSample, hr_baseline_bpm: float) -> float:
    raw = np.array(
        [
            [
                sample.body_temp_c,
                sample.ambient_temp_c,
                sample.temp_rise_rate_c_per_min,
                sample.heart_rate_bpm,
                sample.heart_rate_bpm - hr_baseline_bpm,
            ]
        ],
        dtype=np.float64,
    )
    x_std = (raw - EDGE_SCALER_MEAN) / EDGE_SCALER_STD
    return float(edge_model.predict_positive_proba(x_std)[0])


def run_check1_dsp() -> dict:
    """Verifies Bandpass + NLMS removes correlated motion artifact from synthetic PPG."""
    fs = 50.0
    t = np.arange(0, 10.0, 1.0 / fs)
    clean_ppg = np.sin(2 * np.pi * 1.3 * t)              # ~78 bpm pulse
    motion = 1.8 * np.sin(2 * np.pi * 2.4 * t + 0.3)     # strong walking artifact
    noisy_ppg = clean_ppg + motion

    ppg_bp, ppg_clean, _ = filter_ppg_with_accel(
        noisy_ppg,
        motion,
        bp_config=BandpassConfig(sample_rate_hz=fs, low_cut_hz=0.5, high_cut_hz=4.0, order=4),
        nlms_config=NLMSConfig(num_taps=32, step_size=0.1),  # 32 taps @ 50 Hz = 640 ms window
    )
    # Measure last 5 seconds after NLMS converges.
    tail = slice(int(5 * fs), None)
    corr_before = float(np.corrcoef(clean_ppg[tail], ppg_bp[tail])[0, 1])
    corr_after = float(np.corrcoef(clean_ppg[tail], ppg_clean[tail])[0, 1])
    passed = corr_after > corr_before and corr_after > 0.85
    return {
        "passed": passed,
        "corr_with_clean_ppg_before_nlms": round(corr_before, 4),
        "corr_with_clean_ppg_after_nlms": round(corr_after, 4),
    }


def run_check2_fall_detector() -> dict:
    """Verifies 3-phase IMU fall detector (free-fall -> impact -> immobility)."""
    det = FallDetector()
    dt = 0.02  # 50 Hz
    res = None
    # 1 s upright normal standing
    for _ in range(50):
        res = det.update(0.0, 0.0, 1.0, dt)
    # 0.2 s free-fall (~0.2 g)
    for _ in range(10):
        res = det.update(0.1, 0.1, 0.15, dt)
    # 0.06 s hard impact (~3.5 g)
    for _ in range(3):
        res = det.update(0.5, 0.5, 3.45, dt)
    # 3.0 s lying flat motionless (tilted ~90 deg)
    for _ in range(150):
        res = det.update(1.0, 0.0, 0.0, dt)

    passed = bool(res is not None and res.fall_detected)
    return {
        "passed": passed,
        "final_state": res.state.name if res else "NONE",
        "tilt_change_deg": round(float(res.tilt_change_deg), 1) if (res and res.tilt_change_deg is not None) else None,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cloud_scorer = HeatGuardScorer()
    edge_model = load_edge_mlp()

    # Check 1 & 2: project2 DSP + IMU Fall Detector
    c1 = run_check1_dsp()
    c2 = run_check2_fall_detector()

    # Quick Phase 5 locked baseline (simulate 20 valid resting min @ 62 bpm)
    cal = PersonalCalibrationEngine("INT_01", CalibrationConfig(sample_interval_sec=10.0), scorer=cloud_scorer)
    for i in range(145):
        res = cal.ingest(SensorSample(i * 10.0, 36.7, 25.0, 0.0, 62.0, 0.02, 0.0, "Resting"))
    assert cal.profile.state == "ACTIVE_MONITORING" and cal.profile.hr_baseline_bpm is not None
    hr_base = cal.profile.hr_baseline_bpm

    # Check 3: Dual-model agreement (OUR LightGBM p_cloud=P(2)+P(3) vs project2 EdgeMLP p_edge)
    scenarios = [
        ("Normal", SensorSample(0, 36.7, 25.0, 0.00, 68.0, 0.02, 0.0, "Resting"), False),
        ("Caution", SensorSample(0, 37.9, 36.0, 0.05, 108.0, 0.22, 4.0, "Walking"), False),
        ("Heat_Exhaustion", SensorSample(0, 39.1, 41.0, 0.11, 136.0, 0.15, 1.5, "Outdoor_Work"), True),
        ("Heat_Stroke", SensorSample(0, 40.7, 44.0, 0.20, 164.0, 0.03, 0.2, "Resting"), True),
    ]
    agreement_rows = []
    agree_ok = True
    for name, samp, expect_elevated in scenarios:
        c_out = cloud_scorer.predict(samp, hr_base)
        p_cloud = c_out["probabilities"]["Heat_Exhaustion"] + c_out["probabilities"]["Heat_Stroke"]
        p_edge = predict_edge_prob(edge_model, samp, hr_base)
        ok = ((p_cloud >= 0.5) == expect_elevated) and ((p_edge >= 0.5) == expect_elevated)
        agree_ok = agree_ok and ok
        agreement_rows.append(
            {
                "scenario": name,
                "cloud_lgbm_4class": c_out["risk_label"],
                "p_cloud_elevated": round(p_cloud, 4),
                "p_edge_mlp_elevated": round(p_edge, 4),
                "agree_with_expected": ok,
            }
        )
    c3 = {"passed": agree_ok, "locked_hr_baseline_bpm": hr_base, "scenarios": agreement_rows}

    # Check 4 & 5: Adaptive Fusion + Cloud Offline Failover + Stage 3 Escalation + 15 s Dead-Man + 26-byte CRC-16 SOS
    engine = AlertEngine()
    ts_log, sfinal_log, stage_log, offline_log = [], [], [], []
    sos_packet = None
    saw_offline_fallback = False

    # 60 ticks @ 1 s: 0-9 normal online -> 10-22 cloud offline high risk -> 23-59 critical online + fall
    for sec in range(60):
        if sec < 10:
            samp = SensorSample(sec, 36.8, 26.0, 0.00, 70.0, 0.02, 0.0, "Resting")
            wifi = True
            fall = False
        elif sec < 23:
            samp = SensorSample(sec, 39.2, 41.0, 0.12, 138.0, 0.12, 1.0, "Outdoor_Work")
            wifi = False
            fall = False
        else:
            samp = SensorSample(sec, 40.6, 44.0, 0.20, 162.0, 0.02, 0.0, "Resting")
            wifi = True
            fall = True

        p_edge = predict_edge_prob(edge_model, samp, hr_base)
        p_cloud = None
        if wifi:
            c_out = cloud_scorer.predict(samp, hr_base)
            p_cloud = c_out["probabilities"]["Heat_Exhaustion"] + c_out["probabilities"]["Heat_Stroke"]

        dec = engine.step(
            AlertInput(
                timestamp_s=float(sec),
                p_edge=p_edge,
                p_cloud=p_cloud,
                core_temp_c=samp.body_temp_c,
                heart_rate_bpm=samp.heart_rate_bpm,
                cloud_latency_sec=0.8,
                wifi_connected=wifi,
                fall_detected=fall,
                gps_fix=True,
                latitude=22.5726,
                longitude=88.3639,
                satellites=8,
                battery_pct=78,
            )
        )
        if dec.cloud_offline and dec.sfinal > 0.85:
            saw_offline_fallback = True
        if dec.sos_triggered and dec.sos_packet is not None:
            sos_packet = dec.sos_packet

        ts_log.append(sec)
        sfinal_log.append(dec.sfinal)
        stage_log.append(int(dec.stage))
        offline_log.append(1 if dec.cloud_offline else 0)

    c4 = {"passed": saw_offline_fallback, "offline_fallback_kept_high_risk": saw_offline_fallback}

    decoded = unpack_sos_packet(sos_packet) if sos_packet is not None else None
    c5 = {
        "passed": bool(sos_packet is not None and len(sos_packet) == 26 and decoded and decoded["crc_valid"]),
        "packet_bytes": len(sos_packet) if sos_packet else 0,
        "packet_hex": sos_packet.hex() if sos_packet else None,
        "decoded": {
            "stage": int(decoded["stage"]),
            "core_temp_c": decoded["core_temp_c"],
            "heart_rate_bpm": decoded["heart_rate_bpm"],
            "latitude": decoded["latitude"],
            "longitude": decoded["longitude"],
            "fall_detected": decoded["fall_detected"],
            "crc_valid": decoded["crc_valid"],
        } if decoded else None,
    }

    # Check 6: Dead-man cancel button aborts SOS cleanly!
    eng_cancel = AlertEngine()
    sos_after_cancel = False
    entered_deadman = False
    for sec in range(35):
        press = entered_deadman and sec == 12
        dec = eng_cancel.step(
            AlertInput(
                timestamp_s=float(sec),
                p_edge=0.98,
                p_cloud=0.99,
                core_temp_c=40.5,
                heart_rate_bpm=162.0,
                cloud_latency_sec=0.5,
                wifi_connected=True,
                cancel_pressed=press,
            )
        )
        if dec.deadman_active:
            entered_deadman = True
        if dec.sos_triggered:
            sos_after_cancel = True
    c6 = {"passed": entered_deadman and (not sos_after_cancel), "deadman_entered": entered_deadman, "sos_fired_after_cancel": sos_after_cancel}

    # Save timeline plot
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=True)
    axes[0].plot(ts_log, sfinal_log, color="#c92a2a", linewidth=2, label="Fused SFinal (LightGBM + EdgeMLP)")
    axes[0].axvspan(10, 22, color="#ffe066", alpha=0.45, label="Cloud OFFLINE (Edge+Offset fallback)")
    axes[0].axhline(0.40, color="#f08c00", linestyle=":", label="Stage 1 (0.40)")
    axes[0].axhline(0.65, color="#e8590c", linestyle="--", label="Stage 2 (0.65)")
    axes[0].axhline(0.85, color="#c92a2a", linestyle="-.", label="Stage 3 (0.85)")
    axes[0].set_ylabel("Fused Risk SFinal (0-1)")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_title("HeatGuard AI Phase 6: Integrated LightGBM + EdgeMLP + Offline Failover + 26-Byte SOS")
    axes[0].legend(loc="lower right", fontsize=8, ncol=2)
    axes[0].grid(alpha=0.25)

    axes[1].step(ts_log, stage_log, where="post", color="#1971c2", linewidth=2, label="Alert Stage (0=OK, 1=Caution, 2=High, 3=SOS)")
    axes[1].set_yticks([0, 1, 2, 3])
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Alert Stage")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "phase6_integration_timeline.png", dpi=150)
    plt.close(fig)

    report = {
        "phase": "phase_06_integrated_pipeline",
        "checks": {
            "1_dsp_bandpass_nlms_motion_cancel": c1,
            "2_imu_3phase_fall_detector": c2,
            "3_dual_model_lgbm_vs_edgemlp_agreement": c3,
            "4_adaptive_fusion_and_cloud_offline_failover": c4,
            "5_stage3_deadman_and_26byte_crc16_sos_packet": c5,
            "6_deadman_cancel_aborts_sos": c6,
        },
        "all_passed": all(c["passed"] for c in [c1, c2, c3, c4, c5, c6]),
    }
    (OUT_DIR / "phase6_integration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== PHASE 6 INTEGRATED PIPELINE SELF-TEST ===")
    for k, v in report["checks"].items():
        print(f"[{'PASS' if v['passed'] else 'FAIL'}] {k}")
    print(f"\nDSP PPG corr before/after NLMS : {c1['corr_with_clean_ppg_before_nlms']} -> {c1['corr_with_clean_ppg_after_nlms']}")
    print(f"Fall Detector final state      : {c2['final_state']} (tilt={c2['tilt_change_deg']}°)")
    print(f"SOS Packet ({c5['packet_bytes']} bytes, CRC={c5['decoded']['crc_valid'] if c5['decoded'] else False}): {c5['packet_hex']}")
    print(f"Outputs saved to               : {OUT_DIR}")
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
