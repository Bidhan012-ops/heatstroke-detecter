"""Phase 6B (Independent): FastAPI Cloud Backend for HeatGuard AI.

Combines:
  - Phase 1: feature_schema.json
  - Phase 3: lgbm_cloud_v1.txt + temperature calibrator (p_cloud)
  - Phase 5: PersonalCalibrationEngine (20-min resting baseline + safety fallback) + verified feedback logger
  - Phase 6: project2 AlertEngine (adaptive fusion, offline failover, 26-byte CRC-16 SOS) + noise-aug EdgeMLP

Run locally:
  uvicorn phases.phase_06b_backend.app:app --reload --port 8000

Or directly:
  python phases/phase_06b_backend/app.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

PHASE_DIR = Path(__file__).resolve().parent
P5_DIR = PHASE_DIR.parent / "phase_05_personal_calibration"
P6_VENDOR_DIR = PHASE_DIR.parent / "phase_06_integrated_pipeline" / "vendor_p2"

for p in [str(P5_DIR), str(P6_VENDOR_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from alert_engine import (
    AlertEngine,
    AlertEngineState,
    AlertInput,
    unpack_sos_packet,
)
from calibration_engine import (
    CalibrationConfig,
    HeatGuardScorer,
    PersonalCalibrationEngine,
    SensorSample,
    log_feedback_event,
)
from edge_mlp import EdgeMLP

# Exact scaler constants from project2/firmware/model_data.h (dev-users only)
EDGE_SCALER_MEAN = np.array([37.93999686, 34.25547193, 0.05782032, 109.18805268, 41.69103167], dtype=np.float64)
EDGE_SCALER_STD = np.array([1.33386114, 6.27592799, 0.06364636, 30.00704064, 29.58705691], dtype=np.float64)

USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ActivityType = Literal["Resting", "Walking", "Outdoor_Work", "Running"]


def _validate_user_id(user_id: str) -> str:
    if not USER_ID_RE.match(user_id):
        raise HTTPException(status_code=422, detail="user_id must match [A-Za-z0-9_-]{1,64}")
    return user_id


class CalibrateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(..., min_length=1, max_length=64)
    timestamp_sec: float = Field(..., ge=0.0)
    body_temp_c: float = Field(..., ge=35.0, le=43.0)
    ambient_temp_c: float = Field(..., ge=15.0, le=55.0)
    temp_rise_rate_c_per_min: float = Field(default=0.0, ge=-0.2, le=0.5)
    heart_rate_bpm: float = Field(..., ge=40.0, le=220.0)
    imu_std_g: float = Field(default=0.02, ge=0.0, le=20.0)
    gps_speed_kmh: float = Field(default=0.0, ge=0.0, le=30.0)
    activity_state: ActivityType = "Resting"


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(..., min_length=1, max_length=64)
    timestamp_sec: float = Field(..., ge=0.0)
    body_temp_c: float = Field(..., ge=35.0, le=43.0)
    ambient_temp_c: float = Field(..., ge=15.0, le=55.0)
    temp_rise_rate_c_per_min: float = Field(..., ge=-0.2, le=0.5)
    heart_rate_bpm: float = Field(..., ge=40.0, le=220.0)
    hr_baseline_bpm: float | None = Field(default=None, ge=40.0, le=120.0)
    imu_std_g: float = Field(default=0.05, ge=0.0, le=20.0)
    gps_speed_kmh: float = Field(default=0.0, ge=0.0, le=30.0)
    activity_state: ActivityType = "Resting"
    # Optional edge/network/alert signals
    p_edge_override: float | None = Field(default=None, ge=0.0, le=1.0)
    cloud_latency_sec: float = Field(default=0.5, ge=0.0, le=30.0)
    wifi_connected: bool = True
    early_drift: bool = False
    fall_detected: bool = False
    cancel_pressed: bool = False
    gps_fix: bool = False
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    satellites: int = Field(default=0, ge=0, le=64)
    battery_pct: int = Field(default=100, ge=0, le=100)


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(..., min_length=1, max_length=64)
    timestamp_sec: float = Field(..., ge=0.0)
    body_temp_c: float = Field(..., ge=35.0, le=43.0)
    ambient_temp_c: float = Field(..., ge=15.0, le=55.0)
    temp_rise_rate_c_per_min: float = Field(..., ge=-0.2, le=0.5)
    heart_rate_bpm: float = Field(..., ge=40.0, le=220.0)
    hr_baseline_bpm: float | None = Field(default=None, ge=40.0, le=120.0)
    imu_std_g: float = Field(default=0.05, ge=0.0, le=20.0)
    gps_speed_kmh: float = Field(default=0.0, ge=0.0, le=30.0)
    activity_state: ActivityType = "Resting"
    model_pred_class: int = Field(..., ge=0, le=3)
    label_source: Literal["human_verified", "auto_model_prediction"]
    user_feedback: str | None = None


class DecodeSOSRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    packet_hex: str = Field(..., min_length=52, max_length=52)


def create_app(state_dir: Path | None = None) -> FastAPI:
    base_state = state_dir or (PHASE_DIR / "state")
    profiles_dir = base_state / "profiles"
    alerts_dir = base_state / "alerts"
    feedback_dir = base_state / "feedback"
    for d in [profiles_dir, alerts_dir, feedback_dir]:
        d.mkdir(parents=True, exist_ok=True)

    scorer = HeatGuardScorer()
    edge_model = EdgeMLP.from_json(P6_VENDOR_DIR / "edge_mlp_noise_aug.json")
    cal_engines: dict[str, PersonalCalibrationEngine] = {}
    alert_engines: dict[str, AlertEngine] = {}

    def get_cal_engine(user_id: str) -> PersonalCalibrationEngine:
        if user_id not in cal_engines:
            cal_engines[user_id] = PersonalCalibrationEngine(
                user_id=user_id,
                config=CalibrationConfig(sample_interval_sec=10.0),
                scorer=scorer,
            )
            p_path = profiles_dir / f"{user_id}.json"
            if p_path.exists():
                cal_engines[user_id].profile = cal_engines[user_id].profile.load(p_path)
        return cal_engines[user_id]

    def get_alert_engine(user_id: str) -> AlertEngine:
        if user_id not in alert_engines:
            a_path = alerts_dir / f"{user_id}.json"
            st = AlertEngineState.load_json(a_path) if a_path.exists() else AlertEngineState()
            alert_engines[user_id] = AlertEngine(state=st)
        return alert_engines[user_id]

    def predict_edge(sample: SensorSample, hr_baseline: float) -> float:
        raw = np.array(
            [
                [
                    sample.body_temp_c,
                    sample.ambient_temp_c,
                    sample.temp_rise_rate_c_per_min,
                    sample.heart_rate_bpm,
                    sample.heart_rate_bpm - hr_baseline,
                ]
            ],
            dtype=np.float64,
        )
        x_std = (raw - EDGE_SCALER_MEAN) / EDGE_SCALER_STD
        return float(edge_model.predict_positive_proba(x_std)[0])

    app = FastAPI(title="HeatGuard AI Cloud API (Phase 6B)", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "phase": "phase_06b_backend",
            "cloud_model": "lgbm_cloud_v1.txt",
            "cloud_num_trees": int(scorer.booster.num_trees()),
            "cloud_temperature": scorer.temperature,
            "edge_model": "edge_mlp_noise_aug.json",
            "features": scorer.features,
            "classes": scorer.class_names,
            "disclaimer": "Prototype trained on synthetic data — retrain on real human data before medical/safety use.",
        }

    @app.get("/users/{user_id}")
    def get_user(user_id: str) -> dict[str, Any]:
        uid = _validate_user_id(user_id)
        cal = get_cal_engine(uid)
        ale = get_alert_engine(uid)
        return {
            "user_id": uid,
            "profile": {
                "state": cal.profile.state,
                "hr_baseline_bpm": cal.profile.hr_baseline_bpm,
                "body_temp_baseline_c": cal.profile.body_temp_baseline_c,
                "valid_rest_sec_collected": cal.profile.valid_rest_sec_collected,
                "calibrated_at_utc": cal.profile.calibrated_at_utc,
            },
            "alert_state": {
                "current_stage": int(ale.state.current_stage),
                "offset": round(float(ale.state.offset), 5),
                "deadman_active": bool(ale.state.deadman_active),
                "sos_sent_for_episode": bool(ale.state.sos_sent_for_episode),
                "sos_seq_num": int(ale.state.sos_seq_num),
            },
        }

    @app.post("/users/{user_id}/reset")
    def reset_user(user_id: str) -> dict[str, Any]:
        uid = _validate_user_id(user_id)
        cal_engines.pop(uid, None)
        alert_engines.pop(uid, None)
        for p in [profiles_dir / f"{uid}.json", alerts_dir / f"{uid}.json"]:
            if p.exists():
                p.unlink()
        return {"user_id": uid, "reset": True}

    @app.post("/calibrate")
    def calibrate(req: CalibrateRequest) -> dict[str, Any]:
        uid = _validate_user_id(req.user_id)
        cal = get_cal_engine(uid)
        sample = SensorSample(
            timestamp_sec=req.timestamp_sec,
            body_temp_c=req.body_temp_c,
            ambient_temp_c=req.ambient_temp_c,
            temp_rise_rate_c_per_min=req.temp_rise_rate_c_per_min,
            heart_rate_bpm=req.heart_rate_bpm,
            imu_std_g=req.imu_std_g,
            gps_speed_kmh=req.gps_speed_kmh,
            activity_state=req.activity_state,
        )
        result = cal.ingest(sample)
        cal.profile.save(profiles_dir / f"{uid}.json")
        return {"user_id": uid, **result}

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        uid = _validate_user_id(req.user_id)
        cal = get_cal_engine(uid)
        ale = get_alert_engine(uid)

        if req.hr_baseline_bpm is not None:
            hr_base = float(req.hr_baseline_bpm)
            base_source = "request_override"
        elif cal.profile.hr_baseline_bpm is not None:
            hr_base = float(cal.profile.hr_baseline_bpm)
            base_source = "locked_profile"
        else:
            hr_base = 67.0
            base_source = "default_67"

        sample = SensorSample(
            timestamp_sec=req.timestamp_sec,
            body_temp_c=req.body_temp_c,
            ambient_temp_c=req.ambient_temp_c,
            temp_rise_rate_c_per_min=req.temp_rise_rate_c_per_min,
            heart_rate_bpm=req.heart_rate_bpm,
            imu_std_g=req.imu_std_g,
            gps_speed_kmh=req.gps_speed_kmh,
            activity_state=req.activity_state,
        )

        p_edge = float(req.p_edge_override) if req.p_edge_override is not None else predict_edge(sample, hr_base)
        cloud_out = None
        p_cloud_elevated = None
        if req.wifi_connected:
            cloud_out = scorer.predict(sample, hr_base)
            p_cloud_elevated = float(
                cloud_out["probabilities"]["Heat_Exhaustion"] + cloud_out["probabilities"]["Heat_Stroke"]
            )

        dec = ale.step(
            AlertInput(
                timestamp_s=req.timestamp_sec,
                p_edge=p_edge,
                p_cloud=p_cloud_elevated,
                core_temp_c=req.body_temp_c,
                heart_rate_bpm=req.heart_rate_bpm,
                cloud_latency_sec=req.cloud_latency_sec,
                wifi_connected=req.wifi_connected,
                early_drift=req.early_drift,
                fall_detected=req.fall_detected,
                cancel_pressed=req.cancel_pressed,
                gps_fix=req.gps_fix,
                latitude=req.latitude,
                longitude=req.longitude,
                satellites=req.satellites,
                battery_pct=req.battery_pct,
            )
        )
        ale.state.save_json(alerts_dir / f"{uid}.json")

        return {
            "user_id": uid,
            "baseline_hr_bpm": hr_base,
            "baseline_source": base_source,
            "cloud": cloud_out,
            "p_cloud_elevated": round(p_cloud_elevated, 5) if p_cloud_elevated is not None else None,
            "p_edge_elevated": round(p_edge, 5),
            "alert": {
                "sfinal": round(float(dec.sfinal), 5),
                "alpha": round(float(dec.alpha), 4) if dec.alpha is not None else None,
                "cloud_offline": bool(dec.cloud_offline),
                "offset": round(float(dec.offset), 5),
                "candidate_stage": int(dec.candidate_stage),
                "stage": int(dec.stage),
                "stage_name": dec.stage.name,
                "deadman_active": bool(dec.deadman_active),
                "deadman_remaining_sec": round(float(dec.deadman_remaining_sec), 2),
                "cancelled": bool(dec.cancelled),
                "sos_triggered": bool(dec.sos_triggered),
                "sos_packet_hex": dec.sos_packet.hex() if dec.sos_packet is not None else None,
                "sos_packet_bytes": len(dec.sos_packet) if dec.sos_packet is not None else 0,
            },
        }

    @app.post("/feedback")
    def feedback(req: FeedbackRequest) -> dict[str, Any]:
        uid = _validate_user_id(req.user_id)
        cal = get_cal_engine(uid)
        hr_base = float(req.hr_baseline_bpm or cal.profile.hr_baseline_bpm or 67.0)
        sample = SensorSample(
            timestamp_sec=req.timestamp_sec,
            body_temp_c=req.body_temp_c,
            ambient_temp_c=req.ambient_temp_c,
            temp_rise_rate_c_per_min=req.temp_rise_rate_c_per_min,
            heart_rate_bpm=req.heart_rate_bpm,
            imu_std_g=req.imu_std_g,
            gps_speed_kmh=req.gps_speed_kmh,
            activity_state=req.activity_state,
        )
        rec = log_feedback_event(
            log_path=feedback_dir / f"{uid}.jsonl",
            user_id=uid,
            sample=sample,
            hr_baseline_bpm=hr_base,
            model_pred_class=req.model_pred_class,
            label_source=req.label_source,
            user_feedback=req.user_feedback,
        )
        return rec

    @app.post("/sos/decode")
    def decode_sos(req: DecodeSOSRequest) -> dict[str, Any]:
        try:
            raw = bytes.fromhex(req.packet_hex)
            decoded = unpack_sos_packet(raw)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        decoded["stage"] = int(decoded["stage"])
        return decoded

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
