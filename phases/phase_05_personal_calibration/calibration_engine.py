"""Phase 5 (Independent): Personal 20-Minute Calibration, Gated Daily EMA & Verified Feedback Logger.

Input contract:
  - ../phase_01_data_prep/outputs/feature_schema.json
  - ../phase_03_cloud_lgbm/outputs/lgbm_cloud_v1.txt
  - ../phase_03_cloud_lgbm/outputs/lgbm_cloud_v1_calibrator.json

What this module provides:
  1) PersonalCalibrationEngine:
       - States: CALIBRATING -> ACTIVE_MONITORING
       - Skips initial settling period (default 3 min)
       - Collects 20 valid resting minutes (quality-gated: still IMU, ambient < 30 C, valid HR/temp)
       - Pauses timer automatically on movement/heat/PPG glitches (no corrupted baselines!)
       - Locks personal median baseline (hr_baseline_bpm, body_temp_baseline_c, hr_rest_std)
       - Runs hard safety fallback even before minute 20 finishes
  2) Gated Daily EMA Baseline Updater:
       - Gently adapts hr_baseline_bpm (alpha=0.05) ONLY during verified cool, safe rest
       - Blocks heat drift (ambient >= 30 C, body_temp >= 37.5 C, rise_rate > 0.01, recent alert)
  3) Verified Feedback Logger:
       - Saves JSONL records tagged eligible_for_retrain=True ONLY for human-verified labels
       - Prevents unverified model-output feedback loops / self-poisoning
  4) HeatGuardScorer:
       - Loads portable native lgbm_cloud_v1.txt (OMP_NUM_THREADS=1, num_threads=1)
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
from scipy.special import softmax

PHASE_DIR = Path(__file__).resolve().parent
P1_SCHEMA = PHASE_DIR.parent / "phase_01_data_prep" / "outputs" / "feature_schema.json"
P3_MODEL = PHASE_DIR.parent / "phase_03_cloud_lgbm" / "outputs" / "lgbm_cloud_v1.txt"
P3_CAL = PHASE_DIR.parent / "phase_03_cloud_lgbm" / "outputs" / "lgbm_cloud_v1_calibrator.json"

VERIFIED_FEEDBACK_LABELS = {
    "confirmed_fine": 0,
    "false_alarm": 0,
    "mild_heat_discomfort": 1,
    "confirmed_heat_exhaustion": 2,
    "confirmed_heat_stroke": 3,
}


@dataclass
class SensorSample:
    timestamp_sec: float
    body_temp_c: float
    ambient_temp_c: float
    temp_rise_rate_c_per_min: float
    heart_rate_bpm: float
    imu_std_g: float
    gps_speed_kmh: float
    activity_state: str  # Resting, Walking, Outdoor_Work, Running


@dataclass
class CalibrationConfig:
    settle_sec: float = 180.0            # Skip first 3 min settling period
    target_valid_rest_sec: float = 1200.0  # Require 20 valid resting minutes (1,200 s)
    sample_interval_sec: float = 10.0    # Expected spacing per sample (overridable)
    # Quality gates for resting baseline samples
    max_imu_std_g: float = 0.08
    max_ambient_temp_c: float = 30.0
    max_temp_rise_rate: float = 0.01
    min_hr_bpm: float = 40.0
    max_hr_bpm: float = 110.0
    min_body_temp_c: float = 35.5
    max_body_temp_c: float = 37.9
    # Hard safety override during CALIBRATING (never leave user unprotected!)
    fallback_sos_body_temp_c: float = 39.8
    fallback_sos_hr_resting_bpm: float = 175.0
    # Gated daily EMA parameters
    ema_alpha: float = 0.05
    ema_max_body_temp_c: float = 37.5
    ema_min_cool_rest_samples: int = 60  # e.g., 10 min @ 10 s spacing
    ema_alert_cooldown_sec: float = 1800.0  # 30 min cooldown after any alert >= class 1


@dataclass
class UserProfile:
    user_id: str
    state: str = "CALIBRATING"  # CALIBRATING | ACTIVE_MONITORING
    hr_baseline_bpm: float | None = None
    body_temp_baseline_c: float | None = None
    hr_rest_std: float | None = None
    body_temp_rest_std: float | None = None
    valid_rest_sec_collected: float = 0.0
    calibrated_at_utc: str | None = None
    ema_updates: list[dict] = field(default_factory=list)
    last_alert_ts_sec: float | None = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "UserProfile":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


class HeatGuardScorer:
    """Portable LightGBM inference wrapper reading Phase 1 & Phase 3 contracts."""

    def __init__(self, schema_path: Path = P1_SCHEMA, model_path: Path = P3_MODEL, cal_path: Path = P3_CAL):
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        self.features: list[str] = cal["features"]
        self.temperature: float = float(cal.get("temperature", 1.0))
        self.class_names: list[str] = [schema["class_names"][str(i)] for i in range(schema["n_classes"])]
        self.booster = lgb.Booster(model_file=str(model_path))

    def predict(self, sample: SensorSample, hr_baseline_bpm: float) -> dict:
        row = {
            "body_temp_c": sample.body_temp_c,
            "ambient_temp_c": sample.ambient_temp_c,
            "temp_rise_rate_c_per_min": sample.temp_rise_rate_c_per_min,
            "heart_rate_bpm": sample.heart_rate_bpm,
            "hr_baseline_bpm": hr_baseline_bpm,
            "hr_delta_bpm": sample.heart_rate_bpm - hr_baseline_bpm,
            "gps_speed_kmh": sample.gps_speed_kmh,
            "activity_Outdoor_Work": 1.0 if sample.activity_state == "Outdoor_Work" else 0.0,
            "activity_Resting": 1.0 if sample.activity_state == "Resting" else 0.0,
            "activity_Running": 1.0 if sample.activity_state == "Running" else 0.0,
            "activity_Walking": 1.0 if sample.activity_state == "Walking" else 0.0,
        }
        x = np.ascontiguousarray([[row[f] for f in self.features]], dtype=np.float64)
        logits = self.booster.predict(x, raw_score=True, num_threads=1)
        probs = softmax(logits / self.temperature, axis=1)[0]
        pred_cls = int(np.argmax(probs))
        return {
            "pred_class": pred_cls,
            "risk_label": self.class_names[pred_cls],
            "probabilities": {self.class_names[i]: round(float(probs[i]), 5) for i in range(len(self.class_names))},
            "expected_risk_score": round(float(probs @ np.array([0.0, 1.0, 2.0, 3.0])), 4),
            "hr_delta_bpm": round(float(row["hr_delta_bpm"]), 2),
        }


class PersonalCalibrationEngine:
    """State machine managing initial 20-min baseline lock, safety fallback, live scoring & gated EMA."""

    def __init__(self, user_id: str, config: CalibrationConfig | None = None, scorer: HeatGuardScorer | None = None):
        self.cfg = config or CalibrationConfig()
        self.profile = UserProfile(user_id=user_id)
        self.scorer = scorer
        self._first_ts_sec: float | None = None
        self._hr_buffer: list[float] = []
        self._bt_buffer: list[float] = []
        self._cool_rest_hr_window: list[float] = []
        self._last_sample_ts_sec: float | None = None

    def _quality_gate(self, s: SensorSample, max_body_temp: float) -> tuple[bool, str]:
        if s.activity_state != "Resting":
            return False, f"activity={s.activity_state}"
        if s.imu_std_g >= self.cfg.max_imu_std_g:
            return False, f"movement_imu={s.imu_std_g:.3f}g"
        if s.ambient_temp_c >= self.cfg.max_ambient_temp_c:
            return False, f"hot_ambient={s.ambient_temp_c:.1f}C"
        if s.temp_rise_rate_c_per_min > self.cfg.max_temp_rise_rate:
            return False, f"rising_temp={s.temp_rise_rate_c_per_min:.3f}C/min"
        if not (self.cfg.min_hr_bpm <= s.heart_rate_bpm <= self.cfg.max_hr_bpm):
            return False, f"hr_outlier={s.heart_rate_bpm:.1f}bpm"
        if not (self.cfg.min_body_temp_c <= s.body_temp_c <= max_body_temp):
            return False, f"body_temp_out_of_rest_range={s.body_temp_c:.2f}C"
        return True, "ok"

    def _hard_safety_override(self, s: SensorSample) -> bool:
        if s.body_temp_c >= self.cfg.fallback_sos_body_temp_c:
            return True
        if s.activity_state == "Resting" and s.imu_std_g < self.cfg.max_imu_std_g and s.heart_rate_bpm >= self.cfg.fallback_sos_hr_resting_bpm:
            return True
        return False

    def ingest(self, s: SensorSample) -> dict:
        if self._first_ts_sec is None:
            self._first_ts_sec = s.timestamp_sec
        dt = self.cfg.sample_interval_sec if self._last_sample_ts_sec is None else max(0.0, s.timestamp_sec - self._last_sample_ts_sec)
        if dt <= 0.0:
            dt = self.cfg.sample_interval_sec
        self._last_sample_ts_sec = s.timestamp_sec

        # 1) Safety override ALWAYS active (even during initial 20-min calibration!).
        if self._hard_safety_override(s):
            self.profile.last_alert_ts_sec = s.timestamp_sec
            return {
                "state": self.profile.state,
                "action": "SAFETY_OVERRIDE_SOS",
                "pred_class": 3,
                "risk_label": "Heat_Stroke",
                "expected_risk_score": 3.0,
                "reason": f"hard_threshold_exceeded (body_temp={s.body_temp_c:.2f}C, hr={s.heart_rate_bpm:.1f})",
            }

        # 2) Initial 20-minute resting calibration phase.
        if self.profile.state == "CALIBRATING":
            elapsed_since_boot = s.timestamp_sec - self._first_ts_sec
            if elapsed_since_boot < self.cfg.settle_sec:
                return {
                    "state": "CALIBRATING",
                    "action": "SETTLING_SKIP",
                    "progress_pct": 0.0,
                    "reason": f"settling_period ({elapsed_since_boot:.0f}/{self.cfg.settle_sec:.0f}s)",
                }

            ok, reason = self._quality_gate(s, max_body_temp=self.cfg.max_body_temp_c)
            if not ok:
                return {
                    "state": "CALIBRATING",
                    "action": "PAUSED_BAD_SAMPLE",
                    "progress_pct": round(100.0 * self.profile.valid_rest_sec_collected / self.cfg.target_valid_rest_sec, 1),
                    "reason": reason,
                }

            self._hr_buffer.append(s.heart_rate_bpm)
            self._bt_buffer.append(s.body_temp_c)
            self.profile.valid_rest_sec_collected += dt

            if self.profile.valid_rest_sec_collected >= self.cfg.target_valid_rest_sec:
                self.profile.hr_baseline_bpm = round(float(np.median(self._hr_buffer)), 2)
                self.profile.body_temp_baseline_c = round(float(np.median(self._bt_buffer)), 3)
                self.profile.hr_rest_std = round(float(np.std(self._hr_buffer)), 2)
                self.profile.body_temp_rest_std = round(float(np.std(self._bt_buffer)), 3)
                self.profile.state = "ACTIVE_MONITORING"
                self.profile.calibrated_at_utc = datetime.now(timezone.utc).isoformat()
                return {
                    "state": "ACTIVE_MONITORING",
                    "action": "BASELINE_LOCKED",
                    "progress_pct": 100.0,
                    "hr_baseline_bpm": self.profile.hr_baseline_bpm,
                    "body_temp_baseline_c": self.profile.body_temp_baseline_c,
                    "n_clean_samples": len(self._hr_buffer),
                }

            return {
                "state": "CALIBRATING",
                "action": "COLLECTING_REST",
                "progress_pct": round(100.0 * self.profile.valid_rest_sec_collected / self.cfg.target_valid_rest_sec, 1),
                "reason": "ok",
            }

        # 3) Active monitoring phase (predict with locked personal baseline + optional gated EMA).
        assert self.profile.hr_baseline_bpm is not None
        out = {
            "state": "ACTIVE_MONITORING",
            "action": "PREDICTED",
            "hr_baseline_bpm": self.profile.hr_baseline_bpm,
        }
        if self.scorer is not None:
            pred = self.scorer.predict(s, self.profile.hr_baseline_bpm)
            out.update(pred)
            if pred["pred_class"] >= 1:
                self.profile.last_alert_ts_sec = s.timestamp_sec
        return out

    def try_daily_ema_update(self, rest_window: list[SensorSample], current_ts_sec: float) -> dict:
        """Strictly gated daily baseline EMA — rejects hot/alert/noisy windows to prevent heat-drift masking."""
        if self.profile.state != "ACTIVE_MONITORING" or self.profile.hr_baseline_bpm is None:
            return {"updated": False, "reason": "not_calibrated"}

        if self.profile.last_alert_ts_sec is not None:
            since_alert = current_ts_sec - self.profile.last_alert_ts_sec
            if since_alert < self.cfg.ema_alert_cooldown_sec:
                return {"updated": False, "reason": f"alert_cooldown ({since_alert:.0f}s < {self.cfg.ema_alert_cooldown_sec:.0f}s)"}

        clean_hr = []
        reject_reasons: dict[str, int] = {}
        for s in rest_window:
            ok, reason = self._quality_gate(s, max_body_temp=self.cfg.ema_max_body_temp_c)
            if ok:
                clean_hr.append(s.heart_rate_bpm)
            else:
                key = reason.split("=")[0]
                reject_reasons[key] = reject_reasons.get(key, 0) + 1

        if len(clean_hr) < self.cfg.ema_min_cool_rest_samples:
            return {
                "updated": False,
                "reason": f"insufficient_clean_cool_rest ({len(clean_hr)}/{self.cfg.ema_min_cool_rest_samples})",
                "reject_reasons": reject_reasons,
            }

        old_base = self.profile.hr_baseline_bpm
        session_median = float(np.median(clean_hr))
        new_base = (1.0 - self.cfg.ema_alpha) * old_base + self.cfg.ema_alpha * session_median
        self.profile.hr_baseline_bpm = round(new_base, 3)
        event = {
            "ts_sec": current_ts_sec,
            "old_baseline_bpm": round(old_base, 3),
            "clean_session_median_bpm": round(session_median, 3),
            "new_baseline_bpm": round(new_base, 3),
            "alpha": self.cfg.ema_alpha,
            "n_clean_samples": len(clean_hr),
        }
        self.profile.ema_updates.append(event)
        return {"updated": True, **event}


def log_feedback_event(
    log_path: Path,
    user_id: str,
    sample: SensorSample,
    hr_baseline_bpm: float,
    model_pred_class: int,
    label_source: str,
    user_feedback: str | None = None,
) -> dict:
    """Writes feedback record to JSONL. Only human-verified labels are marked eligible_for_retrain=True."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    is_verified = (label_source == "human_verified") and (user_feedback in VERIFIED_FEEDBACK_LABELS)
    record = {
        "logged_at_utc": datetime.now(timezone.utc).isoformat(),
        "user_id": user_id,
        "features": {
            "body_temp_c": sample.body_temp_c,
            "ambient_temp_c": sample.ambient_temp_c,
            "temp_rise_rate_c_per_min": sample.temp_rise_rate_c_per_min,
            "heart_rate_bpm": sample.heart_rate_bpm,
            "hr_baseline_bpm": hr_baseline_bpm,
            "hr_delta_bpm": round(sample.heart_rate_bpm - hr_baseline_bpm, 2),
            "gps_speed_kmh": sample.gps_speed_kmh,
            "activity_state": sample.activity_state,
        },
        "model_pred_class": int(model_pred_class),
        "label_source": label_source,
        "user_feedback": user_feedback,
        "verified_target_label": VERIFIED_FEEDBACK_LABELS[user_feedback] if is_verified else None,
        "eligible_for_retrain": bool(is_verified),
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record
