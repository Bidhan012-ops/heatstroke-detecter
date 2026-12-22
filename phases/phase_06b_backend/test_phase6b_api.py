"""Automated end-to-end tests for Phase 6B FastAPI backend.

Run independently:
  python phases/phase_06b_backend/test_phase6b_api.py
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="hg_phase6b_test_"))
    try:
        client = TestClient(create_app(state_dir=tmp_dir))
        passed = 0
        total = 8

        # 1. GET /health
        r = client.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["cloud_model"] == "lgbm_cloud_v1.txt"
        print("[PASS] 1. GET /health -> OK (lgbm_cloud_v1.txt loaded)")
        passed += 1

        # 2. Validation rejects out-of-range / extra fields (422)
        bad = client.post(
            "/predict",
            json={
                "user_id": "API_USER_01",
                "timestamp_sec": 0,
                "body_temp_c": 99.0,  # invalid!
                "ambient_temp_c": 30.0,
                "temp_rise_rate_c_per_min": 0.0,
                "heart_rate_bpm": 80.0,
            },
        )
        assert bad.status_code == 422
        print("[PASS] 2. POST /predict rejects invalid sensor values (HTTP 422)")
        passed += 1

        # 3. 20-min calibration via POST /calibrate (3 min settle + 20 min clean rest @ 62 bpm)
        locked = False
        for i in range(145):
            resp = client.post(
                "/calibrate",
                json={
                    "user_id": "API_USER_01",
                    "timestamp_sec": float(i * 10),
                    "body_temp_c": 36.7,
                    "ambient_temp_c": 25.0,
                    "temp_rise_rate_c_per_min": 0.0,
                    "heart_rate_bpm": 62.0,
                    "imu_std_g": 0.02,
                    "gps_speed_kmh": 0.0,
                    "activity_state": "Resting",
                },
            )
            assert resp.status_code == 200
            if resp.json()["action"] == "BASELINE_LOCKED":
                locked = True
                break
        assert locked
        user_info = client.get("/users/API_USER_01").json()
        assert user_info["profile"]["state"] == "ACTIVE_MONITORING"
        assert user_info["profile"]["hr_baseline_bpm"] == 62.0
        print("[PASS] 3. POST /calibrate locked personal baseline HR=62.0 & persisted profile")
        passed += 1

        # 4. POST /predict uses locked profile baseline (Normal + Heat Stroke)
        r_norm = client.post(
            "/predict",
            json={
                "user_id": "API_USER_01",
                "timestamp_sec": 2000.0,
                "body_temp_c": 36.7,
                "ambient_temp_c": 25.0,
                "temp_rise_rate_c_per_min": 0.0,
                "heart_rate_bpm": 68.0,
                "activity_state": "Resting",
            },
        )
        assert r_norm.status_code == 200
        d_norm = r_norm.json()
        assert d_norm["baseline_source"] == "locked_profile"
        assert d_norm["cloud"]["risk_label"] == "Normal"
        assert d_norm["alert"]["sfinal"] < 0.1
        print("[PASS] 4. POST /predict uses locked_profile (Normal: sfinal=" + str(d_norm["alert"]["sfinal"]) + ")")
        passed += 1

        # 5. Cloud offline failover keeps high-risk alert alive
        r_off = client.post(
            "/predict",
            json={
                "user_id": "API_USER_01",
                "timestamp_sec": 2012.0,
                "body_temp_c": 39.4,
                "ambient_temp_c": 41.0,
                "temp_rise_rate_c_per_min": 0.12,
                "heart_rate_bpm": 142.0,
                "wifi_connected": False,
                "activity_state": "Outdoor_Work",
            },
        )
        assert r_off.status_code == 200
        d_off = r_off.json()
        assert d_off["alert"]["cloud_offline"] is True and d_off["cloud"] is None
        assert d_off["alert"]["sfinal"] > 0.85
        print("[PASS] 5. POST /predict offline failover kept high risk (sfinal=" + str(d_off["alert"]["sfinal"]) + ")")
        passed += 1

        # 6. Full Stage 3 escalation -> 15 s dead-man -> 26-byte CRC-16 SOS packet -> /sos/decode
        sos_hex = None
        for sec in range(2020, 2060):
            r_sos = client.post(
                "/predict",
                json={
                    "user_id": "API_USER_01",
                    "timestamp_sec": float(sec),
                    "body_temp_c": 40.7,
                    "ambient_temp_c": 44.0,
                    "temp_rise_rate_c_per_min": 0.20,
                    "heart_rate_bpm": 165.0,
                    "fall_detected": True,
                    "gps_fix": True,
                    "latitude": 22.5726,
                    "longitude": 88.3639,
                    "satellites": 8,
                    "battery_pct": 81,
                    "activity_state": "Resting",
                },
            )
            assert r_sos.status_code == 200
            al = r_sos.json()["alert"]
            if al["sos_triggered"]:
                sos_hex = al["sos_packet_hex"]
                assert al["sos_packet_bytes"] == 26
                break
        assert sos_hex is not None
        dec_r = client.post("/sos/decode", json={"packet_hex": sos_hex})
        assert dec_r.status_code == 200 and dec_r.json()["crc_valid"] is True and dec_r.json()["stage"] == 3
        print(f"[PASS] 6. Stage 3 SOS packet emitted & decoded via /sos/decode (CRC=True, len=26)")
        passed += 1

        # 7. Corrupted CRC rejected by /sos/decode (422)
        bad_hex = sos_hex[:-2] + ("00" if sos_hex[-2:] != "00" else "ff")
        assert client.post("/sos/decode", json={"packet_hex": bad_hex}).status_code == 422
        print("[PASS] 7. POST /sos/decode rejects corrupted CRC-16 packet (HTTP 422)")
        passed += 1

        # 8. Verified-only feedback logging (/feedback)
        fb_ok = client.post(
            "/feedback",
            json={
                "user_id": "API_USER_01",
                "timestamp_sec": 2100.0,
                "body_temp_c": 39.2,
                "ambient_temp_c": 41.0,
                "temp_rise_rate_c_per_min": 0.11,
                "heart_rate_bpm": 138.0,
                "model_pred_class": 2,
                "label_source": "human_verified",
                "user_feedback": "confirmed_heat_exhaustion",
            },
        )
        fb_auto = client.post(
            "/feedback",
            json={
                "user_id": "API_USER_01",
                "timestamp_sec": 2110.0,
                "body_temp_c": 38.4,
                "ambient_temp_c": 37.0,
                "temp_rise_rate_c_per_min": 0.06,
                "heart_rate_bpm": 122.0,
                "model_pred_class": 1,
                "label_source": "auto_model_prediction",
                "user_feedback": None,
            },
        )
        assert fb_ok.status_code == 200 and fb_ok.json()["eligible_for_retrain"] is True
        assert fb_auto.status_code == 200 and fb_auto.json()["eligible_for_retrain"] is False
        print("[PASS] 8. POST /feedback accepts verified labels & blocks unverified auto-predictions")
        passed += 1

        print(f"\nRESULT: {passed}/{total} Phase 6B API tests passed!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
