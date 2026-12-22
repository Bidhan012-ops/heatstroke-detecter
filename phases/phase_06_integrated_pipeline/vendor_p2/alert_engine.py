"""Pure-Python HeatGuard AI Stage-1/2/3 alert fusion, state machine, and 26-byte SOS packet.

Designed with zero third-party dependencies so every equation, timer, flag, and
bitfield maps 1-to-1 to ESP32 C++ firmware later.

PROVISIONAL-SPEC NOTE (Rule 1 & Rule 2):
`docs/patient_application_base_.pdf` (sections 5.6–5.8) is NOT present in this
workspace. Every rule specified directly in the user prompt is implemented
literally below. Any detail that would normally come from patent sections
5.6–5.8 (exact 26-byte SOS field layout, CRC-16 variant, early-drift default
boolean input, and post-cancel re-arm behavior) is cleanly parameterized and
explicitly marked PROVISIONAL pending review of the patent PDF.
"""

from __future__ import annotations

import json
import struct
from dataclasses import asdict, dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any


class AlertStage(IntEnum):
    """Discrete wearable alert stages."""

    NORMAL = 0
    STAGE_1_CAUTION = 1
    STAGE_2_HIGH = 2
    STAGE_3_SOS = 3


# Patent-aligned constants supplied by prompt
ALPHA_BASE = 0.4
ALPHA_LATENCY_WEIGHT = 0.6
LATENCY_SCALE_SEC = 3.0

CLOUD_LOST_TIMEOUT_SEC = 10.0
OFFSET_EMA_ALPHA = 0.05
OFFSET_LIMIT = 0.15

THR_STAGE_1 = 0.40
THR_STAGE_2 = 0.65
THR_STAGE_3 = 0.85
THR_CORE_TEMP_STAGE_2_C = 38.5

CONFIRMATION_SEC = 6.0
HYSTERESIS_MARGIN = 0.05
HYSTERESIS_SEC = 12.0
HYSTERESIS_CORE_TEMP_STAGE_2_EXIT_C = 38.2

DEADMAN_COUNTDOWN_SEC = 15.0

# PROVISIONAL 26-byte SOS packet layout (pending patent §5.6–5.8):
#   B: magic (0xA5)                [1]
#   B: version_flags               [1]  (high nibble=version 1, bits: 0=gps_valid, 1=fall, 2=cloud_offline)
#   I: timestamp_s (epoch uint32)  [4]
#   i: lat_e7 (int32, 0 if no fix) [4]
#   i: lon_e7 (int32, 0 if no fix) [4]
#   H: core_temp_c_x100            [2]
#   B: heart_rate_bpm              [1]
#   B: sfinal_u8 (0..255)          [1]
#   B: stage_u8 (0..3)             [1]
#   B: satellites (0 if no fix)    [1]
#   B: battery_pct (0..100)        [1]
#   H: seq_num (uint16)            [2]
#   B: reserved (0x00)             [1]
#   H: crc16 (CCITT-FALSE, 0..23)  [2]
# Total: 1+1+4+4+4+2+1+1+1+1+1+2+1+2 = 26 bytes
SOS_MAGIC = 0xA5
SOS_VERSION = 1
SOS_HEADER_BODY_FORMAT = ">BB Iii H BBBBB H B".replace(" ", "")  # 24 bytes
SOS_FULL_FORMAT = SOS_HEADER_BODY_FORMAT + "H"  # 26 bytes
SOS_PACKET_SIZE = 26

FLAG_GPS_VALID = 0x01
FLAG_FALL_DETECTED = 0x02
FLAG_CLOUD_OFFLINE = 0x04

assert struct.calcsize(SOS_HEADER_BODY_FORMAT) == 24
assert struct.calcsize(SOS_FULL_FORMAT) == SOS_PACKET_SIZE


def crc16_ccitt_false(data: bytes) -> int:
    """CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF, no reflection, xorout=0x0000).

    PROVISIONAL polynomial pending patent PDF §5.6–5.8 verification.
    """
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def _clip(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def compute_alpha(latency_sec: float) -> float:
    """Compute adaptive fusion weight alpha = 0.4 + 0.6 * min(1, Lc / 3s)."""
    lc = max(0.0, float(latency_sec))
    return ALPHA_BASE + ALPHA_LATENCY_WEIGHT * min(1.0, lc / LATENCY_SCALE_SEC)


def update_offset_ema(current_offset: float, p_edge: float, p_cloud: float) -> float:
    """Update cloud-edge bias offset via EMA (factor 0.05), clamped to ±0.15."""
    raw = (1.0 - OFFSET_EMA_ALPHA) * current_offset + OFFSET_EMA_ALPHA * (p_cloud - p_edge)
    return _clip(raw, -OFFSET_LIMIT, OFFSET_LIMIT)


def pack_sos_packet(
    timestamp_s: int,
    core_temp_c: float,
    heart_rate_bpm: float,
    sfinal: float,
    stage: AlertStage,
    battery_pct: int,
    seq_num: int,
    gps_fix: bool,
    latitude: float | None = None,
    longitude: float | None = None,
    satellites: int = 0,
    fall_detected: bool = False,
    cloud_offline: bool = False,
) -> bytes:
    """Pack a 26-byte SOS packet with CRC-16. Works cleanly when GPS fix is absent."""
    flags = 0
    if gps_fix and latitude is not None and longitude is not None:
        flags |= FLAG_GPS_VALID
        lat_e7 = int(round(_clip(latitude, -90.0, 90.0) * 1e7))
        lon_e7 = int(round(_clip(longitude, -180.0, 180.0) * 1e7))
        sat_u8 = int(_clip(satellites, 0, 255))
    else:
        lat_e7 = 0
        lon_e7 = 0
        sat_u8 = 0

    if fall_detected:
        flags |= FLAG_FALL_DETECTED
    if cloud_offline:
        flags |= FLAG_CLOUD_OFFLINE

    version_flags = ((SOS_VERSION & 0x0F) << 4) | (flags & 0x0F)
    temp_x100 = int(round(_clip(core_temp_c, 0.0, 655.35) * 100.0))
    hr_u8 = int(round(_clip(heart_rate_bpm, 0.0, 255.0)))
    sfinal_u8 = int(round(_clip(sfinal, 0.0, 1.0) * 255.0))
    bat_u8 = int(_clip(battery_pct, 0, 100))
    seq_u16 = int(seq_num) & 0xFFFF
    ts_u32 = int(timestamp_s) & 0xFFFFFFFF

    body = struct.pack(
        SOS_HEADER_BODY_FORMAT,
        SOS_MAGIC,
        version_flags,
        ts_u32,
        lat_e7,
        lon_e7,
        temp_x100,
        hr_u8,
        sfinal_u8,
        int(stage),
        sat_u8,
        bat_u8,
        seq_u16,
        0x00,
    )
    crc = crc16_ccitt_false(body)
    packet = body + struct.pack(">H", crc)
    assert len(packet) == SOS_PACKET_SIZE
    return packet


def unpack_sos_packet(packet: bytes) -> dict[str, Any]:
    """Validate length + CRC-16 and unpack a 26-byte SOS packet."""
    if len(packet) != SOS_PACKET_SIZE:
        raise ValueError(f"Expected {SOS_PACKET_SIZE}-byte SOS packet, got {len(packet)} bytes.")
    body = packet[:24]
    crc_obs = struct.unpack(">H", packet[24:26])[0]
    crc_exp = crc16_ccitt_false(body)
    if crc_obs != crc_exp:
        raise ValueError(f"CRC-16 mismatch: got 0x{crc_obs:04X}, expected 0x{crc_exp:04X}.")

    (
        magic,
        version_flags,
        ts_u32,
        lat_e7,
        lon_e7,
        temp_x100,
        hr_u8,
        sfinal_u8,
        stage_u8,
        sat_u8,
        bat_u8,
        seq_u16,
        _reserved,
    ) = struct.unpack(SOS_HEADER_BODY_FORMAT, body)
    if magic != SOS_MAGIC:
        raise ValueError(f"Invalid SOS magic byte: 0x{magic:02X}")

    flags = version_flags & 0x0F
    gps_valid = bool(flags & FLAG_GPS_VALID)
    return {
        "magic": magic,
        "version": (version_flags >> 4) & 0x0F,
        "gps_valid": gps_valid,
        "fall_detected": bool(flags & FLAG_FALL_DETECTED),
        "cloud_offline": bool(flags & FLAG_CLOUD_OFFLINE),
        "timestamp_s": ts_u32,
        "latitude": lat_e7 / 1e7 if gps_valid else None,
        "longitude": lon_e7 / 1e7 if gps_valid else None,
        "core_temp_c": temp_x100 / 100.0,
        "heart_rate_bpm": hr_u8,
        "sfinal": sfinal_u8 / 255.0,
        "stage": AlertStage(stage_u8),
        "satellites": sat_u8,
        "battery_pct": bat_u8,
        "seq_num": seq_u16,
        "crc16": crc_obs,
        "crc_valid": True,
    }


@dataclass
class AlertInput:
    """Single sensor/cloud tick fed into AlertEngine.step()."""

    timestamp_s: float
    p_edge: float
    core_temp_c: float
    heart_rate_bpm: float
    p_cloud: float | None = None
    cloud_latency_sec: float = 0.0
    wifi_connected: bool = True
    early_drift: bool = False
    fall_detected: bool = False
    cancel_pressed: bool = False
    gps_fix: bool = False
    latitude: float | None = None
    longitude: float | None = None
    satellites: int = 0
    battery_pct: int = 100


@dataclass
class AlertEngineState:
    """Persistent state struct (maps cleanly to ESP32 NVS / RTC RAM)."""

    offset: float = 0.0
    current_stage: int = 0
    last_timestamp_s: float | None = None
    last_cloud_reply_s: float | None = None
    pending_escalation_stage: int | None = None
    escalation_elapsed_s: float = 0.0
    deescalation_pending: bool = False
    deescalation_elapsed_s: float = 0.0
    deadman_active: bool = False
    deadman_elapsed_s: float = 0.0
    sos_sent_for_episode: bool = False
    cancelled_for_episode: bool = False
    sos_seq_num: int = 0

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load_json(cls, path: Path) -> "AlertEngineState":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(**raw)


@dataclass
class AlertDecision:
    """Output emitted after each tick."""

    timestamp_s: float
    sfinal: float
    alpha: float | None
    cloud_offline: bool
    offset: float
    candidate_stage: AlertStage
    stage: AlertStage
    deadman_active: bool
    deadman_remaining_sec: float
    cancelled: bool
    sos_triggered: bool
    sos_packet: bytes | None


def classify_candidate_stage(
    sfinal: float,
    core_temp_c: float,
    early_drift: bool,
    fall_detected: bool,
) -> AlertStage:
    """Evaluate raw instantaneous stage before confirmation/hysteresis timers."""
    if sfinal >= THR_STAGE_3 or (fall_detected and sfinal >= THR_STAGE_1):
        return AlertStage.STAGE_3_SOS
    if sfinal >= THR_STAGE_2 or core_temp_c >= THR_CORE_TEMP_STAGE_2_C:
        return AlertStage.STAGE_2_HIGH
    if sfinal >= THR_STAGE_1 or early_drift:
        return AlertStage.STAGE_1_CAUTION
    return AlertStage.NORMAL


def _can_exit_stage(
    current: AlertStage,
    sfinal: float,
    core_temp_c: float,
    early_drift: bool,
    fall_detected: bool,
) -> bool:
    """Return True iff hysteresis exit conditions for current stage are satisfied."""
    if current == AlertStage.STAGE_3_SOS:
        sfinal_ok = sfinal < (THR_STAGE_3 - HYSTERESIS_MARGIN)  # < 0.80
        fall_ok = not (fall_detected and sfinal >= THR_STAGE_1)
        return sfinal_ok and fall_ok
    if current == AlertStage.STAGE_2_HIGH:
        return (
            sfinal < (THR_STAGE_2 - HYSTERESIS_MARGIN)  # < 0.60
            and core_temp_c < HYSTERESIS_CORE_TEMP_STAGE_2_EXIT_C  # < 38.2
        )
    if current == AlertStage.STAGE_1_CAUTION:
        return sfinal < (THR_STAGE_1 - HYSTERESIS_MARGIN) and not early_drift  # < 0.35
    return False


class AlertEngine:
    """Deterministic pure-Python state machine ready to port directly to ESP32 C++."""

    def __init__(self, state: AlertEngineState | None = None) -> None:
        self.state = state if state is not None else AlertEngineState()

    def step(self, inp: AlertInput) -> AlertDecision:
        st = self.state
        p_edge = _clip(float(inp.p_edge), 0.0, 1.0)
        ts = float(inp.timestamp_s)

        if st.last_timestamp_s is None:
            dt = 0.0
        else:
            dt = max(0.0, ts - st.last_timestamp_s)
        st.last_timestamp_s = ts

        # 1. Cloud health, offset EMA update, and adaptive fusion
        has_cloud_now = inp.wifi_connected and (inp.p_cloud is not None)
        if has_cloud_now:
            p_cloud = _clip(float(inp.p_cloud), 0.0, 1.0)  # type: ignore[arg-type]
            st.last_cloud_reply_s = ts
            st.offset = update_offset_ema(st.offset, p_edge, p_cloud)
            alpha = compute_alpha(inp.cloud_latency_sec)
            sfinal = _clip(alpha * p_edge + (1.0 - alpha) * p_cloud, 0.0, 1.0)
            cloud_offline = False
        else:
            cloud_age = float("inf") if st.last_cloud_reply_s is None else (ts - st.last_cloud_reply_s)
            cloud_offline = (not inp.wifi_connected) or (cloud_age >= CLOUD_LOST_TIMEOUT_SEC)
            alpha = None
            sfinal = _clip(p_edge + st.offset, 0.0, 1.0)

        # 2. Raw candidate stage
        candidate = classify_candidate_stage(sfinal, inp.core_temp_c, inp.early_drift, inp.fall_detected)
        current = AlertStage(st.current_stage)

        # 3. Stage transitions: 6 s escalation confirmation / 12 s hysteresis de-escalation
        entered_stage3_this_tick = False
        if candidate > current:
            st.deescalation_pending = False
            st.deescalation_elapsed_s = 0.0
            if st.pending_escalation_stage == int(candidate):
                st.escalation_elapsed_s += dt
            else:
                st.pending_escalation_stage = int(candidate)
                st.escalation_elapsed_s = 0.0
            if st.escalation_elapsed_s >= CONFIRMATION_SEC - 1e-9:
                current = candidate
                st.current_stage = int(current)
                st.pending_escalation_stage = None
                st.escalation_elapsed_s = 0.0
                if current == AlertStage.STAGE_3_SOS and not st.cancelled_for_episode and not st.sos_sent_for_episode:
                    st.deadman_active = True
                    st.deadman_elapsed_s = 0.0
                    entered_stage3_this_tick = True
        elif candidate < current:
            st.pending_escalation_stage = None
            st.escalation_elapsed_s = 0.0
            if _can_exit_stage(current, sfinal, inp.core_temp_c, inp.early_drift, inp.fall_detected):
                if st.deescalation_pending:
                    st.deescalation_elapsed_s += dt
                else:
                    # Start timing only once exit conditions actually become true
                    st.deescalation_pending = True
                    st.deescalation_elapsed_s = 0.0
                if st.deescalation_elapsed_s >= HYSTERESIS_SEC - 1e-9:
                    current = candidate
                    st.current_stage = int(current)
                    st.deescalation_pending = False
                    st.deescalation_elapsed_s = 0.0
                    if current < AlertStage.STAGE_3_SOS:
                        st.deadman_active = False
                        st.deadman_elapsed_s = 0.0
                        st.sos_sent_for_episode = False
                        st.cancelled_for_episode = False
            else:
                st.deescalation_pending = False
                st.deescalation_elapsed_s = 0.0
        else:
            st.pending_escalation_stage = None
            st.escalation_elapsed_s = 0.0
            st.deescalation_pending = False
            st.deescalation_elapsed_s = 0.0

        # 4. Dead-man 15 s countdown, cancel button, and 26-byte SOS packet
        sos_triggered = False
        sos_packet: bytes | None = None
        if inp.cancel_pressed and st.deadman_active:
            st.deadman_active = False
            st.deadman_elapsed_s = 0.0
            st.cancelled_for_episode = True

        if st.deadman_active and current == AlertStage.STAGE_3_SOS and not st.sos_sent_for_episode:
            if not entered_stage3_this_tick:
                st.deadman_elapsed_s += dt
            remaining = max(0.0, DEADMAN_COUNTDOWN_SEC - st.deadman_elapsed_s)
            if st.deadman_elapsed_s >= DEADMAN_COUNTDOWN_SEC - 1e-9:
                st.deadman_active = False
                st.sos_sent_for_episode = True
                sos_triggered = True
                sos_packet = pack_sos_packet(
                    timestamp_s=int(ts),
                    core_temp_c=inp.core_temp_c,
                    heart_rate_bpm=inp.heart_rate_bpm,
                    sfinal=sfinal,
                    stage=current,
                    battery_pct=inp.battery_pct,
                    seq_num=st.sos_seq_num,
                    gps_fix=inp.gps_fix,
                    latitude=inp.latitude,
                    longitude=inp.longitude,
                    satellites=inp.satellites,
                    fall_detected=inp.fall_detected,
                    cloud_offline=cloud_offline,
                )
                st.sos_seq_num = (st.sos_seq_num + 1) & 0xFFFF
        else:
            remaining = 0.0

        return AlertDecision(
            timestamp_s=ts,
            sfinal=sfinal,
            alpha=alpha,
            cloud_offline=cloud_offline,
            offset=st.offset,
            candidate_stage=candidate,
            stage=current,
            deadman_active=st.deadman_active,
            deadman_remaining_sec=remaining,
            cancelled=st.cancelled_for_episode,
            sos_triggered=sos_triggered,
            sos_packet=sos_packet,
        )
