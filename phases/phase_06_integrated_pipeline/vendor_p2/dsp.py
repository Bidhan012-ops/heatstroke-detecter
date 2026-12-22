"""DSP, 60 s baselining, and IMU fall-detector modules for HeatGuard AI.

Designed with simple scalar/ring-buffer state so every equation maps cleanly to
ESP32 C++ firmware later. Uses only Python stdlib, NumPy, and SciPy (coefficient
design only; filtering itself runs via direct-form II transposed biquads).

PROVISIONAL-SPEC NOTE (Rule 1 & Rule 2):
- `docs/patient_application_base_.pdf` (sections 5.3 and 5.7) is NOT present in
  this workspace. All numerical thresholds, filter cutoffs, orders, NLMS step
  size/tap counts, and fall-detection windows are PROVISIONAL engineering
  defaults parameterized in `configs/default.yaml` and must be checked against
  the patent PDF once uploaded.
- The dataset (`data/raw/heat_stroke_band__GOOD_dataset.xlsx`) contains NO raw
  PPG, accelerometer, GSR, or humidity channels. Every test for this module runs
  on clearly labeled SYNTHETIC signals as unit verification of the code — NOT
  accuracy or clinical performance results (marked `SIMULATED` in
  `docs/traceability.md`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterable, Sequence

import numpy as np
from scipy.signal import butter


class FallState(IntEnum):
    """Three-phase IMU fall-detector state machine."""

    IDLE = 0
    FREE_FALL = 1
    IMPACT_WAIT_IMMOBILITY = 2
    FALL_CONFIRMED = 3


@dataclass(frozen=True)
class BandpassConfig:
    """Configuration for cascaded biquad band-pass filtering."""

    sample_rate_hz: float = 50.0
    low_cut_hz: float = 0.5
    high_cut_hz: float = 4.0
    order: int = 4  # Butterworth order (yields `order` biquad sections for band-pass)


@dataclass(frozen=True)
class NLMSConfig:
    """Configuration for normalised LMS adaptive motion-artifact cancellation."""

    num_taps: int = 16
    step_size: float = 0.1
    eps: float = 1e-6
    weight_clip: float = 10.0


@dataclass(frozen=True)
class BaselineConfig:
    """Configuration for 60 s resting baseline calibration."""

    duration_sec: float = 60.0
    min_valid_samples: int = 20
    max_motion_g: float = 0.25
    hr_valid_min_bpm: float = 35.0
    hr_valid_max_bpm: float = 220.0
    trim_fraction: float = 0.10


@dataclass(frozen=True)
class FallDetectorConfig:
    """Configuration for the 3-phase IMU fall detector."""

    free_fall_g: float = 0.6
    free_fall_min_samples: int = 2
    impact_g: float = 2.5
    impact_window_sec: float = 1.0
    impact_settle_sec: float = 0.5
    immobility_sec: float = 2.0
    immobility_dev_g: float = 0.25
    min_tilt_change_deg: float = 45.0
    require_tilt_change: bool = False


class BandpassFilter:
    """Streaming Direct-Form II Transposed Butterworth band-pass filter.

    Uses second-order sections (biquads) so streaming sample-by-sample output
    matches batch execution and ports directly to C++ with tiny RAM usage.
    """

    def __init__(self, config: BandpassConfig | None = None) -> None:
        cfg = config or BandpassConfig()
        nyquist = 0.5 * cfg.sample_rate_hz
        if cfg.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        if not (0.0 < cfg.low_cut_hz < cfg.high_cut_hz < nyquist):
            raise ValueError(
                f"Require 0 < low_cut_hz < high_cut_hz < {nyquist} Hz, got "
                f"({cfg.low_cut_hz}, {cfg.high_cut_hz})"
            )
        if cfg.order < 1:
            raise ValueError("order must be >= 1")

        self.config = cfg
        sos = butter(
            cfg.order,
            [cfg.low_cut_hz / nyquist, cfg.high_cut_hz / nyquist],
            btype="bandpass",
            output="sos",
        )
        # Each row: [b0, b1, b2, a0(=1), a1, a2]
        self.sos: np.ndarray = np.asarray(sos, dtype=np.float64)
        self._z: np.ndarray = np.zeros((self.sos.shape[0], 2), dtype=np.float64)

    def reset(self) -> None:
        """Clear biquad delay state."""
        self._z.fill(0.0)

    def step(self, sample: float) -> float:
        """Process one scalar sample and return the band-passed value."""
        if not math.isfinite(sample):
            raise ValueError(f"Non-finite input sample: {sample}")
        x = float(sample)
        for i in range(self.sos.shape[0]):
            b0, b1, b2, a0, a1, a2 = self.sos[i]
            if a0 != 1.0:
                b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
            y = b0 * x + self._z[i, 0]
            self._z[i, 0] = b1 * x - a1 * y + self._z[i, 1]
            self._z[i, 1] = b2 * x - a2 * y
            x = y
        return x

    def process(self, samples: Sequence[float] | np.ndarray) -> np.ndarray:
        """Process a 1-D sequence of samples while maintaining filter state."""
        arr = np.asarray(samples, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1-D array, got shape {arr.shape}")
        out = np.empty_like(arr)
        for idx, val in enumerate(arr):
            out[idx] = self.step(float(val))
        return out


@dataclass(frozen=True)
class NLMSStepResult:
    """Outputs of a single NLMS adaptive-filter update."""

    cleaned: float  # e[n] = d[n] - y[n]
    artifact_estimate: float  # y[n] = w^T x[n]
    norm_sq: float  # ||x[n]||^2


class NLMSFilter:
    """Normalised LMS adaptive motion-artifact canceller.

    Given primary signal `d[n]` (e.g. band-passed PPG) and correlated motion
    reference `x[n]` (e.g. dynamic accelerometer signal), estimates the motion
    component `y[n] = w^T x_vec[n]` and outputs `e[n] = d[n] - y[n]`.
    """

    def __init__(self, config: NLMSConfig | None = None) -> None:
        cfg = config or NLMSConfig()
        if cfg.num_taps < 1:
            raise ValueError("num_taps must be >= 1")
        if not (0.0 < cfg.step_size <= 2.0):
            raise ValueError("step_size (mu) must satisfy 0 < mu <= 2.0 for stability")
        if cfg.eps <= 0.0:
            raise ValueError("eps must be positive")
        if cfg.weight_clip <= 0.0:
            raise ValueError("weight_clip must be positive")

        self.config = cfg
        self.weights: np.ndarray = np.zeros(cfg.num_taps, dtype=np.float64)
        self._buf: np.ndarray = np.zeros(cfg.num_taps, dtype=np.float64)

    def reset(self) -> None:
        """Zero adaptive weights and reference delay line."""
        self.weights.fill(0.0)
        self._buf.fill(0.0)

    def step(self, primary: float, reference: float) -> NLMSStepResult:
        """Run one NLMS sample update."""
        if not (math.isfinite(primary) and math.isfinite(reference)):
            raise ValueError(f"Non-finite NLMS inputs: primary={primary}, ref={reference}")

        # Shift delay line: index 0 holds most recent reference sample
        if self.config.num_taps > 1:
            self._buf[1:] = self._buf[:-1]
        self._buf[0] = float(reference)

        y = float(np.dot(self.weights, self._buf))
        e = float(primary) - y
        norm_sq = float(np.dot(self._buf, self._buf))
        gain = (self.config.step_size * e) / (self.config.eps + norm_sq)
        self.weights += gain * self._buf
        np.clip(self.weights, -self.config.weight_clip, self.config.weight_clip, out=self.weights)

        return NLMSStepResult(cleaned=e, artifact_estimate=y, norm_sq=norm_sq)

    def process(
        self,
        primary: Sequence[float] | np.ndarray,
        reference: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Filter equal-length 1-D primary and reference signals."""
        d = np.asarray(primary, dtype=np.float64)
        x = np.asarray(reference, dtype=np.float64)
        if d.ndim != 1 or x.ndim != 1 or d.shape != x.shape:
            raise ValueError(
                f"primary and reference must be equal-length 1-D arrays, got {d.shape} vs {x.shape}"
            )
        cleaned = np.empty_like(d)
        est = np.empty_like(d)
        for i in range(d.shape[0]):
            res = self.step(float(d[i]), float(x[i]))
            cleaned[i] = res.cleaned
            est[i] = res.artifact_estimate
        return cleaned, est


def accel_magnitude_g(ax: float, ay: float, az: float) -> float:
    """Compute Euclidean acceleration magnitude in g."""
    return math.sqrt(ax * ax + ay * ay + az * az)


def accel_dynamic_g(ax: float, ay: float, az: float, gravity_g: float = 1.0) -> float:
    """Compute dynamic acceleration magnitude `| ||a|| - 1 g |`."""
    return abs(accel_magnitude_g(ax, ay, az) - gravity_g)


def filter_ppg_with_accel(
    ppg_raw: Sequence[float] | np.ndarray,
    accel_ref: Sequence[float] | np.ndarray,
    bp_config: BandpassConfig | None = None,
    nlms_config: NLMSConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convenience chain: band-pass PPG + band-pass motion ref -> NLMS canceller.

    Returns `(ppg_bandpassed, ppg_cleaned, artifact_estimate)`.
    `accel_ref` may be 1-D (already magnitude/axis) or 2-D shape `(N, 3)`.
    """
    ppg_arr = np.asarray(ppg_raw, dtype=np.float64)
    acc_arr = np.asarray(accel_ref, dtype=np.float64)
    if ppg_arr.ndim != 1:
        raise ValueError(f"ppg_raw must be 1-D, got {ppg_arr.shape}")
    if acc_arr.ndim == 2 and acc_arr.shape == (ppg_arr.shape[0], 3):
        ref_1d = np.linalg.norm(acc_arr, axis=1) - 1.0
    elif acc_arr.ndim == 1 and acc_arr.shape == ppg_arr.shape:
        ref_1d = acc_arr
    else:
        raise ValueError(
            f"accel_ref must be shape ({ppg_arr.shape[0]},) or ({ppg_arr.shape[0]}, 3), "
            f"got {acc_arr.shape}"
        )

    ppg_bp = BandpassFilter(bp_config).process(ppg_arr)
    ref_bp = BandpassFilter(bp_config).process(ref_1d)
    cleaned, artifact_est = NLMSFilter(nlms_config).process(ppg_bp, ref_bp)
    return ppg_bp, cleaned, artifact_est


@dataclass
class BaselineStats:
    """Snapshot produced by `BaselineCalibrator`."""

    elapsed_sec: float
    progress: float
    is_ready: bool
    accepted_samples: int
    rejected_samples: int
    hr_baseline_bpm: float | None
    hr_mean_bpm: float | None
    hr_std_bpm: float | None
    skin_temp_baseline_c: float | None = None
    gsr_baseline_us: float | None = None
    humidity_baseline_pct: float | None = None


class BaselineCalibrator:
    """60 s resting baseline calibrator with motion/range rejection.

    Computes a trimmed mean HR baseline (robust to occasional glitches) once
    `duration_sec` of elapsed time has passed AND at least `min_valid_samples`
    accepted samples were recorded. Optional skin temp, GSR, and humidity
    channels are supported for forward compatibility with hardware sensors even
    though the current dataset lacks GSR and humidity.
    """

    def __init__(self, config: BaselineConfig | None = None) -> None:
        cfg = config or BaselineConfig()
        if cfg.duration_sec <= 0.0:
            raise ValueError("duration_sec must be positive")
        if cfg.min_valid_samples < 1:
            raise ValueError("min_valid_samples must be >= 1")
        if not (0.0 <= cfg.trim_fraction < 0.5):
            raise ValueError("trim_fraction must satisfy 0.0 <= trim_fraction < 0.5")
        self.config = cfg
        self.reset()

    def reset(self) -> None:
        """Reset calibration window and accumulated buffers."""
        self.elapsed_sec: float = 0.0
        self.accepted_samples: int = 0
        self.rejected_samples: int = 0
        self._hr_samples: list[float] = []
        self._skin_temp_samples: list[float] = []
        self._gsr_samples: list[float] = []
        self._humidity_samples: list[float] = []
        self._cached_stats: BaselineStats | None = None

    @staticmethod
    def _trimmed_mean(values: list[float], trim_fraction: float) -> float | None:
        if not values:
            return None
        arr = np.sort(np.asarray(values, dtype=np.float64))
        k = int(math.floor(arr.size * trim_fraction))
        if k > 0 and arr.size - 2 * k >= 1:
            arr = arr[k:-k]
        return float(np.mean(arr))

    def update(
        self,
        hr_bpm: float,
        dt_sec: float,
        accel_dyn_g: float = 0.0,
        valid: bool = True,
        skin_temp_c: float | None = None,
        gsr_us: float | None = None,
        humidity_pct: float | None = None,
    ) -> BaselineStats:
        """Ingest one sample into the 60 s calibration window."""
        if dt_sec < 0.0 or not math.isfinite(dt_sec):
            raise ValueError(f"Invalid dt_sec: {dt_sec}")

        # Once finalized, return the frozen baseline snapshot until reset()
        if self._cached_stats is not None:
            return self._cached_stats

        self.elapsed_sec += float(dt_sec)
        sample_ok = (
            bool(valid)
            and math.isfinite(hr_bpm)
            and math.isfinite(accel_dyn_g)
            and self.config.hr_valid_min_bpm <= hr_bpm <= self.config.hr_valid_max_bpm
            and accel_dyn_g <= self.config.max_motion_g
        )
        if sample_ok:
            self.accepted_samples += 1
            self._hr_samples.append(float(hr_bpm))
            if skin_temp_c is not None and math.isfinite(skin_temp_c):
                self._skin_temp_samples.append(float(skin_temp_c))
            if gsr_us is not None and math.isfinite(gsr_us):
                self._gsr_samples.append(float(gsr_us))
            if humidity_pct is not None and math.isfinite(humidity_pct):
                self._humidity_samples.append(float(humidity_pct))
        else:
            self.rejected_samples += 1

        stats = self.snapshot()
        if stats.is_ready:
            self._cached_stats = stats
        return stats

    def snapshot(self) -> BaselineStats:
        """Return current calibration progress and baseline estimates."""
        if self._cached_stats is not None:
            return self._cached_stats
        ready = (
            self.elapsed_sec >= self.config.duration_sec
            and self.accepted_samples >= self.config.min_valid_samples
        )
        progress = min(1.0, self.elapsed_sec / self.config.duration_sec)
        hr_base = self._trimmed_mean(self._hr_samples, self.config.trim_fraction) if ready else None
        hr_mean = float(np.mean(self._hr_samples)) if self._hr_samples else None
        hr_std = float(np.std(self._hr_samples)) if len(self._hr_samples) >= 2 else (0.0 if self._hr_samples else None)
        return BaselineStats(
            elapsed_sec=self.elapsed_sec,
            progress=progress,
            is_ready=ready,
            accepted_samples=self.accepted_samples,
            rejected_samples=self.rejected_samples,
            hr_baseline_bpm=hr_base,
            hr_mean_bpm=hr_mean,
            hr_std_bpm=hr_std,
            skin_temp_baseline_c=self._trimmed_mean(self._skin_temp_samples, self.config.trim_fraction) if ready else None,
            gsr_baseline_us=self._trimmed_mean(self._gsr_samples, self.config.trim_fraction) if ready else None,
            humidity_baseline_pct=self._trimmed_mean(self._humidity_samples, self.config.trim_fraction) if ready else None,
        )

    def compute_hr_delta(self, hr_bpm: float) -> float:
        """Return `hr_bpm - hr_baseline_bpm` once calibration is ready."""
        stats = self.snapshot()
        if not stats.is_ready or stats.hr_baseline_bpm is None:
            raise RuntimeError("Baseline calibration is not ready yet")
        return float(hr_bpm) - stats.hr_baseline_bpm


@dataclass(frozen=True)
class FallStepResult:
    """Outputs of one `FallDetector.update()` call."""

    state: FallState
    fall_detected: bool
    accel_mag_g: float
    tilt_change_deg: float | None
    timer_sec: float


def _vector_angle_deg(v1: tuple[float, float, float], v2: tuple[float, float, float]) -> float:
    n1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2 + v1[2] ** 2)
    n2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2 + v2[2] ** 2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_a = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)
    cos_a = max(-1.0, min(1.0, cos_a))
    return math.degrees(math.acos(cos_a))


@dataclass
class FallDetector:
    """Three-phase IMU fall detector: free-fall -> impact -> immobility.

    PROVISIONAL engineering defaults pending verification against patent §5.7.
    Outputs `fall_detected=True` once confirmed; stays latched until `reset()`
    so the alert engine reliably latches the event across ticks.
    """

    config: FallDetectorConfig = field(default_factory=FallDetectorConfig)
    state: FallState = FallState.IDLE
    _free_fall_count: int = 0
    _wait_timer_sec: float = 0.0
    _post_impact_sec: float = 0.0
    _immobility_timer_sec: float = 0.0
    _pre_fall_gravity: tuple[float, float, float] | None = None
    _last_stable_gravity: tuple[float, float, float] = (0.0, 0.0, 1.0)
    _tilt_change_deg: float | None = None

    def reset(self) -> None:
        """Clear latched fall flag and return to `IDLE`."""
        self.state = FallState.IDLE
        self._free_fall_count = 0
        self._wait_timer_sec = 0.0
        self._post_impact_sec = 0.0
        self._immobility_timer_sec = 0.0
        self._pre_fall_gravity = None
        self._tilt_change_deg = None

    def update(
        self,
        ax: float,
        ay: float,
        az: float,
        dt_sec: float,
    ) -> FallStepResult:
        """Advance the fall detector by one 3-axis accelerometer sample (units: g)."""
        if dt_sec < 0.0 or not math.isfinite(dt_sec):
            raise ValueError(f"Invalid dt_sec: {dt_sec}")
        if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)):
            raise ValueError(f"Non-finite acceleration sample: ({ax}, {ay}, {az})")

        mag = accel_magnitude_g(ax, ay, az)
        dyn = abs(mag - 1.0)

        if self.state == FallState.FALL_CONFIRMED:
            return FallStepResult(
                state=self.state,
                fall_detected=True,
                accel_mag_g=mag,
                tilt_change_deg=self._tilt_change_deg,
                timer_sec=self._immobility_timer_sec,
            )

        if self.state == FallState.IDLE:
            # Keep a reference resting gravity vector while near 1 g
            if dyn <= self.config.immobility_dev_g:
                self._last_stable_gravity = (float(ax), float(ay), float(az))

            if mag < self.config.free_fall_g:
                self._free_fall_count += 1
                if self._free_fall_count >= self.config.free_fall_min_samples:
                    self._pre_fall_gravity = self._last_stable_gravity
                    self.state = FallState.FREE_FALL
                    self._wait_timer_sec = 0.0
            else:
                self._free_fall_count = 0

        elif self.state == FallState.FREE_FALL:
            self._wait_timer_sec += dt_sec
            if mag >= self.config.impact_g:
                self.state = FallState.IMPACT_WAIT_IMMOBILITY
                self._post_impact_sec = 0.0
                self._immobility_timer_sec = 0.0
                self._tilt_change_deg = None
            elif self._wait_timer_sec > self.config.impact_window_sec:
                # Free-fall without impact -> reset
                self.reset()

        elif self.state == FallState.IMPACT_WAIT_IMMOBILITY:
            self._post_impact_sec += dt_sec
            if dyn <= self.config.immobility_dev_g:
                self._immobility_timer_sec += dt_sec
                if self._pre_fall_gravity is not None:
                    self._tilt_change_deg = _vector_angle_deg(
                        self._pre_fall_gravity,
                        (float(ax), float(ay), float(az)),
                    )
                if self._immobility_timer_sec >= self.config.immobility_sec:
                    tilt_ok = (
                        not self.config.require_tilt_change
                        or (
                            self._tilt_change_deg is not None
                            and self._tilt_change_deg >= self.config.min_tilt_change_deg
                        )
                    )
                    if tilt_ok:
                        self.state = FallState.FALL_CONFIRMED
                    else:
                        self.reset()
            elif self._post_impact_sec <= self.config.impact_settle_sec:
                # Allow multi-sample impact spike / brief ground bounce before timing stillness
                self._immobility_timer_sec = 0.0
            else:
                # User moved actively after impact settle -> not immobile / recovered
                self.reset()

        timer = (
            self._immobility_timer_sec
            if self.state in (FallState.IMPACT_WAIT_IMMOBILITY, FallState.FALL_CONFIRMED)
            else self._wait_timer_sec
        )
        return FallStepResult(
            state=self.state,
            fall_detected=(self.state == FallState.FALL_CONFIRMED),
            accel_mag_g=mag,
            tilt_change_deg=self._tilt_change_deg,
            timer_sec=timer,
        )

    def process_sequence(
        self,
        samples_xyz: Iterable[tuple[float, float, float]],
        dt_sec: float,
    ) -> list[FallStepResult]:
        """Run the detector across an iterable of `(ax, ay, az)` samples in g."""
        return [self.update(ax, ay, az, dt_sec) for ax, ay, az in samples_xyz]


@dataclass(frozen=True)
class PpgHrConfig:
    """Configuration for lightweight real-time PPG beat detection (mirrors firmware)."""

    sample_rate_hz: float = 100.0
    min_bpm: float = 40.0
    max_bpm: float = 200.0
    env_decay: float = 0.992  # slow peak-envelope decay per sample
    thresh_ratio: float = 0.55  # rising threshold fraction of envelope
    min_peak_amp: float = 5.0  # noise floor gate (units match filtered PPG)
    rr_window: int = 5  # moving-average window of recent RR intervals
    timeout_sec: float = 3.0  # clear HR valid flag after no beats for this long


class PpgHeartRateEstimator:
    """Zero-heap adaptive-threshold peak detector for band-passed/NLMS-cleaned PPG.

    Mirrors `PpgHeartRateEstimatorPort` in `firmware/include/dsp_port.h` 1-to-1 so
    `MAX30101` produces live `heart_rate_bpm` on Core 1 without blocking delays.
    """

    def __init__(self, config: PpgHrConfig | None = None) -> None:
        cfg = config or PpgHrConfig()
        if cfg.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        if not (20.0 <= cfg.min_bpm < cfg.max_bpm <= 250.0):
            raise ValueError("Invalid BPM bounds")
        self.config = cfg
        self.min_rr_s = 60.0 / cfg.max_bpm
        self.max_rr_s = 60.0 / cfg.min_bpm
        self.reset()

    def reset(self) -> None:
        self._env = 0.0
        self._prev_x = 0.0
        self._was_above = False
        self._time_s = 0.0
        self._last_beat_s: float | None = None
        self._rr_buf: list[float] = []
        self.hr_bpm: float = 0.0
        self.hr_valid: bool = False
        self.beat_count: int = 0

    def step(self, filtered_ppg: float, dt_sec: float | None = None) -> tuple[float, bool]:
        """Advance by one filtered PPG sample; return `(hr_bpm, hr_valid)`."""
        dt = (1.0 / self.config.sample_rate_hz) if dt_sec is None else float(dt_sec)
        if not math.isfinite(filtered_ppg) or dt < 0.0:
            return self.hr_bpm, self.hr_valid

        self._time_s += dt
        x = float(filtered_ppg)
        pos = max(0.0, x)

        # Adaptive positive envelope tracking with slow exponential decay
        self._env = max(pos, self._env * self.config.env_decay)
        thresh = max(self.config.min_peak_amp, self.config.thresh_ratio * self._env)

        above = x >= thresh
        if above and not self._was_above:
            # Threshold rising crossing — check refractory period
            if self._last_beat_s is None:
                self._last_beat_s = self._time_s
            else:
                rr = self._time_s - self._last_beat_s
                if rr >= self.min_rr_s:
                    self._last_beat_s = self._time_s
                    if rr <= self.max_rr_s:
                        self._rr_buf.append(rr)
                        if len(self._rr_buf) > self.config.rr_window:
                            self._rr_buf.pop(0)
                        mean_rr = sum(self._rr_buf) / len(self._rr_buf)
                        self.hr_bpm = 60.0 / mean_rr
                        self.hr_valid = len(self._rr_buf) >= 2
                        self.beat_count += 1

        # Timeout clears stale HR when finger leaves MAX30101
        if self._last_beat_s is not None and (self._time_s - self._last_beat_s) > self.config.timeout_sec:
            self.hr_valid = False
            self.hr_bpm = 0.0
            self._rr_buf.clear()
            self._last_beat_s = None

        self._was_above = above
        self._prev_x = x
        return self.hr_bpm, self.hr_valid

