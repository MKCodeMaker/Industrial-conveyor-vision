"""Pure-logic individual bottle speed estimation module (Stage 6).

This module intentionally has ZERO OpenCV, YOLO, or ByteTrack imports.
It consumes typed `Track` records, source timestamps, and either an injected
`CalibrationAdapter` (such as `BeltCalibration`) or explicit world points.

Contact-Point Limitation
------------------------
For upright bottles, `Track.effective_contact_point()` defaults to bounding-box
`bottom_center`, which approximates the bottle's contact point on the belt plane
(`z = 0`). For lying, heavily tilted, or stacked bottles, `bottom_center` can
shift relative to the true belt contact patch and introduce perspective/parallax
bias under oblique camera viewpoints.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Protocol, runtime_checkable

from config import SpeedConfig
from models import (
    BeltSpeedEstimate,
    BeltState,
    Point2D,
    SpeedEstimate,
    SpeedStatus,
    SpeedUnits,
    Track,
    TrackStatus,
)


@runtime_checkable
class CalibrationAdapter(Protocol):
    """Structural interface satisfied by BeltCalibration without importing cv2."""

    @property
    def speed_units(self) -> SpeedUnits: ...

    @property
    def world_belt_direction(self) -> Point2D: ...

    @property
    def processed_size(self) -> tuple[int, int]: ...

    @property
    def is_approximate(self) -> bool: ...

    @property
    def mode(self) -> Any: ...

    def pixel_to_world(self, points: Point2D) -> Point2D: ...

    def is_inside_calibrated_region(self, pixel_point: Point2D, margin_cm: float = 0.0) -> bool: ...


def _normalize_dir(vec: Point2D) -> Point2D:
    dx, dy = float(vec[0]), float(vec[1])
    if not (math.isfinite(dx) and math.isfinite(dy)):
        raise ValueError(f"Non-finite belt direction: {vec!r}")
    norm = math.hypot(dx, dy)
    if norm <= 1e-9:
        raise ValueError("Belt direction vector must be non-zero.")
    return (dx / norm, dy / norm)


def _calibration_signature(
    calib: CalibrationAdapter | None, direction: Point2D
) -> tuple[Any, ...]:
    if calib is None:
        return ("none", direction)
    mode_val = getattr(calib.mode, "value", str(calib.mode))
    pts = tuple(
        (round(float(p[0]), 4), round(float(p[1]), 4))
        for p in (getattr(calib, "pixel_points", ()) or ())
    )
    h_raw = getattr(calib, "homography", None)
    if h_raw is not None:
        try:
            h_tuple: tuple[float, ...] | None = tuple(round(float(v), 8) for v in h_raw.ravel())
        except Exception:
            h_tuple = None
    else:
        h_tuple = None
    return (
        mode_val,
        calib.speed_units.value,
        tuple(calib.processed_size),
        tuple(round(v, 6) for v in calib.world_belt_direction),
        getattr(calib, "source_identity", ""),
        getattr(calib, "viewpoint_fingerprint", None),
        getattr(calib, "coordinate_convention", ""),
        pts,
        getattr(calib, "length_cm", None),
        getattr(calib, "width_cm", None),
        getattr(calib, "distance_cm", None),
        getattr(calib, "scale_cm_per_px", None),
        h_tuple,
    )


@dataclass
class _TrackSpeedState:
    identity_key: tuple[str, int]
    samples: deque[tuple[float, float]]  # (source_timestamp_sec, signed_along_belt_pos)
    last_observed_ts: float
    last_seen_ts: float
    ema_velocity: float | None = None
    is_stationary: bool = False
    stop_candidate_since: float | None = None
    consecutive_outliers: int = 0
    last_estimate: SpeedEstimate | None = None


class BottleSpeedEstimator:
    """Deterministic per-bottle along-belt speed estimator (no OpenCV dependency)."""

    def __init__(
        self,
        config: SpeedConfig,
        calibration: CalibrationAdapter | None = None,
        belt_direction: Point2D = (1.0, 0.0),
        max_tracks: int = 512,
    ) -> None:
        if max_tracks < 10:
            raise ValueError("max_tracks must be >= 10.")
        self.config = config
        self._max_tracks = int(max_tracks)
        self._calibration: CalibrationAdapter | None = calibration
        self._belt_direction: Point2D = (
            _normalize_dir(calibration.world_belt_direction)
            if calibration is not None
            else _normalize_dir(belt_direction)
        )
        self._units: SpeedUnits = (
            calibration.speed_units if calibration is not None else config.units
        )
        if calibration is None and self._units == SpeedUnits.CM_PER_S:
            # Allow explicit world_points in cm/s when caller supplies them,
            # while never silently treating raw pixel coords as cm.
            pass
        self._calib_sig = _calibration_signature(calibration, self._belt_direction)
        self._calibration_invalidated: bool = False

        self._tracks: OrderedDict[tuple[str, int], _TrackSpeedState] = OrderedDict()
        self._last_timestamp: float | None = None

    @property
    def units(self) -> SpeedUnits:
        return self._units

    @property
    def belt_direction(self) -> Point2D:
        return self._belt_direction

    @property
    def active_track_count(self) -> int:
        return len(self._tracks)

    def reset(self) -> None:
        """Clear all per-track speed histories (e.g., on stream discontinuity)."""
        self._tracks.clear()
        self._last_timestamp = None

    def set_calibration(
        self,
        calibration: CalibrationAdapter | None,
        belt_direction: Point2D | None = None,
    ) -> None:
        """Update active calibration; resets history if units, viewpoint, or geometry changed."""
        new_dir = (
            _normalize_dir(calibration.world_belt_direction)
            if calibration is not None
            else _normalize_dir(belt_direction if belt_direction is not None else self._belt_direction)
        )
        new_sig = _calibration_signature(calibration, new_dir)
        self._calibration = calibration
        self._belt_direction = new_dir
        self._units = calibration.speed_units if calibration is not None else self.config.units
        if new_sig != self._calib_sig:
            self._calib_sig = new_sig
            self.reset()
        self._calibration_invalidated = False

    def _max_plausible_speed(self) -> float:
        return (
            self.config.max_plausible_speed_cm_s
            if self._units == SpeedUnits.CM_PER_S
            else self.config.max_plausible_speed_px_s
        )

    def _stop_start_thresholds(self) -> tuple[float, float]:
        if self._units == SpeedUnits.CM_PER_S:
            return self.config.stop_threshold_cm_s, self.config.start_threshold_cm_s
        return self.config.stop_threshold_px_s, self.config.start_threshold_px_s

    def _project_along_belt(self, world_pt: Point2D) -> float:
        return world_pt[0] * self._belt_direction[0] + world_pt[1] * self._belt_direction[1]

    def _to_world_point(
        self,
        trk: Track,
        world_points: Mapping[Any, Point2D] | None,
    ) -> tuple[Point2D | None, str | None]:
        key = (trk.session_id, trk.track_id)
        if world_points is not None:
            if key in world_points:
                wpt = world_points[key]
            elif trk.track_id in world_points:
                wpt = world_points[trk.track_id]
            else:
                return None, "missing_world_point"
            if not (math.isfinite(wpt[0]) and math.isfinite(wpt[1])):
                return None, "non_finite_world_point"
            return (float(wpt[0]), float(wpt[1])), None

        contact_px = trk.effective_contact_point()
        if not (math.isfinite(contact_px[0]) and math.isfinite(contact_px[1])):
            return None, "non_finite_contact_point"

        if self._calibration is None:
            if self._units == SpeedUnits.CM_PER_S:
                return None, "cm_units_require_calibration_or_world_points"
            return (float(contact_px[0]), float(contact_px[1])), None

        mode_val = getattr(self._calibration.mode, "value", str(self._calibration.mode))
        if mode_val == "homography_4pt" and not self._calibration.is_inside_calibrated_region(contact_px):
            return None, "outside_calibrated_region"

        try:
            wpt = self._calibration.pixel_to_world(contact_px)
        except Exception:
            return None, "calibration_transform_error"

        if not (math.isfinite(wpt[0]) and math.isfinite(wpt[1])):
            return None, "non_finite_transformed_point"
        return (float(wpt[0]), float(wpt[1])), None

    def _window_regression_velocity(
        self, samples: deque[tuple[float, float]]
    ) -> tuple[float, float, int]:
        """Compute signed velocity via time-window OLS regression with jitter-residual score."""
        t_latest = samples[-1][0]
        cutoff = t_latest - self.config.window_seconds
        window = [(t, s) for (t, s) in samples if t >= cutoff]
        if len(window) < self.config.min_observed_samples:
            window = list(samples)[-self.config.min_observed_samples :]

        n = len(window)
        t0 = window[0][0]
        ts = [t - t0 for t, _ in window]
        ss = [s for _, s in window]
        t_mean = sum(ts) / n
        s_mean = sum(ss) / n

        var_t = sum((t - t_mean) ** 2 for t in ts)
        if var_t <= 1e-12:
            return 0.0, 0.0, n

        cov_ts = sum((t - t_mean) * (s - s_mean) for t, s in zip(ts, ss))
        slope = cov_ts / var_t
        intercept = s_mean - slope * t_mean

        # Compute residual RMS position spread for confidence scoring.
        sq_err = sum((s - (slope * t + intercept)) ** 2 for t, s in zip(ts, ss))
        rms_resid = math.sqrt(sq_err / n)
        return slope, rms_resid, n

    def _compute_confidence(
        self,
        sample_count: int,
        rms_resid: float,
        det_conf: float,
    ) -> float:
        sample_factor = min(1.0, sample_count / float(max(4, self.config.min_observed_samples + 2)))
        resid_scale = 2.0 if self._units == SpeedUnits.CM_PER_S else 6.0
        fit_factor = 1.0 / (1.0 + (rms_resid / resid_scale) ** 2)
        det_factor = max(0.0, min(1.0, float(det_conf)))
        conf = 0.45 * sample_factor + 0.40 * fit_factor + 0.15 * det_factor
        if self._calibration is not None and self._calibration.is_approximate:
            conf *= 0.85
        return max(0.0, min(1.0, conf))

    def _calibration_id(self) -> str:
        return f"{hash(self._calib_sig)}"

    def _compute_relative_speed(
        self,
        bottle_value: float | None,
        bottle_status: SpeedStatus,
        bottle_ts: float,
        belt_estimate: BeltSpeedEstimate | None,
        belt_axis: Point2D | None,
        belt_calibration_id: str | None = None,
    ) -> float | None:
        if bottle_value is None or bottle_status not in (SpeedStatus.VALID, SpeedStatus.STATIONARY):
            return None
        if belt_estimate is None:
            return None
        if belt_estimate.state not in (BeltState.MOVING, BeltState.SLOW, BeltState.STOPPED):
            return None
        if belt_estimate.value is None or not math.isfinite(belt_estimate.value):
            return None
        if belt_estimate.units != self._units:
            return None
        if not math.isfinite(belt_estimate.age_seconds) or belt_estimate.age_seconds < 0.0:
            return None
        if belt_estimate.age_seconds > self.config.stale_after_seconds:
            return None
        if self._calibration_invalidated:
            return None
        if belt_estimate.camera_motion_detected or belt_estimate.calibration_invalidated:
            return None
        if belt_estimate.timestamp is None or not math.isfinite(belt_estimate.timestamp):
            return None
        if abs(bottle_ts - belt_estimate.timestamp) > self.config.stale_after_seconds:
            return None

        # Require explicit verified axis alignment (never assume compatibility when missing).
        eff_axis = belt_axis if belt_axis is not None else belt_estimate.axis
        if eff_axis is None:
            return None
        try:
            b_axis = _normalize_dir(eff_axis)
        except ValueError:
            return None
        align = b_axis[0] * self._belt_direction[0] + b_axis[1] * self._belt_direction[1]
        if align < 0.99:
            return None

        # Require verified matching calibration identity.
        eff_belt_calib = belt_calibration_id if belt_calibration_id is not None else belt_estimate.calibration_id
        if eff_belt_calib is None or eff_belt_calib != self._calibration_id():
            return None

        return float(bottle_value - belt_estimate.value)

    def _make_unavailable(
        self,
        status: SpeedStatus,
        reason: str,
        age_seconds: float = 0.0,
        sample_count: int = 0,
    ) -> SpeedEstimate:
        return SpeedEstimate(
            value=None,
            units=self._units,
            status=status,
            confidence=0.0,
            age_seconds=max(0.0, age_seconds),
            sample_count=sample_count,
            reason=reason,
            relative_to_belt=None,
        )

    def _evict_expired(self, timestamp: float) -> None:
        expire_after = max(self.config.stale_after_seconds * 4.0, self.config.window_seconds * 4.0)
        stale_keys = [
            k
            for k, st in self._tracks.items()
            if (timestamp - st.last_seen_ts) > expire_after
        ]
        for k in stale_keys:
            self._tracks.pop(k, None)

        while len(self._tracks) > self._max_tracks:
            self._tracks.popitem(last=False)

    @property
    def calibration_id(self) -> str:
        return self._calibration_id()

    def update(
        self,
        tracks: list[Track],
        timestamp: float,
        belt_estimate: BeltSpeedEstimate | None = None,
        discontinuity: bool = False,
        world_points: Mapping[Any, Point2D] | None = None,
        belt_axis: Point2D | None = None,
        belt_calibration_id: str | None = None,
    ) -> dict[int, SpeedEstimate]:
        """Update per-bottle velocity estimates for the current frame."""
        if not math.isfinite(timestamp):
            return {
                trk.track_id: self._make_unavailable(SpeedStatus.UNKNOWN, "non_finite_timestamp")
                for trk in tracks
            }

        if belt_estimate is not None and belt_estimate.camera_motion_detected:
            self.reset()
        if belt_estimate is not None and belt_estimate.calibration_invalidated:
            mode_val = (
                getattr(self._calibration.mode, "value", str(self._calibration.mode))
                if self._calibration is not None
                else "uncalibrated"
            )
            if mode_val != "uncalibrated":
                self._calibration_invalidated = True
                self.reset()

        if discontinuity:
            self.reset()
        elif self._last_timestamp is not None and timestamp < self._last_timestamp:
            # Frame-level non-increasing timestamp: do not contaminate histories.
            return {
                trk.track_id: self._make_unavailable(SpeedStatus.UNKNOWN, "decreasing_timestamp")
                for trk in tracks
            }

        self._last_timestamp = timestamp
        self._evict_expired(timestamp)

        if self._calibration_invalidated:
            return {
                trk.track_id: self._make_unavailable(
                    SpeedStatus.UNKNOWN, "calibration_invalidated_camera_motion"
                )
                for trk in tracks
            }

        stop_thresh, start_thresh = self._stop_start_thresholds()
        max_plausible = self._max_plausible_speed()
        approx_suffix = (
            "_approx_2pt" if (self._calibration is not None and self._calibration.is_approximate) else ""
        )

        results: dict[int, SpeedEstimate] = {}

        for trk in tracks:
            key = (trk.session_id, trk.track_id)
            state = self._tracks.get(key)
            if state is not None:
                self._tracks.move_to_end(key)

            # Predicted / lost tracks never add observed samples and must clear stop dwell.
            if trk.status != TrackStatus.OBSERVED:
                if state is None:
                    results[trk.track_id] = self._make_unavailable(
                        SpeedStatus.UNKNOWN, f"unobserved_track_{trk.status.value}"
                    )
                    continue
                state.stop_candidate_since = None
                state.last_seen_ts = timestamp
                age = timestamp - state.last_observed_ts
                if not math.isfinite(age) or age < 0.0:
                    results[trk.track_id] = self._make_unavailable(
                        SpeedStatus.UNKNOWN, "invalid_measurement_age", sample_count=len(state.samples)
                    )
                    continue
                if age > self.config.stale_after_seconds:
                    est = self._make_unavailable(
                        SpeedStatus.STALE,
                        "stale_missing_observations",
                        age_seconds=age,
                        sample_count=len(state.samples),
                    )
                    state.last_estimate = est
                    results[trk.track_id] = est
                elif state.last_estimate is not None and state.last_estimate.status in (
                    SpeedStatus.VALID,
                    SpeedStatus.STATIONARY,
                ):
                    est = SpeedEstimate(
                        value=state.last_estimate.value,
                        units=self._units,
                        status=state.last_estimate.status,
                        confidence=state.last_estimate.confidence * 0.8,
                        age_seconds=age,
                        sample_count=len(state.samples),
                        reason=f"held_during_short_gap{approx_suffix}",
                        relative_to_belt=None,
                        is_held=True,
                    )
                    results[trk.track_id] = est
                else:
                    results[trk.track_id] = self._make_unavailable(
                        SpeedStatus.UNKNOWN,
                        "insufficient_observed_samples",
                        age_seconds=age,
                        sample_count=len(state.samples),
                    )
                continue

            # Resolve world position for observed track.
            wpt, err_reason = self._to_world_point(trk, world_points)
            if wpt is None:
                if state is not None:
                    state.last_seen_ts = timestamp
                    state.stop_candidate_since = None
                age_val = (timestamp - state.last_observed_ts) if state else 0.0
                if not math.isfinite(age_val) or age_val < 0.0:
                    age_val = 0.0
                results[trk.track_id] = self._make_unavailable(
                    SpeedStatus.UNKNOWN,
                    err_reason or "unavailable_world_point",
                    age_seconds=age_val,
                    sample_count=len(state.samples) if state else 0,
                )
                continue

            proj_pos = self._project_along_belt(wpt)

            if state is None:
                state = _TrackSpeedState(
                    identity_key=key,
                    samples=deque([(timestamp, proj_pos)], maxlen=self.config.max_history_per_track),
                    last_observed_ts=timestamp,
                    last_seen_ts=timestamp,
                )
                self._tracks[key] = state
                est = self._make_unavailable(
                    SpeedStatus.UNKNOWN, "insufficient_samples", sample_count=1
                )
                state.last_estimate = est
                results[trk.track_id] = est
                continue

            state.last_seen_ts = timestamp
            dt = timestamp - state.last_observed_ts

            # Reject duplicate / non-increasing per-track timestamps.
            if dt <= 1e-6:
                est = (
                    state.last_estimate
                    if state.last_estimate is not None
                    else self._make_unavailable(
                        SpeedStatus.UNKNOWN,
                        "duplicate_timestamp",
                        sample_count=len(state.samples),
                    )
                )
                results[trk.track_id] = est
                continue

            # Long observation gap -> reset speed history so stale and fresh segments don't mix.
            if dt > self.config.stale_after_seconds:
                state.samples.clear()
                state.samples.append((timestamp, proj_pos))
                state.last_observed_ts = timestamp
                state.ema_velocity = None
                state.is_stationary = False
                state.stop_candidate_since = None
                state.consecutive_outliers = 0
                est = self._make_unavailable(
                    SpeedStatus.UNKNOWN, "reset_after_long_gap", sample_count=1
                )
                state.last_estimate = est
                results[trk.track_id] = est
                continue

            # Step-level implausible displacement outlier check (before mutating history).
            prev_t, prev_pos = state.samples[-1]
            step_dt = timestamp - prev_t
            step_vel = (proj_pos - prev_pos) / step_dt
            if abs(step_vel) > max_plausible:
                state.consecutive_outliers += 1
                if state.consecutive_outliers >= 3:
                    # Persistent jump (e.g. re-acquired target elsewhere): reset cleanly.
                    state.samples.clear()
                    state.samples.append((timestamp, proj_pos))
                    state.last_observed_ts = timestamp
                    state.ema_velocity = None
                    state.is_stationary = False
                    state.stop_candidate_since = None
                    state.consecutive_outliers = 0
                    est = self._make_unavailable(
                        SpeedStatus.UNKNOWN, "reset_after_persistent_jump", sample_count=1
                    )
                else:
                    # Isolated outlier: keep prior clean history uncontaminated, pause dwell.
                    state.stop_candidate_since = None
                    est = self._make_unavailable(
                        SpeedStatus.UNKNOWN,
                        "outlier_displacement_rejected",
                        age_seconds=dt,
                        sample_count=len(state.samples),
                    )
                results[trk.track_id] = est
                continue

            state.consecutive_outliers = 0
            state.samples.append((timestamp, proj_pos))
            state.last_observed_ts = timestamp

            if len(state.samples) < self.config.min_observed_samples:
                est = self._make_unavailable(
                    SpeedStatus.UNKNOWN,
                    "insufficient_samples",
                    sample_count=len(state.samples),
                )
                state.last_estimate = est
                results[trk.track_id] = est
                continue

            v_raw, rms_resid, win_count = self._window_regression_velocity(state.samples)

            # Stationary hysteresis & dwell confirmation.
            if not state.is_stationary:
                if abs(v_raw) <= stop_thresh:
                    if state.stop_candidate_since is None:
                        state.stop_candidate_since = timestamp
                    if (timestamp - state.stop_candidate_since) >= self.config.stop_dwell_seconds:
                        state.is_stationary = True
                        state.ema_velocity = 0.0
                else:
                    state.stop_candidate_since = None
            else:
                # Require reliable motion above start_thresh to exit STATIONARY.
                if abs(v_raw) >= start_thresh and abs(step_vel) >= start_thresh * 0.5:
                    state.is_stationary = False
                    state.stop_candidate_since = None
                    state.ema_velocity = v_raw

            if state.is_stationary:
                val = 0.0
                status = SpeedStatus.STATIONARY
                reason = f"stationary_dwell_confirmed{approx_suffix}"
            else:
                if state.ema_velocity is None:
                    state.ema_velocity = v_raw
                else:
                    alpha = self.config.ema_alpha
                    state.ema_velocity = alpha * v_raw + (1.0 - alpha) * state.ema_velocity
                val = float(state.ema_velocity)
                status = SpeedStatus.VALID
                reason = f"ok{approx_suffix}"

            conf = self._compute_confidence(win_count, rms_resid, trk.confidence)
            rel = self._compute_relative_speed(
                val, status, timestamp, belt_estimate, belt_axis, belt_calibration_id
            )

            est = SpeedEstimate(
                value=val,
                units=self._units,
                status=status,
                confidence=conf,
                age_seconds=0.0,
                sample_count=len(state.samples),
                reason=reason,
                relative_to_belt=rel,
            )
            state.last_estimate = est
            results[trk.track_id] = est

        return results

    def get_estimate(
        self,
        track_id: int,
        session_id: str = "session-0",
        timestamp: float | None = None,
    ) -> SpeedEstimate:
        """Query the latest estimate for a track, reporting STALE if too old."""
        state = self._tracks.get((session_id, track_id))
        if state is None:
            return self._make_unavailable(SpeedStatus.UNKNOWN, "unknown_track")
        if timestamp is not None:
            if not math.isfinite(timestamp):
                return self._make_unavailable(SpeedStatus.UNKNOWN, "non_finite_timestamp")
            age = timestamp - state.last_observed_ts
            if not math.isfinite(age) or age < 0.0:
                return self._make_unavailable(
                    SpeedStatus.UNKNOWN, "invalid_negative_age", sample_count=len(state.samples)
                )
            if age > self.config.stale_after_seconds:
                return self._make_unavailable(
                    SpeedStatus.STALE,
                    "stale_observation_age",
                    age_seconds=age,
                    sample_count=len(state.samples),
                )
        return (
            state.last_estimate
            if state.last_estimate is not None
            else self._make_unavailable(SpeedStatus.UNKNOWN, "insufficient_samples")
        )
