"""Stage 6 unit and integration tests for pure-logic BottleSpeedEstimator."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from calibration import BeltCalibration
from config import SpeedConfig
from models import (
    BeltSpeedEstimate,
    BeltState,
    BoundingBox,
    SpeedStatus,
    SpeedUnits,
    Track,
    TrackStatus,
)
from speed import BottleSpeedEstimator

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _trk(
    tid: int,
    cx: float,
    bottom_y: float = 234.0,
    w: float = 30.0,
    h: float = 90.0,
    status: TrackStatus = TrackStatus.OBSERVED,
    session_id: str = "session-0",
    conf: float = 0.85,
) -> Track:
    return Track(
        track_id=tid,
        bbox=BoundingBox(cx - w * 0.5, bottom_y - h, cx + w * 0.5, bottom_y),
        confidence=conf,
        class_id=39,
        class_name="bottle",
        status=status,
        session_id=session_id,
    )


def test_speed_module_has_zero_cv2_or_yolo_imports() -> None:
    code = (
        "import sys, speed; "
        "assert 'cv2' not in sys.modules; "
        "assert 'ultralytics' not in sys.modules; "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_constant_pixel_velocity_and_irregular_timestamps() -> None:
    cfg = SpeedConfig(units=SpeedUnits.PX_PER_S, min_observed_samples=4, ema_alpha=0.5)
    est = BottleSpeedEstimator(cfg, belt_direction=(1.0, 0.0))

    # Irregular intervals moving strictly at 120.0 px/s.
    times = [0.0, 0.03, 0.11, 0.14, 0.22, 0.27, 0.35]
    out = {}
    for idx, t in enumerate(times):
        out = est.update([_trk(1, cx=100.0 + 120.0 * t)], timestamp=t)
        if idx < 3:
            assert out[1].status == SpeedStatus.UNKNOWN
            assert out[1].value is None

    assert out[1].status == SpeedStatus.VALID
    assert out[1].units == SpeedUnits.PX_PER_S
    assert out[1].value == pytest.approx(120.0, abs=1e-3)
    assert out[1].confidence > 0.7


def test_calibrated_perspective_velocity_at_near_and_far_locations() -> None:
    # 120 x 60 cm perspective trapezoid on 640 x 360 image.
    world_corners = np.array([[0.0, 0.0], [120.0, 0.0], [120.0, 60.0], [0.0, 60.0]], dtype=np.float32)
    pixel_corners = np.array([[180.0, 130.0], [460.0, 130.0], [550.0, 300.0], [90.0, 300.0]], dtype=np.float32)
    w2p = cv2.getPerspectiveTransform(world_corners, pixel_corners)

    calib = BeltCalibration.from_four_points(
        [(float(x), float(y)) for x, y in pixel_corners],
        length_cm=120.0,
        width_cm=60.0,
        processed_size=(640, 360),
        source_identity="synthetic-perspective",
    )
    cfg = SpeedConfig(units=SpeedUnits.CM_PER_S, min_observed_samples=4, ema_alpha=0.6)
    est = BottleSpeedEstimator(cfg, calibration=calib)

    # Bottle 1 runs at y_world = 12 cm (far edge); Bottle 2 runs at y_world = 48 cm (near edge).
    # Both move at exactly 30.0 cm/s along world +X despite very different pixel speeds!
    last_out = {}
    for i in range(10):
        t = i * 0.05
        x_cm = 15.0 + 30.0 * t
        pts_w = np.array([[[x_cm, 12.0], [x_cm, 48.0]]], dtype=np.float32)
        pts_px = cv2.perspectiveTransform(pts_w, w2p).reshape(2, 2)
        t1 = _trk(1, cx=float(pts_px[0, 0]), bottom_y=float(pts_px[0, 1]))
        t2 = _trk(2, cx=float(pts_px[1, 0]), bottom_y=float(pts_px[1, 1]))
        last_out = est.update([t1, t2], timestamp=t)

    assert last_out[1].status == SpeedStatus.VALID
    assert last_out[2].status == SpeedStatus.VALID
    assert last_out[1].units == SpeedUnits.CM_PER_S
    assert last_out[1].value == pytest.approx(30.0, abs=0.2)
    assert last_out[2].value == pytest.approx(30.0, abs=0.2)


def test_non_horizontal_direction_and_two_point_approximate_scale() -> None:
    cfg = SpeedConfig(units=SpeedUnits.PX_PER_S, min_observed_samples=4, ema_alpha=0.5)
    est = BottleSpeedEstimator(cfg, belt_direction=(3.0, 4.0))  # unit (0.6, 0.8)

    # Moves 100 px/s along (0.6, 0.8): vx = 60, vy = 80.
    out = {}
    for i in range(8):
        t = i * 0.04
        out = est.update([_trk(1, cx=100.0 + 60.0 * t, bottom_y=100.0 + 80.0 * t)], timestamp=t)
    assert out[1].status == SpeedStatus.VALID
    assert out[1].value == pytest.approx(100.0, abs=1e-2)

    # 2-point approximate scale (400 px = 100 cm -> 0.25 cm/px).
    approx = BeltCalibration.from_two_points((100.0, 200.0), (500.0, 200.0), 100.0, (640, 360))
    est2 = BottleSpeedEstimator(SpeedConfig(units=SpeedUnits.CM_PER_S), calibration=approx)
    for i in range(8):
        t = i * 0.05
        out2 = est2.update([_trk(2, cx=150.0 + 80.0 * t, bottom_y=200.0)], timestamp=t)
    assert out2[2].status == SpeedStatus.VALID
    assert out2[2].units == SpeedUnits.CM_PER_S
    assert out2[2].value == pytest.approx(20.0, abs=0.2)  # 80 px/s * 0.25 cm/px = 20 cm/s
    assert "approx_2pt" in out2[2].reason


def test_out_of_calibrated_region_and_missing_calib_guard() -> None:
    pixel_corners = [(180.0, 130.0), (460.0, 130.0), (550.0, 300.0), (90.0, 300.0)]
    calib = BeltCalibration.from_four_points(pixel_corners, 120.0, 60.0, (640, 360))
    est = BottleSpeedEstimator(SpeedConfig(units=SpeedUnits.CM_PER_S), calibration=calib)

    # Track moving OUTSIDE calibrated rectangle (y=40 is above far edge y=130) must return UNKNOWN.
    for i in range(6):
        out = est.update([_trk(1, cx=200.0 + i * 10.0, bottom_y=40.0)], timestamp=i * 0.04)
        assert out[1].status == SpeedStatus.UNKNOWN
        assert out[1].value is None
        assert out[1].reason == "outside_calibrated_region"

    # Uncalibrated estimator configured with CM_PER_S without world_points must not fabricate cm/s.
    est_no_cal = BottleSpeedEstimator(SpeedConfig(units=SpeedUnits.CM_PER_S), calibration=None)
    out_nc = est_no_cal.update([_trk(1, cx=200.0)], timestamp=0.0)
    assert out_nc[1].status == SpeedStatus.UNKNOWN
    assert out_nc[1].value is None


def test_duplicate_decreasing_and_non_finite_timestamps() -> None:
    est = BottleSpeedEstimator(SpeedConfig(min_observed_samples=4))
    for i in range(5):
        est.update([_trk(1, cx=100.0 + i * 5.0)], timestamp=i * 0.04)

    # Duplicate timestamp does not crash or corrupt.
    dup = est.update([_trk(1, cx=125.0)], timestamp=0.16)
    assert dup[1].status == SpeedStatus.VALID

    # Decreasing frame timestamp rejected cleanly.
    dec = est.update([_trk(1, cx=130.0)], timestamp=0.12)
    assert dec[1].status == SpeedStatus.UNKNOWN
    assert dec[1].reason == "decreasing_timestamp"

    # Non-finite timestamp rejected cleanly.
    bad_t = est.update([_trk(1, cx=135.0)], timestamp=math.nan)
    assert bad_t[1].status == SpeedStatus.UNKNOWN
    assert bad_t[1].reason == "non_finite_timestamp"

    # Non-finite coordinate rejected cleanly.
    bad_pt = est.update(
        [_trk(1, cx=135.0)], timestamp=0.24, world_points={1: (math.inf, 10.0)}
    )
    assert bad_pt[1].status == SpeedStatus.UNKNOWN


def test_stationary_jitter_slowdown_stop_restart_and_reverse() -> None:
    cfg = SpeedConfig(
        units=SpeedUnits.PX_PER_S,
        min_observed_samples=4,
        window_seconds=0.4,
        ema_alpha=0.45,
        stop_threshold_px_s=6.0,
        start_threshold_px_s=12.0,
        stop_dwell_seconds=0.35,
    )
    est = BottleSpeedEstimator(cfg)
    t = 0.0

    # 1. Normal forward motion (~100 px/s).
    for i in range(10):
        out = est.update([_trk(1, cx=100.0 + i * 4.0)], timestamp=t)
        t += 0.04
    assert out[1].status == SpeedStatus.VALID
    assert out[1].value is not None and out[1].value > 80.0

    # 2. Gradual slowdown.
    pos = 136.0
    for step in [3.0, 2.5, 2.0, 1.5, 1.0, 0.5]:
        pos += step
        out = est.update([_trk(1, cx=pos)], timestamp=t)
        t += 0.04
    assert out[1].value is not None and out[1].value < 80.0

    # 3. Complete stop with +/-1.5 px bounding-box jitter -> confirms STATIONARY (0.0) after dwell.
    saw_stationary = False
    for j in range(25):
        jitter = 1.5 if j % 2 == 0 else -1.5
        out = est.update([_trk(1, cx=pos + jitter)], timestamp=t)
        t += 0.04
        if out[1].status == SpeedStatus.STATIONARY:
            saw_stationary = True
            assert out[1].value == 0.0
    assert saw_stationary is True

    # 4. Restart forward motion (~100 px/s) -> exits STATIONARY cleanly.
    saw_restart = False
    for k in range(12):
        pos += 4.0
        out = est.update([_trk(1, cx=pos)], timestamp=t)
        t += 0.04
        if out[1].status == SpeedStatus.VALID and out[1].value is not None and out[1].value > 20.0:
            saw_restart = True
    assert saw_restart is True

    # 5. Reverse movement produces negative signed velocity.
    for k in range(15):
        pos -= 4.0
        out = est.update([_trk(1, cx=pos)], timestamp=t)
        t += 0.04
    assert out[1].status == SpeedStatus.VALID
    assert out[1].value is not None and out[1].value < -50.0


def test_outlier_rejection_recovery_missing_predicted_and_long_gap() -> None:
    cfg = SpeedConfig(
        units=SpeedUnits.PX_PER_S,
        min_observed_samples=4,
        max_plausible_speed_px_s=500.0,
        stale_after_seconds=0.3,
    )
    est = BottleSpeedEstimator(cfg)

    # Establish steady 100 px/s.
    for i in range(6):
        est.update([_trk(1, cx=100.0 + i * 4.0)], timestamp=i * 0.04)

    # Single-frame implausible jump (+200 px in 0.04s = 5000 px/s > 500) rejected without tainting history.
    out_bad = est.update([_trk(1, cx=320.0)], timestamp=0.24)
    assert out_bad[1].status == SpeedStatus.UNKNOWN
    assert out_bad[1].reason == "outlier_displacement_rejected"

    # Next valid frame recovers smoothly around 100 px/s!
    out_rec = est.update([_trk(1, cx=128.0)], timestamp=0.28)
    assert out_rec[1].status == SpeedStatus.VALID
    assert out_rec[1].value == pytest.approx(100.0, abs=5.0)

    # Predicted/lost observations never become STATIONARY (0.0), set is_held=True,
    # and become STALE past stale_after_seconds.
    out_pred1 = est.update([_trk(1, cx=132.0, status=TrackStatus.PREDICTED)], timestamp=0.32)
    assert out_pred1[1].status != SpeedStatus.STATIONARY
    assert out_pred1[1].is_held is True
    assert out_pred1[1].relative_to_belt is None
    out_stale = est.update([_trk(1, cx=150.0, status=TrackStatus.LOST)], timestamp=0.70)
    assert out_stale[1].status == SpeedStatus.STALE
    assert out_stale[1].value is None
    assert est.get_estimate(1, timestamp=0.70).status == SpeedStatus.STALE
    assert est.get_estimate(1, timestamp=0.05).reason == "invalid_negative_age"

    # Returning observed after long gap (> stale_after_seconds) resets history cleanly to UNKNOWN.
    out_ret = est.update([_trk(1, cx=200.0, status=TrackStatus.OBSERVED)], timestamp=0.90)
    assert out_ret[1].status == SpeedStatus.UNKNOWN
    assert out_ret[1].sample_count == 1


def test_session_id_reuse_calibration_switch_and_relative_speed() -> None:
    cfg = SpeedConfig(units=SpeedUnits.PX_PER_S, min_observed_samples=4, stale_after_seconds=0.5)
    est = BottleSpeedEstimator(cfg)

    for i in range(6):
        est.update([_trk(1, cx=100.0 + i * 4.0, session_id="session-0")], timestamp=i * 0.04)

    # New session reusing track_id=1 must NOT inherit session-0 history.
    out_s1 = est.update([_trk(1, cx=400.0, session_id="session-1")], timestamp=0.30)
    assert out_s1[1].status == SpeedStatus.UNKNOWN
    assert out_s1[1].sample_count == 1

    # Valid matching BeltSpeedEstimate with explicit axis & calibration_id produces exact relative_to_belt.
    for i in range(1, 6):
        belt_ok = BeltSpeedEstimate(
            value=60.0,
            units=SpeedUnits.PX_PER_S,
            state=BeltState.MOVING,
            confidence=0.9,
            age_seconds=0.05,
            axis=(1.0, 0.0),
            calibration_id=est.calibration_id,
            timestamp=0.30 + i * 0.04,
        )
        out = est.update(
            [_trk(1, cx=400.0 + i * 4.0, session_id="session-1")],
            timestamp=0.30 + i * 0.04,
            belt_estimate=belt_ok,
        )
    assert out[1].status == SpeedStatus.VALID
    assert out[1].is_held is False
    assert out[1].value == pytest.approx(100.0, abs=1.0)
    assert out[1].relative_to_belt == pytest.approx(40.0, abs=1.0)

    # Missing belt_axis, mismatched units, UNKNOWN belt state, stale/negative/NaN age,
    # mismatched calibration_id, stale belt timestamp, or misaligned axis -> relative_to_belt is None.
    for bad_belt, axis in [
        (BeltSpeedEstimate(60.0, SpeedUnits.PX_PER_S, BeltState.MOVING, 0.9, 0.05), None),
        (
            BeltSpeedEstimate(
                60.0,
                SpeedUnits.PX_PER_S,
                BeltState.MOVING,
                0.9,
                0.05,
                axis=(1.0, 0.0),
                calibration_id=est.calibration_id,
                timestamp=None,
            ),
            None,
        ),
        (
            BeltSpeedEstimate(
                60.0,
                SpeedUnits.PX_PER_S,
                BeltState.MOVING,
                0.9,
                0.05,
                axis=(1.0, 0.0),
                calibration_id=None,
                timestamp=0.54,
            ),
            None,
        ),
        (BeltSpeedEstimate(60.0, SpeedUnits.CM_PER_S, BeltState.MOVING, 0.9, 0.05, axis=(1.0, 0.0)), None),
        (BeltSpeedEstimate(None, SpeedUnits.PX_PER_S, BeltState.UNKNOWN, 0.0, 0.05, axis=(1.0, 0.0)), None),
        (BeltSpeedEstimate(60.0, SpeedUnits.PX_PER_S, BeltState.MOVING, 0.9, 1.5, axis=(1.0, 0.0)), None),
        (BeltSpeedEstimate(60.0, SpeedUnits.PX_PER_S, BeltState.MOVING, 0.9, -0.1, axis=(1.0, 0.0)), None),
        (BeltSpeedEstimate(60.0, SpeedUnits.PX_PER_S, BeltState.MOVING, 0.9, math.nan, axis=(1.0, 0.0)), None),
        (BeltSpeedEstimate(60.0, SpeedUnits.PX_PER_S, BeltState.MOVING, 0.9, 0.05, axis=(1.0, 0.0), calibration_id="other"), None),
        (BeltSpeedEstimate(60.0, SpeedUnits.PX_PER_S, BeltState.MOVING, 0.9, 0.05, axis=(1.0, 0.0), timestamp=0.01), None),
        (BeltSpeedEstimate(60.0, SpeedUnits.PX_PER_S, BeltState.MOVING, 0.9, 0.05), (0.0, 1.0)),
    ]:
        out_bad_rel = est.update(
            [_trk(1, cx=424.0, session_id="session-1")],
            timestamp=0.54,
            belt_estimate=bad_belt,
            belt_axis=axis,
        )
        assert out_bad_rel[1].relative_to_belt is None

    # Changing homography/dimensions at SAME resolution/source/mode must still reset history.
    pts1 = [(180.0, 130.0), (460.0, 130.0), (550.0, 300.0), (90.0, 300.0)]
    cal1 = BeltCalibration.from_four_points(pts1, 120.0, 60.0, (640, 360), source_identity="camA")
    cal2 = BeltCalibration.from_four_points(pts1, 240.0, 60.0, (640, 360), source_identity="camA")
    est_cal = BottleSpeedEstimator(SpeedConfig(units=SpeedUnits.CM_PER_S), calibration=cal1)
    for i in range(5):
        est_cal.update([_trk(1, cx=250.0 + i * 5.0, bottom_y=215.0)], timestamp=i * 0.05)
    assert est_cal.active_track_count == 1
    est_cal.set_calibration(cal2)
    assert est_cal.active_track_count == 0


def test_unobserved_frames_pause_stationary_dwell_timer() -> None:
    cfg = SpeedConfig(
        units=SpeedUnits.PX_PER_S,
        min_observed_samples=4,
        stop_threshold_px_s=6.0,
        stop_dwell_seconds=0.35,
        stale_after_seconds=0.5,
    )
    est = BottleSpeedEstimator(cfg)
    # 4 stationary observations (t=0.00..0.12) start dwell at t=0.12.
    for i in range(4):
        est.update([_trk(1, cx=200.0)], timestamp=i * 0.04)

    # Gap of predicted frames up to t=0.52 (0.40s elapsed > 0.35s dwell, but unobserved!).
    for t in (0.16, 0.30, 0.50):
        out_p = est.update([_trk(1, cx=200.0, status=TrackStatus.PREDICTED)], timestamp=t)
        assert out_p[1].status != SpeedStatus.STATIONARY

    # Single observed frame at t=0.52 (dt=0.40 <= 0.50) must restart dwell from 0.52, NOT confirm immediately.
    out_obs = est.update([_trk(1, cx=200.0, status=TrackStatus.OBSERVED)], timestamp=0.52)
    assert out_obs[1].status == SpeedStatus.VALID
    assert out_obs[1].status != SpeedStatus.STATIONARY

    # Switching calibration resets active history cleanly.
    approx = BeltCalibration.from_two_points((0.0, 200.0), (200.0, 200.0), 100.0, (640, 360))
    est.set_calibration(approx)
    assert est.units == SpeedUnits.CM_PER_S
    assert est.active_track_count == 0


def test_long_running_memory_stability() -> None:
    cfg = SpeedConfig(units=SpeedUnits.PX_PER_S, min_observed_samples=4, stale_after_seconds=0.3)
    est = BottleSpeedEstimator(cfg, max_tracks=64)

    t = 0.0
    for tid in range(1, 2001):
        for step in range(5):
            est.update([_trk(tid, cx=100.0 + step * 5.0)], timestamp=t)
            t += 0.04
        t += 0.2

    assert est.active_track_count <= 64
