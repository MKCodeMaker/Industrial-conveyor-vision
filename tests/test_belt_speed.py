"""Stage 7 unit and integration tests for BeltSpeedEstimator and Stage 6 relative speed."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from belt_speed import BeltSpeedEstimator
from calibration import BeltCalibration
from config import BeltSpeedConfig, SpeedConfig
from models import (
    BeltState,
    BoundingBox,
    DiscontinuityReason,
    FramePacket,
    ProcessedGeometry,
    SpeedStatus,
    SpeedUnits,
    TimestampQuality,
    Track,
    TrackStatus,
)
from speed import BottleSpeedEstimator


def _make_geometry(
    roi: tuple[tuple[float, float], ...] = ((60.0, 200.0), (580.0, 200.0), (580.0, 280.0), (60.0, 280.0)),
    fwd: tuple[float, float] = (1.0, 0.0),
) -> ProcessedGeometry:
    return ProcessedGeometry(
        width=640,
        height=360,
        belt_polygon=((30.0, 80.0), (610.0, 80.0), (610.0, 290.0), (30.0, 290.0)),
        belt_surface_roi=roi,
        line_start=(320.0, 80.0),
        line_end=(320.0, 280.0),
        forward_direction=fwd,
        dead_zone_px=15.0,
        min_box_area_px=90.0,
    )


def _make_textured_belt_tile(w: int = 1280, h: int = 80, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(55, 165, size=(h, w), dtype=np.uint8)
    # Add crisp high-contrast corner/tread features every 24 px.
    for x in range(12, w, 24):
        cv2.line(base, (x, 4), (x + 10, h - 4), 225, 2)
        cv2.circle(base, (x + 6, h // 2), 3, 30, -1)
    return base


def _render_synthetic_frame(
    tile: np.ndarray,
    belt_offset_px: float,
    bottle_boxes: list[BoundingBox] | None = None,
    bottle_brightness: int = 230,
    textured_rails: bool = True,
    textureless_belt: bool = False,
) -> np.ndarray:
    frame = np.full((360, 640), 50, dtype=np.uint8)
    if textured_rails:
        # High-contrast stationary patterns right above (y=170..198) and below (y=282..315) the belt ROI.
        for rx in range(20, 620, 18):
            cv2.rectangle(frame, (rx, 175), (rx + 8, 196), 210, -1)
            cv2.rectangle(frame, (rx, 284), (rx + 8, 308), 210, -1)

    if textureless_belt:
        frame[200:280, 60:580] = 95
    else:
        tw = tile.shape[1]
        shift = int(round(belt_offset_px)) % tw
        # Subpixel bilinear shift for fractional velocities.
        xs = (np.arange(640, dtype=np.float32) - belt_offset_px) % tw
        map_x = np.tile(xs, (80, 1))
        map_y = np.tile(np.arange(80, dtype=np.float32)[:, None], (1, 640))
        belt_band = cv2.remap(tile, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        frame[200:280, :] = belt_band

    if bottle_boxes:
        for b in bottle_boxes:
            x1, y1, x2, y2 = (int(round(v)) for v in b.as_tuple())
            cv2.rectangle(frame, (max(0, x1), max(0, y1)), (min(639, x2), min(359, y2)), bottle_brightness, -1)
            cv2.rectangle(frame, (max(0, x1), max(0, y1)), (min(639, x2), min(359, y2)), 20, 2)
    return frame


def _pkt(
    gray: np.ndarray,
    ts: float,
    idx: int,
    disc: bool = False,
    reason: DiscontinuityReason = DiscontinuityReason.NONE,
    lighting_jump: bool = False,
) -> FramePacket:
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return FramePacket(
        frame=bgr,
        raw_gray=gray,
        timestamp=ts,
        source_index=idx,
        timestamp_quality=TimestampQuality.SOURCE_PTS,
        discontinuity=disc,
        discontinuity_reason=reason,
        lighting_jump=lighting_jump,
    )


def _trk(tid: int, cx: float, bottom_y: float = 250.0, w: float = 40.0, h: float = 110.0) -> Track:
    return Track(
        track_id=tid,
        bbox=BoundingBox(cx - w * 0.5, bottom_y - h, cx + w * 0.5, bottom_y),
        confidence=0.9,
        class_id=39,
        class_name="bottle",
        status=TrackStatus.OBSERVED,
    )


def test_constant_positive_reverse_and_irregular_timestamps_with_stationary_rails() -> None:
    geom = _make_geometry()
    tile = _make_textured_belt_tile()
    cfg = BeltSpeedConfig(ema_alpha=0.6)
    est = BeltSpeedEstimator(cfg, geom)

    # 1. Constant +80 px/s with irregular frame intervals and stationary bright rails nearby.
    times = [0.0, 0.03, 0.09, 0.13, 0.20, 0.24, 0.29, 0.35]
    out = None
    for i, t in enumerate(times):
        gray = _render_synthetic_frame(tile, belt_offset_px=80.0 * t, textured_rails=True)
        out = est.update(_pkt(gray, t, i), tracks=[])
    assert out is not None
    assert out.state == BeltState.MOVING
    assert out.method == "lk_flow"
    assert out.value == pytest.approx(80.0, abs=1.5)
    assert out.inlier_count >= cfg.min_inliers

    # 2. Reverse -60 px/s translation preserves negative signed velocity.
    est.reset()
    t0 = 1.0
    for i in range(8):
        t = t0 + i * 0.04
        gray = _render_synthetic_frame(tile, belt_offset_px=-60.0 * (t - t0), textured_rails=True)
        out = est.update(_pkt(gray, t, i), tracks=[])
    assert out.state == BeltState.MOVING
    assert out.value is not None and out.value == pytest.approx(-60.0, abs=1.5)


def test_duplicate_decreasing_and_non_finite_timestamps() -> None:
    geom = _make_geometry()
    tile = _make_textured_belt_tile()
    est = BeltSpeedEstimator(BeltSpeedConfig(), geom)

    g0 = _render_synthetic_frame(tile, 0.0)
    g1 = _render_synthetic_frame(tile, 3.0)
    est.update(_pkt(g0, 0.0, 0))
    est.update(_pkt(g1, 0.05, 1))

    dup = est.update(_pkt(g1, 0.05, 2))
    assert dup.state == BeltState.UNKNOWN
    assert dup.value is None

    dec = est.update(_pkt(g1, 0.02, 3))
    assert dec.state == BeltState.UNKNOWN

    nan_out = est.update(_pkt(g1, math.nan, 4))
    assert nan_out.state == BeltState.UNKNOWN


def test_slowdown_stop_stationary_texture_and_restart() -> None:
    geom = _make_geometry()
    tile = _make_textured_belt_tile()
    cfg = BeltSpeedConfig(
        ema_alpha=0.5,
        stop_threshold_px_s=4.0,
        moving_threshold_px_s=10.0,
        slow_threshold_px_s=35.0,
        stop_dwell_seconds=0.30,
    )
    est = BeltSpeedEstimator(cfg, geom)

    pos = 0.0
    t = 0.0
    # Moving phase (~75 px/s).
    for i in range(6):
        pos = 75.0 * t
        out = est.update(_pkt(_render_synthetic_frame(tile, pos), t, i))
        t += 0.04
    assert out.state == BeltState.MOVING

    # Gradual slowdown to SLOW.
    for delta in [1.2, 0.8, 0.5, 0.3, 0.1]:
        pos += delta
        out = est.update(_pkt(_render_synthetic_frame(tile, pos), t, 10))
        t += 0.04
    assert out.state in (BeltState.SLOW, BeltState.MOVING)

    # Complete stop with textured belt -> confirms STOPPED (0.0) after dwell.
    saw_stopped = False
    for k in range(15):
        out = est.update(_pkt(_render_synthetic_frame(tile, pos), t, 20 + k))
        t += 0.04
        if out.state == BeltState.STOPPED:
            saw_stopped = True
            assert out.value == 0.0
    assert saw_stopped is True

    # Restart -> exits STOPPED back to MOVING.
    for k in range(8):
        pos += 3.0  # 75 px/s
        out = est.update(_pkt(_render_synthetic_frame(tile, pos), t, 40 + k))
        t += 0.04
    assert out.state == BeltState.MOVING
    assert out.value is not None and out.value > 50.0


def test_textureless_and_occluded_belt_report_unknown_not_zero() -> None:
    geom = _make_geometry()
    tile = _make_textured_belt_tile()
    est = BeltSpeedEstimator(BeltSpeedConfig(stop_dwell_seconds=0.1), geom)

    # 1. Textureless belt over many frames must ALWAYS stay UNKNOWN (never STOPPED / 0.0).
    for i in range(12):
        gray = _render_synthetic_frame(tile, 0.0, textureless_belt=True)
        out = est.update(_pkt(gray, i * 0.04, i))
        assert out.state == BeltState.UNKNOWN
        assert out.value is None

    # 2. Fully occluded belt ROI must ALWAYS stay UNKNOWN (never STOPPED / 0.0).
    big_box = BoundingBox(40.0, 150.0, 600.0, 290.0)
    big_trk = Track(1, big_box, 0.9, 39, "bottle", TrackStatus.OBSERVED)
    for i in range(12, 22):
        gray = _render_synthetic_frame(tile, i * 3.0, bottle_boxes=[big_box])
        out = est.update(_pkt(gray, i * 0.04, i), tracks=[big_trk])
        assert out.state == BeltState.UNKNOWN
        assert out.value is None
        assert "occluded" in out.reason


def test_independent_belt_vs_bottle_motion_and_relative_speed() -> None:
    geom = _make_geometry()
    tile = _make_textured_belt_tile()
    belt_est = BeltSpeedEstimator(BeltSpeedConfig(ema_alpha=0.5, stop_dwell_seconds=0.2), geom)
    bottle_est = BottleSpeedEstimator(SpeedConfig(units=SpeedUnits.PX_PER_S, ema_alpha=0.5), belt_direction=(1.0, 0.0))

    # Case A: Moving belt (+60 px/s) with stationary bottle (0 px/s) -> bottle masked in prev & curr!
    for i in range(15):
        t = i * 0.04
        b = _trk(1, cx=300.0, bottom_y=250.0, w=50.0, h=110.0)
        gray = _render_synthetic_frame(tile, belt_offset_px=60.0 * t, bottle_boxes=[b.bbox])
        b_out = belt_est.update(_pkt(gray, t, i), tracks=[b])
        p_out = bottle_est.update([b], timestamp=t, belt_estimate=b_out)

    assert b_out.state == BeltState.MOVING
    assert b_out.value == pytest.approx(60.0, abs=2.5)
    assert p_out[1].status == SpeedStatus.STATIONARY
    assert p_out[1].relative_to_belt == pytest.approx(-60.0, abs=2.5)

    # Case B: Stopped belt (0 px/s) with fast moving bottle (+120 px/s) -> belt MUST confirm STOPPED (0.0)!
    belt_est.reset()
    bottle_est.reset()
    for i in range(14):
        t = 2.0 + i * 0.04
        b = _trk(2, cx=120.0 + 120.0 * (t - 2.0), bottom_y=250.0, w=45.0, h=110.0)
        gray = _render_synthetic_frame(tile, belt_offset_px=0.0, bottle_boxes=[b.bbox])
        b_out = belt_est.update(_pkt(gray, t, i), tracks=[b])
        p_out = bottle_est.update([b], timestamp=t, belt_estimate=b_out)

    assert b_out.state == BeltState.STOPPED
    assert b_out.value == 0.0
    assert p_out[2].status == SpeedStatus.VALID
    assert p_out[2].value == pytest.approx(120.0, abs=2.0)
    assert p_out[2].relative_to_belt == pytest.approx(120.0, abs=2.0)

    # Case C: Belt (+60 px/s) and bottle (+100 px/s) both moving at different speeds.
    belt_est.reset()
    bottle_est.reset()
    for i in range(10):
        t = 4.0 + i * 0.04
        b = _trk(3, cx=120.0 + 100.0 * (t - 4.0), bottom_y=250.0, w=45.0, h=110.0)
        gray = _render_synthetic_frame(tile, belt_offset_px=60.0 * (t - 4.0), bottle_boxes=[b.bbox])
        b_out = belt_est.update(_pkt(gray, t, i), tracks=[b])
        p_out = bottle_est.update([b], timestamp=t, belt_estimate=b_out)

    assert b_out.state == BeltState.MOVING
    assert b_out.value == pytest.approx(60.0, abs=2.5)
    assert p_out[3].value == pytest.approx(100.0, abs=2.0)
    assert p_out[3].relative_to_belt == pytest.approx(40.0, abs=3.5)


def test_mad_outlier_rejection_and_features_leaving_roi() -> None:
    geom = _make_geometry()
    tile = _make_textured_belt_tile()
    est = BeltSpeedEstimator(BeltSpeedConfig(ema_alpha=0.7), geom)

    for i in range(6):
        t = i * 0.04
        gray = _render_synthetic_frame(tile, belt_offset_px=70.0 * t)
        # Inject a corrupt fake moving patch in left 1/4 of ROI jumping wildly.
        if i >= 2:
            gray[208:272, 70:150] = np.roll(gray[208:272, 70:150], shift=25 * i, axis=1)
        out = est.update(_pkt(gray, t, i))

    assert out.state == BeltState.MOVING
    # Median + MAD keeps clean right 3/4 belt motion (~70 px/s).
    assert out.value == pytest.approx(70.0, abs=4.0)


def test_phase_correlation_fallback_and_failure_cases() -> None:
    geom = _make_geometry()
    rng = np.random.default_rng(99)
    # Smooth broadband pattern with many min_features requirement so LK yields to phase_corr.
    smooth_tile = cv2.GaussianBlur(rng.integers(40, 220, size=(80, 1280), dtype=np.uint8), (5, 5), 1.2)
    cfg = BeltSpeedConfig(
        min_features=999,  # Force sparse LK to yield to phase-correlation fallback
        max_features=1000,
        ema_alpha=0.8,
        min_texture_std=5.0,
        phase_corr_min_response=0.15,
    )
    est = BeltSpeedEstimator(cfg, geom)

    for i in range(5):
        t = i * 0.04
        gray = _render_synthetic_frame(smooth_tile, belt_offset_px=75.0 * t, textured_rails=True)
        out = est.update(_pkt(gray, t, i))

    assert out.method == "phase_corr"
    assert out.state == BeltState.MOVING
    assert out.value == pytest.approx(75.0, abs=3.0)

    # Low-response / uncorrelated random noise frame -> phase_corr rejects -> UNKNOWN.
    noise_gray = rng.integers(40, 220, size=(360, 640), dtype=np.uint8)
    out_bad = est.update(_pkt(noise_gray, 0.24, 6))
    assert out_bad.state == BeltState.UNKNOWN
    assert out_bad.value is None


def test_lighting_jump_discontinuity_stale_gap_and_perspective_calibration() -> None:
    # Perspective trapezoid belt (120 x 60 cm on 640 x 360).
    world_c = np.array([[0, 0], [120, 0], [120, 60], [0, 60]], dtype=np.float32)
    pixel_c = np.array([[140, 140], [500, 140], [580, 290], [60, 290]], dtype=np.float32)
    w2p = cv2.getPerspectiveTransform(world_c, pixel_c)
    p2w = cv2.getPerspectiveTransform(pixel_c, world_c)

    calib = BeltCalibration.from_four_points(
        [(float(x), float(y)) for x, y in pixel_c], 120.0, 60.0, (640, 360), source_identity="persp"
    )
    geom = _make_geometry(roi=[(160.0, 155.0), (480.0, 155.0), (540.0, 275.0), (100.0, 275.0)])
    est = BeltSpeedEstimator(BeltSpeedConfig(ema_alpha=0.7, stale_after_seconds=0.4), geom, calibration=calib)

    # Create high-texture world-plane belt image (240 x 60 cm -> 4 px/cm = 960 x 240) and warp via w2p!
    rng = np.random.default_rng(12)
    world_tex = rng.integers(50, 210, size=(240, 960), dtype=np.uint8)
    for x in range(10, 960, 28):
        cv2.line(world_tex, (x, 10), (x + 12, 230), 245, 3)

    def render_persp(shift_cm: float) -> np.ndarray:
        # Map pixel -> world -> lookup world_tex shifted by shift_cm.
        ys, xs = np.mgrid[0:360, 0:640].astype(np.float32)
        pts = np.stack([xs, ys], axis=-1).reshape(1, -1, 2)
        wpts = cv2.perspectiveTransform(pts, p2w).reshape(360, 640, 2)
        map_x = ((wpts[:, :, 0] - shift_cm) * 4.0) % 960.0
        map_y = np.clip(wpts[:, :, 1] * 4.0, 0.0, 239.0)
        return cv2.remap(world_tex, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR)

    # Belt moves at 25.0 cm/s in world plane!
    for i in range(6):
        t = i * 0.05
        out = est.update(_pkt(render_persp(25.0 * t), t, i))

    assert out.units == SpeedUnits.CM_PER_S
    assert out.state == BeltState.MOVING
    assert out.value == pytest.approx(25.0, abs=1.5)

    # Lighting jump resets to UNKNOWN.
    out_lj = est.update(_pkt(render_persp(25.0 * 0.30), 0.30, 6, lighting_jump=True))
    assert out_lj.state == BeltState.UNKNOWN
    assert "lighting_jump" in out_lj.reason

    # Discontinuity (reconnect) resets to UNKNOWN.
    est.update(_pkt(render_persp(25.0 * 0.35), 0.35, 7))
    out_rc = est.update(
        _pkt(render_persp(25.0 * 0.40), 0.40, 8, disc=True, reason=DiscontinuityReason.RECONNECT)
    )
    assert out_rc.state == BeltState.UNKNOWN
    assert "reconnect" in out_rc.reason

    # Long timestamp gap (> stale_after_seconds=0.4) resets to UNKNOWN.
    est.update(_pkt(render_persp(25.0 * 0.45), 0.45, 9))
    out_gap = est.update(_pkt(render_persp(25.0 * 1.20), 1.20, 10))
    assert out_gap.state == BeltState.UNKNOWN
    assert "timestamp_gap" in out_gap.reason


def test_calibration_resolution_change_and_memory_stability() -> None:
    geom = _make_geometry()
    tile = _make_textured_belt_tile()
    est = BeltSpeedEstimator(BeltSpeedConfig(), geom)

    for i in range(250):
        gray = _render_synthetic_frame(tile, belt_offset_px=50.0 * (i * 0.04))
        est.update(_pkt(gray, i * 0.04, i))
    assert est.method_counts["lk_flow"] > 200

    # Geometry / resolution change resets state cleanly.
    geom2 = ProcessedGeometry(
        width=480,
        height=270,
        belt_polygon=((20.0, 60.0), (460.0, 60.0), (460.0, 220.0), (20.0, 220.0)),
        belt_surface_roi=((40.0, 150.0), (440.0, 150.0), (440.0, 210.0), (40.0, 210.0)),
        line_start=(240.0, 60.0),
        line_end=(240.0, 210.0),
        forward_direction=(1.0, 0.0),
        dead_zone_px=12.0,
        min_box_area_px=60.0,
    )
    est.update_geometry(geom2)
    assert est._prev_gray is None
    with pytest.raises(ValueError):
        est.update(_pkt(_render_synthetic_frame(tile, 0.0), 10.5, 251))


def test_lk_patch_pyramid_support_excludes_adjacent_moving_rails() -> None:
    # Tight 16 px strip where level-1 pyramid support (radius = 10 px) overlaps outer fake motion.
    geom = _make_geometry(roi=((60.0, 200.0), (580.0, 200.0), (580.0, 216.0), (60.0, 216.0)))
    tile = _make_textured_belt_tile()
    est = BeltSpeedEstimator(BeltSpeedConfig(lk_win_size=11, lk_max_level=1, min_features=6), geom)
    assert est._lk_patch_radius() == 10
    assert int(cv2.countNonZero(est._feature_support_mask)) == 0

    for i in range(4):
        gray = _render_synthetic_frame(tile, belt_offset_px=70.0 * (i * 0.04))
        est.update(_pkt(gray, i * 0.04, i))
    assert est.method_counts["lk_flow"] == 0


def test_phase_correlation_rejects_periodic_ambiguous_textures() -> None:
    geom = _make_geometry(roi=((60.0, 232.0), (580.0, 232.0), (580.0, 248.0), (60.0, 248.0)))
    xs = np.arange(640, dtype=np.float64)
    ribs0 = np.where((xs % 24) < 6, 220, 60).astype(np.uint8)
    ribs1 = np.roll(ribs0, 3)

    f0 = np.full((360, 640), 50, dtype=np.uint8)
    f1 = f0.copy()
    f0[232:248, :] = np.tile(ribs0, (16, 1))
    f1[232:248, :] = np.tile(ribs1, (16, 1))

    est = BeltSpeedEstimator(BeltSpeedConfig(min_features=999, max_features=1000), geom)
    est.update(_pkt(f0, 0.0, 0))
    out = est.update(_pkt(f1, 0.04, 1))
    assert out.state == BeltState.UNKNOWN
    assert out.value is None
    assert "periodic" in out.reason


def test_conservative_camera_motion_detection_and_calibration_invalidation() -> None:
    world_c = ((140.0, 140.0), (500.0, 140.0), (580.0, 270.0), (60.0, 270.0))
    calib = BeltCalibration.from_four_points(list(world_c), 120.0, 60.0, (640, 360), source_identity="cam_rig")
    geom = ProcessedGeometry(
        width=640,
        height=360,
        belt_polygon=((100.0, 110.0), (560.0, 110.0), (560.0, 275.0), (100.0, 275.0)),
        belt_surface_roi=((160.0, 160.0), (480.0, 160.0), (480.0, 245.0), (160.0, 245.0)),
        line_start=(320.0, 110.0),
        line_end=(320.0, 275.0),
        forward_direction=(1.0, 0.0),
        dead_zone_px=15.0,
        min_box_area_px=90.0,
    )
    belt_est = BeltSpeedEstimator(BeltSpeedConfig(camera_shift_threshold_px=2.5, ema_alpha=0.7), geom, calibration=calib)
    bottle_est = BottleSpeedEstimator(SpeedConfig(units=SpeedUnits.CM_PER_S), calibration=calib)

    rng = np.random.default_rng(123)
    static_bg = rng.integers(30, 180, size=(360, 640), dtype=np.uint8)
    for x in range(15, 625, 32):
        cv2.circle(static_bg, (x, 35), 5, 245, -1)
        cv2.circle(static_bg, (x, 325), 5, 245, -1)
    belt_tile = _make_textured_belt_tile(w=1280, h=85)

    def compose(belt_shift_px: float, cam_dx: int = 0) -> np.ndarray:
        frame = static_bg.copy()
        xs = (np.arange(460, dtype=np.float32) - belt_shift_px) % 1280.0
        mx = np.tile(xs, (85, 1))
        my = np.tile(np.arange(85, dtype=np.float32)[:, None], (1, 460))
        frame[160:245, 100:560] = cv2.remap(belt_tile, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        if cam_dx != 0:
            mat = np.float32([[1.0, 0.0, float(cam_dx)], [0.0, 1.0, 0.0]])
            frame = cv2.warpAffine(frame, mat, (640, 360), borderMode=cv2.BORDER_REPLICATE)
        return frame

    # 1. Stationary camera with fast belt & moving bottle -> NO false camera motion alarm.
    for i in range(6):
        t = i * 0.04
        b_trk = Track(1, BoundingBox(200.0 + i * 6.0, 120.0, 245.0 + i * 6.0, 220.0), 0.9, 39, "bottle", TrackStatus.OBSERVED)
        b_out = belt_est.update(_pkt(compose(60.0 * t, cam_dx=0), t, i), tracks=[b_trk])
        p_out = bottle_est.update([b_trk], timestamp=t, belt_estimate=b_out, belt_axis=b_out.axis, belt_calibration_id=b_out.calibration_id)
        assert b_out.camera_motion_detected is False
        assert b_out.calibration_invalidated is False

    # 2. Global camera pan (+8 px) -> detected from stationary scene, calibration invalidated cleanly.
    b_trk_pan = Track(1, BoundingBox(236.0, 120.0, 281.0, 220.0), 0.9, 39, "bottle", TrackStatus.OBSERVED)
    out_pan = belt_est.update(_pkt(compose(60.0 * 0.24, cam_dx=8), 0.24, 6), tracks=[b_trk_pan])
    p_pan = bottle_est.update([b_trk_pan], timestamp=0.24, belt_estimate=out_pan)
    assert out_pan.camera_motion_detected is True
    assert out_pan.calibration_invalidated is True
    assert out_pan.state == BeltState.UNKNOWN
    assert out_pan.units == SpeedUnits.CM_PER_S
    assert p_pan[1].status == SpeedStatus.UNKNOWN
    assert p_pan[1].units == SpeedUnits.CM_PER_S

    # Subsequent frame keeps calibration invalidated (does not silently emit cm/s).
    out_after = belt_est.update(_pkt(compose(60.0 * 0.28, cam_dx=8), 0.28, 7), tracks=[b_trk_pan])
    assert out_after.calibration_invalidated is True
    assert out_after.state == BeltState.UNKNOWN

    # Supplying fresh calibration after camera settles at cam_dx=8 restores measurement cleanly.
    belt_est.set_calibration(calib)
    bottle_est.set_calibration(calib)
    out_rst = belt_est.update(_pkt(compose(60.0 * 0.32, cam_dx=8), 0.32, 8), tracks=[b_trk_pan])
    assert out_rst.calibration_invalidated is False
    out_rst2 = belt_est.update(_pkt(compose(60.0 * 0.36, cam_dx=8), 0.36, 9), tracks=[b_trk_pan])
    assert out_rst2.calibration_invalidated is False
    assert out_rst2.camera_motion_detected is False
