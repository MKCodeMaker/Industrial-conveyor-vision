"""Stage 5 unit tests for calibration.py (perspective homography, 2-pt fallback, validation)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from calibration import (
    CalibrationError,
    CalibrationMode,
    BeltCalibration,
    run_interactive_calibration,
)
from models import BoundingBox, SpeedUnits


def _synthetic_scene(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:, :] = (50, 50, 50)
    # Draw distinct structural pattern for viewpoint fingerprint tests.
    cv2.rectangle(img, (80, 120), (560, 300), (90, 110, 130), -1)
    cv2.line(img, (120, 280), (220, 140), (220, 220, 220), 2)
    cv2.line(img, (520, 280), (420, 140), (220, 220, 220), 2)
    noise = rng.integers(0, 8, size=img.shape, dtype=np.uint8)
    return cv2.add(img, noise)


def test_identity_and_affine_transformations() -> None:
    # Rectangle in pixels directly proportional to cm (2 px = 1 cm).
    pts = [(100.0, 50.0), (500.0, 50.0), (500.0, 250.0), (100.0, 250.0)]
    calib = BeltCalibration.from_four_points(
        pts,
        length_cm=200.0,
        width_cm=100.0,
        processed_size=(640, 360),
        source_identity="synthetic-affine",
    )
    assert calib.mode == CalibrationMode.HOMOGRAPHY_4PT
    assert calib.is_calibrated is True
    assert calib.is_approximate is False
    assert calib.speed_units == SpeedUnits.CM_PER_S
    assert calib.world_belt_direction == pytest.approx((1.0, 0.0))

    # Scalar and vectorized round-trips on interior points.
    w_pt = calib.pixel_to_world((300.0, 150.0))
    assert w_pt == pytest.approx((100.0, 50.0), abs=1e-3)
    p_back = calib.world_to_pixel(w_pt)
    assert p_back == pytest.approx((300.0, 150.0), abs=1e-3)

    batch_px = np.array([[100.0, 50.0], [200.0, 100.0], [450.0, 200.0]], dtype=np.float64)
    batch_cm = calib.pixel_to_world(batch_px)
    assert batch_cm.shape == (3, 2)
    assert np.allclose(batch_cm, [[0.0, 0.0], [50.0, 25.0], [175.0, 75.0]], atol=1e-3)
    assert np.allclose(calib.world_to_pixel(batch_cm), batch_px, atol=1e-3)


def test_synthetic_perspective_independent_validation_and_foreshortening() -> None:
    # Known projective ground-plane homography mapping world cm rectangle (120 x 60 cm)
    # onto a tilted trapezoid in a 640x360 image (near edge wider than far edge).
    length_cm, width_cm = 120.0, 60.0
    world_corners = np.array(
        [[0.0, 0.0], [length_cm, 0.0], [length_cm, width_cm], [0.0, width_cm]],
        dtype=np.float32,
    )
    # Far edge (y=130) spans x=180..460 (280 px); near edge (y=300) spans x=90..550 (460 px).
    pixel_corners = np.array(
        [[180.0, 130.0], [460.0, 130.0], [550.0, 300.0], [90.0, 300.0]],
        dtype=np.float32,
    )
    true_w2p = cv2.getPerspectiveTransform(world_corners, pixel_corners)

    calib = BeltCalibration.from_four_points(
        [(float(x), float(y)) for x, y in pixel_corners],
        length_cm=length_cm,
        width_cm=width_cm,
        processed_size=(640, 360),
        source_identity="synthetic-perspective",
    )

    # Generate independent interior reference points NOT used to fit H.
    indep_world = np.array(
        [[20.0, 15.0], [60.0, 30.0], [95.0, 45.0], [35.0, 50.0], [105.0, 10.0]],
        dtype=np.float64,
    )
    indep_px = cv2.perspectiveTransform(indep_world.reshape(1, -1, 2), true_w2p).reshape(-1, 2)
    ref_pairs = [((float(px[0]), float(px[1])), (float(w[0]), float(w[1]))) for px, w in zip(indep_px, indep_world)]

    stats = calib.validate_reference_points(ref_pairs)
    assert stats["rmse_cm"] < 1e-2
    assert stats["max_error_cm"] < 1e-2

    # Independent distance check along a diagonal segment.
    measured_diag = float(np.linalg.norm(indep_world[2] - indep_world[0]))
    dist_stats = calib.validate_reference_distance(
        (float(indep_px[0, 0]), float(indep_px[0, 1])),
        (float(indep_px[2, 0]), float(indep_px[2, 1])),
        measured_cm=measured_diag,
    )
    assert dist_stats["abs_error_cm"] < 1e-2

    # Verify perspective distortion: equal 40 px horizontal step near far edge (y=130)
    # corresponds to MORE cm than 40 px near bottom edge (y=300).
    far_dx_cm = calib.pixel_to_world((340.0, 130.0))[0] - calib.pixel_to_world((300.0, 130.0))[0]
    near_dx_cm = calib.pixel_to_world((340.0, 300.0))[0] - calib.pixel_to_world((300.0, 300.0))[0]
    assert far_dx_cm > near_dx_cm * 1.4

    # Points inside vs outside calibrated rectangle.
    assert calib.is_inside_calibrated_region((320.0, 215.0)) is True
    assert calib.is_inside_calibrated_region((10.0, 20.0)) is False


@pytest.mark.parametrize(
    "bad_points",
    [
        # Collinear 3 points on top edge
        [(100.0, 100.0), (200.0, 100.0), (300.0, 100.0), (150.0, 250.0)],
        # Duplicate / near-coincident points
        [(100.0, 100.0), (101.0, 100.5), (400.0, 250.0), (100.0, 250.0)],
        # Bowtie / wrong Z-ordering (swapped P2 and P3)
        [(150.0, 120.0), (450.0, 120.0), (150.0, 280.0), (450.0, 280.0)],
        # Concave (non-convex) dart quadrilateral
        [(100.0, 100.0), (500.0, 100.0), (280.0, 140.0), (100.0, 300.0)],
        # Razor-thin near-degenerate strip (ill-conditioned cross-belt axis)
        [(100.0, 200.0), (500.0, 200.0), (500.0, 204.0), (100.0, 204.0)],
    ],
)
def test_invalid_calibration_geometries_rejected(bad_points: list[tuple[float, float]]) -> None:
    with pytest.raises(CalibrationError):
        BeltCalibration.from_four_points(
            bad_points,
            length_cm=100.0,
            width_cm=40.0,
            processed_size=(640, 360),
        )


def test_invalid_dimensions_and_horizon_singularity_rejected() -> None:
    valid_pts = [(180.0, 130.0), (460.0, 130.0), (550.0, 300.0), (90.0, 300.0)]
    with pytest.raises(CalibrationError):
        BeltCalibration.from_four_points(valid_pts, length_cm=0.0, width_cm=50.0, processed_size=(640, 360))
    with pytest.raises(CalibrationError):
        BeltCalibration.from_four_points(valid_pts, length_cm=100.0, width_cm=-10.0, processed_size=(640, 360))
    with pytest.raises(CalibrationError):
        BeltCalibration.from_four_points(valid_pts, length_cm=math.nan, width_cm=50.0, processed_size=(640, 360))

    # Projective horizon test: far edge converges upward toward y~0..50; y=0 lies beyond horizon (w <= 0).
    calib = BeltCalibration.from_four_points(valid_pts, length_cm=120.0, width_cm=60.0, processed_size=(640, 360))
    with pytest.raises(CalibrationError):
        calib.pixel_to_world((320.0, -500.0))


def test_persistence_compatibility_and_invalid_files(tmp_path: Path) -> None:
    scene1 = _synthetic_scene(seed=1)
    scene_shifted = np.roll(scene1, shift=60, axis=1)  # Camera panned/moved at same 640x360 resolution!

    pts = [(180.0, 130.0), (460.0, 130.0), (550.0, 300.0), (90.0, 300.0)]
    calib = BeltCalibration.from_four_points(
        pts,
        length_cm=120.0,
        width_cm=60.0,
        processed_size=(640, 360),
        source_identity="rtsp://user:SecretPass@192.168.1.10:554/stream",
        viewpoint_frame=scene1,
    )
    calib.validate_reference_distance((250.0, 215.0), (390.0, 215.0), measured_cm=45.0)
    assert "SecretPass" not in calib.source_identity

    cal_file = tmp_path / "calibration.json"
    calib.save(cal_file)

    loaded = BeltCalibration.load(
        cal_file,
        expected_processed_size=(640, 360),
        expected_source_identity="rtsp://user:SecretPass@192.168.1.10:554/stream",
        frame=scene1,
    )
    assert loaded.pixel_to_world((320.0, 215.0)) == pytest.approx(calib.pixel_to_world((320.0, 215.0)), abs=1e-6)

    # Resolution mismatch rejected.
    with pytest.raises(CalibrationError):
        BeltCalibration.load(cal_file, expected_processed_size=(1280, 720))
    # Source mismatch rejected.
    with pytest.raises(CalibrationError):
        BeltCalibration.load(cal_file, expected_processed_size=(640, 360), expected_source_identity="webcam-1")
    # Viewpoint/scene shift at SAME resolution rejected.
    with pytest.raises(CalibrationError):
        BeltCalibration.load(cal_file, expected_processed_size=(640, 360), frame=scene_shifted)

    # Missing / corrupt / singular calibration JSON rejected.
    with pytest.raises(CalibrationError):
        BeltCalibration.load(tmp_path / "missing.json")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CalibrationError):
        BeltCalibration.load(bad_json)

    singular_payload = json.loads(cal_file.read_text(encoding="utf-8"))
    singular_payload["homography_matrix"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    bad_mat = tmp_path / "singular.json"
    bad_mat.write_text(json.dumps(singular_payload), encoding="utf-8")
    with pytest.raises(CalibrationError):
        BeltCalibration.load(bad_mat)

    # Unsupported schema version rejected.
    bad_ver = json.loads(cal_file.read_text(encoding="utf-8"))
    bad_ver["version"] = 99
    bad_ver_file = tmp_path / "bad_ver.json"
    bad_ver_file.write_text(json.dumps(bad_ver), encoding="utf-8")
    with pytest.raises(CalibrationError):
        BeltCalibration.load(bad_ver_file)

    # Tampered / inconsistent inverse matrix rejected.
    bad_inv = json.loads(cal_file.read_text(encoding="utf-8"))
    bad_inv["inverse_homography_matrix"] = np.eye(3).tolist()
    bad_inv_file = tmp_path / "bad_inv.json"
    bad_inv_file.write_text(json.dumps(bad_inv), encoding="utf-8")
    with pytest.raises(CalibrationError):
        BeltCalibration.load(bad_inv_file)

    # Matrix inconsistent with persisted physical dimensions rejected.
    bad_dims = json.loads(cal_file.read_text(encoding="utf-8"))
    bad_dims["physical_dimensions_cm"] = {"length_cm": 999.0, "width_cm": 60.0}
    bad_dims_file = tmp_path / "bad_dims.json"
    bad_dims_file.write_text(json.dumps(bad_dims), encoding="utf-8")
    with pytest.raises(CalibrationError):
        BeltCalibration.load(bad_dims_file)

    # Zero world_belt_direction or malformed pixel_points rejected cleanly as CalibrationError.
    bad_dir = json.loads(cal_file.read_text(encoding="utf-8"))
    bad_dir["world_belt_direction"] = [0.0, 0.0]
    bad_dir_file = tmp_path / "bad_dir.json"
    bad_dir_file.write_text(json.dumps(bad_dir), encoding="utf-8")
    with pytest.raises(CalibrationError):
        BeltCalibration.load(bad_dir_file)

    bad_pts = json.loads(cal_file.read_text(encoding="utf-8"))
    bad_pts["pixel_points"] = [[180.0], [460.0, 130.0], [550.0, 300.0], [90.0, 300.0]]
    bad_pts_file = tmp_path / "bad_pts.json"
    bad_pts_file.write_text(json.dumps(bad_pts), encoding="utf-8")
    with pytest.raises(CalibrationError):
        BeltCalibration.load(bad_pts_file)

    # Inconsistent 2-point scale vs distance_cm rejected.
    approx = BeltCalibration.from_two_points((100.0, 200.0), (500.0, 200.0), 100.0, (640, 360))
    approx_file = tmp_path / "approx.json"
    approx.save(approx_file)
    bad_approx = json.loads(approx_file.read_text(encoding="utf-8"))
    bad_approx["scale_cm_per_px"] = 0.90  # contradicts 100 / 400 = 0.25
    bad_approx_file = tmp_path / "bad_approx.json"
    bad_approx_file.write_text(json.dumps(bad_approx), encoding="utf-8")
    with pytest.raises(CalibrationError):
        BeltCalibration.load(bad_approx_file)


def test_two_point_approximate_scale_and_uncalibrated_fallback() -> None:
    approx = BeltCalibration.from_two_points(
        (100.0, 200.0),
        (500.0, 200.0),
        distance_cm=100.0,
        processed_size=(640, 360),
        source_identity="overhead-approx",
    )
    assert approx.mode == CalibrationMode.SCALE_2PT_APPROX
    assert approx.is_approximate is True
    assert approx.speed_units == SpeedUnits.CM_PER_S
    assert approx.scale_cm_per_px == pytest.approx(0.25)
    assert approx.pixel_to_world((300.0, 200.0)) == pytest.approx((50.0, 0.0))
    assert approx.world_to_pixel((50.0, 0.0)) == pytest.approx((300.0, 200.0))

    with pytest.raises(CalibrationError):
        BeltCalibration.from_two_points((100.0, 200.0), (102.0, 200.0), distance_cm=50.0, processed_size=(640, 360))

    uncal = BeltCalibration.uncalibrated((640, 360), source_identity="data/conveyor.mp4")
    assert uncal.is_calibrated is False
    assert uncal.speed_units == SpeedUnits.PX_PER_S
    assert uncal.pixel_to_world((123.5, 234.0)) == pytest.approx((123.5, 234.0))


def test_speed_compatibility_helpers_and_non_interactive_preview(tmp_path: Path) -> None:
    pts = [(180.0, 130.0), (460.0, 130.0), (550.0, 300.0), (90.0, 300.0)]
    calib = BeltCalibration.from_four_points(
        pts,
        length_cm=120.0,
        width_cm=60.0,
        processed_size=(640, 360),
        source_identity="synthetic-speed-check",
    )
    # Transform contact point (bottom_center) rather than elevated bbox.center.
    bbox = BoundingBox(300.0, 120.0, 340.0, 250.0)
    w_contact = calib.transform_contact_point(bbox)
    assert w_contact == pytest.approx(calib.pixel_to_world(bbox.bottom_center))
    assert w_contact != pytest.approx(calib.pixel_to_world(bbox.center))

    # Transform displacement endpoints separately before subtracting.
    _, _, disp = calib.transform_displacement_endpoints((280.0, 215.0), (320.0, 215.0))
    w_p0 = calib.pixel_to_world((280.0, 215.0))
    w_p1 = calib.pixel_to_world((320.0, 215.0))
    assert disp == pytest.approx((w_p1[0] - w_p0[0], w_p1[1] - w_p0[1]))

    # Non-interactive calibration preview & JSON generation.
    scene = _synthetic_scene()
    cal_out = tmp_path / "cal.json"
    prev_out = tmp_path / "preview.png"
    rect_out = tmp_path / "rectified.png"
    res = run_interactive_calibration(
        frame=scene,
        source_identity="synthetic-preview",
        mode=CalibrationMode.HOMOGRAPHY_4PT,
        out_path=cal_out,
        length_cm=120.0,
        width_cm=60.0,
        non_interactive_points=pts,
        preview_out=prev_out,
        rectified_out=rect_out,
    )
    assert res is not None and cal_out.exists() and prev_out.exists() and rect_out.exists()
