"""Perspective calibration module (Stage 5): belt-plane homography and scale fallback.

Coordinate & Belt-Plane Conventions
-----------------------------------
* All pixel coordinates `(x, y)` operate in the fixed processed frame resolution
  `(processed_width, processed_height)` produced at frame ingress.
* **4-Point Homography (`homography_4pt`):**
  The user selects 4 ordered, strictly convex, non-collinear corners of a
  measured physical rectangle lying directly on the **horizontal conveyor belt
  surface plane** (`z = 0`):
    - `P0 -> (0, 0)` cm
    - `P1 -> (length_cm, 0)` cm  (defines world `+X`, nominal belt travel axis)
    - `P2 -> (length_cm, width_cm)` cm
    - `P3 -> (0, width_cm)` cm   (defines world `+Y`, cross-belt width axis)
  Because the homography assumes `z = 0` (the belt surface), bottle velocity
  estimation MUST transform the approximate belt contact point (`bbox.bottom_center`),
  never the elevated `bbox.center` (which suffers parallax error under an angled camera).
  Optical flow displacements MUST transform both endpoints (`p_prev`, `p_curr`)
  separately through `pixel_to_world()` before subtracting.
* **2-Point Scale (`scale_2pt_approx`):**
  Explicitly approximate fallback along a measured segment (`cm_per_px`). Assumes
  near-overhead / orthographic geometry with uniform scale; inaccurate under
  significant perspective foreshortening and never silently substituted for
  validated 4-point homography.
* **Uncalibrated (`uncalibrated`):**
  Reports measurements in pixel units (`px/s`). Never invents physical cm.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Sequence, overload

import cv2
import numpy as np
from numpy.typing import NDArray

from config import AppConfig, mask_source_credentials
from models import BoundingBox, Point2D, SpeedUnits
from video_io import FrameSource

logger = logging.getLogger(__name__)

COORDINATE_CONVENTION = "processed_pixel_xy_to_belt_plane_cm_P0_P1_along_belt"


class CalibrationError(ValueError):
    """Raised when calibration geometry, parameters, or compatibility checks fail."""


class CalibrationMode(str, Enum):
    HOMOGRAPHY_4PT = "homography_4pt"
    SCALE_2PT_APPROX = "scale_2pt_approx"
    UNCALIBRATED = "uncalibrated"


def _compute_viewpoint_fingerprint(frame: NDArray[np.uint8]) -> str:
    """Compute a lightweight structural hash of a downsampled grayscale frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)
    # Quantize slightly to tolerate minor compression/lighting jitter while catching camera shifts.
    quantized = (small // 16).astype(np.uint8)
    return hashlib.sha256(quantized.tobytes()).hexdigest()[:16]


def _polygon_cross_signs(pts: NDArray[np.float64]) -> list[float]:
    crosses: list[float] = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        crosses.append(float(v1[0] * v2[1] - v1[1] * v2[0]))
    return crosses


def _normalized_homography_cond(
    src_pts: NDArray[np.float64],
    dst_pts: NDArray[np.float64],
    proc_size: tuple[int, int],
    length_cm: float,
    width_cm: float,
) -> float:
    """Compute condition number on dimensionless [0, 1] scaled coordinates."""
    sx = 1.0 / max(1.0, float(proc_size[0]))
    sy = 1.0 / max(1.0, float(proc_size[1]))
    wx = 1.0 / max(1.0, float(length_cm))
    wy = 1.0 / max(1.0, float(width_cm))
    src_norm = (src_pts * np.array([sx, sy], dtype=np.float64)).astype(np.float32)
    dst_norm = (dst_pts * np.array([wx, wy], dtype=np.float64)).astype(np.float32)
    h_norm = cv2.getPerspectiveTransform(src_norm, dst_norm)
    return float(np.linalg.cond(h_norm))


@dataclass
class BeltCalibration:
    """Belt-plane perspective calibration, scale fallback, or uncalibrated pixel mapping."""

    mode: CalibrationMode
    processed_size: tuple[int, int]
    source_identity: str = "unknown"
    coordinate_convention: str = COORDINATE_CONVENTION
    pixel_points: tuple[Point2D, ...] = ()
    length_cm: float | None = None
    width_cm: float | None = None
    distance_cm: float | None = None
    scale_cm_per_px: float | None = None
    homography: NDArray[np.float64] | None = None
    inverse_homography: NDArray[np.float64] | None = None
    world_belt_direction: Point2D = (1.0, 0.0)
    validation_error_cm: float | None = None
    validation_notes: str = ""
    viewpoint_fingerprint: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_calibrated(self) -> bool:
        return self.mode != CalibrationMode.UNCALIBRATED

    @property
    def is_approximate(self) -> bool:
        return self.mode == CalibrationMode.SCALE_2PT_APPROX

    @property
    def speed_units(self) -> SpeedUnits:
        return SpeedUnits.PX_PER_S if self.mode == CalibrationMode.UNCALIBRATED else SpeedUnits.CM_PER_S

    @property
    def distance_unit_label(self) -> str:
        return "px" if self.mode == CalibrationMode.UNCALIBRATED else "cm"

    @classmethod
    def uncalibrated(
        cls,
        processed_size: tuple[int, int],
        source_identity: str = "unknown",
        forward_direction: Point2D = (1.0, 0.0),
    ) -> BeltCalibration:
        """Create an explicit uncalibrated pixel-space mapping (`px/s`)."""
        if processed_size[0] <= 0 or processed_size[1] <= 0:
            raise CalibrationError(f"Invalid processed_size: {processed_size}")
        fx, fy = forward_direction
        norm = math.hypot(fx, fy)
        if norm <= 1e-9:
            raise CalibrationError("forward_direction must be non-zero.")
        return cls(
            mode=CalibrationMode.UNCALIBRATED,
            processed_size=(int(processed_size[0]), int(processed_size[1])),
            source_identity=mask_source_credentials(source_identity),
            world_belt_direction=(fx / norm, fy / norm),
            validation_notes="Uncalibrated pixel-space fallback (px/s).",
        )

    @classmethod
    def from_four_points(
        cls,
        pixel_points: Sequence[Point2D],
        length_cm: float,
        width_cm: float,
        processed_size: tuple[int, int],
        source_identity: str = "unknown",
        viewpoint_frame: NDArray[np.uint8] | None = None,
        min_point_separation_px: float = 5.0,
        min_triangle_area_px2: float = 25.0,
        max_norm_cond: float = 5000.0,
    ) -> BeltCalibration:
        """Construct and rigorously validate a 4-point belt-plane homography."""
        proc_w, proc_h = int(processed_size[0]), int(processed_size[1])
        if proc_w <= 0 or proc_h <= 0:
            raise CalibrationError(f"Invalid processed_size: {processed_size}")
        if not (math.isfinite(length_cm) and length_cm > 0.0):
            raise CalibrationError(f"length_cm must be finite and > 0, got {length_cm}")
        if not (math.isfinite(width_cm) and width_cm > 0.0):
            raise CalibrationError(f"width_cm must be finite and > 0, got {width_cm}")
        if len(pixel_points) != 4:
            raise CalibrationError(f"Expected exactly 4 pixel points, got {len(pixel_points)}")

        pts = np.asarray(pixel_points, dtype=np.float64)
        if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
            raise CalibrationError("All 4 calibration points must be finite (x, y) pairs.")

        # Reject duplicate or near-coincident points.
        for i in range(4):
            for j in range(i + 1, 4):
                dist = float(np.linalg.norm(pts[i] - pts[j]))
                if dist < min_point_separation_px:
                    raise CalibrationError(
                        f"Calibration points {i} and {j} are too close ({dist:.2f} px < {min_point_separation_px} px)."
                    )

        # Reject collinear triples.
        for i in range(4):
            for j in range(i + 1, 4):
                for k in range(j + 1, 4):
                    v1 = pts[j] - pts[i]
                    v2 = pts[k] - pts[i]
                    tri_area = 0.5 * abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
                    if tri_area < min_triangle_area_px2:
                        raise CalibrationError(
                            f"Points ({i}, {j}, {k}) are collinear or near-degenerate (area={tri_area:.2f} px^2)."
                        )

        # Verify strict convexity and non-self-intersecting point order.
        crosses = _polygon_cross_signs(pts)
        if any(abs(c) < 2.0 * min_triangle_area_px2 for c in crosses):
            raise CalibrationError("Calibration quadrilateral has a near-collinear corner.")
        all_pos = all(c > 0.0 for c in crosses)
        all_neg = all(c < 0.0 for c in crosses)
        if not (all_pos or all_neg):
            raise CalibrationError(
                "Calibration points must form a convex, non-self-intersecting ordered loop (CW or CCW)."
            )

        dst = np.array(
            [
                [0.0, 0.0],
                [float(length_cm), 0.0],
                [float(length_cm), float(width_cm)],
                [0.0, float(width_cm)],
            ],
            dtype=np.float64,
        )

        cond_norm = _normalized_homography_cond(pts, dst, (proc_w, proc_h), length_cm, width_cm)
        if not math.isfinite(cond_norm) or cond_norm > max_norm_cond:
            raise CalibrationError(
                f"Ill-conditioned calibration geometry (normalized cond={cond_norm:.1f} > {max_norm_cond:.1f})."
            )

        H = cv2.getPerspectiveTransform(pts.astype(np.float32), dst.astype(np.float32)).astype(np.float64)
        if not np.all(np.isfinite(H)) or abs(float(np.linalg.det(H))) < 1e-12:
            raise CalibrationError("Computed homography matrix is singular or non-finite.")

        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError as exc:
            raise CalibrationError(f"Homography matrix is not invertible: {exc}") from exc

        # Ensure projective denominator w > 0 across all 4 calibration corners.
        w_vals = H[2, 0] * pts[:, 0] + H[2, 1] * pts[:, 1] + H[2, 2]
        if np.any(w_vals <= 1e-4):
            raise CalibrationError("Projective horizon crosses calibration points (non-positive w).")

        fingerprint = _compute_viewpoint_fingerprint(viewpoint_frame) if viewpoint_frame is not None else None
        return cls(
            mode=CalibrationMode.HOMOGRAPHY_4PT,
            processed_size=(proc_w, proc_h),
            source_identity=mask_source_credentials(source_identity),
            pixel_points=tuple((float(p[0]), float(p[1])) for p in pts),
            length_cm=float(length_cm),
            width_cm=float(width_cm),
            homography=H,
            inverse_homography=H_inv,
            world_belt_direction=(1.0, 0.0),
            viewpoint_fingerprint=fingerprint,
            metadata={"normalized_condition_number": round(cond_norm, 3)},
        )

    @classmethod
    def from_two_points(
        cls,
        p0_px: Point2D,
        p1_px: Point2D,
        distance_cm: float,
        processed_size: tuple[int, int],
        source_identity: str = "unknown",
        viewpoint_frame: NDArray[np.uint8] | None = None,
        min_pixel_distance: float = 10.0,
    ) -> BeltCalibration:
        """Construct an explicitly approximate 2-point scale fallback (`cm/px`).

        Limitations: Assumes orthographic / near-overhead geometry with isotropic
        pixel scale and ignores perspective foreshortening away from the segment.
        """
        proc_w, proc_h = int(processed_size[0]), int(processed_size[1])
        if proc_w <= 0 or proc_h <= 0:
            raise CalibrationError(f"Invalid processed_size: {processed_size}")
        if not (math.isfinite(distance_cm) and distance_cm > 0.0):
            raise CalibrationError(f"distance_cm must be finite and > 0, got {distance_cm}")
        if not (all(math.isfinite(v) for v in p0_px) and all(math.isfinite(v) for v in p1_px)):
            raise CalibrationError("2-point coordinates must be finite.")

        dx = float(p1_px[0] - p0_px[0])
        dy = float(p1_px[1] - p0_px[1])
        px_dist = math.hypot(dx, dy)
        if px_dist < min_pixel_distance:
            raise CalibrationError(
                f"2-point pixel distance ({px_dist:.2f} px) is too small (< {min_pixel_distance} px)."
            )

        scale = float(distance_cm) / px_dist
        fingerprint = _compute_viewpoint_fingerprint(viewpoint_frame) if viewpoint_frame is not None else None
        return cls(
            mode=CalibrationMode.SCALE_2PT_APPROX,
            processed_size=(proc_w, proc_h),
            source_identity=mask_source_credentials(source_identity),
            coordinate_convention="approximate_2pt_isotropic_scale_along_P0_P1",
            pixel_points=((float(p0_px[0]), float(p0_px[1])), (float(p1_px[0]), float(p1_px[1]))),
            distance_cm=float(distance_cm),
            scale_cm_per_px=scale,
            world_belt_direction=(dx / px_dist, dy / px_dist),
            viewpoint_fingerprint=fingerprint,
            validation_notes=(
                "APPROXIMATE 2-point scale only; assumes near-overhead geometry and "
                "cannot correct perspective foreshortening."
            ),
        )

    def _apply_homography(self, pts: NDArray[np.float64], mat: NDArray[np.float64]) -> NDArray[np.float64]:
        ones = np.ones((pts.shape[0], 1), dtype=np.float64)
        homog = np.hstack([pts, ones])  # (N, 3)
        proj = homog @ mat.T  # (N, 3)
        w = proj[:, 2:3]
        if np.any(np.abs(w) <= 1e-7) or np.any(w <= 0.0):
            raise CalibrationError(
                "Point projects onto or behind the projective horizon (non-positive homogeneous w)."
            )
        return proj[:, :2] / w

    @overload
    def pixel_to_world(self, points: Point2D) -> Point2D: ...

    @overload
    def pixel_to_world(self, points: NDArray[np.floating] | Sequence[Point2D]) -> NDArray[np.float64]: ...

    def pixel_to_world(
        self, points: Point2D | NDArray[np.floating] | Sequence[Point2D]
    ) -> Point2D | NDArray[np.float64]:
        """Map processed pixel coordinate(s) to world coordinates (`cm` or `px`)."""
        is_single = (
            isinstance(points, tuple)
            and len(points) == 2
            and isinstance(points[0], (int, float, np.floating))
        )
        arr = (
            np.array([[float(points[0]), float(points[1])]], dtype=np.float64)  # type: ignore[index]
            if is_single
            else np.asarray(points, dtype=np.float64)
        )
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise CalibrationError(f"Expected shape (N, 2) or (x, y), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise CalibrationError("Input coordinates contain non-finite values.")

        if self.mode == CalibrationMode.UNCALIBRATED:
            out = arr.copy()
        elif self.mode == CalibrationMode.SCALE_2PT_APPROX:
            assert self.scale_cm_per_px is not None
            origin = np.array(self.pixel_points[0], dtype=np.float64)
            out = (arr - origin) * self.scale_cm_per_px
        else:
            assert self.homography is not None
            out = self._apply_homography(arr, self.homography)

        if is_single:
            return (float(out[0, 0]), float(out[0, 1]))
        return out

    @overload
    def world_to_pixel(self, points: Point2D) -> Point2D: ...

    @overload
    def world_to_pixel(self, points: NDArray[np.floating] | Sequence[Point2D]) -> NDArray[np.float64]: ...

    def world_to_pixel(
        self, points: Point2D | NDArray[np.floating] | Sequence[Point2D]
    ) -> Point2D | NDArray[np.float64]:
        """Map world coordinate(s) (`cm` or `px`) back to processed pixel coordinates."""
        is_single = (
            isinstance(points, tuple)
            and len(points) == 2
            and isinstance(points[0], (int, float, np.floating))
        )
        arr = (
            np.array([[float(points[0]), float(points[1])]], dtype=np.float64)  # type: ignore[index]
            if is_single
            else np.asarray(points, dtype=np.float64)
        )
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise CalibrationError(f"Expected shape (N, 2) or (x, y), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise CalibrationError("World coordinates contain non-finite values.")

        if self.mode == CalibrationMode.UNCALIBRATED:
            out = arr.copy()
        elif self.mode == CalibrationMode.SCALE_2PT_APPROX:
            assert self.scale_cm_per_px is not None
            origin = np.array(self.pixel_points[0], dtype=np.float64)
            out = (arr / self.scale_cm_per_px) + origin
        else:
            assert self.inverse_homography is not None
            out = self._apply_homography(arr, self.inverse_homography)

        if is_single:
            return (float(out[0, 0]), float(out[0, 1]))
        return out

    def is_inside_calibrated_region(self, pixel_point: Point2D, margin_cm: float = 0.0) -> bool:
        """Check whether a pixel point maps within the calibrated belt rectangle."""
        if self.mode == CalibrationMode.UNCALIBRATED:
            w, h = self.processed_size
            return 0.0 <= pixel_point[0] <= w and 0.0 <= pixel_point[1] <= h
        if self.mode == CalibrationMode.SCALE_2PT_APPROX:
            w, h = self.processed_size
            return 0.0 <= pixel_point[0] <= w and 0.0 <= pixel_point[1] <= h

        assert self.length_cm is not None and self.width_cm is not None
        try:
            wx, wy = self.pixel_to_world(pixel_point)
        except CalibrationError:
            return False
        return (
            -margin_cm <= wx <= self.length_cm + margin_cm
            and -margin_cm <= wy <= self.width_cm + margin_cm
        )

    def transform_contact_point(self, bbox: BoundingBox) -> Point2D:
        """Transform a bottle's belt contact point (`bottom_center`) rather than elevated center."""
        return self.pixel_to_world(bbox.bottom_center)

    def transform_displacement_endpoints(
        self, p_prev_px: Point2D, p_curr_px: Point2D
    ) -> tuple[Point2D, Point2D, Point2D]:
        """Transform optical-flow endpoints separately before computing displacement."""
        w_prev = self.pixel_to_world(p_prev_px)
        w_curr = self.pixel_to_world(p_curr_px)
        disp = (w_curr[0] - w_prev[0], w_curr[1] - w_prev[1])
        return w_prev, w_curr, disp

    def validate_reference_distance(
        self,
        p1_px: Point2D,
        p2_px: Point2D,
        measured_cm: float,
    ) -> dict[str, float]:
        """Measure calibration accuracy using an independent physical segment not used for fitting."""
        if self.mode == CalibrationMode.UNCALIBRATED:
            raise CalibrationError("Cannot validate physical cm reference in uncalibrated mode.")
        if not (math.isfinite(measured_cm) and measured_cm > 0.0):
            raise CalibrationError(f"measured_cm must be > 0, got {measured_cm}")

        w1 = self.pixel_to_world(p1_px)
        w2 = self.pixel_to_world(p2_px)
        pred_cm = math.hypot(w2[0] - w1[0], w2[1] - w1[1])
        abs_err = abs(pred_cm - measured_cm)
        pct_err = (abs_err / measured_cm) * 100.0
        self.validation_error_cm = abs_err
        self.validation_notes = (
            f"Independent reference segment: measured={measured_cm:.2f} cm, "
            f"predicted={pred_cm:.2f} cm, abs_err={abs_err:.3f} cm ({pct_err:.2f}%)."
        )
        return {
            "measured_cm": float(measured_cm),
            "predicted_cm": float(pred_cm),
            "abs_error_cm": float(abs_err),
            "pct_error": float(pct_err),
        }

    def validate_reference_points(
        self,
        reference_pairs: Sequence[tuple[Point2D, Point2D]],
    ) -> dict[str, float]:
        """Evaluate RMSE and max Euclidean error (cm) on independent world-plane points."""
        if self.mode != CalibrationMode.HOMOGRAPHY_4PT:
            raise CalibrationError("Independent world-point validation requires 4-point homography.")
        if not reference_pairs:
            raise CalibrationError("reference_pairs must not be empty.")

        px_pts = np.array([pair[0] for pair in reference_pairs], dtype=np.float64)
        gt_cm = np.array([pair[1] for pair in reference_pairs], dtype=np.float64)
        pred_cm = self.pixel_to_world(px_pts)
        errs = np.linalg.norm(pred_cm - gt_cm, axis=1)
        rmse = float(np.sqrt(np.mean(errs**2)))
        max_err = float(np.max(errs))
        self.validation_error_cm = rmse
        self.validation_notes = (
            f"Independent {len(reference_pairs)}-point validation: RMSE={rmse:.4f} cm, max={max_err:.4f} cm."
        )
        return {"rmse_cm": rmse, "max_error_cm": max_err, "count": float(len(reference_pairs))}

    def check_compatibility(
        self,
        processed_size: tuple[int, int],
        source_identity: str | None = None,
        expected_convention: str | None = None,
        frame: NDArray[np.uint8] | None = None,
    ) -> tuple[bool, str]:
        """Verify calibration matches active resolution, source, convention, and viewpoint."""
        if (int(processed_size[0]), int(processed_size[1])) != self.processed_size:
            return (
                False,
                f"Resolution mismatch: calibration={self.processed_size}, active={processed_size}",
            )
        if source_identity is not None:
            masked = mask_source_credentials(source_identity)
            if self.source_identity != "unknown" and masked != self.source_identity:
                return (
                    False,
                    f"Source mismatch: calibration={self.source_identity!r}, active={masked!r}",
                )
        if expected_convention is not None and self.coordinate_convention != expected_convention:
            return (
                False,
                f"Coordinate convention mismatch: calibration={self.coordinate_convention!r}, expected={expected_convention!r}",
            )
        if frame is not None and self.viewpoint_fingerprint is not None:
            current_fp = _compute_viewpoint_fingerprint(frame)
            if current_fp != self.viewpoint_fingerprint:
                return (
                    False,
                    f"Viewpoint/scene mismatch (fingerprint {current_fp} != {self.viewpoint_fingerprint}); recalibration required.",
                )
        return True, "ok"

    def save(self, path: str | Path) -> Path:
        """Persist calibration and metadata safely to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        phys_dims: dict[str, float] | None = None
        if self.mode == CalibrationMode.HOMOGRAPHY_4PT and self.length_cm and self.width_cm:
            phys_dims = {"length_cm": self.length_cm, "width_cm": self.width_cm}
        elif self.mode == CalibrationMode.SCALE_2PT_APPROX and self.distance_cm:
            phys_dims = {"distance_cm": self.distance_cm}

        payload = {
            "version": 1,
            "mode": self.mode.value,
            "is_approximate": self.is_approximate,
            "units": self.distance_unit_label,
            "speed_units": self.speed_units.value,
            "processed_size": [self.processed_size[0], self.processed_size[1]],
            "source_identity": self.source_identity,
            "coordinate_convention": self.coordinate_convention,
            "pixel_points": [[p[0], p[1]] for p in self.pixel_points],
            "physical_dimensions_cm": phys_dims,
            "scale_cm_per_px": self.scale_cm_per_px,
            "homography_matrix": self.homography.tolist() if self.homography is not None else None,
            "inverse_homography_matrix": (
                self.inverse_homography.tolist() if self.inverse_homography is not None else None
            ),
            "world_belt_direction": [self.world_belt_direction[0], self.world_belt_direction[1]],
            "validation_error_cm": self.validation_error_cm,
            "validation_notes": self.validation_notes,
            "viewpoint_fingerprint": self.viewpoint_fingerprint,
            "metadata": self.metadata,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        expected_processed_size: tuple[int, int] | None = None,
        expected_source_identity: str | None = None,
        expected_convention: str | None = None,
        frame: NDArray[np.uint8] | None = None,
    ) -> BeltCalibration:
        """Load calibration JSON, validate matrices, and enforce compatibility checks."""
        in_path = Path(path)
        if not in_path.exists():
            raise CalibrationError(f"Calibration file not found: {in_path}")
        try:
            data = json.loads(in_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CalibrationError(f"Invalid calibration JSON in {in_path}: {exc}") from exc

        if not isinstance(data, dict) or "mode" not in data or "processed_size" not in data:
            raise CalibrationError(f"Malformed calibration schema in {in_path}")

        version = data.get("version")
        if version != 1 or isinstance(version, bool):
            raise CalibrationError(f"Unsupported or missing calibration schema version: {version!r}")

        try:
            mode = CalibrationMode(str(data["mode"]))
        except ValueError as exc:
            raise CalibrationError(f"Unsupported calibration mode: {data.get('mode')!r}") from exc

        proc_raw = data["processed_size"]
        if (
            not isinstance(proc_raw, list)
            or len(proc_raw) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in proc_raw)
        ):
            raise CalibrationError("Invalid processed_size in calibration JSON.")
        if not all(math.isfinite(float(v)) for v in proc_raw):
            raise CalibrationError("Non-finite processed_size in calibration JSON.")
        proc_size = (int(proc_raw[0]), int(proc_raw[1]))
        if proc_size[0] <= 0 or proc_size[1] <= 0:
            raise CalibrationError(f"Non-positive processed_size in calibration JSON: {proc_size}")

        raw_pts = data.get("pixel_points", [])
        if not isinstance(raw_pts, list):
            raise CalibrationError("pixel_points must be a list in calibration JSON.")
        parsed_pts: list[Point2D] = []
        for idx, pt in enumerate(raw_pts):
            if (
                not isinstance(pt, (list, tuple))
                or len(pt) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pt)
            ):
                raise CalibrationError(f"Invalid pixel_points[{idx}] entry in calibration JSON.")
            x, y = float(pt[0]), float(pt[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise CalibrationError(f"Non-finite pixel_points[{idx}] entry in calibration JSON.")
            parsed_pts.append((x, y))
        pixel_pts = tuple(parsed_pts)

        phys = data.get("physical_dimensions_cm")
        if phys is not None and not isinstance(phys, dict):
            raise CalibrationError("physical_dimensions_cm must be an object or null in calibration JSON.")
        phys = phys or {}

        dir_raw = data.get("world_belt_direction", [1.0, 0.0])
        if (
            not isinstance(dir_raw, (list, tuple))
            or len(dir_raw) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in dir_raw)
        ):
            raise CalibrationError("Invalid world_belt_direction in calibration JSON.")
        dx_dir, dy_dir = float(dir_raw[0]), float(dir_raw[1])
        if not (math.isfinite(dx_dir) and math.isfinite(dy_dir)):
            raise CalibrationError("Non-finite world_belt_direction in calibration JSON.")
        dir_norm = math.hypot(dx_dir, dy_dir)
        if dir_norm <= 1e-9:
            raise CalibrationError("world_belt_direction must be non-zero in calibration JSON.")
        world_dir = (dx_dir / dir_norm, dy_dir / dir_norm)

        expected_speed_units = (
            SpeedUnits.PX_PER_S.value if mode == CalibrationMode.UNCALIBRATED else SpeedUnits.CM_PER_S.value
        )
        if "speed_units" in data and data["speed_units"] != expected_speed_units:
            raise CalibrationError(
                f"Inconsistent speed_units {data['speed_units']!r} for mode {mode.value!r}."
            )

        val_err_raw = data.get("validation_error_cm")
        if val_err_raw is not None:
            if isinstance(val_err_raw, bool) or not isinstance(val_err_raw, (int, float)):
                raise CalibrationError("Invalid validation_error_cm type in calibration JSON.")
            val_err_f = float(val_err_raw)
            if not (math.isfinite(val_err_f) and val_err_f >= 0.0):
                raise CalibrationError(f"Invalid validation_error_cm value: {val_err_raw!r}")
        else:
            val_err_f = None

        raw_meta = data.get("metadata")
        if raw_meta is not None and not isinstance(raw_meta, dict):
            raise CalibrationError("metadata must be a JSON object when provided.")

        H: NDArray[np.float64] | None = None
        H_inv: NDArray[np.float64] | None = None
        length_cm: float | None = None
        width_cm: float | None = None
        distance_cm: float | None = None
        scale: float | None = None

        if mode == CalibrationMode.HOMOGRAPHY_4PT:
            h_raw = data.get("homography_matrix")
            hi_raw = data.get("inverse_homography_matrix")
            if h_raw is None or hi_raw is None or len(pixel_pts) != 4:
                raise CalibrationError("4-point homography file is missing matrix or pixel_points.")
            try:
                H = np.asarray(h_raw, dtype=np.float64)
                H_inv = np.asarray(hi_raw, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise CalibrationError(f"Malformed homography matrix entries: {exc}") from exc
            if H.shape != (3, 3) or H_inv.shape != (3, 3):
                raise CalibrationError("Homography matrices must have shape (3, 3).")
            if not (np.all(np.isfinite(H)) and np.all(np.isfinite(H_inv))):
                raise CalibrationError("Homography matrices contain non-finite values.")
            if abs(float(np.linalg.det(H))) < 1e-12 or abs(float(np.linalg.det(H_inv))) < 1e-12:
                raise CalibrationError("Loaded homography or inverse matrix is singular.")

            # Verify H * H_inv == I (scaled invariant check via corner round-trip and normalized product).
            h_norm_scale = max(1.0, float(np.linalg.norm(H, ord="fro")))
            hi_norm_scale = max(1.0, float(np.linalg.norm(H_inv, ord="fro")))
            prod_err = float(np.max(np.abs((H @ H_inv) - np.eye(3))))
            if prod_err > 1e-3 * max(1.0, h_norm_scale * hi_norm_scale * 1e-3):
                raise CalibrationError(
                    f"Loaded forward and inverse homographies are inconsistent (max |H*H_inv - I| = {prod_err:.3e})."
                )

            if "length_cm" not in phys or "width_cm" not in phys:
                raise CalibrationError("4-point homography JSON is missing length_cm or width_cm.")
            l_raw, w_raw = phys["length_cm"], phys["width_cm"]
            if (
                isinstance(l_raw, bool)
                or isinstance(w_raw, bool)
                or not isinstance(l_raw, (int, float))
                or not isinstance(w_raw, (int, float))
            ):
                raise CalibrationError("length_cm and width_cm must be numeric.")
            length_cm = float(l_raw)
            width_cm = float(w_raw)
            if not (math.isfinite(length_cm) and length_cm > 0.0 and math.isfinite(width_cm) and width_cm > 0.0):
                raise CalibrationError("Loaded physical dimensions must be finite and positive.")

            # Verify loaded geometry is non-degenerate and consistent with loaded matrices.
            rebuilt = cls.from_four_points(
                pixel_pts,
                length_cm=length_cm,
                width_cm=width_cm,
                processed_size=proc_size,
            )
            src_arr = np.asarray(pixel_pts, dtype=np.float64)
            expected_world = np.array(
                [[0.0, 0.0], [length_cm, 0.0], [length_cm, width_cm], [0.0, width_cm]],
                dtype=np.float64,
            )
            mapped_world = rebuilt._apply_homography(src_arr, H)
            corner_err = float(np.max(np.linalg.norm(mapped_world - expected_world, axis=1)))
            if corner_err > 0.5:
                raise CalibrationError(
                    f"Loaded homography is inconsistent with pixel_points/dimensions (corner err={corner_err:.3f} cm)."
                )
            mapped_back = rebuilt._apply_homography(expected_world, H_inv)
            back_err = float(np.max(np.linalg.norm(mapped_back - src_arr, axis=1)))
            if back_err > 1.0:
                raise CalibrationError(
                    f"Loaded inverse homography is inconsistent with pixel_points/dimensions (back err={back_err:.3f} px)."
                )

        elif mode == CalibrationMode.SCALE_2PT_APPROX:
            scale_raw = data.get("scale_cm_per_px")
            if scale_raw is None or len(pixel_pts) != 2 or "distance_cm" not in phys:
                raise CalibrationError("2-point calibration file is missing scale, distance_cm, or pixel_points.")
            d_raw = phys["distance_cm"]
            if (
                isinstance(scale_raw, bool)
                or isinstance(d_raw, bool)
                or not isinstance(scale_raw, (int, float))
                or not isinstance(d_raw, (int, float))
            ):
                raise CalibrationError("2-point scale and distance_cm must be numeric.")
            scale = float(scale_raw)
            distance_cm = float(d_raw)
            if not (math.isfinite(scale) and scale > 0.0 and math.isfinite(distance_cm) and distance_cm > 0.0):
                raise CalibrationError("Loaded 2-point scale parameters must be finite and positive.")
            px_dist = math.hypot(
                pixel_pts[1][0] - pixel_pts[0][0], pixel_pts[1][1] - pixel_pts[0][1]
            )
            if px_dist < 10.0:
                raise CalibrationError("Loaded 2-point pixel separation is too small.")
            expected_scale = distance_cm / px_dist
            if abs(scale - expected_scale) > 1e-3 * max(1.0, expected_scale):
                raise CalibrationError(
                    f"Loaded 2-point scale ({scale:.6f}) is inconsistent with distance_cm/pixel_points ({expected_scale:.6f})."
                )

        calib = cls(
            mode=mode,
            processed_size=proc_size,
            source_identity=str(data.get("source_identity", "unknown")),
            coordinate_convention=str(data.get("coordinate_convention", COORDINATE_CONVENTION)),
            pixel_points=pixel_pts,
            length_cm=length_cm,
            width_cm=width_cm,
            distance_cm=distance_cm,
            scale_cm_per_px=scale,
            homography=H,
            inverse_homography=H_inv,
            world_belt_direction=world_dir,
            validation_error_cm=val_err_f,
            validation_notes=str(data.get("validation_notes", "")),
            viewpoint_fingerprint=data.get("viewpoint_fingerprint"),
            metadata=dict(raw_meta or {}),
        )

        if expected_processed_size is not None or expected_source_identity is not None or expected_convention is not None or frame is not None:
            check_size = expected_processed_size or proc_size
            ok, reason = calib.check_compatibility(
                processed_size=check_size,
                source_identity=expected_source_identity,
                expected_convention=expected_convention,
                frame=frame,
            )
            if not ok:
                raise CalibrationError(reason)

        return calib


def draw_calibration_preview(
    frame: NDArray[np.uint8],
    calib: BeltCalibration,
    grid_step_cm: float = 10.0,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8] | None]:
    """Render selected markers + world grid overlay, and rectified preview for 4-pt mode."""
    annotated = frame.copy()
    for idx, pt in enumerate(calib.pixel_points):
        cx, cy = int(round(pt[0])), int(round(pt[1]))
        cv2.circle(annotated, (cx, cy), 5, (0, 0, 255), -1)
        cv2.circle(annotated, (cx, cy), 7, (255, 255, 255), 1)
        cv2.putText(
            annotated,
            f"P{idx + 1}",
            (cx + 8, max(16, cy - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    rectified: NDArray[np.uint8] | None = None
    if calib.mode == CalibrationMode.HOMOGRAPHY_4PT and calib.length_cm and calib.width_cm:
        poly = np.array(calib.pixel_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(annotated, [poly], True, (0, 255, 0), 2)

        # Draw world-plane grid lines back-projected onto the processed frame.
        x_steps = np.arange(0.0, calib.length_cm + 1e-6, grid_step_cm)
        y_steps = np.arange(0.0, calib.width_cm + 1e-6, grid_step_cm)
        for x_cm in x_steps:
            p0 = calib.world_to_pixel((float(x_cm), 0.0))
            p1 = calib.world_to_pixel((float(x_cm), calib.width_cm))
            cv2.line(
                annotated,
                (int(round(p0[0])), int(round(p0[1]))),
                (int(round(p1[0])), int(round(p1[1]))),
                (255, 200, 0),
                1,
            )
        for y_cm in y_steps:
            p0 = calib.world_to_pixel((0.0, float(y_cm)))
            p1 = calib.world_to_pixel((calib.length_cm, float(y_cm)))
            cv2.line(
                annotated,
                (int(round(p0[0])), int(round(p0[1]))),
                (int(round(p1[0])), int(round(p1[1]))),
                (255, 200, 0),
                1,
            )

        # Perspective-corrected bird's-eye preview (10 px per cm, capped cleanly for RAM).
        px_per_cm = min(12.0, 480.0 / max(1.0, calib.length_cm))
        warp_w = max(64, int(round(calib.length_cm * px_per_cm)))
        warp_h = max(48, int(round(calib.width_cm * px_per_cm)))
        src_pts = np.array(calib.pixel_points, dtype=np.float32)
        dst_px = np.array(
            [[0, 0], [warp_w - 1, 0], [warp_w - 1, warp_h - 1], [0, warp_h - 1]],
            dtype=np.float32,
        )
        m_warp = cv2.getPerspectiveTransform(src_pts, dst_px)
        rectified = cv2.warpPerspective(frame, m_warp, (warp_w, warp_h))

    elif calib.mode == CalibrationMode.SCALE_2PT_APPROX and len(calib.pixel_points) == 2:
        p0 = (int(round(calib.pixel_points[0][0])), int(round(calib.pixel_points[0][1])))
        p1 = (int(round(calib.pixel_points[1][0])), int(round(calib.pixel_points[1][1])))
        cv2.line(annotated, p0, p1, (0, 200, 255), 2)

    banner = f"Mode: {calib.mode.value} ({calib.speed_units.value})"
    if calib.is_approximate:
        banner += " [APPROXIMATE]"
    cv2.putText(annotated, banner, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return annotated, rectified


def run_interactive_calibration(
    frame: NDArray[np.uint8],
    source_identity: str,
    mode: CalibrationMode = CalibrationMode.HOMOGRAPHY_4PT,
    out_path: str | Path = "calibration.json",
    length_cm: float | None = None,
    width_cm: float | None = None,
    distance_cm: float | None = None,
    non_interactive_points: Sequence[Point2D] | None = None,
    preview_out: str | Path | None = None,
    rectified_out: str | Path | None = None,
) -> BeltCalibration | None:
    """Run interactive OpenCV click calibration or explicit non-interactive calibration."""
    proc_h, proc_w = frame.shape[:2]
    needed_pts = 4 if mode == CalibrationMode.HOMOGRAPHY_4PT else 2

    if non_interactive_points is not None:
        if mode == CalibrationMode.HOMOGRAPHY_4PT:
            if length_cm is None or width_cm is None:
                raise CalibrationError("Non-interactive 4-point mode requires --length-cm and --width-cm.")
            calib = BeltCalibration.from_four_points(
                non_interactive_points,
                length_cm=length_cm,
                width_cm=width_cm,
                processed_size=(proc_w, proc_h),
                source_identity=source_identity,
                viewpoint_frame=frame,
            )
        elif mode == CalibrationMode.SCALE_2PT_APPROX:
            if distance_cm is None or len(non_interactive_points) != 2:
                raise CalibrationError("Non-interactive 2-point mode requires 2 points and --distance-cm.")
            calib = BeltCalibration.from_two_points(
                non_interactive_points[0],
                non_interactive_points[1],
                distance_cm=distance_cm,
                processed_size=(proc_w, proc_h),
                source_identity=source_identity,
                viewpoint_frame=frame,
            )
        else:
            calib = BeltCalibration.uncalibrated((proc_w, proc_h), source_identity=source_identity)

        calib.save(out_path)
        annotated, rectified = draw_calibration_preview(frame, calib)
        if preview_out is not None:
            Path(preview_out).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(preview_out), annotated)
        if rectified_out is not None and rectified is not None:
            Path(rectified_out).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(rectified_out), rectified)
        return calib

    # Interactive OpenCV window workflow.
    selected: list[Point2D] = []
    win_name = "Guardex Calibration (Click points | r:Reset | c/Enter:Confirm | q/Esc:Cancel)"

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(selected) < needed_pts:
            selected.append((float(x), float(y)))

    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, _on_mouse)

    try:
        while True:
            canvas = frame.copy()
            for idx, pt in enumerate(selected):
                cx, cy = int(round(pt[0])), int(round(pt[1]))
                cv2.circle(canvas, (cx, cy), 5, (0, 0, 255), -1)
                cv2.putText(
                    canvas,
                    f"P{idx + 1}",
                    (cx + 8, max(16, cy - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            if len(selected) >= 2:
                pts_i = np.array(selected, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [pts_i], len(selected) == 4, (0, 255, 0), 2)

            msg = f"Selected {len(selected)}/{needed_pts} ({mode.value}) | r:Reset c:Confirm q:Cancel"
            cv2.putText(canvas, msg, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(30) & 0xFF

            if key in (27, ord("q")):
                logger.info("Calibration cancelled by user without saving.")
                return None
            if key == ord("r"):
                selected.clear()
                continue
            if key in (13, 10, ord("c")) and len(selected) == needed_pts:
                try:
                    if mode == CalibrationMode.HOMOGRAPHY_4PT:
                        l_cm = length_cm if length_cm is not None else float(input("Enter belt rectangle length (cm, P1->P2): "))
                        w_cm = width_cm if width_cm is not None else float(input("Enter belt rectangle width (cm, P2->P3): "))
                        calib = BeltCalibration.from_four_points(
                            selected,
                            length_cm=l_cm,
                            width_cm=w_cm,
                            processed_size=(proc_w, proc_h),
                            source_identity=source_identity,
                            viewpoint_frame=frame,
                        )
                    else:
                        d_cm = distance_cm if distance_cm is not None else float(input("Enter segment distance (cm, P1->P2): "))
                        calib = BeltCalibration.from_two_points(
                            selected[0],
                            selected[1],
                            distance_cm=d_cm,
                            processed_size=(proc_w, proc_h),
                            source_identity=source_identity,
                            viewpoint_frame=frame,
                        )
                except (ValueError, CalibrationError) as exc:
                    logger.error("Invalid calibration geometry/dimensions: %s. Press 'r' to reset.", exc)
                    selected.clear()
                    continue

                annotated, rectified = draw_calibration_preview(frame, calib)
                cv2.imshow(win_name, annotated)
                if rectified is not None:
                    cv2.imshow("Guardex Rectified Belt Plane", rectified)
                print("Review calibrated grid preview. Press 's' or Enter to save, 'r' to redo, 'q'/Esc to cancel.")
                confirm_key = cv2.waitKey(0) & 0xFF
                if confirm_key in (13, 10, ord("s")):
                    calib.save(out_path)
                    if preview_out is not None:
                        Path(preview_out).parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(preview_out), annotated)
                    if rectified_out is not None and rectified is not None:
                        Path(rectified_out).parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(rectified_out), rectified)
                    return calib
                if confirm_key == ord("r"):
                    selected.clear()
                    continue
                return None
    finally:
        cv2.destroyAllWindows()


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Guardex Stage 5 — Belt-Plane Perspective Calibration")
    parser.add_argument("--source", type=str, default="data/conveyor.mp4", help="Video file, camera index, or RTSP URL.")
    parser.add_argument("--target-width", type=int, default=640, help="Processed frame width (must match pipeline).")
    parser.add_argument(
        "--mode",
        choices=[CalibrationMode.HOMOGRAPHY_4PT.value, CalibrationMode.SCALE_2PT_APPROX.value],
        default=CalibrationMode.HOMOGRAPHY_4PT.value,
        help="Calibration mode: 4-point homography or approximate 2-point scale.",
    )
    parser.add_argument("--length-cm", type=float, default=None, help="Measured belt length in cm (P1->P2).")
    parser.add_argument("--width-cm", type=float, default=None, help="Measured belt width in cm (P2->P3).")
    parser.add_argument("--distance-cm", type=float, default=None, help="Measured distance in cm for 2-point mode.")
    parser.add_argument("--out", type=str, default="calibration.json", help="Output calibration JSON path.")
    parser.add_argument("--preview-out", type=str, default=None, help="Optional annotated grid preview PNG path.")
    parser.add_argument("--rectified-out", type=str, default=None, help="Optional bird's-eye rectified PNG path.")
    parser.add_argument(
        "--points",
        type=float,
        nargs="+",
        default=None,
        help="Non-interactive flat pixel coordinates (8 floats for 4-pt, 4 floats for 2-pt).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_cli_parser().parse_args(list(argv) if argv is not None else None)

    cfg = AppConfig()
    cfg.source.source = args.source
    cfg.source.target_width = args.target_width

    with FrameSource(cfg.source) as src:
        pkt = src.read()
        if pkt is None:
            raise RuntimeError(f"Could not read first frame from {mask_source_credentials(args.source)}")
        first_frame = pkt.frame

    non_inter_pts: list[Point2D] | None = None
    if args.points is not None:
        if len(args.points) % 2 != 0:
            raise CalibrationError("--points must contain an even number of floats (x1 y1 ...).")
        non_inter_pts = [(args.points[i], args.points[i + 1]) for i in range(0, len(args.points), 2)]

    calib = run_interactive_calibration(
        frame=first_frame,
        source_identity=args.source,
        mode=CalibrationMode(args.mode),
        out_path=args.out,
        length_cm=args.length_cm,
        width_cm=args.width_cm,
        distance_cm=args.distance_cm,
        non_interactive_points=non_inter_pts,
        preview_out=args.preview_out,
        rectified_out=args.rectified_out,
    )
    if calib is None:
        print("Calibration cancelled.")
        return 1
    print(f"Saved {calib.mode.value} calibration to {args.out} ({calib.speed_units.value})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
