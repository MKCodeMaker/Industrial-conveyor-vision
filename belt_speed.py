"""Independent conveyor belt surface speed estimation (Stage 7).

Design Principles
-----------------
* Operates strictly on unenhanced `packet.raw_gray` inside `geometry.belt_surface_roi`,
  completely independent of bottle velocity (never substitutes bottle motion).
* Excludes padded active `Track` bounding boxes in BOTH the previous and current
  frames so moving or stationary bottles cannot contaminate belt surface motion.
* Primary method: sparse Lucas-Kanade optical flow (`goodFeaturesToTrack` +
  forward/backward `calcOpticalFlowPyrLK`), patch-support ROI boundary guard,
  separate homography endpoint transformation via `BeltCalibration`, cross-belt
  rejection, and median + MAD outlier rejection.
* Optional fallback: Hann-windowed `cv2.phaseCorrelate` ONLY on a sufficiently
  textured, unobstructed interior belt strip when sparse LK lacks features/inliers.
* State machine: confirms `BeltState.STOPPED` (`0.0`) only after repeated
  high-quality near-zero surface displacement persists for `stop_dwell_seconds`.
  Textureless, occluded, or failed tracking immediately emits `BeltState.UNKNOWN`
  (`value=None`), never `0.0`.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from calibration import BeltCalibration, CalibrationError, CalibrationMode
from config import BeltSpeedConfig
from models import (
    BeltSpeedEstimate,
    BeltState,
    BoundingBox,
    DiscontinuityReason,
    FramePacket,
    Point2D,
    ProcessedGeometry,
    SpeedUnits,
    Track,
)

logger = logging.getLogger(__name__)


def _normalize_dir(vec: Point2D) -> Point2D:
    dx, dy = float(vec[0]), float(vec[1])
    if not (math.isfinite(dx) and math.isfinite(dy)):
        raise ValueError(f"Non-finite belt direction: {vec!r}")
    norm = math.hypot(dx, dy)
    if norm <= 1e-9:
        raise ValueError("Belt direction must be non-zero.")
    return (dx / norm, dy / norm)


def _calibration_signature(
    calib: BeltCalibration | None, direction: Point2D, geom: ProcessedGeometry
) -> tuple[Any, ...]:
    geom_sig = (
        geom.width,
        geom.height,
        tuple((round(p[0], 3), round(p[1], 3)) for p in geom.belt_surface_roi),
        tuple(round(v, 6) for v in direction),
    )
    if calib is None:
        return ("none", geom_sig)
    pts = tuple((round(p[0], 4), round(p[1], 4)) for p in calib.pixel_points)
    h_tuple = (
        tuple(round(float(v), 8) for v in calib.homography.ravel())
        if calib.homography is not None
        else None
    )
    return (
        calib.mode.value,
        calib.speed_units.value,
        calib.processed_size,
        tuple(round(v, 6) for v in calib.world_belt_direction),
        calib.source_identity,
        calib.viewpoint_fingerprint,
        calib.coordinate_convention,
        pts,
        calib.length_cm,
        calib.width_cm,
        calib.distance_cm,
        calib.scale_cm_per_px,
        h_tuple,
        geom_sig,
    )


class BeltSpeedEstimator:
    """Independent conveyor surface velocity estimator via masked optical flow."""

    def __init__(
        self,
        config: BeltSpeedConfig,
        geometry: ProcessedGeometry,
        calibration: BeltCalibration | None = None,
    ) -> None:
        self.config = config
        self.geometry = geometry
        self._calibration: BeltCalibration | None = calibration
        self._belt_direction: Point2D = (
            _normalize_dir(calibration.world_belt_direction)
            if calibration is not None
            else _normalize_dir(geometry.forward_direction)
        )
        self._units: SpeedUnits = (
            calibration.speed_units if calibration is not None else SpeedUnits.PX_PER_S
        )
        self._calib_sig = _calibration_signature(calibration, self._belt_direction, geometry)

        self._base_roi_mask: NDArray[np.uint8] = self._build_roi_mask(geometry)
        self._roi_area_px: int = max(1, int(cv2.countNonZero(self._base_roi_mask)))
        self._feature_support_mask: NDArray[np.uint8] = self._build_support_mask(
            self._base_roi_mask
        )
        self._static_scene_mask: NDArray[np.uint8] = self._build_static_scene_mask(geometry)
        self._phase_crop_bounds: tuple[int, int, int, int] = self._compute_interior_crop(
            self._base_roi_mask
        )
        self._calibration_invalidated: bool = False

        # Temporal frame state (bounded to 1 previous grayscale image + mask).
        self._prev_gray: NDArray[np.uint8] | None = None
        self._prev_mask: NDArray[np.uint8] | None = None
        self._prev_boxes: list[BoundingBox] = []
        self._prev_timestamp: float | None = None

        # Smoothed state machine.
        self._ema_speed: float | None = None
        self._state: BeltState = BeltState.UNKNOWN
        self._stop_candidate_since: float | None = None
        self._last_valid_ts: float | None = None
        self._last_estimate: BeltSpeedEstimate | None = None
        self._last_flow_vectors: list[tuple[Point2D, Point2D]] = []
        self._lk_count: int = 0
        self._phase_count: int = 0
        self._unknown_count: int = 0

    @property
    def units(self) -> SpeedUnits:
        return self._units

    @property
    def belt_direction(self) -> Point2D:
        return self._belt_direction

    @property
    def calibration_id(self) -> str:
        if self._calibration is None:
            return f"{hash(('none', self._belt_direction))}"
        # Keep consistent calibration signature contract with speed.py when paired.
        pts = tuple((round(float(p[0]), 4), round(float(p[1]), 4)) for p in self._calibration.pixel_points)
        h_tuple = (
            tuple(round(float(v), 8) for v in self._calibration.homography.ravel())
            if self._calibration.homography is not None
            else None
        )
        sig = (
            self._calibration.mode.value,
            self._calibration.speed_units.value,
            tuple(self._calibration.processed_size),
            tuple(round(v, 6) for v in self._calibration.world_belt_direction),
            self._calibration.source_identity,
            self._calibration.viewpoint_fingerprint,
            self._calibration.coordinate_convention,
            pts,
            self._calibration.length_cm,
            self._calibration.width_cm,
            self._calibration.distance_cm,
            self._calibration.scale_cm_per_px,
            h_tuple,
        )
        return f"{hash(sig)}"

    @property
    def last_flow_vectors(self) -> list[tuple[Point2D, Point2D]]:
        return list(self._last_flow_vectors)

    @property
    def method_counts(self) -> dict[str, int]:
        return {
            "lk_flow": self._lk_count,
            "phase_corr": self._phase_count,
            "unknown": self._unknown_count,
        }

    @staticmethod
    def _build_roi_mask(geometry: ProcessedGeometry) -> NDArray[np.uint8]:
        mask = np.zeros((geometry.height, geometry.width), dtype=np.uint8)
        poly = np.array(geometry.belt_surface_roi, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [poly], 255)
        return mask

    def _lk_patch_radius(self) -> int:
        return (self.config.lk_win_size // 2) * (1 << self.config.lk_max_level)

    def _build_support_mask(self, base_mask: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Erode ROI mask so LK patch & pyramid support avoid stationary rail and box borders."""
        radius = self._lk_patch_radius()
        if radius <= 0:
            return base_mask.copy()
        ksize = 2 * radius + 1
        kernel = np.ones((ksize, ksize), dtype=np.uint8)
        return cv2.erode(base_mask, kernel)

    def _build_static_scene_mask(self, geometry: ProcessedGeometry) -> NDArray[np.uint8]:
        """Build static scene reference mask strictly outside belt polygon & flow ROI."""
        dynamic_mask = np.zeros((geometry.height, geometry.width), dtype=np.uint8)
        belt_poly = np.array(geometry.belt_polygon, dtype=np.int32).reshape((-1, 1, 2))
        roi_poly = np.array(geometry.belt_surface_roi, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(dynamic_mask, [belt_poly], 255)
        cv2.fillPoly(dynamic_mask, [roi_poly], 255)
        margin = max(6, self.config.box_exclusion_padding_px + self._lk_patch_radius())
        kernel = np.ones((2 * margin + 1, 2 * margin + 1), dtype=np.uint8)
        dilated = cv2.dilate(dynamic_mask, kernel)
        return cv2.bitwise_not(dilated)

    @staticmethod
    def _compute_interior_crop(base_mask: NDArray[np.uint8]) -> tuple[int, int, int, int]:
        ys, xs = np.where(base_mask > 0)
        if len(ys) == 0:
            return (0, 0, 0, 0)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        # Trim 2 px border inside polygon to avoid edge/rail pixels in phase correlation.
        if y1 - y0 >= 12:
            y0 += 2
            y1 -= 2
        if x1 - x0 >= 16:
            x0 += 2
            x1 -= 2
        return (x0, y0, x1, y1)

    def reset(self) -> None:
        """Reset optical-flow frame history and belt motion state."""
        self._prev_gray = None
        self._prev_mask = None
        self._prev_boxes = []
        self._prev_timestamp = None
        self._ema_speed = None
        self._state = BeltState.UNKNOWN
        self._stop_candidate_since = None
        self._last_valid_ts = None
        self._last_estimate = None
        self._last_flow_vectors = []

    def update_geometry(self, geometry: ProcessedGeometry) -> None:
        """Rebuild ROI masks and reset history after resolution/geometry change."""
        self.geometry = geometry
        if self._calibration is None:
            self._belt_direction = _normalize_dir(geometry.forward_direction)
        self._base_roi_mask = self._build_roi_mask(geometry)
        self._roi_area_px = max(1, int(cv2.countNonZero(self._base_roi_mask)))
        self._feature_support_mask = self._build_support_mask(self._base_roi_mask)
        self._static_scene_mask = self._build_static_scene_mask(geometry)
        self._phase_crop_bounds = self._compute_interior_crop(self._base_roi_mask)
        self._calib_sig = _calibration_signature(self._calibration, self._belt_direction, geometry)
        self._calibration_invalidated = False
        self.reset()

    def set_calibration(self, calibration: BeltCalibration | None) -> None:
        """Update active calibration and reset history if transformation or units changed."""
        new_dir = (
            _normalize_dir(calibration.world_belt_direction)
            if calibration is not None
            else _normalize_dir(self.geometry.forward_direction)
        )
        new_sig = _calibration_signature(calibration, new_dir, self.geometry)
        self._calibration = calibration
        self._belt_direction = new_dir
        self._units = calibration.speed_units if calibration is not None else SpeedUnits.PX_PER_S
        was_invalidated = self._calibration_invalidated
        self._calibration_invalidated = False
        if was_invalidated or new_sig != self._calib_sig:
            self._calib_sig = new_sig
            self.reset()

    def _thresholds(self) -> tuple[float, float, float, float]:
        if self._units == SpeedUnits.CM_PER_S:
            return (
                self.config.stop_threshold_cm_s,
                self.config.moving_threshold_cm_s,
                self.config.slow_threshold_cm_s,
                self.config.max_plausible_speed_cm_s,
            )
        return (
            self.config.stop_threshold_px_s,
            self.config.moving_threshold_px_s,
            self.config.slow_threshold_px_s,
            self.config.max_plausible_speed_px_s,
        )

    def _build_unoccluded_mask(
        self, base_mask: NDArray[np.uint8], boxes: Sequence[BoundingBox]
    ) -> NDArray[np.uint8]:
        mask = base_mask.copy()
        h, w = mask.shape[:2]
        pad = self.config.box_exclusion_padding_px
        for box in boxes:
            x1 = max(0, int(math.floor(box.x1)) - pad)
            y1 = max(0, int(math.floor(box.y1)) - pad)
            x2 = min(w, int(math.ceil(box.x2)) + pad)
            y2 = min(h, int(math.ceil(box.y2)) + pad)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 0
        return mask

    def _endpoints_to_world(
        self, p_prev: Point2D, p_curr: Point2D
    ) -> tuple[Point2D, Point2D] | None:
        if self._calibration is None or self._calibration.mode == CalibrationMode.UNCALIBRATED:
            return p_prev, p_curr

        if self._calibration.mode == CalibrationMode.HOMOGRAPHY_4PT:
            if not (
                self._calibration.is_inside_calibrated_region(p_prev)
                and self._calibration.is_inside_calibrated_region(p_curr)
            ):
                return None

        try:
            w_prev, w_curr, _ = self._calibration.transform_displacement_endpoints(p_prev, p_curr)
        except CalibrationError:
            return None
        if not (
            math.isfinite(w_prev[0])
            and math.isfinite(w_prev[1])
            and math.isfinite(w_curr[0])
            and math.isfinite(w_curr[1])
        ):
            return None
        return w_prev, w_curr

    def _estimate_lk_flow(
        self,
        prev_gray: NDArray[np.uint8],
        curr_gray: NDArray[np.uint8],
        prev_support_mask: NDArray[np.uint8],
        curr_support_mask: NDArray[np.uint8],
        dt: float,
    ) -> tuple[float | None, int, float, str]:
        """Sparse LK optical flow with full patch/pyramid support exclusion, FB consistency, and MAD rejection."""
        combined_support_mask = cv2.bitwise_and(prev_support_mask, curr_support_mask)
        if cv2.countNonZero(combined_support_mask) < 25:
            return None, 0, 0.0, "insufficient_unoccluded_support"

        _, std_arr = cv2.meanStdDev(prev_gray, mask=combined_support_mask)
        if float(std_arr[0, 0]) < self.config.min_texture_std:
            return None, 0, 0.0, "insufficient_belt_texture"

        pts_prev = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=self.config.max_features,
            qualityLevel=self.config.gftt_quality_level,
            minDistance=self.config.min_feature_distance_px,
            mask=combined_support_mask,
        )
        if pts_prev is None or len(pts_prev) < self.config.min_features:
            return None, 0, 0.0, "insufficient_features"

        win = (self.config.lk_win_size, self.config.lk_win_size)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
        pts_curr, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            pts_prev,
            None,
            winSize=win,
            maxLevel=self.config.lk_max_level,
            criteria=criteria,
        )
        if pts_curr is None or st_fwd is None:
            return None, 0, 0.0, "lk_forward_failed"

        pts_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray,
            prev_gray,
            pts_curr,
            None,
            winSize=win,
            maxLevel=self.config.lk_max_level,
            criteria=criteria,
        )
        if pts_back is None or st_bwd is None:
            return None, 0, 0.0, "lk_backward_failed"

        h, w = curr_gray.shape[:2]
        _, _, _, max_plausible = self._thresholds()
        dx_dir, dy_dir = self._belt_direction

        candidates: list[tuple[float, Point2D, Point2D]] = []
        for idx in range(len(pts_prev)):
            if st_fwd[idx, 0] != 1 or st_bwd[idx, 0] != 1:
                continue
            p0x, p0y = float(pts_prev[idx, 0, 0]), float(pts_prev[idx, 0, 1])
            p1x, p1y = float(pts_curr[idx, 0, 0]), float(pts_curr[idx, 0, 1])
            pbx, pby = float(pts_back[idx, 0, 0]), float(pts_back[idx, 0, 1])

            if not all(math.isfinite(v) for v in (p0x, p0y, p1x, p1y, pbx, pby)):
                continue
            if math.hypot(pbx - p0x, pby - p0y) > self.config.fb_error_max_px:
                continue

            ix0, iy0 = int(round(p0x)), int(round(p0y))
            ix1, iy1 = int(round(p1x)), int(round(p1y))
            if ix0 < 0 or ix0 >= w or iy0 < 0 or iy0 >= h or prev_support_mask[iy0, ix0] == 0:
                continue
            if ix1 < 0 or ix1 >= w or iy1 < 0 or iy1 >= h or curr_support_mask[iy1, ix1] == 0:
                continue

            w_pair = self._endpoints_to_world((p0x, p0y), (p1x, p1y))
            if w_pair is None:
                continue
            w0, w1 = w_pair
            dwx, dwy = w1[0] - w0[0], w1[1] - w0[1]
            d_along = dwx * dx_dir + dwy * dy_dir
            d_cross = -dwx * dy_dir + dwy * dx_dir

            vel_along = d_along / dt
            if abs(vel_along) > max_plausible:
                continue

            # Reject vectors dominated by cross-belt jitter/contamination.
            cross_tol = 1.5 if self._units == SpeedUnits.PX_PER_S else 0.5
            if abs(d_cross) > max(cross_tol, self.config.max_cross_belt_ratio * abs(d_along)):
                continue

            candidates.append((vel_along, (p0x, p0y), (p1x, p1y)))

        if len(candidates) < self.config.min_inliers:
            return None, len(candidates), 0.0, "insufficient_valid_flow_vectors"

        vels = np.array([c[0] for c in candidates], dtype=np.float64)
        med = float(np.median(vels))
        abs_dev = np.abs(vels - med)
        mad = float(np.median(abs_dev))
        sigma_mad = 1.4826 * mad
        tol = (
            self.config.mad_z_threshold * sigma_mad
            if sigma_mad > 1e-4
            else (1.0 if self._units == SpeedUnits.PX_PER_S else 0.3)
        )

        inliers = [c for c in candidates if abs(c[0] - med) <= tol]
        if len(inliers) < self.config.min_inliers:
            return None, len(inliers), 0.0, "insufficient_mad_inliers"

        self._last_flow_vectors = [(c[1], c[2]) for c in inliers]
        inlier_vels = np.array([c[0] for c in inliers], dtype=np.float64)
        v_agg = float(np.median(inlier_vels))
        inlier_ratio = len(inliers) / float(max(1, len(pts_prev)))
        spread = float(np.std(inlier_vels))
        spread_scale = 8.0 if self._units == SpeedUnits.PX_PER_S else 2.5
        conf = max(
            0.0,
            min(1.0, 0.55 * min(1.0, len(inliers) / float(self.config.min_features)) + 0.25 * inlier_ratio + 0.20 / (1.0 + (spread / spread_scale) ** 2)),
        )
        return v_agg, len(inliers), conf, "ok"

    def _estimate_phase_correlation(
        self,
        prev_gray: NDArray[np.uint8],
        curr_gray: NDArray[np.uint8],
        boxes_prev: Sequence[BoundingBox],
        boxes_curr: Sequence[BoundingBox],
        dt: float,
    ) -> tuple[float | None, float, str]:
        """Fallback phase correlation strictly on unobstructed textured belt strip."""
        x0, y0, x1, y1 = self._phase_crop_bounds
        if (x1 - x0) < 48 or (y1 - y0) < 8:
            return None, 0.0, "phase_roi_too_small"

        # Exclude horizontal intervals occupied by padded boxes in prev OR curr frame so
        # stationary masks or bottle bodies cannot bias phase correlation.
        pad = self.config.box_exclusion_padding_px
        occupied = np.zeros(x1 - x0, dtype=bool)
        for box in list(boxes_prev) + list(boxes_curr):
            if box.y2 + pad <= y0 or box.y1 - pad >= y1:
                continue
            bx0 = max(0, int(math.floor(box.x1)) - pad - x0)
            bx1 = min(x1 - x0, int(math.ceil(box.x2)) + pad - x0)
            if bx1 > bx0:
                occupied[bx0:bx1] = True

        # Find longest unobstructed horizontal segment inside the interior strip.
        best_len = 0
        best_span: tuple[int, int] | None = None
        cur_start: int | None = None
        for idx, is_occ in enumerate(occupied):
            if not is_occ and cur_start is None:
                cur_start = idx
            elif is_occ and cur_start is not None:
                if idx - cur_start > best_len:
                    best_len = idx - cur_start
                    best_span = (cur_start, idx)
                cur_start = None
        if cur_start is not None and (len(occupied) - cur_start) > best_len:
            best_len = len(occupied) - cur_start
            best_span = (cur_start, len(occupied))

        if best_span is None or best_len < 48:
            return None, 0.0, "phase_roi_occluded"

        cx0 = x0 + best_span[0]
        cx1 = x0 + best_span[1]
        crop_prev = prev_gray[y0:y1, cx0:cx1]
        crop_curr = curr_gray[y0:y1, cx0:cx1]

        if float(np.std(crop_prev)) < self.config.min_texture_std or float(np.std(crop_curr)) < self.config.min_texture_std:
            return None, 0.0, "phase_insufficient_texture"

        hann = cv2.createHanningWindow((cx1 - cx0, y1 - y0), cv2.CV_64F)
        shift, response = cv2.phaseCorrelate(
            crop_prev.astype(np.float64),
            crop_curr.astype(np.float64),
            window=hann,
        )
        if not (math.isfinite(response) and response >= self.config.phase_corr_min_response):
            return None, 0.0, "phase_low_response"

        sx, sy = float(shift[0]), float(shift[1])
        if not (math.isfinite(sx) and math.isfinite(sy)):
            return None, 0.0, "phase_non_finite_shift"

        # Reject ambiguous shifts near window size boundaries.
        crop_w = cx1 - cx0
        crop_h = y1 - y0
        if abs(sx) > 0.35 * crop_w or abs(sy) > 0.45 * crop_h:
            return None, 0.0, "phase_ambiguous_shift"

        # Periodic texture & false-peak rejection via normalized cross-correlation (self + cross).
        mx = max(12, crop_w // 4)
        my = 2 if crop_h >= 12 else 0
        if (crop_w - 2 * mx) >= 16 and (crop_h - 2 * my) >= 6:
            tmpl = crop_prev[my : crop_h - my, mx : crop_w - mx]
            self_ncc = cv2.matchTemplate(crop_prev, tmpl, cv2.TM_CCOEFF_NORMED)
            cross_ncc = cv2.matchTemplate(crop_curr, tmpl, cv2.TM_CCOEFF_NORMED)

            sh_h, sh_w = self_ncc.shape
            c_peak = float(np.max(cross_ncc))
            if not math.isfinite(c_peak) or c_peak < self.config.phase_corr_min_ncc:
                return None, 0.0, "phase_low_ncc"

            # Mask primary peak neighborhood (+/- 5 px horizontally, +/- 2 px vertically) in both maps.
            cy0, cx0_idx = np.unravel_index(int(np.argmax(cross_ncc)), cross_ncc.shape)
            cross_masked = cross_ncc.copy()
            cross_masked[
                max(0, int(cy0) - 2) : min(sh_h, int(cy0) + 3),
                max(0, int(cx0_idx) - 5) : min(sh_w, int(cx0_idx) + 6),
            ] = -1.0
            c_second = float(np.max(cross_masked))

            self_masked = self_ncc.copy()
            self_masked[
                max(0, my - 2) : min(sh_h, my + 3),
                max(0, mx - 5) : min(sh_w, mx + 6),
            ] = -1.0
            s_second = float(np.max(self_masked))

            if (
                s_second >= self.config.phase_corr_max_periodic_ratio
                or (c_second / max(c_peak, 1e-6)) >= self.config.phase_corr_max_periodic_ratio
            ):
                return None, 0.0, "phase_periodic_ambiguous"

        center_px = (0.5 * (cx0 + cx1), 0.5 * (y0 + y1))
        shifted_px = (center_px[0] + sx, center_px[1] + sy)
        w_pair = self._endpoints_to_world(center_px, shifted_px)
        if w_pair is None:
            return None, 0.0, "phase_outside_calibration"

        w0, w1 = w_pair
        dwx, dwy = w1[0] - w0[0], w1[1] - w0[1]
        dx_dir, dy_dir = self._belt_direction
        d_along = dwx * dx_dir + dwy * dy_dir
        d_cross = -dwx * dy_dir + dwy * dx_dir

        _, _, _, max_plausible = self._thresholds()
        vel = d_along / dt
        if abs(vel) > max_plausible:
            return None, 0.0, "phase_implausible_speed"

        cross_tol = 1.5 if self._units == SpeedUnits.PX_PER_S else 0.5
        if abs(d_cross) > max(cross_tol, self.config.max_cross_belt_ratio * abs(d_along)):
            return None, 0.0, "phase_excessive_cross_shift"

        conf = max(0.0, min(0.85, float(response)))
        return vel, conf, "ok_phase_corr"

    def _detect_camera_motion(
        self,
        prev_gray: NDArray[np.uint8],
        curr_gray: NDArray[np.uint8],
        boxes_prev: Sequence[BoundingBox],
        boxes_curr: Sequence[BoundingBox],
    ) -> tuple[bool, float, int]:
        """Conservatively detect coherent camera motion from stationary scene exterior."""
        static_mask = self._build_unoccluded_mask(self._static_scene_mask, list(boxes_prev) + list(boxes_curr))
        static_mask = self._build_support_mask(static_mask)
        if cv2.countNonZero(static_mask) < 100:
            return False, 0.0, 0
        _, std_arr = cv2.meanStdDev(prev_gray, mask=static_mask)
        if float(std_arr[0, 0]) < self.config.min_texture_std:
            return False, 0.0, 0

        pts_prev = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=40,
            qualityLevel=self.config.gftt_quality_level,
            minDistance=max(8.0, self.config.min_feature_distance_px),
            mask=static_mask,
        )
        if pts_prev is None or len(pts_prev) < self.config.min_static_features:
            return False, 0.0, 0

        cam_win = (max(15, self.config.lk_win_size), max(15, self.config.lk_win_size))
        cam_levels = max(3, self.config.lk_max_level)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
        pts_curr, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, pts_prev, None, winSize=cam_win, maxLevel=cam_levels, criteria=criteria
        )
        if pts_curr is None or st_fwd is None:
            return False, 0.0, 0
        pts_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, prev_gray, pts_curr, None, winSize=cam_win, maxLevel=cam_levels, criteria=criteria
        )
        if pts_back is None or st_bwd is None:
            return False, 0.0, 0

        h, w = curr_gray.shape[:2]
        vecs: list[tuple[float, float]] = []
        for idx in range(len(pts_prev)):
            if st_fwd[idx, 0] != 1 or st_bwd[idx, 0] != 1:
                continue
            p0x, p0y = float(pts_prev[idx, 0, 0]), float(pts_prev[idx, 0, 1])
            p1x, p1y = float(pts_curr[idx, 0, 0]), float(pts_curr[idx, 0, 1])
            pbx, pby = float(pts_back[idx, 0, 0]), float(pts_back[idx, 0, 1])
            if not all(math.isfinite(v) for v in (p0x, p0y, p1x, p1y, pbx, pby)):
                continue
            if math.hypot(pbx - p0x, pby - p0y) > self.config.fb_error_max_px:
                continue
            ix1, iy1 = int(round(p1x)), int(round(p1y))
            if ix1 < 0 or ix1 >= w or iy1 < 0 or iy1 >= h:
                continue
            if self._static_scene_mask[iy1, ix1] == 0:
                continue
            vecs.append((p1x - p0x, p1y - p0y))

        min_inliers = max(4, self.config.min_static_features - 2)
        if len(vecs) < min_inliers:
            return False, 0.0, len(vecs)

        arr = np.array(vecs, dtype=np.float64)
        med_dx = float(np.median(arr[:, 0]))
        med_dy = float(np.median(arr[:, 1]))
        resid = np.hypot(arr[:, 0] - med_dx, arr[:, 1] - med_dy)
        mad_r = float(np.median(resid))
        sigma_r = 1.4826 * mad_r
        inliers = int(np.sum(resid <= max(1.0, 3.0 * sigma_r)))
        inlier_ratio = inliers / float(len(pts_prev))
        shift_mag = math.hypot(med_dx, med_dy)

        if (
            inliers >= min_inliers
            and inlier_ratio >= 0.60
            and sigma_r <= 1.2
            and shift_mag >= self.config.camera_shift_threshold_px
        ):
            return True, shift_mag, inliers
        return False, shift_mag, inliers

    def _unknown_estimate(
        self,
        reason: str,
        timestamp: float | None,
        camera_motion_detected: bool = False,
        calibration_invalidated: bool = False,
    ) -> BeltSpeedEstimate:
        self._unknown_count += 1
        self._stop_candidate_since = None
        self._last_flow_vectors = []
        age = (
            max(0.0, timestamp - self._last_valid_ts)
            if (timestamp is not None and math.isfinite(timestamp) and self._last_valid_ts is not None and timestamp >= self._last_valid_ts)
            else 0.0
        )
        est = BeltSpeedEstimate(
            value=None,
            units=self._units,
            state=BeltState.UNKNOWN,
            confidence=0.0,
            age_seconds=age,
            inlier_count=0,
            method="none",
            reason=reason,
            axis=self._belt_direction,
            calibration_id=self.calibration_id,
            timestamp=timestamp if (timestamp is not None and math.isfinite(timestamp)) else None,
            camera_motion_detected=camera_motion_detected,
            calibration_invalidated=calibration_invalidated,
        )
        self._state = BeltState.UNKNOWN
        self._last_estimate = est
        return est

    def update(
        self,
        packet: FramePacket,
        tracks: Sequence[Track] | None = None,
    ) -> BeltSpeedEstimate:
        """Estimate independent conveyor surface velocity for `packet`."""
        ts = packet.timestamp
        if not math.isfinite(ts):
            return self._unknown_estimate("non_finite_timestamp", None)

        gray = (
            packet.raw_gray
            if packet.raw_gray is not None
            else cv2.cvtColor(packet.frame, cv2.COLOR_BGR2GRAY)
        )
        if gray.shape[0] != self.geometry.height or gray.shape[1] != self.geometry.width:
            raise ValueError(
                f"Frame gray resolution {(gray.shape[1], gray.shape[0])} does not match geometry "
                f"{(self.geometry.width, self.geometry.height)}."
            )

        active_boxes = [trk.bbox for trk in (tracks or ())]

        # Check reset conditions: discontinuity, sudden lighting jump, or calibration scene mismatch.
        if packet.discontinuity and packet.discontinuity_reason != DiscontinuityReason.STREAM_START:
            self.reset()
            self._prev_gray = gray.copy()
            self._prev_boxes = active_boxes
            self._prev_mask = self._build_unoccluded_mask(self._base_roi_mask, active_boxes)
            self._prev_timestamp = ts
            return self._unknown_estimate(f"reset_{packet.discontinuity_reason.value}", ts)

        if packet.lighting_jump:
            self.reset()
            self._prev_gray = gray.copy()
            self._prev_boxes = active_boxes
            self._prev_mask = self._build_unoccluded_mask(self._base_roi_mask, active_boxes)
            self._prev_timestamp = ts
            return self._unknown_estimate("reset_lighting_jump", ts)

        if self._calibration_invalidated:
            self._prev_gray = gray.copy()
            self._prev_mask = self._build_unoccluded_mask(self._base_roi_mask, active_boxes)
            self._prev_boxes = active_boxes
            self._prev_timestamp = ts
            return self._unknown_estimate(
                "calibration_invalidated_camera_motion",
                ts,
                camera_motion_detected=False,
                calibration_invalidated=True,
            )

        if self._calibration is not None and self._calibration.mode != CalibrationMode.UNCALIBRATED:
            ok, reason = self._calibration.check_compatibility(
                processed_size=(self.geometry.width, self.geometry.height)
            )
            if not ok:
                self.reset()
                self._calibration_invalidated = True
                return self._unknown_estimate(
                    f"calibration_incompatible:{reason}",
                    ts,
                    camera_motion_detected=False,
                    calibration_invalidated=True,
                )

        curr_mask = self._build_unoccluded_mask(self._base_roi_mask, active_boxes)

        if self._prev_gray is None or self._prev_timestamp is None or self._prev_mask is None:
            self._prev_gray = gray.copy()
            self._prev_mask = curr_mask
            self._prev_boxes = active_boxes
            self._prev_timestamp = ts
            return self._unknown_estimate("initializing_first_frame", ts)

        dt = ts - self._prev_timestamp
        if dt <= 1e-6:
            # Duplicate or backward timestamp: do not update prev frame or dwell timer.
            return self._unknown_estimate("non_increasing_timestamp", ts)

        if dt > self.config.stale_after_seconds:
            self.reset()
            self._prev_gray = gray.copy()
            self._prev_mask = curr_mask
            self._prev_boxes = active_boxes
            self._prev_timestamp = ts
            return self._unknown_estimate("reset_timestamp_gap", ts)

        # Evaluate conservative camera motion from stationary external scene landmarks.
        cam_moved, cam_shift, cam_inliers = self._detect_camera_motion(
            self._prev_gray, gray, self._prev_boxes, active_boxes
        )
        if cam_moved:
            self.reset()
            if self._calibration is not None and self._calibration.mode != CalibrationMode.UNCALIBRATED:
                self._calibration_invalidated = True
            self._prev_gray = gray.copy()
            self._prev_mask = curr_mask
            self._prev_boxes = active_boxes
            self._prev_timestamp = ts
            return self._unknown_estimate(
                f"camera_motion_detected:shift={cam_shift:.2f}px,inliers={cam_inliers}",
                ts,
                camera_motion_detected=True,
                calibration_invalidated=self._calibration_invalidated,
            )

        # Evaluate unoccluded area in BOTH previous and current frames, and build eroded
        # patch/pyramid support masks so rails and occluded borders never enter LK support.
        combined_valid_mask = cv2.bitwise_and(self._prev_mask, curr_mask)
        unoccluded_frac = cv2.countNonZero(combined_valid_mask) / float(self._roi_area_px)
        prev_support_mask = self._build_support_mask(self._prev_mask)
        curr_support_mask = self._build_support_mask(curr_mask)

        prev_gray = self._prev_gray
        prev_boxes = self._prev_boxes

        # Advance previous frame buffer after capturing references for current measurement.
        self._prev_gray = gray.copy()
        self._prev_mask = curr_mask
        self._prev_boxes = active_boxes
        self._prev_timestamp = ts

        if unoccluded_frac < self.config.min_unoccluded_fraction:
            return self._unknown_estimate("belt_roi_heavily_occluded", ts)

        v_raw, inliers, conf, lk_reason = self._estimate_lk_flow(
            prev_gray, gray, prev_support_mask, curr_support_mask, dt
        )
        method = "lk_flow"
        reason = lk_reason

        if v_raw is None:
            self._last_flow_vectors = []
            # Only attempt phase correlation when LK failed (and strip is textured/unobstructed).
            v_pc, conf_pc, pc_reason = self._estimate_phase_correlation(
                prev_gray, gray, prev_boxes, active_boxes, dt
            )
            if v_pc is not None:
                v_raw = v_pc
                inliers = 1
                conf = conf_pc
                method = "phase_corr"
                reason = pc_reason
            else:
                return self._unknown_estimate(f"{lk_reason}|{pc_reason}", ts)

        if method == "lk_flow":
            self._lk_count += 1
        else:
            self._phase_count += 1

        stop_thresh, moving_thresh, slow_thresh, _ = self._thresholds()

        # State machine & stop dwell confirmation (only on high-quality valid measurements).
        if self._state == BeltState.STOPPED:
            if abs(v_raw) >= moving_thresh:
                self._ema_speed = v_raw
                self._stop_candidate_since = None
                self._state = BeltState.SLOW if abs(v_raw) < slow_thresh else BeltState.MOVING
            else:
                self._ema_speed = 0.0
                self._state = BeltState.STOPPED
        else:
            if abs(v_raw) <= stop_thresh:
                if self._stop_candidate_since is None:
                    self._stop_candidate_since = ts
                if (ts - self._stop_candidate_since) >= self.config.stop_dwell_seconds:
                    self._state = BeltState.STOPPED
                    self._ema_speed = 0.0
                else:
                    alpha = self.config.ema_alpha
                    self._ema_speed = (
                        v_raw if self._ema_speed is None else alpha * v_raw + (1.0 - alpha) * self._ema_speed
                    )
                    self._state = BeltState.SLOW
            else:
                self._stop_candidate_since = None
                alpha = self.config.ema_alpha
                self._ema_speed = (
                    v_raw if self._ema_speed is None else alpha * v_raw + (1.0 - alpha) * self._ema_speed
                )
                self._state = (
                    BeltState.SLOW if abs(self._ema_speed) < slow_thresh else BeltState.MOVING
                )

        val = 0.0 if self._state == BeltState.STOPPED else float(self._ema_speed)  # type: ignore[arg-type]
        self._last_valid_ts = ts
        est = BeltSpeedEstimate(
            value=val,
            units=self._units,
            state=self._state,
            confidence=conf,
            age_seconds=0.0,
            inlier_count=inliers,
            method=method,
            reason=reason if self._state != BeltState.STOPPED else f"{reason}_stopped_dwell",
            axis=self._belt_direction,
            calibration_id=self.calibration_id,
            timestamp=ts,
        )
        self._last_estimate = est
        return est
