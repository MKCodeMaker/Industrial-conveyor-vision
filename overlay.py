"""Visualization overlay and telemetry rendering module (Stage 8)."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from models import (
    BeltSpeedEstimate,
    BeltState,
    CountEvent,
    FramePacket,
    Point2D,
    ProcessedGeometry,
    SpeedEstimate,
    SpeedStatus,
    Track,
    TrackStatus,
)


def _format_bottle_label(
    track: Track,
    est: SpeedEstimate | None,
    is_counted: bool,
) -> tuple[str, str | None, tuple[int, int, int]]:
    """Build primary ID/speed label, optional relative-speed sublabel, and BGR color."""
    if is_counted:
        box_color = (0, 210, 0)
    elif track.status != TrackStatus.OBSERVED:
        box_color = (160, 160, 160)
    else:
        box_color = (0, 220, 255)

    tag = "*" if is_counted else ""
    pred_tag = " [P]" if track.status == TrackStatus.PREDICTED else ""

    if est is None or est.status == SpeedStatus.UNKNOWN or est.value is None:
        speed_txt = "UNK"
        if est is None or est.status == SpeedStatus.UNKNOWN:
            if track.status != TrackStatus.OBSERVED:
                box_color = (160, 160, 160)
    elif est.status == SpeedStatus.STALE:
        speed_txt = f"STALE({est.age_seconds:.1f}s)"
        box_color = (0, 140, 255)
    elif est.status == SpeedStatus.STATIONARY:
        held_txt = " HELD" if est.is_held else ""
        speed_txt = f"0.0 {est.units.value} STOP{held_txt}"
    else:
        approx_txt = "~" if "_approx_2pt" in est.reason else ""
        held_txt = " HELD" if est.is_held else ""
        speed_txt = f"{approx_txt}{est.value:.1f} {est.units.value}{held_txt}"

    primary = f"ID:{track.track_id}{tag}{pred_tag} {speed_txt}"
    rel_txt: str | None = None
    if est is not None and est.relative_to_belt is not None:
        rel_txt = f"rel:{est.relative_to_belt:+.1f}"
    return primary, rel_txt, box_color


def _draw_label_box(
    canvas: NDArray[np.uint8],
    text: str,
    org_x: int,
    org_y: int,
    bg_color: tuple[int, int, int],
    fg_color: tuple[int, int, int] = (20, 20, 20),
    font_scale: float = 0.40,
) -> None:
    """Draw a compact legible text badge clamped inside the frame."""
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    x0 = max(2, min(org_x, max(2, w - tw - 6)))
    y0 = max(th + 4, min(org_y, h - baseline - 4))
    cv2.rectangle(canvas, (x0 - 2, y0 - th - 2), (x0 + tw + 3, y0 + baseline + 2), bg_color, -1)
    cv2.putText(canvas, text, (x0, y0), font, font_scale, fg_color, 1, cv2.LINE_AA)


def draw_overlay(
    packet: FramePacket,
    geometry: ProcessedGeometry,
    tracks: list[Track],
    confirmed_count: int,
    uncertain_events: list[CountEvent] | Sequence[CountEvent],
    bottle_speeds: dict[int, SpeedEstimate],
    belt_speed: BeltSpeedEstimate,
    counted_track_ids: AbstractSet[int] | None = None,
    reverse_count: int = 0,
    flow_vectors: Sequence[tuple[Point2D, Point2D]] = (),
    processing_fps: float = 0.0,
    dropped_frames: int = 0,
    latency_ms: float = 0.0,
    frame_age_sec: float | None = None,
    calibration_mode: str = "uncalibrated",
    is_approximate_calib: bool = False,
    calibration_invalidated: bool = False,
    lighting_clahe_active: bool = False,
) -> NDArray[np.uint8]:
    """Render conveyor ROIs, tracks, speeds, counts, and system telemetry cleanly."""
    canvas = packet.frame.copy()
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    counted_ids = counted_track_ids if counted_track_ids is not None else set()

    # 1. Bottle counting ROI polygon (slate blue) and independent belt surface ROI (cyan).
    belt_poly = np.array(geometry.belt_polygon, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(canvas, [belt_poly], isClosed=True, color=(180, 140, 70), thickness=1)

    surf_poly = np.array(geometry.belt_surface_roi, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(canvas, [surf_poly], isClosed=True, color=(255, 220, 0), thickness=2)
    surf_x = int(round(min(p[0] for p in geometry.belt_surface_roi)))
    surf_y = int(round(max(p[1] for p in geometry.belt_surface_roi)))
    cv2.putText(
        canvas,
        "BELT ROI",
        (max(4, surf_x), min(h - 6, surf_y + 13)),
        font,
        0.38,
        (255, 220, 0),
        1,
        cv2.LINE_AA,
    )

    # 2. Accepted optical-flow inliers on the belt surface (if active).
    for p0, p1 in flow_vectors:
        pt0 = (int(round(p0[0])), int(round(p0[1])))
        pt1 = (int(round(p0[0] + (p1[0] - p0[0]) * 3.0)), int(round(p0[1] + (p1[1] - p0[1]) * 3.0)))
        cv2.circle(canvas, pt0, 2, (0, 255, 160), -1)
        cv2.arrowedLine(canvas, pt0, pt1, (0, 255, 160), 1, tipLength=0.35)

    # 3. Virtual counting line, dead-zone bounds, and forward arrow.
    nx, ny = geometry.line_normal
    dz = geometry.dead_zone_px
    ls = geometry.line_start
    le = geometry.line_end
    for sign in (-1.0, 1.0):
        d1 = (int(round(ls[0] + sign * dz * nx)), int(round(ls[1] + sign * dz * ny)))
        d2 = (int(round(le[0] + sign * dz * nx)), int(round(le[1] + sign * dz * ny)))
        cv2.line(canvas, d1, d2, (0, 140, 255), 1, cv2.LINE_AA)

    p_ls = (int(round(ls[0])), int(round(ls[1])))
    p_le = (int(round(le[0])), int(round(le[1])))
    cv2.line(canvas, p_ls, p_le, (255, 0, 220), 2, cv2.LINE_AA)
    mid_x = int(round(0.5 * (ls[0] + le[0])))
    mid_y = int(round(0.5 * (ls[1] + le[1])))
    arrow_end = (int(round(mid_x + nx * 24)), int(round(mid_y + ny * 24)))
    cv2.arrowedLine(canvas, (mid_x, mid_y), arrow_end, (255, 0, 220), 2, tipLength=0.35)

    # 4. Individual bottle bounding boxes and speed/status annotations.
    for trk in tracks:
        est = bottle_speeds.get(trk.track_id)
        is_counted = trk.track_id in counted_ids
        primary_lbl, rel_lbl, color = _format_bottle_label(trk, est, is_counted)
        x1, y1, x2, y2 = (int(round(v)) for v in trk.bbox.as_tuple())
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        _draw_label_box(canvas, primary_lbl, x1, max(62, y1 - 4), bg_color=color, font_scale=0.38)
        if rel_lbl is not None:
            _draw_label_box(
                canvas,
                rel_lbl,
                x1,
                min(h - 6, y2 + 13),
                bg_color=(35, 35, 40),
                fg_color=(220, 240, 255),
                font_scale=0.35,
            )

    # 5. Top HUD panel (translucent dark bar).
    panel_h = 62 if not (calibration_invalidated or belt_speed.calibration_invalidated) else 78
    overlay_bar = canvas.copy()
    cv2.rectangle(overlay_bar, (0, 0), (w, min(h, panel_h)), (18, 20, 26), -1)
    cv2.addWeighted(overlay_bar, 0.78, canvas, 0.22, 0.0, canvas)

    # Row 1: Counts + Calibration mode badge
    approx_tag = " [APPROX]" if is_approximate_calib else ""
    clahe_tag = " | CLAHE:ON" if lighting_clahe_active else ""
    row1 = (
        f"COUNT: {confirmed_count}  |  UNCERTAIN: {len(uncertain_events)}  |  REV: {reverse_count}  "
        f"|  CALIB: {calibration_mode}{approx_tag}{clahe_tag}"
    )
    cv2.putText(canvas, row1, (8, 17), font, 0.44, (240, 245, 250), 1, cv2.LINE_AA)

    # Row 2: Independent Belt Speed & Quality
    if belt_speed.state == BeltState.UNKNOWN or belt_speed.value is None:
        belt_color = (90, 120, 255)
        row2 = (
            f"BELT: UNKNOWN ({belt_speed.reason}) [{belt_speed.units.value}] "
            f"| q={belt_speed.confidence:.2f}"
        )
    else:
        if belt_speed.state == BeltState.STOPPED:
            belt_color = (70, 110, 255)
        elif belt_speed.state == BeltState.SLOW:
            belt_color = (0, 215, 255)
        else:
            belt_color = (80, 235, 110)
        b_approx = "~" if is_approximate_calib else ""
        row2 = (
            f"BELT: {b_approx}{belt_speed.value:.1f} {belt_speed.units.value} [{belt_speed.state.value.upper()}]  "
            f"m={belt_speed.method} q={belt_speed.confidence:.2f} inl={belt_speed.inlier_count}"
        )
    cv2.putText(canvas, row2, (8, 36), font, 0.44, belt_color, 1, cv2.LINE_AA)

    # Row 3: Throughput, latency, drops, age
    age_part = (
        f"  |  AGE: {frame_age_sec * 1000.0:.0f}ms"
        if (frame_age_sec is not None and np.isfinite(frame_age_sec))
        else ""
    )
    row3 = f"FPS: {processing_fps:.1f}  |  LAT: {latency_ms:.1f}ms  |  DROP: {dropped_frames}{age_part}"
    cv2.putText(canvas, row3, (8, 54), font, 0.42, (195, 210, 225), 1, cv2.LINE_AA)

    if calibration_invalidated or belt_speed.calibration_invalidated:
        cv2.putText(
            canvas,
            "WARNING: CAMERA MOTION DETECTED - CALIBRATION INVALIDATED (RECALIBRATE)",
            (8, 72),
            font,
            0.42,
            (60, 70, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas
