"""Multi-clip evaluation runner, imgsz sweep, and fine-tuning gate (Stage 10)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import platform
import tempfile
from typing import Any, Callable

import cv2
import numpy as np
import psutil
import torch

from calibration import BeltCalibration
from config import AppConfig, load_config
from detector import BottleDetectorTracker, DetectorMetrics
from export_model import _prepare_warmed_detector_factory
from main import run_pipeline
from models import (
    BoundingBox,
    FramePacket,
    ProcessedGeometry,
    Track,
    TrackStatus,
)
from verify_stages_1_4 import match_events_to_ground_truth

logger = logging.getLogger(__name__)


@dataclass
class _FixtureSpec:
    """Self-contained synthetic video + exact independent ground-truth specification."""

    video_path: Path
    cli_overrides: list[str]
    gt_crossings_sec: list[float]
    stop_intervals_sec: list[tuple[float, float]]
    track_generator: Callable[[FramePacket], list[Track]]
    calibration: BeltCalibration | None = None
    expected_belt_speed: Callable[[float], float | None] | None = None
    expected_bottle_speed: Callable[[int, float], float | None] | None = None
    settle_sec: float = 0.28
    expected_reverse_count: int = 0


class _FixtureDetector:
    """Deterministic fixture detector isolating geometry/belt/speed logic with real frame pixels."""

    def __init__(self, track_fn: Callable[[FramePacket], list[Track]]) -> None:
        self._fn = track_fn
        self.metrics = DetectorMetrics()
        self.backend_name = "fixture_tracks"
        self.fallback_triggered = False
        self.fallback_reason = None

    def update_geometry(self, geometry: ProcessedGeometry) -> None:
        _ = geometry

    def reset(self) -> None:
        return

    def update(self, packet: FramePacket) -> list[Track]:
        self.metrics.frames_processed += 1
        return self._fn(packet)


def _make_wide_textured_belt_fixture(tmp_dir: Path) -> _FixtureSpec:
    """Wide 65 px textured belt fixture with slow, stop [1.20..2.20 s], restart, and 2 bottles."""
    vid_path = tmp_dir / "wide_textured_belt.mp4"
    fps = 25.0
    dt = 1.0 / fps
    n_frames = 85  # 3.40 s

    rng = np.random.default_rng(2026)
    tile = rng.integers(55, 165, size=(70, 1280), dtype=np.uint8)
    for x in range(10, 1280, 24):
        cv2.line(tile, (x, 4), (x + 10, 66), 230, 2)
        cv2.circle(tile, (x + 5, 35), 3, 25, -1)

    # Belt speed profile (px/s):
    # [0.00..0.80): 75.0 | [0.80..1.20): linear ramp 75->0 | [1.20..2.20]: 0.0 (STOP) | [2.20..3.40): 75.0
    def belt_vel_at(t: float) -> float:
        if t < 0.80:
            return 75.0
        if t < 1.20:
            return max(0.0, 75.0 * (1.0 - (t - 0.80) / 0.40))
        if t <= 2.20:
            return 0.0
        return 75.0

    # Integrate exact position via sub-steps so rendered pixels match velocity reference strictly.
    belt_pos: list[float] = [0.0]
    bottle_tracks_per_frame: list[list[Track]] = []
    # Bottle 1 (id=1): independent velocity 115 px/s continuously across x=110 -> x=501 (crosses x=320 at t = (320-110)/115 = 1.826s DURING stop? No, start at t=0 -> 1.826s IS stop, move crossing BEFORE stop or AFTER restart!).
    # Wait: let Bottle 1 cross BEFORE stop: x0=230, v1=115 px/s -> crosses x=320 at t=(320-230)/115 = 0.7826s!
    # Bottle 2 (id=2): starts after restart at t=2.24, x=230, v2=110 px/s -> crosses x=320 at t=2.24+(320-230)/110 = 3.058s!
    crossing_times: list[float] = []
    for k in range(n_frames):
        t = k * dt
        if k > 0:
            # Trapezoidal integration across dt.
            v_mid = belt_vel_at((k - 0.5) * dt)
            belt_pos.append(belt_pos[-1] + v_mid * dt)
        cur_trks: list[Track] = []
        cx1 = 230.0 + 115.0 * t
        if 40.0 <= cx1 <= 600.0:
            cur_trks.append(
                Track(
                    1,
                    BoundingBox(cx1 - 20.0, 90.0, cx1 + 20.0, 208.0),
                    0.95,
                    39,
                    "bottle",
                    TrackStatus.OBSERVED,
                    frame_index=k,
                    timestamp=t,
                )
            )
        if t >= 2.24:
            cx2 = 230.0 + 110.0 * (t - 2.24)
            if 40.0 <= cx2 <= 600.0:
                cur_trks.append(
                    Track(
                        2,
                        BoundingBox(cx2 - 20.0, 90.0, cx2 + 20.0, 208.0),
                        0.95,
                        39,
                        "bottle",
                        TrackStatus.OBSERVED,
                        frame_index=k,
                        timestamp=t,
                    )
                )
        bottle_tracks_per_frame.append(cur_trks)

    crossing_times = [(320.0 - 230.0) / 115.0, 2.24 + (320.0 - 230.0) / 110.0]

    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    assert writer.isOpened()
    try:
        for k in range(n_frames):
            frm = np.full((360, 640, 3), 50, dtype=np.uint8)
            # Stationary textured background frame housing (above/below conveyor) so static references exist.
            for rx in range(20, 620, 30):
                cv2.circle(frm, (rx, 35), 4, (140, 140, 140), -1)
                cv2.circle(frm, (rx, 325), 4, (140, 140, 140), -1)
            xs = (np.arange(568, dtype=np.float32) - belt_pos[k]) % 1280.0
            mx = np.tile(xs, (70, 1))
            my = np.tile(np.arange(70, dtype=np.float32)[:, None], (1, 568))
            band = cv2.remap(tile, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            # Belt spans strictly inside x=36..604, y=210..280 (stationary walls outside).
            frm[210:280, 36:604] = cv2.cvtColor(band, cv2.COLOR_GRAY2BGR)
            for trk in bottle_tracks_per_frame[k]:
                x1, y1, x2, y2 = (int(round(v)) for v in trk.bbox.as_tuple())
                cv2.rectangle(frm, (x1, y1), (x2, y2), (25, 205, 240), -1)
            writer.write(frm)
    finally:
        writer.release()

    def track_fn(pkt: FramePacket) -> list[Track]:
        if pkt.source_index < len(bottle_tracks_per_frame):
            src_trks = bottle_tracks_per_frame[pkt.source_index]
            return [
                Track(
                    t.track_id,
                    t.bbox,
                    t.confidence,
                    t.class_id,
                    t.class_name,
                    t.status,
                    session_id=pkt.session_id,
                    frame_index=pkt.source_index,
                    timestamp=pkt.timestamp,
                )
                for t in src_trks
            ]
        return []

    def expected_bottle_speed(tid: int, t: float) -> float | None:
        if tid == 1 and t >= 0.20:
            return 115.0
        if tid == 2 and t >= 2.44:
            return 110.0
        return None

    def expected_belt_speed(t: float) -> float | None:
        # Evaluate steady-state accuracy outside ramp/dwell/restart transitions (which are
        # separately measured by belt_stop_delay_sec and belt_restart_delay_sec).
        if t < 0.75:
            return 75.0
        if 1.75 <= t <= 2.20:
            return 0.0
        if t >= 2.55:
            return 75.0
        return None

    return _FixtureSpec(
        video_path=vid_path,
        cli_overrides=[
            "--belt-roi",
            "0.08",
            "0.583",
            "0.92",
            "0.583",
            "0.92",
            "0.778",
            "0.08",
            "0.778",
            "--bottle-roi",
            "0.05",
            "0.20",
            "0.95",
            "0.20",
            "0.95",
            "0.785",
            "0.05",
            "0.785",
            "--line",
            "0.50",
            "0.20",
            "0.50",
            "0.62",
        ],
        gt_crossings_sec=crossing_times,
        stop_intervals_sec=[(1.20, 2.20)],
        track_generator=track_fn,
        expected_belt_speed=expected_belt_speed,
        expected_bottle_speed=expected_bottle_speed,
        settle_sec=0.25,
    )


def _make_disagreement_empty_reverse_fixture(tmp_dir: Path) -> _FixtureSpec:
    """Empty belt + moving belt/stationary bottle + reverse crossing -> gt_count=0 (pct_error N/A)."""
    vid_path = tmp_dir / "disagreement_reverse.mp4"
    fps = 25.0
    dt = 1.0 / fps
    n_frames = 50  # 2.0 s

    rng = np.random.default_rng(303)
    tile = rng.integers(50, 175, size=(70, 1280), dtype=np.uint8)
    for x in range(8, 1280, 22):
        cv2.line(tile, (x, 5), (x + 9, 65), 235, 2)

    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    assert writer.isOpened()
    try:
        for k in range(n_frames):
            t = k * dt
            frm = np.full((360, 640, 3), 50, dtype=np.uint8)
            xs = (np.arange(640, dtype=np.float32) - (60.0 * t)) % 1280.0
            mx = np.tile(xs, (70, 1))
            my = np.tile(np.arange(70, dtype=np.float32)[:, None], (1, 640))
            band = cv2.remap(tile, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            frm[210:280, :] = cv2.cvtColor(band, cv2.COLOR_GRAY2BGR)
            writer.write(frm)
    finally:
        writer.release()

    def track_fn(pkt: FramePacket) -> list[Track]:
        t = pkt.timestamp
        # Frames 0..14: empty belt. Frames 15..49: track 1 stationary (0 px/s) at x=180;
        # track 2 moves in REVERSE (-120 px/s) from x=400 -> x=237 across counting line x=320.
        if pkt.source_index < 15:
            return []
        cx2 = 400.0 - 120.0 * (t - 15 * dt)
        return [
            Track(
                1,
                BoundingBox(160.0, 90.0, 200.0, 205.0),
                0.95,
                39,
                "bottle",
                TrackStatus.OBSERVED,
                session_id=pkt.session_id,
                frame_index=pkt.source_index,
                timestamp=t,
            ),
            Track(
                2,
                BoundingBox(cx2 - 18.0, 90.0, cx2 + 18.0, 205.0),
                0.95,
                39,
                "bottle",
                TrackStatus.OBSERVED,
                session_id=pkt.session_id,
                frame_index=pkt.source_index,
                timestamp=t,
            ),
        ]

    def exp_bottle(tid: int, t: float) -> float | None:
        if t < 1.15:
            return None
        if tid == 1:
            return 0.0
        if tid == 2:
            return -120.0
        return None

    return _FixtureSpec(
        video_path=vid_path,
        cli_overrides=[
            "--belt-roi",
            "0.08",
            "0.583",
            "0.92",
            "0.583",
            "0.92",
            "0.778",
            "0.08",
            "0.778",
            "--bottle-roi",
            "0.05",
            "0.20",
            "0.95",
            "0.20",
            "0.95",
            "0.785",
            "0.05",
            "0.785",
            "--line",
            "0.50",
            "0.20",
            "0.50",
            "0.62",
        ],
        gt_crossings_sec=[],
        stop_intervals_sec=[],
        track_generator=track_fn,
        expected_belt_speed=lambda _t: 60.0,
        expected_bottle_speed=exp_bottle,
        settle_sec=0.35,
        expected_reverse_count=1,
    )


def _make_calibrated_perspective_fixture(tmp_dir: Path) -> _FixtureSpec:
    """120x60 cm perspective trapezoid verifying cm/s belt, bottle, and relative speed accuracy."""
    vid_path = tmp_dir / "perspective_cm_s.mp4"
    fps = 25.0
    dt = 1.0 / fps
    n_frames = 35  # 1.40 s

    world_c = np.array([[0, 0], [120, 0], [120, 60], [0, 60]], dtype=np.float32)
    pixel_c = np.array([[140, 140], [500, 140], [580, 290], [60, 290]], dtype=np.float32)
    w2p = cv2.getPerspectiveTransform(world_c, pixel_c)
    p2w = cv2.getPerspectiveTransform(pixel_c, world_c)

    calib = BeltCalibration.from_four_points(
        [(float(x), float(y)) for x, y in pixel_c],
        120.0,
        60.0,
        (640, 360),
        source_identity=str(vid_path),
    )

    rng = np.random.default_rng(42)
    world_tex = rng.integers(50, 210, size=(240, 960), dtype=np.uint8)
    for x in range(10, 960, 28):
        cv2.line(world_tex, (x, 10), (x + 12, 230), 245, 3)

    ys, xs = np.mgrid[0:360, 0:640].astype(np.float32)
    wpts = cv2.perspectiveTransform(np.stack([xs, ys], axis=-1).reshape(1, -1, 2), p2w).reshape(360, 640, 2)
    trap_mask = np.zeros((360, 640), dtype=np.uint8)
    cv2.fillPoly(trap_mask, [pixel_c.astype(np.int32).reshape((-1, 1, 2))], 255)
    static_wall = np.full((360, 640), 45, dtype=np.uint8)
    for rx in range(25, 620, 35):
        cv2.circle(static_wall, (rx, 45), 4, 150, -1)
        cv2.circle(static_wall, (rx, 330), 4, 150, -1)

    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    assert writer.isOpened()
    try:
        for k in range(n_frames):
            t = k * dt
            shift_cm = 30.0 * t
            map_x = ((wpts[:, :, 0] - shift_cm) * 4.0) % 960.0
            map_y = np.clip(wpts[:, :, 1] * 4.0, 0.0, 239.0)
            g = cv2.remap(world_tex, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR)
            out_g = static_wall.copy()
            out_g[trap_mask > 0] = g[trap_mask > 0]
            writer.write(cv2.cvtColor(out_g, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()

    def track_fn(pkt: FramePacket) -> list[Track]:
        t = pkt.timestamp
        # Bottle moves along world plane y_cm=22.0 at 50.0 cm/s from x_cm=20.0 -> 90.0 cm.
        xw = 20.0 + 50.0 * t
        px = calib.world_to_pixel((xw, 22.0))
        bx, by = float(px[0]), float(px[1])
        return [
            Track(
                1,
                BoundingBox(bx - 16.0, by - 55.0, bx + 16.0, by),
                0.95,
                39,
                "bottle",
                TrackStatus.OBSERVED,
                session_id=pkt.session_id,
                frame_index=pkt.source_index,
                timestamp=t,
            )
        ]

    # World center x=60 cm maps to pixel x=320 -> crosses at (60-20)/50 = 0.80 s!
    return _FixtureSpec(
        video_path=vid_path,
        cli_overrides=[
            "--belt-roi",
            "0.25",
            "0.44",
            "0.75",
            "0.44",
            "0.83",
            "0.75",
            "0.17",
            "0.75",
            "--bottle-roi",
            "0.09",
            "0.38",
            "0.91",
            "0.38",
            "0.91",
            "0.81",
            "0.09",
            "0.81",
            "--line",
            "0.50",
            "0.30",
            "0.50",
            "0.80",
        ],
        gt_crossings_sec=[0.80],
        stop_intervals_sec=[],
        track_generator=track_fn,
        calibration=calib,
        expected_belt_speed=lambda _t: 30.0,
        expected_bottle_speed=lambda _tid, _t: 50.0,
        settle_sec=0.35,
    )


_FIXTURE_BUILDERS: dict[str, Callable[[Path], _FixtureSpec]] = {
    "wide_textured_belt_stop_restart": _make_wide_textured_belt_fixture,
    "disagreement_empty_reverse": _make_disagreement_empty_reverse_fixture,
    "calibrated_perspective_cm_s": _make_calibrated_perspective_fixture,
}


def _resolve_manifest_path(raw_path: str, manifest_dir: Path) -> str:
    p = Path(raw_path)
    if p.is_absolute() or p.exists():
        return str(p)
    cand = (manifest_dir / p)
    return str(cand.resolve()) if cand.exists() else raw_path


def _flatten_floats(raw: Any) -> list[str]:
    out: list[str] = []
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, (list, tuple)):
                out.extend(_flatten_floats(item))
            else:
                out.append(str(float(item)))
    return out


def _extract_manifest_cli_overrides(entry: dict[str, Any], manifest_dir: Path) -> list[str]:
    """Translate camera-specific manifest ROI, direction, calibration, and preprocessing keys to CLI args."""
    extra: list[str] = []
    if entry.get("calibration_path"):
        extra.extend(["--calib", _resolve_manifest_path(str(entry["calibration_path"]), manifest_dir)])
    if entry.get("line_norm") is not None:
        vals = _flatten_floats(entry["line_norm"])
        if len(vals) != 4:
            raise ValueError(f"Manifest line_norm must have 4 coordinates, got {vals!r}")
        extra.extend(["--line", *vals])
    if entry.get("belt_roi_norm") is not None:
        vals = _flatten_floats(entry["belt_roi_norm"])
        if len(vals) != 8:
            raise ValueError(f"Manifest belt_roi_norm must have 8 coordinates, got {vals!r}")
        extra.extend(["--belt-roi", *vals])
    if entry.get("bottle_roi_norm") is not None:
        vals = _flatten_floats(entry["bottle_roi_norm"])
        if len(vals) != 8:
            raise ValueError(f"Manifest bottle_roi_norm must have 8 coordinates, got {vals!r}")
        extra.extend(["--bottle-roi", *vals])
    dir_raw = entry.get("forward_direction") if entry.get("forward_direction") is not None else entry.get("direction")
    if dir_raw is not None:
        vals = _flatten_floats(dir_raw)
        if len(vals) != 2:
            raise ValueError(f"Manifest direction must have 2 values, got {vals!r}")
        extra.extend(["--direction", *vals])
    if entry.get("target_width") is not None:
        extra.extend(["--target-width", str(int(entry["target_width"]))])
    if entry.get("enable_lighting_normalization") is True:
        extra.append("--lighting-norm")
    elif entry.get("enable_lighting_normalization") is False:
        extra.append("--no-lighting-norm")
    return extra


def _load_external_ref(raw_ref: Any, manifest_dir: Path) -> dict[str, Any] | None:
    if raw_ref is None:
        return None
    if isinstance(raw_ref, dict):
        return raw_ref
    if isinstance(raw_ref, str):
        ref_path = Path(_resolve_manifest_path(raw_ref, manifest_dir))
        if not ref_path.exists():
            raise FileNotFoundError(f"External speed reference file not found: {ref_path}")
        return json.loads(ref_path.read_text(encoding="utf-8"))
    raise ValueError(f"Unsupported external speed reference specification: {raw_ref!r}")


def _lookup_sample_speed(samples: list[dict[str, Any]], ts: float, default_tol: float) -> float | None:
    """Resolve an expected reference speed at `ts` from point or interval samples."""
    best_dist = float("inf")
    matched_speed: float | None = None
    for sample in samples:
        spd_raw = sample.get("speed")
        if spd_raw is None:
            continue
        spd = float(spd_raw)
        if not math.isfinite(spd):
            continue
        if "start_sec" in sample and "end_sec" in sample:
            s0, s1 = float(sample["start_sec"]), float(sample["end_sec"])
            if s0 <= ts <= s1:
                return spd
        elif "timestamp_sec" in sample:
            ref_t = float(sample["timestamp_sec"])
            tol = float(sample.get("tolerance_sec", default_tol))
            dist = abs(ts - ref_t)
            if dist <= tol and dist < best_dist:
                best_dist = dist
                matched_speed = spd
    return matched_speed


def _resolve_physical_object_tracks(
    ref_objects: list[dict[str, Any]],
    cnt_rows: list[dict[str, Any]],
    crossing_tol: float,
) -> dict[int, list[tuple[tuple[str | None, int], dict[str, Any]]]]:
    """Map physical reference bottles cleanly onto tracked IDs (explicit IDs or 1-to-1 crossing timestamp)."""
    crossing_evts = [
        r for r in cnt_rows if r.get("status") in ("confirmed", "reverse")
    ]
    used_evts: set[int] = set()
    by_track_id: dict[int, list[tuple[tuple[str | None, int], dict[str, Any]]]] = {}

    for obj in ref_objects:
        keys: list[tuple[str | None, int]] = []
        sess_req = obj.get("session_id")
        if obj.get("track_ids"):
            for tid in obj["track_ids"]:
                keys.append((str(sess_req) if sess_req is not None else None, int(tid)))
        elif obj.get("crossing_timestamp_sec") is not None:
            ref_cx = float(obj["crossing_timestamp_sec"])
            tol = float(obj.get("crossing_tolerance_sec", crossing_tol))
            best_idx: int | None = None
            best_dt = float("inf")
            for idx, evt in enumerate(crossing_evts):
                if idx in used_evts:
                    continue
                if sess_req is not None and evt.get("session_id") != sess_req:
                    continue
                dt = abs(float(evt["timestamp_sec"]) - ref_cx)
                if dt <= tol and dt < best_dt:
                    best_dt = dt
                    best_idx = idx
            if best_idx is not None:
                used_evts.add(best_idx)
                evt = crossing_evts[best_idx]
                keys.append((str(evt.get("session_id")) if evt.get("session_id") else None, int(evt["track_id"])))

        for k in keys:
            by_track_id.setdefault(k[1], []).append((k, obj))
    return by_track_id


def _evaluate_clip_entry(
    entry: dict[str, Any],
    manifest_dir: Path,
    thresholds: dict[str, Any],
    imgsz: int = 640,
    threads: int = 4,
    warmup_frames: int = 10,
) -> dict[str, Any]:
    """Evaluate a single ground_truth.json clip entry with completely isolated state."""
    clip_id = str(entry["clip_id"])
    min_off = float(thresholds.get("crossing_min_offset_sec", -0.10))
    tol_sec = float(thresholds.get("crossing_tolerance_sec", 1.25))

    ref_belt_ext = _load_external_ref(entry.get("reference_belt_speed"), manifest_dir)
    ref_bottle_ext = _load_external_ref(entry.get("reference_bottle_speed"), manifest_dir)

    with tempfile.TemporaryDirectory(prefix=f"guardex_eval_{clip_id}_") as tmp:
        tmp_path = Path(tmp)
        fix: _FixtureSpec | None = None
        gt_ts: list[float] | None
        stop_ivs: list[tuple[float, float]] | None
        manifest_cli = _extract_manifest_cli_overrides(entry, manifest_dir)

        if entry["source_type"] == "deterministic_fixture":
            builder = _FIXTURE_BUILDERS[str(entry["fixture_name"])]
            fix = builder(tmp_path)
            src_path = str(fix.video_path)
            gt_ts = list(fix.gt_crossings_sec)
            stop_ivs = list(fix.stop_intervals_sec)
            extra_cli = list(fix.cli_overrides) + manifest_cli
            calib_ovr = fix.calibration
            det_factory: Any = lambda _c, _g, f=fix: _FixtureDetector(f.track_generator)
        else:
            src_path = _resolve_manifest_path(str(entry["source_path"]), manifest_dir)
            gt_ts = None
            stop_ivs = None
            if entry.get("gt_crossings_file"):
                gt_file = Path(_resolve_manifest_path(str(entry["gt_crossings_file"]), manifest_dir))
                gt_data = json.loads(gt_file.read_text(encoding="utf-8"))
                if "crossings" in gt_data and gt_data["crossings"] is not None:
                    gt_ts = [float(x["crossing_timestamp_sec"]) for x in gt_data["crossings"]]
                if "stop_intervals_sec" in gt_data and gt_data["stop_intervals_sec"] is not None:
                    stop_ivs = [(float(iv[0]), float(iv[1])) for iv in gt_data["stop_intervals_sec"]]
            if "crossings" in entry and entry["crossings"] is not None:
                gt_ts = [float(x["crossing_timestamp_sec"]) for x in entry["crossings"]]
            if "stop_intervals_sec" in entry and entry["stop_intervals_sec"] is not None:
                stop_ivs = [(float(iv[0]), float(iv[1])) for iv in entry["stop_intervals_sec"]]

            extra_cli = manifest_cli
            calib_ovr = None
            cli_base = ["--source", src_path, "--imgsz", str(imgsz), "--threads", str(threads), "--no-display", *extra_cli]
            tmp_cfg = load_config(cli_base)
            det_factory = _prepare_warmed_detector_factory(
                weights_path=tmp_cfg.detector.weights_path,
                source_path=src_path,
                warmup_frames=warmup_frames,
                threads=threads,
                imgsz=imgsz,
                target_width=tmp_cfg.source.target_width,
            )

        log_prefix = tmp_path / f"{clip_id}.jsonl"
        cfg = load_config(
            [
                "--source",
                src_path,
                "--imgsz",
                str(imgsz),
                "--threads",
                str(threads),
                "--log",
                str(log_prefix),
                "--no-display",
                *extra_cli,
            ]
        )
        summary = run_pipeline(cfg, detector_factory=det_factory, calibration_override=calib_ovr)

        cnt_rows = [
            json.loads(line)
            for line in Path(summary.count_log_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tel_rows = [
            json.loads(line)
            for line in Path(summary.telemetry_log_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        spd_rows = [
            json.loads(line)
            for line in Path(summary.speed_log_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    # Counting evaluation distinguishing missing GT (`gt_ts is None`) vs verified zero (`gt_ts == []`).
    if gt_ts is None:
        crossing_gt_status = "missing"
        gt_n: int | str = "N/A"
        abs_err: int | str = "N/A"
        pct_err: float | str = "N/A"
        matched_tp: int | str = "N/A"
        missed_fn: int | str = "N/A"
        duplicate_or_fp: int | str = "N/A"
        precision: float | str = "N/A"
        recall: float | str = "N/A"
        # Still evaluate stop-interval false crossings if stop_ivs are annotated!
        stop_ev = match_events_to_ground_truth(cnt_rows, [], tol_sec, stop_ivs or [], min_offset_sec=min_off)
        false_counts_during_stop: int | str = stop_ev["false_counts_during_stop"] if stop_ivs is not None else "N/A"
    else:
        crossing_gt_status = "verified_zero" if len(gt_ts) == 0 else "verified"
        gt_eval = match_events_to_ground_truth(cnt_rows, gt_ts, tol_sec, stop_ivs or [], min_offset_sec=min_off)
        gt_n = len(gt_ts)
        abs_err = abs(summary.confirmed_count - gt_n)
        pct_err = round((abs_err / gt_n) * 100.0, 2) if gt_n > 0 else "N/A"
        matched_tp = gt_eval["matched_tp"]
        missed_fn = gt_eval["missed_fn"]
        duplicate_or_fp = gt_eval["duplicate_or_fp"]
        precision = gt_eval["precision"]
        recall = gt_eval["recall"]
        false_counts_during_stop = gt_eval["false_counts_during_stop"] if stop_ivs is not None else "N/A"

    # Belt telemetry metrics & multi-interval stop/restart evaluation.
    n_frames = len(tel_rows)
    belt_valid = [r for r in tel_rows if r["belt_state"] != "unknown" and r["belt_speed"] is not None]
    lk_cnt = sum(1 for r in belt_valid if r["belt_method"] == "lk_flow")
    pc_cnt = sum(1 for r in belt_valid if r["belt_method"] == "phase_corr")

    stop_delays_all: list[float | None] = []
    restart_delays_all: list[float | None] = []
    stop_delay: float | str = "N/A"
    restart_delay: float | str = "N/A"
    stop_gt_status = "missing"
    stop_intervals_total: int | str = "N/A"
    stop_intervals_detected: int | str = "N/A"
    missed_stop_intervals: int | str = "N/A"
    false_stop_frames: int | str = "N/A"

    if stop_ivs is not None:
        stop_gt_status = "verified_none" if len(stop_ivs) == 0 else "verified"
        ordered_ivs = sorted(stop_ivs, key=lambda pair: pair[0])
        stop_intervals_total = len(ordered_ivs)
        detected_cnt = 0
        for idx, (s0, s1) in enumerate(ordered_ivs):
            next_s0 = ordered_ivs[idx + 1][0] if idx + 1 < len(ordered_ivs) else float("inf")
            first_stop = next(
                (r["timestamp_sec"] for r in tel_rows if s0 <= r["timestamp_sec"] <= s1 and r["belt_state"] == "stopped"),
                None,
            )
            if first_stop is not None:
                detected_cnt += 1
                stop_delays_all.append(round(float(first_stop) - s0, 3))
                first_res = next(
                    (
                        r["timestamp_sec"]
                        for r in tel_rows
                        if s1 < r["timestamp_sec"] < next_s0 and r["belt_state"] in ("moving", "slow")
                    ),
                    None,
                )
                restart_delays_all.append(round(float(first_res) - s1, 3) if first_res is not None else None)
            else:
                stop_delays_all.append(None)
                restart_delays_all.append(None)

        stop_intervals_detected = detected_cnt
        missed_stop_intervals = len(ordered_ivs) - detected_cnt
        # Count stopped detections strictly outside verified stop intervals (+0.5s restart clearance).
        false_stop_frames = sum(
            1
            for r in tel_rows
            if r["belt_state"] == "stopped"
            and not any(s0 <= float(r["timestamp_sec"]) <= (s1 + 0.50) for s0, s1 in ordered_ivs)
        )
        valid_sd = [d for d in stop_delays_all if d is not None]
        valid_rd = [d for d in restart_delays_all if d is not None]
        if valid_sd:
            stop_delay = round(float(np.mean(valid_sd)), 3)
        if valid_rd:
            restart_delay = round(float(np.mean(valid_rd)), 3)

    # Independent speed MAE / RMSE (external speed reference takes precedence; else deterministic fixture).
    belt_mae: float | str = "N/A"
    belt_rmse: float | str = "N/A"
    belt_samples = 0
    if ref_belt_ext is not None:
        ref_units = str(ref_belt_ext.get("units", ""))
        if ref_units != summary.speed_units:
            raise ValueError(
                f"Belt reference units ({ref_units!r}) do not match clip active units ({summary.speed_units!r}) in {clip_id!r}."
            )
        tol_b = float(ref_belt_ext.get("timestamp_tolerance_sec", 0.06))
        samples_b = list(ref_belt_ext.get("samples", []))
        b_errs_ext: list[float] = []
        for r in belt_valid:
            exp_b = _lookup_sample_speed(samples_b, float(r["timestamp_sec"]), tol_b)
            if exp_b is not None:
                b_errs_ext.append(float(r["belt_speed"]) - exp_b)
        if b_errs_ext:
            belt_samples = len(b_errs_ext)
            belt_mae = round(float(np.mean(np.abs(b_errs_ext))), 4)
            belt_rmse = round(float(np.sqrt(np.mean(np.square(b_errs_ext)))), 4)
    elif fix is not None and fix.expected_belt_speed is not None:
        b_errs: list[float] = []
        for r in belt_valid:
            ts = float(r["timestamp_sec"])
            if ts < fix.settle_sec:
                continue
            exp_b = fix.expected_belt_speed(ts)
            if exp_b is not None:
                b_errs.append(float(r["belt_speed"]) - exp_b)
        if b_errs:
            belt_samples = len(b_errs)
            belt_mae = round(float(np.mean(np.abs(b_errs))), 4)
            belt_rmse = round(float(np.sqrt(np.mean(np.square(b_errs)))), 4)

    bottle_mae: float | str = "N/A"
    bottle_rmse: float | str = "N/A"
    rel_mae: float | str = "N/A"
    rel_rmse: float | str = "N/A"
    bottle_samples = 0
    if ref_bottle_ext is not None:
        ref_b_units = str(ref_bottle_ext.get("units", ""))
        if ref_b_units != summary.speed_units:
            raise ValueError(
                f"Bottle reference units ({ref_b_units!r}) do not match clip active units ({summary.speed_units!r}) in {clip_id!r}."
            )
        tol_p = float(ref_bottle_ext.get("timestamp_tolerance_sec", 0.06))
        obj_map = _resolve_physical_object_tracks(
            list(ref_bottle_ext.get("objects", [])), cnt_rows, crossing_tol=tol_sec
        )
        p_errs_ext: list[float] = []
        r_errs_ext: list[float] = []
        for sr in spd_rows:
            if sr["is_held"] or sr["status"] not in ("valid", "stationary") or sr["speed_value"] is None:
                continue
            if str(sr["units"]) != ref_b_units:
                continue
            tid = int(sr["track_id"])
            cands = obj_map.get(tid, [])
            if not cands:
                continue
            sess_val = str(sr["session_id"])
            matched_obj = next(
                (obj for (k_sess, _), obj in cands if k_sess is None or k_sess == sess_val),
                None,
            )
            if matched_obj is None:
                continue
            ts = float(sr["timestamp_sec"])
            exp_v = _lookup_sample_speed(list(matched_obj.get("samples", [])), ts, tol_p)
            if exp_v is None:
                continue
            p_errs_ext.append(float(sr["speed_value"]) - exp_v)
            if sr["relative_to_belt"] is not None and ref_belt_ext is not None:
                exp_b_rel = _lookup_sample_speed(
                    list(ref_belt_ext.get("samples", [])),
                    ts,
                    float(ref_belt_ext.get("timestamp_tolerance_sec", 0.06)),
                )
                if exp_b_rel is not None:
                    r_errs_ext.append(float(sr["relative_to_belt"]) - (exp_v - exp_b_rel))
        if p_errs_ext:
            bottle_samples = len(p_errs_ext)
            bottle_mae = round(float(np.mean(np.abs(p_errs_ext))), 4)
            bottle_rmse = round(float(np.sqrt(np.mean(np.square(p_errs_ext)))), 4)
        if r_errs_ext:
            rel_mae = round(float(np.mean(np.abs(r_errs_ext))), 4)
            rel_rmse = round(float(np.sqrt(np.mean(np.square(r_errs_ext)))), 4)
    elif fix is not None and fix.expected_bottle_speed is not None:
        p_errs: list[float] = []
        r_errs: list[float] = []
        for sr in spd_rows:
            if sr["is_held"] or sr["status"] not in ("valid", "stationary") or sr["speed_value"] is None:
                continue
            ts = float(sr["timestamp_sec"])
            tid = int(sr["track_id"])
            exp_v = fix.expected_bottle_speed(tid, ts)
            if exp_v is None:
                continue
            p_errs.append(float(sr["speed_value"]) - exp_v)
            if sr["relative_to_belt"] is not None and fix.expected_belt_speed is not None:
                exp_b = fix.expected_belt_speed(ts)
                if exp_b is not None:
                    r_errs.append(float(sr["relative_to_belt"]) - (exp_v - exp_b))
        if p_errs:
            bottle_samples = len(p_errs)
            bottle_mae = round(float(np.mean(np.abs(p_errs))), 4)
            bottle_rmse = round(float(np.sqrt(np.mean(np.square(p_errs)))), 4)
        if r_errs:
            rel_mae = round(float(np.mean(np.abs(r_errs))), 4)
            rel_rmse = round(float(np.sqrt(np.mean(np.square(r_errs)))), 4)

    tot_spd = len(spd_rows)
    fresh_spd = sum(1 for sr in spd_rows if (not sr["is_held"]) and sr["status"] in ("valid", "stationary"))
    held_spd = sum(1 for sr in spd_rows if sr["is_held"])
    rel_spd = sum(1 for sr in spd_rows if sr["relative_to_belt"] is not None)

    return {
        "clip_id": clip_id,
        "split": entry["split"],
        "scenario": entry["scenario"],
        "source_provenance": entry["source_provenance"],
        "detector_mode": entry.get("detector_mode", "yolo11n"),
        "timestamp_quality": entry.get("timestamp_quality", "source_pts"),
        "calibration_mode": summary.calibration_mode,
        "units": summary.speed_units,
        "imgsz": imgsz,
        "frames_processed": summary.frames_processed,
        "dropped_frames": summary.dropped_frames,
        "crossing_gt_status": crossing_gt_status,
        "gt_count": gt_n,
        "system_confirmed_count": summary.confirmed_count,
        "abs_count_error": abs_err,
        "pct_count_error": pct_err,
        "uncertain_count": summary.uncertain_count,
        "reverse_count": summary.reverse_count,
        "matched_tp": matched_tp,
        "missed_fn": missed_fn,
        "duplicate_or_fp": duplicate_or_fp,
        "precision": precision,
        "recall": recall,
        "false_counts_during_stop": false_counts_during_stop,
        "stop_gt_status": stop_gt_status,
        "stop_intervals_total": stop_intervals_total,
        "stop_intervals_detected": stop_intervals_detected,
        "missed_stop_intervals": missed_stop_intervals,
        "false_stop_frames": false_stop_frames,
        "belt_stop_delays_sec": stop_delays_all if stop_ivs is not None else "N/A",
        "belt_restart_delays_sec": restart_delays_all if stop_ivs is not None else "N/A",
        "belt_stop_delay_sec": stop_delay,
        "belt_restart_delay_sec": restart_delay,
        "fresh_belt_speed_coverage": round(len(belt_valid) / max(1, n_frames), 4),
        "belt_lk_fraction": round(lk_cnt / max(1, n_frames), 4),
        "belt_phase_corr_fraction": round(pc_cnt / max(1, n_frames), 4),
        "belt_unknown_fraction": round((n_frames - len(belt_valid)) / max(1, n_frames), 4),
        "belt_speed_mae": belt_mae,
        "belt_speed_rmse": belt_rmse,
        "belt_speed_samples": belt_samples,
        "fresh_bottle_speed_coverage": round(fresh_spd / max(1, tot_spd), 4) if tot_spd > 0 else "N/A",
        "held_bottle_speed_fraction": round(held_spd / max(1, tot_spd), 4) if tot_spd > 0 else "N/A",
        "relative_speed_coverage": round(rel_spd / max(1, tot_spd), 4) if tot_spd > 0 else "N/A",
        "bottle_speed_mae": bottle_mae,
        "bottle_speed_rmse": bottle_rmse,
        "bottle_speed_samples": bottle_samples,
        "relative_speed_mae": rel_mae,
        "relative_speed_rmse": rel_rmse,
        "detector_p50_ms": summary.detector_p50_latency_ms,
        "detector_p95_ms": summary.detector_p95_latency_ms,
        "processing_fps": summary.processing_fps,
        "e2e_avg_latency_ms": summary.e2e_avg_latency_ms,
        "e2e_p50_ms": summary.e2e_p50_latency_ms,
        "e2e_p95_ms": summary.e2e_p95_latency_ms,
        "e2e_fps": summary.e2e_fps,
    }


def assess_finetuning_need(clip_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Decide objectively whether pretrained YOLO11n needs domain fine-tuning from observed real-clip metrics."""
    yolo_clips = [c for c in clip_results if c.get("detector_mode") == "yolo11n"]
    real_yolo_clips = [c for c in yolo_clips if c.get("source_provenance") == "real"]
    syn_yolo_clips = [c for c in yolo_clips if c.get("source_provenance") != "real"]

    def _is_weak(c: dict[str, Any]) -> bool:
        rec, prec = c.get("recall"), c.get("precision")
        has_num = isinstance(rec, (int, float)) and isinstance(prec, (int, float))
        return has_num and (float(rec) < 0.90 or float(prec) < 0.90)

    real_with_gt = [
        c
        for c in real_yolo_clips
        if isinstance(c.get("recall"), (int, float)) and isinstance(c.get("precision"), (int, float))
    ]
    weak_real_clips = [c["clip_id"] for c in real_with_gt if _is_weak(c)]
    weak_syn_clips = [c["clip_id"] for c in syn_yolo_clips if _is_weak(c)]

    needed = len(weak_real_clips) > 0
    if needed:
        summary_str = "; ".join(
            f"{c['clip_id']}(prec={c['precision']},rec={c['recall']})"
            for c in real_with_gt
            if c["clip_id"] in weak_real_clips
        )
        rationale = (
            f"Pretrained YOLO11n degraded on labeled real clip(s): {summary_str}. "
            "Domain fine-tuning using clip-split labeled real frames is justified."
        )
    elif len(real_with_gt) > 0:
        min_prec = min(float(c["precision"]) for c in real_with_gt)
        min_rec = min(float(c["recall"]) for c in real_with_gt)
        rationale = (
            f"Pretrained YOLO11n met thresholds across {len(real_with_gt)} labeled real clip(s) "
            f"(min precision={min_prec:.3f}, min recall={min_rec:.3f}); fine-tuning is unnecessary."
        )
    else:
        syn_desc = ", ".join(
            f"{c['clip_id']}(prec={c['precision']},rec={c['recall']})"
            for c in syn_yolo_clips
        ) or "none"
        rationale = (
            f"No labeled real factory clips were evaluated yet (real_with_gt=0; real_total={len(real_yolo_clips)}; "
            f"synthetic YOLO clips: {syn_desc}). Fine-tuning is deferred until genuine factory footage "
            "is collected and shows real detection deficits."
        )

    return {
        "finetuning_recommended": needed,
        "yolo_clips_evaluated": [c["clip_id"] for c in yolo_clips],
        "real_clips_available": len(real_yolo_clips),
        "real_clips_with_verified_gt": len(real_with_gt),
        "low_accuracy_real_yolo_clips": weak_real_clips,
        "low_accuracy_synthetic_yolo_clips": weak_syn_clips,
        "rationale": rationale,
    }


def run_evaluation(
    manifest_path: str | Path = "ground_truth.json",
    imgsz: int = 640,
    threads: int = 4,
    warmup_frames: int = 10,
    imgsz_sweep: tuple[int, ...] | None = None,
    out_json: str | Path | None = "output/stage10_evaluation.json",
) -> dict[str, Any]:
    """Execute full Stage 10 multi-clip evaluation suite + optional imgsz sweep."""
    manifest_p = Path(manifest_path)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    thresholds = manifest.get("prototype_target_thresholds", {})

    clip_results: list[dict[str, Any]] = []
    skipped_clips: list[str] = []
    for entry in manifest.get("clips", []):
        if not entry.get("enabled", True):
            skipped_clips.append(str(entry["clip_id"]))
            continue
        clip_results.append(
            _evaluate_clip_entry(
                entry,
                manifest_dir=manifest_p.parent,
                thresholds=thresholds,
                imgsz=imgsz,
                threads=threads,
                warmup_frames=warmup_frames,
            )
        )

    imgsz_comparison: list[dict[str, Any]] = []
    selected_imgsz: int = imgsz
    if imgsz_sweep:
        dev_yolo = next(
            (e for e in manifest.get("clips", []) if e.get("enabled", True) and e["split"] == "development"),
            None,
        )
        if dev_yolo is not None:
            for sz in imgsz_sweep:
                res_sz = _evaluate_clip_entry(
                    dev_yolo,
                    manifest_dir=manifest_p.parent,
                    thresholds=thresholds,
                    imgsz=sz,
                    threads=threads,
                    warmup_frames=warmup_frames,
                )
                imgsz_comparison.append(res_sz)

            min_p = float(thresholds.get("min_count_precision", 0.98))
            min_r = float(thresholds.get("min_count_recall", 0.98))
            max_stop = int(thresholds.get("max_false_counts_during_stop", 0))
            valid_candidates = [
                r
                for r in imgsz_comparison
                if isinstance(r["precision"], (int, float))
                and isinstance(r["recall"], (int, float))
                and isinstance(r["false_counts_during_stop"], int)
                and float(r["precision"]) >= min_p
                and float(r["recall"]) >= min_r
                and int(r["false_counts_during_stop"]) <= max_stop
                and int(r["uncertain_count"]) == 0
            ]
            if valid_candidates:
                fastest = max(valid_candidates, key=lambda r: float(r["e2e_fps"]))
                selected_imgsz = int(fastest["imgsz"])

    report = {
        "manifest": str(manifest_p),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "configured_threads": threads,
            "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "prototype_target_thresholds": thresholds,
        "skipped_template_clips": skipped_clips,
        "clip_results": clip_results,
        "imgsz_sweep_results": imgsz_comparison,
        "selected_validated_config": {
            "backend": "pytorch",
            "weights": "yolo11n.pt",
            "selected_imgsz": selected_imgsz,
            "processed_target_width": 640,
            "target_24fps_achieved": any(
                float(r["e2e_fps"]) >= float(thresholds.get("target_e2e_fps", 24.0))
                for r in imgsz_comparison
                if r["imgsz"] == selected_imgsz
            )
            if imgsz_comparison
            else False,
        },
        "finetuning_assessment": assess_finetuning_need(clip_results),
    }

    if out_json is not None:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 10 multi-clip evaluation suite.")
    p.add_argument("--manifest", type=str, default="ground_truth.json", help="Ground truth JSON manifest.")
    p.add_argument("--imgsz", type=int, default=640, help="Primary evaluation inference size.")
    p.add_argument(
        "--sweep-imgsz",
        type=int,
        nargs="+",
        default=None,
        help="Optional PyTorch inference sizes to compare on development clip (e.g. 640 480 320).",
    )
    p.add_argument("--threads", type=int, default=4, help="CPU thread budget.")
    p.add_argument("--warmup-frames", type=int, default=15, help="Warmup frames per YOLO clip.")
    p.add_argument("--out", type=str, default="output/stage10_evaluation.json", help="Output JSON report path.")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)
    rep = run_evaluation(
        manifest_path=args.manifest,
        imgsz=args.imgsz,
        threads=args.threads,
        warmup_frames=args.warmup_frames,
        imgsz_sweep=tuple(args.sweep_imgsz) if args.sweep_imgsz else None,
        out_json=args.out,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
