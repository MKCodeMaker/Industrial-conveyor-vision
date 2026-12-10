"""Stage 8 end-to-end pipeline integration, CLI, overlay, and shutdown tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest

from calibration import BeltCalibration, CalibrationError
from config import load_config
from detector import DetectorMetrics
from main import run_pipeline
from models import (
    BeltSpeedEstimate,
    BeltState,
    BoundingBox,
    CountEvent,
    CountStatus,
    DiscontinuityReason,
    FramePacket,
    ProcessedGeometry,
    SpeedEstimate,
    SpeedStatus,
    SpeedUnits,
    TimestampQuality,
    Track,
    TrackStatus,
)
from overlay import draw_overlay
from video_io import StreamMetrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _FakeDetector:
    """Deterministic bottle detector driven by fixture callback."""

    def __init__(self, track_fn) -> None:
        self._fn = track_fn
        self.metrics = DetectorMetrics()

    def update_geometry(self, geometry: ProcessedGeometry) -> None:
        _ = geometry

    def update(self, packet: FramePacket) -> list[Track]:
        self.metrics.frames_processed += 1
        return self._fn(packet)


class _MockLiveSource:
    """Mock live FrameSource simulating drops, age, RTSP redaction, and reconnect."""

    def __init__(self, packets: list[FramePacket | BaseException], declared_fps: float = 25.0) -> None:
        self._items = list(packets)
        self._idx = 0
        self.is_live = True
        self.declared_fps = declared_fps
        self.metrics = StreamMetrics(dropped_frames=4)
        self.closed = False

    def open(self) -> None:
        return

    def read(self) -> FramePacket | None:
        if self._idx >= len(self._items):
            return None
        item = self._items[self._idx]
        self._idx += 1
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self.closed = True


def _write_synthetic_conveyor_video(path: Path, n_frames: int = 24) -> None:
    """Create a synthetic MP4 with moving textured belt + one crossing bottle."""
    rng = np.random.default_rng(7)
    belt_tile = rng.integers(55, 165, size=(60, 1280), dtype=np.uint8)
    for x in range(10, 1280, 26):
        cv2.line(belt_tile, (x, 4), (x + 10, 56), 230, 2)
        cv2.circle(belt_tile, (x + 5, 30), 3, 25, -1)

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 360))
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            t = i * 0.04
            frame = np.full((360, 640, 3), 45, dtype=np.uint8)
            xs = (np.arange(640, dtype=np.float32) - (75.0 * t)) % 1280.0
            mx = np.tile(xs, (60, 1))
            my = np.tile(np.arange(60, dtype=np.float32)[:, None], (1, 640))
            band = cv2.remap(belt_tile, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            frame[210:270, :] = cv2.cvtColor(band, cv2.COLOR_GRAY2BGR)
            # Draw moving dark bottle well above belt strip so surface flow stays visible too.
            bx = int(round(120 + i * 16))
            cv2.rectangle(frame, (bx - 20, 100), (bx + 20, 200), (20, 190, 230), -1)
            writer.write(frame)
    finally:
        writer.release()


def test_end_to_end_pipeline_with_mocked_detector_and_separate_logs(tmp_path: Path) -> None:
    vid_path = tmp_path / "synthetic_input.mp4"
    out_vid = tmp_path / "out_annotated.mp4"
    log_prefix = tmp_path / "logs" / "run1.jsonl"
    _write_synthetic_conveyor_video(vid_path, n_frames=24)

    cfg = load_config(
        [
            "--source",
            str(vid_path),
            "--out",
            str(out_vid),
            "--log",
            str(log_prefix),
            "--no-display",
            "--belt-roi",
            "0.10",
            "0.585",
            "0.90",
            "0.585",
            "0.90",
            "0.75",
            "0.10",
            "0.75",
        ]
    )

    def fake_tracks(pkt: FramePacket) -> list[Track]:
        cx = 120.0 + pkt.source_index * 16.0
        return [
            Track(
                track_id=101,
                bbox=BoundingBox(cx - 20.0, 100.0, cx + 20.0, 200.0),
                confidence=0.92,
                class_id=39,
                class_name="bottle",
                status=TrackStatus.OBSERVED,
                session_id=pkt.session_id,
                frame_index=pkt.source_index,
                timestamp=pkt.timestamp,
            )
        ]

    summary = run_pipeline(cfg, detector_factory=lambda _c, _g: _FakeDetector(fake_tracks))

    assert summary.frames_processed == 24
    assert summary.confirmed_count == 1
    assert summary.uncertain_count == 0
    assert summary.belt_fresh_valid_frames > 10
    assert summary.calibration_mode == "uncalibrated"
    assert summary.speed_units == "px/s"
    assert Path(summary.count_log_path).exists()
    assert Path(summary.telemetry_log_path).exists()
    assert Path(summary.count_log_path) != Path(summary.telemetry_log_path)

    count_lines = [json.loads(line) for line in Path(summary.count_log_path).read_text().splitlines() if line.strip()]
    tel_lines = [json.loads(line) for line in Path(summary.telemetry_log_path).read_text().splitlines() if line.strip()]
    assert len(count_lines) == 1
    assert count_lines[0]["status"] == "confirmed"
    assert len(tel_lines) == 24
    assert any(row["relative_valid_tracks"] == 1 for row in tel_lines)

    cap = cv2.VideoCapture(str(out_vid))
    assert cap.isOpened()
    read_frames = 0
    while True:
        ok, frm = cap.read()
        if not ok:
            break
        assert frm.shape == (360, 640, 3)
        read_frames += 1
    cap.release()
    assert read_frames == 24


def test_csv_logs_live_reconnect_credential_redaction_and_ctrl_c_cleanup(tmp_path: Path) -> None:
    # Build 7 packets across two sessions with RECONNECT discontinuity and Ctrl-C on 8th read.
    t_mono0 = time.monotonic() - 2.0
    frame_base = np.full((360, 640, 3), 50, dtype=np.uint8)
    pkts: list[FramePacket | BaseException] = []
    for i in range(7):
        sess = "session-0" if i < 4 else "session-1"
        disc = i == 4
        reason = DiscontinuityReason.RECONNECT if disc else (DiscontinuityReason.STREAM_START if i == 0 else DiscontinuityReason.NONE)
        f = frame_base.copy()
        pkts.append(
            FramePacket(
                frame=f,
                raw_gray=cv2.cvtColor(f, cv2.COLOR_BGR2GRAY),
                timestamp=t_mono0 + i * 0.05 + (1.2 if i >= 4 else 0.0),
                source_index=i,
                timestamp_quality=TimestampQuality.MONOTONIC_CAPTURE,
                discontinuity=disc,
                discontinuity_reason=reason,
                session_id=sess,
            )
        )
    pkts.append(KeyboardInterrupt())

    src = _MockLiveSource(pkts)
    cfg = load_config(
        [
            "--source",
            "rtsp://operator:TopSecret99@192.168.1.50:554/stream1",
            "--no-display",
            "--log-dir",
            str(tmp_path / "csv_logs"),
            "--log-format",
            "csv",
        ]
    )

    def cross_tracks(pkt: FramePacket) -> list[Track]:
        # Two upstream observed (<304) and two downstream observed (>336) in session-0 -> counts 1.
        if pkt.session_id == "session-0":
            xs = [250.0, 290.0, 345.0, 375.0]
            cx = xs[pkt.source_index]
            return [Track(1, BoundingBox(cx - 15.0, 120.0, cx + 15.0, 200.0), 0.9, 39, "bottle", TrackStatus.OBSERVED, session_id=pkt.session_id)]
        return []

    summary = run_pipeline(cfg, source_obj=src, detector_factory=lambda _c, _g: _FakeDetector(cross_tracks))
    assert src.closed is True
    assert summary.stopped_by_user is True
    assert summary.frames_processed == 7
    assert summary.dropped_frames == 4
    assert summary.confirmed_count == 1
    assert "TopSecret99" not in summary.source

    with Path(summary.count_log_path).open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["status"] == "confirmed"

    with Path(summary.telemetry_log_path).open("r", encoding="utf-8", newline="") as fh:
        tel_rows = list(csv.DictReader(fh))
    assert len(tel_rows) == 7
    assert any(r["discontinuity"] == "reconnect" for r in tel_rows)


def test_safe_output_path_and_explicit_missing_calib_rejected(tmp_path: Path) -> None:
    vid = tmp_path / "raw.mp4"
    _write_synthetic_conveyor_video(vid, n_frames=4)

    cfg_same = load_config(["--source", str(vid), "--out", str(vid), "--no-display"])
    with pytest.raises(ValueError, match="overwrite"):
        run_pipeline(cfg_same)

    cfg_bad_calib = load_config(
        ["--source", str(vid), "--calib", str(tmp_path / "does_not_exist.json"), "--no-display"]
    )
    with pytest.raises(CalibrationError):
        run_pipeline(cfg_bad_calib, detector_factory=lambda _c, _g: _FakeDetector(lambda _p: []))


def test_draw_overlay_handles_unknown_stale_held_approx_and_invalidated_badges() -> None:
    geom = ProcessedGeometry(
        width=640,
        height=360,
        belt_polygon=((40.0, 60.0), (600.0, 60.0), (600.0, 300.0), (40.0, 300.0)),
        belt_surface_roi=((80.0, 220.0), (560.0, 220.0), (560.0, 250.0), (80.0, 250.0)),
        line_start=(320.0, 60.0),
        line_end=(320.0, 290.0),
        forward_direction=(1.0, 0.0),
        dead_zone_px=15.0,
        min_box_area_px=90.0,
    )
    raw = np.zeros((360, 640, 3), dtype=np.uint8)
    pkt = FramePacket(frame=raw, raw_gray=np.zeros((360, 640), dtype=np.uint8), timestamp=1.0, source_index=10, timestamp_quality=TimestampQuality.SOURCE_PTS)
    tracks = [
        Track(1, BoundingBox(100.0, 120.0, 140.0, 210.0), 0.9, 39, "bottle", TrackStatus.OBSERVED),
        Track(2, BoundingBox(220.0, 120.0, 260.0, 210.0), 0.7, 39, "bottle", TrackStatus.PREDICTED),
        Track(3, BoundingBox(340.0, 120.0, 380.0, 210.0), 0.85, 39, "bottle", TrackStatus.OBSERVED),
    ]
    speeds = {
        1: SpeedEstimate(12.5, SpeedUnits.CM_PER_S, SpeedStatus.VALID, 0.85, 0.0, 5, "ok_approx_2pt", relative_to_belt=4.5, is_held=False),
        2: SpeedEstimate(None, SpeedUnits.CM_PER_S, SpeedStatus.STALE, 0.0, 0.9, 4, "stale_missing_observations"),
        3: SpeedEstimate(0.0, SpeedUnits.CM_PER_S, SpeedStatus.STATIONARY, 0.7, 0.08, 6, "held_during_short_gap", is_held=True),
    }
    belt = BeltSpeedEstimate(
        value=None,
        units=SpeedUnits.CM_PER_S,
        state=BeltState.UNKNOWN,
        confidence=0.0,
        reason="camera_motion_detected",
        calibration_invalidated=True,
    )
    uncertain = [CountEvent("evt-1", 2, 0.9, CountStatus.UNCERTAIN, "merged")]

    out = draw_overlay(
        pkt,
        geom,
        tracks,
        confirmed_count=5,
        uncertain_events=uncertain,
        bottle_speeds=speeds,
        belt_speed=belt,
        counted_track_ids={3},
        reverse_count=1,
        processing_fps=18.2,
        dropped_frames=2,
        latency_ms=42.0,
        frame_age_sec=0.015,
        calibration_mode="scale_2pt_approx",
        is_approximate_calib=True,
        calibration_invalidated=True,
        lighting_clahe_active=True,
    )
    assert out.shape == (360, 640, 3)
    assert np.array_equal(raw, np.zeros((360, 640, 3), dtype=np.uint8))


def test_cli_help_includes_stage8_flags() -> None:
    proc = subprocess.run(
        [sys.executable, "main.py", "--help"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for flag in ("--source", "--out", "--no-display", "--calib", "--log", "--belt-roi", "--bottle-roi"):
        assert flag in proc.stdout
