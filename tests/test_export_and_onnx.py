"""Stage 9 tests: ONNX export/fallback/parity and Stage 8 pre-benchmark fixes."""

from __future__ import annotations

import logging
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from config import DetectorConfig, load_config
from detector import BottleDetectorTracker
from export_model import export_to_onnx
from main import _BoundedLatencyStats, _assert_no_path_collisions, run_pipeline
from models import (
    BoundingBox,
    DiscontinuityReason,
    FramePacket,
    ProcessedGeometry,
    TimestampQuality,
    Track,
    TrackStatus,
)
from video_io import StreamMetrics


class _SeqSource:
    """Deterministic sequence source supporting resolution changes and camera pans."""

    def __init__(self, packets: list[FramePacket]) -> None:
        self._pkts = list(packets)
        self._i = 0
        self.is_live = False
        self.declared_fps = 25.0
        self.metrics = StreamMetrics()
        self.closed = False

    def open(self) -> None:
        return

    def read(self) -> FramePacket | None:
        if self._i >= len(self._pkts):
            return None
        p = self._pkts[self._i]
        self._i += 1
        return p

    def close(self) -> None:
        self.closed = True


class _SimpleDetector:
    def __init__(self, track_fn) -> None:
        from detector import DetectorMetrics

        self._fn = track_fn
        self.metrics = DetectorMetrics()
        self.backend_name = "mock"
        self.fallback_triggered = False
        self.fallback_reason = None
        self.resets = 0

    def update_geometry(self, geometry: ProcessedGeometry) -> None:
        _ = geometry

    def reset(self) -> None:
        self.resets += 1

    def update(self, packet: FramePacket) -> list[Track]:
        t0 = time.perf_counter()
        time.sleep(0.002)
        out = self._fn(packet, self.resets)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.frames_processed += 1
        self.metrics.last_latency_ms = dt_ms
        self.metrics.total_latency_ms += dt_ms
        self.metrics.recent_latencies_ms.append(dt_ms)
        return out


def test_bounded_latency_stats_and_pipeline_timing_breakdown(tmp_path: Path) -> None:
    stats = _BoundedLatencyStats(maxlen=50)
    for k in range(1, 201):
        stats.record(float(k))
    assert stats.count == 200
    assert len(stats.recent) == 50
    assert stats.avg_ms == pytest.approx(100.5, abs=1e-6)
    assert stats.p95_ms > stats.p50_ms > 150.0

    # Full pipeline breakdown on tiny synthetic frames separates detector, processing, render_encode, and e2e.
    pkts: list[FramePacket] = []
    for i in range(6):
        frm = np.full((360, 640, 3), 40, dtype=np.uint8)
        pkts.append(
            FramePacket(
                frame=frm,
                raw_gray=cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY),
                timestamp=i * 0.04,
                source_index=i,
                timestamp_quality=TimestampQuality.SOURCE_PTS,
                discontinuity=(i == 0),
                discontinuity_reason=DiscontinuityReason.STREAM_START if i == 0 else DiscontinuityReason.NONE,
            )
        )

    out_vid = tmp_path / "timing.mp4"
    cfg = load_config(
        ["--source", "synthetic_clip", "--out", str(out_vid), "--log", str(tmp_path / "run.jsonl"), "--no-display"]
    )
    summary = run_pipeline(
        cfg,
        source_obj=_SeqSource(pkts),
        detector_factory=lambda _c, _g: _SimpleDetector(lambda _p, _r: []),
    )
    assert summary.detector_avg_latency_ms >= 1.5
    assert summary.processing_avg_latency_ms >= summary.detector_avg_latency_ms
    assert summary.render_encode_avg_latency_ms > 0.0
    assert summary.e2e_avg_latency_ms >= summary.processing_avg_latency_ms


def test_path_collision_protects_source_and_calibration_and_videowriter_rotates_on_res_change(
    tmp_path: Path,
) -> None:
    src_file = tmp_path / "raw_clip.mp4"
    src_file.write_bytes(b"fake")
    calib_file = tmp_path / "calibration.json"
    calib_file.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="calibration"):
        _assert_no_path_collisions(
            source=str(src_file),
            calibration_path=str(calib_file),
            calibration_explicit=True,
            output_targets=[("telemetry_log", calib_file)],
        )
    with pytest.raises(ValueError, match="source"):
        _assert_no_path_collisions(
            source=str(src_file),
            calibration_path=str(calib_file),
            calibration_explicit=False,
            output_targets=[("count_log", src_file)],
        )

    # Resolution change (640x360 -> 640x480) cleanly rotates VideoWriter segment without crashing.
    pkts: list[FramePacket] = []
    for i in range(6):
        h = 360 if i < 3 else 480
        frm = np.full((h, 640, 3), 60, dtype=np.uint8)
        disc = i in (0, 3)
        reason = (
            DiscontinuityReason.STREAM_START
            if i == 0
            else (DiscontinuityReason.RESOLUTION_CHANGE if i == 3 else DiscontinuityReason.NONE)
        )
        pkts.append(
            FramePacket(
                frame=frm,
                raw_gray=cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY),
                timestamp=i * 0.04,
                source_index=i,
                timestamp_quality=TimestampQuality.SOURCE_PTS,
                discontinuity=disc,
                discontinuity_reason=reason,
                session_id="session-0" if i < 3 else "session-1",
            )
        )

    out_vid = tmp_path / "rot.mp4"
    cfg = load_config(
        ["--source", str(src_file), "--out", str(out_vid), "--log", str(tmp_path / "rot.jsonl"), "--no-display"]
    )
    summary = run_pipeline(
        cfg,
        source_obj=_SeqSource(pkts),
        detector_factory=lambda _c, _g: _SimpleDetector(lambda _p, _r: []),
    )
    assert len(summary.output_video_segments) == 2
    assert all(Path(p).exists() and Path(p).stat().st_size > 0 for p in summary.output_video_segments)


def test_camera_motion_resets_tracker_and_prevents_false_crossings(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    static_bg = rng.integers(30, 190, size=(360, 640, 3), dtype=np.uint8)
    for x in range(15, 625, 28):
        cv2.circle(static_bg, (x, 30), 5, (240, 240, 240), -1)
        cv2.circle(static_bg, (x, 330), 5, (240, 240, 240), -1)

    pkts: list[FramePacket] = []
    # Frames 0..2: stationary camera with idle upstream bottle near line (x=290).
    # Frames 3..5: continuous -20 px/frame camera pan sweeps bottle across x=320 -> MUST NOT count!
    shifts = [0.0, 0.0, 0.0, -20.0, -40.0, -60.0]
    for i, dx in enumerate(shifts):
        frm = static_bg.copy()
        if dx != 0.0:
            mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, 0.0]])
            frm = cv2.warpAffine(frm, mat, (640, 360), borderMode=cv2.BORDER_REPLICATE)
        pkts.append(
            FramePacket(
                frame=frm,
                raw_gray=cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY),
                timestamp=i * 0.04,
                source_index=i,
                timestamp_quality=TimestampQuality.SOURCE_PTS,
                discontinuity=(i == 0),
                discontinuity_reason=DiscontinuityReason.STREAM_START if i == 0 else DiscontinuityReason.NONE,
            )
        )

    det_holder: list[_SimpleDetector] = []

    def make_det(_c, _g):
        def fn(pkt: FramePacket, resets: int) -> list[Track]:
            cx = 290.0 - shifts[pkt.source_index]
            return [
                Track(
                    track_id=10,
                    bbox=BoundingBox(cx - 15.0, 120.0, cx + 15.0, 210.0),
                    confidence=0.9,
                    class_id=39,
                    class_name="bottle",
                    status=TrackStatus.OBSERVED,
                    session_id=f"{pkt.session_id}-r{resets}",
                    frame_index=pkt.source_index,
                    timestamp=pkt.timestamp,
                )
            ]

        d = _SimpleDetector(fn)
        det_holder.append(d)
        return d

    cfg = load_config(["--source", "cam_pan", "--log", str(tmp_path / "pan.jsonl"), "--no-display"])
    summary = run_pipeline(cfg, source_obj=_SeqSource(pkts), detector_factory=make_det)

    assert summary.confirmed_count == 0
    assert det_holder[0].resets >= 1


def test_onnx_export_parity_and_explicit_pytorch_fallback(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    pt_weights = Path("yolo11n.pt")
    if not pt_weights.exists():
        pytest.skip("yolo11n.pt weights not present in workspace")

    out_onnx = tmp_path / "test_yolo11n.onnx"
    # Use a sample frame from conveyor.mp4 if available for parity check.
    sample = None
    if Path("data/conveyor.mp4").exists():
        cap = cv2.VideoCapture("data/conveyor.mp4")
        ok, frm = cap.read()
        cap.release()
        if ok and frm is not None:
            sample = cv2.resize(frm, (640, 360), interpolation=cv2.INTER_AREA)

    res = export_to_onnx(
        weights_path=pt_weights,
        output_path=out_onnx,
        imgsz=640,
        cpu_threads=2,
        sample_image=sample,
    )
    assert out_onnx.exists()
    assert res.class_names_match is True
    assert res.verified_bottle_class == "bottle"
    assert res.onnx_input_shape == [1, 3, 640, 640]
    if res.parity_max_box_diff_px is not None:
        assert res.parity_max_box_diff_px < 1.0
        assert res.parity_max_conf_diff is not None and res.parity_max_conf_diff < 0.05

    # Load ONNX in BottleDetectorTracker and enforce 2 CPU threads + ByteTrack tracking.
    geom = load_config([]).to_processed_geometry(640, 360)
    det_ox = BottleDetectorTracker(DetectorConfig(weights_path=str(out_onnx)), geom, max_cpu_threads=2)
    assert det_ox.backend_name == "onnxruntime"
    assert det_ox.fallback_triggered is False
    assert det_ox.verified_names == {39: "bottle"}

    if sample is not None:
        pkt = FramePacket(
            frame=sample,
            raw_gray=cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY),
            timestamp=0.0,
            source_index=0,
            timestamp_quality=TimestampQuality.SOURCE_PTS,
        )
        trks = det_ox.update(pkt)
        assert isinstance(trks, list)
        sess = det_ox._model.predictor.model.session
        assert sess.get_session_options().intra_op_num_threads == 2

    # Corrupt ONNX file triggers explicit logged PyTorch fallback.
    bad_onnx = tmp_path / "corrupt.onnx"
    bad_onnx.write_bytes(b"not-a-valid-onnx-protobuf")
    with caplog.at_level(logging.WARNING):
        det_fb = BottleDetectorTracker(
            DetectorConfig(weights_path=str(bad_onnx), fallback_weights_path=str(pt_weights)),
            geom,
            max_cpu_threads=2,
        )
    assert det_fb.backend_name == "pytorch_fallback"
    assert det_fb.fallback_triggered is True
    assert det_fb.fallback_reason
    assert "falling back to PyTorch" in caplog.text
