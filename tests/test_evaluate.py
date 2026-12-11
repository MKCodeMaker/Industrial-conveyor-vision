"""Stage 10 evaluation, per-track speed telemetry, and benchmark guard tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from config import load_config
from detector import DetectorMetrics
from evaluate import assess_finetuning_need, run_evaluation
from export_model import _aggregate_trials
from main import run_pipeline
from models import BoundingBox, DiscontinuityReason, FramePacket, TimestampQuality, Track, TrackStatus
from video_io import StreamMetrics


def test_benchmark_aggregate_preserves_trials_and_rejects_fallback_or_mismatch() -> None:
    good_trials = [
        {
            "backend": "onnxruntime",
            "fallback_triggered": False,
            "detector_p50_ms": 50.0,
            "detector_p95_ms": 62.0,
            "detector_avg_ms": 51.0,
            "processing_p50_ms": 57.0,
            "processing_p95_ms": 70.0,
            "processing_avg_ms": 58.0,
            "processing_fps": 17.2,
            "render_encode_avg_ms": 0.01,
            "render_encode_p95_ms": 0.01,
            "e2e_p50_ms": 61.0,
            "e2e_p95_ms": 75.0,
            "e2e_avg_ms": 62.0,
            "e2e_fps": 16.0,
        },
        {
            "backend": "onnxruntime",
            "fallback_triggered": False,
            "detector_p50_ms": 52.0,
            "detector_p95_ms": 64.0,
            "detector_avg_ms": 53.0,
            "processing_p50_ms": 59.0,
            "processing_p95_ms": 72.0,
            "processing_avg_ms": 60.0,
            "processing_fps": 16.8,
            "render_encode_avg_ms": 0.01,
            "render_encode_p95_ms": 0.01,
            "e2e_p50_ms": 63.0,
            "e2e_p95_ms": 77.0,
            "e2e_avg_ms": 64.0,
            "e2e_fps": 15.6,
        },
    ]
    agg = _aggregate_trials(good_trials, expected_backend="onnxruntime")
    assert agg["trials_count"] == 2
    assert len(agg["trials"]) == 2
    assert agg["e2e_fps"] == pytest.approx(15.8)

    contaminated = [dict(good_trials[0]), {**good_trials[1], "backend": "pytorch_fallback", "fallback_triggered": True}]
    with pytest.raises(RuntimeError, match="fallback-contaminated"):
        _aggregate_trials(contaminated, expected_backend="onnxruntime")

    wrong_backend = [dict(good_trials[0]), {**good_trials[1], "backend": "pytorch", "fallback_triggered": False}]
    with pytest.raises(RuntimeError, match="mismatched backend"):
        _aggregate_trials(wrong_backend, expected_backend="onnxruntime")


def test_incremental_per_track_speed_telemetry_jsonl_and_csv(tmp_path: Path) -> None:
    pkts: list[FramePacket] = []
    for i in range(6):
        frm = np.full((360, 640, 3), 50, dtype=np.uint8)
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

    class _Det:
        def __init__(self) -> None:
            self.metrics = DetectorMetrics()
            self.backend_name = "mock"
            self.fallback_triggered = False
            self.fallback_reason = None

        def update_geometry(self, geometry) -> None:
            _ = geometry

        def reset(self) -> None:
            return

        def update(self, pkt: FramePacket) -> list[Track]:
            self.metrics.frames_processed += 1
            cx = 140.0 + pkt.source_index * 4.0
            return [
                Track(
                    track_id=7,
                    bbox=BoundingBox(cx - 15.0, 110.0, cx + 15.0, 200.0),
                    confidence=0.91,
                    class_id=39,
                    class_name="bottle",
                    status=TrackStatus.OBSERVED,
                    session_id=pkt.session_id,
                    frame_index=pkt.source_index,
                    timestamp=pkt.timestamp,
                )
            ]

    class _Src:
        def __init__(self) -> None:
            self.i = 0
            self.is_live = False
            self.declared_fps = 25.0
            self.metrics = StreamMetrics()

        def open(self) -> None:
            return

        def read(self):
            if self.i >= len(pkts):
                return None
            p = pkts[self.i]
            self.i += 1
            return p

        def close(self) -> None:
            return

    for fmt in ("jsonl", "csv"):
        cfg = load_config(
            ["--source", "mem", "--log", str(tmp_path / f"trk_{fmt}.{fmt}"), "--no-display"]
        )
        summary = run_pipeline(cfg, source_obj=_Src(), detector_factory=lambda _c, _g: _Det())
        sp_path = Path(summary.speed_log_path)
        assert sp_path.exists()
        if fmt == "jsonl":
            rows = [json.loads(l) for l in sp_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        else:
            with sp_path.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
        assert len(rows) == 6
        assert int(rows[-1]["track_id"]) == 7
        assert rows[-1]["units"] == "px/s"
        assert rows[-1]["status"] == "valid"
        assert float(rows[-1]["confidence"]) > 0.0
        assert float(rows[-1]["speed_value"]) == pytest.approx(100.0, abs=2.0)


def test_evaluate_runner_wide_belt_zero_gt_perspective_and_clip_isolation(tmp_path: Path) -> None:
    manifest = {
        "schema_version": 1,
        "prototype_target_thresholds": {
            "crossing_min_offset_sec": -0.10,
            "crossing_tolerance_sec": 1.25,
        },
        "clips": [
            {
                "clip_id": "held_out_wide_textured_belt",
                "enabled": True,
                "split": "held_out",
                "scenario": "wide_textured_belt_slow_stop_restart_relative",
                "source_type": "deterministic_fixture",
                "fixture_name": "wide_textured_belt_stop_restart",
                "source_provenance": "deterministic_synthetic",
                "detector_mode": "fixture_tracks",
            },
            {
                "clip_id": "held_out_disagreement_empty_reverse",
                "enabled": True,
                "split": "held_out",
                "scenario": "belt_object_disagreement_empty_reverse_zero_gt",
                "source_type": "deterministic_fixture",
                "fixture_name": "disagreement_empty_reverse",
                "source_provenance": "deterministic_synthetic",
                "detector_mode": "fixture_tracks",
            },
            {
                "clip_id": "held_out_calibrated_perspective",
                "enabled": True,
                "split": "held_out",
                "scenario": "perspective_homography_cm_s",
                "source_type": "deterministic_fixture",
                "fixture_name": "calibrated_perspective_cm_s",
                "source_provenance": "deterministic_synthetic",
                "detector_mode": "fixture_tracks",
            },
            {
                "clip_id": "real_factory_heldout_template",
                "enabled": False,
                "split": "held_out",
                "scenario": "real_cctv_conveyor_TODO",
                "source_type": "video_file",
                "source_path": "data/nonexistent_real.mp4",
                "source_provenance": "real",
            },
        ],
    }
    mf_path = tmp_path / "gt.json"
    mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    rep = run_evaluation(manifest_path=mf_path, imgsz=640, threads=2, warmup_frames=0, out_json=None)
    assert rep["skipped_template_clips"] == ["real_factory_heldout_template"]
    by_id = {c["clip_id"]: c for c in rep["clip_results"]}

    wide = by_id["held_out_wide_textured_belt"]
    assert wide["matched_tp"] == 2
    assert wide["missed_fn"] == 0
    assert wide["false_counts_during_stop"] == 0
    assert wide["belt_lk_fraction"] > 0.70
    assert wide["fresh_belt_speed_coverage"] > 0.90
    assert float(wide["belt_speed_mae"]) < 2.5
    assert float(wide["bottle_speed_mae"]) < 2.0
    assert float(wide["relative_speed_mae"]) < 2.5
    assert isinstance(wide["belt_stop_delay_sec"], float)
    assert isinstance(wide["belt_restart_delay_sec"], float)

    zero_gt = by_id["held_out_disagreement_empty_reverse"]
    assert zero_gt["gt_count"] == 0
    assert zero_gt["system_confirmed_count"] == 0
    assert zero_gt["pct_count_error"] == "N/A"
    assert zero_gt["reverse_count"] == 1
    assert float(zero_gt["belt_speed_mae"]) < 2.0
    assert float(zero_gt["bottle_speed_mae"]) < 2.5

    persp = by_id["held_out_calibrated_perspective"]
    assert persp["calibration_mode"] == "homography_4pt"
    assert persp["units"] == "cm/s"
    assert persp["matched_tp"] == 1
    assert float(persp["belt_speed_mae"]) < 1.5
    assert float(persp["bottle_speed_mae"]) < 0.5
    assert float(persp["relative_speed_mae"]) < 1.5


def test_finetuning_gate_triggers_only_on_real_detection_gaps() -> None:
    syn_ok = assess_finetuning_need(
        [{"clip_id": "syn", "detector_mode": "yolo11n", "source_provenance": "synthetic", "recall": 1.0, "precision": 1.0}]
    )
    assert syn_ok["finetuning_recommended"] is False

    real_poor = assess_finetuning_need(
        [{"clip_id": "real1", "detector_mode": "yolo11n", "source_provenance": "real", "recall": 0.72, "precision": 0.88}]
    )
    assert real_poor["finetuning_recommended"] is True
    assert "real1" in real_poor["low_accuracy_yolo_clips"]
