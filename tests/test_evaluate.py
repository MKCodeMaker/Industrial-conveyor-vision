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
from evaluate import (
    _evaluate_clip_entry,
    _extract_manifest_cli_overrides,
    assess_finetuning_need,
    run_evaluation,
)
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
    assert zero_gt["crossing_gt_status"] == "verified_zero"
    assert zero_gt["system_confirmed_count"] == 0
    assert zero_gt["pct_count_error"] == "N/A"
    assert zero_gt["reverse_count"] == 1
    assert zero_gt["stop_intervals_total"] == 0
    assert zero_gt["false_stop_frames"] == 0
    assert float(zero_gt["belt_speed_mae"]) < 2.0
    assert float(zero_gt["bottle_speed_mae"]) < 2.5

    persp = by_id["held_out_calibrated_perspective"]
    assert persp["calibration_mode"] == "homography_4pt"
    assert persp["units"] == "cm/s"
    assert persp["matched_tp"] == 1
    assert float(persp["belt_speed_mae"]) < 1.5
    assert float(persp["bottle_speed_mae"]) < 0.5
    assert float(persp["relative_speed_mae"]) < 1.5


def test_finetuning_gate_handles_na_weak_synthetic_strong_real_and_weak_real() -> None:
    syn_ok = assess_finetuning_need(
        [{"clip_id": "syn", "detector_mode": "yolo11n", "source_provenance": "synthetic", "recall": 1.0, "precision": 1.0}]
    )
    assert syn_ok["finetuning_recommended"] is False

    # Weak synthetic clip + real clip missing GT ("N/A") must NOT crash or recommend fine-tuning.
    na_real = assess_finetuning_need(
        [
            {"clip_id": "syn_weak", "detector_mode": "yolo11n", "source_provenance": "synthetic", "recall": 0.65, "precision": 0.80},
            {"clip_id": "real_unlabeled", "detector_mode": "yolo11n", "source_provenance": "real", "recall": "N/A", "precision": "N/A"},
        ]
    )
    assert na_real["finetuning_recommended"] is False
    assert na_real["real_clips_with_verified_gt"] == 0
    assert "syn_weak" in na_real["low_accuracy_synthetic_yolo_clips"]

    # Strong real clip must produce real-footage rationale without triggering fine-tuning.
    real_good = assess_finetuning_need(
        [
            {"clip_id": "syn_weak", "detector_mode": "yolo11n", "source_provenance": "synthetic", "recall": 0.65, "precision": 0.80},
            {"clip_id": "real_ok", "detector_mode": "yolo11n", "source_provenance": "real", "recall": 0.98, "precision": 0.99},
        ]
    )
    assert real_good["finetuning_recommended"] is False
    assert "0.990" in real_good["rationale"] and "0.980" in real_good["rationale"]

    real_poor = assess_finetuning_need(
        [{"clip_id": "real1", "detector_mode": "yolo11n", "source_provenance": "real", "recall": 0.72, "precision": 0.88}]
    )
    assert real_poor["finetuning_recommended"] is True
    assert "real1" in real_poor["low_accuracy_real_yolo_clips"]


def test_external_speed_references_missing_gt_and_multi_stop_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build synthetic video with two moving-belt -> stop -> moving-belt cycles so multi-stop detection
    # and external timestamp + physical-object speed reference matching are exercised end to end.
    vid = tmp_path / "ext_clip.mp4"
    fps = 25.0
    dt = 1.0 / fps
    n_frames = 100  # 4.0s
    # Stop 1: [0.60, 1.50] (long -> detected), Stop 2: [2.80, 3.05] (shorter than 0.50s dwell -> missed stop!)
    # Plus spurious stopped? No, belt keeps moving [0..0.60), [1.50..2.80), [3.05..4.00).
    rng = np.random.default_rng(99)
    tile = rng.integers(55, 165, size=(70, 1280), dtype=np.uint8)
    for x in range(10, 1280, 24):
        cv2.line(tile, (x, 4), (x + 10, 66), 230, 2)

    def b_vel(t: float) -> float:
        if 0.60 <= t <= 1.50 or 2.80 <= t <= 3.05:
            return 0.0
        return 70.0

    pos = [0.0]
    for k in range(1, n_frames):
        pos.append(pos[-1] + b_vel((k - 0.5) * dt) * dt)

    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    assert writer.isOpened()
    try:
        for k in range(n_frames):
            frm = np.full((360, 640, 3), 50, dtype=np.uint8)
            xs = (np.arange(568, dtype=np.float32) - pos[k]) % 1280.0
            mx = np.tile(xs, (70, 1))
            my = np.tile(np.arange(70, dtype=np.float32)[:, None], (1, 568))
            frm[210:280, 36:604] = cv2.cvtColor(
                cv2.remap(tile, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP),
                cv2.COLOR_GRAY2BGR,
            )
            writer.write(frm)
    finally:
        writer.release()

    # Physical bottle moves from x=210 at t=1.60 s at 120 px/s -> crosses x=320 at 1.60 + 110/120 = 2.517 s.
    class _MockYoloLike:
        def __init__(self, *a, **kw) -> None:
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
            t = pkt.timestamp
            if t < 1.60:
                return []
            cx = 210.0 + 120.0 * (t - 1.60)
            if cx > 590.0:
                return []
            return [
                Track(
                    track_id=42,
                    bbox=BoundingBox(cx - 18.0, 95.0, cx + 18.0, 205.0),
                    confidence=0.92,
                    class_id=39,
                    class_name="bottle",
                    status=TrackStatus.OBSERVED,
                    session_id=pkt.session_id,
                    frame_index=pkt.source_index,
                    timestamp=t,
                )
            ]

    monkeypatch.setattr("evaluate._prepare_warmed_detector_factory", lambda **kw: (lambda _c, _g: _MockYoloLike()))

    belt_ref_file = tmp_path / "ext_belt_ref.json"
    belt_ref_file.write_text(
        json.dumps(
            {
                "units": "px/s",
                "timestamp_tolerance_sec": 0.05,
                "samples": [
                    {"start_sec": 0.25, "end_sec": 0.55, "speed": 70.0},
                    {"start_sec": 1.15, "end_sec": 1.50, "speed": 0.0},
                    {"start_sec": 1.85, "end_sec": 2.75, "speed": 70.0},
                ],
            }
        ),
        encoding="utf-8",
    )

    bottle_ref_spec = {
        "units": "px/s",
        "timestamp_tolerance_sec": 0.05,
        "objects": [
            {
                "physical_id": "physical_bottle_A",
                "crossing_timestamp_sec": 2.52,
                "crossing_tolerance_sec": 0.35,
                "samples": [{"start_sec": 1.90, "end_sec": 2.70, "speed": 120.0}],
            }
        ],
    }

    # Case 1: missing crossings (null) + external references + 2 stop intervals (1 detected, 1 missed).
    entry_ext = {
        "clip_id": "ext_clip_missing_crossings",
        "split": "held_out",
        "scenario": "external_ref_multi_stop",
        "source_type": "video_file",
        "source_path": str(vid),
        "source_provenance": "synthetic",
        "belt_roi_norm": [[0.08, 0.583], [0.92, 0.583], [0.92, 0.778], [0.08, 0.778]],
        "bottle_roi_norm": [[0.05, 0.20], [0.95, 0.20], [0.95, 0.785], [0.05, 0.785]],
        "line_norm": [[0.50, 0.20], [0.50, 0.785]],
        "direction": [1.0, 0.0],
        "stop_intervals_sec": [[0.60, 1.50], [2.80, 3.05]],
        "crossings": None,
        "reference_belt_speed": str(belt_ref_file),
        "reference_bottle_speed": bottle_ref_spec,
    }
    res = _evaluate_clip_entry(entry_ext, tmp_path, {"crossing_min_offset_sec": -0.1, "crossing_tolerance_sec": 1.25}, warmup_frames=0)
    assert res["crossing_gt_status"] == "missing"
    assert res["gt_count"] == "N/A"
    assert res["precision"] == "N/A"
    assert res["recall"] == "N/A"
    assert res["pct_count_error"] == "N/A"
    assert res["stop_intervals_total"] == 2
    assert res["stop_intervals_detected"] == 1
    assert res["missed_stop_intervals"] == 1
    assert res["false_stop_frames"] == 0
    assert res["belt_speed_samples"] > 10
    assert float(res["belt_speed_mae"]) < 2.0
    assert res["bottle_speed_samples"] > 10
    assert float(res["bottle_speed_mae"]) < 1.0
    assert float(res["relative_speed_mae"]) < 2.0

    # Unit mismatch between external reference (cm/s) and active mode (px/s) must raise ValueError cleanly.
    bad_ref = {**entry_ext, "reference_belt_speed": {"units": "cm/s", "samples": [{"start_sec": 0.2, "end_sec": 0.5, "speed": 10.0}]}}
    with pytest.raises(ValueError, match="units"):
        _evaluate_clip_entry(bad_ref, tmp_path, {}, warmup_frames=0)


def test_manifest_camera_geometry_direction_and_calibration_resolution(tmp_path: Path) -> None:
    calib_file = tmp_path / "calibs" / "cam_topdown.json"
    from calibration import BeltCalibration

    cal = BeltCalibration.from_four_points(
        [(100.0, 60.0), (500.0, 60.0), (500.0, 300.0), (100.0, 300.0)],
        length_cm=100.0,
        width_cm=60.0,
        processed_size=(640, 360),
        source_identity="cam2",
    )
    cal.save(calib_file)

    entry = {
        "calibration_path": "calibs/cam_topdown.json",
        "belt_roi_norm": [[0.1, 0.2], [0.9, 0.2], [0.9, 0.8], [0.1, 0.8]],
        "bottle_roi_norm": [0.05, 0.1, 0.95, 0.1, 0.95, 0.9, 0.05, 0.9],
        "line_norm": [[0.1, 0.5], [0.9, 0.5]],
        "direction": [0.0, 1.0],
        "enable_lighting_normalization": True,
    }
    cli = _extract_manifest_cli_overrides(entry, manifest_dir=tmp_path)
    cfg = load_config(["--source", "cam2", *cli])
    assert Path(cfg.output.calibration_path).resolve() == calib_file.resolve()
    assert cfg.output.calibration_explicit is True
    assert cfg.geometry.forward_direction == (0.0, 1.0)
    assert cfg.geometry.counting_line_start_norm == (0.1, 0.5)
    assert cfg.geometry.belt_surface_roi_norm[2] == (0.9, 0.8)
    assert cfg.preprocess.enable_lighting_normalization is True
