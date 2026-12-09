"""Stage 3 unit tests for detector.py and tracker.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import yaml

from config import AppConfig, DetectorConfig
from detector import BottleDetectorTracker
from models import DiscontinuityReason, FramePacket, TimestampQuality, TrackStatus


@dataclass
class _FakeBoxes:
    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray
    id: np.ndarray | None

    def __len__(self) -> int:
        return len(self.xyxy)


@dataclass
class _FakeResult:
    boxes: _FakeBoxes | None


class _FakeTracker:
    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1


class _FakePredictor:
    def __init__(self) -> None:
        self.trackers = [_FakeTracker()]


class _FakeModel:
    def __init__(self, names: dict[int, str] | None = None) -> None:
        self.names = names if names is not None else {0: "person", 39: "bottle"}
        self.predictor = _FakePredictor()
        self.calls: list[dict[str, Any]] = []
        self.next_results: list[_FakeResult] = []

    def track(self, **kwargs: Any) -> list[_FakeResult]:
        self.calls.append(kwargs)
        return self.next_results


def _make_packet(idx: int = 0, disc: bool = False, reason: DiscontinuityReason = DiscontinuityReason.NONE) -> FramePacket:
    return FramePacket(
        frame=np.zeros((360, 640, 3), dtype=np.uint8),
        timestamp=idx * 0.04,
        source_index=idx,
        timestamp_quality=TimestampQuality.SOURCE_PTS,
        discontinuity=disc,
        discontinuity_reason=reason,
        session_id="session-0",
    )


def test_tracker_yaml_aligned_with_detector_conf() -> None:
    cfg = AppConfig()
    with open(cfg.detector.tracker_config_path, "r", encoding="utf-8") as fh:
        trk_cfg = yaml.safe_load(fh)
    assert trk_cfg["tracker_type"] == "bytetrack"
    assert float(trk_cfg["track_low_thresh"]) >= cfg.detector.conf_threshold
    assert float(trk_cfg["track_high_thresh"]) >= float(trk_cfg["track_low_thresh"])


def test_class_mapping_validation() -> None:
    cfg = AppConfig()
    geom = cfg.to_processed_geometry(640, 360)
    bad_model = _FakeModel(names={0: "person"})
    with pytest.raises(ValueError):
        BottleDetectorTracker(cfg.detector, geom, model=bad_model)

    ok_model = _FakeModel(names={39: "bottle"})
    det = BottleDetectorTracker(cfg.detector, geom, model=ok_model)
    assert det.verified_names == {39: "bottle"}


def test_empty_and_untracked_detections_return_no_fake_tracks() -> None:
    cfg = AppConfig()
    geom = cfg.to_processed_geometry(640, 360)
    model = _FakeModel()
    det = BottleDetectorTracker(cfg.detector, geom, model=model)

    model.next_results = []
    assert det.update(_make_packet(0)) == []

    model.next_results = [
        _FakeResult(
            boxes=_FakeBoxes(
                xyxy=np.array([[200.0, 120.0, 240.0, 230.0]]),
                conf=np.array([0.85]),
                cls=np.array([39.0]),
                id=None,
            )
        )
    ]
    assert det.update(_make_packet(1)) == []
    assert det.metrics.untracked_detections == 1


def test_roi_and_area_filtering_keeps_valid_small_bottles() -> None:
    cfg = AppConfig()
    geom = cfg.to_processed_geometry(640, 360)
    model = _FakeModel()
    det = BottleDetectorTracker(cfg.detector, geom, model=model)

    # Box 0: valid bottle inside belt polygon (x=[200..240], y=[120..235], bottom_center=(220,235))
    # Box 1: tiny noise box (< min_box_area_px ~ 92px^2): 4x4 = 16 px^2
    # Box 2: outside belt polygon (on lower stationary rail/floor y=[280..350])
    # Box 3: valid small bottle inside belt polygon (14x24 = 336 px^2 > 92 px^2)
    model.next_results = [
        _FakeResult(
            boxes=_FakeBoxes(
                xyxy=np.array(
                    [
                        [200.0, 120.0, 240.0, 235.0],
                        [150.0, 180.0, 154.0, 184.0],
                        [200.0, 280.0, 240.0, 350.0],
                        [300.0, 200.0, 314.0, 224.0],
                    ]
                ),
                conf=np.array([0.85, 0.40, 0.90, 0.14]),
                cls=np.array([39.0, 39.0, 39.0, 39.0]),
                id=np.array([1.0, 2.0, 3.0, 4.0]),
            )
        )
    ]

    tracks = det.update(_make_packet(0))
    assert [t.track_id for t in tracks] == [1, 4]
    assert all(t.status == TrackStatus.OBSERVED for t in tracks)
    assert det.metrics.filtered_out_area == 1
    assert det.metrics.filtered_out_roi == 1
    # Verify ByteTrack call arguments.
    call = model.calls[-1]
    assert call["persist"] is True
    assert call["classes"] == [39]
    assert call["device"] == "cpu"
    assert call["conf"] == pytest.approx(cfg.detector.conf_threshold)


def test_discontinuity_resets_tracker_and_updates_session_epoch() -> None:
    cfg = AppConfig()
    geom = cfg.to_processed_geometry(640, 360)
    model = _FakeModel()
    det = BottleDetectorTracker(cfg.detector, geom, model=model)

    model.next_results = [
        _FakeResult(
            boxes=_FakeBoxes(
                xyxy=np.array([[200.0, 120.0, 240.0, 235.0]]),
                conf=np.array([0.85]),
                cls=np.array([39.0]),
                id=np.array([1.0]),
            )
        )
    ]

    t0 = det.update(_make_packet(0, disc=True, reason=DiscontinuityReason.STREAM_START))
    assert model.predictor.trackers[0].reset_calls == 0

    t1 = det.update(_make_packet(1, disc=True, reason=DiscontinuityReason.RECONNECT))
    assert model.predictor.trackers[0].reset_calls == 1
    assert t1[0].session_id != t0[0].session_id
