"""Stage 4.1 integration tests for verify_stages_1_4.py (Findings 1, 3, 4, 5, 6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from config import AppConfig
from models import BoundingBox, DiscontinuityReason, FramePacket, TimestampQuality, Track, TrackStatus
from verify_stages_1_4 import match_events_to_ground_truth, run_verification


def _trk(
    tid: int,
    cx: float,
    session_id: str = "session-0",
    ts: float = 0.0,
    fidx: int = 0,
) -> Track:
    return Track(
        track_id=tid,
        bbox=BoundingBox(cx - 15.0, 140.0, cx + 15.0, 234.0),
        confidence=0.90,
        class_id=39,
        class_name="bottle",
        status=TrackStatus.OBSERVED,
        session_id=session_id,
        frame_index=fidx,
        timestamp=ts,
    )


class _ScriptedSource:
    def __init__(self, packets: list[FramePacket], fps: float = 25.0) -> None:
        self._packets = packets
        self._idx = 0
        self.declared_fps = fps
        self.source_resolution = (640, 360)
        self.processed_size = (640, 360)
        self.closed = False

        class _M:
            frames_emitted = 0
            corrupted_frames = 0

        self.metrics = _M()

    def open(self) -> None:
        return None

    def read(self) -> FramePacket | None:
        if self._idx >= len(self._packets):
            return None
        pkt = self._packets[self._idx]
        self._idx += 1
        self.metrics.frames_emitted += 1
        return pkt

    def close(self) -> None:
        self.closed = True


class _ScriptedDetector:
    def __init__(self, tracks_by_call: list[list[Track]], crash_on_call: int | None = None) -> None:
        self._tracks_by_call = tracks_by_call
        self._crash_on_call = crash_on_call
        self._calls = 0
        self.geometry_updates = 0

        class _DM:
            frames_processed = 0
            raw_detections = 0
            tracks_emitted = 0
            untracked_detections = 0
            filtered_out_area = 0
            filtered_out_roi = 0
            avg_latency_ms = 1.0
            p95_latency_ms = 1.0
            avg_fps = 1000.0
            last_latency_ms = 1.0

        self.metrics = _DM()

    def update_geometry(self, geometry: Any) -> None:
        self.geometry_updates += 1

    def update(self, packet: FramePacket) -> list[Track]:
        if self._crash_on_call is not None and self._calls == self._crash_on_call:
            raise KeyboardInterrupt("Simulated Ctrl-C interruption")
        trks = self._tracks_by_call[self._calls]
        self._calls += 1
        self.metrics.frames_processed += 1
        self.metrics.raw_detections += len(trks)
        self.metrics.tracks_emitted += len(trks)
        return trks


def _pkt(
    idx: int,
    ts: float,
    w: int = 640,
    h: int = 360,
    disc: bool = False,
    reason: DiscontinuityReason = DiscontinuityReason.NONE,
    session_id: str = "session-0",
) -> FramePacket:
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    return FramePacket(
        frame=frame,
        raw_gray=np.zeros((h, w), dtype=np.uint8),
        timestamp=ts,
        source_index=idx,
        timestamp_quality=TimestampQuality.SOURCE_PTS,
        discontinuity=disc,
        discontinuity_reason=reason,
        session_id=session_id,
    )


def test_incremental_jsonl_preserves_events_on_interruption(tmp_path: Path) -> None:
    """Finding 4 regression: events emitted before KeyboardInterrupt are already flushed to disk."""
    packets = [_pkt(i, i * 0.04, disc=(i == 0), reason=DiscontinuityReason.STREAM_START if i == 0 else DiscontinuityReason.NONE) for i in range(15)]
    tracks_by_call = [[_trk(1, cx=260.0 + i * 12.0, ts=i * 0.04, fidx=i)] for i in range(15)]

    src = _ScriptedSource(packets)
    det = _ScriptedDetector(tracks_by_call, crash_on_call=12)
    log_path = tmp_path / "events.jsonl"

    with pytest.raises(KeyboardInterrupt):
        run_verification(
            cfg=AppConfig(),
            out_video=None,
            events_log=str(log_path),
            source_obj=src,  # type: ignore[arg-type]
            detector_obj=det,
        )

    assert src.closed is True
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["status"] == "confirmed"
    assert lines[0]["track_id"] == 1


def test_discontinuity_forwarding_frame_index_and_reverse_logging(tmp_path: Path) -> None:
    """Findings 3, 5, 6 regression: forward discontinuities, true source_index, and log reverse events."""
    packets: list[FramePacket] = []
    tracks_by_call: list[list[Track]] = []

    # 1. Bottle 1 crosses forward (frames 0..11).
    for i in range(12):
        packets.append(_pkt(i, i * 0.04, disc=(i == 0), reason=DiscontinuityReason.STREAM_START if i == 0 else DiscontinuityReason.NONE))
        tracks_by_call.append([_trk(1, cx=265.0 + i * 10.0, ts=i * 0.04, fidx=i)])

    # 2. Bottle 2 starts upstream (frames 12..14), then TIMESTAMP_GAP at frame 15 ->
    #    Bottle 2 appears downstream at frame 16, must NOT count because timestamp gap reset stale upstream state.
    for i in range(12, 15):
        packets.append(_pkt(i, i * 0.04))
        tracks_by_call.append([_trk(2, cx=270.0 + (i - 12) * 10.0, ts=i * 0.04, fidx=i)])

    packets.append(_pkt(15, 2.0, disc=True, reason=DiscontinuityReason.TIMESTAMP_GAP))
    tracks_by_call.append([_trk(2, cx=350.0, ts=2.0, fidx=15)])
    packets.append(_pkt(16, 2.04))
    tracks_by_call.append([_trk(2, cx=365.0, ts=2.04, fidx=16)])

    # 3. RECONNECT at frame 20 (source_index jumps over dropped frames 17..19) + reverse bottle in session-1.
    for idx_offset, cx in enumerate([355.0, 345.0, 320.0, 290.0, 275.0]):
        fidx = 20 + idx_offset
        ts = 5.0 + idx_offset * 0.04
        packets.append(
            _pkt(
                fidx,
                ts,
                disc=(idx_offset == 0),
                reason=DiscontinuityReason.RECONNECT if idx_offset == 0 else DiscontinuityReason.NONE,
                session_id="session-1",
            )
        )
        tracks_by_call.append([_trk(1, cx=cx, session_id="session-1", ts=ts, fidx=fidx)])

    src = _ScriptedSource(packets)
    det = _ScriptedDetector(tracks_by_call)
    log_path = tmp_path / "events.jsonl"

    summary = run_verification(
        cfg=AppConfig(),
        out_video=None,
        events_log=str(log_path),
        source_obj=src,  # type: ignore[arg-type]
        detector_obj=det,
    )

    assert summary["confirmed_count"] == 1
    assert summary["reverse_count"] == 1
    assert summary["uncertain_count"] == 0

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["status"] == "confirmed"
    assert lines[1]["status"] == "reverse"
    assert lines[1]["direction_sign"] == -1


def test_event_level_ground_truth_matching() -> None:
    """Finding 1 helper test: 1-to-1 matching detects misses, duplicates, and stop false counts."""
    events = [
        {"status": "confirmed", "timestamp_sec": 1.35},
        {"status": "confirmed", "timestamp_sec": 3.25},
        {"status": "confirmed", "timestamp_sec": 42.0},  # False count during belt stop!
        {"status": "reverse", "timestamp_sec": 5.0},
    ]
    gt = [1.10, 3.00, 8.00]
    res = match_events_to_ground_truth(
        events, gt, tolerance_sec=0.5, stop_intervals=[(39.5, 50.4)]
    )
    assert res["gt_count"] == 3
    assert res["system_confirmed_count"] == 3
    assert res["matched_tp"] == 2
    assert res["missed_fn"] == 1
    assert res["duplicate_or_fp"] == 1
    assert res["false_counts_during_stop"] == 1

    # Tightly spaced touching bottles (0.40s apart) with 0.30s confirmation delay must still match 2/2.
    tight_gt = [10.00, 10.40]
    tight_evts = [
        {"status": "confirmed", "timestamp_sec": 10.30},
        {"status": "confirmed", "timestamp_sec": 10.70},
    ]
    tight_res = match_events_to_ground_truth(tight_evts, tight_gt, tolerance_sec=0.60)
    assert tight_res["matched_tp"] == 2
    assert tight_res["missed_fn"] == 0
    assert tight_res["duplicate_or_fp"] == 0
