"""Stage 4 unit tests for pure-logic LineCounter (synthetic scenarios)."""

from __future__ import annotations

import math

import pytest

from config import AppConfig, CounterConfig
from counter import LineCounter
from models import (
    BoundingBox,
    CountStatus,
    ProcessedGeometry,
    Track,
    TrackStatus,
)


def _make_geometry(
    line_start: tuple[float, float] = (320.0, 72.0),
    line_end: tuple[float, float] = (320.0, 245.0),
    forward_direction: tuple[float, float] = (1.0, 0.0),
    dead_zone_px: float = 16.0,
) -> ProcessedGeometry:
    return ProcessedGeometry(
        width=640,
        height=360,
        belt_polygon=((32.0, 72.0), (608.0, 72.0), (608.0, 248.0), (32.0, 248.0)),
        belt_surface_roi=((50.0, 236.0), (590.0, 236.0), (590.0, 254.0), (50.0, 254.0)),
        line_start=line_start,
        line_end=line_end,
        forward_direction=forward_direction,
        dead_zone_px=dead_zone_px,
        min_box_area_px=90.0,
    )


def _trk(
    tid: int,
    cx: float,
    bottom_y: float = 234.0,
    w: float = 30.0,
    h: float = 90.0,
    status: TrackStatus = TrackStatus.OBSERVED,
    session_id: str = "session-0",
    merged: bool = False,
) -> Track:
    return Track(
        track_id=tid,
        bbox=BoundingBox(cx - w * 0.5, bottom_y - h, cx + w * 0.5, bottom_y),
        confidence=0.85,
        class_id=39,
        class_name="bottle",
        status=status,
        session_id=session_id,
        is_merged_candidate=merged,
    )


def test_normal_crossing_and_arbitrary_angle_line() -> None:
    # Diagonal line from (400, 80) to (240, 240) has unit normal (+1/sqrt(2), +1/sqrt(2))
    # aligned with forward_direction=(1, 1).
    geom = _make_geometry(
        line_start=(400.0, 80.0),
        line_end=(240.0, 240.0),
        forward_direction=(1.0, 1.0),
        dead_zone_px=12.0,
    )
    counter = LineCounter(CounterConfig(), geom)
    events = []
    # Bottle moves along (pos, pos - 160), crossing perpendicular through midpoint (320, 160).
    for i in range(25):
        pos = 240.0 + i * 7.0
        bottom_y = pos - 160.0
        events.extend(counter.update([_trk(1, cx=pos, bottom_y=bottom_y)], timestamp=i * 0.04))

    assert counter.confirmed_count == 1
    assert counter.uncertain_count == 0
    assert len(events) == 1
    assert events[0].status == CountStatus.CONFIRMED
    assert events[0].track_id == 1


def test_mixed_sizes_uneven_spacing_and_single_large_bottle() -> None:
    geom = _make_geometry()
    counter = LineCounter(CounterConfig(), geom)

    # Bottle 1 (small), Bottle 2 (medium), Bottle 3 (single very large bottle from start).
    for i in range(40):
        t = i * 0.04
        tracks = [
            _trk(1, cx=120.0 + i * 12.0, w=18.0, h=50.0),
            _trk(2, cx=80.0 + i * 12.0, w=30.0, h=90.0),
            _trk(3, cx=20.0 + i * 12.0, w=65.0, h=140.0),
        ]
        counter.update(tracks, timestamp=t)

    assert counter.confirmed_count == 3
    assert counter.uncertain_count == 0


def test_touching_bottles_with_distinct_ids_count_separately() -> None:
    geom = _make_geometry()
    counter = LineCounter(CounterConfig(), geom)

    for i in range(30):
        t = i * 0.04
        # Two bottles touching side-by-side (width=28, centers 28px apart) moving together.
        x1 = 220.0 + i * 8.0
        x2 = x1 - 28.0
        counter.update([_trk(10, cx=x1, w=28.0), _trk(11, cx=x2, w=28.0)], timestamp=t)

    assert counter.confirmed_count == 2
    assert counter.uncertain_count == 0


def test_ambiguous_merged_box_flagged_uncertain_not_estimated_by_area() -> None:
    geom = _make_geometry()
    counter = LineCounter(CounterConfig(), geom)

    # Two upstream bottles approach the line, then collapse into a single wide box across the line.
    for i in range(6):
        x = 240.0 + i * 10.0
        counter.update([_trk(1, cx=x, w=28.0), _trk(2, cx=x - 30.0, w=28.0)], timestamp=i * 0.04)

    for i in range(6, 16):
        x = 290.0 + (i - 6) * 10.0
        counter.update([_trk(99, cx=x, w=62.0)], timestamp=i * 0.04)

    assert counter.confirmed_count == 0
    assert counter.uncertain_count >= 1


def test_split_duplicate_fragment_does_not_double_count() -> None:
    geom = _make_geometry()
    counter = LineCounter(CounterConfig(), geom)

    for i in range(25):
        x = 240.0 + i * 8.0
        tracks = [_trk(1, cx=x, w=30.0)]
        # Temporary split fragment spawns near the line while ID 1 stays active.
        if 10 <= i <= 15:
            tracks.append(_trk(50, cx=x + 8.0, w=16.0))
        counter.update(tracks, timestamp=i * 0.04)

    assert counter.confirmed_count == 1


def test_merge_then_split_with_recovered_ids_counts_both() -> None:
    geom = _make_geometry()
    counter = LineCounter(CounterConfig(max_gap_frames=5, max_gap_seconds=0.5), geom)

    for i in range(6):
        x = 240.0 + i * 10.0
        counter.update([_trk(1, cx=x, w=28.0), _trk(2, cx=x - 32.0, w=28.0)], timestamp=i * 0.04)

    # Brief 2-frame merge right at the line.
    for i in range(6, 8):
        x = 290.0 + (i - 6) * 10.0
        counter.update([_trk(88, cx=x, w=60.0)], timestamp=i * 0.04)

    # Both IDs recover cleanly downstream.
    for i in range(8, 20):
        x = 310.0 + (i - 8) * 10.0
        counter.update([_trk(1, cx=x + 15.0, w=28.0), _trk(2, cx=x - 15.0, w=28.0)], timestamp=i * 0.04)

    assert counter.confirmed_count == 2
    assert counter.uncertain_count == 0


def test_slowdown_stop_on_line_restart_and_jitter() -> None:
    geom = _make_geometry(dead_zone_px=16.0)
    counter = LineCounter(CounterConfig(), geom)

    t = 0.0
    # 1. Slow approach upstream -> stops right on the counting line (x=320) for 35 frames.
    xs_approach = [260.0, 272.0, 284.0, 296.0, 308.0, 316.0, 320.0]
    for x in xs_approach:
        counter.update([_trk(1, cx=x)], timestamp=t)
        t += 0.04
    assert counter.confirmed_count == 0

    # Jitter on line (+/- 6 px inside +/-16 px dead zone) while belt is stopped.
    for j in range(35):
        jitter_x = 320.0 + (6.0 if j % 2 == 0 else -6.0)
        counter.update([_trk(1, cx=jitter_x)], timestamp=t)
        t += 0.04
    assert counter.confirmed_count == 0

    # Brief single-frame dip across +dz then back into dead zone (must NOT count).
    counter.update([_trk(1, cx=338.0)], timestamp=t)
    t += 0.04
    counter.update([_trk(1, cx=325.0)], timestamp=t)
    t += 0.04
    assert counter.confirmed_count == 0

    # 2. Belt restarts and bottle completes forward crossing.
    for x in [338.0, 348.0, 358.0, 368.0]:
        counter.update([_trk(1, cx=x)], timestamp=t)
        t += 0.04
    assert counter.confirmed_count == 1

    # Additional stop/jitter downstream does not double-count.
    for j in range(10):
        counter.update([_trk(1, cx=368.0 + (2.0 if j % 2 == 0 else -2.0))], timestamp=t)
        t += 0.04
    assert counter.confirmed_count == 1


def test_temporary_occlusion_and_predicted_only_never_confirms() -> None:
    geom = _make_geometry(dead_zone_px=12.0)
    counter = LineCounter(CounterConfig(max_gap_frames=5, max_gap_seconds=0.5), geom)

    # Observed upstream.
    for i in range(4):
        counter.update([_trk(5, cx=260.0 + i * 12.0)], timestamp=i * 0.04)

    # Predicted-only positions downstream must NOT confirm!
    for i in range(4, 7):
        counter.update(
            [_trk(5, cx=340.0 + (i - 4) * 8.0, status=TrackStatus.PREDICTED)],
            timestamp=i * 0.04,
        )
    assert counter.confirmed_count == 0

    # Brief 2-frame total occlusion across the line (total unobserved gap = 5 <= max_gap_frames),
    # then observed downstream -> confirms cleanly.
    for i in range(7, 9):
        counter.update([], timestamp=i * 0.04)
    for i in range(9, 13):
        counter.update([_trk(5, cx=350.0 + (i - 9) * 8.0, status=TrackStatus.OBSERVED)], timestamp=i * 0.04)

    assert counter.confirmed_count == 1

    # Excessively long gap (> max_gap_frames) resets unconfirmed upstream continuity.
    for i in range(20, 24):
        counter.update([_trk(6, cx=260.0 + (i - 20) * 10.0)], timestamp=i * 0.04)
    # 10-frame gap (> max_gap_frames=5) before appearing downstream -> must NOT count.
    for i in range(24, 34):
        counter.update([], timestamp=i * 0.04)
    for i in range(34, 38):
        counter.update([_trk(6, cx=350.0 + (i - 34) * 8.0)], timestamp=i * 0.04)
    assert counter.confirmed_count == 1


def test_id_switch_before_and_after_crossing() -> None:
    geom = _make_geometry(dead_zone_px=12.0)
    cfg = CounterConfig(id_reconciliation_max_dist_px=45.0, id_reconciliation_max_gap_sec=0.4)
    counter = LineCounter(cfg, geom)

    # Case 1: ID switches from 1 -> 2 BEFORE crossing.
    for i in range(4):
        counter.update([_trk(1, cx=260.0 + i * 10.0, w=30.0, h=90.0)], timestamp=i * 0.04)
    # ID 1 drops; ID 2 appears nearby on next frame and crosses -> must count 1.
    for i in range(4, 12):
        counter.update([_trk(2, cx=300.0 + (i - 4) * 10.0, w=30.0, h=90.0)], timestamp=i * 0.04)
    assert counter.confirmed_count == 1

    # Case 2: ID switches from 2 -> 3 AFTER crossing (downstream) and jitters -> must NOT double-count.
    counter.update([_trk(3, cx=380.0, w=30.0, h=90.0)], timestamp=12 * 0.04)
    counter.update([_trk(3, cx=385.0, w=30.0, h=90.0)], timestamp=13 * 0.04)
    assert counter.confirmed_count == 1


def test_close_consecutive_distinct_bottles_not_suppressed() -> None:
    geom = _make_geometry(dead_zone_px=12.0)
    counter = LineCounter(CounterConfig(), geom)

    # Bottle 1 leads, Bottle 2 trails closely right behind it (both active simultaneously).
    for i in range(30):
        counter.update(
            [_trk(1, cx=240.0 + i * 8.0), _trk(2, cx=205.0 + i * 8.0)],
            timestamp=i * 0.04,
        )
    assert counter.confirmed_count == 2


def test_reverse_crossing_and_downstream_appearance() -> None:
    geom = _make_geometry(dead_zone_px=12.0)
    counter = LineCounter(CounterConfig(), geom)

    # Track 10 first appears downstream and moves further downstream -> must NOT count.
    for i in range(6):
        evts = counter.update([_trk(10, cx=350.0 + i * 10.0)], timestamp=i * 0.04)
        assert evts == []
    assert counter.confirmed_count == 0

    # Track 11 starts downstream and moves backward across line -> must NOT count;
    # reverse event MUST be emitted in return list with CountStatus.REVERSE.
    emitted_reverse = []
    for i in range(6, 20):
        emitted_reverse.extend(counter.update([_trk(11, cx=360.0 - (i - 6) * 10.0)], timestamp=i * 0.04))
    assert counter.confirmed_count == 0
    assert counter.uncertain_count == 0
    assert counter.reverse_count == 1
    assert len(emitted_reverse) == 1
    assert emitted_reverse[0].status == CountStatus.REVERSE
    assert emitted_reverse[0].direction_sign == -1
    assert emitted_reverse[0].reason == "reverse_crossing_ignored"


def test_downstream_born_identity_reversing_upstream_then_forward_never_counts() -> None:
    """Finding 7 regression: a track first observed downstream never counts even after backing up."""
    geom = _make_geometry(dead_zone_px=12.0)
    counter = LineCounter(CounterConfig(), geom)

    t = 0.0
    # Born downstream.
    for x in (350.0, 355.0, 360.0):
        counter.update([_trk(21, cx=x)], timestamp=t)
        t += 0.04
    # Backs up upstream (e.g. belt jogs backward).
    rev_events = []
    for x in (330.0, 310.0, 290.0, 280.0):
        rev_events.extend(counter.update([_trk(21, cx=x)], timestamp=t))
        t += 0.04
    assert len(rev_events) == 1
    assert rev_events[0].status == CountStatus.REVERSE

    # Moves forward across the line again -> MUST remain ineligible and never count.
    for x in (295.0, 315.0, 340.0, 355.0, 370.0):
        evts = counter.update([_trk(21, cx=x)], timestamp=t)
        assert all(e.status != CountStatus.CONFIRMED for e in evts)
        t += 0.04
    assert counter.confirmed_count == 0


def test_counted_identity_retention_and_bounded_eviction() -> None:
    """Finding 2 regression: active counted tracks stay protected; expired ones obey bounded LRU."""
    geom = _make_geometry(dead_zone_px=10.0)
    cfg = CounterConfig(max_track_history=10, track_ttl_seconds=0.2)  # cap = max(64, 10*4) = 64
    counter = LineCounter(cfg, geom)

    t = 0.0
    # Count Track 1 and keep Track 1 continuously active downstream while 70 others cross.
    for step in range(10):
        counter.update([_trk(1, cx=275.0 + step * 10.0)], timestamp=t)
        t += 0.04
    assert counter.confirmed_count == 1

    for bottle_idx in range(2, 72):
        for step in range(10):
            counter.update(
                [_trk(1, cx=420.0), _trk(bottle_idx, cx=275.0 + step * 10.0)],
                timestamp=t,
            )
            t += 0.04
        # Keep Track 1 alive across inter-bottle interval too.
        t += 0.10

    assert counter.confirmed_count == 71
    # Active Track 1 was NOT evicted from counted_track_keys despite >64 newer bottles.
    assert ("session-0", 1) in counter.counted_track_keys

    # Now let Track 2 (which is inactive and expired) get evicted after 65+ new inactive bottles.
    for bottle_idx in range(100, 170):
        for step in range(10):
            counter.update([_trk(bottle_idx, cx=275.0 + step * 10.0)], timestamp=t)
            t += 0.04
        t += 0.25  # Trigger TTL eviction of inactive tracks.

    assert len(counter.counted_track_keys) == 64
    assert ("session-0", 2) not in counter.counted_track_keys


def test_actual_frame_index_gap_enforces_missed_frame_limit() -> None:
    """Finding 6 regression: dropped live frames detected via frame_index even within max_gap_seconds."""
    geom = _make_geometry(dead_zone_px=10.0)
    cfg = CounterConfig(max_gap_frames=3, max_gap_seconds=1.0)
    counter = LineCounter(cfg, geom)

    # Observed upstream at frames 0, 1, 2.
    for f in range(3):
        counter.update([_trk(7, cx=280.0 + f * 8.0)], timestamp=f * 0.04, frame_index=f)

    # Live buffer drops 6 frames -> next frame_index is 9 (gap=7 > max_gap_frames+1=4), dt=0.36s < 1.0s.
    # Because true frame_index is passed, upstream continuity resets instead of blindly counting.
    for f in range(9, 13):
        counter.update([_trk(7, cx=345.0 + (f - 9) * 8.0)], timestamp=f * 0.04, frame_index=f)

    assert counter.confirmed_count == 0


def test_out_of_segment_crossing_ignored() -> None:
    # Line only spans y=[100..200], while bottle contact point is at y=234 (below segment end).
    geom = _make_geometry(line_start=(320.0, 100.0), line_end=(320.0, 200.0))
    counter = LineCounter(CounterConfig(), geom)

    for i in range(20):
        counter.update([_trk(1, cx=260.0 + i * 10.0, bottom_y=234.0)], timestamp=i * 0.04)
    assert counter.confirmed_count == 0


def test_expired_track_and_stream_reconnection_preserve_totals() -> None:
    geom = _make_geometry(dead_zone_px=12.0)
    cfg = CounterConfig(track_ttl_seconds=0.5, max_gap_seconds=0.3, id_reconciliation_max_gap_sec=0.2)
    counter = LineCounter(cfg, geom)

    # First bottle crosses in session-0.
    for i in range(18):
        counter.update([_trk(1, cx=260.0 + i * 10.0, session_id="session-0")], timestamp=i * 0.04)
    assert counter.confirmed_count == 1

    # Second bottle starts upstream in session-0, then stream disconnects/reconnects.
    counter.update([_trk(2, cx=280.0, session_id="session-0")], timestamp=1.0)
    counter.update([_trk(2, cx=290.0, session_id="session-0")], timestamp=1.04)

    # Stream reconnects at t=5.0 with discontinuity=True and new session-1 reusing ID 1!
    for j in range(12):
        # Bottle appears downstream after reconnect -> must NOT count, yet previous count=1 is preserved!
        counter.update(
            [_trk(1, cx=350.0 + j * 8.0, session_id="session-1")],
            timestamp=5.0 + j * 0.04,
            discontinuity=(j == 0),
        )
    assert counter.confirmed_count == 1

    # New upstream bottle in session-1 (ID 3) crosses properly -> increments to 2.
    for j in range(18):
        counter.update(
            [_trk(3, cx=260.0 + j * 10.0, session_id="session-1")],
            timestamp=7.0 + j * 0.04,
        )
    assert counter.confirmed_count == 2


def test_long_running_memory_stability() -> None:
    geom = _make_geometry(dead_zone_px=10.0)
    cfg = CounterConfig(max_track_history=50, track_ttl_seconds=0.2)
    counter = LineCounter(cfg, geom)

    t = 0.0
    for bottle_idx in range(1, 301):
        # Each bottle crosses cleanly over 10 frames, with a 0.3s gap between bottles to trigger TTL eviction.
        for step in range(10):
            counter.update([_trk(bottle_idx, cx=275.0 + step * 10.0)], timestamp=t)
            t += 0.04
        t += 0.30

    assert counter.confirmed_count == 300
    assert counter.active_track_count <= cfg.max_track_history
    assert len(counter.confirmed_events) <= cfg.max_track_history * 4
    assert len(counter.counted_track_keys) <= cfg.max_track_history * 4
