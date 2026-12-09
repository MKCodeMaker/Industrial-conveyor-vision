"""Stage 2 unit tests for video_io.py and preprocess.py (mocked/synthetic)."""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import cv2
import numpy as np
import pytest

from config import PreprocessConfig, SourceConfig
from models import DiscontinuityReason, FramePacket, TimestampQuality
from preprocess import LightingNormalizer
from video_io import FrameSource, SourceOpenError, SourceReadError


class _FakeCapture:
    """Deterministic fake cv2.VideoCapture for testing offline and live edge cases."""

    def __init__(
        self,
        items: list[tuple[bool, np.ndarray | None, float]],
        fps: float = 25.0,
        opened: bool = True,
        fail_after: int | None = None,
    ) -> None:
        self._items = items
        self._idx = 0
        self._fps = fps
        self._opened = opened
        self._fail_after = fail_after
        self._last_pts_ms = 0.0
        self.released = False
        self.props_set: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop: int, value: float) -> bool:
        self.props_set[prop] = value
        return True

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self._last_pts_ms
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._fail_after is not None and self._idx >= self._fail_after:
            return False, None
        if self._idx >= len(self._items):
            return False, None
        ret, frame, pts_ms = self._items[self._idx]
        self._idx += 1
        self._last_pts_ms = pts_ms
        return ret, frame

    def release(self) -> None:
        self.released = True
        self._opened = False


def _make_bgr(w: int = 960, h: int = 540, value: int = 128) -> np.ndarray:
    rng = np.random.default_rng(42)
    base = np.full((h, w, 3), value, dtype=np.uint8)
    noise = rng.integers(-15, 16, size=(h, w, 3), dtype=np.int16)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_offline_eof_and_resource_cleanup() -> None:
    frames = [(True, _make_bgr(), i * 40.0) for i in range(3)]
    fake_cap = _FakeCapture(frames, fps=25.0)
    cfg = SourceConfig(source="dummy.mp4", target_width=640, is_live=False)

    with FrameSource(cfg, capture_factory=lambda _: fake_cap) as src:
        out: list[FramePacket] = []
        while (pkt := src.read()) is not None:
            out.append(pkt)
        assert src.read() is None

    assert len(out) == 3
    assert [p.source_index for p in out] == [0, 1, 2]
    assert all(p.frame.shape == (360, 640, 3) for p in out)
    assert all(p.raw_gray is not None and p.raw_gray.shape == (360, 640) for p in out)
    assert out[0].discontinuity is True
    assert out[0].discontinuity_reason == DiscontinuityReason.STREAM_START
    assert out[1].discontinuity is False
    assert src.metrics.eof_reached is True
    assert fake_cap.released is True


def test_missing_or_empty_source_raises_explicit_error() -> None:
    cfg = SourceConfig(source="does_not_exist_12345.mp4", is_live=False)
    with pytest.raises(SourceOpenError):
        FrameSource(cfg).open()

    empty_cap = _FakeCapture([], fps=25.0)
    with pytest.raises(SourceReadError):
        with FrameSource(SourceConfig(source="empty.mp4", is_live=False), capture_factory=lambda _: empty_cap) as src:
            src.read()


def test_invalid_duplicate_backward_and_fallback_timestamps() -> None:
    # Frame 0: 0ms (valid PTS)
    # Frame 1: 40ms (valid PTS)
    # Frame 2: 40ms (duplicate -> fallback to 80ms)
    # Frame 3: 20ms (backward -> fallback to 120ms)
    # Frame 4: NaN  (invalid -> fallback to 160ms)
    # Frame 5: 200ms (valid PTS resumes smoothly without jump)
    items = [
        (True, _make_bgr(), 0.0),
        (True, _make_bgr(), 40.0),
        (True, _make_bgr(), 40.0),
        (True, _make_bgr(), 20.0),
        (True, _make_bgr(), math.nan),
        (True, _make_bgr(), 200.0),
    ]
    fake_cap = _FakeCapture(items, fps=25.0)
    cfg = SourceConfig(source="timestamps.mp4", is_live=False, max_timestamp_gap_sec=0.5)

    with FrameSource(cfg, capture_factory=lambda _: fake_cap) as src:
        pkts = [src.read() for _ in range(6)]
        assert src.read() is None

    assert all(p is not None for p in pkts)
    ts = [p.timestamp for p in pkts if p is not None]
    assert ts == pytest.approx([0.0, 0.04, 0.08, 0.12, 0.16, 0.20])
    assert all(ts[i] > ts[i - 1] for i in range(1, len(ts)))

    qualities = [p.timestamp_quality for p in pkts if p is not None]
    assert qualities == [
        TimestampQuality.SOURCE_PTS,
        TimestampQuality.SOURCE_PTS,
        TimestampQuality.CONSTANT_FPS_FALLBACK,
        TimestampQuality.CONSTANT_FPS_FALLBACK,
        TimestampQuality.CONSTANT_FPS_FALLBACK,
        TimestampQuality.SOURCE_PTS,
    ]
    assert src.metrics.source_pts_count == 3
    assert src.metrics.fallback_fps_count == 3


def test_timestamp_gap_triggers_discontinuity() -> None:
    items = [
        (True, _make_bgr(), 0.0),
        (True, _make_bgr(), 40.0),
        (True, _make_bgr(), 1200.0),  # 1.16s gap > 0.5s limit
    ]
    fake_cap = _FakeCapture(items, fps=25.0)
    cfg = SourceConfig(source="gap.mp4", is_live=False, max_timestamp_gap_sec=0.5)

    with FrameSource(cfg, capture_factory=lambda _: fake_cap) as src:
        p0 = src.read()
        p1 = src.read()
        p2 = src.read()

    assert p0 is not None and p1 is not None and p2 is not None
    assert p1.discontinuity is False
    assert p2.discontinuity is True
    assert p2.discontinuity_reason == DiscontinuityReason.TIMESTAMP_GAP
    assert src.metrics.timestamp_gap_count == 1


def test_resolution_change_marks_discontinuity_and_rebuilds_size() -> None:
    items = [
        (True, _make_bgr(960, 540), 0.0),
        (True, _make_bgr(800, 600), 40.0),
    ]
    fake_cap = _FakeCapture(items, fps=25.0)
    cfg = SourceConfig(source="res.mp4", target_width=640, is_live=False)

    with FrameSource(cfg, capture_factory=lambda _: fake_cap) as src:
        p0 = src.read()
        p1 = src.read()

    assert p0 is not None and p1 is not None
    assert p0.frame.shape == (360, 640, 3)
    assert p1.frame.shape == (480, 640, 3)
    assert p1.discontinuity is True
    assert p1.discontinuity_reason == DiscontinuityReason.RESOLUTION_CHANGE
    assert p1.session_id != p0.session_id
    assert src.metrics.resolution_changes == 1


def test_live_bounded_buffering_and_thread_cleanup() -> None:
    frames = [(True, _make_bgr(320, 180, value=i * 20 + 20), 0.0) for i in range(6)]

    class _SlowThenHoldCapture(_FakeCapture):
        def read(self) -> tuple[bool, np.ndarray | None]:
            if self._idx < len(self._items):
                time.sleep(0.01)
                return super().read()
            time.sleep(0.02)
            return True, self._items[-1][1]

    cap = _SlowThenHoldCapture(frames)
    ticks = iter([float(i) * 0.02 for i in range(1, 200)])
    cfg = SourceConfig(
        source="0",
        target_width=320,
        is_live=True,
        live_buffer_size=1,
        read_timeout_sec=1.0,
    )
    src = FrameSource(cfg, capture_factory=lambda _: cap, clock=lambda: next(ticks))
    src.open()
    time.sleep(0.15)  # Let producer overwrite bounded deque(maxlen=1) multiple times.
    pkt = src.read()
    src.close()

    assert pkt is not None
    assert pkt.timestamp_quality == TimestampQuality.MONOTONIC_CAPTURE
    assert src.metrics.dropped_frames >= 1
    assert cap.released is True
    assert src._reader_thread is not None and not src._reader_thread.is_alive()


def test_live_reconnect_and_rtsp_credential_redaction(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    cap1 = _FakeCapture([(True, _make_bgr(320, 180), 0.0)], fail_after=1)
    cap2 = _FakeCapture([(True, _make_bgr(320, 180), 0.0)] * 20)
    attempts = {"count": 0}

    def factory(_arg: Any) -> Any:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return cap1
        if attempts["count"] == 2:
            # Simulate one failed reconnect attempt before recovery.
            return _FakeCapture([], opened=False)
        return cap2

    clock_val = {"t": 10.0}

    def clock() -> float:
        clock_val["t"] += 0.04
        return clock_val["t"]

    cfg = SourceConfig(
        source="rtsp://operator:TopSecret99@10.0.0.5:554/cam1",
        target_width=320,
        is_live=True,
        reconnect_backoff_sec=0.01,
        max_reconnect_backoff_sec=0.02,
        max_reconnect_attempts=3,
        read_timeout_sec=1.0,
    )

    with FrameSource(cfg, capture_factory=factory, clock=clock, sleep_fn=lambda _: None) as src:
        pkts: list[FramePacket] = []
        deadline = time.monotonic() + 2.0
        while len(pkts) < 2 and time.monotonic() < deadline:
            pkt = src.read()
            if pkt is not None:
                pkts.append(pkt)

    assert len(pkts) >= 2
    assert pkts[0].discontinuity_reason == DiscontinuityReason.STREAM_START
    assert pkts[1].discontinuity is True
    assert pkts[1].discontinuity_reason == DiscontinuityReason.RECONNECT
    assert pkts[1].session_id != pkts[0].session_id
    assert src.metrics.reconnect_count == 1
    assert "TopSecret99" not in caplog.text
    assert "operator" not in caplog.text


def test_adaptive_clahe_hysteresis_raw_gray_and_lighting_jump() -> None:
    cfg = PreprocessConfig(
        enable_lighting_normalization=True,
        low_brightness_threshold=75.0,
        low_contrast_threshold=30.0,
        brightness_hysteresis=10.0,
        lighting_jump_threshold=25.0,
    )
    norm = LightingNormalizer(cfg)

    # 1. Normal frame (mean=140, std~40.4 > 35.0 -> CLAHE inactive).
    stripe_hi = np.repeat(
        np.tile(np.linspace(-70, 70, 160, dtype=np.int16), (120, 1))[:, :, None], 3, axis=2
    )
    bright_img = np.clip(140 + stripe_hi, 0, 255).astype(np.uint8)
    p0 = FramePacket(frame=bright_img, timestamp=0.0, source_index=0, timestamp_quality=TimestampQuality.SOURCE_PTS)
    out0 = norm.process(p0)
    assert norm.clahe_active is False
    assert out0.lighting_jump is False
    assert np.array_equal(out0.frame, p0.frame)

    # 2. Sudden dark frame (mean drops sharply -> activates CLAHE AND flags lighting_jump).
    dark_img = np.clip(40 + (stripe_hi // 3), 0, 255).astype(np.uint8)
    p1 = FramePacket(frame=dark_img, timestamp=0.04, source_index=1, timestamp_quality=TimestampQuality.SOURCE_PTS)
    expected_raw_gray = cv2.cvtColor(dark_img, cv2.COLOR_BGR2GRAY)
    out1 = norm.process(p1)
    assert norm.clahe_active is True
    assert out1.lighting_jump is True
    assert not np.array_equal(out1.frame, dark_img)
    # Crucial: raw_gray must remain unenhanced pre-CLAHE grayscale.
    assert out1.raw_gray is not None
    assert np.array_equal(out1.raw_gray, expected_raw_gray)

    # 3. Inside hysteresis band (mean=80, between 75 and 75+10=85) -> remains active!
    mid_img = np.clip(80 + stripe_hi, 0, 255).astype(np.uint8)
    p2 = FramePacket(frame=mid_img, timestamp=0.08, source_index=2, timestamp_quality=TimestampQuality.SOURCE_PTS)
    out2 = norm.process(p2)
    assert norm.clahe_active is True
    assert out2.lighting_jump is True  # 40 -> 80 jump >= 25

    # 4. Above hysteresis deactivation threshold (mean=140 > 85, std > 35) -> deactivates.
    p3 = FramePacket(frame=bright_img, timestamp=0.12, source_index=3, timestamp_quality=TimestampQuality.SOURCE_PTS)
    out3 = norm.process(p3)
    assert norm.clahe_active is False
    assert np.array_equal(out3.frame, bright_img)

    # 5. Low-contrast bright frame (mean=130, std<30) also activates CLAHE.
    flat_img = np.full((120, 160, 3), 130, dtype=np.uint8)
    p4 = FramePacket(frame=flat_img, timestamp=0.16, source_index=4, timestamp_quality=TimestampQuality.SOURCE_PTS)
    out4 = norm.process(p4)
    assert norm.clahe_active is True
    assert out4.raw_gray is not None
    assert np.all(out4.raw_gray == 130)
