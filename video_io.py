"""Video input module for recorded files, webcams, and RTSP streams.

Design notes
------------
* Offline files are read sequentially without dropping frames. Source
  presentation timestamps (`CAP_PROP_POS_MSEC`) are preferred whenever finite
  and strictly increasing; invalid, duplicate, or backward timestamps fall back
  to `last_timestamp + 1 / declared_fps` marked as `CONSTANT_FPS_FALLBACK` so
  time never moves backward or injects artificial velocity spikes when switching
  between PTS and FPS fallback.
* Live sources (webcam/RTSP) run a background reader thread feeding a bounded
  `deque(maxlen=live_buffer_size)` with monotonic capture timestamps and
  bounded exponential-backoff reconnection. Note: OS/FFmpeg/OpenCV backends can
  still perform internal buffering outside Python's deque.
* RTSP/HTTP credentials are always masked via `mask_source_credentials` before
  logging or raising error messages.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from config import SourceConfig, mask_source_credentials
from models import DiscontinuityReason, FramePacket, TimestampQuality

logger = logging.getLogger(__name__)

CaptureFactory = Callable[[Any], Any]


class SourceError(RuntimeError):
    """Base error for video source failures."""


class SourceOpenError(SourceError):
    """Raised when a video source cannot be opened."""


class SourceReadError(SourceError):
    """Raised on fatal stream read failures or excessive corrupt frames."""


@dataclass
class StreamMetrics:
    """Operational counters for a FrameSource session."""

    frames_read: int = 0
    frames_emitted: int = 0
    dropped_frames: int = 0
    corrupted_frames: int = 0
    source_pts_count: int = 0
    fallback_fps_count: int = 0
    monotonic_capture_count: int = 0
    timestamp_gap_count: int = 0
    resolution_changes: int = 0
    reconnect_count: int = 0
    eof_reached: bool = False
    last_error: str | None = None


def _is_live_source(source: str, explicit_is_live: bool | None) -> bool:
    if explicit_is_live is not None:
        return explicit_is_live
    trimmed = str(source).strip()
    if trimmed.isdigit():
        return True
    lower = trimmed.lower()
    return lower.startswith(("rtsp://", "rtsps://", "http://", "https://"))


def _compute_processed_size(src_w: int, src_h: int, target_width: int) -> tuple[int, int]:
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"Invalid source dimensions: ({src_w}, {src_h})")
    scale = target_width / float(src_w)
    target_h = max(2, int(round(src_h * scale)))
    if target_h % 2 != 0:
        target_h += 1
    return (target_width, target_h)


def _default_capture_factory(source_arg: Any) -> Any:
    return cv2.VideoCapture(source_arg)


class FrameSource:
    """Unified frame source for offline files, webcams, and RTSP streams."""

    def __init__(
        self,
        config: SourceConfig,
        capture_factory: CaptureFactory | None = None,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config
        self._capture_factory = capture_factory or _default_capture_factory
        self._clock = clock or time.monotonic
        self._sleep_fn = sleep_fn

        self.is_live = _is_live_source(config.source, config.is_live)
        self.masked_source = mask_source_credentials(str(config.source))
        self.metrics = StreamMetrics()

        self._cap: Any = None
        self._opened = False
        self._closed = False

        self._declared_fps: float = 30.0
        self._declared_fps_valid: bool = False
        self._last_timestamp: float | None = None
        self._source_resolution: tuple[int, int] | None = None
        self._processed_size: tuple[int, int] | None = None

        self._session_counter: int = 0
        self._pending_discontinuity: DiscontinuityReason | None = DiscontinuityReason.STREAM_START

        # Live-mode threading primitives.
        self._buffer: deque[FramePacket] = deque(maxlen=config.live_buffer_size)
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._live_finished = False
        self._fatal_error: Exception | None = None

    @property
    def session_id(self) -> str:
        return f"session-{self._session_counter}"

    @property
    def processed_size(self) -> tuple[int, int] | None:
        """Return `(width, height)` after the first frame is observed."""
        return self._processed_size

    @property
    def source_resolution(self) -> tuple[int, int] | None:
        return self._source_resolution

    @property
    def declared_fps(self) -> float:
        return self._declared_fps

    def __enter__(self) -> FrameSource:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def open(self) -> None:
        """Open the underlying capture device/file (and start reader thread if live)."""
        if self._closed:
            raise SourceOpenError(f"Cannot reopen closed FrameSource: {self.masked_source}")
        if self._opened:
            return

        if not self.is_live and self._capture_factory is _default_capture_factory:
            if not Path(self.config.source).exists():
                raise SourceOpenError(f"Video file does not exist: {self.masked_source}")

        self._cap = self._open_capture()
        self._read_declared_fps()
        self._opened = True

        if self.is_live:
            self._stop_event.clear()
            self._live_finished = False
            self._reader_thread = threading.Thread(
                target=self._live_reader_loop,
                name="guardex-live-reader",
                daemon=True,
            )
            self._reader_thread.start()

    def _open_capture(self) -> Any:
        source_arg: Any = (
            int(str(self.config.source).strip())
            if str(self.config.source).strip().isdigit()
            else self.config.source
        )
        cap = self._capture_factory(source_arg)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise SourceOpenError(f"Unable to open source: {self.masked_source}")

        # Apply backend buffer/timeout hints where supported.
        timeout_ms = int(self.config.read_timeout_sec * 1000.0)
        for prop_name, val in (
            ("CAP_PROP_BUFFERSIZE", self.config.live_buffer_size if self.is_live else 4),
            ("CAP_PROP_OPEN_TIMEOUT_MSEC", timeout_ms),
            ("CAP_PROP_READ_TIMEOUT_MSEC", timeout_ms),
        ):
            prop_id = getattr(cv2, prop_name, None)
            if prop_id is not None:
                try:
                    cap.set(prop_id, val)
                except Exception:
                    # Backend properties are optional hints; ignore unsupported setters cleanly.
                    pass
        return cap

    def _read_declared_fps(self) -> None:
        raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        if math.isfinite(raw_fps) and 1.0 <= raw_fps <= 240.0:
            self._declared_fps = raw_fps
            self._declared_fps_valid = True
        else:
            self._declared_fps = 30.0
            self._declared_fps_valid = False
            logger.warning(
                "Invalid declared FPS (%.3f) for %s; using 30.0 FPS only if timestamp fallback is needed.",
                raw_fps,
                self.masked_source,
            )

    def read(self) -> FramePacket | None:
        """Return the next processed `FramePacket`, or `None` on clean EOF."""
        if self._closed:
            return None
        if not self._opened:
            self.open()

        if self.is_live:
            return self._read_live()
        return self._read_offline()

    def _read_offline(self) -> FramePacket | None:
        consecutive_corrupt = 0
        max_corrupt = 10

        while True:
            ret, raw_frame = self._cap.read()
            if not ret:
                if self.metrics.frames_emitted == 0 and self.metrics.corrupted_frames == 0:
                    err = SourceReadError(
                        f"Stream ended before yielding any valid frame: {self.masked_source}"
                    )
                    self.metrics.last_error = str(err)
                    raise err
                self.metrics.eof_reached = True
                return None

            self.metrics.frames_read += 1
            if not self._is_valid_frame(raw_frame):
                self.metrics.corrupted_frames += 1
                consecutive_corrupt += 1
                logger.warning(
                    "Corrupted/empty frame at read index %d from %s",
                    self.metrics.frames_read - 1,
                    self.masked_source,
                )
                if consecutive_corrupt >= max_corrupt:
                    err = SourceReadError(
                        f"Exceeded {max_corrupt} consecutive corrupted frames on {self.masked_source}"
                    )
                    self.metrics.last_error = str(err)
                    raise err
                continue

            ts, quality, gap_discontinuity = self._compute_offline_timestamp()
            packet = self._build_packet(
                raw_frame=raw_frame,
                timestamp=ts,
                quality=quality,
                gap_discontinuity=gap_discontinuity,
            )
            return packet

    def _compute_offline_timestamp(self) -> tuple[float, TimestampQuality, bool]:
        nominal_dt = 1.0 / self._declared_fps
        raw_pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
        pts_sec = raw_pos_ms / 1000.0 if math.isfinite(raw_pos_ms) else math.nan

        if self._last_timestamp is None:
            if math.isfinite(pts_sec) and pts_sec >= 0.0:
                self._last_timestamp = pts_sec
                self.metrics.source_pts_count += 1
                return pts_sec, TimestampQuality.SOURCE_PTS, False
            self._last_timestamp = 0.0
            self.metrics.fallback_fps_count += 1
            return 0.0, TimestampQuality.CONSTANT_FPS_FALLBACK, False

        # Prefer source PTS only if strictly increasing beyond micro-epsilon.
        if math.isfinite(pts_sec) and pts_sec > self._last_timestamp + 1e-6:
            dt = pts_sec - self._last_timestamp
            self._last_timestamp = pts_sec
            self.metrics.source_pts_count += 1
            gap = dt > self.config.max_timestamp_gap_sec
            if gap:
                self.metrics.timestamp_gap_count += 1
            return pts_sec, TimestampQuality.SOURCE_PTS, gap

        # Fallback: advance monotonically from last emitted timestamp so switching
        # between PTS and FPS-fallback never creates backward jumps or spikes.
        next_ts = self._last_timestamp + nominal_dt
        self._last_timestamp = next_ts
        self.metrics.fallback_fps_count += 1
        return next_ts, TimestampQuality.CONSTANT_FPS_FALLBACK, False

    def _read_live(self) -> FramePacket | None:
        with self._cond:
            while not self._buffer and not self._live_finished and self._fatal_error is None:
                notified = self._cond.wait(timeout=self.config.read_timeout_sec)
                if not notified and not self._buffer and not self._live_finished:
                    if self._stop_event.is_set():
                        return None
                    # Timed out waiting for a live frame without reader exiting yet.
                    continue

            if self._buffer:
                return self._buffer.popleft()
            if self._fatal_error is not None:
                raise self._fatal_error
            return None

    def _live_reader_loop(self) -> None:
        consecutive_corrupt = 0
        max_corrupt = 10

        while not self._stop_event.is_set():
            ret, raw_frame = self._cap.read()
            if not ret:
                if self._stop_event.is_set():
                    break
                if not self._attempt_reconnect():
                    with self._cond:
                        self._live_finished = True
                        self._cond.notify_all()
                    return
                consecutive_corrupt = 0
                continue

            self.metrics.frames_read += 1
            if not self._is_valid_frame(raw_frame):
                self.metrics.corrupted_frames += 1
                consecutive_corrupt += 1
                if consecutive_corrupt >= max_corrupt:
                    err = SourceReadError(
                        f"Exceeded {max_corrupt} consecutive corrupted live frames on {self.masked_source}"
                    )
                    self.metrics.last_error = str(err)
                    with self._cond:
                        self._fatal_error = err
                        self._live_finished = True
                        self._cond.notify_all()
                    return
                continue

            consecutive_corrupt = 0
            now = float(self._clock())
            if self._last_timestamp is None:
                ts = now
                gap = False
            else:
                if now <= self._last_timestamp:
                    ts = self._last_timestamp + 1e-6
                    gap = False
                else:
                    ts = now
                    gap = (ts - self._last_timestamp) > self.config.max_timestamp_gap_sec
            self._last_timestamp = ts
            self.metrics.monotonic_capture_count += 1
            if gap:
                self.metrics.timestamp_gap_count += 1

            packet = self._build_packet(
                raw_frame=raw_frame,
                timestamp=ts,
                quality=TimestampQuality.MONOTONIC_CAPTURE,
                gap_discontinuity=gap,
            )

            with self._cond:
                if self._buffer.maxlen is not None and len(self._buffer) >= self._buffer.maxlen:
                    evicted = self._buffer.popleft()
                    self.metrics.dropped_frames += 1
                    # Preserve unread discontinuity signals when the bounded buffer overwrites an older frame.
                    if evicted.discontinuity and not packet.discontinuity:
                        packet.discontinuity = True
                        packet.discontinuity_reason = evicted.discontinuity_reason
                self._buffer.append(packet)
                self._cond.notify_all()

        with self._cond:
            self._live_finished = True
            self._cond.notify_all()

    def _wait_backoff(self, delay: float) -> bool:
        """Sleep for `delay` seconds unless stopped; returns True if stopped early."""
        if self._sleep_fn is not None:
            self._sleep_fn(delay)
            return self._stop_event.is_set()
        return self._stop_event.wait(timeout=delay)

    def _attempt_reconnect(self) -> bool:
        """Try bounded exponential-backoff reconnect for live sources."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        max_attempts = self.config.max_reconnect_attempts
        if max_attempts == 0:
            err = SourceReadError(f"Live stream lost and reconnect disabled: {self.masked_source}")
            self.metrics.last_error = str(err)
            with self._cond:
                self._fatal_error = err
            return False

        delay = self.config.reconnect_backoff_sec
        for attempt in range(1, max_attempts + 1):
            if self._stop_event.is_set():
                return False
            logger.warning(
                "Live stream %s lost; reconnect attempt %d/%d in %.2fs",
                self.masked_source,
                attempt,
                max_attempts,
                delay,
            )
            if self._wait_backoff(delay):
                return False

            try:
                self._cap = self._open_capture()
                self._read_declared_fps()
                self.metrics.reconnect_count += 1
                self._session_counter += 1
                self._pending_discontinuity = DiscontinuityReason.RECONNECT
                logger.info("Reconnected to %s (%s)", self.masked_source, self.session_id)
                return True
            except SourceOpenError as exc:
                logger.warning("Reconnect attempt %d failed for %s: %s", attempt, self.masked_source, exc)
                delay = min(self.config.max_reconnect_backoff_sec, delay * 2.0)

        err = SourceReadError(
            f"Live stream reconnect failed after {max_attempts} attempts: {self.masked_source}"
        )
        self.metrics.last_error = str(err)
        with self._cond:
            self._fatal_error = err
        return False

    def _is_valid_frame(self, frame: Any) -> bool:
        return (
            isinstance(frame, np.ndarray)
            and frame.ndim == 3
            and frame.shape[0] > 0
            and frame.shape[1] > 0
            and frame.shape[2] == 3
        )

    def _build_packet(
        self,
        raw_frame: np.ndarray,
        timestamp: float,
        quality: TimestampQuality,
        gap_discontinuity: bool,
    ) -> FramePacket:
        src_h, src_w = raw_frame.shape[:2]
        res_changed = False

        if self._source_resolution is None:
            self._source_resolution = (src_w, src_h)
            self._processed_size = _compute_processed_size(src_w, src_h, self.config.target_width)
        elif (src_w, src_h) != self._source_resolution:
            self._source_resolution = (src_w, src_h)
            self._processed_size = _compute_processed_size(src_w, src_h, self.config.target_width)
            self.metrics.resolution_changes += 1
            self._session_counter += 1
            res_changed = True
            logger.warning(
                "Source resolution changed to %dx%d on %s; recalibration/geometry rebuild required (%s).",
                src_w,
                src_h,
                self.masked_source,
                self.session_id,
            )

        assert self._processed_size is not None
        proc_w, proc_h = self._processed_size
        if (src_w, src_h) != (proc_w, proc_h):
            interp = cv2.INTER_AREA if proc_w < src_w else cv2.INTER_LINEAR
            processed = cv2.resize(raw_frame, (proc_w, proc_h), interpolation=interp)
        else:
            processed = raw_frame

        # Always retain an unenhanced grayscale copy at the exact processed resolution.
        raw_gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

        # Priority order for discontinuity reason when multiple occur simultaneously.
        discontinuity = False
        reason = DiscontinuityReason.NONE
        if self._pending_discontinuity is not None:
            discontinuity = True
            reason = self._pending_discontinuity
            self._pending_discontinuity = None
        elif res_changed:
            discontinuity = True
            reason = DiscontinuityReason.RESOLUTION_CHANGE
        elif gap_discontinuity:
            discontinuity = True
            reason = DiscontinuityReason.TIMESTAMP_GAP

        frame_index = self.metrics.frames_emitted
        self.metrics.frames_emitted += 1

        return FramePacket(
            frame=processed,
            raw_gray=raw_gray,
            timestamp=timestamp,
            source_index=frame_index,
            timestamp_quality=quality,
            discontinuity=discontinuity,
            discontinuity_reason=reason,
            session_id=self.session_id,
        )

    def close(self) -> None:
        """Stop any background reader thread and release the capture resource."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        with self._cond:
            self._live_finished = True
            self._cond.notify_all()

        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=max(1.0, self.config.read_timeout_sec))

        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._opened = False
