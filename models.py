"""Shared typed data contracts for the Guardex conveyor belt monitoring pipeline.

This module intentionally has ZERO OpenCV (cv2) imports so that pure-logic
components (counting, speed estimation, evaluation, and unit tests) remain
decoupled from video/GUI backends.

Coordinate Convention
---------------------
All pixel-space coordinates stored in runtime contracts (BoundingBox,
Point2D, ProcessedGeometry) refer to the SINGLE fixed processed frame
resolution `(processed_width, processed_height)` established at frame
ingress (aspect-ratio-preserving resize to configured `target_width`).
Normalized `[0.0, 1.0]` configuration coordinates are converted once to
processed pixel coordinates when initializing or re-initializing geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

Point2D = Tuple[float, float]


class TimestampQuality(str, Enum):
    """Reliability classification for a frame's timestamp."""

    SOURCE_PTS = "source_pts"
    CONSTANT_FPS_FALLBACK = "constant_fps_fallback"
    MONOTONIC_CAPTURE = "monotonic_capture"
    INVALID = "invalid"


class DiscontinuityReason(str, Enum):
    """Reason a stream continuity break occurred."""

    NONE = "none"
    STREAM_START = "stream_start"
    RECONNECT = "reconnect"
    RESOLUTION_CHANGE = "resolution_change"
    LIGHTING_JUMP = "lighting_jump"
    TIMESTAMP_GAP = "timestamp_gap"


class TrackStatus(str, Enum):
    """Observation state of a tracked object on the current frame."""

    OBSERVED = "observed"
    PREDICTED = "predicted"
    LOST = "lost"


class CountStatus(str, Enum):
    """Classification status of a line-crossing event."""

    CONFIRMED = "confirmed"
    UNCERTAIN = "uncertain"
    REVERSE = "reverse"


class SpeedStatus(str, Enum):
    """Validity state of an individual bottle speed estimate."""

    VALID = "valid"
    STATIONARY = "stationary"
    UNKNOWN = "unknown"
    STALE = "stale"


class BeltState(str, Enum):
    """Operational motion state of the conveyor belt surface."""

    MOVING = "moving"
    SLOW = "slow"
    STOPPED = "stopped"
    UNKNOWN = "unknown"


class SpeedUnits(str, Enum):
    """Explicit physical or pixel units for speed measurements."""

    PX_PER_S = "px/s"
    CM_PER_S = "cm/s"


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in fixed processed-frame pixel coordinates (xyxy)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                f"Invalid BoundingBox coordinates: ({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Point2D:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    @property
    def bottom_center(self) -> Point2D:
        """Approximate belt-plane contact point for upright bottles."""
        return ((self.x1 + self.x2) * 0.5, self.y2)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class FramePacket:
    """Single frame and timing metadata emitted by the video/preprocessing stages."""

    frame: NDArray[np.uint8]
    timestamp: float
    source_index: int
    timestamp_quality: TimestampQuality
    discontinuity: bool = False
    discontinuity_reason: DiscontinuityReason = DiscontinuityReason.NONE
    raw_gray: NDArray[np.uint8] | None = None
    session_id: str = "session-0"
    lighting_jump: bool = False


@dataclass
class Track:
    """Tracked bottle state on a single frame in processed-frame pixel coordinates."""

    track_id: int
    bbox: BoundingBox
    confidence: float
    class_id: int
    class_name: str
    status: TrackStatus
    session_id: str = "session-0"
    frame_index: int = 0
    timestamp: float = 0.0
    contact_point: Point2D | None = None
    is_merged_candidate: bool = False

    def effective_contact_point(self) -> Point2D:
        """Return explicit contact point if provided, else bounding-box bottom-centre."""
        return self.contact_point if self.contact_point is not None else self.bbox.bottom_center


@dataclass(frozen=True)
class CountEvent:
    """Recorded directional line-crossing event (confirmed or uncertain)."""

    event_id: str
    track_id: int
    timestamp: float
    status: CountStatus
    reason: str
    session_id: str = "session-0"
    crossing_point: Point2D | None = None
    direction_sign: int = 1


@dataclass(frozen=True)
class SpeedEstimate:
    """Individual bottle speed along the configured belt direction."""

    value: float | None
    units: SpeedUnits
    status: SpeedStatus
    confidence: float = 0.0
    age_seconds: float = 0.0
    sample_count: int = 0
    reason: str = ""
    relative_to_belt: float | None = None
    is_held: bool = False


@dataclass(frozen=True)
class BeltSpeedEstimate:
    """Independent conveyor surface speed estimate (never derived from bottle velocity)."""

    value: float | None
    units: SpeedUnits
    state: BeltState
    confidence: float = 0.0
    age_seconds: float = 0.0
    inlier_count: int = 0
    method: str = "none"
    reason: str = ""
    axis: Point2D | None = None
    calibration_id: str | None = None
    timestamp: float | None = None
    camera_motion_detected: bool = False
    calibration_invalidated: bool = False


@dataclass(frozen=True)
class ProcessedGeometry:
    """Pixel-space geometry converted once from normalized config coordinates."""

    width: int
    height: int
    belt_polygon: tuple[Point2D, ...]
    belt_surface_roi: tuple[Point2D, ...]
    line_start: Point2D
    line_end: Point2D
    forward_direction: Point2D
    dead_zone_px: float
    min_box_area_px: float
    line_normal: Point2D = field(init=False)

    def __post_init__(self) -> None:
        # Compute unit normal oriented to agree with the configured forward direction.
        dx = self.line_end[0] - self.line_start[0]
        dy = self.line_end[1] - self.line_start[1]
        length = float(np.hypot(dx, dy))
        if length <= 1e-9:
            raise ValueError("Counting line endpoints must not coincide.")

        # Two candidate unit normals: (-dy/L, dx/L) and (dy/L, -dx/L).
        nx, ny = -dy / length, dx / length
        fx, fy = self.forward_direction
        f_len = float(np.hypot(fx, fy))
        if f_len <= 1e-9:
            raise ValueError("Forward direction vector must be non-zero.")
        fx, fy = fx / f_len, fy / f_len
        if nx * fx + ny * fy < 0.0:
            nx, ny = -nx, -ny
        object.__setattr__(self, "line_normal", (nx, ny))
