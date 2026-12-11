"""Grouped, typed configuration and CLI parsing for Guardex Task 1.

All defaults here are starting prototype values calibrated for initial
development (640px target width, CPU baseline, ~5.85 GB RAM budget) — NOT
universal production thresholds.

Coordinate Convention
---------------------
Geometry in `GeometryConfig` uses normalized `[0.0, 1.0]` image coordinates so
configurations remain independent of source aspect ratio until frame ingress.
Once the source resolution is known, `AppConfig.compute_processed_size(...)`
determines the single fixed processed resolution `(processed_width, processed_height)`
and `AppConfig.to_processed_geometry(...)` converts normalized geometry into
pixel space ONCE. All downstream modules operate exclusively in that fixed
pixel coordinate system.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from typing import Sequence
from urllib.parse import urlsplit, urlunsplit

from models import Point2D, ProcessedGeometry, SpeedUnits


def _polygon_area(points: Sequence[Point2D]) -> float:
    """Shoelace formula for 2D polygon area."""
    if len(points) < 3:
        return 0.0
    area = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _validate_norm_point(pt: Point2D, name: str) -> None:
    if len(pt) != 2:
        raise ValueError(f"{name} must be a 2-tuple (x, y), got {pt!r}")
    x, y = pt
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{name} contains non-finite value: {pt!r}")
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"{name} coordinates must lie in [0.0, 1.0], got {pt!r}")


def mask_source_credentials(source: str) -> str:
    """Redact userinfo/password from RTSP/HTTP URLs before logging."""
    if "://" not in source:
        return source
    try:
        parts = urlsplit(source)
        if parts.username or parts.password:
            host = parts.hostname or ""
            port = f":{parts.port}" if parts.port else ""
            netloc = f"***:***@{host}{port}"
            return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except ValueError:
        return "<unparseable-url>"
    return source


@dataclass
class SourceConfig:
    source: str = "data/conveyor.mp4"
    target_width: int = 640
    is_live: bool | None = None
    live_buffer_size: int = 1
    reconnect_backoff_sec: float = 1.0
    max_reconnect_backoff_sec: float = 10.0
    max_reconnect_attempts: int = 5
    read_timeout_sec: float = 5.0
    max_timestamp_gap_sec: float = 0.5

    def __post_init__(self) -> None:
        if not str(self.source).strip():
            raise ValueError("SourceConfig.source must not be empty.")
        if self.target_width < 64:
            raise ValueError(f"SourceConfig.target_width must be >= 64, got {self.target_width}")
        if self.live_buffer_size < 1:
            raise ValueError("SourceConfig.live_buffer_size must be >= 1.")
        if self.reconnect_backoff_sec <= 0 or self.max_reconnect_backoff_sec < self.reconnect_backoff_sec:
            raise ValueError("Invalid reconnect backoff bounds in SourceConfig.")
        if self.max_reconnect_attempts < 0:
            raise ValueError("SourceConfig.max_reconnect_attempts must be >= 0.")
        if self.read_timeout_sec <= 0:
            raise ValueError("SourceConfig.read_timeout_sec must be > 0.")
        if self.max_timestamp_gap_sec <= 0:
            raise ValueError("SourceConfig.max_timestamp_gap_sec must be > 0.")


@dataclass
class DetectorConfig:
    weights_path: str = "yolo11n.pt"
    device: str = "cpu"
    # Default COCO bottle class (39). Confirmed at model load in Stage 3.
    class_mapping: dict[int, str] = field(default_factory=lambda: {39: "bottle"})
    # Kept aligned with ByteTrack track_low_thresh (0.10) so low-confidence
    # detections still participate in second-stage track association.
    conf_threshold: float = 0.10
    iou_threshold: float = 0.45
    tracker_config_path: str = "tracker.yaml"
    min_box_area_norm: float = 0.0004
    imgsz: int = 640
    fallback_weights_path: str | None = "yolo11n.pt"

    def __post_init__(self) -> None:
        if not self.weights_path.strip():
            raise ValueError("DetectorConfig.weights_path must not be empty.")
        if not self.class_mapping:
            raise ValueError("DetectorConfig.class_mapping must contain at least one class.")
        for cls_id, cls_name in self.class_mapping.items():
            if cls_id < 0 or not str(cls_name).strip():
                raise ValueError(f"Invalid class mapping entry: {cls_id}: {cls_name!r}")
        if not (0.0 < self.conf_threshold < 1.0):
            raise ValueError(f"conf_threshold must be in (0, 1), got {self.conf_threshold}")
        if not (0.0 < self.iou_threshold <= 1.0):
            raise ValueError(f"iou_threshold must be in (0, 1], got {self.iou_threshold}")
        if not (0.0 <= self.min_box_area_norm < 0.5):
            raise ValueError(f"min_box_area_norm must be in [0, 0.5), got {self.min_box_area_norm}")
        if self.imgsz < 64:
            raise ValueError(f"DetectorConfig.imgsz must be >= 64, got {self.imgsz}")


@dataclass
class GeometryConfig:
    # Active detection/counting polygon on the belt (normalized [0, 1]).
    # Tuned to observed data/conveyor.mp4 side-view geometry; override via CLI for other cameras.
    belt_polygon_norm: tuple[Point2D, ...] = (
        (0.05, 0.20),
        (0.95, 0.20),
        (0.95, 0.69),
        (0.05, 0.69),
    )
    # Visible belt strip used exclusively for surface optical flow.
    # Refined from pixel-motion audit of data/conveyor.mp4 (moving belt spans y=229..245 px;
    # excludes stationary wall y<=228 and stationary metal rail y>=247).
    belt_surface_roi_norm: tuple[Point2D, ...] = (
        (0.08, 0.642),
        (0.92, 0.642),
        (0.92, 0.680),
        (0.08, 0.680),
    )
    counting_line_start_norm: Point2D = (0.50, 0.20)
    counting_line_end_norm: Point2D = (0.50, 0.68)
    # Forward motion direction vector (left-to-right; normalized later).
    forward_direction: Point2D = (1.0, 0.0)
    # Dead-zone half-width around the line expressed as a fraction of processed width.
    dead_zone_width_norm: float = 0.025

    def __post_init__(self) -> None:
        if len(self.belt_polygon_norm) < 3:
            raise ValueError("belt_polygon_norm must have at least 3 vertices.")
        for idx, pt in enumerate(self.belt_polygon_norm):
            _validate_norm_point(pt, f"belt_polygon_norm[{idx}]")
        if _polygon_area(self.belt_polygon_norm) <= 1e-6:
            raise ValueError("belt_polygon_norm must have non-zero area.")

        if len(self.belt_surface_roi_norm) < 3:
            raise ValueError("belt_surface_roi_norm must have at least 3 vertices.")
        for idx, pt in enumerate(self.belt_surface_roi_norm):
            _validate_norm_point(pt, f"belt_surface_roi_norm[{idx}]")
        if _polygon_area(self.belt_surface_roi_norm) <= 1e-6:
            raise ValueError("belt_surface_roi_norm must have non-zero area.")

        _validate_norm_point(self.counting_line_start_norm, "counting_line_start_norm")
        _validate_norm_point(self.counting_line_end_norm, "counting_line_end_norm")
        line_len = math.hypot(
            self.counting_line_end_norm[0] - self.counting_line_start_norm[0],
            self.counting_line_end_norm[1] - self.counting_line_start_norm[1],
        )
        if line_len <= 1e-6:
            raise ValueError("Counting line endpoints must be distinct (non-zero length).")

        if len(self.forward_direction) != 2:
            raise ValueError("forward_direction must be a 2-tuple (dx, dy).")
        fx, fy = self.forward_direction
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise ValueError("forward_direction must contain finite values.")
        if math.hypot(fx, fy) <= 1e-6:
            raise ValueError("forward_direction must be non-zero.")

        if not (0.0 <= self.dead_zone_width_norm < 0.25):
            raise ValueError(
                f"dead_zone_width_norm must be in [0.0, 0.25), got {self.dead_zone_width_norm}"
            )


@dataclass
class CounterConfig:
    min_upstream_observed: int = 2
    min_downstream_observed: int = 2
    max_gap_frames: int = 5
    max_gap_seconds: float = 0.5
    track_ttl_seconds: float = 2.0
    max_track_history: int = 512
    id_reconciliation_max_dist_px: float = 45.0
    id_reconciliation_max_gap_sec: float = 0.4
    merged_area_ratio_threshold: float = 1.8

    def __post_init__(self) -> None:
        if self.min_upstream_observed < 1 or self.min_downstream_observed < 1:
            raise ValueError("Track confirmation counts must be >= 1.")
        if self.max_gap_frames < 0:
            raise ValueError("max_gap_frames must be >= 0.")
        if self.max_gap_seconds <= 0 or self.track_ttl_seconds <= 0:
            raise ValueError("max_gap_seconds and track_ttl_seconds must be > 0.")
        if self.max_track_history < 10:
            raise ValueError("max_track_history must be >= 10.")
        if self.id_reconciliation_max_dist_px < 0 or self.id_reconciliation_max_gap_sec < 0:
            raise ValueError("ID reconciliation thresholds must be >= 0.")
        if self.merged_area_ratio_threshold <= 1.0:
            raise ValueError("merged_area_ratio_threshold must be > 1.0.")


@dataclass
class SpeedConfig:
    units: SpeedUnits = SpeedUnits.PX_PER_S
    min_observed_samples: int = 4
    ema_alpha: float = 0.35
    window_seconds: float = 0.5
    max_plausible_speed_px_s: float = 2000.0
    max_plausible_speed_cm_s: float = 500.0
    stop_threshold_px_s: float = 6.0
    start_threshold_px_s: float = 12.0
    stop_threshold_cm_s: float = 1.5
    start_threshold_cm_s: float = 3.0
    stop_dwell_seconds: float = 0.4
    stale_after_seconds: float = 0.5
    max_history_per_track: int = 60

    def __post_init__(self) -> None:
        if self.min_observed_samples < 2:
            raise ValueError("SpeedConfig.min_observed_samples must be >= 2.")
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError("SpeedConfig.ema_alpha must be in (0, 1].")
        if self.window_seconds <= 0 or self.stale_after_seconds <= 0:
            raise ValueError("SpeedConfig timing parameters must be > 0.")
        if self.max_plausible_speed_px_s <= 0 or self.max_plausible_speed_cm_s <= 0:
            raise ValueError("Max plausible speed thresholds must be > 0.")
        if not (0.0 <= self.stop_threshold_px_s < self.start_threshold_px_s):
            raise ValueError("px/s stop threshold must be >= 0 and < start threshold.")
        if not (0.0 <= self.stop_threshold_cm_s < self.start_threshold_cm_s):
            raise ValueError("cm/s stop threshold must be >= 0 and < start threshold.")
        if self.stop_dwell_seconds < 0:
            raise ValueError("stop_dwell_seconds must be >= 0.")
        if self.max_history_per_track < self.min_observed_samples:
            raise ValueError("max_history_per_track must be >= min_observed_samples.")


@dataclass
class BeltSpeedConfig:
    min_features: int = 12
    min_inliers: int = 6
    max_features: int = 80
    box_exclusion_padding_px: int = 12
    fb_error_max_px: float = 1.5
    mad_z_threshold: float = 3.0
    min_texture_std: float = 5.0
    phase_corr_min_response: float = 0.15
    ema_alpha: float = 0.30
    stop_threshold_px_s: float = 4.0
    moving_threshold_px_s: float = 10.0
    slow_threshold_px_s: float = 35.0
    stop_threshold_cm_s: float = 1.0
    moving_threshold_cm_s: float = 2.5
    slow_threshold_cm_s: float = 8.0
    stop_dwell_seconds: float = 0.5
    stale_after_seconds: float = 0.6
    lk_win_size: int = 11
    lk_max_level: int = 1
    min_feature_distance_px: float = 8.0
    gftt_quality_level: float = 0.01
    max_plausible_speed_px_s: float = 2000.0
    max_plausible_speed_cm_s: float = 500.0
    max_cross_belt_ratio: float = 0.50
    min_unoccluded_fraction: float = 0.25
    camera_shift_threshold_px: float = 2.5
    min_static_features: int = 8
    phase_corr_max_periodic_ratio: float = 0.70
    phase_corr_min_ncc: float = 0.35

    def __post_init__(self) -> None:
        if self.min_features < 4 or self.min_inliers < 3:
            raise ValueError("BeltSpeedConfig feature/inlier minimums too small.")
        if self.max_features < self.min_features:
            raise ValueError("BeltSpeedConfig.max_features must be >= min_features.")
        if self.box_exclusion_padding_px < 0:
            raise ValueError("box_exclusion_padding_px must be >= 0.")
        if self.fb_error_max_px <= 0 or self.mad_z_threshold <= 0:
            raise ValueError("Flow consistency thresholds must be > 0.")
        if self.min_texture_std < 0:
            raise ValueError("min_texture_std must be >= 0.")
        if not (0.0 < self.phase_corr_min_response <= 1.0):
            raise ValueError("phase_corr_min_response must be in (0, 1].")
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError("BeltSpeedConfig.ema_alpha must be in (0, 1].")
        if not (0.0 <= self.stop_threshold_px_s < self.moving_threshold_px_s <= self.slow_threshold_px_s):
            raise ValueError("Belt px/s thresholds must satisfy 0 <= stop < moving <= slow.")
        if not (0.0 <= self.stop_threshold_cm_s < self.moving_threshold_cm_s <= self.slow_threshold_cm_s):
            raise ValueError("Belt cm/s thresholds must satisfy 0 <= stop < moving <= slow.")
        if self.stop_dwell_seconds < 0 or self.stale_after_seconds <= 0:
            raise ValueError("Invalid BeltSpeedConfig timing thresholds.")
        if self.lk_win_size < 5 or self.lk_win_size % 2 == 0:
            raise ValueError("lk_win_size must be an odd integer >= 5.")
        if self.lk_max_level < 0:
            raise ValueError("lk_max_level must be >= 0.")
        if self.min_feature_distance_px < 1.0 or not (0.0 < self.gftt_quality_level < 1.0):
            raise ValueError("Invalid GFTT feature selection thresholds.")
        if self.max_plausible_speed_px_s <= 0 or self.max_plausible_speed_cm_s <= 0:
            raise ValueError("Max plausible belt speed thresholds must be > 0.")
        if self.max_cross_belt_ratio <= 0 or not (0.0 < self.min_unoccluded_fraction <= 1.0):
            raise ValueError("Invalid cross-belt ratio or min_unoccluded_fraction.")
        if self.camera_shift_threshold_px <= 0 or self.min_static_features < 4:
            raise ValueError("Invalid camera-motion detection thresholds.")
        if not (0.0 < self.phase_corr_max_periodic_ratio <= 1.0) or not (0.0 < self.phase_corr_min_ncc < 1.0):
            raise ValueError("Invalid phase-correlation ambiguity/NCC thresholds.")


@dataclass
class PreprocessConfig:
    # Default False for the crisp synthetic conveyor.mp4 baseline (Stage 3 showed
    # higher confidence and lower latency on original frames). Enable via
    # --lighting-norm for dark/shadowed/glare-prone real CCTV footage.
    enable_lighting_normalization: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    low_brightness_threshold: float = 75.0
    low_contrast_threshold: float = 30.0
    brightness_hysteresis: float = 10.0
    lighting_jump_threshold: float = 28.0

    def __post_init__(self) -> None:
        if self.clahe_clip_limit <= 0:
            raise ValueError("clahe_clip_limit must be > 0.")
        if len(self.clahe_tile_grid_size) != 2 or min(self.clahe_tile_grid_size) < 2:
            raise ValueError("clahe_tile_grid_size must be two integers >= 2.")
        if self.low_brightness_threshold <= 0 or self.low_contrast_threshold <= 0:
            raise ValueError("Brightness and contrast thresholds must be > 0.")
        if self.brightness_hysteresis < 0 or self.lighting_jump_threshold <= 0:
            raise ValueError("Invalid hysteresis or lighting jump threshold.")


@dataclass
class OutputConfig:
    output_dir: str = "output"
    output_video_path: str | None = None
    calibration_path: str = "calibration.json"
    calibration_explicit: bool = False
    log_dir: str = "output/logs"
    log_prefix: str | None = None
    log_format: str = "jsonl"
    show_display: bool = True

    def __post_init__(self) -> None:
        if self.log_format not in {"jsonl", "csv"}:
            raise ValueError(f"Unsupported log_format: {self.log_format!r}. Use 'jsonl' or 'csv'.")


@dataclass
class RuntimeConfig:
    # Conservative thread count for Ryzen 5 5600H (6C/12T) and ~5.85 GB RAM.
    max_cpu_threads: int = 4
    max_queue_frames: int = 2
    target_fps_warning_threshold: float = 10.0
    allow_frame_skip: bool = False

    def __post_init__(self) -> None:
        if self.max_cpu_threads < 1:
            raise ValueError("max_cpu_threads must be >= 1.")
        if self.max_queue_frames < 1:
            raise ValueError("max_queue_frames must be >= 1.")
        if self.target_fps_warning_threshold <= 0:
            raise ValueError("target_fps_warning_threshold must be > 0.")


@dataclass
class AppConfig:
    source: SourceConfig = field(default_factory=SourceConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    counter: CounterConfig = field(default_factory=CounterConfig)
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    belt_speed: BeltSpeedConfig = field(default_factory=BeltSpeedConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def compute_processed_size(self, src_width: int, src_height: int) -> tuple[int, int]:
        """Compute aspect-ratio-preserving processed `(width, height)` for input dimensions."""
        if src_width <= 0 or src_height <= 0:
            raise ValueError(f"Source frame dimensions must be positive, got ({src_width}, {src_height})")
        target_w = self.source.target_width
        scale = target_w / float(src_width)
        target_h = max(2, int(round(src_height * scale)))
        # Keep height even for standard video codecs.
        if target_h % 2 != 0:
            target_h += 1
        return (target_w, target_h)

    def to_processed_geometry(self, processed_width: int, processed_height: int) -> ProcessedGeometry:
        """Convert normalized [0, 1] geometry ONCE into fixed processed pixel space."""
        if processed_width <= 0 or processed_height <= 0:
            raise ValueError(
                f"Processed dimensions must be positive, got ({processed_width}, {processed_height})"
            )

        def _scale(pt: Point2D) -> Point2D:
            return (pt[0] * processed_width, pt[1] * processed_height)

        belt_poly = tuple(_scale(pt) for pt in self.geometry.belt_polygon_norm)
        surface_roi = tuple(_scale(pt) for pt in self.geometry.belt_surface_roi_norm)
        line_start = _scale(self.geometry.counting_line_start_norm)
        line_end = _scale(self.geometry.counting_line_end_norm)

        fx, fy = self.geometry.forward_direction
        f_len = math.hypot(fx, fy)
        fwd_unit = (fx / f_len, fy / f_len)

        dead_zone_px = self.geometry.dead_zone_width_norm * processed_width
        min_box_area_px = self.detector.min_box_area_norm * (processed_width * processed_height)

        return ProcessedGeometry(
            width=processed_width,
            height=processed_height,
            belt_polygon=belt_poly,
            belt_surface_roi=surface_roi,
            line_start=line_start,
            line_end=line_end,
            forward_direction=fwd_unit,
            dead_zone_px=dead_zone_px,
            min_box_area_px=min_box_area_px,
        )


def build_cli_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for pipeline overrides."""
    parser = argparse.ArgumentParser(
        description="Guardex AI Task 1 — Real-Time Conveyor Belt Monitoring System"
    )
    parser.add_argument("--source", type=str, help="Video file path, camera index, or RTSP URL.")
    parser.add_argument("--target-width", type=int, help="Processed frame width (aspect ratio preserved).")
    parser.add_argument("--weights", type=str, help="Path to YOLO model weights (.pt or .onnx).")
    parser.add_argument("--imgsz", type=int, help="Detector inference size (keeps processed geometry fixed).")
    parser.add_argument("--conf", type=float, help="Detector confidence threshold (0..1).")
    parser.add_argument("--iou", type=float, help="Detector NMS IoU threshold (0..1].")
    parser.add_argument("--tracker", type=str, help="Path to ByteTrack YAML configuration.")
    parser.add_argument("--calib", type=str, help="Path to perspective calibration JSON.")
    parser.add_argument("--out", type=str, help="Output annotated video path.")
    parser.add_argument("--log", type=str, help="Log directory or file prefix/path for count & telemetry logs.")
    parser.add_argument("--log-dir", type=str, help="Directory for event/frame logs.")
    parser.add_argument("--log-format", choices=["jsonl", "csv"], help="Log file format.")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV preview window.")
    parser.add_argument("--threads", type=int, help="Maximum CPU worker threads.")
    parser.add_argument("--lighting-norm", action="store_true", help="Enable adaptive CLAHE normalization.")
    parser.add_argument("--no-lighting-norm", action="store_true", help="Disable adaptive CLAHE normalization.")
    parser.add_argument(
        "--line",
        type=float,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Normalized counting line endpoints in [0, 1].",
    )
    parser.add_argument(
        "--belt-roi",
        type=float,
        nargs=8,
        metavar=("X1", "Y1", "X2", "Y2", "X3", "Y3", "X4", "Y4"),
        help="Normalized 4-vertex belt surface ROI polygon in [0, 1] for optical flow.",
    )
    parser.add_argument(
        "--bottle-roi",
        type=float,
        nargs=8,
        metavar=("X1", "Y1", "X2", "Y2", "X3", "Y3", "X4", "Y4"),
        help="Normalized 4-vertex bottle tracking/counting ROI polygon in [0, 1].",
    )
    parser.add_argument(
        "--direction",
        type=float,
        nargs=2,
        metavar=("DX", "DY"),
        help="Forward crossing direction vector.",
    )
    return parser


def load_config(argv: Sequence[str] | None = None) -> AppConfig:
    """Parse CLI overrides and construct a validated `AppConfig`."""
    parser = build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = AppConfig()

    if args.source is not None:
        cfg.source.source = args.source
    if args.target_width is not None:
        cfg.source.target_width = args.target_width
    if args.weights is not None:
        cfg.detector.weights_path = args.weights
    if args.imgsz is not None:
        cfg.detector.imgsz = args.imgsz
    if args.conf is not None:
        cfg.detector.conf_threshold = args.conf
    if args.iou is not None:
        cfg.detector.iou_threshold = args.iou
    if args.tracker is not None:
        cfg.detector.tracker_config_path = args.tracker
    if args.calib is not None:
        cfg.output.calibration_path = args.calib
        cfg.output.calibration_explicit = True
    if args.out is not None:
        cfg.output.output_video_path = args.out
    if args.log is not None:
        from pathlib import Path

        lp = Path(args.log)
        if lp.suffix.lower() in {".jsonl", ".csv"}:
            cfg.output.log_format = lp.suffix.lower().lstrip(".")
            cfg.output.log_dir = str(lp.parent) if str(lp.parent) else "."
            cfg.output.log_prefix = lp.stem
        elif lp.exists() and lp.is_dir():
            cfg.output.log_dir = str(lp)
            cfg.output.log_prefix = None
        else:
            # Treat directory-like trailing slash or standard directory path as log_dir.
            if args.log.endswith(("/", "\\")) or "." not in lp.name:
                cfg.output.log_dir = str(lp)
                cfg.output.log_prefix = None
            else:
                cfg.output.log_dir = str(lp.parent) if str(lp.parent) else "."
                cfg.output.log_prefix = lp.stem
    if args.log_dir is not None:
        cfg.output.log_dir = args.log_dir
    if args.log_format is not None:
        cfg.output.log_format = args.log_format
    if args.no_display:
        cfg.output.show_display = False
    if args.threads is not None:
        cfg.runtime.max_cpu_threads = args.threads
    if args.lighting_norm:
        cfg.preprocess.enable_lighting_normalization = True
    if args.no_lighting_norm:
        cfg.preprocess.enable_lighting_normalization = False
    if args.line is not None:
        cfg.geometry.counting_line_start_norm = (args.line[0], args.line[1])
        cfg.geometry.counting_line_end_norm = (args.line[2], args.line[3])
    if args.belt_roi is not None:
        pts = tuple((args.belt_roi[i], args.belt_roi[i + 1]) for i in range(0, 8, 2))
        cfg.geometry.belt_surface_roi_norm = pts
    if args.bottle_roi is not None:
        pts = tuple((args.bottle_roi[i], args.bottle_roi[i + 1]) for i in range(0, 8, 2))
        cfg.geometry.belt_polygon_norm = pts
    if args.direction is not None:
        cfg.geometry.forward_direction = (args.direction[0], args.direction[1])

    # Re-run validation on mutated sub-configs.
    cfg.source.__post_init__()
    cfg.detector.__post_init__()
    cfg.geometry.__post_init__()
    cfg.counter.__post_init__()
    cfg.speed.__post_init__()
    cfg.belt_speed.__post_init__()
    cfg.preprocess.__post_init__()
    cfg.output.__post_init__()
    cfg.runtime.__post_init__()

    return cfg
