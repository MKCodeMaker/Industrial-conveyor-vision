"""Main real-time pipeline entrypoint (Stage 8).

Pipeline flow per frame:
    FrameSource -> LightingNormalizer -> BottleDetectorTracker -> BeltSpeedEstimator
        -> LineCounter + BottleSpeedEstimator -> Incremental Logs & Overlay/VideoWriter

Output Video Timing Note:
    When writing annotated MP4 video via ``--out``, OpenCV ``VideoWriter`` uses a
    fixed declared container frame rate (``source.declared_fps``), even if live
    or variable-rate inputs exhibit timestamp jitter. Source PTS timestamps and
    frame ages are preserved verbatim in telemetry and count-event logs.
"""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Protocol, TextIO

import cv2
import numpy as np

from belt_speed import BeltSpeedEstimator
from calibration import BeltCalibration, CalibrationError, CalibrationMode
from config import AppConfig, load_config, mask_source_credentials
from counter import LineCounter
from detector import BottleDetectorTracker
from models import (
    BeltSpeedEstimate,
    BeltState,
    CountEvent,
    CountStatus,
    DiscontinuityReason,
    FramePacket,
    ProcessedGeometry,
    SpeedEstimate,
    SpeedStatus,
    TimestampQuality,
    Track,
)
from overlay import draw_overlay
from preprocess import LightingNormalizer
from speed import BottleSpeedEstimator
from video_io import FrameSource

logger = logging.getLogger(__name__)


class DetectorProtocol(Protocol):
    """Structural interface satisfied by BottleDetectorTracker and test mocks."""

    @property
    def metrics(self) -> Any: ...

    def update_geometry(self, geometry: ProcessedGeometry) -> None: ...

    def reset(self) -> None: ...

    def update(self, packet: FramePacket) -> list[Track]: ...


class _BoundedLatencyStats:
    """Fixed-memory streaming statistics (population mean + rolling p50/p95 window)."""

    def __init__(self, maxlen: int = 5000) -> None:
        self.count: int = 0
        self.total_ms: float = 0.0
        self.recent: deque[float] = deque(maxlen=maxlen)

    def record(self, value_ms: float) -> None:
        self.count += 1
        self.total_ms += value_ms
        self.recent.append(value_ms)

    @property
    def avg_ms(self) -> float:
        return (self.total_ms / self.count) if self.count > 0 else 0.0

    def percentile(self, q: float) -> float:
        if not self.recent:
            return 0.0
        return float(np.percentile(np.array(self.recent, dtype=np.float64), q))

    @property
    def p50_ms(self) -> float:
        return self.percentile(50.0)

    @property
    def p95_ms(self) -> float:
        return self.percentile(95.0)

    @property
    def fps(self) -> float:
        return (self.count * 1000.0 / self.total_ms) if self.total_ms > 0.0 else 0.0


def _resolve_log_paths(
    log_dir: str, log_prefix: str | None, log_format: str
) -> tuple[Path, Path, Path]:
    dir_path = Path(log_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ext = log_format
    if log_prefix:
        return (
            dir_path / f"{log_prefix}_count_events.{ext}",
            dir_path / f"{log_prefix}_telemetry.{ext}",
            dir_path / f"{log_prefix}_speed_telemetry.{ext}",
        )
    return (
        dir_path / f"count_events_{stamp}.{ext}",
        dir_path / f"frame_telemetry_{stamp}.{ext}",
        dir_path / f"speed_telemetry_{stamp}.{ext}",
    )


class _IncrementalDualLogger:
    """Streams count events, frame telemetry, and per-track speed records with bounded memory."""

    def __init__(
        self, count_path: Path, telemetry_path: Path, speed_path: Path, log_format: str
    ) -> None:
        self.log_format = log_format
        self.count_path = count_path
        self.telemetry_path = telemetry_path
        self.speed_path = speed_path
        self.count_path.parent.mkdir(parents=True, exist_ok=True)
        self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        self.speed_path.parent.mkdir(parents=True, exist_ok=True)

        self._count_fh: TextIO = self.count_path.open("w", encoding="utf-8", newline="")
        self._tel_fh: TextIO = self.telemetry_path.open("w", encoding="utf-8", newline="")
        self._speed_fh: TextIO = self.speed_path.open("w", encoding="utf-8", newline="")
        self._count_writer: csv.DictWriter[str] | None = None
        self._tel_writer: csv.DictWriter[str] | None = None
        self._speed_writer: csv.DictWriter[str] | None = None
        self._frames_since_flush = 0

        if self.log_format == "csv":
            self._count_writer = csv.DictWriter(
                self._count_fh,
                fieldnames=[
                    "event_id",
                    "session_id",
                    "track_id",
                    "timestamp_sec",
                    "status",
                    "reason",
                    "direction_sign",
                    "confirmed_total",
                    "uncertain_total",
                    "reverse_total",
                ],
            )
            self._count_writer.writeheader()
            self._tel_writer = csv.DictWriter(
                self._tel_fh,
                fieldnames=[
                    "frame_index",
                    "session_id",
                    "timestamp_sec",
                    "timestamp_quality",
                    "discontinuity",
                    "lighting_clahe_active",
                    "belt_speed",
                    "belt_units",
                    "belt_state",
                    "belt_method",
                    "belt_confidence",
                    "belt_inliers",
                    "belt_reason",
                    "camera_motion_detected",
                    "calibration_invalidated",
                    "active_tracks",
                    "confirmed_count",
                    "uncertain_count",
                    "reverse_count",
                    "bottle_fresh_tracks",
                    "bottle_held_tracks",
                    "bottle_speed_median",
                    "relative_valid_tracks",
                    "dropped_frames",
                    "frame_age_sec",
                    "processing_latency_ms",
                    "render_encode_ms",
                    "fps",
                ],
            )
            self._tel_writer.writeheader()
            self._speed_writer = csv.DictWriter(
                self._speed_fh,
                fieldnames=[
                    "frame_index",
                    "session_id",
                    "track_id",
                    "timestamp_sec",
                    "track_status",
                    "speed_value",
                    "units",
                    "status",
                    "confidence",
                    "age_seconds",
                    "sample_count",
                    "is_held",
                    "relative_to_belt",
                    "reason",
                ],
            )
            self._speed_writer.writeheader()

    def write_speed_records(
        self,
        frame_index: int,
        session_id: str,
        timestamp_sec: float,
        tracks: list[Track],
        bottle_speeds: dict[int, SpeedEstimate],
        force_flush: bool = False,
    ) -> None:
        for trk in tracks:
            se = bottle_speeds.get(trk.track_id)
            if se is None:
                continue
            rec = {
                "frame_index": frame_index,
                "session_id": trk.session_id or session_id,
                "track_id": trk.track_id,
                "timestamp_sec": round(timestamp_sec, 4),
                "track_status": trk.status.value,
                "speed_value": round(se.value, 4) if se.value is not None else None,
                "units": se.units.value,
                "status": se.status.value,
                "confidence": round(se.confidence, 4),
                "age_seconds": round(se.age_seconds, 4),
                "sample_count": se.sample_count,
                "is_held": se.is_held,
                "relative_to_belt": round(se.relative_to_belt, 4)
                if se.relative_to_belt is not None
                else None,
                "reason": se.reason,
            }
            if self.log_format == "jsonl":
                self._speed_fh.write(json.dumps(rec) + "\n")
            else:
                assert self._speed_writer is not None
                self._speed_writer.writerow(rec)
        if force_flush or self._frames_since_flush == 0:
            self._speed_fh.flush()

    def write_count_event(
        self,
        evt: CountEvent,
        confirmed_total: int,
        uncertain_total: int,
        reverse_total: int,
    ) -> None:
        rec = {
            "event_id": evt.event_id,
            "session_id": evt.session_id,
            "track_id": evt.track_id,
            "timestamp_sec": round(evt.timestamp, 4),
            "status": evt.status.value,
            "reason": evt.reason,
            "direction_sign": evt.direction_sign,
            "confirmed_total": confirmed_total,
            "uncertain_total": uncertain_total,
            "reverse_total": reverse_total,
        }
        if self.log_format == "jsonl":
            self._count_fh.write(json.dumps(rec) + "\n")
        else:
            assert self._count_writer is not None
            self._count_writer.writerow(rec)
        self._count_fh.flush()

    def write_telemetry(self, rec: dict[str, Any], force_flush: bool = False) -> None:
        if self.log_format == "jsonl":
            self._tel_fh.write(json.dumps(rec) + "\n")
        else:
            assert self._tel_writer is not None
            self._tel_writer.writerow(rec)
        self._frames_since_flush += 1
        if force_flush or self._frames_since_flush >= 24:
            self._tel_fh.flush()
            self._frames_since_flush = 0

    def close(self) -> None:
        for fh in (self._count_fh, self._tel_fh, self._speed_fh):
            try:
                fh.flush()
                fh.close()
            except Exception:
                pass


@dataclass
class PipelineSummary:
    """Bounded aggregate metrics returned by `run_pipeline`."""

    source: str
    frames_processed: int
    dropped_frames: int
    confirmed_count: int
    uncertain_count: int
    reverse_count: int
    belt_state_counts: dict[str, int]
    belt_fresh_valid_frames: int
    belt_unknown_frames: int
    calibration_mode: str
    speed_units: str
    calibration_invalidated: bool
    detector_backend: str
    fallback_triggered: bool
    fallback_reason: str | None
    detector_avg_latency_ms: float
    detector_p50_latency_ms: float
    detector_p95_latency_ms: float
    processing_avg_latency_ms: float
    processing_p50_latency_ms: float
    processing_p95_latency_ms: float
    processing_fps: float
    render_encode_avg_latency_ms: float
    render_encode_p95_latency_ms: float
    e2e_avg_latency_ms: float
    e2e_p50_latency_ms: float
    e2e_p95_latency_ms: float
    e2e_fps: float
    count_log_path: str
    telemetry_log_path: str
    speed_log_path: str
    output_video_path: str | None
    output_video_segments: list[str]
    stopped_by_user: bool


def _resolved_if_local(path_str: str | None) -> Path | None:
    if not path_str:
        return None
    lower = path_str.lower()
    if lower.startswith(("rtsp://", "rtsps://", "http://", "https://")) or path_str.strip().isdigit():
        return None
    try:
        return Path(path_str).resolve()
    except OSError:
        return Path(path_str)


def _assert_no_path_collisions(
    source: str,
    calibration_path: str,
    calibration_explicit: bool,
    output_targets: list[tuple[str, Path]],
) -> None:
    """Protect raw source and calibration files from being overwritten by video/log outputs."""
    protected: list[tuple[str, Path]] = []
    src_res = _resolved_if_local(source)
    if src_res is not None:
        protected.append(("source", src_res))

    cal_res = _resolved_if_local(calibration_path)
    if cal_res is not None and (calibration_explicit or cal_res.exists()):
        protected.append(("calibration", cal_res))

    seen_targets: dict[Path, str] = {}
    for label, tgt_path in output_targets:
        res_tgt = tgt_path.resolve()
        for prot_label, prot_path in protected:
            if res_tgt == prot_path:
                raise ValueError(
                    f"Output/log path for {label} ({tgt_path}) must not overwrite protected {prot_label} file ({prot_path})."
                )
        if res_tgt in seen_targets:
            raise ValueError(
                f"Output/log collision between {seen_targets[res_tgt]} and {label} at {tgt_path}."
            )
        seen_targets[res_tgt] = label


def _validate_safe_output_path(source: str, output_video_path: str | None) -> Path | None:
    if not output_video_path:
        return None
    out_path = Path(output_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


def _resolve_calibration(
    cfg: AppConfig,
    proc_w: int,
    proc_h: int,
    first_frame: np.ndarray,
) -> BeltCalibration:
    calib_path = Path(cfg.output.calibration_path)
    if cfg.output.calibration_explicit or calib_path.exists():
        # Explicit --calib or present calibration.json must validate cleanly or fail explicitly.
        if not calib_path.exists():
            raise CalibrationError(f"Explicit calibration file not found: {calib_path}")
        return BeltCalibration.load(
            calib_path,
            expected_processed_size=(proc_w, proc_h),
            expected_source_identity=cfg.source.source,
            frame=first_frame,
        )
    return BeltCalibration.uncalibrated(
        processed_size=(proc_w, proc_h),
        source_identity=cfg.source.source,
        forward_direction=cfg.geometry.forward_direction,
    )


def run_pipeline(
    cfg: AppConfig,
    source_obj: FrameSource | None = None,
    detector_factory: Callable[[AppConfig, ProcessedGeometry], DetectorProtocol] | None = None,
    calibration_override: BeltCalibration | None = None,
) -> PipelineSummary:
    """Execute the full Stage 1-9 conveyor monitoring pipeline safely."""
    masked_src = mask_source_credentials(str(cfg.source.source))
    count_path, tel_path, speed_path = _resolve_log_paths(
        cfg.output.log_dir, cfg.output.log_prefix, cfg.output.log_format
    )
    out_path_raw = Path(cfg.output.output_video_path) if cfg.output.output_video_path else None
    targets: list[tuple[str, Path]] = [
        ("count_log", count_path),
        ("telemetry_log", tel_path),
        ("speed_log", speed_path),
    ]
    if out_path_raw is not None:
        targets.append(("output_video", out_path_raw))
    _assert_no_path_collisions(
        source=cfg.source.source,
        calibration_path=cfg.output.calibration_path,
        calibration_explicit=cfg.output.calibration_explicit,
        output_targets=targets,
    )
    safe_out_path = _validate_safe_output_path(cfg.source.source, cfg.output.output_video_path)

    src = source_obj if source_obj is not None else FrameSource(cfg.source)
    normalizer = LightingNormalizer(cfg.preprocess)
    dual_logger = _IncrementalDualLogger(
        count_path, tel_path, speed_path, cfg.output.log_format
    )

    detector: DetectorProtocol | None = None
    counter: LineCounter | None = None
    belt_speed: BeltSpeedEstimator | None = None
    bottle_speed: BottleSpeedEstimator | None = None
    calib: BeltCalibration | None = calibration_override
    geometry: ProcessedGeometry | None = None
    writer: cv2.VideoWriter | None = None
    writer_size: tuple[int, int] | None = None
    writer_seg_idx = 0
    output_video_segments: list[str] = []

    recent_uncertain: deque[CountEvent] = deque(maxlen=32)
    belt_state_counts: dict[str, int] = {st.value: 0 for st in BeltState}
    belt_fresh_valid_frames = 0
    belt_unknown_frames = 0
    proc_stats = _BoundedLatencyStats(maxlen=5000)
    render_encode_stats = _BoundedLatencyStats(maxlen=5000)
    e2e_stats = _BoundedLatencyStats(maxlen=5000)
    frames_processed = 0
    calibration_invalidated = False
    stopped_by_user = False
    display_opened = False
    window_name = "Guardex AI — Conveyor Monitor"

    wall_t0 = time.perf_counter()
    try:
        src.open()
        while True:
            t_frame_start = time.perf_counter()
            packet = src.read()
            if packet is None:
                break

            t_proc_start = time.perf_counter()
            proc_h, proc_w = packet.frame.shape[:2]
            is_non_start_disc = (
                packet.discontinuity
                and packet.discontinuity_reason != DiscontinuityReason.STREAM_START
            )
            geometry_rebuilt = False

            if geometry is None or packet.discontinuity_reason == DiscontinuityReason.RESOLUTION_CHANGE:
                geometry = cfg.to_processed_geometry(proc_w, proc_h)
                if calib is None or packet.discontinuity_reason == DiscontinuityReason.RESOLUTION_CHANGE:
                    if calibration_override is not None:
                        ok, reason = calibration_override.check_compatibility(
                            processed_size=(proc_w, proc_h),
                            source_identity=cfg.source.source,
                        )
                        if not ok:
                            raise CalibrationError(reason)
                        calib = calibration_override
                    else:
                        calib = _resolve_calibration(cfg, proc_w, proc_h, packet.frame)

                if detector is None:
                    if detector_factory is not None:
                        detector = detector_factory(cfg, geometry)
                    else:
                        detector = BottleDetectorTracker(
                            cfg.detector, geometry, max_cpu_threads=cfg.runtime.max_cpu_threads
                        )
                else:
                    detector.update_geometry(geometry)

                if counter is None:
                    counter = LineCounter(cfg.counter, geometry)
                else:
                    counter.update_geometry(geometry)
                    geometry_rebuilt = True

                if belt_speed is None:
                    belt_speed = BeltSpeedEstimator(cfg.belt_speed, geometry, calibration=calib)
                else:
                    belt_speed.update_geometry(geometry)
                    belt_speed.set_calibration(calib)

                if bottle_speed is None:
                    bottle_speed = BottleSpeedEstimator(cfg.speed, calibration=calib)
                else:
                    bottle_speed.set_calibration(calib)

            if is_non_start_disc:
                normalizer.reset()

            norm_pkt = normalizer.process(packet)
            assert (
                detector is not None
                and counter is not None
                and belt_speed is not None
                and bottle_speed is not None
                and calib is not None
            )

            tracks = detector.update(norm_pkt)
            disc_flag = is_non_start_disc and not geometry_rebuilt

            belt_est: BeltSpeedEstimate = belt_speed.update(norm_pkt, tracks=tracks)
            if belt_est.calibration_invalidated:
                calibration_invalidated = True
            if belt_est.camera_motion_detected:
                # Reset tracking/counting state conservatively on camera pan/shake so shifted boxes cannot count.
                if hasattr(detector, "reset"):
                    detector.reset()
                disc_flag = True

            events = counter.update(
                tracks,
                timestamp=norm_pkt.timestamp,
                frame_index=norm_pkt.source_index,
                discontinuity=disc_flag,
            )
            bottle_speeds = bottle_speed.update(
                tracks,
                timestamp=norm_pkt.timestamp,
                belt_estimate=belt_est,
                discontinuity=disc_flag,
                belt_axis=belt_est.axis,
                belt_calibration_id=belt_est.calibration_id,
            )

            t_proc_done = time.perf_counter()
            proc_ms = (t_proc_done - t_proc_start) * 1000.0
            proc_stats.record(proc_ms)
            frames_processed += 1

            belt_state_counts[belt_est.state.value] += 1
            if belt_est.state != BeltState.UNKNOWN and belt_est.value is not None:
                belt_fresh_valid_frames += 1
            else:
                belt_unknown_frames += 1

            running_e2e_fps = (
                e2e_stats.fps if e2e_stats.count > 0 else (1000.0 / max(1e-3, proc_ms))
            )
            running_e2e_lat = (
                e2e_stats.recent[-1] if e2e_stats.recent else proc_ms
            )

            need_render = safe_out_path is not None or cfg.output.show_display
            if need_render:
                counted_keys = counter.counted_track_keys
                counted_ids = {
                    trk.track_id
                    for trk in tracks
                    if (trk.session_id, trk.track_id) in counted_keys
                }
                vis = draw_overlay(
                    packet=norm_pkt,
                    geometry=geometry,
                    tracks=tracks,
                    confirmed_count=counter.confirmed_count,
                    uncertain_events=list(recent_uncertain),
                    bottle_speeds=bottle_speeds,
                    belt_speed=belt_est,
                    counted_track_ids=counted_ids,
                    reverse_count=counter.reverse_count,
                    flow_vectors=belt_speed.last_flow_vectors,
                    processing_fps=running_e2e_fps,
                    dropped_frames=src.metrics.dropped_frames,
                    latency_ms=running_e2e_lat,
                    frame_age_sec=(
                        max(0.0, time.monotonic() - norm_pkt.timestamp)
                        if getattr(src, "is_live", False)
                        and norm_pkt.timestamp_quality == TimestampQuality.MONOTONIC_CAPTURE
                        else None
                    ),
                    calibration_mode=calib.mode.value,
                    is_approximate_calib=calib.is_approximate,
                    calibration_invalidated=calibration_invalidated,
                    lighting_clahe_active=normalizer.clahe_active,
                )

                if safe_out_path is not None:
                    if writer is None:
                        writer = cv2.VideoWriter(
                            str(safe_out_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            src.declared_fps,
                            (proc_w, proc_h),
                        )
                        if not writer.isOpened():
                            raise RuntimeError(f"Failed to open VideoWriter at {safe_out_path}")
                        writer_size = (proc_w, proc_h)
                        output_video_segments.append(str(safe_out_path))
                    elif writer_size != (proc_w, proc_h):
                        writer.release()
                        writer_seg_idx += 1
                        seg_path = safe_out_path.with_name(
                            f"{safe_out_path.stem}_res_{proc_w}x{proc_h}_seg{writer_seg_idx}{safe_out_path.suffix}"
                        )
                        _assert_no_path_collisions(
                            source=cfg.source.source,
                            calibration_path=cfg.output.calibration_path,
                            calibration_explicit=cfg.output.calibration_explicit,
                            output_targets=[
                                ("count_log", count_path),
                                ("telemetry_log", tel_path),
                                ("speed_log", speed_path),
                                ("output_video_segment", seg_path),
                            ],
                        )
                        logger.warning(
                            "Resolution changed from %s to %s; rotating VideoWriter output to %s",
                            writer_size,
                            (proc_w, proc_h),
                            seg_path,
                        )
                        writer = cv2.VideoWriter(
                            str(seg_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            src.declared_fps,
                            (proc_w, proc_h),
                        )
                        if not writer.isOpened():
                            raise RuntimeError(f"Failed to open VideoWriter segment at {seg_path}")
                        writer_size = (proc_w, proc_h)
                        output_video_segments.append(str(seg_path))
                    writer.write(vis)

                if cfg.output.show_display:
                    cv2.imshow(window_name, vis)
                    display_opened = True
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        stopped_by_user = True
                        break

            render_encode_ms = (time.perf_counter() - t_proc_done) * 1000.0
            render_encode_stats.record(render_encode_ms)

            for evt in events:
                if evt.status == CountStatus.UNCERTAIN:
                    recent_uncertain.append(evt)
                dual_logger.write_count_event(
                    evt,
                    confirmed_total=counter.confirmed_count,
                    uncertain_total=counter.uncertain_count,
                    reverse_total=counter.reverse_count,
                )

            valid_vals = [
                se.value
                for se in bottle_speeds.values()
                if se.value is not None and se.status in (SpeedStatus.VALID, SpeedStatus.STATIONARY)
            ]
            fresh_bottle_tracks = sum(
                1
                for se in bottle_speeds.values()
                if not se.is_held and se.status in (SpeedStatus.VALID, SpeedStatus.STATIONARY)
            )
            held_bottle_tracks = sum(1 for se in bottle_speeds.values() if se.is_held)
            rel_valid = sum(1 for se in bottle_speeds.values() if se.relative_to_belt is not None)
            frame_age_sec = (
                max(0.0, time.monotonic() - norm_pkt.timestamp)
                if getattr(src, "is_live", False)
                and norm_pkt.timestamp_quality == TimestampQuality.MONOTONIC_CAPTURE
                else None
            )

            dual_logger.write_telemetry(
                {
                    "frame_index": norm_pkt.source_index,
                    "session_id": norm_pkt.session_id,
                    "timestamp_sec": round(norm_pkt.timestamp, 4),
                    "timestamp_quality": norm_pkt.timestamp_quality.value,
                    "discontinuity": norm_pkt.discontinuity_reason.value,
                    "lighting_clahe_active": normalizer.clahe_active,
                    "belt_speed": round(belt_est.value, 3) if belt_est.value is not None else None,
                    "belt_units": belt_est.units.value,
                    "belt_state": belt_est.state.value,
                    "belt_method": belt_est.method,
                    "belt_confidence": round(belt_est.confidence, 3),
                    "belt_inliers": belt_est.inlier_count,
                    "belt_reason": belt_est.reason,
                    "camera_motion_detected": belt_est.camera_motion_detected,
                    "calibration_invalidated": belt_est.calibration_invalidated,
                    "active_tracks": len(tracks),
                    "confirmed_count": counter.confirmed_count,
                    "uncertain_count": counter.uncertain_count,
                    "reverse_count": counter.reverse_count,
                    "bottle_fresh_tracks": fresh_bottle_tracks,
                    "bottle_held_tracks": held_bottle_tracks,
                    "bottle_speed_median": round(float(np.median(valid_vals)), 3) if valid_vals else None,
                    "relative_valid_tracks": rel_valid,
                    "dropped_frames": src.metrics.dropped_frames,
                    "frame_age_sec": round(frame_age_sec, 4) if frame_age_sec is not None else None,
                    "processing_latency_ms": round(proc_ms, 2),
                    "render_encode_ms": round(render_encode_ms, 2),
                    "fps": round(running_e2e_fps, 2),
                },
                force_flush=bool(events or norm_pkt.discontinuity),
            )
            dual_logger.write_speed_records(
                frame_index=norm_pkt.source_index,
                session_id=norm_pkt.session_id,
                timestamp_sec=norm_pkt.timestamp,
                tracks=tracks,
                bottle_speeds=bottle_speeds,
                force_flush=bool(events or norm_pkt.discontinuity),
            )

            e2e_ms = (time.perf_counter() - t_frame_start) * 1000.0
            e2e_stats.record(e2e_ms)
    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C); shutting down gracefully.")
        stopped_by_user = True
    finally:
        dual_logger.close()
        if writer is not None:
            writer.release()
        if display_opened:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        src.close()

    wall_sec = max(1e-9, time.perf_counter() - wall_t0)
    det_metrics = getattr(detector, "metrics", None)
    det_avg = float(getattr(det_metrics, "avg_latency_ms", 0.0)) if det_metrics is not None else 0.0
    det_p50 = float(getattr(det_metrics, "p50_latency_ms", 0.0)) if det_metrics is not None else 0.0
    det_p95 = float(getattr(det_metrics, "p95_latency_ms", 0.0)) if det_metrics is not None else 0.0
    backend_name = str(getattr(detector, "backend_name", "custom"))
    fb_triggered = bool(getattr(detector, "fallback_triggered", False))
    fb_reason = getattr(detector, "fallback_reason", None)

    return PipelineSummary(
        source=masked_src,
        frames_processed=frames_processed,
        dropped_frames=src.metrics.dropped_frames,
        confirmed_count=counter.confirmed_count if counter is not None else 0,
        uncertain_count=counter.uncertain_count if counter is not None else 0,
        reverse_count=counter.reverse_count if counter is not None else 0,
        belt_state_counts=belt_state_counts,
        belt_fresh_valid_frames=belt_fresh_valid_frames,
        belt_unknown_frames=belt_unknown_frames,
        calibration_mode=calib.mode.value if calib is not None else "uncalibrated",
        speed_units=calib.speed_units.value if calib is not None else "px/s",
        calibration_invalidated=calibration_invalidated,
        detector_backend=backend_name,
        fallback_triggered=fb_triggered,
        fallback_reason=fb_reason,
        detector_avg_latency_ms=round(det_avg, 2),
        detector_p50_latency_ms=round(det_p50, 2),
        detector_p95_latency_ms=round(det_p95, 2),
        processing_avg_latency_ms=round(proc_stats.avg_ms, 2),
        processing_p50_latency_ms=round(proc_stats.p50_ms, 2),
        processing_p95_latency_ms=round(proc_stats.p95_ms, 2),
        processing_fps=round(proc_stats.fps, 2),
        render_encode_avg_latency_ms=round(render_encode_stats.avg_ms, 2),
        render_encode_p95_latency_ms=round(render_encode_stats.p95_ms, 2),
        e2e_avg_latency_ms=round(e2e_stats.avg_ms, 2),
        e2e_p50_latency_ms=round(e2e_stats.p50_ms, 2),
        e2e_p95_latency_ms=round(e2e_stats.p95_ms, 2),
        e2e_fps=round(frames_processed / wall_sec, 2) if frames_processed else 0.0,
        count_log_path=str(dual_logger.count_path),
        telemetry_log_path=str(dual_logger.telemetry_path),
        speed_log_path=str(dual_logger.speed_path),
        output_video_path=output_video_segments[0] if output_video_segments else None,
        output_video_segments=output_video_segments,
        stopped_by_user=stopped_by_user,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Guardex Conveyor Monitoring System."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = load_config(argv)
    summary = run_pipeline(cfg)
    print(
        json.dumps(
            {
                "source": summary.source,
                "frames_processed": summary.frames_processed,
                "dropped_frames": summary.dropped_frames,
                "confirmed_count": summary.confirmed_count,
                "uncertain_count": summary.uncertain_count,
                "reverse_count": summary.reverse_count,
                "belt_state_counts": summary.belt_state_counts,
                "belt_fresh_valid_frames": summary.belt_fresh_valid_frames,
                "belt_unknown_frames": summary.belt_unknown_frames,
                "calibration_mode": summary.calibration_mode,
                "speed_units": summary.speed_units,
                "calibration_invalidated": summary.calibration_invalidated,
                "detector_backend": summary.detector_backend,
                "fallback_triggered": summary.fallback_triggered,
                "fallback_reason": summary.fallback_reason,
                "detector_avg_latency_ms": summary.detector_avg_latency_ms,
                "detector_p50_latency_ms": summary.detector_p50_latency_ms,
                "detector_p95_latency_ms": summary.detector_p95_latency_ms,
                "processing_avg_latency_ms": summary.processing_avg_latency_ms,
                "processing_p50_latency_ms": summary.processing_p50_latency_ms,
                "processing_p95_latency_ms": summary.processing_p95_latency_ms,
                "processing_fps": summary.processing_fps,
                "render_encode_avg_latency_ms": summary.render_encode_avg_latency_ms,
                "render_encode_p95_latency_ms": summary.render_encode_p95_latency_ms,
                "e2e_avg_latency_ms": summary.e2e_avg_latency_ms,
                "e2e_p50_latency_ms": summary.e2e_p50_latency_ms,
                "e2e_p95_latency_ms": summary.e2e_p95_latency_ms,
                "e2e_fps": summary.e2e_fps,
                "count_log_path": summary.count_log_path,
                "telemetry_log_path": summary.telemetry_log_path,
                "speed_log_path": summary.speed_log_path,
                "output_video_path": summary.output_video_path,
                "output_video_segments": summary.output_video_segments,
                "stopped_by_user": summary.stopped_by_user,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
