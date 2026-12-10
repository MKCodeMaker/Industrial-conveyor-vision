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

    def update(self, packet: FramePacket) -> list[Track]: ...


class _IncrementalDualLogger:
    """Streams count events and per-frame telemetry separately with bounded memory."""

    def __init__(self, log_dir: str, log_prefix: str | None, log_format: str) -> None:
        self.log_format = log_format
        dir_path = Path(log_dir)
        dir_path.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ext = log_format

        if log_prefix:
            self.count_path = dir_path / f"{log_prefix}_count_events.{ext}"
            self.telemetry_path = dir_path / f"{log_prefix}_telemetry.{ext}"
        else:
            self.count_path = dir_path / f"count_events_{stamp}.{ext}"
            self.telemetry_path = dir_path / f"frame_telemetry_{stamp}.{ext}"

        self._count_fh: TextIO = self.count_path.open("w", encoding="utf-8", newline="")
        self._tel_fh: TextIO = self.telemetry_path.open("w", encoding="utf-8", newline="")
        self._count_writer: csv.DictWriter[str] | None = None
        self._tel_writer: csv.DictWriter[str] | None = None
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
                    "latency_ms",
                    "fps",
                ],
            )
            self._tel_writer.writeheader()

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
        for fh in (self._count_fh, self._tel_fh):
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
    e2e_avg_latency_ms: float
    e2e_p95_latency_ms: float
    e2e_fps: float
    count_log_path: str
    telemetry_log_path: str
    output_video_path: str | None
    stopped_by_user: bool


def _validate_safe_output_path(source: str, output_video_path: str | None) -> Path | None:
    if not output_video_path:
        return None
    out_path = Path(output_video_path)
    src_path = Path(source)
    try:
        if src_path.exists() and out_path.resolve() == src_path.resolve():
            raise ValueError(
                f"Output video path ({out_path}) must not overwrite raw source footage ({src_path})."
            )
    except OSError:
        pass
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
    """Execute the full Stage 1-8 conveyor monitoring pipeline safely."""
    masked_src = mask_source_credentials(str(cfg.source.source))
    safe_out_path = _validate_safe_output_path(cfg.source.source, cfg.output.output_video_path)

    src = source_obj if source_obj is not None else FrameSource(cfg.source)
    normalizer = LightingNormalizer(cfg.preprocess)
    dual_logger = _IncrementalDualLogger(
        cfg.output.log_dir, cfg.output.log_prefix, cfg.output.log_format
    )

    detector: DetectorProtocol | None = None
    counter: LineCounter | None = None
    belt_speed: BeltSpeedEstimator | None = None
    bottle_speed: BottleSpeedEstimator | None = None
    calib: BeltCalibration | None = calibration_override
    geometry: ProcessedGeometry | None = None
    writer: cv2.VideoWriter | None = None

    recent_uncertain: deque[CountEvent] = deque(maxlen=32)
    belt_state_counts: dict[str, int] = {st.value: 0 for st in BeltState}
    belt_fresh_valid_frames = 0
    belt_unknown_frames = 0
    latencies_ms: list[float] = []
    frames_processed = 0
    calibration_invalidated = False
    stopped_by_user = False
    display_opened = False
    window_name = "Guardex AI — Conveyor Monitor"

    wall_t0 = time.perf_counter()
    try:
        src.open()
        while True:
            t0 = time.perf_counter()
            packet = src.read()
            if packet is None:
                break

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

            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            frames_processed += 1
            inst_fps = 1000.0 / max(1e-3, dt_ms)

            belt_state_counts[belt_est.state.value] += 1
            if belt_est.state != BeltState.UNKNOWN and belt_est.value is not None:
                belt_fresh_valid_frames += 1
            else:
                belt_unknown_frames += 1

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
                    "latency_ms": round(dt_ms, 2),
                    "fps": round(inst_fps, 2),
                },
                force_flush=bool(events or norm_pkt.discontinuity),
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
                    processing_fps=inst_fps,
                    dropped_frames=src.metrics.dropped_frames,
                    latency_ms=dt_ms,
                    frame_age_sec=frame_age_sec,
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
                    writer.write(vis)

                if cfg.output.show_display:
                    cv2.imshow(window_name, vis)
                    display_opened = True
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        stopped_by_user = True
                        break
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
    arr_lat = np.array(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])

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
        e2e_avg_latency_ms=round(float(np.mean(arr_lat)), 2) if frames_processed else 0.0,
        e2e_p95_latency_ms=round(float(np.percentile(arr_lat, 95)), 2) if frames_processed else 0.0,
        e2e_fps=round(frames_processed / wall_sec, 2) if frames_processed else 0.0,
        count_log_path=str(dual_logger.count_path),
        telemetry_log_path=str(dual_logger.telemetry_path),
        output_video_path=str(safe_out_path) if safe_out_path is not None else None,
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
                "e2e_avg_latency_ms": summary.e2e_avg_latency_ms,
                "e2e_p95_latency_ms": summary.e2e_p95_latency_ms,
                "e2e_fps": summary.e2e_fps,
                "count_log_path": summary.count_log_path,
                "telemetry_log_path": summary.telemetry_log_path,
                "output_video_path": summary.output_video_path,
                "stopped_by_user": summary.stopped_by_user,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
