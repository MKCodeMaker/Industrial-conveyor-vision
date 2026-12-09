"""Reusable Stage 1-4 verification script (ingestion, lighting, tracking, counting).

Exercises Stages 1-4 sequentially on an offline clip or stream without modifying
raw footage and writes optional preview/event artifacts under ``output/``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time

import cv2

from config import AppConfig, load_config, mask_source_credentials
from counter import LineCounter
from detector import BottleDetectorTracker
from models import DiscontinuityReason, TimestampQuality
from preprocess import LightingNormalizer
from video_io import FrameSource


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify Stages 1-4: FrameSource, LightingNormalizer, BottleDetectorTracker, and LineCounter."
    )
    parser.add_argument("--source", type=str, default=None, help="Override video source path or URL.")
    parser.add_argument("--weights", type=str, default=None, help="Override YOLO weights path.")
    parser.add_argument(
        "--lighting-norm",
        action="store_true",
        help="Enable adaptive CLAHE lighting normalization.",
    )
    parser.add_argument(
        "--out-video",
        type=str,
        default="output/stage4_counting_preview.mp4",
        help="Output annotated MP4 path (skipped if --no-video is set).",
    )
    parser.add_argument(
        "--events-log",
        type=str,
        default="output/stage4_count_events.jsonl",
        help="Output JSONL path for confirmed/uncertain/reverse count events.",
    )
    parser.add_argument("--no-video", action="store_true", help="Skip writing annotated output video.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional cap on processed frames (0 = all).")
    return parser


def _draw_overlay(
    frame,
    geometry,
    tracks,
    counter: LineCounter,
    latency_ms: float,
) -> None:
    """Draw ROI, counting line, dead zone, active tracks, and Stage 4 totals."""
    poly = [(int(round(x)), int(round(y))) for x, y in geometry.belt_polygon]
    for idx in range(len(poly)):
        cv2.line(frame, poly[idx], poly[(idx + 1) % len(poly)], (80, 200, 80), 1)

    p1 = (int(round(geometry.line_start[0])), int(round(geometry.line_start[1])))
    p2 = (int(round(geometry.line_end[0])), int(round(geometry.line_end[1])))
    cv2.line(frame, p1, p2, (0, 255, 255), 2)

    nx, ny = geometry.line_normal
    dz = geometry.dead_zone_px
    for sign in (-1.0, 1.0):
        d1 = (int(round(geometry.line_start[0] + sign * dz * nx)), int(round(geometry.line_start[1] + sign * dz * ny)))
        d2 = (int(round(geometry.line_end[0] + sign * dz * nx)), int(round(geometry.line_end[1] + sign * dz * ny)))
        cv2.line(frame, d1, d2, (0, 165, 255), 1)

    for trk in tracks:
        x1, y1, x2, y2 = (int(round(v)) for v in trk.bbox.as_xyxy())
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)
        cv2.putText(
            frame,
            f"ID {trk.track_id} ({trk.confidence:.2f})",
            (x1, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 220, 100),
            1,
            cv2.LINE_AA,
        )

    hud = (
        f"Confirmed: {counter.confirmed_count} | "
        f"Uncertain: {counter.uncertain_count} | "
        f"Reverse: {counter.reverse_count} | "
        f"Det: {latency_ms:.1f} ms"
    )
    cv2.putText(frame, hud, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, hud, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)


def run_verification(cfg: AppConfig, out_video: str | None, events_log: str | None, max_frames: int = 0) -> dict:
    """Run Stages 1-4 sequentially and return collected summary metrics."""
    src = FrameSource(cfg.source)
    normalizer = LightingNormalizer(cfg.preprocess)
    detector: BottleDetectorTracker | None = None
    counter: LineCounter | None = None
    geometry = None
    writer: cv2.VideoWriter | None = None

    all_events = []
    source_pts_frames = 0
    fallback_fps_frames = 0
    wall_t0 = time.perf_counter()

    try:
        src.open()
        while True:
            packet = src.read()
            if packet is None:
                break

            if packet.timestamp_quality == TimestampQuality.SOURCE_PTS:
                source_pts_frames += 1
            elif packet.timestamp_quality == TimestampQuality.CONSTANT_FPS_FALLBACK:
                fallback_fps_frames += 1

            proc_h, proc_w = packet.frame.shape[:2]
            if geometry is None or packet.discontinuity_reason == DiscontinuityReason.RESOLUTION_CHANGE:
                geometry = cfg.to_processed_geometry(proc_w, proc_h)
                if detector is None:
                    detector = BottleDetectorTracker(
                        config=cfg.detector,
                        geometry=geometry,
                        max_cpu_threads=cfg.runtime.max_cpu_threads,
                    )
                else:
                    detector.update_geometry(geometry)
                if counter is None:
                    counter = LineCounter(cfg.counter, geometry)
                else:
                    counter.update_geometry(geometry)

            if packet.discontinuity and packet.discontinuity_reason != DiscontinuityReason.STREAM_START:
                normalizer.reset()
                if packet.discontinuity_reason == DiscontinuityReason.RECONNECT and counter is not None:
                    counter.reset(preserve_totals=True)

            norm_packet = normalizer.process(packet)
            assert detector is not None and counter is not None and geometry is not None
            tracks = detector.update(norm_packet)
            events = counter.update(tracks, timestamp=norm_packet.timestamp)
            all_events.extend(events)

            if out_video is not None:
                if writer is None:
                    out_path = Path(out_video)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_path), fourcc, src.declared_fps, (proc_w, proc_h))
                vis = norm_packet.frame.copy()
                _draw_overlay(vis, geometry, tracks, counter, detector.metrics.last_latency_ms)
                writer.write(vis)

            if max_frames > 0 and detector.metrics.frames_processed >= max_frames:
                break
    finally:
        if writer is not None:
            writer.release()
        src.close()

    wall_sec = max(1e-9, time.perf_counter() - wall_t0)

    if events_log is not None:
        log_path = Path(events_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as fh:
            for evt in all_events:
                fh.write(
                    json.dumps(
                        {
                            "event_id": evt.event_id,
                            "track_id": evt.track_id,
                            "session_id": evt.session_id,
                            "timestamp_sec": round(evt.timestamp, 4),
                            "status": evt.status.value,
                            "reason": evt.reason,
                            "direction_sign": evt.direction_sign,
                            "crossing_point": (
                                [round(evt.crossing_point[0], 2), round(evt.crossing_point[1], 2)]
                                if evt.crossing_point is not None
                                else None
                            ),
                        }
                    )
                    + "\n"
                )

    assert detector is not None and counter is not None
    summary = {
        "source": mask_source_credentials(cfg.source.source),
        "source_resolution": src.source_resolution,
        "processed_size": src.processed_size,
        "declared_fps": round(src.declared_fps, 4),
        "frames_emitted": src.metrics.frames_emitted,
        "corrupted_frames": src.metrics.corrupted_frames,
        "source_pts_frames": source_pts_frames,
        "fallback_fps_frames": fallback_fps_frames,
        "clahe_frames": normalizer.metrics.clahe_frames,
        "lighting_jumps": normalizer.metrics.lighting_jumps,
        "raw_detections": detector.metrics.raw_detections,
        "tracks_emitted": detector.metrics.tracks_emitted,
        "untracked_detections": detector.metrics.untracked_detections,
        "filtered_out_area": detector.metrics.filtered_out_area,
        "filtered_out_roi": detector.metrics.filtered_out_roi,
        "detector_avg_latency_ms": round(detector.metrics.avg_latency_ms, 2),
        "detector_p95_latency_ms": round(detector.metrics.p95_latency_ms, 2),
        "detector_avg_fps": round(detector.metrics.avg_fps, 2),
        "end_to_end_wall_sec": round(wall_sec, 2),
        "end_to_end_fps": round(src.metrics.frames_emitted / wall_sec, 2),
        "confirmed_count": counter.confirmed_count,
        "uncertain_count": counter.uncertain_count,
        "reverse_count": counter.reverse_count,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)

    cli_overrides: list[str] = []
    if args.source is not None:
        cli_overrides.extend(["--source", args.source])
    if args.weights is not None:
        cli_overrides.extend(["--weights", args.weights])
    if args.lighting_norm:
        cli_overrides.append("--lighting-norm")

    cfg = load_config(cli_overrides)
    out_video = None if args.no_video else args.out_video
    summary = run_verification(
        cfg=cfg,
        out_video=out_video,
        events_log=args.events_log,
        max_frames=max(0, args.max_frames),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
