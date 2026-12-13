"""Reusable Stage 1-4 verification script (ingestion, lighting, tracking, counting).

Exercises Stages 1-4 sequentially on an offline clip or stream without modifying
raw footage, streams count events incrementally to JSONL, optionally renders an
annotated preview MP4 and an x=50% space-time kymograph PNG, and optionally
matches emitted CONFIRMED events 1-to-1 against an independent ground-truth JSON.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time

import cv2
import numpy as np

from config import AppConfig, load_config, mask_source_credentials
from counter import LineCounter
from detector import BottleDetectorTracker
from models import CountEvent, CountStatus, DiscontinuityReason, TimestampQuality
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
    parser.add_argument(
        "--kymograph-out",
        type=str,
        default=None,
        help="Optional PNG path to save an independent vertical-slice kymograph at the counting line x.",
    )
    parser.add_argument(
        "--gt-json",
        type=str,
        default=None,
        help="Optional ground-truth JSON file for 1-to-1 event-level timestamp matching.",
    )
    parser.add_argument(
        "--gt-tolerance",
        type=float,
        default=1.25,
        help="Maximum forward confirmation delay (s) for 1-to-1 GT matching (covers dead-zone + deceleration delay).",
    )
    parser.add_argument("--no-video", action="store_true", help="Skip writing annotated output video.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional cap on processed frames (0 = all).")
    return parser


def _serialize_event(evt: CountEvent) -> str:
    return json.dumps(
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


def _draw_overlay(
    frame: np.ndarray,
    geometry,
    tracks,
    counter: LineCounter,
    inst_fps: float,
) -> None:
    """Draw ROI, counting line, shaded dead zone, active tracks, and Stage 4 totals."""
    nx, ny = geometry.line_normal
    dz = geometry.dead_zone_px
    p1_f, p2_f = geometry.line_start, geometry.line_end

    dz_poly = np.array(
        [
            [p1_f[0] - nx * dz, p1_f[1] - ny * dz],
            [p2_f[0] - nx * dz, p2_f[1] - ny * dz],
            [p2_f[0] + nx * dz, p2_f[1] + ny * dz],
            [p1_f[0] + nx * dz, p1_f[1] + ny * dz],
        ],
        dtype=np.int32,
    )
    overlay = frame.copy()
    cv2.fillPoly(overlay, [dz_poly], (0, 200, 255))
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0.0, dst=frame)

    poly = [(int(round(x)), int(round(y))) for x, y in geometry.belt_polygon]
    for idx in range(len(poly)):
        cv2.line(frame, poly[idx], poly[(idx + 1) % len(poly)], (0, 165, 255), 1)

    p1 = (int(round(p1_f[0])), int(round(p1_f[1])))
    p2 = (int(round(p2_f[0])), int(round(p2_f[1])))
    cv2.line(frame, p1, p2, (0, 0, 255), 2)

    counted_keys = counter.counted_track_keys
    for trk in tracks:
        is_counted = (trk.session_id, trk.track_id) in counted_keys
        color = (0, 230, 0) if is_counted else (255, 190, 0)
        tag = "CNT" if is_counted else "TRK"
        x1, y1, x2, y2 = (int(round(v)) for v in trk.bbox.as_tuple())
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{tag} ID:{trk.track_id} {trk.confidence:.2f}",
            (x1, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    hud = (
        f"Confirmed: {counter.confirmed_count} | "
        f"Uncertain: {counter.uncertain_count} | "
        f"Reverse: {counter.reverse_count} | "
        f"FPS: {inst_fps:.1f}"
    )
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(frame, hud, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)


def _save_kymograph(
    cols: list[np.ndarray],
    confirmed_events: list[CountEvent],
    fps: float,
    out_path: Path,
) -> None:
    if not cols:
        return
    kymo = np.hstack(cols)
    total_frames = kymo.shape[1]
    row_width = 720
    rows = []
    for start_f in range(0, total_frames, row_width):
        end_f = min(total_frames, start_f + row_width)
        strip = kymo[:, start_f:end_f, :].copy()
        if strip.shape[1] < row_width:
            pad = np.zeros((strip.shape[0], row_width - strip.shape[1], 3), dtype=np.uint8)
            strip = np.hstack([strip, pad])
        header = np.zeros((28, row_width, 3), dtype=np.uint8)
        for f in range(start_f, end_f, 60):
            x = f - start_f
            cv2.line(header, (x, 20), (x, 27), (180, 180, 180), 1)
            cv2.putText(header, f"{f}", (x + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
        for evt in confirmed_events:
            ef = int(round(evt.timestamp * fps))
            if start_f <= ef < end_f:
                cv2.circle(header, (ef - start_f, 24), 3, (0, 255, 0), -1)
        rows.append(np.vstack([header, strip]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows))


def match_events_to_ground_truth(
    events: list[dict],
    gt_timestamps: list[float],
    tolerance_sec: float,
    stop_intervals: list[tuple[float, float]] | None = None,
    min_offset_sec: float = -0.10,
) -> dict:
    """Order-preserving max-cardinality min-cost 1-to-1 matching between CONFIRMED events and GT.

    Valid matches satisfy `min_offset_sec <= (t_sys - t_gt) <= tolerance_sec`.
    Using order-preserving DP prevents greedy nearest-neighbor stealing between
    tightly spaced touching bottles whose inter-bottle gap is smaller than the
    dead-zone confirmation delay.
    """
    confirmed = sorted(
        (e for e in events if e.get("status") == CountStatus.CONFIRMED.value),
        key=lambda e: float(e["timestamp_sec"]),
    )
    gt_sorted = sorted(float(t) for t in gt_timestamps)
    n_g = len(gt_sorted)
    n_s = len(confirmed)

    # DP state: (matched_count, -total_abs_offset) to maximize matches, then minimize delay error.
    neg_inf = -10**9
    dp_cnt = [[0] * (n_s + 1) for _ in range(n_g + 1)]
    dp_neg_cost = [[0.0] * (n_s + 1) for _ in range(n_g + 1)]
    choice = [[0] * (n_s + 1) for _ in range(n_g + 1)]  # 1: skip gt, 2: skip sys, 3: match

    for i in range(1, n_g + 1):
        choice[i][0] = 1
    for j in range(1, n_s + 1):
        choice[0][j] = 2

    for i in range(1, n_g + 1):
        g_ts = gt_sorted[i - 1]
        for j in range(1, n_s + 1):
            s_ts = float(confirmed[j - 1]["timestamp_sec"])
            # Option 1: skip GT i-1
            best_c = dp_cnt[i - 1][j]
            best_nc = dp_neg_cost[i - 1][j]
            best_act = 1

            # Option 2: skip Sys j-1
            if (dp_cnt[i][j - 1], dp_neg_cost[i][j - 1]) > (best_c, best_nc):
                best_c = dp_cnt[i][j - 1]
                best_nc = dp_neg_cost[i][j - 1]
                best_act = 2

            # Option 3: match (i-1, j-1) if within causal tolerance window
            diff = s_ts - g_ts
            if min_offset_sec <= diff <= tolerance_sec:
                cand_c = dp_cnt[i - 1][j - 1] + 1
                cand_nc = dp_neg_cost[i - 1][j - 1] - abs(diff)
                if cand_c > best_c or (cand_c == best_c and cand_nc > best_nc):
                    best_c = cand_c
                    best_nc = cand_nc
                    best_act = 3

            dp_cnt[i][j] = best_c
            dp_neg_cost[i][j] = best_nc
            choice[i][j] = best_act

    signed_offsets: list[float] = []
    i, j = n_g, n_s
    while i > 0 or j > 0:
        act = choice[i][j]
        if act == 3:
            signed_offsets.append(float(confirmed[j - 1]["timestamp_sec"]) - gt_sorted[i - 1])
            i -= 1
            j -= 1
        elif act == 1:
            i -= 1
        elif act == 2:
            j -= 1
        else:
            break
    signed_offsets.reverse()

    tp = len(signed_offsets)
    fn = n_g - tp
    fp = n_s - tp
    precision = tp / n_s if n_s else (1.0 if not n_g else 0.0)
    recall = tp / n_g if n_g else 1.0

    stop_false = 0
    if stop_intervals:
        for evt in confirmed:
            ts = float(evt["timestamp_sec"])
            if any(s0 <= ts <= s1 for s0, s1 in stop_intervals):
                stop_false += 1

    return {
        "gt_count": n_g,
        "system_confirmed_count": n_s,
        "min_offset_sec": min_offset_sec,
        "tolerance_sec": tolerance_sec,
        "matched_tp": tp,
        "missed_fn": fn,
        "duplicate_or_fp": fp,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mean_signed_delay_sec": round(float(np.mean(signed_offsets)), 4) if signed_offsets else None,
        "max_abs_offset_sec": round(float(np.max(np.abs(signed_offsets))), 4) if signed_offsets else None,
        "false_counts_during_stop": stop_false,
    }


def run_verification(
    cfg: AppConfig,
    out_video: str | None,
    events_log: str | None,
    max_frames: int = 0,
    kymograph_out: str | None = None,
    gt_json: str | None = None,
    gt_tolerance: float = 0.75,
    source_obj: FrameSource | None = None,
    detector_obj=None,
) -> dict:
    """Run Stages 1-4 sequentially with incremental JSONL event logging."""
    src = source_obj if source_obj is not None else FrameSource(cfg.source)
    normalizer = LightingNormalizer(cfg.preprocess)
    detector: BottleDetectorTracker | None = None
    counter: LineCounter | None = None
    geometry = None
    writer: cv2.VideoWriter | None = None
    log_fh = None

    kymo_cols: list[np.ndarray] = []
    source_pts_frames = 0
    fallback_fps_frames = 0
    wall_t0 = time.perf_counter()

    try:
        if events_log is not None:
            log_path = Path(events_log)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = log_path.open("w", encoding="utf-8")

        src.open()
        while True:
            t_frame_start = time.perf_counter()
            packet = src.read()
            if packet is None:
                break

            if packet.timestamp_quality == TimestampQuality.SOURCE_PTS:
                source_pts_frames += 1
            elif packet.timestamp_quality == TimestampQuality.CONSTANT_FPS_FALLBACK:
                fallback_fps_frames += 1

            proc_h, proc_w = packet.frame.shape[:2]
            is_non_start_disc = (
                packet.discontinuity
                and packet.discontinuity_reason != DiscontinuityReason.STREAM_START
            )
            geometry_rebuilt = False

            if geometry is None or packet.discontinuity_reason == DiscontinuityReason.RESOLUTION_CHANGE:
                geometry = cfg.to_processed_geometry(proc_w, proc_h)
                if detector is None:
                    detector = (
                        detector_obj
                        if detector_obj is not None
                        else BottleDetectorTracker(
                            config=cfg.detector,
                            geometry=geometry,
                            max_cpu_threads=cfg.runtime.max_cpu_threads,
                        )
                    )
                else:
                    detector.update_geometry(geometry)
                if counter is None:
                    counter = LineCounter(cfg.counter, geometry)
                else:
                    counter.update_geometry(geometry)
                    geometry_rebuilt = True

            if is_non_start_disc:
                normalizer.reset()

            norm_packet = normalizer.process(packet)
            assert detector is not None and counter is not None and geometry is not None
            tracks = detector.update(norm_packet)

            # Pass true source_index and forward discontinuity consistently without
            # duplicating a reset right after update_geometry().
            events = counter.update(
                tracks,
                timestamp=norm_packet.timestamp,
                frame_index=norm_packet.source_index,
                discontinuity=(is_non_start_disc and not geometry_rebuilt),
            )

            if log_fh is not None and events:
                for evt in events:
                    log_fh.write(_serialize_event(evt) + "\n")
                log_fh.flush()

            if kymograph_out is not None:
                lx = int(round(geometry.line_start[0]))
                y0 = max(0, int(round(min(pt[1] for pt in geometry.belt_polygon))))
                y1 = min(proc_h, int(round(max(pt[1] for pt in geometry.belt_polygon))))
                lx = max(0, min(proc_w - 1, lx))
                kymo_cols.append(packet.frame[y0:y1, lx : lx + 1, :].copy())

            if out_video is not None:
                if writer is None:
                    out_path = Path(out_video)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_path), fourcc, src.declared_fps, (proc_w, proc_h))
                vis = norm_packet.frame.copy()
                inst_fps = 1.0 / max(1e-6, time.perf_counter() - t_frame_start)
                _draw_overlay(vis, geometry, tracks, counter, inst_fps)
                writer.write(vis)

            if max_frames > 0 and detector.metrics.frames_processed >= max_frames:
                break
    finally:
        if log_fh is not None:
            log_fh.flush()
            log_fh.close()
        if writer is not None:
            writer.release()
        src.close()

    wall_sec = max(1e-9, time.perf_counter() - wall_t0)
    assert detector is not None and counter is not None

    if kymograph_out is not None:
        _save_kymograph(kymo_cols, counter.confirmed_events, src.declared_fps, Path(kymograph_out))

    gt_eval = None
    if gt_json is not None and events_log is not None:
        gt_data = json.loads(Path(gt_json).read_text(encoding="utf-8"))
        logged_events = [
            json.loads(line)
            for line in Path(events_log).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        gt_ts = [float(item["crossing_timestamp_sec"]) for item in gt_data["crossings"]]
        stop_iv = [tuple(iv) for iv in gt_data.get("stop_intervals_sec", [])]
        gt_eval = match_events_to_ground_truth(logged_events, gt_ts, gt_tolerance, stop_iv)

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
        "ground_truth_eval": gt_eval,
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
        kymograph_out=args.kymograph_out,
        gt_json=args.gt_json,
        gt_tolerance=args.gt_tolerance,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
