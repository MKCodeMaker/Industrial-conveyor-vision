"""Reusable Stage 6 verification script (counting + uncalibrated px/s bottle speed).

Processes a clip sequentially through Stages 1-6 without prematurely
implementing Stage 8 `main.py` / `overlay.py`. Uses `BeltCalibration.uncalibrated`
(`px/s`) when no valid calibration file is provided so physical cm/s are never
fabricated on synthetic footage.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibration import BeltCalibration
from config import AppConfig, load_config, mask_source_credentials
from counter import LineCounter
from detector import BottleDetectorTracker
from models import DiscontinuityReason, SpeedEstimate, SpeedStatus
from preprocess import LightingNormalizer
from speed import BottleSpeedEstimator
from verify_stages_1_4 import match_events_to_ground_truth
from video_io import FrameSource


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify Stage 6 individual bottle speed estimation.")
    parser.add_argument("--source", type=str, default=None, help="Override video source path.")
    parser.add_argument("--calib", type=str, default=None, help="Optional calibration.json path.")
    parser.add_argument(
        "--out-video",
        type=str,
        default="output/stage6_bottle_speed_preview.mp4",
        help="Annotated preview MP4 output path.",
    )
    parser.add_argument(
        "--events-log",
        type=str,
        default="output/stage6_bottle_speed_events.jsonl",
        help="Incremental JSONL log of per-frame speed summaries & crossing events.",
    )
    parser.add_argument(
        "--plot-out",
        type=str,
        default="output/stage6_velocity_summary.png",
        help="Summary plot PNG for representative bottle tracks.",
    )
    parser.add_argument("--gt-json", type=str, default="stage4_kymograph_gt.json", help="Optional counting GT JSON.")
    parser.add_argument("--no-video", action="store_true", help="Disable MP4 video writing.")
    return parser


def _draw_stage6_overlay(
    frame: np.ndarray,
    geometry,
    tracks,
    counter: LineCounter,
    speeds: dict[int, SpeedEstimate],
    inst_fps: float,
) -> None:
    p1 = (int(round(geometry.line_start[0])), int(round(geometry.line_start[1])))
    p2 = (int(round(geometry.line_end[0])), int(round(geometry.line_end[1])))
    cv2.line(frame, p1, p2, (0, 0, 255), 2)

    counted_keys = counter.counted_track_keys
    for trk in tracks:
        est = speeds.get(trk.track_id)
        is_counted = (trk.session_id, trk.track_id) in counted_keys
        if est is not None and est.status == SpeedStatus.STATIONARY:
            color = (0, 165, 255)  # Orange when reliably stationary
        elif est is not None and est.status == SpeedStatus.VALID:
            color = (0, 230, 0) if is_counted else (255, 200, 0)
        else:
            color = (180, 180, 180)  # Gray for UNKNOWN/STALE

        x1, y1, x2, y2 = (int(round(v)) for v in trk.bbox.as_tuple())
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if est is None or est.value is None:
            spd_str = f"{est.status.value.upper() if est else 'UNK'}"
        elif est.status == SpeedStatus.STATIONARY:
            spd_str = f"0.0 {est.units.value} [STOP]"
        else:
            spd_str = f"{est.value:.1f} {est.units.value}"

        label = f"ID:{trk.track_id} {spd_str}"
        cv2.putText(
            frame,
            label,
            (x1, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )

    hud = f"Count: {counter.confirmed_count} | Uncert: {counter.uncertain_count} | FPS: {inst_fps:.1f}"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(frame, hud, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)


def _save_representative_plot(
    track_series: dict[int, list[tuple[float, float | None, str]]],
    stop_window: tuple[float, float],
    plot_path: Path,
    units_label: str,
) -> list[int]:
    # Pick 3 informative tracks: one early normal track, one spanning the stop/restart window, one late track.
    early_ids = [tid for tid, pts in track_series.items() if pts[0][0] < 15.0 and len(pts) >= 40]
    stop_ids = [
        tid
        for tid, pts in track_series.items()
        if any(stop_window[0] <= t <= stop_window[1] for t, _, _ in pts)
        and any(st == "stationary" for _, _, st in pts)
    ]
    late_ids = [tid for tid, pts in track_series.items() if pts[0][0] > 60.0 and len(pts) >= 40]

    chosen: list[int] = []
    if early_ids:
        chosen.append(early_ids[0])
    if stop_ids:
        # Pick the track with longest coverage across the stop window.
        stop_ids.sort(key=lambda tid: len(track_series[tid]), reverse=True)
        chosen.append(stop_ids[0])
    if late_ids:
        chosen.append(late_ids[0])

    if not chosen:
        return []

    fig, axes = plt.subplots(len(chosen), 1, figsize=(9, 3.0 * len(chosen)), sharex=False)
    if len(chosen) == 1:
        axes = [axes]

    for ax, tid in zip(axes, chosen):
        pts = track_series[tid]
        ts_valid = [t for t, v, _ in pts if v is not None]
        vs_valid = [v for _, v, _ in pts if v is not None]
        ts_unk = [t for t, v, _ in pts if v is None]
        ax.plot(ts_valid, vs_valid, color="#1f77b4", linewidth=1.6, label=f"Track {tid} speed ({units_label})")
        if ts_unk:
            ax.scatter(ts_unk, [0.0] * len(ts_unk), color="#999999", s=10, label="UNKNOWN/warmup")
        if any(stop_window[0] <= t <= stop_window[1] for t, _, _ in pts):
            ax.axvspan(stop_window[0], stop_window[1], color="#ffcccc", alpha=0.5, label="Belt stopped (MAD)")
        ax.set_ylabel(units_label)
        ax.set_title(f"Bottle Track ID {tid}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Source timestamp (s)")
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(plot_path), dpi=130)
    plt.close(fig)
    return chosen


def run_stage6_verification(
    cfg: AppConfig,
    calib_path: str | None,
    out_video: str | None,
    events_log: str | None,
    plot_out: str | None,
    gt_json: str | None,
) -> dict:
    src = FrameSource(cfg.source)
    normalizer = LightingNormalizer(cfg.preprocess)
    detector: BottleDetectorTracker | None = None
    counter: LineCounter | None = None
    speed_est: BottleSpeedEstimator | None = None
    calib: BeltCalibration | None = None
    geometry = None
    writer: cv2.VideoWriter | None = None
    log_fh = None

    valid_speeds: list[float] = []
    status_counts: dict[str, int] = defaultdict(int)
    track_series: dict[int, list[tuple[float, float | None, str]]] = defaultdict(list)
    count_events_for_gt: list[dict] = []
    e2e_latencies_ms: list[float] = []
    stop_window = (39.58, 50.38)

    # Track stop/restart timing across tracks present during [39.58, 50.38].
    first_stationary_ts: dict[int, float] = {}
    first_restart_valid_ts: dict[int, float] = {}

    wall_t0 = time.perf_counter()
    try:
        if events_log is not None:
            log_path = Path(events_log)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = log_path.open("w", encoding="utf-8")

        src.open()
        while True:
            t_f0 = time.perf_counter()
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
                if calib_path is not None:
                    calib = BeltCalibration.load(
                        calib_path,
                        expected_processed_size=(proc_w, proc_h),
                        expected_source_identity=cfg.source.source,
                        frame=packet.frame,
                    )
                else:
                    calib = BeltCalibration.uncalibrated(
                        processed_size=(proc_w, proc_h),
                        source_identity=cfg.source.source,
                        forward_direction=cfg.geometry.forward_direction,
                    )

                if detector is None:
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

                if speed_est is None:
                    speed_est = BottleSpeedEstimator(cfg.speed, calibration=calib)
                else:
                    speed_est.set_calibration(calib)

            if is_non_start_disc:
                normalizer.reset()

            norm_pkt = normalizer.process(packet)
            assert detector is not None and counter is not None and speed_est is not None and calib is not None
            tracks = detector.update(norm_pkt)
            c_events = counter.update(
                tracks,
                timestamp=norm_pkt.timestamp,
                frame_index=norm_pkt.source_index,
                discontinuity=(is_non_start_disc and not geometry_rebuilt),
            )
            speeds = speed_est.update(
                tracks,
                timestamp=norm_pkt.timestamp,
                discontinuity=(is_non_start_disc and not geometry_rebuilt),
            )
            t_f1 = time.perf_counter()
            e2e_latencies_ms.append((t_f1 - t_f0) * 1000.0)

            for evt in c_events:
                rec = {
                    "record_type": "count_event",
                    "event_id": evt.event_id,
                    "track_id": evt.track_id,
                    "timestamp_sec": round(evt.timestamp, 4),
                    "status": evt.status.value,
                    "reason": evt.reason,
                }
                count_events_for_gt.append(rec)
                if log_fh is not None:
                    log_fh.write(json.dumps(rec) + "\n")

            frame_records = []
            for trk in tracks:
                est = speeds[trk.track_id]
                status_counts[est.status.value] += 1
                track_series[trk.track_id].append((norm_pkt.timestamp, est.value, est.status.value))
                if est.status in (SpeedStatus.VALID, SpeedStatus.STATIONARY) and est.value is not None:
                    valid_speeds.append(est.value)
                if stop_window[0] <= norm_pkt.timestamp <= stop_window[1] and est.status == SpeedStatus.STATIONARY:
                    first_stationary_ts.setdefault(trk.track_id, norm_pkt.timestamp)
                if (
                    norm_pkt.timestamp > stop_window[1]
                    and trk.track_id in first_stationary_ts
                    and est.status == SpeedStatus.VALID
                ):
                    first_restart_valid_ts.setdefault(trk.track_id, norm_pkt.timestamp)
                frame_records.append(
                    {
                        "track_id": trk.track_id,
                        "speed": round(est.value, 3) if est.value is not None else None,
                        "units": est.units.value,
                        "status": est.status.value,
                        "conf": round(est.confidence, 3),
                        "samples": est.sample_count,
                    }
                )

            if log_fh is not None and (frame_records or c_events):
                if frame_records:
                    log_fh.write(
                        json.dumps(
                            {
                                "record_type": "frame_speeds",
                                "frame_index": norm_pkt.source_index,
                                "timestamp_sec": round(norm_pkt.timestamp, 4),
                                "tracks": frame_records,
                            }
                        )
                        + "\n"
                    )
                log_fh.flush()

            if out_video is not None:
                if writer is None:
                    out_p = Path(out_video)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(
                        str(out_p), cv2.VideoWriter_fourcc(*"mp4v"), src.declared_fps, (proc_w, proc_h)
                    )
                vis = norm_pkt.frame.copy()
                inst_fps = 1000.0 / max(1e-3, (t_f1 - t_f0) * 1000.0)
                _draw_stage6_overlay(vis, geometry, tracks, counter, speeds, inst_fps)
                writer.write(vis)
    finally:
        if log_fh is not None:
            log_fh.flush()
            log_fh.close()
        if writer is not None:
            writer.release()
        src.close()

    wall_sec = max(1e-9, time.perf_counter() - wall_t0)
    assert detector is not None and counter is not None and calib is not None

    plotted_ids: list[int] = []
    if plot_out is not None:
        plotted_ids = _save_representative_plot(track_series, stop_window, Path(plot_out), calib.speed_units.value)

    gt_eval = None
    if gt_json is not None and Path(gt_json).exists():
        gt_data = json.loads(Path(gt_json).read_text(encoding="utf-8"))
        gt_ts = [float(item["crossing_timestamp_sec"]) for item in gt_data["crossings"]]
        stop_iv = [tuple(iv) for iv in gt_data.get("stop_intervals_sec", [])]
        gt_eval = match_events_to_ground_truth(count_events_for_gt, gt_ts, 1.25, stop_iv)

    total_obs = sum(status_counts.values())
    valid_obs = status_counts["valid"] + status_counts["stationary"]
    moving_only = [v for v in valid_speeds if abs(v) > 1e-6]
    arr_lat = np.array(e2e_latencies_ms, dtype=np.float64)

    stop_delays = [ts - stop_window[0] for ts in first_stationary_ts.values()]
    restart_delays = [ts - stop_window[1] for ts in first_restart_valid_ts.values()]

    return {
        "source": mask_source_credentials(cfg.source.source),
        "calibration_mode": calib.mode.value,
        "speed_units": calib.speed_units.value,
        "frames_processed": detector.metrics.frames_processed,
        "confirmed_count": counter.confirmed_count,
        "uncertain_count": counter.uncertain_count,
        "reverse_count": counter.reverse_count,
        "ground_truth_eval": gt_eval,
        "speed_mae_rmse_against_physical_ref": "N/A (no independent physical/reference speed GT for conveyor.mp4)",
        "total_track_observations": total_obs,
        "status_breakdown": dict(status_counts),
        "valid_or_stationary_coverage": round(valid_obs / total_obs, 4) if total_obs else 0.0,
        "moving_speed_stats_px_s": (
            {
                "min": round(float(np.min(moving_only)), 2),
                "p10": round(float(np.percentile(moving_only, 10)), 2),
                "median": round(float(np.median(moving_only)), 2),
                "mean": round(float(np.mean(moving_only)), 2),
                "p90": round(float(np.percentile(moving_only, 90)), 2),
                "max": round(float(np.max(moving_only)), 2),
            }
            if moving_only
            else None
        ),
        "tracks_confirmed_stationary_during_stop": len(first_stationary_ts),
        "stop_detection_delays_sec": [round(d, 3) for d in sorted(stop_delays)],
        "restart_detection_delays_sec": [round(d, 3) for d in sorted(restart_delays)],
        "plotted_representative_track_ids": plotted_ids,
        "detector_avg_latency_ms": round(detector.metrics.avg_latency_ms, 2),
        "detector_p95_latency_ms": round(detector.metrics.p95_latency_ms, 2),
        "e2e_avg_latency_ms": round(float(np.mean(arr_lat)), 2),
        "e2e_p95_latency_ms": round(float(np.percentile(arr_lat, 95)), 2),
        "e2e_fps": round(detector.metrics.frames_processed / wall_sec, 2),
    }


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cli: list[str] = []
    if args.source is not None:
        cli.extend(["--source", args.source])
    cfg = load_config(cli)
    out_video = None if args.no_video else args.out_video
    summary = run_stage6_verification(
        cfg=cfg,
        calib_path=args.calib,
        out_video=out_video,
        events_log=args.events_log,
        plot_out=args.plot_out,
        gt_json=args.gt_json,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
