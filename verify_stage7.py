"""Reusable Stage 7 verification script (counting + bottle speed + independent belt speed).

Processes a clip sequentially through Stages 1-7, writes incremental JSONL
events/measurements, generates annotated preview video + ROI diagnostic +
belt-vs-bottle velocity summary plot, and reports synthetic MAE/RMSE alongside
honest real-clip metrics.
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

from belt_speed import BeltSpeedEstimator
from calibration import BeltCalibration
from config import AppConfig, BeltSpeedConfig, SpeedConfig, load_config, mask_source_credentials
from counter import LineCounter
from detector import BottleDetectorTracker
from models import (
    BeltSpeedEstimate,
    BeltState,
    BoundingBox,
    DiscontinuityReason,
    FramePacket,
    ProcessedGeometry,
    SpeedEstimate,
    SpeedStatus,
    SpeedUnits,
    TimestampQuality,
    Track,
    TrackStatus,
)
from preprocess import LightingNormalizer
from speed import BottleSpeedEstimator
from verify_stages_1_4 import match_events_to_ground_truth
from video_io import FrameSource


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify Stage 7 independent belt speed estimation.")
    parser.add_argument("--source", type=str, default=None, help="Override video source path.")
    parser.add_argument("--calib", type=str, default=None, help="Optional calibration.json path.")
    parser.add_argument(
        "--out-video",
        type=str,
        default="output/stage7_belt_speed_preview.mp4",
        help="Annotated Stage 7 preview MP4 output path.",
    )
    parser.add_argument(
        "--events-log",
        type=str,
        default="output/stage7_belt_speed_events.jsonl",
        help="Incremental JSONL log of count events and per-frame belt/bottle speed estimates.",
    )
    parser.add_argument(
        "--plot-out",
        type=str,
        default="output/stage7_velocity_summary.png",
        help="Summary plot PNG comparing independent belt speed vs. representative bottles.",
    )
    parser.add_argument(
        "--roi-preview",
        type=str,
        default="output/stage7_belt_roi_preview.png",
        help="Annotated zoomed ROI verification PNG path.",
    )
    parser.add_argument("--gt-json", type=str, default="stage4_kymograph_gt.json", help="Optional counting GT JSON.")
    parser.add_argument("--no-video", action="store_true", help="Disable MP4 video writing.")
    return parser


def _save_roi_preview(frame: np.ndarray, geometry: ProcessedGeometry, out_path: Path) -> None:
    crop = frame[218:272, 0:640].copy()
    zoom = cv2.resize(crop, (640, 216), interpolation=cv2.INTER_NEAREST)  # 4x vertical zoom
    y_min = int(round(min(p[1] for p in geometry.belt_surface_roi)))
    y_max = int(round(max(p[1] for p in geometry.belt_surface_roi)))
    x_min = int(round(min(p[0] for p in geometry.belt_surface_roi)))
    x_max = int(round(max(p[0] for p in geometry.belt_surface_roi)))

    # Draw refined moving belt ROI (cyan) and excluded stationary rail boundary (red).
    cv2.rectangle(zoom, (x_min, (y_min - 218) * 4), (x_max, (y_max - 218) * 4), (255, 220, 0), 2)
    rail_y = (247 - 218) * 4
    cv2.line(zoom, (0, rail_y), (639, rail_y), (0, 0, 255), 1)
    cv2.putText(
        zoom,
        f"Refined Belt Surface ROI: x=[{x_min},{x_max}], y=[{y_min},{y_max}] (Cyan) | Stationary Rail y>=247 (Red)",
        (8, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), zoom)


def _draw_stage7_overlay(
    frame: np.ndarray,
    geometry: ProcessedGeometry,
    tracks: list[Track],
    counter: LineCounter,
    speeds: dict[int, SpeedEstimate],
    belt_est: BeltSpeedEstimate,
    flow_vectors: list[tuple[tuple[float, float], tuple[float, float]]],
    inst_fps: float,
) -> None:
    # Draw counting line & belt surface ROI.
    p1 = (int(round(geometry.line_start[0])), int(round(geometry.line_start[1])))
    p2 = (int(round(geometry.line_end[0])), int(round(geometry.line_end[1])))
    cv2.line(frame, p1, p2, (0, 0, 255), 2)

    roi_poly = np.array(geometry.belt_surface_roi, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [roi_poly], True, (255, 220, 0), 1)

    # Draw accepted optical-flow feature points and scaled displacement vectors.
    for (x0, y0), (x1, y1) in flow_vectors:
        pt0 = (int(round(x0)), int(round(y0)))
        pt1 = (int(round(x0 + (x1 - x0) * 4.0)), int(round(y0 + (y1 - y0) * 4.0)))
        cv2.circle(frame, pt0, 2, (0, 255, 255), -1)
        cv2.arrowedLine(frame, pt0, pt1, (0, 255, 0), 1, tipLength=0.35)

    counted_keys = counter.counted_track_keys
    for trk in tracks:
        est = speeds.get(trk.track_id)
        is_counted = (trk.session_id, trk.track_id) in counted_keys
        if est is not None and est.status == SpeedStatus.STATIONARY:
            color = (0, 165, 255)
        elif est is not None and est.status == SpeedStatus.VALID:
            color = (0, 230, 0) if is_counted else (255, 200, 0)
        else:
            color = (180, 180, 180)

        x1, y1, x2, y2 = (int(round(v)) for v in trk.bbox.as_tuple())
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if est is None or est.value is None:
            spd_txt = est.status.value.upper() if est else "UNKNOWN"
        else:
            spd_txt = f"{est.value:.1f}{est.units.value}"
            if est.relative_to_belt is not None:
                spd_txt += f" (rel {est.relative_to_belt:+.1f})"
        cv2.putText(
            frame,
            f"ID:{trk.track_id} {spd_txt}",
            (x1, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            color,
            1,
            cv2.LINE_AA,
        )

    belt_str = (
        f"Belt: UNKNOWN ({belt_est.reason})"
        if belt_est.value is None or belt_est.state == BeltState.UNKNOWN
        else f"Belt: {belt_est.value:.1f} {belt_est.units.value} [{belt_est.state.value.upper()}] "
        f"({belt_est.method}, n={belt_est.inlier_count}, c={belt_est.confidence:.2f})"
    )
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 46), (20, 20, 20), -1)
    cv2.putText(
        frame,
        f"Count: {counter.confirmed_count} | Uncert: {counter.uncertain_count} | FPS: {inst_fps:.1f}",
        (10, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        belt_str[:88],
        (10, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (0, 255, 255) if belt_est.state != BeltState.UNKNOWN else (160, 160, 255),
        1,
        cv2.LINE_AA,
    )


def _save_stage7_plot(
    belt_series: list[tuple[float, float | None, str, str]],
    bottle_median_series: list[tuple[float, float]],
    stop_window: tuple[float, float],
    plot_path: Path,
    units_label: str,
) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)

    ts_b = [t for t, v, _, _ in belt_series if v is not None]
    vs_b = [v for _, v, _, _ in belt_series if v is not None]
    ts_unk = [t for t, v, _, _ in belt_series if v is None]
    ts_med = [t for t, _ in bottle_median_series]
    vs_med = [v for _, v in bottle_median_series]

    ax1.axvspan(stop_window[0], stop_window[1], color="#ffcccc", alpha=0.5, label="Reference belt stop (MAD)")
    if ts_b:
        ax1.plot(ts_b, vs_b, color="#007acc", linewidth=1.3, label=f"Independent Belt Speed ({units_label})")
    if ts_med:
        ax1.plot(ts_med, vs_med, color="#2ca02c", linewidth=1.1, alpha=0.75, label=f"Median Active Bottle Speed ({units_label})")
    if ts_unk:
        ax1.scatter(ts_unk, [-4.0] * len(ts_unk), color="#d62728", s=6, alpha=0.7, label="Belt UNKNOWN")
    ax1.set_ylabel(units_label)
    ax1.set_title("Stage 7 Independent Belt Speed vs. Bottle Speed (data/conveyor.mp4)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8)

    state_map = {"unknown": 0, "stopped": 1, "slow": 2, "moving": 3}
    all_t = [t for t, _, _, _ in belt_series]
    all_st = [state_map.get(st, 0) for _, _, st, _ in belt_series]
    ax2.axvspan(stop_window[0], stop_window[1], color="#ffcccc", alpha=0.5)
    ax2.step(all_t, all_st, where="post", color="#444444", linewidth=1.2)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_yticklabels(["UNKNOWN", "STOPPED", "SLOW", "MOVING"])
    ax2.set_xlabel("Source timestamp (s)")
    ax2.set_title("Independent Belt Motion State Timeline")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(plot_path), dpi=130)
    plt.close(fig)


def run_synthetic_known_belt_benchmark() -> dict:
    """Quantitative MAE/RMSE benchmark on deterministic synthetic textured belt + moving bottle."""
    geom = ProcessedGeometry(
        width=640,
        height=360,
        belt_polygon=((30.0, 80.0), (610.0, 80.0), (610.0, 290.0), (30.0, 290.0)),
        belt_surface_roi=((60.0, 200.0), (580.0, 200.0), (580.0, 280.0), (60.0, 280.0)),
        line_start=(320.0, 80.0),
        line_end=(320.0, 280.0),
        forward_direction=(1.0, 0.0),
        dead_zone_px=15.0,
        min_box_area_px=90.0,
    )
    rng = np.random.default_rng(2026)
    tile = rng.integers(55, 165, size=(80, 1280), dtype=np.uint8)
    for x in range(12, 1280, 24):
        cv2.line(tile, (x, 4), (x + 10, 76), 225, 2)
        cv2.circle(tile, (x + 6, 40), 3, 30, -1)

    belt_est = BeltSpeedEstimator(BeltSpeedConfig(ema_alpha=0.6), geom)
    bottle_est = BottleSpeedEstimator(SpeedConfig(units=SpeedUnits.PX_PER_S, ema_alpha=0.6), belt_direction=(1.0, 0.0))

    true_belt_speed = 70.0
    true_bottle_speed = 110.0
    belt_errs: list[float] = []
    rel_errs: list[float] = []

    for i in range(25):
        t = i * 0.04
        bottle_cx = 100.0 + true_bottle_speed * t
        box = BoundingBox(bottle_cx - 22.0, 130.0, bottle_cx + 22.0, 250.0)
        trk = Track(1, box, 0.92, 39, "bottle", TrackStatus.OBSERVED)

        frame = np.full((360, 640), 50, dtype=np.uint8)
        xs = (np.arange(640, dtype=np.float32) - (true_belt_speed * t)) % 1280.0
        map_x = np.tile(xs, (80, 1))
        map_y = np.tile(np.arange(80, dtype=np.float32)[:, None], (1, 640))
        frame[200:280, :] = cv2.remap(tile, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        cv2.rectangle(frame, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), 235, -1)

        pkt = FramePacket(
            frame=cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR),
            raw_gray=frame,
            timestamp=t,
            source_index=i,
            timestamp_quality=TimestampQuality.SOURCE_PTS,
        )
        b_res = belt_est.update(pkt, tracks=[trk])
        p_res = bottle_est.update([trk], timestamp=t, belt_estimate=b_res)

        if i >= 5 and b_res.value is not None:
            belt_errs.append(b_res.value - true_belt_speed)
            if p_res[1].relative_to_belt is not None:
                rel_errs.append(p_res[1].relative_to_belt - (true_bottle_speed - true_belt_speed))

    return {
        "true_belt_speed_px_s": true_belt_speed,
        "true_bottle_speed_px_s": true_bottle_speed,
        "belt_mae_px_s": round(float(np.mean(np.abs(belt_errs))), 4),
        "belt_rmse_px_s": round(float(np.sqrt(np.mean(np.square(belt_errs)))), 4),
        "relative_mae_px_s": round(float(np.mean(np.abs(rel_errs))), 4),
        "relative_rmse_px_s": round(float(np.sqrt(np.mean(np.square(rel_errs)))), 4),
        "samples": len(belt_errs),
    }


def run_stage7_verification(
    cfg: AppConfig,
    calib_path: str | None,
    out_video: str | None,
    events_log: str | None,
    plot_out: str | None,
    roi_preview: str | None,
    gt_json: str | None,
) -> dict:
    src = FrameSource(cfg.source)
    normalizer = LightingNormalizer(cfg.preprocess)
    detector: BottleDetectorTracker | None = None
    counter: LineCounter | None = None
    bottle_speed: BottleSpeedEstimator | None = None
    belt_speed: BeltSpeedEstimator | None = None
    calib: BeltCalibration | None = None
    geometry = None
    writer: cv2.VideoWriter | None = None
    log_fh = None

    belt_series: list[tuple[float, float | None, str, str]] = []
    bottle_median_series: list[tuple[float, float]] = []
    state_counts: dict[str, int] = defaultdict(int)
    valid_belt_speeds: list[float] = []
    count_events_for_gt: list[dict] = []
    e2e_latencies_ms: list[float] = []
    stop_window = (39.58, 50.38)
    first_belt_stop_ts: float | None = None
    first_belt_restart_ts: float | None = None
    relative_valid_count = 0
    total_bottle_obs = 0

    wall_t0 = time.perf_counter()
    try:
        if events_log is not None:
            lp = Path(events_log)
            lp.parent.mkdir(parents=True, exist_ok=True)
            log_fh = lp.open("w", encoding="utf-8")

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

                if belt_speed is None:
                    belt_speed = BeltSpeedEstimator(cfg.belt_speed, geometry, calibration=calib)
                    if roi_preview is not None:
                        _save_roi_preview(packet.frame, geometry, Path(roi_preview))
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
            c_events = counter.update(
                tracks,
                timestamp=norm_pkt.timestamp,
                frame_index=norm_pkt.source_index,
                discontinuity=(is_non_start_disc and not geometry_rebuilt),
            )
            belt_est = belt_speed.update(norm_pkt, tracks=tracks)
            b_speeds = bottle_speed.update(
                tracks,
                timestamp=norm_pkt.timestamp,
                belt_estimate=belt_est,
                discontinuity=(is_non_start_disc and not geometry_rebuilt),
                belt_axis=belt_est.axis,
                belt_calibration_id=belt_est.calibration_id,
            )
            t_f1 = time.perf_counter()
            e2e_latencies_ms.append((t_f1 - t_f0) * 1000.0)

            state_counts[belt_est.state.value] += 1
            belt_series.append((norm_pkt.timestamp, belt_est.value, belt_est.state.value, belt_est.method))
            if belt_est.state != BeltState.UNKNOWN and belt_est.value is not None:
                valid_belt_speeds.append(belt_est.value)

            if stop_window[0] <= norm_pkt.timestamp <= stop_window[1] and belt_est.state == BeltState.STOPPED:
                if first_belt_stop_ts is None:
                    first_belt_stop_ts = norm_pkt.timestamp
            if norm_pkt.timestamp > stop_window[1] and first_belt_stop_ts is not None:
                if belt_est.state in (BeltState.MOVING, BeltState.SLOW) and first_belt_restart_ts is None:
                    first_belt_restart_ts = norm_pkt.timestamp

            active_vals = []
            for trk in tracks:
                total_bottle_obs += 1
                se = b_speeds[trk.track_id]
                if se.value is not None and se.status in (SpeedStatus.VALID, SpeedStatus.STATIONARY):
                    active_vals.append(se.value)
                if se.relative_to_belt is not None:
                    relative_valid_count += 1
            if active_vals:
                bottle_median_series.append((norm_pkt.timestamp, float(np.median(active_vals))))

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

            if log_fh is not None:
                log_fh.write(
                    json.dumps(
                        {
                            "record_type": "frame_belt_speed",
                            "frame_index": norm_pkt.source_index,
                            "timestamp_sec": round(norm_pkt.timestamp, 4),
                            "belt_speed": round(belt_est.value, 3) if belt_est.value is not None else None,
                            "units": belt_est.units.value,
                            "belt_state": belt_est.state.value,
                            "method": belt_est.method,
                            "inliers": belt_est.inlier_count,
                            "confidence": round(belt_est.confidence, 3),
                            "reason": belt_est.reason,
                        }
                    )
                    + "\n"
                )
                if norm_pkt.source_index % 24 == 0 or c_events:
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
                _draw_stage7_overlay(
                    vis,
                    geometry,
                    tracks,
                    counter,
                    b_speeds,
                    belt_est,
                    belt_speed.last_flow_vectors,
                    inst_fps,
                )
                writer.write(vis)
    finally:
        if log_fh is not None:
            log_fh.flush()
            log_fh.close()
        if writer is not None:
            writer.release()
        src.close()

    wall_sec = max(1e-9, time.perf_counter() - wall_t0)
    assert detector is not None and counter is not None and belt_speed is not None and calib is not None

    if plot_out is not None:
        _save_stage7_plot(
            belt_series, bottle_median_series, stop_window, Path(plot_out), calib.speed_units.value
        )

    gt_eval = None
    if gt_json is not None and Path(gt_json).exists():
        gt_data = json.loads(Path(gt_json).read_text(encoding="utf-8"))
        gt_ts = [float(item["crossing_timestamp_sec"]) for item in gt_data["crossings"]]
        stop_iv = [tuple(iv) for iv in gt_data.get("stop_intervals_sec", [])]
        gt_eval = match_events_to_ground_truth(count_events_for_gt, gt_ts, 1.25, stop_iv)

    total_frames = detector.metrics.frames_processed
    valid_frames = total_frames - state_counts["unknown"]
    moving_only = [v for v in valid_belt_speeds if abs(v) > 1e-6]
    arr_lat = np.array(e2e_latencies_ms, dtype=np.float64)

    return {
        "synthetic_benchmark": run_synthetic_known_belt_benchmark(),
        "real_clip": {
            "source": mask_source_credentials(cfg.source.source),
            "calibration_mode": calib.mode.value,
            "speed_units": calib.speed_units.value,
            "belt_roi_px": geometry.belt_surface_roi,
            "frames_processed": total_frames,
            "confirmed_count": counter.confirmed_count,
            "uncertain_count": counter.uncertain_count,
            "ground_truth_eval": gt_eval,
            "belt_speed_mae_rmse": "N/A (no independent reference belt speed GT for conveyor.mp4)",
            "belt_state_breakdown": dict(state_counts),
            "valid_belt_speed_coverage": round(valid_frames / max(1, total_frames), 4),
            "unknown_belt_fraction": round(state_counts["unknown"] / max(1, total_frames), 4),
            "method_counts": belt_speed.method_counts,
            "moving_belt_speed_stats_px_s": (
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
            "stop_confirmation_delay_sec": (
                round(first_belt_stop_ts - stop_window[0], 3) if first_belt_stop_ts is not None else None
            ),
            "restart_recovery_delay_sec": (
                round(first_belt_restart_ts - stop_window[1], 3) if first_belt_restart_ts is not None else None
            ),
            "relative_speed_valid_obs": relative_valid_count,
            "total_bottle_obs": total_bottle_obs,
            "detector_avg_latency_ms": round(detector.metrics.avg_latency_ms, 2),
            "detector_p95_latency_ms": round(detector.metrics.p95_latency_ms, 2),
            "e2e_avg_latency_ms": round(float(np.mean(arr_lat)), 2),
            "e2e_p95_latency_ms": round(float(np.percentile(arr_lat, 95)), 2),
            "e2e_fps": round(total_frames / wall_sec, 2),
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cli: list[str] = []
    if args.source is not None:
        cli.extend(["--source", args.source])
    cfg = load_config(cli)
    out_video = None if args.no_video else args.out_video
    res = run_stage7_verification(
        cfg=cfg,
        calib_path=args.calib,
        out_video=out_video,
        events_log=args.events_log,
        plot_out=args.plot_out,
        roi_preview=args.roi_preview,
        gt_json=args.gt_json,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
