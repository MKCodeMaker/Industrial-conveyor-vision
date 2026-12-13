"""ONNX model export, verification, and controlled CPU benchmark (Stage 9)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import statistics
import tempfile
import time
from typing import Any

import cv2
import numpy as np
import psutil
import torch
from ultralytics import YOLO

from config import AppConfig, load_config
from detector import BottleDetectorTracker, DetectorMetrics
from main import run_pipeline
from verify_counting import match_events_to_ground_truth

logger = logging.getLogger(__name__)


@dataclass
class ExportVerificationResult:
    """Metadata and parity verification for an exported FP32 ONNX model."""

    source_weights: str
    onnx_path: str
    pt_size_mb: float
    onnx_size_mb: float
    imgsz: int
    class_names_match: bool
    verified_bottle_class: str
    onnx_input_shape: list[Any]
    onnx_output_shape: list[Any]
    onnx_version: str
    onnxruntime_version: str
    parity_max_conf_diff: float | None = None
    parity_max_box_diff_px: float | None = None


def export_to_onnx(
    weights_path: str | Path = "yolo11n.pt",
    output_path: str | Path = "yolo11n.onnx",
    imgsz: int = 640,
    opset: int | None = None,
    simplify: bool = False,
    cpu_threads: int = 4,
    sample_image: np.ndarray | None = None,
) -> ExportVerificationResult:
    """Export YOLO `.pt` weights to FP32 ONNX and verify class mapping & runtime parity."""
    import onnx
    import onnxruntime as ort

    src_p = Path(weights_path)
    if not src_p.exists():
        raise FileNotFoundError(f"Source PyTorch weights not found: {src_p}")
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(max(1, cpu_threads))
    os.environ["OMP_NUM_THREADS"] = str(max(1, cpu_threads))

    pt_model = YOLO(str(src_p))
    pt_names = dict(pt_model.names) if isinstance(pt_model.names, dict) else {
        i: str(n) for i, n in enumerate(pt_model.names)
    }

    export_kwargs: dict[str, Any] = {
        "format": "onnx",
        "imgsz": imgsz,
        "dynamic": False,
        "simplify": simplify,
        "device": "cpu",
    }
    if opset is not None:
        export_kwargs["opset"] = opset

    exported_raw = Path(str(pt_model.export(**export_kwargs)))
    if not exported_raw.exists():
        raise RuntimeError(f"Ultralytics export did not produce expected file: {exported_raw}")

    if exported_raw.resolve() != out_p.resolve():
        shutil.move(str(exported_raw), str(out_p))

    # Validate serialized ONNX graph structure and static input/output contract.
    model_proto = onnx.load(str(out_p))
    onnx.checker.check_model(model_proto)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max(1, cpu_threads)
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(out_p), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    in_meta = session.get_inputs()[0]
    out_meta = session.get_outputs()[0]
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    ort_outs = session.run(None, {in_meta.name: dummy})
    if not ort_outs or ort_outs[0].size == 0:
        raise RuntimeError("ONNX Runtime returned empty output on dummy tensor.")

    # Verify loading via Ultralytics YOLO ONNX wrapper preserves names & prediction.
    onnx_model = YOLO(str(out_p), task="detect")
    onnx_names = dict(onnx_model.names) if isinstance(onnx_model.names, dict) else {
        i: str(n) for i, n in enumerate(onnx_model.names)
    }
    names_match = pt_names == onnx_names and onnx_names.get(39) == "bottle"

    max_conf_diff: float | None = None
    max_box_diff: float | None = None
    if sample_image is not None:
        r_pt = pt_model.predict(
            sample_image, imgsz=imgsz, conf=0.10, iou=0.45, classes=[39], device="cpu", verbose=False
        )
        r_ox = onnx_model.predict(
            sample_image, imgsz=imgsz, conf=0.10, iou=0.45, classes=[39], device="cpu", verbose=False
        )
        b_pt = r_pt[0].boxes
        b_ox = r_ox[0].boxes
        if b_pt is not None and b_ox is not None and len(b_pt) > 0 and len(b_ox) > 0:
            pt_xyxy = b_pt.xyxy.detach().cpu().numpy()
            ox_xyxy = b_ox.xyxy.detach().cpu().numpy()
            pt_conf = b_pt.conf.detach().cpu().numpy()
            ox_conf = b_ox.conf.detach().cpu().numpy()
            box_diffs: list[float] = []
            conf_diffs: list[float] = []
            for i in range(len(pt_xyxy)):
                j = int(np.argmin(np.linalg.norm(ox_xyxy - pt_xyxy[i], axis=1)))
                box_diffs.append(float(np.max(np.abs(ox_xyxy[j] - pt_xyxy[i]))))
                conf_diffs.append(float(abs(ox_conf[j] - pt_conf[i])))
            max_box_diff = max(box_diffs)
            max_conf_diff = max(conf_diffs)

    return ExportVerificationResult(
        source_weights=str(src_p),
        onnx_path=str(out_p),
        pt_size_mb=round(src_p.stat().st_size / (1024 * 1024), 3),
        onnx_size_mb=round(out_p.stat().st_size / (1024 * 1024), 3),
        imgsz=imgsz,
        class_names_match=names_match,
        verified_bottle_class=str(onnx_names.get(39, "")),
        onnx_input_shape=list(in_meta.shape),
        onnx_output_shape=list(out_meta.shape),
        onnx_version=onnx.__version__,
        onnxruntime_version=ort.__version__,
        parity_max_conf_diff=round(max_conf_diff, 6) if max_conf_diff is not None else None,
        parity_max_box_diff_px=round(max_box_diff, 4) if max_box_diff is not None else None,
    )


def _prepare_warmed_detector_factory(
    weights_path: str,
    source_path: str,
    warmup_frames: int,
    threads: int,
    imgsz: int = 640,
    target_width: int = 640,
):
    """Build & warm up a BottleDetectorTracker in-session without polluting timed metrics or tracker state."""

    def _factory(cfg: AppConfig, geom: Any) -> BottleDetectorTracker:
        det = BottleDetectorTracker(cfg.detector, geom, max_cpu_threads=threads)
        if warmup_frames > 0 and Path(source_path).exists():
            cap = cv2.VideoCapture(source_path)
            if cap.isOpened():
                try:
                    for idx in range(warmup_frames):
                        ok, frm = cap.read()
                        if not ok or frm is None:
                            break
                        if (frm.shape[1], frm.shape[0]) != (geom.width, geom.height):
                            frm = cv2.resize(frm, (geom.width, geom.height), interpolation=cv2.INTER_AREA)
                        det._model.predict(
                            frm,
                            imgsz=imgsz,
                            conf=cfg.detector.conf_threshold,
                            iou=cfg.detector.iou_threshold,
                            classes=list(det.verified_names.keys()),
                            device="cpu",
                            verbose=False,
                        )
                finally:
                    cap.release()
        # Reset metrics and tracking state so timed trials observe only post-warmup frames and clean ByteTrack.
        det.reset()
        det._reset_epoch = 0
        det.metrics = DetectorMetrics()
        return det

    return _factory


def _warmup_detector(
    weights_path: str,
    source_path: str,
    warmup_frames: int,
    threads: int,
    imgsz: int = 640,
    target_width: int = 640,
) -> None:
    """Compatibility helper retained for external callers."""
    if warmup_frames <= 0:
        return
    cfg = load_config(
        ["--source", source_path, "--weights", weights_path, "--threads", str(threads), "--imgsz", str(imgsz)]
    )
    cfg.source.target_width = target_width
    geom = cfg.to_processed_geometry(target_width, max(2, int(round(target_width * 9 / 16))))
    factory = _prepare_warmed_detector_factory(weights_path, source_path, warmup_frames, threads, imgsz, target_width)
    _ = factory(cfg, geom)


def _summarize_telemetry(
    count_log_path: str,
    telemetry_log_path: str,
    gt_json: str | None,
) -> dict[str, Any]:
    tel_rows = [
        json.loads(line)
        for line in Path(telemetry_log_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cnt_rows = [
        json.loads(line)
        for line in Path(count_log_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    tot_obs = sum(int(r["active_tracks"]) for r in tel_rows)
    fresh_btl = sum(int(r["bottle_fresh_tracks"]) for r in tel_rows)
    rel_ok = sum(int(r["relative_valid_tracks"]) for r in tel_rows)
    belt_valid = sum(1 for r in tel_rows if r["belt_state"] != "unknown" and r["belt_speed"] is not None)
    med_speeds = [float(r["bottle_speed_median"]) for r in tel_rows if r["bottle_speed_median"] is not None]

    gt_eval: dict[str, Any] | None = None
    if gt_json and Path(gt_json).exists():
        gt_data = json.loads(Path(gt_json).read_text(encoding="utf-8"))
        gt_ts = [float(item["crossing_timestamp_sec"]) for item in gt_data["crossings"]]
        stop_iv = [tuple(iv) for iv in gt_data.get("stop_intervals_sec", [])]
        gt_eval = match_events_to_ground_truth(cnt_rows, gt_ts, 1.25, stop_iv)

    return {
        "total_bottle_obs": tot_obs,
        "fresh_bottle_coverage": round(fresh_btl / max(1, tot_obs), 4),
        "fresh_belt_coverage": round(belt_valid / max(1, len(tel_rows)), 4),
        "relative_speed_coverage": round(rel_ok / max(1, tot_obs), 4),
        "median_frame_bottle_speed_px_s": round(float(np.median(med_speeds)), 3) if med_speeds else None,
        "gt_eval": gt_eval,
    }


def _run_single_trial(
    weights_path: str,
    source_path: str,
    threads: int,
    with_video_out: bool,
    tmp_dir: Path,
    trial_tag: str,
    gt_json: str | None,
    imgsz: int = 640,
    warmup_frames: int = 20,
    expected_backend: str | None = None,
) -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    log_prefix = tmp_dir / f"{trial_tag}.jsonl"
    cli = [
        "--source",
        source_path,
        "--weights",
        weights_path,
        "--imgsz",
        str(imgsz),
        "--threads",
        str(threads),
        "--log",
        str(log_prefix),
        "--no-display",
    ]
    if with_video_out:
        cli.extend(["--out", str(tmp_dir / f"{trial_tag}.mp4")])

    cfg = load_config(cli)
    factory = _prepare_warmed_detector_factory(
        weights_path=weights_path,
        source_path=source_path,
        warmup_frames=warmup_frames,
        threads=threads,
        imgsz=imgsz,
        target_width=cfg.source.target_width,
    )
    summary = run_pipeline(cfg, detector_factory=factory)
    if summary.fallback_triggered:
        raise RuntimeError(
            f"Benchmark trial {trial_tag!r} contaminated by fallback: {summary.fallback_reason}"
        )
    if expected_backend is not None and summary.detector_backend != expected_backend:
        raise RuntimeError(
            f"Benchmark trial {trial_tag!r} ran on {summary.detector_backend!r}, expected {expected_backend!r}"
        )
    rss_after_mb = proc.memory_info().rss / (1024 * 1024)
    tel_meta = _summarize_telemetry(summary.count_log_path, summary.telemetry_log_path, gt_json)

    return {
        "weights": weights_path,
        "imgsz": imgsz,
        "backend": summary.detector_backend,
        "fallback_triggered": summary.fallback_triggered,
        "frames_processed": summary.frames_processed,
        "confirmed_count": summary.confirmed_count,
        "uncertain_count": summary.uncertain_count,
        "reverse_count": summary.reverse_count,
        "detector_p50_ms": summary.detector_p50_latency_ms,
        "detector_p95_ms": summary.detector_p95_latency_ms,
        "detector_avg_ms": summary.detector_avg_latency_ms,
        "processing_p50_ms": summary.processing_p50_latency_ms,
        "processing_p95_ms": summary.processing_p95_latency_ms,
        "processing_avg_ms": summary.processing_avg_latency_ms,
        "processing_fps": summary.processing_fps,
        "render_encode_avg_ms": summary.render_encode_avg_latency_ms,
        "render_encode_p95_ms": summary.render_encode_p95_latency_ms,
        "e2e_p50_ms": summary.e2e_p50_latency_ms,
        "e2e_p95_ms": summary.e2e_p95_latency_ms,
        "e2e_avg_ms": summary.e2e_avg_latency_ms,
        "e2e_fps": summary.e2e_fps,
        "rss_before_mb": round(rss_before_mb, 2),
        "rss_after_mb": round(rss_after_mb, 2),
        **tel_meta,
    }


def _aggregate_trials(
    trials: list[dict[str, Any]], expected_backend: str | None = None
) -> dict[str, Any]:
    if not trials:
        raise ValueError("Cannot aggregate empty trial list.")
    for idx, t in enumerate(trials):
        if t.get("fallback_triggered"):
            raise RuntimeError(f"Rejecting fallback-contaminated benchmark trial #{idx}: {t!r}")
        if expected_backend is not None and t.get("backend") != expected_backend:
            raise RuntimeError(
                f"Rejecting mismatched backend in trial #{idx}: got {t.get('backend')!r}, expected {expected_backend!r}"
            )
    if len(trials) == 1:
        agg = dict(trials[0])
        agg["trials_count"] = 1
        agg["trials"] = [dict(trials[0])]
        return agg
    agg = dict(trials[-1])
    for key in (
        "detector_p50_ms",
        "detector_p95_ms",
        "detector_avg_ms",
        "processing_p50_ms",
        "processing_p95_ms",
        "processing_avg_ms",
        "processing_fps",
        "render_encode_avg_ms",
        "render_encode_p95_ms",
        "e2e_p50_ms",
        "e2e_p95_ms",
        "e2e_avg_ms",
        "e2e_fps",
    ):
        vals = [float(t[key]) for t in trials]
        agg[key] = round(statistics.median(vals), 2)
    agg["trials_count"] = len(trials)
    agg["e2e_fps_all_runs"] = [t["e2e_fps"] for t in trials]
    agg["processing_fps_all_runs"] = [t["processing_fps"] for t in trials]
    agg["trials"] = [dict(t) for t in trials]
    return agg


def run_benchmark(
    pt_weights: str = "yolo11n.pt",
    onnx_weights: str = "yolo11n.onnx",
    source_path: str = "data/conveyor.mp4",
    threads: int = 4,
    warmup_frames: int = 20,
    repeats: int = 1,
    imgsz: int = 640,
    gt_json: str | None = "counting_ground_truth.json",
    out_json: str | None = "output/stage9_benchmark.json",
) -> dict[str, Any]:
    """Run controlled PyTorch vs ONNX CPU benchmark (processing-only + full with MP4 encode)."""
    import onnxruntime as ort

    with tempfile.TemporaryDirectory(prefix="guardex_bench_") as tmp:
        tmp_path = Path(tmp)
        pt_headless_runs: list[dict[str, Any]] = []
        pt_encode_runs: list[dict[str, Any]] = []
        onnx_headless_runs: list[dict[str, Any]] = []
        onnx_encode_runs: list[dict[str, Any]] = []

        for r in range(repeats):
            pt_headless_runs.append(
                _run_single_trial(
                    pt_weights, source_path, threads, False, tmp_path, f"pt_headless_r{r}", gt_json,
                    imgsz=imgsz, warmup_frames=warmup_frames, expected_backend="pytorch",
                )
            )
            pt_encode_runs.append(
                _run_single_trial(
                    pt_weights, source_path, threads, True, tmp_path, f"pt_encode_r{r}", gt_json,
                    imgsz=imgsz, warmup_frames=warmup_frames, expected_backend="pytorch",
                )
            )
            onnx_headless_runs.append(
                _run_single_trial(
                    onnx_weights, source_path, threads, False, tmp_path, f"onnx_headless_r{r}", gt_json,
                    imgsz=imgsz, warmup_frames=warmup_frames, expected_backend="onnxruntime",
                )
            )
            onnx_encode_runs.append(
                _run_single_trial(
                    onnx_weights, source_path, threads, True, tmp_path, f"onnx_encode_r{r}", gt_json,
                    imgsz=imgsz, warmup_frames=warmup_frames, expected_backend="onnxruntime",
                )
            )

    pt_h = _aggregate_trials(pt_headless_runs, expected_backend="pytorch")
    pt_e = _aggregate_trials(pt_encode_runs, expected_backend="pytorch")
    ox_h = _aggregate_trials(onnx_headless_runs, expected_backend="onnxruntime")
    ox_e = _aggregate_trials(onnx_encode_runs, expected_backend="onnxruntime")

    pt_mb = round(Path(pt_weights).stat().st_size / (1024 * 1024), 3)
    ox_mb = round(Path(onnx_weights).stat().st_size / (1024 * 1024), 3)

    speed_diff = None
    if pt_h.get("median_frame_bottle_speed_px_s") is not None and ox_h.get("median_frame_bottle_speed_px_s") is not None:
        speed_diff = round(abs(ox_h["median_frame_bottle_speed_px_s"] - pt_h["median_frame_bottle_speed_px_s"]), 3)

    report = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count_logical": os.cpu_count(),
            "configured_threads": threads,
            "torch": torch.__version__,
            "onnxruntime": ort.__version__,
            "onnx_providers": ort.get_available_providers(),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "model_sizes_mb": {"pytorch_pt": pt_mb, "onnx_fp32": ox_mb},
        "benchmark_config": {
            "source": source_path,
            "imgsz": 640,
            "warmup_frames": warmup_frames,
            "repeats": repeats,
        },
        "pytorch_headless": pt_h,
        "pytorch_with_render_encode": pt_e,
        "onnx_headless": ox_h,
        "onnx_with_render_encode": ox_e,
        "parity_and_recommendation": {
            "speed_median_diff_px_s": speed_diff,
            "target_24fps_achieved_onnx_headless": ox_h["e2e_fps"] >= 24.0,
            "target_24fps_achieved_onnx_with_encode": ox_e["e2e_fps"] >= 24.0,
            "speedup_headless_e2e_fps": round(ox_h["e2e_fps"] / max(1e-6, pt_h["e2e_fps"]), 3),
            "speedup_encode_e2e_fps": round(ox_e["e2e_fps"] / max(1e-6, pt_e["e2e_fps"]), 3),
        },
    }
    if out_json is not None:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export YOLO11n to FP32 ONNX and benchmark on CPU.")
    p.add_argument("--weights", type=str, default="yolo11n.pt", help="Source PyTorch weights (.pt).")
    p.add_argument("--out", type=str, default="yolo11n.onnx", help="Output ONNX file path (.onnx).")
    p.add_argument("--imgsz", type=int, default=640, help="Static model input size.")
    p.add_argument("--opset", type=int, default=None, help="Optional ONNX opset version.")
    p.add_argument("--simplify", action="store_true", help="Enable onnxsim/onnxslim graph simplification.")
    p.add_argument("--threads", type=int, default=4, help="CPU thread budget.")
    p.add_argument("--benchmark", action="store_true", help="Run PyTorch vs ONNX CPU benchmark.")
    p.add_argument("--source", type=str, default="data/conveyor.mp4", help="Benchmark video clip.")
    p.add_argument("--warmup-frames", type=int, default=20, help="Warm-up frames per backend trial.")
    p.add_argument("--repeats", type=int, default=1, help="Number of benchmark repeats per mode.")
    p.add_argument("--gt-json", type=str, default="counting_ground_truth.json", help="Counting GT JSON.")
    p.add_argument("--out-json", type=str, default="output/stage9_benchmark.json", help="Benchmark JSON output.")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)

    if args.benchmark:
        if not Path(args.out).exists():
            export_to_onnx(
                weights_path=args.weights,
                output_path=args.out,
                imgsz=args.imgsz,
                opset=args.opset,
                simplify=args.simplify,
                cpu_threads=args.threads,
            )
        rep = run_benchmark(
            pt_weights=args.weights,
            onnx_weights=args.out,
            source_path=args.source,
            threads=args.threads,
            warmup_frames=args.warmup_frames,
            repeats=args.repeats,
            gt_json=args.gt_json,
            out_json=args.out_json,
        )
        print(json.dumps(rep, indent=2))
        return 0

    cap = cv2.VideoCapture("data/conveyor.mp4") if Path("data/conveyor.mp4").exists() else None
    sample = None
    if cap is not None and cap.isOpened():
        ok, frm = cap.read()
        if ok and frm is not None:
            sample = cv2.resize(frm, (640, 360), interpolation=cv2.INTER_AREA)
        cap.release()

    res = export_to_onnx(
        weights_path=args.weights,
        output_path=args.out,
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=args.simplify,
        cpu_threads=args.threads,
        sample_image=sample,
    )
    print(json.dumps(asdict(res), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
