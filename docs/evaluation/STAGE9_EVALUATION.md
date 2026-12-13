# Stage 9 Evaluation Report — ONNX Optimization & Controlled Benchmarking

> **Measurement & Parity Notice:** All metrics below were measured on the **final committed codebase** across all `2,160` frames of `data/conveyor.mp4` (`640x360`, synthetic clip, `px/s`). `0.001 px/s` measures **inter-backend median speed agreement** between PyTorch and ONNX Runtime, **not** physical/reference speed accuracy (`N/A` on `data/conveyor.mp4`). Memory columns report **`rss_before_mb -> rss_after_mb` snapshots** around each trial, **not** continuous intra-trial peak RSS.

---

## 1. Stage 8 Pre-Benchmark Corrections

- **Separated & True E2E Latency (`main.py`, `detector.py`):** `PipelineSummary` now separately reports `detector_*` (`p50`/`p95`/`avg`), `processing_*` (`FrameSource` post-read through lighting, detector/tracker, belt speed, counting, bottle speed), `render_encode_*` (`draw_overlay`, `VideoWriter`, display), and true full-loop `e2e_*` including rendering, MP4 encoding, display, and incremental dual logging.
- **Bounded Latency Statistics (`main.py`, `detector.py`):** Replaced unbounded `latencies_ms: list[float]` with `_BoundedLatencyStats(maxlen=5000)` keeping exact cumulative mean (`total_ms / count`) and a fixed-capacity rolling `deque` for percentiles; added `p50_latency_ms` to `DetectorMetrics`.
- **Safe `VideoWriter` Rotation & Collision Guards (`main.py`):** Added `_assert_no_path_collisions()` protecting both `source` and `calibration_path` against `--out`, `count_log`, and `telemetry_log` overwrites before opening files; `run_pipeline()` cleanly closes and rotates `VideoWriter` segments on mid-stream `RESOLUTION_CHANGE`.
- **Camera-Motion False-Count Prevention (`main.py`, `belt_speed.py`):** Conservatively calls `detector.reset()` and sets `discontinuity=True` for `LineCounter` and `BottleSpeedEstimator` whenever `camera_motion_detected` triggers, and expanded `_detect_camera_motion()` LK pyramid reach (`15x15`, `maxLevel >= 3`).

---

## 2. Environment, Dependencies & ONNX Support (`requirements-onnx.txt`)

- **Runtime Environment:** Windows 11, Python `3.13.5`, AMD Ryzen 5 5600H (`12` logical CPUs, `4` configured threads), `5.86 GB` total RAM.
- **Core Runtime Unchanged:** `torch==2.15.0+cpu`, `ultralytics==8.4.231`, `opencv-python==5.1.0.95`, `numpy==2.5.5`.
- **Pinned Optional Stage 9 Packages (`requirements-onnx.txt`):** `onnx==1.23.2`, `onnxruntime==1.32.0` (`CPUExecutionProvider`), `protobuf==7.37.0`, `ml-dtypes==0.7.0`, `flatbuffers==25.12.19`.
- **Export & Fallback (`export_model.py`, `detector.py`, `config.py`):** Exports `yolo11n.pt` to FP32 `yolo11n.onnx` (`imgsz=640`, `opset=18`, `dynamic=False`, `simplify=False` to avoid optional `onnxslim`), enforces matching `intra_op_num_threads = 4` inside Ultralytics `AutoBackend` via `on_predict_start`, verifies `{39: 'bottle'}` class parity and box parity (`max_box_diff_px = 0.0981 px`, `max_conf_diff = 0.007365` on `conveyor.mp4` frame 0), and falls back explicitly with warning logs to `DetectorConfig.fallback_weights_path` (`yolo11n.pt`) if `.onnx` loading or validation fails.

---

## 3. Reproducible Commands

```powershell
# 1. Export FP32 ONNX and verify class mapping + frame parity
.\.venv\Scripts\python.exe export_model.py --weights yolo11n.pt --out yolo11n.onnx --imgsz 640 --threads 4

# 2. Controlled 2-repeat CPU benchmark (headless + render/encode, 20-frame warm-up)
.\.venv\Scripts\python.exe export_model.py --benchmark --weights yolo11n.pt --out yolo11n.onnx --source data/conveyor.mp4 --threads 4 --warmup-frames 20 --repeats 2 --gt-json counting_ground_truth.json --out-json output/stage9_benchmark.json

# 3. Verify package consistency and full 91-test suite
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 4. Controlled Backend Comparison (`data/conveyor.mp4`, `repeats=2`, `4` CPU Threads)

All four benchmark modes executed cleanly on their intended backends (`"pytorch"`, `"onnxruntime"`) with **`fallback_triggered = false`** (`0` fallback contaminations):

| Metric | PyTorch Headless | ONNX Headless | PyTorch + Render/Encode | ONNX + Render/Encode |
|---|---:|---:|---:|---:|
| Reported Backend (`fallback_triggered`) | `pytorch` (`false`) | `onnxruntime` (`false`) | `pytorch` (`false`) | `onnxruntime` (`false`) |
| Model File Size (MB) | `5.354` | `10.206` | `5.354` | `10.206` |
| Detector p50 / p95 / Avg (ms) | `38.15` / `44.41` / `38.71` | `50.67` / `61.92` / `51.22` | `37.84` / `42.58` / `37.99` | `52.85` / `69.65` / `54.41` |
| Processing-Only p50 / p95 (ms) | `45.46` / `52.67` | `57.55` / `69.88` | `45.05` / `50.36` | `60.03` / `78.81` |
| Processing-Only FPS (median of 2 runs) | `21.69` (`21.60`, `21.77`) | `17.16` (`17.17`, `17.14`) | `22.11` (`21.76`, `22.46`) | `16.23` (`17.17`, `15.28`) |
| Render + Encode Avg / p95 (ms) | `0.01` / `0.01` | `0.01` / `0.01` | `2.61` / `3.13` | `2.64` / `3.26` |
| Full-Pipeline E2E p50 / p95 (ms) | `49.80` / `57.58` | `61.86` / `74.88` | `52.00` / `57.88` | `67.01` / `87.07` |
| **Full-Pipeline E2E FPS (median)** | **`19.79`** (`19.72`, `19.85`) | **`15.96`** (`15.97`, `15.96`) | **`19.14`** (`18.90`, `19.39`) | **`14.54`** (`15.36`, `13.72`) |
| Trial Start -> End RSS (MB, not peak) | `177.21 -> 108.97` | `138.59 -> 110.61` | `115.41 -> 121.51` | `115.81 -> 76.09` |
| GT Matched TP / FN / FP | `71 / 0 / 0` (`1.0 / 1.0`) | `71 / 0 / 0` (`1.0 / 1.0`) | `71 / 0 / 0` (`1.0 / 1.0`) | `71 / 0 / 0` (`1.0 / 1.0`) |
| False Stop Counts (`39.58–50.38s`) | `0` | `0` | `0` | `0` |
| Fresh Bottle Coverage | `98.72%` (`18,582` obs) | `98.72%` (`18,577` obs) | `98.72%` | `98.72%` |
| Fresh Belt Coverage | `54.26%` | `55.09%` | `54.26%` | `55.09%` |
| Median Frame Bottle Speed (px/s) | `66.686` | `66.687` | `66.686` | `66.687` |

- **Automated Test Verification:** `pip check` -> `No broken requirements found.`; `pytest -v` -> **`91 passed`** (`87` prior Stage 1–8 tests + `4` Stage 9 tests in `tests/test_export_and_onnx.py`).

---

## 5. Backend Selection & Limitations

- **Selected Configuration:** Retain **PyTorch (`yolo11n.pt`)** as the default CPU backend (`19.79 FPS` headless E2E vs. `15.96 FPS` for FP32 ONNX; `0.806x` headless / `0.760x` encoded relative E2E speedup for ONNX Runtime), while keeping tested ONNX Runtime support (`--weights yolo11n.onnx`) with automatic PyTorch fallback.
- **24 FPS Target Shortfall:** Neither PyTorch (`19.79 FPS` E2E / `21.69–22.11 FPS` processing-only) nor FP32 ONNX (`15.96 FPS` E2E / `17.16 FPS` processing-only) reaches `24 FPS` at `imgsz=640` under 4 CPU threads without lowering input resolution, using hardware acceleration, or validated quantization.
- **Memory & Synthetic Scope Limits:** Process RSS values reflect start/end snapshots (`rss_before_mb` / `rss_after_mb`) rather than continuous intra-run peak profiling; benchmark speed/parity values reflect `data/conveyor.mp4` (`px/s`) pending multi-clip/real-footage validation in Stage 10.
