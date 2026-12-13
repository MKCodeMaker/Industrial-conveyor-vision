# Industrial Conveyor Vision System

**Guardex AI Task 1** — Real-Time Conveyor Belt Monitoring System prototype for directional plastic bottle counting, individual bottle velocity, and independent conveyor belt speed estimation.

> **Validation & Deployment Notice:** This repository contains a modular **CPU baseline prototype** tested on synthetic footage (`data/conveyor.mp4`, `640x360` processed) and deterministic synthetic test fixtures. **Genuine factory CCTV validation remains pending**, and **real-world `cm/s` physical accuracy has not yet been measured on calibrated production hardware**. Do not claim production readiness without field validation on target cameras and lighting.

---

## Core Capabilities

1. **Directional Bottle Counting (`counter.py`):** Counts confirmed plastic bottles crossing a configurable virtual line segment using signed-distance geometry, dead-zone hysteresis, observed upstream/downstream confirmation, conservative ID-switch reconciliation, and separate uncertain/reverse tracking.
2. **Individual Bottle Speed Estimation (`speed.py`):** Pure-logic per-track velocity estimator using OLS time-window regression + EMA smoothing along the normalized belt vector, stop/restart dwell hysteresis, outlier rejection, held/stale separation, and optional calibrated `cm/s` or `px/s` units.
3. **Independent Conveyor Belt Speed Estimation (`belt_speed.py`):** Estimates belt surface velocity strictly from unenhanced grayscale pixels (`raw_gray`) inside a belt-surface ROI, masking bottle boxes in both previous and current frames, using sparse Lucas-Kanade optical flow with full pyramid/patch erosion + forward-backward & MAD filtering, periodic-ambiguity-checked phase correlation fallback, conservative exterior camera-motion invalidation, and `MOVING / SLOW / STOPPED / UNKNOWN` states.

---

## System Architecture

```text
  [Video File / Webcam / RTSP]
               |
               v
     FrameSource (video_io.py)
       - Sequential file read / bounded live queue + RTSP redaction
       - Strict monotonic timestamps (PTS / FPS fallback / live capture)
               |
       +-------+---------------------------------------+
       | (BGR frame)                                   | (raw_gray unenhanced)
       v                                               v
  LightingNormalizer (preprocess.py)                   |
       - Optional adaptive CLAHE + hysteresis          |
       - Lighting jump detection                       |
       |                                               |
       v                                               |
  BottleDetectorTracker (detector.py)                  |
       - YOLO11n (COCO class 39: bottle) + ByteTrack   |
       - Configurable ROI & min-area filtering         |
       |                                               |
       +-------------------+---------------------------+
       | (tracks)          | (tracks + raw_gray)
       |                   v
       |         BeltSpeedEstimator (belt_speed.py)
       |           - Masks padded boxes in prev & curr frames
       |           - Sparse LK optical flow -> PhaseCorr fallback
       |           - Stationary exterior camera-motion detector
       |                   | (BeltSpeedEstimate)
       v                   v
  LineCounter       BottleSpeedEstimator (speed.py) <--- BeltCalibration (calibration.py)
  (counter.py)        - OLS regression + EMA + dwell       - 4-pt homography (cm/s)
       |              - relative_speed = bottle - belt     - 2-pt approx (cm/s) / uncal (px/s)
       |                   |
       +---------+---------+
                 |
                 v
       Pipeline & Overlay (main.py, overlay.py)
         - Separate incremental JSONL/CSV logs:
           * count_events    * frame_telemetry    * speed_telemetry
         - Annotated OpenCV preview / MP4 VideoWriter
```

---

## Repository Structure

```text
.
├── config.py                     # Validated dataclasses & CLI parser
├── models.py                     # OpenCV-free typed contracts & enums
├── video_io.py                   # Offline/live/RTSP FrameSource & timestamps
├── preprocess.py                 # Adaptive CLAHE normalization & jump flags
├── detector.py                   # YOLO11n (PT/ONNX + fallback) + ByteTrack
├── counter.py                    # Pure-logic directional LineCounter
├── calibration.py                # 4-pt homography, 2-pt scale & UI utility
├── speed.py                      # OpenCV-free per-bottle OLS+EMA estimator
├── belt_speed.py                 # Independent LK/phase-corr belt estimator
├── overlay.py                    # Annotated boxes, speeds, ROIs & HUD renderer
├── main.py                       # Integrated pipeline CLI & 3 incremental logs
├── export_model.py               # FP32 ONNX export, parity & CPU benchmark
├── evaluate.py                   # Multi-clip evaluator, imgsz sweep & FT gate
├── tracker.yaml                  # ByteTrack thresholds aligned with detector
├── ground_truth.json             # Development/held-out manifest & schema
├── stage4_kymograph_gt.json      # Independent kymograph GT for data/conveyor.mp4
├── verify_stages_1_4.py          # Stages 1–4 + kymograph verification runner
├── verify_stage6.py              # Stage 6 speed & summary plot runner
├── verify_stage7.py              # Stage 7 belt ROI/speed verification runner
├── requirements.txt              # Core CPU baseline dependencies
├── requirements-dev.txt          # Development & pytest requirements
├── requirements-onnx.txt         # Optional Stage 9 ONNX Runtime CPU pins
├── pyrightconfig.json            # Portable .venv type-checking config
├── docs/
│   ├── development/              # Primary specification prompt pack
│   └── evaluation/               # Stage 0–11 evaluation & planning reports
├── output/                       # Tracked placeholder (.gitkeep); local outputs ignored
├── videos/                       # Tracked placeholder (.gitkeep); raw videos ignored
└── tests/                        # 97 automated unit & integration tests
```

### Stage & Specification Documentation
- **Primary Development Specification:** [`docs/development/Guardex_Task1_Professional_Prompt_Pack.md`](docs/development/Guardex_Task1_Professional_Prompt_Pack.md)
- **Stage 0–3 Retrospective Planning & Reports:** [`STAGE0_PROJECT_PLANNING.md`](docs/evaluation/STAGE0_PROJECT_PLANNING.md), [`STAGE1_EVALUATION.md`](docs/evaluation/STAGE1_EVALUATION.md), [`STAGE2_EVALUATION.md`](docs/evaluation/STAGE2_EVALUATION.md), [`STAGE3_EVALUATION.md`](docs/evaluation/STAGE3_EVALUATION.md)
- **Stage 4–10.1 Evaluation Reports:** [`STAGE4_EVALUATION.md`](docs/evaluation/STAGE4_EVALUATION.md), [`STAGE5_EVALUATION.md`](docs/evaluation/STAGE5_EVALUATION.md), [`STAGE6_EVALUATION.md`](docs/evaluation/STAGE6_EVALUATION.md), [`STAGE7_EVALUATION.md`](docs/evaluation/STAGE7_EVALUATION.md), [`STAGE8_EVALUATION.md`](docs/evaluation/STAGE8_EVALUATION.md), [`STAGE9_EVALUATION.md`](docs/evaluation/STAGE9_EVALUATION.md), [`STAGE10_EVALUATION.md`](docs/evaluation/STAGE10_EVALUATION.md), [`STAGE10_1_EVALUATION.md`](docs/evaluation/STAGE10_1_EVALUATION.md)
- **Final Stage 11 Validation Report:** [`STAGE11_FINAL_VALIDATION.md`](docs/evaluation/STAGE11_FINAL_VALIDATION.md)

---

## Setup & Verified Dependencies

Verified on **Windows 11, Python 3.13.5** (AMD Ryzen 5 5600H, CPU-only baseline, 5.86 GB RAM). Note that `.gitignore` intentionally excludes virtual environments, model weights (`*.pt`, `*.onnx`), generated outputs (`output/*`), local PDFs, and large video files (`*.mp4`), so a fresh clone starts clean:

```powershell
# 1. Clone the repository and enter the workspace
git clone https://github.com/MKCodeMaker/Industrial-conveyor-vision.git
cd Industrial-conveyor-vision

# 2. Create and activate isolated virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install core + test dependencies (CPU baseline)
pip install -r requirements-dev.txt

# 4. Optional: install verified ONNX export & CPU runtime packages
pip install -r requirements-onnx.txt

# 5. Optional: download official COCO-pretrained yolo11n.pt weights for full ONNX tests/export
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"

# 6. Verify dependency integrity and run the test suite
pip check
pytest -v
```

### Obtaining Excluded Model Weights & Footage Legally
- **Pretrained Weights (`yolo11n.pt`):** Excluded from Git via `.gitignore` (`yolo*.pt`). `export_model.py` requires **existing local PyTorch weights** (`FileNotFoundError` if missing). Before running `export_model.py` (or running the full ONNX integration test without skipping), download the official COCO-pretrained `yolo11n.pt` checkpoint explicitly from Ultralytics releases:
  ```powershell
  .\.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
  ```
  *(Subject to Ultralytics' **AGPL-3.0** license or commercial Enterprise license; `main.py` can also auto-download `yolo11n.pt` via Ultralytics on first run.)* Once `yolo11n.pt` is present locally and `requirements-onnx.txt` is installed, generate `yolo11n.onnx` via `export_model.py --weights yolo11n.pt --out yolo11n.onnx --imgsz 640`.
- **Fresh-Clone Test Behavior:** Without local `yolo11n.pt`, `pytest` runs **96 unit/integration tests and skips `test_onnx_export_parity_and_explicit_pytorch_fallback`** (which requires both local `yolo11n.pt` and `requirements-onnx.txt` packages `onnx`/`onnxruntime`). With both present, all **97 tests pass**.
- **Video Footage (`*.mp4`):** Raw and annotated video files (including the synthetic development clip `data/conveyor.mp4`) are excluded from Git via `.gitignore`. To run `main.py` or `evaluate.py` on video footage, restore your local synthetic copy to `data/conveyor.mp4` or pass any lawfully owned video file / live camera / RTSP stream via `--source`. Evaluating a **different video** in `evaluate.py` requires preparing its own manifest entry, camera-specific ROIs/calibration, and independently verified ground truth (`ground_truth.json` and `stage4_kymograph_gt.json` apply only to `data/conveyor.mp4` and the Stage 10 synthetic fixtures).

| Package Set | Pinned Versions (`pip freeze` / verified in `.venv`) |
|---|---|
| Core (`requirements.txt`) | `opencv-python==5.1.0.95`, `numpy==2.5.5`, `PyYAML==6.0.4`, `ultralytics==8.4.231`, `torch==2.15.0` (CPU), `torchvision==0.29.2`, `lap==0.5.14` |
| Dev (`requirements-dev.txt`) | `pytest==9.2.0` |
| Optional ONNX (`requirements-onnx.txt`) | `onnx==1.23.2`, `onnxruntime==1.32.0`, `protobuf==7.37.0`, `ml-dtypes==0.7.0`, `flatbuffers==25.12.19` |

---

## Configuration & Calibration

- **Default vs. Recommended Inference Size:** `DetectorConfig.imgsz` remains **`640`** by default (`config.py`) pending deployment sign-off; **`--imgsz 480`** is recommended for `data/conveyor.mp4` because it preserved `71 / 71` crossings (`0` false stop counts) while reducing warmed detector p50 latency from `37.68 ms` (`21.99 FPS` processing) to `26.63–29.65 ms` (`23.56–29.26 FPS` warmed processing; `12.92 FPS` cold CLI Run 1). Processed frame resolution stays fixed at `640x360` (`--target-width 640`).
- **Bottle-Only Detection:** `DetectorConfig.class_mapping = {39: "bottle"}` with `conf_threshold = 0.10` aligned to `tracker.yaml` (`track_low_thresh = 0.10`) so ByteTrack retains weak occluding candidates for second-stage association.
- **Camera-Specific Geometry:** Default ROIs in `GeometryConfig` match `data/conveyor.mp4`'s side view (`belt_surface_roi_norm` `y=0.642..0.680` excludes stationary rails `y >= 247 px`). New camera angles must pass `--bottle-roi`, `--belt-roi`, `--line`, and `--direction`.
- **Uncalibrated vs. Perspective Calibration:** Because `data/conveyor.mp4` has no verified physical measurements and its narrow side-view strip lacks 4 coplanar belt points, it runs strictly in uncalibrated **`px/s`** mode. For real top-down or angled cameras with known physical dimensions:

```powershell
# 4-point planar homography calibration (interactive window or --points X1 Y1 ... X4 Y4)
python calibration.py --source data/real_cam.mp4 --mode homography_4pt --length-cm 120 --width-cm 60 --out calibration.json --preview-out output/calib_grid.png --rectified-out output/calib_rect.png

# 2-point approximate fallback (marks speeds ~ approximate, biased under foreshortening)
python calibration.py --source data/real_cam.mp4 --mode scale_2pt_approx --distance-cm 100 --out calibration.json
```

---

## Reproducible Commands & Input/Output Examples

### Run Integrated Pipeline (`main.py`)
```powershell
# Reproduce Stage 11 annotated demo at imgsz=480 (headlessly writing MP4 + 3 incremental logs)
.\.venv\Scripts\python.exe main.py --source data/conveyor.mp4 --imgsz 480 --threads 4 --out output/stage11_demo_480.mp4 --log output/logs/stage11_encoded_480.jsonl --no-display

# Headless high-throughput run without MP4 encoding
.\.venv\Scripts\python.exe main.py --source data/conveyor.mp4 --imgsz 480 --threads 4 --log output/logs/stage11_headless_480.jsonl --no-display

# Custom camera with calibration, CLAHE lighting normalization, and custom ROIs
.\.venv\Scripts\python.exe main.py --source rtsp://user:pass@cam-host/stream --calib calibration.json --lighting-norm --belt-roi 0.1 0.58 0.9 0.58 0.9 0.78 0.1 0.78 --line 0.5 0.2 0.5 0.8 --direction 1 0 --log output/logs/cam1.jsonl
```

### Example Output Logs (Exact Sample Rows from `stage11_encoded_480_*`)
- **Count Events (`*_count_events.jsonl`):**
```json
{"event_id": "evt-00001", "session_id": "session-0-r0", "track_id": 3, "timestamp_sec": 1.375, "status": "confirmed", "reason": "confirmed_forward_crossing", "direction_sign": 1, "confirmed_total": 1, "uncertain_total": 0, "reverse_total": 0}
```
- **Per-Frame Telemetry (`*_telemetry.jsonl`):**
```json
{"frame_index": 120, "session_id": "session-0", "timestamp_sec": 5.0, "timestamp_quality": "source_pts", "discontinuity": "none", "lighting_clahe_active": false, "belt_speed": 71.311, "belt_units": "px/s", "belt_state": "moving", "belt_method": "phase_corr", "belt_confidence": 0.85, "belt_inliers": 1, "belt_reason": "ok_phase_corr", "camera_motion_detected": false, "calibration_invalidated": false, "active_tracks": 7, "confirmed_count": 2, "uncertain_count": 0, "reverse_count": 0, "bottle_fresh_tracks": 7, "bottle_held_tracks": 0, "bottle_speed_median": 66.907, "relative_valid_tracks": 7, "dropped_frames": 0, "frame_age_sec": null, "processing_latency_ms": 37.87, "render_encode_ms": 2.96, "fps": 17.14}
```
- **Per-Track Speed Telemetry (`*_speed_telemetry.jsonl`):**
```json
{"frame_index": 120, "session_id": "session-0-r0", "track_id": 2, "timestamp_sec": 5.0, "track_status": "observed", "speed_value": 66.3425, "units": "px/s", "status": "valid", "confidence": 0.9762, "age_seconds": 0.0, "sample_count": 60, "is_held": false, "relative_to_belt": -4.9681, "reason": "ok"}
```

### Export, Benchmark & Multi-Clip Evaluation
```powershell
# Prerequisite: download official yolo11n.pt first (export_model.py requires existing local .pt weights)
.\.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"

# Export FP32 ONNX and run PyTorch vs ONNX CPU benchmark (2 repeats, 4 threads)
.\.venv\Scripts\python.exe export_model.py --weights yolo11n.pt --out yolo11n.onnx --imgsz 640 --threads 4
.\.venv\Scripts\python.exe export_model.py --benchmark --weights yolo11n.pt --out yolo11n.onnx --source data/conveyor.mp4 --threads 4 --warmup-frames 20 --repeats 2 --gt-json stage4_kymograph_gt.json --out-json output/stage9_benchmark.json

# Multi-clip evaluation + inference-size comparison (requires own manifest & GT for different footage)
.\.venv\Scripts\python.exe evaluate.py --manifest ground_truth.json --imgsz 640 --sweep-imgsz 640 480 320 --threads 4 --warmup-frames 20 --out output/stage10_evaluation.json
```

---

## Actual Evaluation & Benchmark Results

> **Strict Separation Notice:**
> - **Footage Provenance:** `conveyor_main_dev` (`data/conveyor.mp4`, `2,160` frames) is **synthetic footage** using real **`YOLO11n + ByteTrack`**. The 3 `held_out` clips use **`fixture_tracks`** on deterministic synthetic videos to isolate geometry, calibration, optical flow, and speed logic without synthetic-shape YOLO misses. **Real factory CCTV clips remain unprovided (`enabled: false`).**
> - **Agreement vs. Accuracy:** Inter-backend speed delta (`0.001 px/s`) compares PyTorch vs. ONNX medians; **`data/conveyor.mp4` has no independent speed GT (`MAE/RMSE = N/A`)**.
> - **Throughput Conditions:** Headless (`--no-display`, no `VideoWriter`) vs. MP4-encoded (`--out`) timings are listed separately alongside warm vs. cold runs.

### 1. Stage 9 Backend Benchmark (`data/conveyor.mp4`, `imgsz=640`, 4 Threads, `repeats=2`)

| Backend Mode | Detector p50 / p95 (ms) | Processing FPS | Render+Encode Avg (ms) | E2E p50 / p95 (ms) | E2E FPS (median) | Start -> End RSS (MB, not peak) | GT Matched (Prec / Rec) | Stop FP | Fresh Belt Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch Headless | `38.15 / 44.41` | `21.69` | `0.01` | `49.80 / 57.58` | **`19.79`** (`19.72`, `19.85`) | `177.21 -> 108.97` | `71/71` (`1.0 / 1.0`) | `0` | `54.26%` |
| ONNX Headless (FP32) | `50.67 / 61.92` | `17.16` | `0.01` | `61.86 / 74.88` | `15.96` (`15.97`, `15.96`) | `138.59 -> 110.61` | `71/71` (`1.0 / 1.0`) | `0` | `55.09%` |
| PyTorch + Render/Encode | `37.84 / 42.58` | `22.11` | `2.61` | `52.00 / 57.88` | **`19.14`** (`18.90`, `19.39`) | `115.41 -> 121.51` | `71/71` (`1.0 / 1.0`) | `0` | `54.26%` |
| ONNX + Render/Encode | `52.85 / 69.65` | `16.23` | `2.64` | `67.01 / 87.07` | `14.54` (`15.36`, `13.72`) | `115.81 -> 76.09` | `71/71` (`1.0 / 1.0`) | `0` | `55.09%` |

- **PyTorch Retained as Default:** FP32 `yolo11n.onnx` (`10.206 MB`) ran slower than `torch==2.15.0+cpu` (`5.354 MB`, ~`0.81x` headless / `0.76x` encoded relative E2E FPS) under equal 4-thread limits, with `0.001 px/s` median speed agreement.

### 2. Stage 10 PyTorch `imgsz` Sweep (`data/conveyor.mp4`, Fixed `640x360` Geometry, Warmed Headless, 4 Threads)

| `imgsz` | Matched TP / FN / FP | Recall / Prec | Stop FP | Fresh Belt Cov | Fresh Bottle Cov | Det p50 / p95 (ms) | Processing FPS | Headless E2E Avg / p95 (ms) | Headless E2E FPS | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `640` | `71 / 0 / 0` | `1.000 / 1.0` | `0` | `54.26%` | `98.72%` | `37.68 / 41.71` | `21.99` | `49.96 / 54.08` | `20.01` | Preserved default |
| **`480`** | **`71 / 0 / 0`** | **`1.000 / 1.0`** | **`0`** | `53.66%` | `98.72%` | `26.63 / 29.26` | **`29.26`** | `38.70 / 41.97` | **`25.84`** | **Recommended (`imgsz=480`)** |
| `320` | `66 / 5 / 0` | `0.930 / 1.0` | `0` | `51.16%` | `98.56%` | `19.47 / 24.39` | `36.18` | `32.17 / 38.87` | `31.08` | Rejected (`5` missed bottles) |

### 3. Stage 11 Controlled `imgsz=480` Headless vs. MP4-Encoded Runs (`data/conveyor.mp4`, 4 Threads, Dedicated CPU)

| Measurement Run | Mode | Warm-Up | Det p50 / p95 (ms) | Processing FPS | Render+Encode Avg (ms) | E2E p50 / p95 (ms) | E2E FPS | Count / Coverage Parity |
|---|---|---|---:|---:|---:|---:|---:|---|
| `stage11_480` CLI Run 1 | Headless | None (cold) | `53.10 / 99.14` | `12.92` | `0.01` | `75.08 / 126.79` | `11.66` | `71/71`, `53.66%` belt, `98.72%` bottle |
| `stage11_480` CLI Run 2 | MP4-Encoded | Sequential in-proc | `27.96 / 41.42` | `26.92` | `2.69` | `42.63 / 59.87` | `22.42` | `71/71`, `53.66%` belt, `98.72%` bottle |
| `stage11_warmed_480` Trial A | Headless | 20 frames in-session | `29.17 / 54.03` | `23.56` | `0.01` | `41.79 / 72.23` | `21.08` | `71/71`, `53.66%` belt, `98.72%` bottle |
| `stage11_warmed_480` Trial B | MP4-Encoded | 20 frames in-session | `29.65 / 37.91` | `25.79` | `2.84` | `45.21 / 55.70` | `21.49` | `71/71`, `53.66%` belt, `98.72%` bottle |
| Stage 10.1 MP4 Demo | MP4-Encoded | None (cold) | `33.29 / 74.62` | `19.31` | `3.41` | `50.90 / 102.06` | `16.34` | `71/71`, `53.66%` belt, `98.72%` bottle |

- **Observed Throughput Variance:** Under sequential 4-thread CPU runs without concurrent tests, measured E2E FPS ranged from `11.66 FPS` (`stage11_480` Run 1, unwarmed) and `16.34 FPS` (Stage 10.1 MP4 Demo, unwarmed) to `21.08–25.84 FPS` across warmed/sequential trials (`21.49 FPS` and `22.42 FPS` MP4-encoded vs. `21.08 FPS` and `25.84 FPS` headless). Trial-to-trial latency fluctuations exceed the `2.69–3.41 ms/frame` render+encode delta; functional outputs remained identical across every run (`71/71 TP`, `0` FN/FP/uncertain/stop-FP, `53.66%` belt, `98.72%` bottle, `48.07%` relative, `66.667 px/s` median speed).
- **Verified Annotated MP4 Demo:** `output/stage11_demo_480.mp4` (`2,160` frames, `360x640x3`, `29.98 MB`), `0` false stop counts, `0` uncertain events.

### 4. Stage 10 / 10.1 Multi-Clip & Held-Out Fixture Summary (`imgsz=640`, `ground_truth.json`)

| Clip ID (`Split`) | Detector Mode / Units | Counting Outcome | Stop Intervals Detected / False Stops | Belt LK / Fresh Cov | Belt MAE / RMSE | Bottle MAE / RMSE | Rel Speed MAE |
|---|---|---|---|---:|---:|---:|---:|
| `conveyor_main_dev` (`development`) | `yolo11n` / `px/s` | `71/71 TP` (`1.0 / 1.0`) | `1/1` (`0.837s / 0.037s`), `0` false stops | `0.0%` / `54.26%` | `N/A` | `N/A` | `N/A` |
| `held_out_wide_textured_belt` (`held_out`) | `fixture_tracks` / `px/s` | `2/2 TP` (`1.0 / 1.0`) | `1/1` (`0.520s / 0.040s`), `0` false stops | **`98.82%`** / **`98.82%`** | `0.0008 / 0.0024` | `0.0 / 0.0` | `0.0009` |
| `held_out_disagreement_empty_reverse` (`held_out`) | `fixture_tracks` / `px/s` | `gt=0, rev=1, pct=N/A` | `0/0`, `0` false stops | **`98.00%`** / **`98.00%`** | `0.3215 / 0.3641` | `0.0 / 0.0` | `0.3186` |
| `held_out_calibrated_perspective` (`held_out`) | `fixture_tracks` / `cm/s` | `1/1 TP` (`1.0 / 1.0`) | `0/0`, `0` false stops | **`97.14%`** / **`97.14%`** | `0.0291 / 0.0308` | `0.0 / 0.0` | `0.0269` |
| `real_factory_heldout_template` (`held_out`) | `yolo11n` / `cm/s` | *Disabled (`real` pending)* | — | — | — | — | — |

---

## Known Limitations & Camera Requirements

- **Pending Real Factory Validation:** No genuine factory video files were provided; real lens distortion, overhead reflections, bottle labels, variable belts, and physical ruler/tachometer speed ground truth remain untested.
- **Side-View Strip Coverage (`conveyor.mp4`):** Because `data/conveyor.mp4` exposes only a `~13.7 px` tall visible belt band above a stationary rail, full LK pyramid erosion leaves zero interior LK features (`53.66%–54.26%` phase-corr belt coverage, emitting `UNKNOWN` during `45.74%–46.34%` crowded occlusion). Production installations should angle cameras to expose a textured, unobstructed `>= 50 px` tall belt strip.
- **CPU Throughput Margin:** Even at recommended `--imgsz 480`, observed CPU E2E FPS varied across runs (`11.66–25.84 FPS` headless; `16.34–22.42 FPS` MP4-encoded) — sustained `24+ FPS` with encoding is not guaranteed on this 4-thread CPU baseline.
- **Custom Footage Ground Truth:** Any footage other than `data/conveyor.mp4` requires creating its own manifest entry, camera ROIs, optional calibration, and independently verified crossing/stop/speed ground truth before quantitative evaluation.
- **Detector Scope & Fine-Tuning Gate:** Configured exclusively for COCO class `39` (`bottle`); clear/deformed industrial bottles unseen in COCO may require real clip-split fine-tuning (`assess_finetuning_need()` currently returns `False` due to zero available real clips).
- **Contact-Point Parallax & Container Timing:** `bbox.bottom_center` assumes upright bottles on `z = 0`; lying or tall oblique bottles incur parallax offset. Saved MP4 files use fixed `declared_fps`, while exact variable timestamps reside in telemetry logs. External reference matching relies on valid timestamp synchronization (`tolerance_sec`) and track ID / crossing-time uniqueness.

---

## Licensing, Disclosures & Author Reflections (`TODO`)

- **Model & Library Licenses:** Ultralytics (`ultralytics==8.4.231`, YOLO11n weights) is distributed under **AGPL-3.0** unless an Ultralytics Enterprise license is obtained. OpenCV (`Apache-2.0`), PyTorch (`BSD-3-Clause`), NumPy (`BSD-3-Clause`), ONNX / ONNX Runtime (`Apache-2.0` / `MIT`). Verify compliance before commercial deployment.
- **Data & AI Assistance Disclosure:** `data/conveyor.mp4` is synthetic footage used strictly for baseline development (`real` factory validation pending). AI coding assistance was used iteratively during architecture implementation, testing, and documentation review in accordance with assignment guidelines.

### Personal Engineering Reflection (`TODO` — Author to Complete Before Final Submission)
- `TODO`: Problem breakdown and why independent belt optical-flow estimation was decoupled from individual bottle tracking.
- `TODO`: Engineering decisions and tradeoffs observed across PyTorch vs. FP32 ONNX and `imgsz=640 / 480 / 320`.
- `TODO`: Scenario-by-scenario failure analysis (crowded occlusion `UNKNOWN`, stop dwell latency vs. false stop avoidance, perspective parallax) and future hardware/model improvements for real factory deployment.
