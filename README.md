# Industrial Conveyor Vision System

A computer vision system that uses a single camera to detect and track bottles, count them as they cross a virtual line, and measure individual bottle speed and conveyor belt speed separately. The application runs on a CPU and provides an annotated video preview and structured measurement logs.

**Validation status:** Tested on synthetic conveyor footage and controlled test fixtures. Real factory testing and physical speed accuracy validation are pending.

## Overview

Counting bottles alone does not explain how a conveyor is operating: a bottle may move more slowly than the belt, and a stopped bottle does not necessarily mean the belt has stopped. This prototype combines object tracking and independent belt motion measurement to monitor both. The current model detects the COCO `bottle` class; it does not distinguish plastic from glass or support arbitrary products.

## Key Features

- **Bottle detection and tracking:** YOLO11n identifies bottles and ByteTrack assigns tracking IDs so their movement can be followed across frames.
- **Directional counting:** Counts confirmed crossings of a configurable virtual line. Observations on both sides of the line and a small buffer around it help reduce duplicate counts and false counts caused by jitter. Reverse and uncertain crossings are recorded separately.
- **Individual bottle speed:** Estimates each bottle's velocity along the conveyor from its tracked position and video timestamps, using a short history of observations to smooth the measurement.
- **Independent belt speed:** Measures visible belt texture using Lucas–Kanade optical flow, with phase correlation as a fallback. Detected bottle regions are masked so the measurement does not simply follow the bottles. Unreliable estimates are reported as `UNKNOWN` instead of zero.
- **Relative speed:** Compares bottle velocity with belt velocity when both measurements are fresh and compatible. For example, a bottle moving at 60 px/s on a belt moving at 70 px/s has a relative velocity of −10 px/s.
- **Camera calibration:** Supports pixel-based measurements (`px/s`), approximate two-point calibration and four-point perspective calibration for belt-plane measurements (`cm/s`).
- **Monitoring and reporting:** Supports optional adaptive lighting correction, video files, webcam and RTSP inputs, annotated video output and separate count, frame and speed logs.

## System Architecture

```text
Video file / Webcam / RTSP --> Frame reader + timestamps
                                 |
                 +---------------+---------------+
                 v                               v
          Color frames                     Original grayscale
                 |                               |
       Optional lighting correction              |
                 |                               |
         YOLO11n + ByteTrack                     |
                 |                               |
           Tracked bottles                       |
                 +--> Bottle masks ------------->+--> Belt speed
                 +--> Directional counter ------------> Count events
                 +--> Bottle speed estimator ---------> Bottle speed

Calibration (optional) --> Both speed estimators
Bottle speed + Belt speed --> Relative speed
Count events + Bottle, belt and relative speeds
                 --> Annotated preview / MP4 + measurement logs
```

Bottle velocity uses the estimated bottom-center contact point of the tracked box. Relative speed is available only when both speed measurements have compatible timing, direction, units and calibration.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13.5 | Application logic and command-line interface |
| OpenCV | Video input, image processing, optical flow, calibration and visualization |
| YOLO11n and ByteTrack | Object detection and tracking |
| PyTorch | Default CPU inference backend |
| NumPy | Numerical calculations and motion estimation |
| ONNX and ONNX Runtime | Optional model export and CPU inference benchmarking |
| Pytest | Automated unit and integration testing |

The recorded benchmarks used Windows 11, an AMD Ryzen 5 5600H processor, approximately 5.86 GB usable RAM and four CPU threads. Exact dependency versions are maintained in [requirements.txt](requirements.txt), [requirements-dev.txt](requirements-dev.txt) and [requirements-onnx.txt](requirements-onnx.txt).

## Getting Started

Run the following commands in Windows PowerShell using Python 3.13.5.

### Step 1: Clone the repository

```powershell
git clone https://github.com/MKCodeMaker/Industrial-conveyor-vision.git
cd Industrial-conveyor-vision
```

Repository access is required if it is private.

### Step 2: Create a virtual environment

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell activation is unavailable, use `.\.venv\Scripts\python.exe` instead of `python` in the remaining commands.

### Step 3: Install dependencies

```powershell
python -m pip install -r requirements-dev.txt
python -m pip check
```

ONNX dependencies are optional for normal PyTorch execution; install them for ONNX export and the full test suite.

### Step 4: Download the pretrained model

```powershell
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

This downloads the official pretrained weights if they are missing. Model weights are excluded from Git.

### Step 5: Prepare input footage

```powershell
New-Item -ItemType Directory -Force data
```

Copy the original authorized development video into `data/` as `conveyor.mp4` to reproduce the recorded results. The video is not included in the repository; creating the directory does not download it. You can also use your own authorized footage, but its camera geometry and evaluation references must be configured separately.

## Usage

The following commands use the original development video. Before running without calibration, move any unrelated local `calibration.json` to a safe location outside the workspace, because the application automatically loads that file when present.

Choose one of the following modes:

```powershell
# Watch the monitoring window
python main.py --source data/conveyor.mp4 --imgsz 480 --threads 4

# Watch and save the annotated video
python main.py --source data/conveyor.mp4 --imgsz 480 --threads 4 --out output/demo_live.mp4 --log output/logs/demo_live.jsonl

# Save the video without opening a window
python main.py --source data/conveyor.mp4 --imgsz 480 --threads 4 --out output/demo_offline.mp4 --log output/logs/demo_offline.jsonl --no-display

# Run without display or video encoding
python main.py --source data/conveyor.mp4 --imgsz 480 --threads 4 --log output/logs/demo_headless.jsonl --no-display
```

Press `Q` or `Esc` to close the preview. The preview is not guaranteed to play at the source frame rate.

Use a new output filename and log prefix for each run to avoid overwriting earlier results. Run `python main.py --help` for all options.

For a different video or camera, configure the bottle tracking area, visible belt area, counting line and direction. The default geometry is specific to the development clip. Start with the default inference size of 640 on new footage. `--imgsz` changes model inference size, while `--target-width` changes the processed frame geometry and must match calibration.

See the [Camera Setup and Calibration Guide](docs/usage/CAMERA_SETUP.md) for webcam/RTSP usage, region selection, calibration commands and physical speed measurements.

### Understanding the Output

| Display indicator | Meaning |
|---|---|
| `COUNT` | Total confirmed forward crossings |
| `ID` / `*` / `[P]` | Tracking ID / counted-track marker / predicted track |
| `UNCERTAIN` / `REV` | Recent unresolved events / reverse crossing count |
| `BELT` | Belt velocity and state: `MOVING`, `SLOW`, `STOPPED` or `UNKNOWN` |
| `rel` | Signed bottle velocity relative to belt velocity |
| `UNK` / `UNKNOWN` | Reliable speed measurement unavailable |
| `HELD` / `STALE` / `~` | Retained value / outdated estimate / approximate calibration |
| `CALIB` | Active calibration mode |
| `FPS` / `LAT` | Running end-to-end throughput / previous completed frame latency (first frame uses processing-only estimate) |
| `DROP` / `AGE` | Reported dropped frames / live frame age when available |

The magenta line marks the counting boundary and its direction. Yellow boxes normally indicate observed, uncounted bottles; green indicates counted tracks. Grey generally indicates non-observed tracks and orange indicates stale speed. Use the `*` marker to identify counted tracks because measurement status can override box colors.

The offline recording command creates the following files:

| File | Contents |
|---|---|
| `output/demo_offline.mp4` | Annotated monitoring video |
| `output/logs/demo_offline_count_events.jsonl` | Crossing events, IDs, timestamps and counting status |
| `output/logs/demo_offline_telemetry.jsonl` | Per-frame belt measurements, counts and performance |
| `output/logs/demo_offline_speed_telemetry.jsonl` | Per-track speed, units, confidence, measurement age and relative speed |

Logs can also be saved as CSV using `--log-format csv`. The exported video uses a fixed declared frame rate; measurement timestamps in the logs should be used for time-sensitive analysis.

## Performance and Evaluation

The following results were recorded on the original synthetic development clip: 2,160 frames, 90 seconds at 24 FPS, processed at 640 × 360 pixels on the CPU. They are not results from a real production line.

| Metric | Recorded result |
|---|---:|
| Matched forward crossings | 71 / 71 |
| Missed / false positive crossings | 0 / 0 |
| Counting precision / recall | 100% / 100% |
| False counts during the annotated stop | 0 |
| Automated tests | 97 passed, 3 ONNX export warnings |
| Best observed headless end-to-end FPS (`imgsz=480`) | 25.84 |
| Best observed MP4-encoded end-to-end FPS (`imgsz=480`) | 22.42 |
| Fresh bottle speed coverage (per-track records) | 98.72% |
| Fresh belt speed coverage (frames) | 53.66% (1,159 / 2,160) |
| Relative speed coverage (per-track records) | 48.07% |

Crossing matches use the independently constructed reference annotations and a time tolerance of −0.10 to +1.25 seconds. The mean signed delay was +0.328 seconds (maximum absolute offset: 1.1458 seconds). Speed coverage describes how often a measurement was available, not its accuracy. The development clip has no independent speed ground truth; speed error is therefore unavailable.

### Inference size comparison

| Model inference size | Matched crossings | Missed crossings | Headless end-to-end FPS |
|---:|---:|---:|---:|
| 640 | 71 / 71 | 0 | 20.01 |
| 480 | 71 / 71 | 0 | 25.84 |
| 320 | 66 / 71 | 5 | 31.08 |

Size 480 gave the best tested balance between throughput and counting on the development video. PyTorch also outperformed FP32 ONNX Runtime at size 640 on this CPU (19.79 vs. 15.96 headless FPS), so PyTorch remains the default backend. Recorded size-480 runs varied from 11.66–25.84 FPS headless and 16.34–22.42 FPS with encoding; sustained 24 FPS with encoding has not been demonstrated.

### Reproduce the evaluation

```powershell
# Full automated test suite (requires local yolo11n.pt)
python -m pip install -r requirements-onnx.txt
python -m pytest -v

# Evaluate counting and speed using the original video and synthetic fixtures
python evaluate.py --manifest ground_truth.json --imgsz 640 --sweep-imgsz 640 480 320 --threads 4 --warmup-frames 20 --out output/reproduced_evaluation.json

# Optional: export and compare inference backends
python export_model.py --weights yolo11n.pt --out yolo11n.onnx --imgsz 640 --threads 4
python export_model.py --benchmark --weights yolo11n.pt --out yolo11n.onnx --source data/conveyor.mp4 --imgsz 640 --threads 4 --warmup-frames 20 --repeats 2 --gt-json counting_ground_truth.json --out-json output/reproduced_backend_benchmark.json
```

Without local model weights, the ONNX integration test is skipped. With weights present, that test requires the ONNX dependencies. The evaluation and benchmark commands require the original development footage; a different clip needs its own reference annotations. Synthetic fixtures use supplied tracks to test measurement logic separately from model detection.

For detailed evidence, see [counting evaluation](docs/evaluation/STAGE4_EVALUATION.md), [backend benchmark](docs/evaluation/STAGE9_EVALUATION.md), [inference size evaluation](docs/evaluation/STAGE10_EVALUATION.md), [external reference support](docs/evaluation/STAGE10_1_EVALUATION.md) and [final validation](docs/evaluation/STAGE11_FINAL_VALIDATION.md).

## Limitations

- Real factory footage, live camera behavior and physical speed accuracy in `cm/s` still need independent validation.
- Touching, transparent or occluded bottles can cause detection or tracking errors. The system does not estimate missing bottle counts from box area.
- The original clip has a narrow visible belt strip; obscured or untextured surfaces can produce unknown speeds rather than reliable measurements.
- Physical speed estimates depend on valid camera calibration and the approximate bottle contact point. Viewpoint changes may invalidate calibration, and CPU throughput varies across runs.

Further work should focus on real factory testing, independent speed references and improvements based on measured failure cases before considering production deployment.

## Project Structure

```text
Industrial-conveyor-vision/
├── main.py                  # Application pipeline
├── config.py                # Settings and CLI arguments
├── models.py                # Shared data structures
├── video_io.py              # Video input and timestamps
├── preprocess.py            # Lighting correction
├── detector.py              # YOLO11n + ByteTrack
├── tracker.yaml             # Tracking settings
├── counter.py               # Directional counting
├── speed.py                 # Bottle velocity
├── belt_speed.py            # Independent belt velocity
├── calibration.py           # Camera calibration
├── overlay.py               # Monitoring display
├── evaluate.py              # Evaluation and tuning
├── export_model.py          # Model export and benchmarking
├── ground_truth.json        # Evaluation manifest
├── counting_ground_truth.json # Reference crossings
├── verify_counting.py       # Counting verification
├── verify_bottle_speed.py   # Bottle speed verification
├── verify_belt_speed.py     # Belt speed verification
├── docs/
│   ├── development/         # Supporting development records
│   ├── evaluation/          # Detailed evaluation reports
│   └── usage/
│       └── CAMERA_SETUP.md
├── tests/                   # Automated tests
├── output/                  # Generated results (local)
│   └── .gitkeep
├── requirements.txt
├── requirements-dev.txt
├── requirements-onnx.txt
├── pyrightconfig.json
├── .gitignore
└── README.md
```

The input `data/` directory, model weights, virtual environment and generated artifacts are kept locally. The tracked `output/.gitkeep` preserves the output directory in a fresh clone.

## License and Disclosure

The project uses synthetic footage and test fixtures, and AI coding assistance was used during development. Review the applicable Ultralytics AGPL-3.0 or Enterprise licensing terms for YOLO11n and its weights, along with the licenses of other dependencies, before redistribution or commercial use. See [development and licensing disclosure](docs/development/DISCLOSURE.md) for details.
