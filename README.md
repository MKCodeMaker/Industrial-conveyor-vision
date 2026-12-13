# Industrial Conveyor Vision System

A computer vision prototype that monitors a conveyor belt using a single camera. It detects and tracks bottles, counts confirmed forward crossings, and independently estimates the speed of each bottle and the conveyor surface.

The system is designed for CPU-based processing, reliable measurement and clear visual monitoring.

**Current status:** Validated on synthetic conveyor footage and controlled test fixtures. Genuine factory testing and physical speed validation are still pending. The current detector supports bottles, not all industrial products.

## 1. What problem does this solve?

Conveyors move products between different stages of manufacturing and packaging. Monitoring these products manually can make it difficult to keep an accurate count or identify changes in movement.

The system answers three questions from a single video source:

- How many bottles have crossed a defined point on the conveyor?
- How fast is each tracked bottle moving along the conveyor?
- How fast is the conveyor surface moving, independently of the bottles?

Measuring bottle speed and belt speed separately also makes it possible to identify differences in their motion. A camera is sufficient for image-based measurements; real-world speed in centimeters per second additionally requires measured calibration.

## 2. Results at a glance

The original synthetic development clip contains 2,160 frames (90 seconds at 24 FPS). It was processed at 640 × 360 pixels using YOLO11n and ByteTrack on a CPU.

| Metric | Recorded result |
|---|---:|
| Reference forward crossings | 71 |
| Correctly matched crossings | 71 |
| Missed / false positive crossings | 0 / 0 |
| Counting precision / recall | 100% / 100% |
| False counts during the annotated stop | 0 |
| Automated test suite | 97 passed, 3 ONNX export warnings |
| Best observed headless end-to-end throughput at `imgsz=480` | 25.84 FPS |
| Best observed MP4-encoded throughput at `imgsz=480` | 22.42 FPS |

Crossings were matched against independently constructed kymograph reference annotations using an asymmetric time tolerance of −0.10 to +1.25 seconds. The mean signed crossing delay was +0.328 seconds and the maximum absolute offset was 1.1458 seconds. These numbers describe this development clip, not guaranteed industrial accuracy.

See [counting validation](docs/evaluation/STAGE4_EVALUATION.md), [performance evaluation](docs/evaluation/STAGE10_EVALUATION.md) and [final validation](docs/evaluation/STAGE11_FINAL_VALIDATION.md) for details.

## 3. How the system works

```text
Video file / Webcam / RTSP
            |
      Frame reader + timestamps
            |
       +----+---------------------------+
       |                                |
  Optional lighting                Original grayscale
  normalization                    belt image
       |                                |
  YOLO11n + ByteTrack ---- tracks ----> Belt speed estimator
       |                                |
       +--> Directional counter ------> Count events
       |                                | Independent belt speed
       +--> Bottle speed estimator <----+
                  |                     |
                  | Bottle and relative speed
                  v                     v
        Overlay and logs (including counts)
```

Calibration is shared by the speed estimators when a valid camera-specific calibration is available.

### Bottle detection and tracking

YOLO11n detects the COCO bottle class (class 39). ByteTrack assigns tracking IDs and associates detections across frames. A tracking ID is not a guarantee of perfect physical identity; occlusion and missed detections can still cause tracking errors.

### Directional counting

The counting line is a virtual boundary. A detection does not automatically increase the count. The counter requires observed positions on both sides of the finite line, sufficient movement beyond a small buffer (dead zone), and a valid forward crossing. It rejects downstream-born tracks for forward counting and records reverse or unresolved events separately. It uses conservative identity reconciliation to reduce duplicates when a track ID changes.

### Individual bottle speed

The estimator uses the tracked bottle's contact point (normally the bottom center of its bounding box) and source timestamps to estimate signed velocity along the belt. A short history of observed positions is used for linear regression and smoothing. Stop/restart rules, outlier rejection and stale-measurement handling reduce unstable estimates.

### Independent belt speed

The belt estimator measures movement of the visible belt surface in the original grayscale frames. It masks detected bottle regions in consecutive frames and uses Lucas–Kanade optical flow to follow surface texture. Phase correlation is a fallback when suitable optical-flow measurements are unavailable. Quality checks reject unreliable estimates; missing evidence produces `UNKNOWN`, not a false zero speed.

### Relative speed and operating conditions

`Relative speed = Bottle velocity − Belt velocity` along the configured belt direction.

For example, 60 px/s minus 70 px/s gives −10 px/s. The bottle is moving more slowly than the belt in that example. This is reported only when the two measurements are fresh and have compatible units, direction and calibration.

The pipeline also supports optional adaptive lighting normalization (CLAHE), stop/slow/restart states, stream discontinuities, bounded live buffering, and detection of certain camera movements that invalidate calibration. These features are not guarantees of reliable operation under every factory condition.

## 4. Technology stack and environment

| Technology | Responsibility |
|---|---|
| Python | Application and measurement logic |
| OpenCV | Video input, image processing, optical flow, calibration and display |
| YOLO11n + ByteTrack | Bottle detection and multi-object tracking |
| PyTorch | Default inference backend |
| NumPy | Numerical calculations |
| ONNX / ONNX Runtime | Optional model export and alternative CPU inference |
| PyYAML | Tracker configuration |
| Pytest | Automated tests |

Recorded test environment: Windows 11, Python 3.13.5, AMD Ryzen 5 5600H, CPU inference, approximately 5.86 GB usable system memory and four CPU worker threads for the reported benchmarks.

The exact tested dependency pins are in [requirements.txt](requirements.txt), [requirements-dev.txt](requirements-dev.txt) and [requirements-onnx.txt](requirements-onnx.txt). Installation on other Python versions, operating systems or package mirrors has not been independently validated.

## 5. Installation — Windows PowerShell

### Step 1: Clone the repository

Access to the repository is required while it is private.

```powershell
git clone https://github.com/MKCodeMaker/Industrial-conveyor-vision.git
cd Industrial-conveyor-vision
```

### Step 2: Create and activate the Python environment

Use the tested Python version (3.13.5).

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is unavailable, run the environment directly with `.\.venv\Scripts\python.exe` in place of `python` in the following commands.

### Step 3: Install dependencies

```powershell
python -m pip install -r requirements-dev.txt
python -m pip check
```

The development requirements include the runtime packages and pytest. ONNX is optional for ordinary PyTorch execution.

### Step 4: Prepare footage

```powershell
New-Item -ItemType Directory -Force data
```

Restore the original authorized synthetic clip as `data/conveyor.mp4` to reproduce the documented results. Raw footage is deliberately excluded from Git. A different video can be processed, but the default geometry and original reference annotations may not apply to it.

### Step 5: Download model weights

```powershell
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

This downloads the official pretrained model if it is missing. The weights are excluded from Git. Internet access may be needed for initial downloads. Review Ultralytics licensing before use. The full ONNX integration test also requires the optional dependencies in Section 10.

## 6. Run the monitoring system

Before the first uncalibrated run, check whether a local `calibration.json` exists. The application automatically tries to load this file when present. Move an unrelated calibration to a safe location outside the workspace. Do not delete valid measurement evidence. The original development clip is uncalibrated.

The following examples assume the original development clip and its default camera geometry. Commands use different output prefixes to avoid overwriting earlier results. Choose another unused prefix before repeating a run.

### Option A: Watch the processing window

```powershell
python main.py --source data/conveyor.mp4 --imgsz 480 --threads 4
```

The OpenCV window displays processed frames, tracking IDs, counts and speed estimates. Press `Q` or `Esc` to exit. Processing a file is not guaranteed to occur at its original playback speed.

### Option B: Watch and save the annotated video

```powershell
python main.py --source data/conveyor.mp4 --imgsz 480 --threads 4 --out output/demo_live.mp4 --log output/logs/demo_live.jsonl
```

### Option C: Generate an annotated video without opening a window

```powershell
python main.py --source data/conveyor.mp4 --imgsz 480 --threads 4 --out output/demo_offline.mp4 --log output/logs/demo_offline.jsonl --no-display
```

### Option D: Process without video rendering or encoding

```powershell
python main.py --source data/conveyor.mp4 --imgsz 480 --threads 4 --log output/logs/demo_headless.jsonl --no-display
```

This still records measurement logs and is useful for benchmarking.

To list all supported arguments:

```powershell
python main.py --help
```

The default inference size is 640. The 480 setting is recommended for the original development clip, not yet for every camera. `--imgsz` controls model inference size; `--target-width` controls the processed frame geometry and must match calibration.

## 7. Understand the visual output and logs

| Display | Meaning |
|---|---|
| `COUNT` | Cumulative confirmed forward crossings |
| `ID` / `*` | Tracking ID / counted-track marker |
| `[P]` | Predicted rather than observed track |
| `UNCERTAIN` | Recent unresolved events displayed in the overlay; consult the logs or final summary for cumulative totals |
| `REV` | Reverse crossing count |
| `BELT` | Independent belt velocity and state (`MOVING`, `SLOW`, `STOPPED`, `UNKNOWN`) |
| `rel` | Signed bottle velocity relative to the belt |
| `CALIB` | Calibration mode |
| `UNK` / `UNKNOWN` | Reliable bottle / belt speed unavailable |
| `HELD` / `STALE` | Retained previous value / no longer sufficiently fresh |
| `~` | Approximate two-point calibrated speed |
| `FPS` / `LAT` | Running end-to-end throughput / latency of the previous completed frame, including output work when active (initial frame uses a processing-only estimate) |
| `DROP` | Dropped frames reported by the reader |
| `AGE` | Live frame age when available |

Visual indicators: observed uncounted bottles normally have yellow boxes; counted tracks normally have green boxes. Grey generally indicates non-observed tracks, and orange indicates stale speed. Speed status can override the box color, so use the `*` marker to identify a counted track. The magenta line and arrow mark the counting boundary and direction, thin orange lines mark the dead zone, the slate-blue polygon marks the bottle tracking area, and the cyan polygon marks the belt surface ROI.

A counted bottle is a bottle with a confirmed count event; the counting line is the fixed virtual boundary used to decide when that event occurs.

For Option B, the generated files are:

```text
output/
├── demo_live.mp4
└── logs/
    ├── demo_live_count_events.jsonl
    ├── demo_live_telemetry.jsonl
    └── demo_live_speed_telemetry.jsonl
```

| File | Contents |
|---|---|
| Annotated MP4 | Visual monitoring results |
| Count events | Event ID, session ID, track ID, crossing timestamp, status, reason and totals |
| Frame telemetry | Belt measurement, counting totals, frame timing, dropped frames and performance |
| Speed telemetry | Per-track speed, units, status, confidence, measurement age and relative speed |

Add `--log-format csv` for CSV logs. The application writes output files incrementally and uses write mode, so reusing a prefix can overwrite previous results. The saved MP4 uses a fixed declared frame rate; use the timestamps in the logs for time-sensitive analysis.

## 8. Configure a new factory camera or video

### Step 1: Select suitable footage

Use an authorized video or camera with a stable viewpoint, clear bottles, adequate lighting, limited motion blur and a broad, textured belt surface. Keep stationary rails and background outside the belt measurement area. A wider unobstructed region is preferable to the narrow 13.7-pixel strip used by the synthetic clip.

### Step 2: Configure the measurement areas

ROI means region of interest. Image coordinates are normalized from 0 to 1: `(0, 0)` is the top-left corner and `(1, 1)` represents the bottom-right boundary. To convert a pixel point, divide its x coordinate by the processed width and y coordinate by the processed height.

| Argument | Purpose |
|---|---|
| `--bottle-roi` | Four ordered polygon vertices for bottle tracking/counting |
| `--belt-roi` | Four ordered polygon vertices covering visible moving belt texture |
| `--line` | Two endpoints of the counting line |
| `--direction` | Forward vector (e.g. `1 0` for left to right, `-1 0` for right to left) |
| `--target-width` | Processed frame width; default 640 |
| `--lighting-norm` | Enable optional adaptive lighting normalization (off by default) |

Example only: place a new video in `data/factory.mp4`. The coordinates below illustrate a left-to-right view and must be replaced with measured geometry for the actual camera.

```powershell
python main.py --source data/factory.mp4 --imgsz 640 --threads 4 --target-width 640 --bottle-roi 0.05 0.2 0.95 0.2 0.95 0.8 0.05 0.8 --belt-roi 0.1 0.6 0.9 0.6 0.9 0.78 0.1 0.78 --line 0.5 0.2 0.5 0.8 --direction 1 0 --log output/logs/factory_initial.jsonl
```

Start with 640 inference and verify detection, line crossing and belt coverage before experimenting with 480. The sample coordinates are not universal settings.

### Step 3: Use a live source when required

Replace the `--source` argument in the configured command with `--source 0` for webcam index 0, or with `--source "rtsp://camera-host/stream"` for an authorized RTSP source. Use the actual camera URL locally; never commit credentials or private camera addresses. Configure geometry and calibration for that camera, not the original video. Live backend buffering, dropped frames and reconnect behavior need testing on the actual camera.

### Step 4: Calibrate physical speed (optional)

Without calibration, the reported speed is in pixels per second (`px/s`), not a physical distance. Use the four-point homography tool to estimate speed in centimeters per second (`cm/s`) on the belt plane.

Measure a physical rectangle on the belt surface. Click its four corners in order around the perimeter:

```text
   P1 ---------> P2   forward / measured length
    |            |
    |            |    measured width
   P4 ----------- P3
```

The first edge P1→P2 defines positive belt travel; P2→P3 defines the width. All four points must be on the same physical plane. The tool displays points as P1–P4; the internal implementation indexes them P0–P3.

Run the interactive tool (enter actual length and width when prompted):

```powershell
python calibration.py --source data/factory.mp4 --target-width 640 --mode homography_4pt --out factory_calibration.json --preview-out output/factory_calib_grid.png --rectified-out output/factory_calib_rect.png
```

Select points, press lowercase `c` or Enter to confirm, review the grid, then press lowercase `s` or Enter to save. Press lowercase `r` to reset or `q`/Esc to cancel. You may also supply actual measured dimensions with `--length-cm` and `--width-cm`.

For a calibrated run, repeat the full camera-specific command in Step 2 and add `--calib factory_calibration.json` (use a new output/log prefix). Keep the source identity, processed width and camera viewpoint consistent. For private camera-specific calibration files, keep them outside version control; the default `calibration.json` is ignored, but check custom filenames before staging.

The two-point alternative uses one measured segment aligned with travel:

```powershell
python calibration.py --source data/factory.mp4 --target-width 640 --mode scale_2pt_approx --out factory_calibration_approx.json
```

Enter the actual distance when requested. This is an approximate scale, especially for angled cameras. A homography does not eliminate errors from bottle height, lens distortion or poor contact-point estimates. The calibration loader also checks source, frame size and a scene fingerprint; changed image content can trigger rejection even without actual camera movement. Revalidate the setup rather than bypassing these checks.

### Step 5: Validate using independent references

Manually annotate actual crossings and stop intervals. Compare physical speed to an independent, synchronized measurement (e.g. a tachometer for belt speed and measured distance/time for bottles). Create a new manifest entry using the template in [ground_truth.json](ground_truth.json), with the correct source, geometry, calibration and references. Do not reuse the original synthetic ground truth. See [external reference format](docs/evaluation/STAGE10_1_EVALUATION.md).

## 9. Performance and measurement reliability

### Inference backend comparison

Recorded CPU benchmark at inference size 640, four threads, two repeats:

| Backend | Headless E2E FPS | MP4-encoded E2E FPS | Matched crossings |
|---|---:|---:|---:|
| PyTorch | 19.79 | 19.14 | 71/71 |
| FP32 ONNX Runtime | 15.96 | 14.54 | 71/71 |

PyTorch remains the default because it was faster on the tested CPU. The backends agreed within approximately 0.001 px/s in median frame bottle velocity; this is agreement, not independently measured speed accuracy.

### Inference size comparison

Recorded Stage 10 warmed headless sweep at fixed 640 × 360 processing geometry:

| Inference size | End-to-end FPS | Matched crossings | Missed |
|---|---:|---:|---:|
| 640 | 20.01 | 71/71 | 0 |
| 480 | 25.84 | 71/71 | 0 |
| 320 | 31.08 | 66/71 | 5 |

480 gave the best tested balance of speed and counting performance on the original clip. 320 was faster but missed five crossings. The repository default remains 640 for unfamiliar footage. Across recorded 480 runs, headless throughput varied from 11.66 to 25.84 FPS and MP4-encoded throughput from 16.34 to 22.42 FPS. Sustained 24 FPS with encoding is not established.

### Speed measurement coverage (`imgsz=480`)

| Measurement | Recorded fresh coverage |
|---|---:|
| Bottle speed (per-track records) | 98.72% |
| Belt speed (video frames) | 53.66% (1,159/2,160) |
| Relative speed (per-track records) | 48.07% |

Coverage measures availability, not accuracy. The remaining 1,001 belt frames had unknown measurements. The narrow visible belt strip and occlusion limit reliable belt measurements; no Lucas–Kanade results were obtained on the original clip, and the valid belt measurements used phase correlation. The recorded median bottle velocity was 66.667 px/s, but independent speed error (MAE/RMSE) is unavailable for this clip.

Controlled synthetic fixtures with supplied tracks test measurement logic separately from YOLO detection. The wide textured fixture achieved 98.82% fresh belt coverage and belt MAE/RMSE of 0.0008/0.0024 px/s. The calibrated perspective fixture achieved belt MAE/RMSE of 0.0291/0.0308 cm/s. These fixture results are not evidence of physical speed accuracy in a real factory.

Detailed evidence: [Stage 9 benchmark](docs/evaluation/STAGE9_EVALUATION.md), [Stage 10 evaluation](docs/evaluation/STAGE10_EVALUATION.md), [Stage 10.1 corrections](docs/evaluation/STAGE10_1_EVALUATION.md), [Stage 11 final validation](docs/evaluation/STAGE11_FINAL_VALIDATION.md).

## 10. Reproduce the tests and benchmarks

### Automated tests

The complete recorded suite contains 97 tests. On a fresh clone without `yolo11n.pt`, 96 tests run and the ONNX integration test is skipped. With weights present, the ONNX test attempts export and requires the optional ONNX dependencies; it is not automatically skipped when those packages are missing.

For the full suite:

```powershell
python -m pip install -r requirements-onnx.txt
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
python -m pip check
python -m pytest -v
```

Recorded result: 97 passed with three upstream TorchScript ONNX export warnings. The test suite covers configuration, video input, detection/tracking, counting, calibration, speed estimators, integration and evaluation. Passing tests does not establish real-world performance.

### Reproduce the annotated development demo

The original development video must be restored before running the command. Use an unused output prefix if retaining an existing demo.

```powershell
python main.py --source data/conveyor.mp4 --imgsz 480 --threads 4 --out output/reproduced_demo_480.mp4 --log output/logs/reproduced_demo_480.jsonl --no-display
```

The recorded final Stage 11 annotated video and its logs were kept locally: 2,160 decoded video frames, 71 count-event rows, 2,160 frame telemetry rows and 18,560 per-track speed rows. See the [final report](docs/evaluation/STAGE11_FINAL_VALIDATION.md).

### Reproduce the multi-clip evaluation

```powershell
python evaluate.py --manifest ground_truth.json --imgsz 640 --sweep-imgsz 640 480 320 --threads 4 --warmup-frames 20 --out output/reproduced_evaluation.json
```

The original development clip and its reference annotations are required. The manifest also defines deterministic synthetic fixtures; the real factory template is disabled until real footage and references are supplied.

### Optional ONNX export and backend benchmark

Install `requirements-onnx.txt` and download the local model weights first. The exporter requires existing PyTorch weights.

```powershell
python export_model.py --weights yolo11n.pt --out yolo11n.onnx --imgsz 640 --threads 4
python export_model.py --benchmark --weights yolo11n.pt --out yolo11n.onnx --source data/conveyor.mp4 --imgsz 640 --threads 4 --warmup-frames 20 --repeats 2 --gt-json stage4_kymograph_gt.json --out-json output/reproduced_backend_benchmark.json
```

The recorded ONNX export used FP32 and fixed 640 × 640 model input. The application includes a logged initialization fallback to PyTorch for certain ONNX failures; a fallback run must not be counted as a successful ONNX benchmark.

## 11. Repository structure and documentation

```text
Industrial-conveyor-vision/
├── main.py                  # Run the complete pipeline
├── config.py                # Settings and CLI arguments
├── models.py                # Shared typed data structures
├── video_io.py              # Source frames and timestamps
├── preprocess.py            # Optional lighting normalization
├── detector.py              # YOLO11n + ByteTrack
├── tracker.yaml             # Tracker thresholds
├── counter.py               # Directional crossing logic
├── speed.py                 # Individual bottle speed
├── belt_speed.py            # Independent belt speed
├── calibration.py           # Physical measurement mapping
├── overlay.py               # Annotated display
├── evaluate.py              # Evaluation and inference size sweep
├── export_model.py          # Optional ONNX export and benchmark
├── ground_truth.json        # Evaluation manifest and templates
├── stage4_kymograph_gt.json # Reference crossings for original clip
├── verify_stages_1_4.py     # Early-stage verification
├── verify_stage6.py         # Bottle speed verification
├── verify_stage7.py         # Belt speed verification
├── docs/
│   ├── development/         # Original development specification
│   └── evaluation/          # Planning and validation reports
├── tests/                   # Automated tests
├── output/                  # Local outputs; tracked placeholder
├── videos/                  # Tracked placeholder for videos
├── requirements.txt
├── requirements-dev.txt
├── requirements-onnx.txt
├── pyrightconfig.json
├── .gitignore
└── README.md
```

The local `data/` directory, `.venv/`, model weights and generated output files are intentionally not included in the tracked tree. Use Git to verify exclusions before committing new data, calibration or artifacts.

### Development record

| Stage | Scope |
|---|---|
| [0](docs/evaluation/STAGE0_PROJECT_PLANNING.md) | Planning and architecture |
| [1](docs/evaluation/STAGE1_EVALUATION.md) | Configuration and data contracts |
| [2](docs/evaluation/STAGE2_EVALUATION.md) | Video input and lighting |
| [3](docs/evaluation/STAGE3_EVALUATION.md) | Detection and tracking |
| [4](docs/evaluation/STAGE4_EVALUATION.md) | Directional counting and verification |
| [5](docs/evaluation/STAGE5_EVALUATION.md) | Perspective calibration |
| [6](docs/evaluation/STAGE6_EVALUATION.md) | Bottle speed |
| [7](docs/evaluation/STAGE7_EVALUATION.md) | Independent belt speed |
| [8](docs/evaluation/STAGE8_EVALUATION.md) | Full pipeline integration |
| [9](docs/evaluation/STAGE9_EVALUATION.md) | ONNX and CPU benchmarks |
| [10](docs/evaluation/STAGE10_EVALUATION.md) | Multi-clip evaluation and inference tuning |
| [10.1](docs/evaluation/STAGE10_1_EVALUATION.md) | External reference support and evaluation corrections |
| [11](docs/evaluation/STAGE11_FINAL_VALIDATION.md) | Final validation |

The [original development prompt pack](docs/development/Guardex_Task1_Professional_Prompt_Pack.md) is retained for reference. Early-stage reports were reconstructed retrospectively from available evidence; missing historical metrics are identified as unavailable. Historical artifacts referenced by the reports may be in the local archive rather than the current output directory.

## 12. Limitations and next steps

- Current detection is restricted to the COCO bottle class. It does not distinguish plastic from glass, or automatically support boxes and arbitrary containers.
- Transparent, touching, lying or occluded bottles may be missed or assigned incorrect IDs. Unresolved crossings are separated instead of estimating counts from bounding-box area.
- A narrow, untextured or obscured belt can produce `UNKNOWN` speed. Use a wider visible belt region when possible.
- Physical measurements require valid calibration. The bounding-box bottom center is only an approximation of the physical contact point; height and perspective can introduce error.
- Certain camera movements invalidate calibration, but not every viewpoint change can be detected reliably. Live footage also needs backend timing and reconnect validation.
- CPU throughput varies. Full-rate operation is not guaranteed on all hardware.
- Real-world counting accuracy and physical speed accuracy remain unmeasured. A lack of real labeled data is not evidence that fine-tuning is unnecessary.

Next priorities are genuine factory video validation, independent speed references, and model/camera improvements based on measured failures. Support for other product classes, hardware acceleration, multi-camera operation and a dashboard are possible future extensions, not implemented features.

## 13. Author engineering reflections

To be completed by the project author before assignment submission:

- TODO: Explain the problem breakdown and why independent belt optical-flow estimation was separated from individual bottle tracking.
- TODO: Explain the observed engineering trade-offs between PyTorch, FP32 ONNX and inference sizes 640, 480 and 320.
- TODO: Explain scenario-wise failure cases, including occlusion-related `UNKNOWN` measurements, stop dwell latency versus false stop avoidance, perspective parallax, and possible improvements.

## 14. Development context, licensing and disclosure

The Industrial Conveyor Vision System was originally developed for Guardex AI Task 1. This context is retained for traceability; the repository's project name is Industrial Conveyor Vision System.

The original development footage is synthetic, and the evaluation fixtures are synthetic. Genuine factory CCTV validation is pending. AI coding assistance was used during implementation, testing and documentation review; disclose this according to the original assignment requirements.

Review Ultralytics' applicable AGPL-3.0 or Enterprise license terms for YOLO11n and its weights before redistribution or commercial use. The project also uses OpenCV, PyTorch, NumPy, ONNX and ONNX Runtime, among other dependencies, which have their own license terms. Check the applicable licenses for the exact installed packages. This README does not grant a commercial license or establish production readiness.
