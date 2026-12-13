# Stage 0 — Project Planning & Architecture Specification

> **Retrospective Documentation Notice:** This report was prepared retrospectively during final repository cleanup based on the primary specification (`Guardex_Task1_Professional_Prompt_Pack.md`), initial repository baseline (`4f70812`), and verified environment configuration. Historical chat approval timestamps and unlogged pre-implementation terminal outputs are marked `N/A`.

---

## 1. Project Objective & Core Functional Requirements

Guardex AI Task 1 targets a single-camera, edge-friendly CPU baseline prototype for real-time plastic bottle monitoring on a conveyor belt from a fixed CCTV-style viewpoint (`<= 720p`):

1. **Directional Bottle Counting:** Count plastic bottles crossing a configurable virtual counting line in the forward direction while preventing duplicate counts, handling touching bottles/partial occlusions/ID switches, ignoring downstream-born tracks, and separating uncertain or reverse events.
2. **Individual Bottle Speed Estimation:** Estimate signed velocity along the normalized belt direction for each tracked bottle, supporting stop/slowdown/restart hysteresis and calibrated `cm/s` or fallback `px/s` units.
3. **Independent Conveyor Belt Speed Estimation:** Measure conveyor surface speed from raw unenhanced grayscale belt pixels (`raw_gray`) via optical flow / phase correlation fallback—never derived from bottle velocity—to expose `MOVING / SLOW / STOPPED / UNKNOWN` states and relative bottle-to-belt velocity.

---

## 2. Target Operating Conditions & Design Constraints

- **Product Variability:** Mixed bottle sizes, colors, clear/transparent plastic, partially filled containers, irregular spacing, clusters, and touching bottles.
- **Line Dynamics & Vision Artifacts:** Belt slowdowns, complete stops, restarts, glare, lighting shifts, shadows, temporary occlusions, and missed detections.
- **Timing & Hardware Envelope:** Windows CPU-only baseline (`AMD Ryzen 5 5600H`, `~5.85–5.86 GB` RAM budget, Python `3.13.5` `.venv`, 4 conservative worker threads); prioritize correctness, bounded memory, strict monotonic source timing, and PyTorch baseline validation prior to ONNX benchmarking.
- **Calibration & Safety Policies:**
  - Never invent counts from bounding-box area on touching bottles (`CountStatus.UNCERTAIN` instead).
  - Never invent `0` speed when signal is unavailable (`UNKNOWN` / `STALE` instead).
  - Never report physical `cm/s` without verified planar calibration (`px/s` fallback on uncalibrated clips such as `data/conveyor.mp4`).
  - Keep pure-logic modules (`models.py`, `counter.py`, `speed.py`) independent of OpenCV/YOLO imports.
  - Redact RTSP credentials before logging.

---

## 3. Staged Architecture & Development Plan

```text
  [File / Webcam / RTSP]
            |
            v
     FrameSource (video_io.py)
            |
     +------+-------------------------------+
     | (BGR frame)                          | (raw_gray unenhanced)
     v                                      v
  LightingNormalizer (preprocess.py)        |
     |                                      |
     v                                      |
  BottleDetectorTracker (detector.py)       |
     | (tracks)                             |
     +------------------+-------------------+
     |                  |
     v                  v
  LineCounter      BeltSpeedEstimator (belt_speed.py)
  (counter.py)          |
     |                  v
     |             BottleSpeedEstimator (speed.py) <--- BeltCalibration (calibration.py)
     |                  |
     +--------+---------+
              |
              v
     Overlay & Incremental Telemetry (overlay.py, main.py)
              |
              v
     ONNX Benchmark & Multi-Clip Evaluation (export_model.py, evaluate.py)
```

| Stage | Scope | Primary Deliverables |
|---|---|---|
| **1** | Project skeleton, configuration & contracts | `.gitignore`, `requirements*.txt`, `config.py`, `models.py`, stubs, tests |
| **2** | Video ingestion & adaptive lighting | `video_io.py`, `preprocess.py`, lighting preview, tests |
| **3** | Baseline detection & tracking | `detector.py`, `tracker.yaml`, geometry/track previews, tests |
| **4 & 4.1** | Directional counting & code-review fixes | `counter.py`, `stage4_kymograph_gt.json`, `verify_stages_1_4.py`, tests |
| **5** | Belt-plane perspective calibration | `calibration.py`, homography / 2-pt / `px/s` modes, tests |
| **6** | Individual bottle speed estimation | `speed.py`, `verify_stage6.py`, tests |
| **7** | Independent belt speed estimation | `belt_speed.py`, `verify_stage7.py`, tests |
| **8** | Full pipeline integration & overlay | `main.py`, `overlay.py`, `tests/test_pipeline_integration.py` |
| **9** | FP32 ONNX export & controlled benchmark | `export_model.py`, `requirements-onnx.txt`, tests |
| **10 & 10.1** | Multi-clip evaluation, external GT & `imgsz` sweep | `evaluate.py`, `ground_truth.json`, tests |
| **11** | Final documentation & submission checks | `README.md`, stage cleanup, final validation report |

---

## 4. Known Scope Boundaries Established at Planning

- **Synthetic Development Asset (`data/conveyor.mp4`):** Excluded from Git (`.gitignore` `*.mp4`); `960x540` source resized to `640x360`, `2,160` frames at `24.0 FPS`, lacking verified physical belt dimensions (`px/s` only).
- **Pre-Implementation Stage Measurements:** Standalone pre-Stage-4 terminal timing logs are `N/A` (not archived separately in the repository prior to initial commit `4f70812`).
