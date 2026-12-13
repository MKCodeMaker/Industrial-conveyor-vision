# Stage 8 Evaluation Report — Integrated Pipeline and Overlay

> **Validation & Timing Notice:** End-to-end validation below was run on `data/conveyor.mp4` (`2,160` synthetic frames, `640x360`, uncalibrated `px/s`). Physical `cm/s` speed MAE/RMSE remains **`N/A`** until calibrated real factory footage is evaluated in Stage 10. When writing `--out` video, OpenCV `VideoWriter` uses fixed `source.declared_fps`, while exact source PTS timestamps and live frame ages are recorded in the telemetry log.

---

## 1. Integrated Pipeline & Stage 7 Review Corrections

### Stage 8 Application & Overlay Modules
- **`main.py`**: Orchestrates `FrameSource -> LightingNormalizer -> BottleDetectorTracker -> BeltSpeedEstimator -> LineCounter + BottleSpeedEstimator -> Incremental Dual Logs & Overlay/VideoWriter`.
  - Supports `--source`, `--out`, `--no-display`, `--calib`, `--log` (`--log-dir`, `--log-format`), `--belt-roi`, `--bottle-roi`, `--line`, `--direction`, `--target-width`, `--weights`, `--conf`, `--iou`, `--tracker`, `--threads`, `--lighting-norm` / `--no-lighting-norm`.
  - Streams count events and per-frame telemetry into **separate incremental files** (`jsonl` or `csv`) with bounded memory, explicit `--out == --source` overwrite protection, strict failure on explicit invalid/missing `--calib` (uncalibrated `px/s` when `--calib` is omitted and no `calibration.json` exists), RTSP credential redaction, and graceful shutdown (`EOF`, `Esc`/`Q`, `Ctrl-C`).
- **`overlay.py`**: Implements `draw_overlay()` rendering configurable ROIs, accepted flow vectors, virtual counting line + dead zone, per-bottle boxes and `ID`/`speed`/`rel:`/`UNK`/`STALE`/`HELD`/`~` approx labels, plus top HUD telemetry (`COUNT`, `UNCERTAIN`, `REV`, `CALIB`, `BELT`, `FPS`, `LAT`, `DROP`, `AGE`, `[CLAHE:ON]`, and calibration invalidation warnings).

### Stage 7 Code-Review Corrections Included
- **Strict relative-speed guard (`speed.py`)**: `_compute_relative_speed()` requires finite valid `belt_estimate.timestamp` within `stale_after_seconds`, exact `calibration_id` match (`None` rejected), aligned axis (`>= 0.99`), matching units, and resets/invalidates calibrated `cm/s` estimates without changing units if camera motion invalidates calibration.
- **Conservative camera-motion detection (`belt_speed.py`, `models.py`)**: Added `_detect_camera_motion()` tracking static features strictly outside dilated `belt_polygon | belt_surface_roi | padded boxes`; requires `min_static_features=8`, `inlier_ratio >= 0.60`, tight radial MAD spread (`<= 1.2 px`), and shift `>= 2.5 px` before flagging `camera_motion_detected` and `calibration_invalidated`.
- **Full LK patch & pyramid support exclusion (`belt_speed.py`)**: Erodes both previous and current unoccluded masks by `(lk_win_size // 2) * (1 << lk_max_level)` so LK corners and tracked endpoints never straddle stationary rails or occluded bottle edges across pyramid levels.
- **Periodic-texture ambiguity rejection (`belt_speed.py`)**: Enforces self- and cross-normalized template correlation peak-ratio checks (`TM_CCOEFF_NORMED`) around shifted interior strips to reject ambiguous periodic patterns (`"phase_periodic_ambiguous"`).

---

## 2. Reproducible Commands

```powershell
# 1. Dependency consistency and full test suite (Stages 1-8)
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -v

# 2. Full integrated headless pipeline verification on conveyor.mp4
.\.venv\Scripts\python.exe main.py --source data/conveyor.mp4 --out output/stage8_demo.mp4 --log output/logs/stage8_run.jsonl --no-display
```

---

## 3. Actual Test & Full-Video Results

- **Dependency & Automated Suite**:
  - `.\.venv\Scripts\python.exe -m pip check` → `No broken requirements found.`
  - `.\.venv\Scripts\python.exe -m pytest -v` → **`87 passed`** (`0` failed, `0` skipped), covering 12 belt-speed tests (including pyramid support, periodic rejection, and camera-motion invalidation regressions), 11 bottle-speed tests (including missing timestamp/calibration ID guards), 5 end-to-end pipeline integration tests (`tests/test_pipeline_integration.py` — mocked detector + VideoWriter + JSONL logs, mocked live RTSP reconnect/redaction/drops + CSV + Ctrl-C cleanup, overwrite & missing-calib errors, overlay badges, CLI flags), and all 59 prior Stage 1–5 tests.
- **Full `data/conveyor.mp4` Pipeline Run (`2,160` frames, `640x360`, CPU baseline)**:
  - **Counting vs. `counting_ground_truth.json`**: `confirmed_count = 71`, `uncertain_count = 0`, `reverse_count = 0`, `matched_tp = 71`, `missed_fn = 0`, `duplicate_or_fp = 0`, `precision = 1.0`, `recall = 1.0`, `false_counts_during_stop = 0`, `mean_signed_delay_sec = 0.328 s`, `max_abs_offset_sec = 1.1458 s`.
  - **Units & Safety Telemetry**: `calibration_mode = "uncalibrated"`, consistent **`px/s`** across `2,160 / 2,160` frames, `camera_motion_false_alerts = 0`, `calibration_invalidated = false`, `dropped_frames = 0`.
  - **Fresh vs. Held Coverage**:
    - Belt speed fresh valid: **`1,172 / 2,160` (`54.26%`)** (`710 moving`, `222 slow`, `240 stopped`; `0` held estimates); **`988 / 2,160` (`45.74%`) `unknown`**.
    - Bottle speed fresh valid/stationary: **`18,345 / 18,582` (`98.72%`)** (`0` held observations; remaining `237` are initial warmup frames).
    - Relative bottle-to-belt speed valid: **`9,042 / 18,582` (`48.66%`)**.
  - **Throughput & Latency**: End-to-end avg **`51.69 ms`**, p95 **`55.34 ms`**, throughput **`18.4 FPS`** (including overlay rendering, MP4 encoding, and incremental dual JSONL writes).
  - **Output Integrity**: Verified `output/stage8_demo.mp4` (`2,160` frames, `360x640x3`, `29.89 MB`), `output/logs/stage8_run_count_events.jsonl` (`71` rows), `output/logs/stage8_run_telemetry.jsonl` (`2,160` rows), and inspected representative overlay frame `output/stage8_demo_frame.png`.

---

## 4. Known Limitations

1. **Narrow belt strip coverage (`54.26%` valid / `45.74%` `UNKNOWN`)**: Because `data/conveyor.mp4` shows only a `~13.7 px` side-view belt strip, full LK pyramid support erosion prevents `lk_flow` (`0` frames), leaving phase correlation (`54.26%`) when `>= 48 px` horizontal clear strip exists and honest `UNKNOWN` (`45.74%`) during crowded intervals. Custom camera setups should supply `--belt-roi` and `--bottle-roi`.
2. **Fixed container output rate**: Output MP4 playback uses constant `declared_fps`; variable live timing and frame age live strictly in telemetry logs.
3. **Synthetic calibration boundary & PyTorch baseline**: `data/conveyor.mp4` lacks real physical measurements (`cm/s` unvalidated until Stage 10). Stage 8 uses the CPU PyTorch `.pt` YOLO11n model prior to Stage 9 ONNX export/benchmarking.
