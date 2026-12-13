# Stage 11 Final Validation Report — Documentation, Controlled Comparison & Release Hygiene

> **Validation Boundary Notice:** All `data/conveyor.mp4` metrics below come from **synthetic conveyor footage** processed on a CPU-only baseline (`Windows 11`, Python `3.13.5`, `AMD Ryzen 5 5600H`, `5.86 GB` RAM, `4` CPU threads). Real factory CCTV footage remains unprovided and untested (`real_world_validation: pending`); physical `cm/s` accuracy on real hardware is `N/A`.

---

## 1. Stage 11 Scope Completed

- **Comprehensive Project Documentation (`README.md`):** Created and refined full user/reviewer documentation covering architecture, repository tree, fresh-clone setup (`requirements-dev.txt`, optional `requirements-onnx.txt`, legal `yolo11n.pt` download & local video rules), configuration/calibration guides, exact verified CLI commands & sample JSONL logs, Stage 9/10/10.1/11 evaluation tables, Ultralytics `AGPL-3.0` + library licensing, AI/synthetic disclosures, and three author `TODO` personal reflection placeholders.
- **Controlled Sequential `imgsz=480` Benchmarking:** Executed dedicated CPU comparisons (`threads=4`, zero concurrent jobs) on all `2,160` frames of `data/conveyor.mp4` (`640x360` processed) comparing headless vs. MP4-encoded runs and verifying demo & log integrity.

---

## 2. Controlled `imgsz=480` Performance Comparison (`data/conveyor.mp4`, 4 CPU Threads)

Sources verified on disk: `output/stage11_480_comparison.json` and `output/stage11_warmed_480_comparison.json`, alongside Stage 10 (`evaluate.py`) and Stage 10.1 (`main.py`) recorded baselines:

| Measurement Run | Mode | Warm-Up | Det p50 / p95 (ms) | Processing FPS | Render+Encode Avg (ms) | E2E p50 / p95 (ms) | E2E FPS | GT / Coverage Outcome |
|---|---|---|---:|---:|---:|---:|---:|---|
| `stage11_480` CLI Run 1 | Headless (`--no-display`) | None (unwarmed) | `53.10 / 99.14` | `12.92` | `0.01` | `75.08 / 126.79` | `11.66` | `71/71 TP`, `0` FP/FN/stop-FP; `53.66%` belt, `98.72%` bottle, `48.07%` rel |
| `stage11_480` CLI Run 2 | MP4-Encoded (`--out`) | Sequential in-proc | `27.96 / 41.42` | `26.92` | `2.69` | `42.63 / 59.87` | `22.42` | `71/71 TP`, `0` FP/FN/stop-FP; `53.66%` belt, `98.72%` bottle, `48.07%` rel |
| `stage11_warmed_480` Trial A | Headless | 20 frames in-session | `29.17 / 54.03` | `23.56` | `0.01` | `41.79 / 72.23` | `21.08` | `71/71 TP`, `0` FP/FN/stop-FP; `53.66%` belt, `98.72%` bottle, `48.07%` rel |
| `stage11_warmed_480` Trial B | MP4-Encoded | 20 frames in-session | `29.65 / 37.91` | `25.79` | `2.84` | `45.21 / 55.70` | `21.49` | `71/71 TP`, `0` FP/FN/stop-FP; `53.66%` belt, `98.72%` bottle, `48.07%` rel |
| Stage 10.1 MP4 Demo | MP4-Encoded | None (unwarmed) | `33.29 / 74.62` | `19.31` | `3.41` | `50.90 / 102.06` | `16.34` | `71/71 TP`, `0` FP/FN/stop-FP; `53.66%` belt, `98.72%` bottle, `48.07%` rel |

- **Process RSS Snapshots (not continuous intra-trial peak):** `216.26 -> 110.46 MB` (Trial A headless), `114.46 -> 100.96 MB` (Trial B MP4-encoded).
- **Deterministic Counting & Speed Parity:** Across every `imgsz=480` run, crossing evaluation against `counting_ground_truth.json` (`[-0.10 s, +1.25 s]`) stayed invariant at **`71 / 71 TP` (`1.000` precision/recall, `0` false stop counts, `mean_signed_delay = +0.328 s`, `max_abs_offset = 1.1458 s`)**, with **`66.667 px/s`** median frame bottle speed (`N/A` physical speed error due to uncalibrated synthetic footage).
- **Run-to-Run Throughput Variance:** Observed E2E FPS spanned `11.66–25.84 FPS` (headless) and `16.34–22.42 FPS` (MP4-encoded); Trial-to-trial variance exceeds the `~2.69–3.41 ms/frame` overlay/encoding cost, so sustained `24+ FPS` with MP4 encoding cannot be guaranteed on this CPU hardware.

---

## 3. Final Demo, Log Integrity & Suite Verification

- **Annotated Demo Video (`output/stage11_demo_480.mp4`):** `2,160` frames rendered cleanly at `640x360` (`24.0 FPS`, `31,441,272` bytes); visual frame inspection (`output/stage11_demo_480_frame.png`) verified readable telemetry HUD (`COUNT`, `UNCERTAIN`, `REV`, `CALIB: uncalibrated`, `BELT`, `FPS`, `LAT`, `DROP`), yellow/green uncounted vs. counted bounding boxes, bottle speeds, `rel` offsets, counting line/dead-zone, bottle ROI, and cyan belt-surface ROI.
- **Incremental 3-Stream JSONL Logs (`output/logs/stage11_encoded_480_*`):**
  - `stage11_encoded_480_count_events.jsonl`: `71` lines
  - `stage11_encoded_480_telemetry.jsonl`: `2,160` lines
  - `stage11_encoded_480_speed_telemetry.jsonl`: `18,560` lines
- **Dependency & Automated Test Checks:**
  - `pip check` -> `No broken requirements found.`
  - `pytest -v` -> **`97 passed`** (across all 11 test files covering Stages 1–10.1; ONNX integration test executed with local `yolo11n.pt` + `requirements-onnx.txt`, skipping cleanly on fresh clones lacking local `.pt` weights).

---

## 4. Remaining Limitations

1. **Real Factory Validation Pending:** Real camera footage, lens distortion, lighting glare/reflections, bottle label variations, and physical speed references (`cm/s` MAE/RMSE) remain untested.
2. **Side-View Strip Coverage (`conveyor.mp4`):** The `~13.7 px` visible belt strip constrains interior Lucas-Kanade features after pyramid erosion (`0.0%` LK, `53.66%` fresh phase-correlation belt coverage at `imgsz=480`, `UNKNOWN` under crowded occlusion), whereas wide-belt synthetic fixtures achieved `97.14%–98.82%` LK coverage.
3. **24 FPS CPU Budget:** CPU-only baseline sits near `21–26 FPS` warmed headless and `16–22 FPS` MP4-encoded under `imgsz=480`; `DetectorConfig.imgsz = 640` remains the repository default pending target deployment decisions.
4. **Author Reflection Placeholders:** Personal `TODO` reflections in `README.md` remain for author completion prior to external assignment submission.
