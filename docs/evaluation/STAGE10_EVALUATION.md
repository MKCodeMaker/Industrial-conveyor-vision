# Stage 10 Evaluation Report — Multi-Clip Evaluation & Inference Optimization

> **Scope & Boundaries Notice:**
> 1. **Fixture Tracks vs. YOLO Detection:** Only `conveyor_main_dev` (`data/conveyor.mp4`, synthetic footage) evaluates `YOLO11n + ByteTrack` (`detector_mode: "yolo11n"`). The three `held_out` deterministic fixtures (`detector_mode: "fixture_tracks"`) supply ground-truth tracks to isolate optical-flow belt tracking (`raw_gray`), directional counting, homography math, and relative speed calculation—they **do not** measure YOLO detector generalization.
> 2. **Development vs. Held-Out Real Footage:** Geometry defaults were tuned on `conveyor_main_dev` (`split: "development"`). `real_factory_heldout_template` (`split: "held_out"`, `source_provenance: "real"`) stays `enabled: false` until externally recorded factory footage is supplied; real-world factory accuracy remains untested.
> 3. **Headless vs. Rendered/Encoded Throughput:** `evaluate.py` runs headless (`--no-display`, no `VideoWriter` MP4 encoding). Stage 9 separately measured render + MP4 encoding overhead at **`2.61 ms` avg (`3.13 ms` p95)** per frame on PyTorch.
> 4. **Prototype Targets vs. Employer SLAs:** `prototype_target_thresholds` in `ground_truth.json` are configurable engineering benchmarks for evaluation, not claimed employer or production requirements.

---

## 1. Benchmark & Telemetry Corrections Included

- **Per-Trial Benchmark Preservation & Fallback Rejection (`export_model.py`):** `_aggregate_trials(..., expected_backend=...)` stores full per-trial dictionaries under `"trials"` and raises `RuntimeError` if any trial triggered PyTorch fallback or ran under an unintended backend.
- **In-Session Warm-Up (`export_model.py`):** `_prepare_warmed_detector_factory()` warms `BottleDetectorTracker._model` via `predict()` inside the exact session passed to `run_pipeline()`, then resets ByteTrack (`det.reset()`, `_reset_epoch = 0`) and zeroes `DetectorMetrics` so timed loops avoid cold-start overhead while preserving fresh tracking state.
- **Incremental Per-Track Speed Telemetry (`main.py`):** Added a third incremental stream (`speed_telemetry_<stamp>.<fmt>` / `<prefix>_speed_telemetry.<fmt>`, `speed_log_path` in `PipelineSummary`) flushing per-track `track_id`, `session_id`, `timestamp_sec`, `track_status`, `speed_value`, `units`, `status`, `confidence`, `age_seconds`, `sample_count`, `is_held`, `relative_to_belt`, and `reason` with path-collision protection (`_assert_no_path_collisions`).
- **Fixed-Geometry Inference Resolution CLI (`config.py`):** Added `--imgsz` CLI flag adjusting only detector input size while keeping processed resolution fixed at `640x360` (`target_width = 640`). Preserved existing default **`DetectorConfig.imgsz = 640`** pending final approval.

---

## 2. Reproducible Commands

```powershell
# 1. Dependency consistency and complete 95-test suite
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -v

# 2. Multi-clip evaluation + PyTorch imgsz (640, 480, 320) sweep
.\.venv\Scripts\python.exe evaluate.py --manifest ground_truth.json --imgsz 640 --sweep-imgsz 640 480 320 --threads 4 --warmup-frames 20 --out output/stage10_evaluation.json

# 3. Recommended fastest validated configuration (headlessly preserving 640x360 geometry)
.\.venv\Scripts\python.exe main.py --source data/conveyor.mp4 --imgsz 480 --log output/logs/run_480.jsonl --no-display
```

---

## 3. Actual Per-Clip Evaluation Results (`imgsz=640`, Headless, 4 CPU Threads)

Measured with fresh isolated tracker/counter/estimator state per clip from `output/stage10_evaluation.json`:

| Clip ID (`Split`) | Detector Mode / Provenance | TP / FN / FP (Prec / Rec) | Stop FP | Belt LK / Fresh Cov | Belt Speed MAE / RMSE | Bottle Speed MAE / RMSE | Rel Speed MAE | Stop / Restart Delay | Headless E2E FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `conveyor_main_dev` (`development`) | `yolo11n` / `synthetic` | `71 / 0 / 0` (`1.0 / 1.0`) | `0` | `0.0%` / `54.26%` | `N/A` | `N/A` | `N/A` | `0.837s / 0.037s` | `19.51` |
| `held_out_wide_textured_belt` (`held_out`) | `fixture_tracks` / `det_synthetic` | `2 / 0 / 0` (`1.0 / 1.0`) | `0` | **`98.82%`** / **`98.82%`** | `0.0008 / 0.0024 px/s` | `0.0 / 0.0 px/s` | `0.0009 px/s` | `0.520s / 0.040s` | `100.02` |
| `held_out_disagreement_empty_reverse` (`held_out`) | `fixture_tracks` / `det_synthetic` | `gt=0, rev=1, pct=N/A` (`1.0 / 1.0`) | `0` | **`98.00%`** / **`98.00%`** | `0.3215 / 0.3641 px/s` | `0.0 / 0.0 px/s` | `0.3186 px/s` | `N/A` | `153.43` |
| `held_out_calibrated_perspective` (`held_out`) | `fixture_tracks` / `det_synthetic` | `1 / 0 / 0` (`1.0 / 1.0`) | `0` | **`97.14%`** / **`97.14%`** | `0.0291 / 0.0308 cm/s` | `0.0 / 0.0 cm/s` | `0.0269 cm/s` | `N/A` | `58.76` |

- **Zero-GT & Unavailable-Reference Conventions:**
  - When `gt_count == 0` (`held_out_disagreement_empty_reverse`), `pct_count_error` is strictly `"N/A"`. By convention in `match_events_to_ground_truth()`, vacuous `recall = 1.0` (`n_g == 0`), and `precision = 1.0` only when `system_confirmed_count == 0` (`0.0` if any false positive occurs).
  - Where independent reference speeds or stop windows are unavailable (`conveyor_main_dev` speed MAE/RMSE, clips without stop intervals), metrics report **`"N/A"`** (`0` evaluated samples).
- **Wider Textured Belt Finding:** Without weakening any `BeltSpeedConfig` threshold, widening the textured strip (`65 px` ROI) raised sparse LK (`lk_flow`) coverage from `0%` (`conveyor.mp4`) to **`97.14%–98.82%`**, confirming that `conveyor.mp4`'s `54.26%` coverage reflects its `13.7 px` side-view strip limitation rather than estimator failure.

---

## 4. PyTorch Inference-Size Sweep (`conveyor_main_dev`, Fixed `640x360` Geometry, Headless, 4 Threads)

| `imgsz` | TP / FN / FP | Recall / Prec | Uncertain / Stop FP | Fresh Belt Cov | Fresh Bottle Cov | Det p50 / p95 (ms) | Processing FPS | Headless E2E Avg / p50 / p95 (ms) | **Headless E2E FPS** | Outcome |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `640` | `71 / 0 / 0` | `1.0000 / 1.0` | `0 / 0` | `54.26%` | `98.72%` | `37.68 / 41.71` | `21.99` | `49.96 / 49.42 / 54.08` | `20.01` | Preserved default (`< 24 FPS`) |
| **`480`** | **`71 / 0 / 0`** | **`1.0000 / 1.0`** | **`0 / 0`** | `53.66%` | `98.72%` | `26.63 / 29.26` | **`29.26`** | `38.70 / 38.41 / 41.97` | **`25.84`** | **Recommended (`>= 24 FPS`, zero count loss)** |
| `320` | `66 / 5 / 0` | `0.9296 / 1.0` | `2 / 0` | `51.16%` | `98.56%` | `19.47 / 24.39` | `36.18` | `32.17 / 31.22 / 38.87` | `31.08` | Rejected (`5` missed crossings, `2` uncertain) |

- **Recommended Configuration:** PyTorch (`yolo11n.pt`) with **`--imgsz 480`** at fixed `640x360` processed resolution achieves **`25.84 FPS` headless E2E** (`29.26 FPS` processing-only) with zero counting error (`71 / 71`, `0` stop FP). If MP4 rendering/encoding (`~2.6 ms/frame`) is also enabled at `480`, expected total throughput drops proportionally slightly below headless (`~24 FPS` boundary). `DetectorConfig.imgsz` stays `640` by default pending explicit promotion approval.

---

## 5. Fine-Tuning Decision & Test Summary

- **Fine-Tuning Gate (`assess_finetuning_need`):** **`finetuning_recommended = false`** (`real_clips_available = 0`, `low_accuracy_yolo_clips = []`). Pretrained YOLO11n achieved `71/71` (`precision = 1.0`, `recall = 1.0`) on synthetic `data/conveyor.mp4`, and fine-tuning on synthetic footage alone without labeled real factory clips is deferred to avoid synthetic overfitting.
- **Automated Test Results:** `.\.venv\Scripts\python.exe -m pip check` -> `No broken requirements found.`; `.\.venv\Scripts\python.exe -m pytest -v` -> **`95 passed, 3 warnings`** (`91` prior Stage 1–9 tests + `4` Stage 10 tests in `tests/test_evaluate.py`; 3 PyTorch internal TorchScript ONNX export warnings).
