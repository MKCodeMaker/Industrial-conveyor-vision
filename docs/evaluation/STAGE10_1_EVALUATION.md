# Stage 10.1 Evaluation Report — Evaluation Accuracy & External Ground-Truth Support

> **Real-World Validation Status:** Local workspace scan confirms only synthetic `data/conveyor.mp4` and generated previews in `output/` exist locally; **real factory footage validation remains explicitly pending** until genuine factory video clips are provided. All metrics below reflect synthetic/deterministic clips only.

---

## 1. Stage 10.1 Evaluation Corrections

- **External Speed Reference Support (`evaluate.py`):** `_load_external_ref()`, `_lookup_sample_speed()`, and `_resolve_physical_object_tracks()` ingest external `reference_belt_speed` and `reference_bottle_speed` specs (dict or manifest-relative JSON), enforce strict unit equality (`ref_units == summary.speed_units`, raising `ValueError` on mismatch), map physical bottles via explicit `track_ids` or one-to-one `crossing_timestamp_sec` matching against count events, and compute belt, bottle, and paired relative MAE/RMSE on fresh non-held records.
- **Missing GT vs. Verified Zero Crossings (`evaluate.py`):** Distinguishes `"crossing_gt_status": "missing"` (when `"crossings"` is `null` or omitted without `gt_crossings_file` -> `"gt_count"`, `"precision"`, `"recall"`, `"pct_count_error"` all `"N/A"`) from `"verified_zero"` (`"crossings": []` -> `gt_count = 0`, `pct_count_error = "N/A"`, `precision = 1.0` iff `confirmed_count == 0`).
- **Multi-Interval Stop/Restart Evaluation (`evaluate.py`):** Evaluates every `(s0, s1)` stop window, reporting `stop_intervals_total`, `stop_intervals_detected`, `missed_stop_intervals`, `false_stop_frames` (spurious `STOPPED` detections outside `[s0, s1 + 0.50]` windows), and per-interval `belt_stop_delays_sec` / `belt_restart_delays_sec`.
- **Corrected Fine-Tuning Gate (`evaluate.py`):** `assess_finetuning_need()` ignores `"N/A"` metrics, bases `finetuning_recommended` solely on weak labeled **real** YOLO clips (`precision < 0.90` or `recall < 0.90`), and builds `rationale` dynamically from observed real and synthetic clip results.
- **Camera-Specific Manifest Configuration (`evaluate.py`, `ground_truth.json`):** `_extract_manifest_cli_overrides()` supports `--calib`, `--line`, `--belt-roi`, `--bottle-roi` (both flat 8-float lists and nested `[[x, y], ...]` vertex arrays), `--direction`, `--target-width`, and `--lighting-norm` / `--no-lighting-norm`. Updated `real_factory_heldout_template` accordingly.

---

## 2. External Speed Reference Schema

```json
{
  "reference_belt_speed": {
    "units": "cm/s",
    "timestamp_tolerance_sec": 0.06,
    "samples": [
      {"start_sec": 0.25, "end_sec": 1.50, "speed": 25.0},
      {"timestamp_sec": 2.00, "speed": 25.0}
    ]
  },
  "reference_bottle_speed": {
    "units": "cm/s",
    "timestamp_tolerance_sec": 0.06,
    "objects": [
      {
        "physical_id": "bottle_A",
        "crossing_timestamp_sec": 2.52,
        "track_ids": [12],
        "samples": [{"start_sec": 1.90, "end_sec": 2.70, "speed": 42.0}]
      }
    ]
  }
}
```

---

## 3. Actual `imgsz=480` MP4-Encoded Demo Results (`data/conveyor.mp4`, `2,160` Frames)

```powershell
.\.venv\Scripts\python.exe main.py --source data/conveyor.mp4 --imgsz 480 --out output/stage10_1_demo_480.mp4 --log output/logs/stage10_1_480.jsonl --no-display
```

- **Counting Accuracy (`counting_ground_truth.json`):** `confirmed_count = 71`, `uncertain = 0`, `reverse = 0`, `matched_tp = 71`, `missed_fn = 0`, `duplicate_or_fp = 0`, `precision = 1.0`, `recall = 1.0`, `false_counts_during_stop = 0`, `mean_signed_delay_sec = 0.328 s`, `max_abs_offset_sec = 1.1458 s`.
- **Coverage & Units (`px/s`, uncalibrated):**
  - Fresh belt coverage: **`53.66%`** (`1,159 / 2,160`: `703 moving`, `216 slow`, `240 stopped`, `1,001 unknown`, `0` held).
  - Fresh bottle coverage: **`98.72%`** across `18,560` speed records (`0` held).
  - Relative bottle-to-belt coverage: **`48.07%`**.
- **Output Integrity:** Verified `output/stage10_1_demo_480.mp4` (`2,160` frames at `360x640x3`, `30.12 MB`), `count_events` (`71` rows), `telemetry` (`2,160` rows), and `speed_telemetry` (`18,560` rows).
- **Throughput Distinction (Encoded vs. Headless):**
  - **Stage 10.1 MP4-encoded demo (`--imgsz 480` + overlay + `VideoWriter` + 3-stream JSONL logs):** **`16.34 FPS` E2E** (`e2e_avg = 61.18 ms`, `p50 = 50.90 ms`, `p95 = 102.06 ms`; `processing = 19.31 FPS`, `detector p50/p95 = 33.29 / 74.62 ms`, `render_encode avg/p95 = 3.41 / 4.69 ms`).
  - **Stage 10 headless sweep (`--imgsz 480`, `--no-display`, no `VideoWriter`):** **`25.84 FPS` E2E** (`processing = 29.26 FPS`).

---

## 4. Upgraded Evaluation Run & Test Suite

- **Multi-Clip Suite (`evaluate.py --manifest ground_truth.json --imgsz 640`, `output/stage10_1_evaluation.json`):**
  - `conveyor_main_dev`: `71/71 TP`, `1/1` stop interval detected (`0` missed, `0` false stop frames, delays `0.837 s` / `0.037 s`), `54.26%` fresh belt coverage (`7.34 FPS` observed in that session run alongside concurrent workload variance).
  - `held_out_wide_textured_belt`: `2/2 TP`, `1/1` stop detected (`0.520 s` / `0.040 s`), `0` false stop frames, `98.82%` LK coverage, `belt_mae = 0.0008 px/s`.
  - `held_out_disagreement_empty_reverse`: `crossing_gt_status = "verified_zero"`, `gt_count = 0`, `pct_count_error = "N/A"`, `reverse_count = 1`, `0` stop intervals, `0` false stop frames, `98.00%` LK coverage, `belt_mae = 0.3215 px/s`.
  - `held_out_calibrated_perspective`: `1/1 TP`, `cm/s`, `0` false stop frames, `97.14%` LK coverage, `belt_mae = 0.0291 cm/s`.
  - `finetuning_assessment`: `finetuning_recommended = false` (`real_with_gt=0; real_total=0; synthetic YOLO clips: conveyor_main_dev(prec=1.0,rec=1.0)`).
- **Package & Unit/Integration Suite:** `pip check` -> `No broken requirements found.`; `pytest -v` -> **`97 passed, 3 warnings`** (95 Stage 1–10 tests + 2 new Stage 10.1 regression tests in `tests/test_evaluate.py`).

---

## 5. Limitations

1. **Real factory validation pending:** No real conveyor clips are available locally; lighting robustness, camera-angle perspective, and physical `cm/s` MAE/RMSE remain untested on real hardware.
2. **MP4-encoded real-time margin:** At `--imgsz 480`, MP4-encoded rendering measured `16.34 FPS` E2E on CPU vs `25.84 FPS` observed in the earlier headless sweep, and `DetectorConfig.imgsz` stays `640` by default pending final deployment decision.
3. **Run-to-run CPU latency variance:** Latency varies meaningfully across runs under system/CPU load conditions.
