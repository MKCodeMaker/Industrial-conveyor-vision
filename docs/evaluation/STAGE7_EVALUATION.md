# Stage 7 Evaluation Report — Independent Belt Speed Estimation

> **Accuracy & Freshness Notice:** Quantitative MAE/RMSE metrics below were measured on a **deterministic synthetic textured-belt benchmark** (`verify_belt_speed.py` and `tests/test_belt_speed.py`), not against an independently instrumented real conveyor. On `data/conveyor.mp4`, **no verified physical dimensions or independent reference belt speed exist**, so speeds stay in `px/s` and its speed MAE/RMSE is **`N/A`**. Throughout Stage 7, valid belt coverage consists strictly of **fresh measurements (`age_seconds == 0.0`)**—`BeltSpeedEstimator` never substitutes held stale values or bottle velocities when surface tracking fails.

---

## 1. Stage 6 Safety Corrections Included

Targeted fixes applied in `speed.py`, `models.py`, and `tests/test_speed.py`:
- `_calibration_signature()` in `speed.py` now hashes `pixel_points`, `length_cm`, `width_cm`, `distance_cm`, `scale_cm_per_px`, and flattened `homography` entries alongside resolution/mode/source so transform edits invalidate stale track histories.
- `_compute_relative_speed()` requires explicit matching `belt_axis` (via `belt_estimate.axis` or parameter), matching `calibration_id` when supplied, finite non-negative `age_seconds`, and timestamp skew `<= stale_after_seconds`.
- Non-finite or negative timestamps/ages are rejected cleanly in `update()` and `get_estimate()`.
- Stationary dwell timers (`stop_candidate_since`) pause/clear on `PREDICTED`/`LOST` tracks, invalid/out-of-region world transforms, and rejected outliers.
- Short-gap held bottle estimates carry `is_held=True` and force `relative_to_belt=None`.

---

## 2. Belt Surface ROI Audit & Configuration Changes

Row-by-row mean absolute frame difference measured on empty belt frames `0 -> 1` (`x = 400..600` px at `640x360`) showed:
- `y = 225..227`: stationary wall (`0.000`–`0.335`)
- `y = 229..245`: moving belt strip (`3.975`–`14.880`, peak `14.880` at `y = 240` on belt markers)
- `y = 246..247`: rail boundary transition (`1.135`–`0.670`)
- `y = 248..264`: completely stationary metal rail (`0.000`)

Because the previous `belt_surface_roi_norm` (`y ≈ 235.8..253.8` px) overlapped 7 stationary rail rows (`y = 247..254`), `GeometryConfig.belt_surface_roi_norm` in `config.py` was refined to exclude stationary rails without altering bottle ROI or counting-line geometry:
- **Normalized coordinates:** `((0.08, 0.642), (0.92, 0.642), (0.92, 0.680), (0.08, 0.680))`
- **Processed pixel bounds (`640x360`):** `x = [51.2, 588.8]`, `y = [231.12, 244.80]` (~13.7 px tall)
- Visual verification saved during runs via `--roi-preview output/stage7_belt_roi_preview.png`.

`BeltSpeedConfig` also exposes configurable LK/phase/state thresholds (`max_features=80`, `lk_win_size=11`, `lk_max_level=1`, `min_feature_distance_px=8.0`, `gftt_quality_level=0.01`, `slow_threshold_px_s=35.0`, `slow_threshold_cm_s=8.0`, `max_plausible_speed_px_s=2000.0`, `max_plausible_speed_cm_s=500.0`, `max_cross_belt_ratio=0.50`, `min_unoccluded_fraction=0.25`).

---

## 3. Reproducible Commands

```powershell
# 1. Dependency consistency & full test suite (Stages 1-7)
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -v

# 2. Full Stage 7 synthetic benchmark + 2,160-frame conveyor.mp4 verification
.\.venv\Scripts\python.exe verify_belt_speed.py --out-video output/stage7_belt_speed_preview.mp4 --events-log output/stage7_belt_speed_events.jsonl --plot-out output/stage7_velocity_summary.png --roi-preview output/stage7_belt_roi_preview.png --gt-json counting_ground_truth.json
```

---

## 4. Verification Results

### 4.1 Dependencies & Automated Suite
- `.\.venv\Scripts\python.exe -m pip check` → `No broken requirements found.`
- `.\.venv\Scripts\python.exe -m pytest -v` → **`79 passed in 5.87s`** (`0` failed, `0` skipped): `9` Stage 7 tests in `tests/test_belt_speed.py`, `11` Stage 6 tests in `tests/test_speed.py`, and `59` Stage 1–5 tests across `tests/test_calibration.py`, `tests/test_config_and_models.py`, `tests/test_counter.py`, `tests/test_detector.py`, `tests/test_verify_integration.py`, and `tests/test_video_io_and_preprocess.py`.

### 4.2 Deterministic Synthetic Known-Velocity Benchmark (`verify_belt_speed.py`)
Independent moving bottle (`110.0 px/s`) over a textured moving conveyor strip (`70.0 px/s`, `40.0 px/s` true relative velocity, `20` evaluated frames):
- `belt_mae_px_s`: **`0.5529 px/s`**
- `belt_rmse_px_s`: **`0.6267 px/s`**
- `relative_mae_px_s`: **`0.5529 px/s`**
- `relative_rmse_px_s`: **`0.6267 px/s`**

### 4.3 Full-Video `data/conveyor.mp4` Verification (`2,160` frames, `640x360`, `px/s`)
- **Counting regression check:** `confirmed_count = 71`, `uncertain_count = 0`, `matched_tp = 71`, `missed_fn = 0`, `duplicate_or_fp = 0`, `precision = 1.0`, `recall = 1.0`, `mean_signed_delay_sec = 0.328 s`, `max_abs_offset_sec = 1.1458 s`, `false_counts_during_stop = 0`.
- **Belt speed MAE/RMSE vs. reference velocity:** **`N/A`** (no independent reference belt speed exists for `data/conveyor.mp4`).
- **Fresh vs. held coverage breakdown (`2,160` frames):**
  - **Fresh valid belt measurements (`age_seconds == 0.0`):** **`1,172 / 2,160` (`54.26%`)** — broken down as `710 MOVING`, `222 SLOW` (`932` `ok_phase_corr`), and `240 STOPPED` (`ok_phase_corr_stopped_dwell`).
  - **Held stale belt estimates:** **`0 / 2,160` (`0.00%`)** — `BeltSpeedEstimator.update()` emits fresh measurements or `BeltState.UNKNOWN` (`value=None`), never returning held values as active belt estimates.
  - **`UNKNOWN` frames:** **`988 / 2,160` (`45.74%`)** — broken down in `output/stage7_belt_speed_events.jsonl` as `980` `belt_roi_heavily_occluded`, `7` `insufficient_features|phase_insufficient_texture`, and `1` `initializing_first_frame`.
- **Method usage breakdown (`2,160` frames):**
  - `lk_flow`: **`0`** frames (`0.00%`) — vertical LK pyramid erosion on the `~13.7 px` strip leaves ~5–6 interior rows (`2,040` support-mask px on frame `0->1`, yielding only `5` `goodFeaturesToTrack` corners `< min_features = 12`).
  - `phase_corr`: **`1,172`** frames (`54.26%`) — largest contiguous horizontally unobstructed strip `>= 48 px` wide inside the refined ROI.
  - `unknown`: **`988`** frames (`45.74%`).
- **Moving/slow belt speed distribution (`px/s`, fresh non-zero estimates):**
  `min = 0.08`, `p10 = 16.50`, `median = 67.04`, `mean = 55.56`, `p90 = 71.75`, `max = 77.72`.
- **Stop & restart delays (reference window `39.58–50.38 s`):**
  - Stop confirmation delay: **`0.837 s`** after `39.58 s`
  - Restart recovery delay: **`0.037 s`** after `50.38 s`
- **Relative velocity compatibility (`BottleSpeedEstimator`):**
  `9,042 / 18,582` (`48.66%`) valid fresh paired relative-speed observations; `relative_to_belt = None` whenever belt speed was `UNKNOWN` or bottle speed was `is_held=True` / `UNKNOWN`.
- **CPU baseline performance (`data/conveyor.mp4`, with preview MP4 encoding & incremental JSONL logging):**
  - Detector latency: avg **`50.05 ms`**, p95 **`76.34 ms`**
  - End-to-end latency: avg **`59.28 ms`**, p95 **`90.69 ms`**
  - End-to-end throughput: **`16.18 FPS`**

---

## 5. Known Limitations & Failure Cases

1. **Narrow side-view belt strip on `data/conveyor.mp4` (`~13.7 px` tall at `640x360`):** After border erosion for `lk_win_size=11`, too few GFTT corners exist for `lk_flow` (`0` frames used), placing full reliance on `phase_corr` and resulting in `45.74%` `UNKNOWN` coverage whenever crowded bottles leave `< 48 px` clear belt width.
2. **Textureless or periodic belts:** Smooth uniform belts or periodic repeating patterns lacking distinct non-ambiguous texture yield `UNKNOWN` rather than motion.
3. **Full occlusion & abrupt viewpoint shifts:** Full belt blockage prevents both LK flow and phase correlation; stream discontinuities or lighting jumps reset temporal state and emit `UNKNOWN` until re-initialized.
4. **Pending real-world calibration validation:** Physical `cm/s` belt speed and oblique/top-down factory footage accuracy remain unvalidated until Stage 10 evaluation on calibrated real video.
