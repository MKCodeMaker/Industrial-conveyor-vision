# Stage 6 Evaluation Report — Individual Bottle Speed Estimation

> **Accuracy Notice:** Known-velocity MAE/RMSE metrics below were measured on **deterministic synthetic tracks** (`tests/test_speed.py` and inline benchmark), not against an independently instrumented real conveyor. On `data/conveyor.mp4`, **no independent reference speed ground truth exists**, so its speed MAE/RMSE is **`N/A`**. Synthetic validation proves mathematical correctness of the estimator, not real-world factory accuracy.

## 1. Stage 5 Calibration Safety Corrections Included

Hardened `BeltCalibration.load()` in `calibration.py` (with regression assertions in `tests/test_calibration.py`):
- Enforces `version == 1` schema check and rejects missing/boolean/unsupported versions.
- Validates numeric non-boolean types and finiteness for `processed_size`, `pixel_points`, `world_belt_direction`, `validation_error_cm`, `speed_units` consistency, and `metadata`.
- Verifies both `det(H)` and `det(H_inv)` are non-singular (`>= 1e-12`), checks `H @ H_inv ≈ I_3`, re-validates `pixel_points` geometry via `from_four_points()`, and verifies forward/inverse corner consistency (`<= 0.5 cm` / `<= 1.0 px`) as well as 2-point scale consistency (`scale_cm_per_px ≈ distance_cm / ||P1 - P0||`).
- `BottleSpeedEstimator` explicitly checks `is_inside_calibrated_region()` before emitting `homography_4pt` `cm/s` speeds; outside observations report `SpeedStatus.UNKNOWN` (`value=None`).

## 2. Individual Bottle Speed Algorithm (`speed.py`)

Implemented `BottleSpeedEstimator` as deterministic pure Python with **zero OpenCV, YOLO, or ByteTrack imports** (verified in subprocess isolation), interacting with calibration via the structural `CalibrationAdapter` Protocol:
- **Coordinate conventions & units:** Uses `Track.effective_contact_point()` (`bbox.bottom_center` on the `z = 0` belt plane; elevated/lying bottles carry parallax limitations). Supports `homography_4pt` (`cm/s`), `scale_2pt_approx` (explicitly tagged `is_approximate`, `_approx_2pt` reason, `0.85x` confidence scaling), and `uncalibrated` (`px/s`, used for `data/conveyor.mp4`).
- **Observed-only & timestamp discipline:** Only `TrackStatus.OBSERVED` frames add samples. `PREDICTED`/`LOST` frames hold briefly (`<= stale_after_seconds`) without fabricating `0.0`, then transition to `SpeedStatus.STALE`. Non-finite, duplicate, and decreasing timestamps are rejected cleanly.
- **Outlier guard:** Step velocities exceeding unit-specific `max_plausible_speed` are rejected without tainting clean sample history (recovering immediately on the next valid frame, or resetting after 3 consecutive jumps).
- **OLS regression & EMA smoothing:** Over `[t_curr - window_seconds, t_curr]` (minimum `min_observed_samples = 4`), computes signed along-belt velocity $v_{\text{raw}} = \frac{\sum (t_i - \bar{t})(s_i - \bar{s})}{\sum (t_i - \bar{t})^2}$ along the normalized belt direction $\hat{\mathbf{d}}_{\text{belt}}$, followed by EMA smoothing ($v_{\text{ema}} = \alpha v_{\text{raw}} + (1 - \alpha) v_{\text{ema}}$, $\alpha = 0.35$). On restart from `STATIONARY`, $v_{\text{ema}}$ re-initializes directly to $v_{\text{raw}}$ to avoid lag.
- **Stationary hysteresis & dwell:** Confirms `SpeedStatus.STATIONARY` (`0.0`) only after $|v_{\text{raw}}| \le \text{stop\_threshold}$ persists for `stop_dwell_seconds` (`0.4 s`), and requires $|v_{\text{raw}}| \ge \text{start\_threshold}$ (`12 px/s` or `3 cm/s`) to exit back to `VALID`.
- **Relative velocity support:** Computes `relative_to_belt = bottle_speed - belt_speed` only when `BeltSpeedEstimate` has a non-`UNKNOWN` `BeltState`, matching units, matching axis, and `age_seconds <= stale_after_seconds`; otherwise returns `None`.
- **Identity isolation & bounded memory:** Per-track samples are capped at `max_history_per_track` (`60` default), histories are keyed by `(session_id, track_id)` and reset on discontinuities or calibration/unit/viewpoint changes, and total retained track entries are bounded by `max_tracks` (`512` default) plus TTL eviction.

## 3. Verification Results

- **Dependency & automated test suite:**
  - `.\.venv\Scripts\python.exe -m pip check` → `No broken requirements found.`
  - `.\.venv\Scripts\python.exe -m pytest -v` → **`69 passed in 5.37s`** (`59` existing Stage 1–5 tests + `10` new Stage 6 tests in `tests/test_speed.py`).
- **Deterministic synthetic known-velocity validation:**
  - Constant `66.0 px/s` with irregular timestamps (`n=7`): `MAE = 0.000000 px/s`, `RMSE = 0.000000 px/s`.
  - Perspective-corrected `30.0 cm/s` across a `120 × 60 cm` tilted trapezoid (`n=12`): `MAE = 0.000006 cm/s`, `RMSE = 0.000007 cm/s`.
- **Full-video `data/conveyor.mp4` check (`2,160` frames, `640x360`, uncalibrated `px/s`):**
  - Command: `.\.venv\Scripts\python.exe verify_bottle_speed.py --out-video output/stage6_bottle_speed_preview.mp4 --events-log output/stage6_bottle_speed_events.jsonl --plot-out output/stage6_velocity_summary.png`
  - **Counting consistency:** `confirmed_count = 71`, `uncertain_count = 0`, `reverse_count = 0`, `matched_tp = 71`, `missed_fn = 0`, `duplicate_or_fp = 0`, `false_counts_during_stop = 0`.
  - **Speed accuracy vs. physical/reference speed:** **`N/A`** (no independent reference speed table exists for `data/conveyor.mp4`).
  - **Measurement coverage (`18,582` track observations):** `15,744` `valid` + `2,601` `stationary` + `237` `unknown` (`79` tracks × `3` warmup frames) → **`98.72%`** (`0.9872`) valid/stationary coverage.
  - **Moving speed distribution (`px/s`):** `min = 1.57`, `p10 = 33.33`, `median = 66.79`, `mean = 61.79`, `p90 = 73.54`, `max = 76.57`.
  - **Stop/restart (`[39.58 s, 50.38 s]` belt stop):** `9` tracks confirmed `STATIONARY` (`0.0 px/s`), stop confirmation offsets `[0.003 .. 0.462] s` relative to `39.58 s`; restart recovery offsets `[1.245 .. 1.662] s` after `50.38 s` as the belt ramped up past `12 px/s`.
  - **Performance:** `detector_avg_latency_ms = 48.58 ms` (`p95 = 74.45 ms`), `e2e_avg_latency_ms = 54.46 ms` (`p95 = 81.29 ms`), **`17.59 FPS`** (including MP4 encoding and incremental JSONL logging).

## 4. Known Limitations

- `bbox.bottom_center` is an approximation for upright bottles; lying or heavily tilted bottles shift contact points and incur perspective parallax error under oblique cameras.
- Real-world `cm/s` bottle speed accuracy and real-camera `relative_to_belt` accuracy remain unvalidated until Stage 7 (independent belt speed) and Stage 10 (real measured footage).
- The `0.5 s` OLS regression window + `0.4 s` stop dwell adds ~`0.4–0.5 s` stop delay and ~`1.2–1.7 s` restart delay on gradual ramps.
