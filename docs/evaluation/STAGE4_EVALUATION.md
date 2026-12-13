# Stage 1–4 & 4.1 Evaluation Report

> **Footage Notice:** All video metrics reported below were measured on `data/conveyor.mp4`, which is **synthetic test footage** generated for initial prototype development. Synthetic footage does **not** prove real-world industrial CCTV robustness or factory-grade accuracy.

## 1. Scope Verified (Stages 1–4 + Stage 4.1 Review Corrections)

- **Stage 1 (`config.py`, `models.py`):** Grouped, validated configuration, CLI overrides, RTSP credential redaction, normalized `[0, 1]` to fixed processed pixel-space geometry conversion, OpenCV-free typed data contracts, and explicit `CountStatus` classifications (`CONFIRMED`, `UNCERTAIN`, `REVERSE`).
- **Stage 2 (`video_io.py`, `preprocess.py`):** Sequential offline ingestion via `FrameSource`, `SOURCE_PTS` / monotonic timestamp validation, discontinuity preservation across bounded live-buffer overwrites, and `LightingNormalizer` (adaptive CLAHE with hysteresis + unenhanced `raw_gray` preservation).
- **Stage 3 (`detector.py`, `tracker.yaml`):** CPU baseline `yolo11n.pt` + ByteTrack (`ultralytics==8.4.231`), class mapping verification (`{39: "bottle"}`), belt ROI / minimum-area filtering, and reset-epoch session namespacing.
- **Stage 4 & 4.1 (`counter.py`, `verify_stages_1_4.py`):** OpenCV-free `LineCounter` with oriented signed distance, dead-zone hysteresis, observed-frame confirmation, conservative 1-to-1 ID-switch reconciliation, merged-detection uncertainty flagging, active-track-protected counted-identity retention, permanent non-countability for downstream-born tracks, external `CountStatus.REVERSE` event emission, incremental JSONL logging, true `source_index` frame-gap forwarding, and consistent stream-discontinuity handling.

Stages 5–10 (`calibration.py`, `speed.py`, `belt_speed.py`, `overlay.py`, `main.py`, `export_model.py`, `evaluate.py`) remain stubs and were not executed.

## 2. Test & Ground-Truth Methodology

1. **Automated Unit & Integration Tests (`pytest`):**
   - Command: `.venv\Scripts\python.exe -m pytest -v`
   - Coverage: 48 unit and integration tests across `tests/test_config_and_models.py`, `tests/test_video_io_and_preprocess.py`, `tests/test_detector.py`, `tests/test_counter.py`, and `tests/test_verify_integration.py` (mocked captures/models and synthetic tracks).
2. **Independent `x = 50%` (`320 px`) Kymograph Ground-Truth Verification:**
   - Method: Sliced column `x = 320` (`y = 72..248`) across all 2,160 frames of `data/conveyor.mp4` (`output/stage4_kymograph_x320.png`) independently of YOLO/ByteTrack, and verified 71 bottle crossing windows (`stage4_kymograph_gt.json`).
   - Frame-0 boundary: One pre-existing purple bottle already straddling `x = 320` at frame 0 (`bottom_center = 329.6 px`) without prior upstream observation is explicitly excluded per the counting specification.
   - Belt stoppage interval verified via belt-strip MAD (`[39.58s, 50.38s]`, frames `950–1209`).
   - Event-level matching: Order-preserving max-cardinality min-cost 1-to-1 DP matching (`match_events_to_ground_truth`) within `dt = (t_sys - t_gt) in [-0.10 s, +1.25 s]`. Justification:
     - **`-0.10 s` lower bound:** Permits small `~1–2` frame (`0.04–0.08 s`) bounding-box vs. kymograph midpoint jitter while blocking premature matches before crossing.
     - **`+1.25 s` upper bound:** `LineCounter` emits a `CONFIRMED` event only *after* a bottle traverses the `16 px` downstream dead zone (`0.025 * 640`) plus `min_downstream_observed = 2` consecutive frames. At nominal speed (`~65 px/s`) this takes `~0.25–0.35 s`; during pre-stop deceleration and restart (`~15 px/s`), physical traversal + confirmation delay reaches `+1.1458 s`, so `+1.25 s` covers the slowest physical crossing without false cross-matching.
3. **End-to-End Stage 1–4 Clip Verification:**
   - `--no-video` run: `.venv\Scripts\python.exe verify_stages_1_4.py --no-video --events-log output/stage4_verify_events.jsonl --kymograph-out output/stage4_kymograph_x320.png --gt-json stage4_kymograph_gt.json`
   - Annotated MP4 run: `.venv\Scripts\python.exe verify_stages_1_4.py --out-video output/stage4_counting_preview.mp4 --events-log output/stage4_count_events.jsonl --gt-json stage4_kymograph_gt.json`

## 3. Observed Results on Synthetic Footage (`data/conveyor.mp4`)

| Metric | Before (Commit `4f70812`, `--no-video`) | After Stage 4.1 (`--no-video`) | After Stage 4.1 (`--out-video`) |
| --- | --- | --- | --- |
| Source / Processed resolution | `960x540` -> `640x360` | `960x540` -> `640x360` | `960x540` -> `640x360` |
| Frames emitted / Corrupted | `2160` / `0` (`source_pts`) | `2160` / `0` (`source_pts`) | `2160` / `0` (`source_pts`) |
| Raw detections / ROI tracks | `21282` / `18582` | `21282` / `18582` | `21282` / `18582` |
| Detector avg / p95 latency | `53.49 ms` / `86.32 ms` | `47.57 ms` / `63.75 ms` | `47.12 ms` / `61.37 ms` |
| Detector avg FPS | `18.69 FPS` | `21.02 FPS` | `21.22 FPS` |
| End-to-end wall time / FPS | `128.58 s` / `16.80 FPS` | `115.53 s` / `18.70 FPS` | `120.28 s` / `17.96 FPS` |
| Confirmed / Uncertain / Reverse | `71` / `0` / `0` | `71` / `0` / `0` | `71` / `0` / `0` |
| Kymograph GT (`x = 50%`) | Not matched in script | `71` (`TP=71, FN=0, FP=0`) | `71` (`TP=71, FN=0, FP=0`) |
| Event Precision / Recall | `N/A` | `1.0000` / `1.0000` | `1.0000` / `1.0000` |
| Mean delay / Max abs offset | `N/A` | `+0.3280 s` / `1.1458 s` | `+0.3280 s` / `1.1458 s` |
| False counts during stop (`39.58–50.38s`) | `0` (manual check) | `0` | `0` |

## 4. Remaining Limitations

- **Synthetic test data only:** `71/71` on `data/conveyor.mp4` verifies counting logic and CPU baseline execution on a clean synthetic animation; it does **not** prove factory accuracy on real CCTV footage with transparent PET glare, motion blur, or severe overlaps. Formal multi-clip `evaluate.py` + `ground_truth.json` speed/stop-delay evaluation remains Stage 10.
- **Bounded counted-identity history:** `LineCounter._counted_identities` is capped at `max(64, max_track_history * 4)` (`2048` by default). Active tracks on the belt are protected from eviction, while expired inactive keys are evicted LRU-oldest first. If a custom tracker reuses the exact same `(session_id, track_id)` after `> 2048` subsequent bottles, bounded memory cannot deduplicate it; ByteTrack's monotonic IDs and reset session epochs prevent reuse in normal operation.
- **Downstream-born exclusion trade-off:** Tracks first observed downstream (`born_downstream=True`) are permanently ineligible for forward confirmation to prevent belt-jog double-counts; a bottle missed completely upstream and later manually pushed backward and re-fed would not count.
- **Pixel-space only / CPU PyTorch:** Perspective calibration (`calibration.py`), speed estimation (`speed.py`, `belt_speed.py`), and ONNX Runtime optimization (`export_model.py`) are not yet implemented (Stages 5–9).
