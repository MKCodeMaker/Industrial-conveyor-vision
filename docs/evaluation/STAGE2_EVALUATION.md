# Stage 2 Evaluation Report — Video Input & Adaptive Lighting Normalization

> **Retrospective Documentation Notice:** This report was reconstructed retrospectively from `video_io.py`, `preprocess.py`, `tests/test_video_io_and_preprocess.py`, initial commit `4f70812`, and the preserved preview artifact `output/stage2_lighting_preview.mp4`. Exact per-frame Stage 2 standalone FPS, latency percentiles, and per-frame CLAHE activation counts from the original Stage 2 terminal run were not persisted to JSON/disk and are therefore marked `N/A`.

---

## 1. Video Input Implementation (`video_io.py`)

- **Unified Source Support (`FrameSource`):**
  - Handles offline video files sequentially (`cv2.VideoCapture`) without frame dropping, and live webcam / RTSP sources via a background reader thread pushing into a bounded `deque(maxlen=live_buffer_size)` with `dropped_frames` accounting.
  - Automatically computes aspect-preserving processed dimensions (`960x540` -> `640x360` for `data/conveyor.mp4`) once at ingress.
- **Monotonic Timestamp & Discontinuity Discipline:**
  - Uses actual finite, strictly increasing presentation timestamps (`TimestampQuality.SOURCE_PTS`) for files and monotonic capture timestamps (`TimestampQuality.MONOTONIC_CAPTURE`) for live streams.
  - Invalid, duplicate, or backward PTS samples fall back smoothly to `last_timestamp + 1 / declared_fps` (`TimestampQuality.CONSTANT_FPS_FALLBACK`) without backward steps or artificial velocity spikes.
  - Flags `DiscontinuityReason` (`STREAM_START`, `RECONNECT`, `RESOLUTION_CHANGE`, `TIMESTAMP_GAP`) and tracks `frames_read`, `frames_emitted`, `dropped_frames`, `corrupted_frames`, and `fallback_timestamps` in `StreamMetrics`.
- **Resilience & Security:**
  - Distinguishes clean EOF from corrupt reads and transient disconnects (bounded exponential-backoff reconnects for live sources); shuts down live reader threads cleanly on `close()`.
  - Redacts RTSP/HTTP credentials via `mask_source_credentials()` prior to logging or raising `SourceOpenError` / `SourceReadError`.

---

## 2. Adaptive Lighting Normalization (`preprocess.py`)

- **Lightweight Stats & Hysteresis (`LightingNormalizer`):**
  - Computes mean luma and contrast (std dev) on a strided `raw_gray[::4, ::4]` subsample (1/16th of pixels).
  - Applies CIE LAB L-channel CLAHE (`cv2.createCLAHE`) selectively when `mean_luma < low_brightness_threshold` or `std_luma < low_contrast_threshold`, using `brightness_hysteresis` to avoid frame-to-frame flickering.
- **Motion-Safety Guarantees:**
  - Always preserves the **unenhanced `raw_gray`** stream inside `FramePacket.raw_gray` so downstream optical-flow belt speed estimation (`Stage 7`) never mistakes CLAHE activation/deactivation for physical belt movement.
  - Emits `lighting_jump = True` when frame-to-frame luma shift meets `lighting_jump_threshold`.
  - Documented physical boundary: CLAHE redistributes existing 8-bit contrast and cannot recover detail clipped by severe 255 specular glare or pitch-black noise floors.

---

## 3. Preserved Artifacts & Test Verification

| Item | Evidence Status | Observed Detail |
|---|---|---|
| Input Source (`data/conveyor.mp4`) | Verified on disk | `2,160` frames, `960x540` source -> `640x360` processed, `24.0 FPS` |
| Lighting Preview (`output/stage2_lighting_preview.mp4`) | Verified (`2,275,457` bytes) | `240` side-by-side frames at `1280x360`, `24.0 FPS` (`10.0 s` sample) |
| Stage 2 Standalone FPS / Avg / p95 Latency | `N/A` | Historical standalone stdout metrics not persisted to disk |
| Dropped Frames / PTS Quality (`data/conveyor.mp4`) | Verified in later integrated runs | `0` dropped frames, `2,160 / 2,160` valid frames (`source_pts`) |

**Automated Tests (`tests/test_video_io_and_preprocess.py` — `8` passing tests):**
- `test_offline_eof_and_resource_cleanup`
- `test_missing_or_empty_source_raises_explicit_error`
- `test_invalid_duplicate_backward_and_fallback_timestamps`
- `test_timestamp_gap_triggers_discontinuity`
- `test_resolution_change_marks_discontinuity_and_rebuilds_size`
- `test_live_bounded_buffering_and_thread_cleanup`
- `test_live_reconnect_and_rtsp_credential_redaction`
- `test_adaptive_clahe_hysteresis_raw_gray_and_lighting_jump`

---

## 4. Known Limitations

- **Live Backend Buffering:** Python's `deque(maxlen=...)` bounds queued application frames, but FFmpeg/GStreamer/OS capture backends may still retain internal driver frames before `read()`.
- **Editor Diagnostics History:** Initial local Pylance `import cv2` errors were resolved via workspace `.venv` configuration (`pyrightconfig.json` added cleanly in commit `4f70812` and kept portable).
- **CLAHE Activation on Synthetic Clip:** Based on subsequent Stage 3 comparison (`STAGE4_EVALUATION.md` / pipeline defaults), `enable_lighting_normalization` defaults to `False` (`PreprocessConfig`) unless explicitly enabled (`--lighting-norm`), leaving original frames active by default on `data/conveyor.mp4`.
