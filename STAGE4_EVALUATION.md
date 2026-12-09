# Stage 1–4 Evaluation Report

> **Footage Notice:** All video metrics reported below were measured on `data/conveyor.mp4`, which is **synthetic test footage** generated for initial prototype development. Synthetic footage does **not** prove real-world industrial CCTV robustness.

## 1. Scope Verified (Stages 1–4)

- **Stage 1 (`config.py`, `models.py`):** Grouped, validated configuration, CLI overrides, RTSP credential redaction, normalized `[0, 1]` to fixed processed pixel-space geometry conversion, and OpenCV-free typed data contracts.
- **Stage 2 (`video_io.py`, `preprocess.py`):** Sequential offline ingestion via `FrameSource` with aspect-ratio-preserving resize, `SOURCE_PTS` / monotonic timestamp validation, discontinuity signaling, and `LightingNormalizer` (adaptive CLAHE with hysteresis + unenhanced `raw_gray` preservation).
- **Stage 3 (`detector.py`, `tracker.yaml`):** CPU baseline `yolo11n.pt` + ByteTrack (`ultralytics==8.4.231`), class mapping verification (`{39: "bottle"}`), belt ROI / minimum-area filtering, and reset-epoch session namespacing.
- **Stage 4 (`counter.py`):** OpenCV-free `LineCounter` using oriented signed distance to a finite counting-line segment, configurable dead zone, consecutive upstream/downstream observed-frame confirmation, conservative 1-to-1 ID-switch reconciliation, and merged-detection uncertainty flagging.

Stages 5–10 (`calibration.py`, `speed.py`, `belt_speed.py`, `overlay.py`, `main.py`, `export_model.py`, `evaluate.py`) remain stubs and were not executed.

## 2. Test Methodology

1. **Automated Unit Tests (`pytest`):**
   - Command: `.venv\Scripts\python.exe -m pytest -v`
   - Coverage: 42 unit tests across `tests/test_config_and_models.py`, `tests/test_video_io_and_preprocess.py`, `tests/test_detector.py`, and `tests/test_counter.py` (using synthetic tracks, mocked captures/models, and configuration edge cases).
2. **End-to-End Stage 1–4 Clip Verification:**
   - Script: `verify_stages_1_4.py`
   - Command: `.venv\Scripts\python.exe verify_stages_1_4.py --no-video --events-log output/stage4_verify_events.jsonl`
   - Configuration: Default `AppConfig` (`target_width=640`, `weights_path="yolo11n.pt"`, `device="cpu"`, `max_cpu_threads=4`, `conf_threshold=0.10`, `iou_threshold=0.45`, `enable_lighting_normalization=False`).
   - Video encoding and OpenCV display were disabled (`--no-video`) to isolate Stage 1–4 ingestion, inference/tracking, and counting throughput.

## 3. Observed Results on Synthetic Footage (`data/conveyor.mp4`)

| Metric | Observed Value | Notes |
| --- | --- | --- |
| Footage type | **Synthetic** | `data/conveyor.mp4` (not committed to Git) |
| Source / Processed resolution | `960x540` -> `640x360` | Aspect-ratio-preserving resize |
| Declared FPS | `24.0` | Offline sequential replay |
| Frames emitted / Corrupted | `2160` / `0` | All `2160` frames used `source_pts` |
| CLAHE frames / Lighting jumps | `0` / `0` | Adaptive CLAHE disabled by default |
| Raw detections | `21282` | YOLO11n COCO class `39` (`bottle`) |
| Tracks emitted | `18582` | `2700` filtered out by belt ROI; `0` untracked; `0` area-filtered |
| Detector avg / p95 latency | `53.49 ms` / `86.32 ms` | CPU PyTorch baseline (`18.69` detector FPS) |
| End-to-end wall time / FPS | `128.58 s` / `16.80 FPS` | Stages 1–4 without video encoding/display |
| Confirmed forward crossings | `71` | Matches `output/stage4_count_events.jsonl` (`evt-00001`..`evt-00071`) |
| Uncertain events | `0` | No merged/split anomalies flagged on this clip |
| Reverse crossings | `0` | None observed |
| Ground-truth count / speed error | Not evaluated (`N/A`) | Formal `ground_truth.json` evaluation is deferred to Stage 10 |

## 4. Known Limitations

- **Synthetic test data only:** Results on `data/conveyor.mp4` do not validate detection, tracking, or glare/occlusion handling on real industrial CCTV footage.
- **No ground-truth benchmark yet:** `confirmed_count = 71` is the detector + counter output on the synthetic clip; precision, recall, and timestamp-matched error against independent human ground truth are not yet measured (Stage 10).
- **Plastic vs. glass ambiguity:** Pretrained COCO class `39` (`bottle`) does not distinguish plastic bottles from glass bottles.
- **Pixel-space only (no calibration or speed):** Stage 5 perspective calibration (`calibration.py`), Stage 6 bottle speed (`speed.py`), and Stage 7 independent belt speed (`belt_speed.py`) are not yet implemented.
- **CPU PyTorch baseline:** Inference runs on CPU without ONNX Runtime optimization (Stage 9); real-time throughput will drop further when video encoding and GUI rendering are enabled.
- **Default lighting normalization off:** `PreprocessConfig.enable_lighting_normalization` defaults to `False` for the clean synthetic clip and must be enabled (`--lighting-norm`) and validated on darker or glare-heavy real footage.
