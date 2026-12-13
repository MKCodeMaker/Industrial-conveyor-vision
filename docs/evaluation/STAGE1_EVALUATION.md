# Stage 1 Evaluation Report — Project Skeleton, Configuration & Data Contracts

> **Retrospective Documentation Notice:** This report was reconstructed retrospectively from the Stage 1 implementation bundled in commit `4f70812`, current validated files (`config.py`, `models.py`, `requirements*.txt`, `pyrightconfig.json`, `tests/test_config_and_models.py`), and verified environment state. Standalone historical Stage 1 execution timestamps/logs are marked `N/A`.

---

## 1. Stage 1 Scope Implemented

- **Environment & Exclusions (`.gitignore`, `requirements.txt`, `requirements-dev.txt`):**
  - Isolated Python `3.13.5` virtual environment (`.venv`) configured cleanly without touching global packages.
  - `.gitignore` excludes `.venv/`, caches, `*.pt` / `*.onnx` weights, `output/*` artifacts (preserving `output/.gitkeep`), `*.mp4` video files, credentials, and unrelated local PDFs.
- **Typed Grouped Configuration (`config.py`):**
  - Dataclasses: `SourceConfig`, `DetectorConfig`, `GeometryConfig`, `CounterConfig`, `SpeedConfig`, `BeltSpeedConfig`, `PreprocessConfig`, `OutputConfig`, `RuntimeConfig`, bundled into `AppConfig`.
  - Fixed-resolution coordinate convention: `[0.0, 1.0]` normalized polygons/lines convert once via `AppConfig.compute_processed_size()` (`target_width = 640`, aspect-preserving even height) and `AppConfig.to_processed_geometry()` (`640x360` for `data/conveyor.mp4`).
  - Defaults preserve bottle-only COCO class mapping (`{39: "bottle"}`), `conf_threshold = 0.10`, `max_cpu_threads = 4`, and CLI overrides via `build_cli_parser()` / `load_config()`.
  - Credential hygiene via `mask_source_credentials()` redacting RTSP/HTTP usernames and passwords (`***:***@host`).
- **OpenCV-Free Typed Contracts (`models.py`):**
  - Enums: `TimestampQuality`, `DiscontinuityReason`, `TrackStatus`, `CountStatus`, `SpeedStatus`, `BeltState`, `SpeedUnits`.
  - Records: `BoundingBox` (validated `xyxy`, `.bottom_center`, `.area`), `FramePacket` (with `raw_gray`, `session_id`, `lighting_jump`), `Track` (with `effective_contact_point()`), `CountEvent`, `SpeedEstimate`, `BeltSpeedEstimate`, `ProcessedGeometry` (auto-orients unit normal with `forward_direction`).

---

## 2. Verified Dependency Baseline (CPU-Only)

| Package Set | Pinned Versions (`requirements.txt` / `requirements-dev.txt`) |
|---|---|
| Core Runtime | `opencv-python==5.1.0.95`, `numpy==2.5.5`, `PyYAML==6.0.4`, `ultralytics==8.4.231`, `torch==2.15.0` (CPU), `torchvision==0.29.2`, `lap==0.5.14` |
| Development / Testing | `pytest==9.2.0` |
| Python Runtime | Python `3.13.5` (`.venv`, Windows x64) |

- Editor/type-checker alignment stored cleanly in portable `pyrightconfig.json` (`venvPath: "."`, `venv: ".venv"`).

---

## 3. Unit Tests & Verification (`tests/test_config_and_models.py`)

Currently verified (`15` collected test items across `9` test functions, including `7` parameterized invalid-geometry cases):
- `test_all_stage1_modules_import_cleanly`
- `test_pure_logic_modules_do_not_import_opencv` (verifies `models.py`, `counter.py`, `speed.py` zero `cv2` import boundary)
- `test_default_config_and_geometry_conversion`
- `test_invalid_geometry_raises_value_error` (`7` parametrized geometry cases)
- `test_invalid_other_configs_raise_value_error`
- `test_cli_overrides_and_help`
- `test_cli_rejects_invalid_line_override`
- `test_rtsp_credential_masking`
- `test_shared_data_contracts`

- **Historical Stage 1 standalone execution log / wall-clock timing:** `N/A` (Stage 1–4 were committed together in `4f70812`; all 15 Stage 1 test cases pass in current verification).

---

## 4. Limitations Recorded at Stage 1

- **Synthetic / Prototype Defaults:** Thresholds in `config.py` (ROIs, `min_box_area_norm`, stop/start limits, thread budget) are starting development values calibrated for `data/conveyor.mp4`, not universal factory constants.
- **Detector Scope:** Pre-configured solely for COCO class `39` (`bottle`); clear/deformed industrial bottles unseen in COCO require Stage 10+ validation or fine-tuning.
- **Runtime Stubs:** Downstream stages (`video_io.py`, `preprocess.py`, `detector.py`, `counter.py`, `calibration.py`, `speed.py`, `belt_speed.py`, `overlay.py`, `main.py`, `export_model.py`, `evaluate.py`) started as interfaces/stubs until subsequent stages.
