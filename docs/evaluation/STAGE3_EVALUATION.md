# Stage 3 Evaluation Report — Baseline Bottle Detection & ByteTrack Tracking

> **Retrospective Documentation Notice:** This report was reconstructed retrospectively from `detector.py`, `tracker.yaml`, `tests/test_detector.py`, initial commit `4f70812`, `STAGE4_EVALUATION.md`, and preserved Stage 3 preview artifacts (`output/stage3_geometry_preview.png`, `output/stage3_tracks_preview.mp4`). Historical standalone Stage 3 terminal latency logs and original-vs-CLAHE delta counts were not saved to disk and are marked `N/A`.

---

## 1. Detector & ByteTrack Configuration (`detector.py`, `tracker.yaml`)

- **Model & Runtime (`BottleDetectorTracker`):**
  - CPU-only `Ultralytics YOLO` (`yolo11n.pt`) invoked via `model.track(..., persist=True, tracker="tracker.yaml", classes=[39], device="cpu")`.
  - Class mapping validated dynamically at initialization against `model.names` (`{39: "bottle"}`), refusing silently mismatched models.
- **ByteTrack Alignment (`tracker.yaml`):**
  - Supported Ultralytics ByteTrack settings aligned with `DetectorConfig.conf_threshold = 0.10`:
    - `tracker_type: bytetrack`
    - `track_high_thresh: 0.25`
    - `track_low_thresh: 0.10`
    - `new_track_thresh: 0.25`
    - `track_buffer: 30`
    - `match_thresh: 0.80`
    - `fuse_score: True`
  - Alignment check (`_verify_tracker_alignment()`) ensures detector confidence does not prune low-confidence candidates needed by ByteTrack's second-stage association.
- **Spatial Filtering & Session Continuity:**
  - Filters detections against `geometry.belt_polygon` (bottom-center contact point or box center) and `geometry.min_box_area_px` (`0.0004 * 640 * 360 = 92.16 px^2`) without inventing missing detections or fake track IDs.
  - Resets Ultralytics tracker predictors on stream discontinuities and namespaces `Track.session_id` (`<session>-r<reset_epoch>`) so prior track IDs never collide after stream restarts.

---

## 2. Verified Artifacts & Tests

| Artifact / Metric | Verified State | Observed Details |
|---|---|---|
| Geometry Overlay Preview (`output/stage3_geometry_preview.png`) | Verified (`87,960` bytes) | `(360, 640, 3)` inspecting bottle ROI, belt ROI & counting line |
| Tracking Preview Video (`output/stage3_tracks_preview.mp4`) | Verified (`35,355,835` bytes) | `2,160` frames at `640x360`, `24.0 FPS` |
| Standalone Stage 3 FPS / p95 Latency | `N/A` | Standalone stdout timings not archived (Stages 1–4 combined avg `18.69–21.22 FPS` detector reported in `STAGE4_EVALUATION.md`) |
| Original vs. CLAHE Standalone Stage 3 Table | `N/A` | Historical comparison output not saved to JSON (original frames kept as default via `PreprocessConfig.enable_lighting_normalization = False`) |
| ROI Track Volume (`data/conveyor.mp4`, Stage 4 check) | `21,282` raw / `18,582` ROI tracks | Verified in `STAGE4_EVALUATION.md` at `imgsz=640` |

**Automated Tests (`tests/test_detector.py` — `5` passing tests):**
- `test_tracker_yaml_aligned_with_detector_conf`
- `test_class_mapping_validation`
- `test_empty_and_untracked_detections_return_no_fake_tracks`
- `test_roi_and_area_filtering_keeps_valid_small_bottles`
- `test_discontinuity_resets_tracker_and_updates_session_epoch`

---

## 3. Known Limitations Recorded at Stage 3

- **Synthetic Validation Only:** Pretrained COCO `yolo11n.pt` + ByteTrack detections on `data/conveyor.mp4` validate prototype plumbing on animated bottles and do not prove detection recall on real CCTV clear PET glare, condensation, motion blur, or tilted/lying bottles.
- **No Unobserved Inference Skipping:** Inference runs sequentially on every emitted frame (`allow_frame_skip = False`) to preserve deterministic ByteTrack association.
- **Bottle-Only Assumption:** Tracks COCO class `39` (`bottle`) exclusively; assumes only plastic bottles appear in active ROI unless a custom model is trained.
