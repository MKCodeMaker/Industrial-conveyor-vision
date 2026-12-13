# Stage 5 Evaluation Report — Perspective Calibration

> **Accuracy Notice:** All perspective validation metrics below were measured on **synthetic geometric transforms** (`tests/test_calibration.py`), not on a physical factory conveyor with measured ground-truth dimensions. Synthetic mathematical round-trip accuracy proves algebraic correctness of the homography implementation, **not** real-world physical accuracy (which additionally depends on lens distortion, click precision, belt flatness, and actual tape-measured distances).

## 1. Calibration Modes & Mathematical Approach

Implemented in `calibration.py` (`BeltCalibration`):

1. **`homography_4pt` (Validated Planar Homography):**
   - Solves a $3 \times 3$ projective homography $H$ (`cv2.getPerspectiveTransform`) from 4 ordered, strictly convex, non-collinear pixel corners to a measured physical rectangle `(length_cm, width_cm)` on the horizontal belt plane ($z = 0$).
   - **Geometry & stability checks:** Rejects near-coincident points (`< 5 px`), collinear triples (`< 25 px²`), concave/self-intersecting ordering (mixed edge cross-product signs), non-positive physical dimensions, singular matrices (`|det(H)| < 1e-12`), projective horizon crossings ($w \le 0$), and ill-conditioned quads via a dimensionless normalized condition number (`cond(H_norm) <= 5000.0`).
   - **Vectorized transforms:** `pixel_to_world()` and `world_to_pixel()` support both single `Point2D` and `(N, 2)` NumPy batches via homogeneous matrix multiplication.
   - **Speed compatibility helpers:** `transform_contact_point(bbox)` transforms `bbox.bottom_center` (belt plane) instead of elevated `bbox.center`; `transform_displacement_endpoints(p_prev, p_curr)` transforms start and end optical-flow points separately before subtraction.
2. **`scale_2pt_approx` (Explicitly Approximate Fallback):**
   - Computes an isotropic `cm/px = distance_cm / ||P1 - P0||` scale between two points. Clearly tagged `is_approximate=True` and never silently substituted for a 4-point homography; ignores perspective foreshortening away from the segment.
3. **`uncalibrated` (Pixel-Space Fallback):**
   - Keeps measurements in `px/s` (`SpeedUnits.PX_PER_S`) when no verified physical measurements exist. No physical dimensions are fabricated.

## 2. Coordinate Conventions

- **Pixel space:** Fixed processed frame resolution `(processed_width, processed_height)` (`640x360` for `data/conveyor.mp4`).
- **World belt plane (`z = 0`):**
  - `P0 -> (0, 0)` cm
  - `P1 -> (length_cm, 0)` cm (`+X`, nominal belt travel direction `(1.0, 0.0)`)
  - `P2 -> (length_cm, width_cm)` cm
  - `P3 -> (0, width_cm)` cm (`+Y`, cross-belt width axis)
- **Persistence (`calibration.json`):** Stores mode, pixel points, physical dimensions (when available), $H$, $H^{-1}$, `processed_size`, credential-masked `source_identity`, `coordinate_convention`, `world_belt_direction`, independent `validation_error_cm`, and a `viewpoint_fingerprint`. Compatibility checks reject mismatched resolution, source identity, coordinate convention, or scene fingerprint.

## 3. Why `data/conveyor.mp4` Remains Uncalibrated (`px/s`)

Visual inspection of frame 0 of `data/conveyor.mp4` (`640x360`) shows:
1. It is synthetic footage with **no verified physical dimensions (`cm`)** — no physical belt measurements were invented or assumed.
2. Its near-side-view rendering shows only a **~19-pixel-tall** belt surface strip (`y ≈ 232..251`), which is ill-conditioned along the cross-belt (`y`) axis for 4-point coplanar calibration. Clicking below `y ≈ 251` hits the vertical stationary rail; clicking above `y ≈ 232` hits elevated bottle bodies or the background wall.

Accordingly, `data/conveyor.mp4` stays in honest `uncalibrated` (`px/s`) mode.

## 4. Test & Synthetic Validation Results

- **Dependency check:** `.venv\Scripts\python.exe -m pip check` → `No broken requirements found.`
- **Automated suite:** `.venv\Scripts\python.exe -m pytest -v` → **`59 passed in 3.94s`** (`48` existing Stage 1–4.1 tests + `11` new Stage 5 tests in `tests/test_calibration.py`).
- **Synthetic mathematical validation (not real-world physical accuracy):**
  - Identity/affine transform round-trip error (`pixel_to_world` ↔ `world_to_pixel`): `< 1e-3 cm` / `< 1e-3 px`.
  - Synthetic perspective trapezoid (`120 × 60 cm` on `640×360`) evaluated on **5 independent interior points not used to fit `H`**: `rmse_cm < 1e-2 cm`, `max_error_cm < 1e-2 cm`, independent diagonal segment error `< 1e-2 cm`.
  - Perspective foreshortening verified (`40 px` shift near far edge maps to `> 1.4x` more `cm` than near bottom edge).
  - Negative/safety tests passed for collinear, duplicate, Z-ordered/bowtie, concave, razor-thin ill-conditioned quads, invalid dimensions, horizon crossings ($w \le 0$), missing/corrupt/singular JSON files, and resolution/source/viewpoint mismatches.

## 5. Pipeline Consistency & Regression Check (`data/conveyor.mp4`)

Reprocessed all 2,160 frames with:
```powershell
.\.venv\Scripts\python.exe verify_stages_1_4.py --no-video --events-log output/stage4_verify_events.jsonl --gt-json stage4_kymograph_gt.json
```
- **Counting & GT match:** `confirmed_count = 71`, `uncertain_count = 0`, `reverse_count = 0`, `matched_tp = 71`, `missed_fn = 0`, `duplicate_or_fp = 0`, `precision = 1.0`, `recall = 1.0`, `false_counts_during_stop = 0`.
- **Observed CPU timing:** `detector_avg_latency_ms = 58.06 ms`, `detector_p95_latency_ms = 100.45 ms`, `end_to_end_wall_sec = 138.98 s` (`15.54 FPS`), compared to `18.70 FPS` (`115.53 s`) in the earlier Stage 4.1 `--no-video` run. Note: `verify_stages_1_4.py` does not invoke `calibration.py`; this `18.70 -> 15.54 FPS` difference reflects unisolated CPU/OS scheduling variance rather than Stage 5 calibration overhead (no controlled benchmark was run).

## 6. Manual Calibration & Preview Commands

```powershell
# Interactive 4-point calibration on real footage with measured belt markings
# Controls: Left-click P1..P4 | 'r' reset | 'c'/Enter preview | 's'/Enter save | 'q'/Esc cancel
.\.venv\Scripts\python.exe calibration.py --source path\to\real_belt.mp4 --mode homography_4pt --out calibration.json

# Interactive approximate 2-point scale (near-overhead only)
.\.venv\Scripts\python.exe calibration.py --source path\to\overhead.mp4 --mode scale_2pt_approx --out calibration.json

# Non-interactive calibration + grid & rectified preview generation (example synthetic demo)
.\.venv\Scripts\python.exe calibration.py --source path\to\clip.mp4 --mode homography_4pt --length-cm 120 --width-cm 60 --points 180 120 460 120 560 300 80 300 --out output/demo_calib.json --preview-out output/grid_preview.png --rectified-out output/rectified_preview.png
```

## 7. Known Limitations

- **Viewpoint fingerprint sensitivity:** `viewpoint_fingerprint` hashes the entire quantized `32x18` grayscale frame rather than masking out the conveyor belt/bottle region. As a result, **moving bottles occupying significant frame area or large whole-scene illumination shifts** can invalidate the fingerprint even when the camera has not moved.
- **Belt-plane (`z = 0`) assumption:** Homography assumes tracked points lie on the flat belt surface; elevated features (e.g., bottle caps/centers) incur parallax error under oblique viewpoints.
- **No lens-distortion model:** Standard planar homography does not correct severe fisheye/barrel lens distortion.
- **No real-world physical calibration run yet:** Only synthetic calibration transforms have been validated; physical accuracy on an actual factory conveyor remains untested until real measured footage is provided.
