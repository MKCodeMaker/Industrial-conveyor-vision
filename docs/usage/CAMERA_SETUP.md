# Camera Configuration and Calibration Guide

This guide explains how to configure ROIs, counting boundaries, live camera streams, perspective calibration, and independent reference evaluation for new conveyor cameras or video sources.

---

## 1. Selecting Suitable Footage

Use an authorized video or fixed camera with a stable mount, visible bottle bodies, adequate lighting, low motion blur, and a broad, textured belt surface. Keep stationary metal rails and background outside the belt measurement polygon—a wide unobstructed belt strip gives substantially higher optical-flow coverage than the narrow `~13.7 px` side-view strip in the synthetic development clip.

---

## 2. Configuring Measurement Geometry

All spatial CLI overrides use **normalized coordinates** in `[0.0, 1.0]`, where `(0, 0)` is top-left and `(1, 1)` is bottom-right. Convert any pixel coordinate at processed resolution `(W, H)` via `(x / W, y / H)`.

| Argument | Purpose |
|---|---|
| `--bottle-roi` | Four ordered polygon vertices `(x1 y1 ... x4 y4)` for bottle tracking/counting |
| `--belt-roi` | Four ordered polygon vertices covering visible moving belt texture |
| `--line` | Two counting-line endpoints `(x1 y1 x2 y2)` |
| `--direction` | Forward travel vector `(dx dy)` (e.g. `1 0` left-to-right, `-1 0` right-to-left) |
| `--target-width` | Processed frame width (`640` default; must match calibration) |
| `--lighting-norm` | Enable optional adaptive CLAHE normalization (off by default) |

Example configuration for a left-to-right camera (`data/factory.mp4`; replace coordinates with measured geometry for your camera):

```powershell
python main.py --source data/factory.mp4 --imgsz 640 --threads 4 --target-width 640 --bottle-roi 0.05 0.2 0.95 0.2 0.95 0.8 0.05 0.8 --belt-roi 0.1 0.6 0.9 0.6 0.9 0.78 0.1 0.78 --line 0.5 0.2 0.5 0.8 --direction 1 0 --log output/logs/factory_initial.jsonl
```

Start with `--imgsz 640` to verify detection, counting, and belt coverage before evaluating `--imgsz 480`. The default coordinates in `config.py` are tuned strictly for `data/conveyor.mp4`, not universal factory cameras.

---

## 3. Live Camera & RTSP Sources

Replace `--source data/factory.mp4` with `--source 0` for webcam index `0`, or `--source "rtsp://camera-host/stream"` for an authorized RTSP feed. Keep credentials local and never commit private stream URLs (`mask_source_credentials()` redacts credentials in logs). Always validate backend buffering, dropped frames, and reconnection behavior on the target hardware.

---

## 4. Physical Speed Calibration (Optional)

Without calibration, speeds are reported in pixels per second (`px/s`). To estimate belt-plane speeds in centimeters per second (`cm/s`), run the OpenCV calibration utility (`calibration.py`).

### Four-Point Planar Homography (Recommended)

Measure a physical rectangle on the flat belt plane (`z = 0`) and click its four corners in perimeter order:

```text
   P1 ---------> P2   forward travel / measured length (cm)
    |            |
    |            |    measured width (cm)
   P4 ----------- P3
```

The first edge `P1 -> P2` defines positive belt travel; `P2 -> P3` defines the width. UI markers show `P1–P4` (indexed `P0–P3` internally).

```powershell
python calibration.py --source data/factory.mp4 --target-width 640 --mode homography_4pt --out factory_calibration.json --preview-out output/factory_calib_grid.png --rectified-out output/factory_calib_rect.png
```

Click the 4 corners, press lowercase `c` or `Enter` to confirm, inspect the projected grid, and press lowercase `s` or `Enter` to save (press lowercase `r` to reset, or `q` / `Esc` to cancel). You can also pre-supply measured dimensions with `--length-cm` and `--width-cm`, or pixel coordinates via `--points`.

Run the pipeline with your calibration file and a dedicated log prefix:

```powershell
python main.py --source data/factory.mp4 --imgsz 640 --threads 4 --target-width 640 --calib factory_calibration.json --bottle-roi 0.05 0.2 0.95 0.2 0.95 0.8 0.05 0.8 --belt-roi 0.1 0.6 0.9 0.6 0.9 0.78 0.1 0.78 --line 0.5 0.2 0.5 0.8 --direction 1 0 --log output/logs/factory_calibrated.jsonl
```

Keep camera calibration files local and outside Git (`.gitignore` excludes `calibration.json`; verify custom filenames before staging).

### Two-Point Approximate Fallback

If four coplanar corners are unavailable, use a two-point measured segment aligned with belt travel:

```powershell
python calibration.py --source data/factory.mp4 --target-width 640 --mode scale_2pt_approx --out factory_calibration_approx.json
```

Enter `--distance-cm` (or type at the prompt). Two-point scaling ignores perspective foreshortening and marks speeds as approximate (`~` / `[APPROX]`).

### Calibration Safety & Limitations

- Homography assumes upright bottle contact points (`bbox.bottom_center`) lying on the belt plane (`z = 0`); tilted bottles, tall bottle parallax, and unmodeled lens distortion introduce physical error.
- `calibration.py` checks `source_identity`, `processed_size`, coordinate convention, matrix invertibility, and a viewpoint fingerprint; major scene/illumination shifts can trigger rejection even without physical camera motion. Revalidate calibration rather than bypassing guards.
- See [Stage 5 Calibration Report](../evaluation/STAGE5_EVALUATION.md) for mathematical validation details.

---

## 5. Validating on New Footage

Annotate actual crossings, stop intervals, and independent synchronized speed references (e.g., tachometer for belt speed and measured distance/time for bottles). Add a new entry to a manifest following [`ground_truth.json`](../../ground_truth.json) and the external speed reference schema in [Stage 10.1 Evaluation Report](../evaluation/STAGE10_1_EVALUATION.md) rather than reusing synthetic ground truth.
