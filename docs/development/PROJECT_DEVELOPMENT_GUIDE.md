# Industrial Conveyor Vision System — Project Development Guide

## How to use
Paste Step 0 into a new coding-agent session. Then paste one numbered step at a time. Run its tests and inspect the changed files before proceeding. Do not ask the agent to implement every step at once. Use the original assignment as the authority if any requirement differs from this pack.

## Step 0 — Master context

```text
Act as a senior industrial computer-vision and edge-AI engineer. Help me build the Industrial Conveyor Vision System, a real-time conveyor belt monitoring prototype. I am using plastic bottles of different sizes, colours and transparency levels as my test objects.

GOAL
From one fixed CCTV-style camera, at a slightly off-angle viewpoint and at most 720p, output:
1. Cumulative number of bottles crossing a configured counting line in the allowed direction.
2. Speed of each tracked bottle along the belt direction.
3. Independent speed of the conveyor surface, not inferred from bottle movement.

OPERATING CONDITIONS
- Different sizes, colours, clear bottles and partially filled bottles.
- Touching bottles, partial occlusions, merged/split detections, missed detections and ID switches.
- Irregular gaps and clusters, slowing, stopping and restarting.
- Changing illumination, glare, shadows and sudden exposure changes.
- Bad frames, stream interruptions and variable frame timing.

ARCHITECTURE AND CONSTRAINTS
- Python 3.10+ (verify supported version), OpenCV, NumPy, Ultralytics and required lightweight runtime dependencies. Use pytest for tests and optional ONNX/ONNX Runtime/export dependencies for optimization; document and pin tested versions.
- Start with pretrained YOLO11n and ByteTrack on CPU. Default to the COCO bottle class (39); confirm model class names and allow custom weights/class mappings. This class does not distinguish glass from plastic; assume a plastic-only line unless a custom classifier is validated.
- Develop and validate a PyTorch baseline before ONNX optimization. Measure actual end-to-end performance; do not promise a particular FPS without evidence.
- A fixed camera, visible belt surface/texture and measurable reference distances are assumed. Make geometry configurable. Do not assume the camera is perfectly overhead.
- Keep counting independent from belt-speed availability. Do not use bottle velocity as a fallback belt measurement.
- Never infer the number of touching mixed-size bottles from bounding-box area alone. Preserve confirmed identities when possible; report unresolved events as uncertain. Do not present estimates as exact counts.
- Report unavailable/stale measurements as UNKNOWN, not zero. Report cm/s only with measured physical calibration; otherwise report px/s with explicit units.
- Use source timestamps (video presentation timestamps when reliable, declared FPS fallback for constant-rate files; capture monotonic timestamps for live sources). Record timestamp quality, reject invalid/non-increasing timestamps, and handle long gaps explicitly. Do not use inference time as motion time.
- Use typed, modular, testable code, structured logging, bounded in-memory history and configuration validation. No fabricated test results or performance measurements. No silent exception swallowing. Do not expose RTSP credentials in logs.
- Keep offline replay deterministic and sequential. For live input use bounded buffering; report dropped frames and reconnect discontinuities.

PROJECT STRUCTURE
Industrial-conveyor-vision/
  config.py
  models.py          shared typed data contracts
  video_io.py
  preprocess.py
  detector.py
  tracker.yaml
  counter.py
  calibration.py
  speed.py
  belt_speed.py
  overlay.py
  main.py
  export_model.py
  evaluate.py
  ground_truth.json
  tests/
  videos/
  output/
  requirements.txt
  requirements-dev.txt
  README.md
  .gitignore

WORKFLOW RULES
- Implement only the requested step. Preserve working APIs and previous functionality; explain any necessary interface changes.
- If editing an existing repository, inspect it first and avoid unrelated edits.
- For every step, return changed files, design rationale, exact Windows PowerShell commands, tests and expected behavior. Run tests if tools permit; clearly distinguish actual results from unexecuted commands.
- Keep implementation simple before adding optimizations. Do not invent unsupported library methods or configuration arguments; verify against the installed version or official docs.
- I will write my own final design explanations and disclose AI assistance where required by the assignment.

Reply only READY. Wait for my next numbered step.
```

## Step 1 — Project skeleton, configuration and contracts

```text
Create requirements.txt, requirements-dev.txt, .gitignore, config.py, models.py and minimal module stubs. Verify dependencies against the chosen Python/Ultralytics versions. Add optional ONNX tooling separately or clearly document how to install it. Do not install unneeded heavy dependencies.

Use grouped, typed configuration with validation: source, target width (start at 640), model weights, class mapping (bottle only), confidence/NMS thresholds, tracker config, minimum box area, normalized belt polygon and counting line endpoints, forward direction, dead-zone width, track confirmation, timestamp gap limits, speed filter parameters and units, belt ROI/quality thresholds, lighting settings, output paths and performance limits. Defaults are starting values, not universal thresholds. Add CLI overrides for settings used by the pipeline. Validate coordinates, ROI, nonzero line/direction and thresholds.

Define shared FramePacket (frame, timestamp, source index, timestamp quality, discontinuity), Track (ID, bounding box, confidence, class, observed/predicted status), CountEvent (event ID, track ID, timestamp, status, reason), SpeedEstimate (value or None, units, confidence/status). Keep counter and speed logic independent of OpenCV imports. Explicitly document coordinate convention (all processed pixel coordinates at a fixed configured resolution; normalized geometry converted once). Add basic import/config tests.
```

## Step 2 — Video input and lighting

```text
Implement video_io.py and preprocess.py. FrameSource supports file, webcam and RTSP. Offline: sequential frames, reliable source timestamps or marked constant-FPS fallback. Live: capture-time monotonic timestamps, latest-frame bounded buffer, frame indices and dropped-frame metrics. Reconnect with bounded backoff, timeout where backend supports it and clean shutdown. Mark discontinuities; distinguish EOF, temporary loss and fatal error.

Resize preserving aspect ratio once at input. Detect resolution changes and require recalibration or rebuild geometry safely. LightingNormalizer measures brightness and contrast on a small sample, applies CLAHE selectively with hysteresis, and flags sudden lighting changes for motion-estimator reset. Preserve an original grayscale stream for belt optical flow so switching enhancement does not create artificial motion. Add raw/processed preview and tests for EOF and timestamp validation. Do not claim live latency is bounded by the reader alone: backend buffering can still occur.
```

## Step 3 — Baseline detection and tracking

```text
Implement detector.py and a custom ByteTrack tracker.yaml based on the installed version's supported keys. Use YOLO11n .pt on CPU and model.track(..., persist=True, tracker=..., classes=[bottle class], device='cpu') on consecutive frames. Verify class mapping for custom weights. Configure low detection confidence consistently with ByteTrack low/high/new-track thresholds so low-confidence association is not accidentally disabled.

Return typed Track records only. Handle no detections and boxes without IDs. Keep a fixed coordinate system. Filter by belt ROI/contact point and plausible area with care not to discard small bottles. Record detection/tracking latency. Reset tracking on new clips and stream discontinuities using a supported mechanism. Do not reuse IDs across sessions without a session namespace.

Validate on a normal clip and one crowded mixed-size clip. Draw boxes and IDs for inspection; do not count yet. Tune on development clips only. A background-subtraction fallback is optional, not part of the MVP: moving belt texture, shadows and stationary bottles can make it unreliable. If the model merges bottles or misses clear plastic repeatedly, record this limitation and consider Step 10.
```

## Step 4 — Directional counting and tests

```text
Implement counter.py and tests/test_counter.py. A pure-logic LineCounter consumes tracks and timestamps and emits confirmed count events and separately recorded uncertain events.

Use the signed perpendicular distance to a finite counting-line segment, orient its normal with the configured forward direction, require the track to be confirmed upstream and subsequently downstream beyond a dead zone, and require valid intersection within the line segment and ROI. Require configurable consecutive observed samples on each side; permit a bounded short gap with plausible motion. A predicted-only position cannot confirm a count. Objects first detected downstream must not count. Count a confirmed physical identity once; reverse crossings do not increment. Jitter/stationary objects do not increment. Keep count independent of the belt speed estimate.

Handle temporary occlusions using ByteTrack history first. Add conservative ID-switch reconciliation only when motion, position, box size/overlap, timing and one-to-one matching support it; never suppress every nearby new ID by distance alone. Preserve the history of confirmed identities across short gaps. Flag ambiguous merged/split detections near the line instead of multiplying box area by an assumed bottle size. Keep confirmed counts separate from uncertainty. Use bounded track state and a durable event log; prevent ID reuse across sessions from corrupting totals. Explicitly document reconnect semantics and possible unobserved crossings.

Tests: normal, uneven spacing, mixed bottle sizes, two touching but separately detected bottles, a single large bottle, ambiguous merged box, merge/split with recovered IDs, stop on line then resume, jitter, brief missed frames, ID switch before/after crossing, close consecutive distinct bottles, reverse crossing, first appearance downstream, out-of-segment crossing, expired track and stream reset. Assert exact counts and uncertainty status where applicable. Synthetic tests verify logic, not detector accuracy.
```

## Step 5 — Perspective calibration

```text
Implement calibration.py with interactive CLI for first processed video frame. Select four ordered non-collinear points defining a known rectangle on the belt plane; enter measured length/width in cm. Validate geometry, compute homography and store points, physical dimensions, processed frame size, source identity and mapping in calibration.json. Verify projected reference distances and show validation error using independent measured points if available.

Support two-point scale only as an explicitly approximate local/near-overhead method. With no valid physical calibration use px/s. Never assume bottle nominal dimensions or AI-generated scene dimensions are measured ground truth. Ensure input coordinates and calibration resolution match; invalidate if camera moves. Explain the belt-plane assumption. Include tests for known synthetic transforms and invalid input.
```

## Step 6 — Individual bottle speed

```text
Implement speed.py and tests/test_speed.py as pure logic. Pass calibrated world points into the estimator (no OpenCV dependency). For upright bottles use bottom-centre as an approximate belt contact point; for lying bottles select a consistent suitable reference point and document limitations. Project movement onto a normalized belt direction in the same coordinate space and units as the measurement. Compute signed velocity from position and actual timestamp differences, then robust smoothing (median/EMA or time-window regression).

Require minimum valid observed samples, reject implausible outliers, reset after long gaps or ID changes, and report UNKNOWN until enough valid observations exist. Use separate stop/start thresholds and dwell time; report zero only after reliable stationary evidence. Track measurement age and confidence. Compute relative speed only when valid object and belt estimates share units, axis and comparable times. Keep bounded history.

Tests: constant known velocity, irregular timestamps, duplicate timestamps, stationary jitter, slowdown/stop/restart, reverse motion, missing observations, ID reset and stale/unknown values.
```

## Step 7 — Independent belt speed

```text
Implement belt_speed.py and tests/test_belt_speed.py. Measure only a visible strip of the moving belt, excluding stationary rails and background. Prefer a textured belt or visible moving marks. Use sparse Lucas-Kanade optical flow with feature selection, forward/backward consistency, valid status, plausible displacement and MAD-based outlier rejection. Exclude padded object boxes in BOTH previous and current frames. Reject vectors that end outside the belt ROI or in an occluded region.

Convert each valid pair of full-frame feature endpoints through the homography before calculating along-belt displacement; do not transform a displacement vector as if it were a point. Divide by actual elapsed source time. Aggregate robustly. Fallback phase correlation only for a sufficiently textured, unobstructed belt strip; check response and plausible shift, and validate on synthetic translations. Neither method can recover reliable motion from a uniform/fully occluded belt. Do not substitute bottle motion or output zero when features fail.

Return speed, units, state (MOVING/SLOW/STOPPED/UNKNOWN), confidence/quality and reason. Reset feature history on sudden illumination changes, long gaps or camera shifts; report UNKNOWN until recovered. Confirm STOPPED through repeated high-quality near-zero displacement, not failed tracking. Smooth valid estimates and report stale age. Use configurable hysteresis, texture/response checks, and separate px/s vs cm/s thresholds. Add tests with independently moving surface and objects, constant translation, actual stop, textureless ROI, occlusion, lighting jump and invalid timestamps.
```

## Step 8 — Integrate the pipeline and overlay

```text
Implement main.py and overlay.py. Pipeline: capture -> lighting -> detector/tracker -> counting and independent belt measurement -> calibrated object speed -> overlay/log/output. CLI --source, --out, --no-display, --calib, --log. Allow file or webcam and optional RTSP. Show confirmed count, unresolved events, per-bottle ID/speed, belt speed/state/quality, units, counting line/dead zone, belt ROI, processing FPS, dropped frames and latency. Show UNKNOWN when unavailable. Log count events separately from per-frame measurements; use timestamped CSV or JSONL, no unbounded event list.

Use safe output paths, valid VideoWriter and proper cleanup on EOF, Esc/Q, Ctrl-C and errors. Preserve source timing when practical; document any constant-rate output approximation. Do not overwrite raw footage. Keep full sequential offline processing. For live streams, report effective FPS, frame age and drops. Start without extra inference skipping. Only add frame-skipping if measured necessary and an explicit supported tracker-prediction/update path is implemented and tested against missed crossings. Do not claim that skipped model.track calls advance ByteTrack automatically.

Provide a short smoke-test command and integration tests using mocked detectors and synthetic tracks, plus manual validation instructions on real footage.
```

## Step 9 — ONNX optimization and benchmark

```text
Implement export_model.py after the baseline works. Export the same YOLO11n weights to FP32 ONNX using supported version-specific arguments and explicitly required ONNX packages. Load the exported model with the supported runtime, verify detection and tracking integration, and check that class mapping and image sizing are unchanged. Provide PyTorch fallback if export/runtime fails. Optional quantization only if backend supports it, with representative calibration images when required; measure whether it actually helps.

Benchmark both backends on the same representative held-out clips, same resolution, CPU/thread settings and tracker config. Warm up first. Report model size, detector latency, end-to-end p50/p95 latency, processed FPS, count errors and speed errors; include device, software versions and timing methodology. Separate display/encoding costs from inference and also report total cost. Use real measured data, not dummy-frame speed alone. Keep the better validated configuration, not necessarily the fastest.
```

## Step 10 — Evaluation and optional fine-tuning

```text
Implement evaluate.py and ground_truth.json template. Use separate development and held-out test clips, ideally independent recordings: normal, mixed size/colour, touching, uneven spacing, stop/restart, lighting, empty belt, and belt/object motion disagreement. Label manually observed directional crossings (timestamps and physical identities when feasible), count totals, independently measured speed/time intervals and stop intervals. Keep source provenance (real, AI-generated or synthetic), timestamp quality, calibration and hardware metadata. Never fabricate ground truth.

Reset tracking/counter state for every clip. Report per-clip count, absolute and percentage error (N/A when ground truth is zero), matched crossing precision/recall, missed/duplicate events, uncertain events, false counts during stop, belt-stop detection and recovery delay, object and belt speed MAE/RMSE where verified reference speed exists, valid-speed coverage, FPS, p95 latency and dropped frames. Compare timestamps with a declared tolerance and one-to-one matching. Total count alone can hide cancelling errors. Mark missing metrics N/A. Configurable acceptance thresholds must be explicitly documented as prototype targets rather than claimed employer requirements. Report failure cases honestly.

If pretrained detection is insufficient, only then add extract_frames.py, train.py and dataset.yaml. Split by independent video/recording session BEFORE sampling frames; never allow adjacent frames from the same clip in train and held-out test. Label each visible bottle individually, including touching, clear, mixed-size and difficult examples. Use supported training augmentations and verify their settings; train a nano model on appropriate hardware. Compare on untouched test clips and re-export if improved. Do not claim synthetic or AI-generated footage proves real-world robustness.
```

## Step 11 — Documentation and final submission

```text
Create README.md structure with setup, exact commands, repo tree, configuration/calibration instructions, input/output examples, model and dependency versions, and an ASCII pipeline diagram. Include a reproducible evaluation command and results tables populated only from actual evaluation output. Leave TODO placeholders for my own problem breakdown, engineering decisions, scenario-wise fixes, tradeoffs, limitations, and future improvements. Explain how to recreate the demo and what is untested. Note Ultralytics/model licensing and deployment considerations; do not claim production readiness. Include clear disclosure of simulated or AI-generated footage and AI assistance according to the assignment rules. Do not write personal claims or invent metrics on my behalf.
```

## Submission checklist
- Verify original assignment requirements and allowed AI assistance.
- Run tests and inspect the annotated output on all scenarios.
- Keep raw footage separate from the annotated demo.
- Measure real physical distances and reference motion independently for cm/s validation; if unavailable, report px/s and state the limitation.
- Include actual count/speed accuracy, measured CPU performance, failure cases and reproducible commands.
- Review every file and write your own reasoning. Do not claim accuracy or real-time performance until tested.

## Technical references
- Ultralytics tracking: https://docs.ultralytics.com/modes/track/
- Ultralytics export: https://docs.ultralytics.com/modes/export/
- Ultralytics ONNX: https://docs.ultralytics.com/integrations/onnx/
- OpenCV optical flow: https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html

This pack is a development specification, not a tested implementation. Its architecture and defaults must be verified on the actual footage and target CPU.
