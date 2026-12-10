"""Object detection and tracking module (Stage 3): YOLO11n + ByteTrack on CPU.

Design notes
------------
* Uses Ultralytics `model.track(..., persist=True, tracker=..., classes=..., device='cpu')`.
* Verifies configured `class_mapping` against `model.names` on load and checks
  that `DetectorConfig.conf_threshold` is not higher than ByteTrack's
  `track_low_thresh` (otherwise low-confidence detections would be discarded
  before ByteTrack's second-stage association).
* Filters detections by belt ROI polygon (contact point or box center) and
  `min_box_area_px` without inventing missing detections or fake track IDs.
* Resets Ultralytics ByteTrack state on stream discontinuities (reconnect,
  resolution change, timestamp gap) and namespaces `session_id` with a reset
  epoch so track IDs from prior segments never collide.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
from pathlib import Path
import os
import time
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import yaml

from config import DetectorConfig
from models import (
    BoundingBox,
    DiscontinuityReason,
    FramePacket,
    ProcessedGeometry,
    Track,
    TrackStatus,
)

logger = logging.getLogger(__name__)


@dataclass
class DetectorMetrics:
    """Operational detection, filtering, and CPU latency metrics."""

    frames_processed: int = 0
    raw_detections: int = 0
    tracks_emitted: int = 0
    untracked_detections: int = 0
    filtered_out_area: int = 0
    filtered_out_roi: int = 0
    resets: int = 0
    last_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    # Bounded window keeps memory constant during long/live runs (~5.85 GB RAM budget).
    recent_latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=5000))

    @property
    def avg_latency_ms(self) -> float:
        if self.frames_processed == 0:
            return 0.0
        return self.total_latency_ms / self.frames_processed

    @property
    def p50_latency_ms(self) -> float:
        if not self.recent_latencies_ms:
            return 0.0
        return float(np.percentile(np.array(self.recent_latencies_ms, dtype=np.float64), 50))

    @property
    def p95_latency_ms(self) -> float:
        if not self.recent_latencies_ms:
            return 0.0
        return float(np.percentile(np.array(self.recent_latencies_ms, dtype=np.float64), 95))

    @property
    def avg_fps(self) -> float:
        if self.total_latency_ms <= 0.0:
            return 0.0
        return (self.frames_processed * 1000.0) / self.total_latency_ms


def _to_numpy(tensor_or_arr: Any) -> np.ndarray:
    if hasattr(tensor_or_arr, "detach"):
        return tensor_or_arr.detach().cpu().numpy()
    return np.asarray(tensor_or_arr)


class BottleDetectorTracker:
    """CPU YOLO11n + ByteTrack wrapper producing typed `Track` records."""

    def __init__(
        self,
        config: DetectorConfig,
        geometry: ProcessedGeometry,
        max_cpu_threads: int = 4,
        model: Any | None = None,
    ) -> None:
        self.config = config
        self.geometry = geometry
        self._belt_contour = self._build_contour(geometry.belt_polygon)
        self._reset_epoch = 0
        self.metrics = DetectorMetrics()
        self.backend_name: str = "custom"
        self.active_weights_path: str = config.weights_path
        self.fallback_triggered: bool = False
        self.fallback_reason: str | None = None
        self._max_cpu_threads = max(1, max_cpu_threads)

        if model is None:
            torch.set_num_threads(self._max_cpu_threads)
            os.environ.setdefault("OMP_NUM_THREADS", str(self._max_cpu_threads))
            weights = config.weights_path
            is_onnx = str(weights).lower().endswith(".onnx")
            if is_onnx:
                try:
                    if not Path(weights).exists():
                        raise FileNotFoundError(f"ONNX weights file not found: {weights}")
                    self._configure_onnx_session(weights)
                    self._model = YOLO(weights, task="detect")
                    self._attach_onnx_thread_callback(weights)
                    self.backend_name = "onnxruntime"
                    self.active_weights_path = str(weights)
                except Exception as exc:
                    fb = config.fallback_weights_path
                    if not fb or not Path(fb).exists() or Path(fb).resolve() == Path(weights).resolve():
                        raise
                    self.fallback_triggered = True
                    self.fallback_reason = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "ONNX backend failed to initialize (%s); falling back to PyTorch weights %s.",
                        self.fallback_reason,
                        fb,
                    )
                    self._model = YOLO(fb, task="detect")
                    self.backend_name = "pytorch_fallback"
                    self.active_weights_path = str(fb)
            else:
                self._model = YOLO(weights)
                self.backend_name = "pytorch"
                self.active_weights_path = str(weights)
        else:
            self._model = model

        try:
            self.verified_names = self._verify_class_mapping()
        except Exception as exc:
            if (
                model is None
                and str(config.weights_path).lower().endswith(".onnx")
                and not self.fallback_triggered
                and config.fallback_weights_path
                and Path(config.fallback_weights_path).exists()
            ):
                self.fallback_triggered = True
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "ONNX class-mapping validation failed (%s); falling back to PyTorch weights %s.",
                    self.fallback_reason,
                    config.fallback_weights_path,
                )
                self._model = YOLO(config.fallback_weights_path, task="detect")
                self.backend_name = "pytorch_fallback"
                self.active_weights_path = str(config.fallback_weights_path)
                self.verified_names = self._verify_class_mapping()
            else:
                raise
        self._verify_tracker_alignment()

    def _configure_onnx_session(self, weights_path: str) -> None:
        """Validate ONNXRuntime CPUExecutionProvider loadability and thread config."""
        try:
            import onnxruntime as ort
        except Exception as exc:
            raise RuntimeError(f"onnxruntime import failed: {exc}") from exc

        so = ort.SessionOptions()
        so.intra_op_num_threads = self._max_cpu_threads
        so.inter_op_num_threads = 1
        test_sess = ort.InferenceSession(
            weights_path, sess_options=so, providers=["CPUExecutionProvider"]
        )
        del test_sess

    def _attach_onnx_thread_callback(self, weights_path: str) -> None:
        """Enforce exact CPU intra-op thread count inside Ultralytics AutoBackend ORT session."""
        target_threads = self._max_cpu_threads
        bound_done = False

        def _on_predict_start(predictor: Any) -> None:
            nonlocal bound_done
            if bound_done:
                return
            import onnxruntime as ort

            backend = getattr(predictor, "model", None)
            sess = getattr(backend, "session", None)
            if sess is not None:
                if sess.get_session_options().intra_op_num_threads != target_threads:
                    so = ort.SessionOptions()
                    so.intra_op_num_threads = target_threads
                    so.inter_op_num_threads = 1
                    backend.session = ort.InferenceSession(
                        weights_path, sess_options=so, providers=["CPUExecutionProvider"]
                    )
                bound_done = True

        if hasattr(self._model, "add_callback"):
            self._model.add_callback("on_predict_start", _on_predict_start)

    @staticmethod
    def _build_contour(polygon: tuple[tuple[float, float], ...]) -> np.ndarray:
        return np.array(polygon, dtype=np.float32).reshape((-1, 1, 2))

    def update_geometry(self, geometry: ProcessedGeometry) -> None:
        """Update ROI and area thresholds cleanly after a resolution change."""
        self.geometry = geometry
        self._belt_contour = self._build_contour(geometry.belt_polygon)

    def _verify_class_mapping(self) -> dict[int, str]:
        raw_names = getattr(self._model, "names", None)
        if raw_names is None:
            return dict(self.config.class_mapping)

        if isinstance(raw_names, list):
            model_names = {idx: str(name) for idx, name in enumerate(raw_names)}
        elif isinstance(raw_names, dict):
            model_names = {int(k): str(v) for k, v in raw_names.items()}
        else:
            return dict(self.config.class_mapping)

        verified: dict[int, str] = {}
        for cls_id, expected_name in self.config.class_mapping.items():
            if cls_id not in model_names:
                raise ValueError(
                    f"Configured class_id {cls_id} ({expected_name!r}) not present in model.names"
                )
            actual_name = model_names[cls_id]
            if actual_name.strip().lower() != expected_name.strip().lower():
                logger.warning(
                    "Model class %d is %r, expected %r; using model class name.",
                    cls_id,
                    actual_name,
                    expected_name,
                )
            verified[cls_id] = actual_name
        logger.info("Verified detector class mapping: %s", verified)
        return verified

    def _verify_tracker_alignment(self) -> None:
        tracker_path = Path(self.config.tracker_config_path)
        if not tracker_path.exists():
            logger.warning("Tracker config %s not found at initialization.", tracker_path)
            return
        try:
            data = yaml.safe_load(tracker_path.read_text(encoding="utf-8")) or {}
        except Exception as exc:
            logger.warning("Unable to inspect tracker config %s: %s", tracker_path, exc)
            return

        low_thresh = data.get("track_low_thresh")
        if isinstance(low_thresh, (int, float)) and self.config.conf_threshold > float(low_thresh) + 1e-6:
            logger.warning(
                "Detector conf_threshold (%.3f) > ByteTrack track_low_thresh (%.3f); "
                "low-confidence association will be partially starved.",
                self.config.conf_threshold,
                float(low_thresh),
            )

    def reset(self) -> None:
        """Reset ByteTrack state cleanly and advance the session reset epoch."""
        predictor = getattr(self._model, "predictor", None)
        if predictor is not None:
            for trk in getattr(predictor, "trackers", ()) or ():
                if hasattr(trk, "reset"):
                    trk.reset()
        self._reset_epoch += 1
        self.metrics.resets += 1

    def _inside_belt_roi(self, bbox: BoundingBox) -> bool:
        for pt in (bbox.bottom_center, bbox.center):
            if cv2.pointPolygonTest(self._belt_contour, (float(pt[0]), float(pt[1])), False) >= 0.0:
                return True
        return False

    def update(self, packet: FramePacket) -> list[Track]:
        """Run detection + ByteTrack on `packet` and return filtered `Track` records."""
        if packet.discontinuity and packet.discontinuity_reason != DiscontinuityReason.STREAM_START:
            logger.info(
                "Resetting tracker on discontinuity (%s) at frame %d",
                packet.discontinuity_reason.value,
                packet.source_index,
            )
            self.reset()

        t0 = time.perf_counter()
        results = self._model.track(
            source=packet.frame,
            persist=True,
            tracker=self.config.tracker_config_path,
            classes=list(self.verified_names.keys()),
            conf=self.config.conf_threshold,
            iou=self.config.iou_threshold,
            imgsz=self.config.imgsz,
            device=self.config.device,
            verbose=False,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        self.metrics.frames_processed += 1
        self.metrics.last_latency_ms = latency_ms
        self.metrics.total_latency_ms += latency_ms
        self.metrics.recent_latencies_ms.append(latency_ms)

        if not results:
            return []
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_arr = _to_numpy(boxes.xyxy)
        conf_arr = _to_numpy(boxes.conf)
        cls_arr = _to_numpy(boxes.cls)
        raw_ids = getattr(boxes, "id", None)
        self.metrics.raw_detections += len(xyxy_arr)

        if raw_ids is None:
            self.metrics.untracked_detections += len(xyxy_arr)
            return []

        id_arr = _to_numpy(raw_ids)
        session_ns = f"{packet.session_id}-r{self._reset_epoch}"
        tracks: list[Track] = []

        for idx in range(len(xyxy_arr)):
            track_id_val = id_arr[idx]
            if track_id_val is None or (isinstance(track_id_val, float) and np.isnan(track_id_val)):
                self.metrics.untracked_detections += 1
                continue

            cls_id = int(cls_arr[idx])
            if cls_id not in self.verified_names:
                continue

            x1, y1, x2, y2 = (float(v) for v in xyxy_arr[idx])
            if x2 <= x1 or y2 <= y1:
                continue
            bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)

            if bbox.area < self.geometry.min_box_area_px:
                self.metrics.filtered_out_area += 1
                continue

            if not self._inside_belt_roi(bbox):
                self.metrics.filtered_out_roi += 1
                continue

            tracks.append(
                Track(
                    track_id=int(track_id_val),
                    bbox=bbox,
                    confidence=float(conf_arr[idx]),
                    class_id=cls_id,
                    class_name=self.verified_names[cls_id],
                    status=TrackStatus.OBSERVED,
                    session_id=session_ns,
                    frame_index=packet.source_index,
                    timestamp=packet.timestamp,
                )
            )

        self.metrics.tracks_emitted += len(tracks)
        return tracks
