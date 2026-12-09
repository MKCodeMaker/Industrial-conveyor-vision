"""Frame preprocessing and adaptive lighting normalization (Stage 2).

Design notes
------------
* Brightness (mean luma) and contrast (std dev) are measured on a strided
  subsample (`[::4, ::4]`) of the unenhanced grayscale image for minimal CPU
  overhead.
* CLAHE is applied ONLY to the L-channel in CIE LAB space when low brightness
  or low contrast is detected, with hysteresis to prevent rapid frame-to-frame
  toggling near threshold boundaries.
* `packet.raw_gray` is ALWAYS preserved from the pre-CLAHE frame so downstream
  belt-surface optical flow never mistakes CLAHE activation/deactivation for
  physical belt motion.
* Limitation: CLAHE redistributes local contrast within existing 8-bit values;
  it cannot recover detail lost to clipped 255 glare or pitch-black noise floor.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config import PreprocessConfig
from models import FramePacket


@dataclass
class LightingMetrics:
    """Summary counters and latest measurements from LightingNormalizer."""

    frames_processed: int = 0
    clahe_frames: int = 0
    lighting_jumps: int = 0
    last_mean_luma: float = 0.0
    last_std_luma: float = 0.0
    clahe_active: bool = False


class LightingNormalizer:
    """Adaptive CLAHE normalizer with hysteresis and sudden-lighting-jump detection."""

    def __init__(self, config: PreprocessConfig) -> None:
        self.config = config
        self._clahe = cv2.createCLAHE(
            clipLimit=config.clahe_clip_limit,
            tileGridSize=config.clahe_tile_grid_size,
        )
        self._prev_mean_luma: float | None = None
        self.metrics = LightingMetrics()

    @property
    def clahe_active(self) -> bool:
        return self.metrics.clahe_active

    def reset(self) -> None:
        """Reset temporal lighting history (e.g., on stream restart)."""
        self._prev_mean_luma = None
        self.metrics.clahe_active = False

    def process(self, packet: FramePacket) -> FramePacket:
        """Analyze brightness/contrast and selectively normalize `packet.frame`.

        Returns a `FramePacket` whose `raw_gray` always reflects the unenhanced
        input frame, and whose `lighting_jump` flag indicates sudden illumination
        shifts requiring downstream motion-estimator reset.
        """
        raw_gray = (
            packet.raw_gray
            if packet.raw_gray is not None
            else cv2.cvtColor(packet.frame, cv2.COLOR_BGR2GRAY)
        )

        # Subsample 1/16th of pixels (every 4th row/col) for lightweight stats.
        sample = raw_gray[::4, ::4]
        mean_luma = float(np.mean(sample))
        std_luma = float(np.std(sample))

        lighting_jump = False
        if self._prev_mean_luma is not None:
            if abs(mean_luma - self._prev_mean_luma) >= self.config.lighting_jump_threshold:
                lighting_jump = True
                self.metrics.lighting_jumps += 1
        self._prev_mean_luma = mean_luma

        self.metrics.frames_processed += 1
        self.metrics.last_mean_luma = mean_luma
        self.metrics.last_std_luma = std_luma

        if not self.config.enable_lighting_normalization:
            self.metrics.clahe_active = False
            return FramePacket(
                frame=packet.frame,
                raw_gray=raw_gray,
                timestamp=packet.timestamp,
                source_index=packet.source_index,
                timestamp_quality=packet.timestamp_quality,
                discontinuity=packet.discontinuity,
                discontinuity_reason=packet.discontinuity_reason,
                session_id=packet.session_id,
                lighting_jump=lighting_jump or packet.lighting_jump,
            )

        # Hysteresis state machine for CLAHE activation.
        if not self.metrics.clahe_active:
            if (
                mean_luma < self.config.low_brightness_threshold
                or std_luma < self.config.low_contrast_threshold
            ):
                self.metrics.clahe_active = True
        else:
            deactivate_luma = (
                self.config.low_brightness_threshold + self.config.brightness_hysteresis
            )
            deactivate_std = (
                self.config.low_contrast_threshold + self.config.brightness_hysteresis * 0.5
            )
            if mean_luma > deactivate_luma and std_luma > deactivate_std:
                self.metrics.clahe_active = False

        if self.metrics.clahe_active:
            lab = cv2.cvtColor(packet.frame, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_eq = self._clahe.apply(l_chan)
            enhanced_bgr = cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
            self.metrics.clahe_frames += 1
            out_frame = enhanced_bgr
        else:
            out_frame = packet.frame

        return FramePacket(
            frame=out_frame,
            raw_gray=raw_gray,
            timestamp=packet.timestamp,
            source_index=packet.source_index,
            timestamp_quality=packet.timestamp_quality,
            discontinuity=packet.discontinuity,
            discontinuity_reason=packet.discontinuity_reason,
            session_id=packet.session_id,
            lighting_jump=lighting_jump or packet.lighting_jump,
        )
