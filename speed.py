"""Pure-logic individual bottle speed estimator (Stage 6). No OpenCV imports."""

from __future__ import annotations

from config import SpeedConfig
from models import BeltSpeedEstimate, SpeedEstimate, Track


class BottleSpeedEstimator:
    """Stub for Stage 6 calibrated per-bottle velocity estimator."""

    def __init__(self, config: SpeedConfig) -> None:
        self.config = config

    def update(
        self,
        tracks: list[Track],
        timestamp: float,
        belt_estimate: BeltSpeedEstimate | None = None,
    ) -> dict[int, SpeedEstimate]:
        raise NotImplementedError("BottleSpeedEstimator will be implemented in Stage 6.")

    def reset(self) -> None:
        raise NotImplementedError("BottleSpeedEstimator will be implemented in Stage 6.")
