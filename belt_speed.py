"""Independent conveyor surface speed module (Stage 7): masked optical flow."""

from __future__ import annotations

from config import BeltSpeedConfig
from models import BeltSpeedEstimate, FramePacket, ProcessedGeometry, Track


class BeltSpeedEstimator:
    """Stub for Stage 7 independent belt surface velocity estimator."""

    def __init__(self, config: BeltSpeedConfig, geometry: ProcessedGeometry) -> None:
        self.config = config
        self.geometry = geometry

    def update(self, packet: FramePacket, tracks: list[Track]) -> BeltSpeedEstimate:
        raise NotImplementedError("BeltSpeedEstimator will be implemented in Stage 7.")

    def reset(self) -> None:
        raise NotImplementedError("BeltSpeedEstimator will be implemented in Stage 7.")
