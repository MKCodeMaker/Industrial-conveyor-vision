"""Visualization overlay and telemetry rendering module (Stage 8)."""

from __future__ import annotations

from models import BeltSpeedEstimate, CountEvent, FramePacket, ProcessedGeometry, SpeedEstimate, Track


def draw_overlay(
    packet: FramePacket,
    geometry: ProcessedGeometry,
    tracks: list[Track],
    confirmed_count: int,
    uncertain_events: list[CountEvent],
    bottle_speeds: dict[int, SpeedEstimate],
    belt_speed: BeltSpeedEstimate,
) -> object:
    """Stub for Stage 8 frame annotation overlay."""
    raise NotImplementedError("draw_overlay will be implemented in Stage 8.")
