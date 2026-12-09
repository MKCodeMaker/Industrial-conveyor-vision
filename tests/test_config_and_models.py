"""Stage 1 acceptance tests for configuration, contracts, and module isolation."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from config import (
    AppConfig,
    CounterConfig,
    DetectorConfig,
    GeometryConfig,
    SourceConfig,
    SpeedConfig,
    load_config,
    mask_source_credentials,
)
from models import (
    BeltSpeedEstimate,
    BeltState,
    BoundingBox,
    CountEvent,
    CountStatus,
    FramePacket,
    SpeedEstimate,
    SpeedStatus,
    SpeedUnits,
    TimestampQuality,
    Track,
    TrackStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_all_stage1_modules_import_cleanly() -> None:
    module_names = [
        "models",
        "config",
        "video_io",
        "preprocess",
        "detector",
        "counter",
        "calibration",
        "speed",
        "belt_speed",
        "overlay",
        "main",
        "export_model",
        "evaluate",
    ]
    for name in module_names:
        mod = importlib.import_module(name)
        assert mod is not None


def test_pure_logic_modules_do_not_import_opencv() -> None:
    """Verify models, config, counter, and speed have zero cv2 dependency."""
    code = (
        "import sys, models, config, counter, speed; "
        "assert 'cv2' not in sys.modules, 'cv2 unexpectedly imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_default_config_and_geometry_conversion() -> None:
    cfg = AppConfig()
    pw, ph = cfg.compute_processed_size(960, 540)
    assert (pw, ph) == (640, 360)

    geom = cfg.to_processed_geometry(pw, ph)
    assert geom.width == 640
    assert geom.height == 360
    assert geom.line_start == pytest.approx((320.0, 0.20 * 360.0))
    assert geom.line_end == pytest.approx((320.0, 0.68 * 360.0))
    # Vertical counting line with forward_direction=(1, 0) must yield normal (+1, 0).
    assert geom.line_normal == pytest.approx((1.0, 0.0))
    assert geom.dead_zone_px == pytest.approx(cfg.geometry.dead_zone_width_norm * 640.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"counting_line_start_norm": (0.5, 0.5), "counting_line_end_norm": (0.5, 0.5)},
        {"forward_direction": (0.0, 0.0)},
        {"belt_polygon_norm": ((0.1, 0.1), (0.9, 0.9))},
        {"belt_polygon_norm": ((0.1, 0.1), (0.5, 0.5), (0.9, 0.9))},  # collinear
        {"counting_line_start_norm": (-0.1, 0.2)},
        {"counting_line_end_norm": (1.2, 0.8)},
        {"dead_zone_width_norm": -0.01},
    ],
)
def test_invalid_geometry_raises_value_error(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        GeometryConfig(**kwargs)


def test_invalid_other_configs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        SourceConfig(target_width=32)
    with pytest.raises(ValueError):
        DetectorConfig(conf_threshold=1.2)
    with pytest.raises(ValueError):
        DetectorConfig(class_mapping={})
    with pytest.raises(ValueError):
        CounterConfig(min_upstream_observed=0)
    with pytest.raises(ValueError):
        SpeedConfig(stop_threshold_px_s=20.0, start_threshold_px_s=10.0)


def test_cli_overrides_and_help() -> None:
    cfg = load_config(
        [
            "--source",
            "data/conveyor.mp4",
            "--target-width",
            "480",
            "--conf",
            "0.25",
            "--no-display",
            "--threads",
            "2",
            "--log-format",
            "csv",
            "--line",
            "0.4",
            "0.2",
            "0.4",
            "0.8",
            "--direction",
            "0.0",
            "1.0",
        ]
    )
    assert cfg.source.source == "data/conveyor.mp4"
    assert cfg.source.target_width == 480
    assert cfg.detector.conf_threshold == pytest.approx(0.25)
    assert cfg.output.show_display is False
    assert cfg.runtime.max_cpu_threads == 2
    assert cfg.output.log_format == "csv"
    assert cfg.geometry.counting_line_start_norm == (0.4, 0.2)
    assert cfg.geometry.forward_direction == (0.0, 1.0)


def test_cli_rejects_invalid_line_override() -> None:
    with pytest.raises(ValueError):
        load_config(["--line", "0.5", "0.5", "0.5", "0.5"])


def test_rtsp_credential_masking() -> None:
    masked = mask_source_credentials("rtsp://admin:s3cr3t@192.168.1.50:554/stream1")
    assert "admin" not in masked
    assert "s3cr3t" not in masked
    assert "192.168.1.50:554/stream1" in masked
    assert mask_source_credentials("data/conveyor.mp4") == "data/conveyor.mp4"


def test_shared_data_contracts() -> None:
    with pytest.raises(ValueError):
        BoundingBox(100.0, 50.0, 80.0, 90.0)

    box = BoundingBox(10.0, 20.0, 50.0, 100.0)
    assert box.width == 40.0
    assert box.height == 80.0
    assert box.area == 3200.0
    assert box.bottom_center == (30.0, 100.0)

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    pkt = FramePacket(
        frame=frame,
        timestamp=0.0416,
        source_index=1,
        timestamp_quality=TimestampQuality.SOURCE_PTS,
    )
    assert pkt.discontinuity is False

    trk = Track(
        track_id=7,
        bbox=box,
        confidence=0.88,
        class_id=39,
        class_name="bottle",
        status=TrackStatus.OBSERVED,
    )
    assert trk.effective_contact_point() == (30.0, 100.0)

    evt = CountEvent(
        event_id="evt-1",
        track_id=7,
        timestamp=1.25,
        status=CountStatus.CONFIRMED,
        reason="crossed_forward_beyond_dead_zone",
    )
    assert evt.status == CountStatus.CONFIRMED

    spd = SpeedEstimate(
        value=None,
        units=SpeedUnits.PX_PER_S,
        status=SpeedStatus.UNKNOWN,
        reason="insufficient_samples",
    )
    assert spd.value is None

    belt = BeltSpeedEstimate(
        value=None,
        units=SpeedUnits.PX_PER_S,
        state=BeltState.UNKNOWN,
        reason="initializing",
    )
    assert belt.state == BeltState.UNKNOWN
