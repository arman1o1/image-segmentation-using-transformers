"""Unit tests for lazy SegmentationEngine and device resolution."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from PIL import Image

from image_segmentation.engine import SegmentationEngine, resolve_device
from image_segmentation.types import SegmentItem


def test_engine_is_lazy_until_segment_called() -> None:
    calls = 0

    def fake_pipeline(image: Image.Image) -> list[SegmentItem]:
        nonlocal calls
        calls += 1
        mask = Image.fromarray(np.full((image.height, image.width), 255, dtype=np.uint8), mode="L")
        return [{"label": "person", "score": 0.99, "mask": mask}]

    engine = SegmentationEngine(pipeline_fn=fake_pipeline, device="cpu")
    assert engine.is_loaded is True
    assert engine.device == "cpu"

    unloaded = SegmentationEngine(device="cpu")
    assert unloaded.is_loaded is False

    img = Image.new("RGB", (16, 12), color=(10, 20, 30))
    results = engine.segment(img)
    assert calls == 1
    assert len(results) == 1
    assert results[0]["label"] == "person"


def test_engine_rejects_none_image() -> None:
    engine = SegmentationEngine(pipeline_fn=lambda img: [])
    with pytest.raises(ValueError, match="image must not be None"):
        engine.segment(None)  # type: ignore[arg-type]


def test_resolve_device_respects_explicit_value() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("CPU") == "cpu"
    assert resolve_device("mps") == "mps"
    assert resolve_device("CUDA:0") == "cuda:0"
    assert resolve_device("auto") in {"cpu", "mps", "cuda:0"}


def test_engine_serializes_concurrent_segment_calls() -> None:
    active = 0
    max_active = 0
    counter_lock = threading.Lock()

    def slow_pipeline(image: Image.Image) -> list[SegmentItem]:
        nonlocal active, max_active
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with counter_lock:
            active -= 1
        return []

    engine = SegmentationEngine(pipeline_fn=slow_pipeline, device="cpu")
    img = Image.new("RGB", (8, 8))
    threads = [threading.Thread(target=engine.segment, args=(img,)) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert max_active == 1
