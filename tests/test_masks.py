"""Unit and regression tests for mask normalization, merging, hit-testing, and overlays."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from image_segmentation.masks import (
    create_segmentation_map,
    extract_unique_labels,
    generate_smart_label,
    hit_test_labels,
    label_color,
    merge_masks,
    normalize_mask,
    toggle_labels_at_point,
)
from image_segmentation.types import SegmentItem


def _make_rect_mask(height: int, width: int, y0: int, y1: int, x0: int, x1: int) -> Image.Image:
    arr = np.zeros((height, width), dtype=np.uint8)
    arr[y0:y1, x0:x1] = 255
    return Image.fromarray(arr, mode="L")


def test_normalize_mask_handles_non_square_dimensions() -> None:
    """Regression test: non-square (H, W) masks must not be falsely resized or transposed."""
    mask = np.zeros((20, 40), dtype=np.uint8)
    mask[5:15, 10:30] = 1  # binary {0, 1}

    normalized = normalize_mask(mask, target_size=(20, 40))
    assert normalized.shape == (20, 40)
    assert normalized.dtype == np.uint8
    assert int(normalized[10, 20]) == 255
    assert int(normalized[0, 0]) == 0


def test_normalize_mask_resizes_mismatched_shape() -> None:
    small = np.ones((10, 10), dtype=np.bool_)
    resized = normalize_mask(small, target_size=(24, 32))
    assert resized.shape == (24, 32)
    assert np.all(resized == 255)


def test_normalize_mask_rejects_1d_input() -> None:
    with pytest.raises(ValueError, match="Expected a 2D or 3D mask"):
        normalize_mask(np.zeros((10,), dtype=np.uint8))


def test_merge_masks_unions_multiple_segments_and_inverts() -> None:
    results: list[SegmentItem] = [
        {"label": "person", "mask": _make_rect_mask(20, 30, 0, 10, 0, 10)},
        {"label": "dog", "mask": _make_rect_mask(10, 15, 5, 10, 5, 15)},  # mismatched size
    ]
    merged = merge_masks(results, ["person", "dog"], image_size=(20, 30))
    assert merged.shape == (20, 30)
    assert int(merged[2, 2]) == 255
    assert int(merged[15, 20]) == 255
    assert int(merged[2, 25]) == 0

    inverted = merge_masks(results, ["person"], image_size=(20, 30), invert=True)
    assert int(inverted[2, 2]) == 0
    assert int(inverted[15, 25]) == 255


def test_toggle_labels_at_point_deduplicates_overlapping_same_label() -> None:
    """Regression test: overlapping masks with the same label toggle once, not twice."""
    results: list[SegmentItem] = [
        {"label": "person", "mask": _make_rect_mask(20, 20, 0, 15, 0, 15)},
        {"label": "person", "mask": _make_rect_mask(20, 20, 5, 20, 5, 20)},
    ]
    # Pixel (10, 10) is inside both "person" masks.
    assert hit_test_labels(results, x=10, y=10) == ["person"]
    toggled_on = toggle_labels_at_point([], results, x=10, y=10)
    assert toggled_on == ["person"]
    toggled_off = toggle_labels_at_point(toggled_on, results, x=10, y=10)
    assert toggled_off == []


def test_hit_test_labels_guards_negative_and_out_of_bounds_coords() -> None:
    results: list[SegmentItem] = [
        {"label": "cat", "mask": _make_rect_mask(10, 10, 0, 10, 0, 10)},
    ]
    assert hit_test_labels(results, x=-1, y=5) == []
    assert hit_test_labels(results, x=5, y=-1) == []
    assert hit_test_labels(results, x=10, y=5) == []
    assert hit_test_labels(results, x=5, y=10) == []


def test_create_segmentation_map_is_deterministic() -> None:
    img = Image.new("RGB", (30, 20), color=(100, 120, 140))
    results: list[SegmentItem] = [
        {"label": "sky", "mask": _make_rect_mask(20, 30, 0, 10, 0, 30)},
        {"label": "road", "mask": _make_rect_mask(20, 30, 10, 20, 0, 30)},
    ]
    first = create_segmentation_map(img, results)
    second = create_segmentation_map(img, results)
    assert first.size == (30, 20)
    assert np.array_equal(np.asarray(first), np.asarray(second))
    assert label_color("sky") == label_color("sky")


def test_extract_unique_labels_and_smart_label() -> None:
    results: list[SegmentItem] = [
        {"label": "car"},
        {"label": "person"},
        {"label": "car"},
        {"label": "bicycle"},
    ]
    assert extract_unique_labels(results) == ["bicycle", "car", "person"]
    assert generate_smart_label([]) == "Studio Focus: All"
    assert generate_smart_label(["car"]) == "Studio Focus: car"
    assert generate_smart_label(["bicycle", "car", "person"]) == "Studio Focus: bicycle, car..."


def test_normalize_mask_handles_int8_binary_nan_float_and_zero_target() -> None:
    int8_mask = np.array([[0, 1], [1, 0]], dtype=np.int8)
    norm_int8 = normalize_mask(int8_mask)
    assert norm_int8.dtype == np.uint8
    assert norm_int8.tolist() == [[0, 255], [255, 0]]

    nan_mask = np.array([[np.nan, 0.5], [1.0, -0.2]], dtype=np.float32)
    norm_nan = normalize_mask(nan_mask)
    assert norm_nan.dtype == np.uint8
    assert int(norm_nan[0, 0]) == 0
    assert int(norm_nan[1, 0]) == 255
    assert int(norm_nan[1, 1]) == 0

    with pytest.raises(ValueError, match="target_size dimensions must be positive"):
        normalize_mask(int8_mask, target_size=(0, 2))


def test_merge_masks_uses_max_for_soft_masks_and_skips_none() -> None:
    soft_a = np.full((4, 4), 200, dtype=np.uint8)
    soft_b = np.full((4, 4), 100, dtype=np.uint8)
    results: list[SegmentItem] = [
        {"label": "person", "mask": Image.fromarray(soft_a, mode="L")},
        {"label": "person", "mask": Image.fromarray(soft_b, mode="L")},
        {"label": "person", "mask": None},  # type: ignore[typeddict-item]
        {"label": None, "mask": Image.fromarray(soft_a, mode="L")},  # type: ignore[typeddict-item]
    ]
    assert extract_unique_labels(results) == ["person"]
    merged = merge_masks(results, ["person"], image_size=(4, 4))
    assert int(merged[0, 0]) == 200


def test_hit_test_and_toggle_resize_mismatched_masks_to_image_size() -> None:
    small_mask = np.zeros((10, 10), dtype=np.uint8)
    small_mask[:, 5:] = 255  # right half in 10x10 space
    results: list[SegmentItem] = [
        {"label": "chair", "mask": Image.fromarray(small_mask, mode="L")},
        {"label": "ignored", "mask": None},  # type: ignore[typeddict-item]
    ]
    # Point (15, 10) is out of bounds in 10x10, but right half in (H=20, W=20).
    assert hit_test_labels(results, x=15, y=10, image_size=(20, 20)) == ["chair"]
    assert toggle_labels_at_point([], results, x=15, y=10, image_size=(20, 20)) == ["chair"]
