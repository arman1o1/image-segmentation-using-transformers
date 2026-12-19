"""Image Segmentation Studio – panoptic segmentation UI, filters, and CLI."""

from __future__ import annotations

from image_segmentation.engine import SegmentationEngine, resolve_device
from image_segmentation.filters import (
    apply_background_filter,
    apply_pro_filters,
    export_transparent_png,
    extract_transparent,
)
from image_segmentation.masks import (
    create_segmentation_map,
    extract_unique_labels,
    generate_smart_label,
    hit_test_labels,
    merge_masks,
    normalize_mask,
    toggle_labels_at_point,
)
from image_segmentation.types import (
    DEFAULT_MODEL_ID,
    FILTER_PRESETS,
    FilterConfig,
    FilterPreset,
    SegmentItem,
)

__version__ = "0.2.0"

__all__ = [
    "DEFAULT_MODEL_ID",
    "FILTER_PRESETS",
    "FilterConfig",
    "FilterPreset",
    "SegmentItem",
    "SegmentationEngine",
    "__version__",
    "apply_background_filter",
    "apply_pro_filters",
    "create_segmentation_map",
    "export_transparent_png",
    "extract_transparent",
    "extract_unique_labels",
    "generate_smart_label",
    "hit_test_labels",
    "merge_masks",
    "normalize_mask",
    "resolve_device",
    "toggle_labels_at_point",
]
