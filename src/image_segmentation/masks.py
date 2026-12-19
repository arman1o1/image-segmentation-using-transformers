"""Mask normalization, merging, click hit-testing, and overlay generation."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from image_segmentation.types import SegmentItem

MaskArray = NDArray[np.uint8]


def normalize_mask(
    mask: Image.Image | np.ndarray,
    target_size: tuple[int, int] | None = None,
) -> MaskArray:
    """Coerce a PIL image or NumPy mask into a 2D uint8 array in ``[0, 255]``.

    Args:
        mask: Binary, boolean, grayscale, or multi-channel mask.
        target_size: Optional ``(height, width)`` to resize the mask to.

    Returns:
        2D ``np.uint8`` array of shape ``(height, width)``.
    """
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    elif arr.ndim != 2:
        raise ValueError(f"Expected a 2D or 3D mask, got shape {arr.shape!r}.")

    mask_u8: MaskArray
    if arr.dtype == np.bool_:
        mask_u8 = (arr.astype(np.uint8) * np.uint8(255)).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        clean = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        max_val = float(clean.max()) if clean.size else 0.0
        scaled = clean * 255.0 if max_val <= 1.0 else clean
        mask_u8 = np.clip(scaled, 0.0, 255.0).astype(np.uint8)
    else:
        max_val = int(arr.max()) if arr.size else 0
        scaled_int = arr.astype(np.int64, copy=False) * 255 if max_val == 1 else arr
        mask_u8 = np.clip(scaled_int, 0, 255).astype(np.uint8)

    if target_size is not None:
        target_h, target_w = target_size
        if target_h <= 0 or target_w <= 0:
            raise ValueError(f"target_size dimensions must be positive, got {target_size!r}.")
        if mask_u8.shape != (target_h, target_w):
            pil_mask = Image.fromarray(mask_u8, mode="L").resize(
                (target_w, target_h),
                resample=Image.Resampling.NEAREST,
            )
            mask_u8 = np.asarray(pil_mask, dtype=np.uint8)

    return mask_u8


def merge_masks(
    results: Sequence[SegmentItem],
    selected_labels: Iterable[str],
    image_size: tuple[int, int],
    *,
    invert: bool = False,
) -> MaskArray:
    """Combine masks for all segments whose label is in ``selected_labels``.

    Args:
        results: Segmentation predictions containing ``label`` and ``mask``.
        selected_labels: Labels to include in the foreground mask.
        image_size: ``(height, width)`` of the target image.
        invert: When True, invert the resulting binary mask.

    Returns:
        Combined 2D ``np.uint8`` mask of shape ``(height, width)``.
    """
    height, width = image_size
    selected = set(selected_labels)
    combined: MaskArray = np.zeros((height, width), dtype=np.uint8)

    if selected:
        for item in results:
            raw_mask = item.get("mask")
            if item.get("label") in selected and raw_mask is not None:
                segment_mask = normalize_mask(raw_mask, target_size=(height, width))
                combined = np.maximum(combined, segment_mask)

    if invert:
        combined = np.bitwise_not(combined)

    return combined


def label_color(label: str) -> tuple[int, int, int]:
    """Return a deterministic, high-visibility pastel RGB color for ``label``."""
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return (
        60 + int(digest[0] % 185),
        60 + int(digest[1] % 185),
        60 + int(digest[2] % 185),
    )


def create_segmentation_map(
    image: Image.Image,
    results: Sequence[SegmentItem],
    *,
    alpha: float = 0.6,
) -> Image.Image:
    """Overlay deterministic per-label colored masks onto ``image``."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0.")

    canvas = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    target_size = (image.height, image.width)

    for item in results:
        raw_mask = item.get("mask")
        if raw_mask is None:
            continue
        label = str(item.get("label", "unknown"))
        mask = normalize_mask(raw_mask, target_size=target_size)
        bool_mask = mask > 0
        if not np.any(bool_mask):
            continue
        color = np.asarray(label_color(label), dtype=np.float32)
        blended = canvas[bool_mask].astype(np.float32) * (1.0 - alpha) + color * alpha
        canvas[bool_mask] = np.clip(blended, 0.0, 255.0).astype(np.uint8)

    return Image.fromarray(canvas, mode="RGB")


def hit_test_labels(
    results: Sequence[SegmentItem],
    x: int,
    y: int,
    image_size: tuple[int, int] | None = None,
) -> list[str]:
    """Return sorted unique labels whose segment masks cover pixel ``(x, y)``."""
    if x < 0 or y < 0:
        return []

    matched: set[str] = set()
    for item in results:
        raw_mask = item.get("mask")
        raw_label = item.get("label")
        if raw_mask is None or raw_label is None:
            continue
        mask = normalize_mask(raw_mask, target_size=image_size)
        if y < mask.shape[0] and x < mask.shape[1] and mask[y, x] > 0:
            matched.add(str(raw_label))

    return sorted(matched)


def toggle_labels_at_point(
    current_labels: Sequence[str],
    results: Sequence[SegmentItem],
    x: int,
    y: int,
    image_size: tuple[int, int] | None = None,
) -> list[str]:
    """Toggle every unique label covering ``(x, y)`` in ``current_labels``."""
    if not results:
        return list(current_labels)

    new_labels = list(current_labels)
    for label in hit_test_labels(results, x, y, image_size=image_size):
        if label in new_labels:
            new_labels.remove(label)
        else:
            new_labels.append(label)
    return new_labels


def extract_unique_labels(results: Sequence[SegmentItem]) -> list[str]:
    """Return sorted unique category labels from segmentation predictions."""
    return sorted({str(item["label"]) for item in results if item.get("label") is not None})


def generate_smart_label(labels: Sequence[str]) -> str:
    """Format a compact status heading summarizing selected labels."""
    if not labels:
        return "Studio Focus: All"
    display = ", ".join(labels[:2])
    if len(labels) > 2:
        display += "..."
    return f"Studio Focus: {display}"
