"""Data types and configuration models for Image Segmentation Studio."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, TypedDict

from PIL import Image

FilterPreset = Literal["None", "Grayscale", "Portrait Blur", "Deep Darken"]

FILTER_PRESETS: tuple[FilterPreset, ...] = (
    "None",
    "Grayscale",
    "Portrait Blur",
    "Deep Darken",
)

DEFAULT_MODEL_ID = "facebook/mask2former-swin-tiny-coco-panoptic"


class SegmentItem(TypedDict, total=False):
    """Single segmentation prediction returned by a Hugging Face pipeline."""

    label: str
    score: float | None
    mask: Image.Image


@dataclass(frozen=True, slots=True)
class FilterConfig:
    """Visual styling parameters applied to unselected image regions."""

    filter_type: FilterPreset = "Grayscale"
    exposure: float = 1.0
    contrast: float = 1.0
    saturation: float = 1.0
    smooth_sigma: float = 5.0
    invert: bool = False

    def validate(self) -> None:
        """Raise ValueError when any parameter is outside its supported range."""
        if self.filter_type not in FILTER_PRESETS:
            raise ValueError(
                f"Unsupported filter_type {self.filter_type!r}. "
                f"Expected one of {', '.join(FILTER_PRESETS)}."
            )
        for name, value in (
            ("exposure", self.exposure),
            ("contrast", self.contrast),
            ("saturation", self.saturation),
            ("smooth_sigma", self.smooth_sigma),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
