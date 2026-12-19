"""Unit and regression tests for background filters and transparent PNG export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image_segmentation.filters import (
    apply_background_filter,
    apply_pro_filters,
    export_transparent_png,
    extract_transparent,
)
from image_segmentation.types import FILTER_PRESETS, FilterConfig


def _sample_image_and_mask() -> tuple[Image.Image, np.ndarray]:
    # Non-square image (width=40, height=24) with colorful red left half and blue right half.
    arr = np.zeros((24, 40, 3), dtype=np.uint8)
    arr[:, :20] = (220, 40, 40)  # foreground subject
    arr[:, 20:] = (40, 80, 220)  # background
    mask = np.zeros((24, 40), dtype=np.uint8)
    mask[:, :20] = 255
    return Image.fromarray(arr, mode="RGB"), mask


@pytest.mark.parametrize("preset", FILTER_PRESETS)
def test_apply_background_filter_preserves_subject_across_presets(preset: str) -> None:
    img, mask = _sample_image_and_mask()
    cfg = FilterConfig(filter_type=preset, smooth_sigma=0.0)  # type: ignore[arg-type]
    out = apply_background_filter(img, mask, cfg)

    assert out.size == img.size
    out_np = np.asarray(out)
    # Subject pixel on the left must remain unchanged.
    assert tuple(out_np[12, 5]) == (220, 40, 40)

    if preset == "Grayscale":
        r, g, b = out_np[12, 30]
        assert r == g == b
    elif preset == "Deep Darken":
        assert int(out_np[12, 30, 2]) < 50


def test_apply_pro_filters_backwards_compatible_signature() -> None:
    img, mask = _sample_image_and_mask()
    out = apply_pro_filters(
        img,
        mask,
        filter_type="Grayscale",
        exposure=1.2,
        contrast=1.1,
        saturation=0.8,
        smooth_sigma=2.0,
    )
    assert out.size == (40, 24)
    assert out.mode == "RGB"


def test_filter_config_validation() -> None:
    with pytest.raises(ValueError, match="Unsupported filter_type"):
        FilterConfig(filter_type="Sepia").validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="smooth_sigma"):
        FilterConfig(smooth_sigma=-1.0).validate()


def test_extract_transparent_sets_alpha_on_non_square_image() -> None:
    """Regression test: non-square mask aligns directly to RGBA alpha channel."""
    img, mask = _sample_image_and_mask()
    rgba = extract_transparent(img, mask)
    assert rgba.mode == "RGBA"
    assert rgba.size == (40, 24)
    data = np.asarray(rgba)
    assert int(data[12, 5, 3]) == 255
    assert int(data[12, 30, 3]) == 0


def test_export_transparent_png_creates_unique_temp_files(tmp_path: Path) -> None:
    img, mask = _sample_image_and_mask()

    # Unique temp files when output_path is omitted
    p1 = export_transparent_png(img, mask)
    p2 = export_transparent_png(img, mask)
    try:
        assert p1 != p2
        assert p1.exists() and p2.exists()
        with Image.open(p1) as saved:
            assert saved.mode == "RGBA"
            assert saved.size == (40, 24)
    finally:
        p1.unlink(missing_ok=True)
        p2.unlink(missing_ok=True)

    # Explicit destination path
    explicit = tmp_path / "nested" / "cutout.png"
    written = export_transparent_png(img, mask, output_path=explicit)
    assert written == explicit
    assert explicit.exists()


def test_filter_config_rejects_non_finite_values() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite and non-negative"):
            FilterConfig(exposure=bad).validate()
        with pytest.raises(ValueError, match="finite and non-negative"):
            FilterConfig(smooth_sigma=bad).validate()


def test_apply_background_filter_honors_config_invert() -> None:
    img, mask = _sample_image_and_mask()
    cfg = FilterConfig(filter_type="Deep Darken", smooth_sigma=0.0, invert=True)
    out_np = np.asarray(apply_background_filter(img, mask, cfg))
    # Inverted: left side (mask=255) is darkened, right side (mask=0) is preserved.
    assert int(out_np[12, 5, 0]) < 50
    assert tuple(out_np[12, 30]) == (40, 80, 220)


def test_export_transparent_png_cleans_up_temp_file_on_save_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    img, mask = _sample_image_and_mask()
    monkeypatch.setenv("TMP", str(tmp_path))
    monkeypatch.setenv("TEMP", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def _boom(self: Image.Image, *args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Image.Image, "save", _boom)
    with pytest.raises(OSError, match="disk full"):
        export_transparent_png(img, mask)

    assert list(tmp_path.glob("imgseg_subject_*.png")) == []
