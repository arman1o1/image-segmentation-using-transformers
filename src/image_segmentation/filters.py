"""Background filtering and transparent subject extraction using Pillow + NumPy."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from image_segmentation.masks import normalize_mask
from image_segmentation.types import FilterConfig, FilterPreset


def apply_background_filter(
    image: Image.Image,
    mask: Image.Image | np.ndarray,
    config: FilterConfig | None = None,
) -> Image.Image:
    """Apply stylized filters to unselected regions while preserving the masked subject.

    Args:
        image: Source RGB/RGBA PIL image.
        mask: Foreground mask where 255 keeps the subject and 0 styles the background
            (inverted before smoothing when ``config.invert`` is True).
        config: Filter and enhancement configuration. Defaults to ``FilterConfig()``.

    Returns:
        Blended RGB ``PIL.Image.Image``.
    """
    cfg = config or FilterConfig()
    cfg.validate()

    rgb_image = image.convert("RGB")
    mask_u8 = normalize_mask(mask, target_size=(rgb_image.height, rgb_image.width))
    if cfg.invert:
        mask_u8 = np.bitwise_not(mask_u8)

    if cfg.smooth_sigma > 0.0:
        blurred_mask = Image.fromarray(mask_u8, mode="L").filter(
            ImageFilter.GaussianBlur(radius=float(cfg.smooth_sigma))
        )
        alpha = np.asarray(blurred_mask, dtype=np.float32) / 255.0
    else:
        alpha = mask_u8.astype(np.float32) / 255.0

    alpha_3ch = alpha[:, :, np.newaxis]
    img_np = np.asarray(rgb_image, dtype=np.float32)

    bg_pil = rgb_image
    if cfg.exposure != 1.0:
        bg_pil = ImageEnhance.Brightness(bg_pil).enhance(cfg.exposure)
    if cfg.contrast != 1.0:
        bg_pil = ImageEnhance.Contrast(bg_pil).enhance(cfg.contrast)
    if cfg.saturation != 1.0:
        bg_pil = ImageEnhance.Color(bg_pil).enhance(cfg.saturation)

    if cfg.filter_type == "Grayscale":
        bg_pil = ImageOps.grayscale(bg_pil).convert("RGB")
        bg_np = np.asarray(bg_pil, dtype=np.float32)
    elif cfg.filter_type == "Portrait Blur":
        bg_pil = bg_pil.filter(ImageFilter.GaussianBlur(radius=10.0))
        bg_np = np.asarray(bg_pil, dtype=np.float32)
    elif cfg.filter_type == "Deep Darken":
        bg_np = np.asarray(bg_pil, dtype=np.float32) * 0.15
    else:
        bg_np = np.asarray(bg_pil, dtype=np.float32)

    blended = np.clip(img_np * alpha_3ch + bg_np * (1.0 - alpha_3ch), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def apply_pro_filters(
    image: Image.Image,
    mask: Image.Image | np.ndarray,
    filter_type: FilterPreset,
    exposure: float,
    contrast: float,
    saturation: float,
    smooth_sigma: float,
) -> Image.Image:
    """Backwards-compatible wrapper around :func:`apply_background_filter`."""
    return apply_background_filter(
        image,
        mask,
        FilterConfig(
            filter_type=filter_type,
            exposure=exposure,
            contrast=contrast,
            saturation=saturation,
            smooth_sigma=smooth_sigma,
        ),
    )


def extract_transparent(
    image: Image.Image,
    mask: Image.Image | np.ndarray,
) -> Image.Image:
    """Extract the masked subject onto a transparent RGBA canvas."""
    img_rgba = image.convert("RGBA")
    mask_u8 = normalize_mask(mask, target_size=(img_rgba.height, img_rgba.width))
    data = np.array(img_rgba, dtype=np.uint8, copy=True)
    data[:, :, 3] = mask_u8
    return Image.fromarray(data, mode="RGBA")


def export_transparent_png(
    image: Image.Image,
    mask: Image.Image | np.ndarray,
    output_path: str | Path | None = None,
) -> Path:
    """Save the extracted transparent subject as a PNG file and return its path.

    When ``output_path`` is omitted, writes to a unique temporary PNG file so
    concurrent exports never overwrite each other or clutter the repository root.
    """
    transparent = extract_transparent(image, mask)
    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        transparent.save(dest, format="PNG")
        return dest

    with tempfile.NamedTemporaryFile(
        prefix="imgseg_subject_",
        suffix=".png",
        delete=False,
    ) as tmp:
        dest = Path(tmp.name)

    try:
        transparent.save(dest, format="PNG")
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    return dest
