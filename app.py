"""Backwards-compatible launcher for Image Segmentation Studio (`python app.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running `python app.py` directly from a source checkout without editable install.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from image_segmentation.cli import main as cli_main  # noqa: E402
from image_segmentation.filters import (  # noqa: E402
    apply_pro_filters,
    extract_transparent,
)
from image_segmentation.masks import (  # noqa: E402
    create_segmentation_map,
    generate_smart_label,
)
from image_segmentation.ui import create_demo  # noqa: E402

__all__ = [
    "apply_pro_filters",
    "create_demo",
    "create_segmentation_map",
    "extract_transparent",
    "generate_smart_label",
]


if __name__ == "__main__":
    raise SystemExit(cli_main(["serve", *sys.argv[1:]]))
