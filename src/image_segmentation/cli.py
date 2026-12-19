"""Command-line interface (`imgseg`) for serving the Gradio studio or running headless edits."""

from __future__ import annotations

import argparse
import inspect
import logging
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from PIL import Image, ImageOps, UnidentifiedImageError

from image_segmentation.engine import SegmentationEngine
from image_segmentation.filters import apply_background_filter, export_transparent_png
from image_segmentation.masks import (
    create_segmentation_map,
    extract_unique_labels,
    merge_masks,
)
from image_segmentation.types import (
    DEFAULT_MODEL_ID,
    FILTER_PRESETS,
    FilterConfig,
    FilterPreset,
)
from image_segmentation.ui import create_demo

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``imgseg``."""
    parser = argparse.ArgumentParser(
        prog="imgseg",
        description="Panoptic image segmentation studio (Gradio UI + headless CLI).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable debug logging.",
    )
    verbose_parent = argparse.ArgumentParser(add_help=False)
    verbose_parent.add_argument(
        "--verbose",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Enable debug logging.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_cmd = subparsers.add_parser(
        "serve",
        parents=[verbose_parent],
        help="Launch the interactive Gradio web studio.",
    )
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    serve_cmd.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860).")
    serve_cmd.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face model ID.")
    serve_cmd.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cpu, cuda:0, or mps (default: auto).",
    )
    serve_cmd.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link.",
    )

    proc_cmd = subparsers.add_parser(
        "process",
        parents=[verbose_parent],
        help="Segment an image headlessly and save a filtered image or transparent PNG cutout.",
    )
    proc_cmd.add_argument("input_path", type=Path, help="Path to the input image.")
    proc_cmd.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path to save the edited output image.",
    )
    proc_cmd.add_argument(
        "--labels",
        default="",
        help="Comma-separated object labels to preserve (defaults to the first detected label).",
    )
    proc_cmd.add_argument(
        "--filter",
        dest="filter_type",
        choices=list(FILTER_PRESETS),
        default="Grayscale",
        help="Background filter preset (default: Grayscale).",
    )
    proc_cmd.add_argument("--exposure", type=float, default=1.0, help="Background exposure.")
    proc_cmd.add_argument("--contrast", type=float, default=1.0, help="Background contrast.")
    proc_cmd.add_argument("--saturation", type=float, default=1.0, help="Background saturation.")
    proc_cmd.add_argument(
        "--smooth",
        type=float,
        default=5.0,
        help="Mask edge smoothing radius (default: 5.0).",
    )
    proc_cmd.add_argument(
        "--invert",
        action="store_true",
        help="Invert the selected mask.",
    )
    proc_cmd.add_argument(
        "--transparent",
        action="store_true",
        help="Export the isolated subject as a transparent RGBA PNG instead of applying filters.",
    )
    proc_cmd.add_argument(
        "--overlay",
        type=Path,
        default=None,
        help="Optional path to save the full color-coded segmentation map.",
    )
    proc_cmd.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face model ID.")
    proc_cmd.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cpu, cuda:0, or mps (default: auto).",
    )

    return parser


def run_process(
    args: argparse.Namespace,
    engine: SegmentationEngine | None = None,
) -> int:
    """Execute the headless ``imgseg process`` command."""
    input_path: Path = args.input_path
    try:
        is_file = input_path.is_file()
    except OSError as exc:
        print(f"Error: invalid input path {input_path}: {exc}", file=sys.stderr)
        return 1
    if not is_file:
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    seg_engine = engine or SegmentationEngine(model_id=args.model, device=args.device)
    try:
        with Image.open(input_path) as loaded:
            image = ImageOps.exif_transpose(loaded).convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        print(f"Error: failed to read image {input_path}: {exc}", file=sys.stderr)
        return 1

    results = seg_engine.segment(image)
    available_labels = extract_unique_labels(results)

    requested_labels = [lbl.strip() for lbl in args.labels.split(",") if lbl.strip()]
    selected_labels = requested_labels or ([available_labels[0]] if available_labels else [])

    if args.overlay is not None:
        overlay_img = create_segmentation_map(image, results)
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        overlay_img.save(args.overlay)

    mask = merge_masks(
        results,
        selected_labels,
        image_size=(image.height, image.width),
        invert=bool(args.invert),
    )

    output_path: Path = args.output
    if args.transparent:
        export_transparent_png(image, mask, output_path=output_path)
    else:
        config = FilterConfig(
            filter_type=cast(FilterPreset, args.filter_type),
            exposure=args.exposure,
            contrast=args.contrast,
            saturation=args.saturation,
            smooth_sigma=args.smooth,
            invert=False,  # Already applied by merge_masks above.
        )
        edited = apply_background_filter(image, mask, config)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        edited.save(output_path)

    print(
        f"Detected labels: {', '.join(available_labels) or 'none'} | "
        f"Selected: {', '.join(selected_labels) or 'none'} | "
        f"Saved: {output_path}"
    )
    return 0


def run_serve(
    args: argparse.Namespace,
    engine: SegmentationEngine | None = None,
) -> int:
    """Launch the Gradio web studio."""
    seg_engine = engine or SegmentationEngine(model_id=args.model, device=args.device)
    demo = create_demo(engine=seg_engine)

    launch_kwargs: dict[str, object] = {
        "server_name": args.host,
        "server_port": args.port,
        "share": args.share,
    }
    launch_params = inspect.signature(demo.launch).parameters
    if "ssr_mode" in launch_params:
        launch_kwargs["ssr_mode"] = False
    if "theme" in launch_params:
        import gradio as gr

        launch_kwargs["theme"] = gr.themes.Soft()
    if "allowed_paths" in launch_params:
        launch_kwargs["allowed_paths"] = [tempfile.gettempdir()]

    demo.launch(**launch_kwargs)
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    engine: SegmentationEngine | None = None,
) -> int:
    """CLI entrypoint for ``imgseg``."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="replace")

    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.command == "serve":
        return run_serve(args, engine=engine)
    if args.command == "process":
        return run_process(args, engine=engine)

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
