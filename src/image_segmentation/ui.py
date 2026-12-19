"""Gradio Blocks UI and testable controller for Image Segmentation Studio."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import gradio as gr

from image_segmentation.engine import SegmentationEngine
from image_segmentation.filters import apply_background_filter, export_transparent_png
from image_segmentation.masks import (
    create_segmentation_map,
    extract_unique_labels,
    generate_smart_label,
    merge_masks,
    toggle_labels_at_point,
)
from image_segmentation.types import (
    FILTER_PRESETS,
    FilterConfig,
    FilterPreset,
    SegmentItem,
)

logger = logging.getLogger(__name__)

FALLBACK_EXAMPLE_URL = (
    "https://raw.githubusercontent.com/gradio-app/gradio/main/test/test_files/bus.png"
)


def default_example_image_path() -> Path:
    """Return the default repository-relative example image path."""
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / "assets" / "example.jpg"
    try:
        if candidate.exists():
            return candidate
    except OSError:
        pass
    return Path("assets") / "example.jpg"


class StudioController:
    """Stateless UI event logic decoupled from Gradio for clean unit testing."""

    def __init__(self, engine: SegmentationEngine | None = None) -> None:
        self.engine = engine or SegmentationEngine()

    def process_upload(
        self,
        image: Image.Image | None,
    ) -> tuple[
        list[str], list[str], list[SegmentItem] | None, Image.Image | None, Image.Image | None, str
    ]:
        """Segment an uploaded image and return UI state values.

        Returns:
            ``(all_labels, default_selected, results, original_img, overlay_img, status_text)``
        """
        if image is None:
            return [], [], None, None, None, "**Interactive Canvas**"

        results = self.engine.segment(image)
        labels = extract_unique_labels(results)
        overlay = create_segmentation_map(image, results)
        default_selected = [labels[0]] if labels else []
        status = f"**{generate_smart_label(default_selected)}**"
        logger.info("Detected %d unique object categories.", len(labels))
        return labels, default_selected, results, image, overlay, status

    def handle_click(
        self,
        x: int,
        y: int,
        current_labels: Sequence[str] | None,
        results: Sequence[SegmentItem] | None,
        image_size: tuple[int, int] | None = None,
    ) -> list[str]:
        """Toggle unique labels covering clicked pixel ``(x, y)``."""
        active = list(current_labels or [])
        if not results:
            return active
        return toggle_labels_at_point(active, results, x=x, y=y, image_size=image_size)

    def render_edit(
        self,
        labels: Sequence[str] | None,
        filter_type: FilterPreset,
        exposure: float,
        contrast: float,
        saturation: float,
        smooth_sigma: float,
        invert: bool,
        results: Sequence[SegmentItem] | None,
        image: Image.Image | None,
    ) -> tuple[Image.Image | None, str, np.ndarray | None]:
        """Merge selected masks and apply configured background filters."""
        if image is None or not results:
            return None, "**Interactive Canvas**", None

        selected = list(labels or [])
        mask = merge_masks(
            results,
            selected,
            image_size=(image.height, image.width),
            invert=invert,
        )
        config = FilterConfig(
            filter_type=filter_type,
            exposure=exposure,
            contrast=contrast,
            saturation=saturation,
            smooth_sigma=smooth_sigma,
            invert=False,  # Already applied by merge_masks so last_mask matches export_png.
        )
        edited = apply_background_filter(image, mask, config)
        return edited, f"**{generate_smart_label(selected)}**", mask

    def export_png(
        self,
        image: Image.Image | None,
        mask: np.ndarray | None,
    ) -> str | None:
        """Export the isolated subject to a unique temporary transparent PNG."""
        if image is None or mask is None:
            return None
        return str(export_transparent_png(image, mask))


def create_demo(
    engine: SegmentationEngine | None = None,
    example_image_path: Path | None = None,
) -> Any:
    """Build and return the Gradio Blocks application."""
    import gradio as gr

    controller = StudioController(engine=engine)
    example_path = example_image_path or default_example_image_path()

    blocks_kwargs: dict[str, Any] = {"title": "Image Segmentation Studio"}
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    launch_params = inspect.signature(gr.Blocks.launch).parameters
    if "theme" in blocks_params and "theme" not in launch_params:
        blocks_kwargs["theme"] = gr.themes.Soft()

    def _on_upload(img: Image.Image | None) -> list[Any]:
        try:
            labels, default_selected, results, orig, overlay, status = controller.process_upload(
                img
            )
        except Exception as exc:
            logger.exception("Segmentation failed")
            raise gr.Error(f"Failed to segment image: {exc}") from exc
        return [
            gr.update(choices=labels, value=default_selected),
            results,
            orig,
            overlay,
            None,
            status,
        ]

    def _on_click(
        evt: gr.SelectData,
        current_labels: list[str] | None,
        results: list[SegmentItem] | None,
        image: Image.Image | None,
    ) -> list[str]:
        index = getattr(evt, "index", None)
        if not isinstance(index, (list, tuple)) or len(index) < 2:
            return list(current_labels or [])
        x, y = int(index[0]), int(index[1])
        image_size = (image.height, image.width) if image is not None else None
        return controller.handle_click(x, y, current_labels, results, image_size=image_size)

    # Gradio inspects runtime type hints for EventData injection; with postponed
    # annotations + lazy `import gradio as gr`, resolve `evt` to the real class.
    _on_click.__annotations__ = {**_on_click.__annotations__, "evt": gr.SelectData}

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown("# Image Segmentation Studio")
        gr.Markdown(
            "Upload an image, click directly on objects to select or deselect them, "
            "apply background filters, or export a transparent PNG cutout."
        )

        seg_results = gr.State()
        original_img = gr.State()
        last_mask = gr.State()

        with gr.Row():
            with gr.Column(scale=3), gr.Tabs():
                with gr.TabItem("Workspace"):
                    input_img = gr.Image(
                        type="pil",
                        label="Select Objects by Clicking",
                        sources=["upload", "clipboard"],
                    )
                with gr.TabItem("AI Map"):
                    overlay_img = gr.Image(label="Detection Categories", interactive=False)

            with gr.Column(scale=2):
                gr.Markdown("### Isolated Objects")
                label_dropdown = gr.Dropdown(
                    choices=[],
                    multiselect=True,
                    label="Categories",
                    info="Select objects to protect/highlight",
                )
                invert_chk = gr.Checkbox(
                    label="Invert Selection",
                    value=False,
                    info="Apply effects to the selected subject instead of the background",
                )

                gr.Markdown("### Filters & Effects")
                filter_selector = gr.Dropdown(
                    list(FILTER_PRESETS),
                    label="Quick Presets",
                    value="Grayscale",
                )

                with gr.Accordion("Artistic Controls", open=False):
                    exposure = gr.Slider(0.0, 2.0, value=1.0, step=0.1, label="Exposure")
                    contrast = gr.Slider(0.0, 2.0, value=1.0, step=0.1, label="Contrast")
                    saturation = gr.Slider(0.0, 3.0, value=1.0, step=0.1, label="Saturation")
                    smooth = gr.Slider(0, 30, value=5, step=1, label="Edge Smoothing")

                apply_btn = gr.Button("Render Result", variant="primary")

            with gr.Column(scale=3):
                gr.Markdown("### Result")
                studio_label = gr.Markdown("**Interactive Canvas**")
                result_img = gr.Image(label="Output", type="pil", interactive=False)
                transfer_btn = gr.Button("Export Transparent Subject")
                trans_output = gr.File(label="Ready for Download")

        controls = [
            label_dropdown,
            filter_selector,
            exposure,
            contrast,
            saturation,
            smooth,
            invert_chk,
        ]

        input_img.change(
            _on_upload,
            inputs=[input_img],
            outputs=[
                label_dropdown,
                seg_results,
                original_img,
                overlay_img,
                result_img,
                studio_label,
            ],
        ).then(
            controller.render_edit,
            inputs=[*controls, seg_results, original_img],
            outputs=[result_img, studio_label, last_mask],
        )

        input_img.select(
            _on_click,
            inputs=[label_dropdown, seg_results, original_img],
            outputs=[label_dropdown],
        ).then(
            controller.render_edit,
            inputs=[*controls, seg_results, original_img],
            outputs=[result_img, studio_label, last_mask],
        )

        apply_btn.click(
            controller.render_edit,
            inputs=[*controls, seg_results, original_img],
            outputs=[result_img, studio_label, last_mask],
        )

        transfer_btn.click(
            controller.export_png,
            inputs=[original_img, last_mask],
            outputs=[trans_output],
        )

        try:
            example_exists = example_path.exists()
        except OSError:
            example_exists = False
        example_source = str(example_path) if example_exists else FALLBACK_EXAMPLE_URL
        gr.Examples(
            examples=[[example_source]],
            inputs=[input_img],
            label="Try an Example Image",
        )

    return demo
