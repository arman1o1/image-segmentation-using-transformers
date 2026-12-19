"""Tests for the imgseg CLI and StudioController UI handlers."""

from __future__ import annotations

import sys
import types
import typing
from pathlib import Path
from typing import Any

import app
import numpy as np
import pytest
from PIL import Image

from image_segmentation.cli import build_parser
from image_segmentation.cli import main as cli_main
from image_segmentation.engine import SegmentationEngine
from image_segmentation.types import SegmentItem
from image_segmentation.ui import StudioController, create_demo


def _make_fake_engine() -> SegmentationEngine:
    def fake_pipeline(image: Image.Image) -> list[SegmentItem]:
        h, w = image.height, image.width
        left = np.zeros((h, w), dtype=np.uint8)
        left[:, : w // 2] = 255
        right = np.zeros((h, w), dtype=np.uint8)
        right[:, w // 2 :] = 255
        return [
            {"label": "person", "score": 0.98, "mask": Image.fromarray(left, mode="L")},
            {"label": "background", "score": 0.95, "mask": Image.fromarray(right, mode="L")},
        ]

    return SegmentationEngine(pipeline_fn=fake_pipeline, device="cpu")


def test_studio_controller_full_workflow() -> None:
    controller = StudioController(engine=_make_fake_engine())
    img = Image.new("RGB", (32, 20), color=(200, 60, 60))

    labels, selected, results, orig, overlay, status = controller.process_upload(img)
    assert labels == ["background", "person"]
    assert selected == ["background"]
    assert results is not None
    assert orig is img
    assert overlay is not None and overlay.size == (32, 20)
    assert "background" in status

    # Click on left half ("person") to add "person"
    updated = controller.handle_click(x=4, y=10, current_labels=selected, results=results)
    assert updated == ["background", "person"]

    edited, render_status, mask = controller.render_edit(
        labels=updated,
        filter_type="Grayscale",
        exposure=1.0,
        contrast=1.0,
        saturation=1.0,
        smooth_sigma=2.0,
        invert=False,
        results=results,
        image=orig,
    )
    assert edited is not None and edited.size == (32, 20)
    assert mask is not None and mask.shape == (20, 32)
    assert "background, person" in render_status

    exported_path = controller.export_png(orig, mask)
    assert exported_path is not None
    exported = Path(exported_path)
    try:
        assert exported.exists()
    finally:
        exported.unlink(missing_ok=True)


def test_cli_process_filtered_and_transparent(tmp_path: Path) -> None:
    src = tmp_path / "input.png"
    out_filtered = tmp_path / "filtered.png"
    out_transparent = tmp_path / "cutout.png"
    out_overlay = tmp_path / "overlay.png"
    Image.new("RGB", (40, 24), color=(180, 90, 40)).save(src)

    engine = _make_fake_engine()

    rc1 = cli_main(
        [
            "process",
            str(src),
            "--output",
            str(out_filtered),
            "--labels",
            "person",
            "--filter",
            "Deep Darken",
            "--overlay",
            str(out_overlay),
        ],
        engine=engine,
    )
    assert rc1 == 0
    assert out_filtered.exists()
    assert out_overlay.exists()

    rc2 = cli_main(
        [
            "process",
            str(src),
            "--output",
            str(out_transparent),
            "--labels",
            "person",
            "--transparent",
        ],
        engine=engine,
    )
    assert rc2 == 0
    with Image.open(out_transparent) as cutout:
        assert cutout.mode == "RGBA"
        assert cutout.size == (40, 24)


def test_cli_process_missing_input_returns_nonzero(tmp_path: Path) -> None:
    rc = cli_main(
        [
            "process",
            str(tmp_path / "does_not_exist.png"),
            "--output",
            str(tmp_path / "out.png"),
        ],
        engine=_make_fake_engine(),
    )
    assert rc == 1


def test_root_app_module_imports_without_loading_model() -> None:
    """Importing root app.py must stay fast and expose legacy helpers."""
    assert callable(app.create_demo)
    assert callable(app.apply_pro_filters)
    assert callable(app.extract_transparent)
    assert callable(app.create_segmentation_map)
    assert app.generate_smart_label(["dog"]) == "Studio Focus: dog"


def test_cli_verbose_accepted_before_and_after_subcommand() -> None:
    parser = build_parser()
    assert parser.parse_args(["--verbose", "serve"]).verbose is True
    assert parser.parse_args(["serve", "--verbose"]).verbose is True
    assert parser.parse_args(["process", "in.png", "-o", "out.png", "--verbose"]).verbose is True
    assert parser.parse_args(["serve"]).verbose is False


def test_cli_process_invert_does_not_double_invert(tmp_path: Path) -> None:
    src = tmp_path / "input.png"
    out = tmp_path / "inverted.png"
    Image.new("RGB", (40, 24), color=(220, 40, 40)).save(src)

    rc = cli_main(
        [
            "process",
            str(src),
            "--output",
            str(out),
            "--labels",
            "person",
            "--filter",
            "Deep Darken",
            "--smooth",
            "0",
            "--invert",
        ],
        engine=_make_fake_engine(),
    )
    assert rc == 0
    with Image.open(out) as result:
        arr = np.asarray(result)
    # "person" is the left half; with --invert, left half is darkened and right half is intact.
    assert int(arr[12, 5, 0]) < 50
    assert int(arr[12, 30, 0]) == 220


def test_cli_process_rejects_directory_and_corrupt_image(tmp_path: Path) -> None:
    bad_file = tmp_path / "not_an_image.png"
    bad_file.write_bytes(b"not valid image bytes")
    engine = _make_fake_engine()

    rc_dir = cli_main(
        ["process", str(tmp_path), "--output", str(tmp_path / "out.png")],
        engine=engine,
    )
    rc_bad = cli_main(
        ["process", str(bad_file), "--output", str(tmp_path / "out.png")],
        engine=engine,
    )
    assert rc_dir == 1
    assert rc_bad == 1


def test_create_demo_exposes_select_data_annotation_for_click_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test: Gradio injects SelectData only when runtime type hints resolve."""
    select_calls: list[tuple[Any, list[Any]]] = []

    class FakeSelectData:
        pass

    class FakeChain:
        def then(self, *args: Any, **kwargs: Any) -> FakeChain:
            return self

    class FakeComponent:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def change(self, *args: Any, **kwargs: Any) -> FakeChain:
            return FakeChain()

        def select(self, fn: Any, inputs: list[Any] | None = None, **kwargs: Any) -> FakeChain:
            select_calls.append((fn, list(inputs or [])))
            return FakeChain()

        def click(self, *args: Any, **kwargs: Any) -> FakeChain:
            return FakeChain()

    class FakeContext:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> FakeContext:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    class FakeBlocks(FakeContext):
        def __init__(self, title: str = "", **kwargs: Any) -> None:
            self.title = title

        def launch(self, server_name: str = "", server_port: int = 0, theme: Any = None) -> None:
            return None

    fake_gradio = types.ModuleType("gradio")
    fake_gradio.Blocks = FakeBlocks  # type: ignore[attr-defined]
    fake_gradio.SelectData = FakeSelectData  # type: ignore[attr-defined]
    fake_gradio.Error = RuntimeError  # type: ignore[attr-defined]
    fake_gradio.themes = types.SimpleNamespace(Soft=lambda: "soft")  # type: ignore[attr-defined]
    fake_gradio.update = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    for name in (
        "Accordion",
        "Button",
        "Checkbox",
        "Column",
        "Dropdown",
        "Examples",
        "File",
        "Image",
        "Markdown",
        "Row",
        "Slider",
        "State",
        "TabItem",
        "Tabs",
    ):
        setattr(
            fake_gradio,
            name,
            FakeContext
            if name in {"Accordion", "Column", "Row", "TabItem", "Tabs"}
            else FakeComponent,
        )

    monkeypatch.setitem(sys.modules, "gradio", fake_gradio)
    create_demo(engine=_make_fake_engine())

    assert len(select_calls) == 1
    on_click, inputs = select_calls[0]
    hints = typing.get_type_hints(on_click)
    assert hints["evt"] is FakeSelectData
    assert len(inputs) == 3
