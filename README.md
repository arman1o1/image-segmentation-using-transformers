# Image Segmentation Using Transformers

[![CI](https://github.com/arman1o1/image-segmentation-using-transformers/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/image-segmentation-using-transformers/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![Hugging Face Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow)
![Gradio](https://img.shields.io/badge/Gradio-UI-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

An interactive **panoptic image segmentation studio and headless CLI** built with Hugging Face Transformers (`facebook/mask2former-swin-tiny-coco-panoptic`), Pillow, NumPy, and Gradio. Click objects directly in your browser – or script them from the command line – to isolate subjects, apply background filters, and export transparent PNG cutouts.

![Demo Interface](demo.png)

## Features

- **Panoptic Object Segmentation:** Automatically detects and masks multiple object categories using Mask2Former with lazy, thread-safe model initialization.
- **Click-to-Select Studio:** Click directly on detected objects in the Gradio UI to toggle categories with immediate re-rendering and a deterministic color-coded segmentation map.
- **Background Filters & Artistic Controls:** Apply `None`, `Grayscale`, `Portrait Blur`, `Deep Darken`, or custom exposure, contrast, saturation, and Gaussian edge smoothing to unselected regions – or invert the selection.
- **Transparent PNG Cutouts:** Export isolated subjects as RGBA PNGs using safe per-export temporary files (UI) or explicit output paths (CLI).
- **Headless CLI (`imgseg`):** Run batch/scriptable segmentation, background styling, overlay generation, and transparent cutouts without launching a browser.
- **Accelerator Auto-Detection:** Automatically selects `cuda:0`, Apple Silicon `mps`, or `cpu`, with an explicit `--device` override.

## Installation

Requires **Python 3.10+**.

```bash
git clone https://github.com/arman1o1/image-segmentation-using-transformers.git
cd image-segmentation-using-transformers

# With uv (recommended)
uv venv
uv pip install -e ".[dev]"

# Or with pip
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Usage

### 1. Interactive Gradio Studio

Launch the web UI via the installed CLI or the backwards-compatible root script:

```bash
imgseg serve
# or
python app.py
```

Open `http://127.0.0.1:7860` in your browser. Customize host, port, model, or device with flags:

```bash
imgseg serve --host 0.0.0.0 --port 7860 --device auto
```

### 2. Headless CLI (`imgseg process`)

Apply a background filter to unselected regions:

```bash
imgseg process assets/example.jpg \
  --output out/styled.png \
  --labels person \
  --filter "Portrait Blur" \
  --smooth 6 \
  --overlay out/map.png
```

Export an isolated subject with a transparent background:

```bash
imgseg process assets/example.jpg \
  --output out/subject.png \
  --labels person \
  --transparent
```

## Project Structure

```text
├── app.py                              # Backwards-compatible launcher (`python app.py`)
├── pyproject.toml                      # Packaging, dependencies, ruff/mypy/pytest config
├── assets/example.jpg                  # Bundled example image
├── src/image_segmentation/
│   ├── engine.py                       # Lazy, thread-safe HF pipeline & CUDA/MPS/CPU device resolver
│   ├── masks.py                        # Mask normalization, union/invert, deterministic overlay & hit-testing
│   ├── filters.py                      # Pillow + NumPy background filters & transparent PNG export
│   ├── types.py                        # Typed segment records and validated FilterConfig
│   ├── ui.py                           # Gradio Blocks UI & testable StudioController
│   └── cli.py                          # `imgseg serve` and `imgseg process` CLI
└── tests/                              # Offline CPU-runnable pytest suite
```

## Development & Verification

Core image/mask/filter logic, CLI flows, and UI controllers are decoupled from live model downloads so linting, type-checking, and tests run cleanly on CPU:

```bash
ruff check src tests app.py
ruff format --check src tests app.py
mypy src tests app.py
pytest -v
```

## Notes

- The first inference run downloads `facebook/mask2former-swin-tiny-coco-panoptic` weights from Hugging Face Hub.
- If `assets/example.jpg` is absent, the Gradio studio falls back to a public sample image URL.

## License

Released under the [MIT License](LICENSE).
