"""Lazy, thread-safe Hugging Face image segmentation engine with MPS/CUDA/CPU support."""

from __future__ import annotations

import logging
import threading
from typing import Any, Protocol

from PIL import Image

from image_segmentation.types import DEFAULT_MODEL_ID, SegmentItem

logger = logging.getLogger(__name__)


class SegmentationPipeline(Protocol):
    """Callable protocol matching a Hugging Face image-segmentation pipeline."""

    def __call__(self, image: Image.Image) -> list[SegmentItem]: ...


def resolve_device(requested: str = "auto") -> str:
    """Resolve execution device (``cuda:0``, ``mps``, or ``cpu``).

    Args:
        requested: Explicit device string (e.g. ``"cpu"``, ``"mps"``, ``"cuda:0"``)
            or ``"auto"`` to pick the best available accelerator.
    """
    normalized = requested.strip().lower()
    if normalized != "auto":
        return normalized

    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda:0"
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


class SegmentationEngine:
    """Thread-safe, lazily initialized wrapper around a Transformers segmentation pipeline."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        pipeline_fn: SegmentationPipeline | None = None,
    ) -> None:
        self.model_id = model_id
        self.requested_device = device
        self._resolved_device: str | None = None
        self._pipeline: SegmentationPipeline | None = pipeline_fn
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Return True when the underlying pipeline has been initialized."""
        return self._pipeline is not None

    @property
    def device(self) -> str:
        """Return the resolved execution device string."""
        with self._lock:
            if self._resolved_device is None:
                self._resolved_device = resolve_device(self.requested_device)
            return self._resolved_device

    def load(self) -> SegmentationPipeline:
        """Load the Hugging Face segmentation pipeline once in a thread-safe manner."""
        if self._pipeline is not None:
            return self._pipeline

        with self._lock:
            if self._pipeline is not None:
                return self._pipeline

            target_device = self._resolved_device
            if target_device is None:
                target_device = resolve_device(self.requested_device)
                self._resolved_device = target_device
            logger.info("Loading model %r on device %r...", self.model_id, target_device)
            try:
                from transformers import pipeline as hf_pipeline

                pipe_device: Any = target_device
                if target_device == "cpu":
                    pipe_device = -1
                elif target_device == "cuda:0":
                    pipe_device = 0

                self._pipeline = hf_pipeline(
                    "image-segmentation",
                    model=self.model_id,
                    device=pipe_device,
                )
            except Exception as exc:
                logger.exception("Failed to load segmentation model %r", self.model_id)
                raise RuntimeError(
                    f"Failed to load model {self.model_id!r} on {target_device!r}: {exc}"
                ) from exc

            logger.info("Segmentation model %r loaded successfully.", self.model_id)
            return self._pipeline

    def segment(self, image: Image.Image) -> list[SegmentItem]:
        """Run panoptic/semantic segmentation on ``image`` and return segment dicts."""
        if image is None:
            raise ValueError("image must not be None.")
        pipe = self.load()
        with self._infer_lock:
            raw_results = pipe(image.convert("RGB"))
        return list(raw_results)
