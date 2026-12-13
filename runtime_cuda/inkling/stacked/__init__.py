"""Conditional streaming for stacked Inkling on CUDA."""

from .presets import DEFAULT_STACKED_PRESET, STACKED_PRESET_NAMES, resolve_stacked_preset

__all__ = [
    "Inkling2StackedCUDA", "stream_stacked_cuda", "resolve_stacked_preset",
    "DEFAULT_STACKED_PRESET", "STACKED_PRESET_NAMES",
]


def __getattr__(name):
    # MLX and metadata-only callers must be able to import presets without PyTorch.
    if name in ("Inkling2StackedCUDA", "stream_stacked_cuda"):
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
