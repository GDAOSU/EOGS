"""Typed experiment controls for the EOGS research harness."""

from .config import (
    CameraSemanticMode,
    CameraSemanticsConfig,
    DiagnosticsConfig,
    ExperimentConfig,
    LossScheduleConfig,
    LossTermConfig,
    PruningConfig,
    RenderBackend,
    RenderConfig,
    ShadowSemantics,
)
from .camera_semantics import (
    active_camera_swaps,
    active_shadow_semantics,
    get_active_camera_semantics,
    has_camera_swap,
    set_active_camera_semantics,
)

__all__ = [
    "CameraSemanticMode",
    "CameraSemanticsConfig",
    "DiagnosticsConfig",
    "ExperimentConfig",
    "LossScheduleConfig",
    "LossTermConfig",
    "PruningConfig",
    "RenderBackend",
    "RenderConfig",
    "ShadowSemantics",
    "active_camera_swaps",
    "active_shadow_semantics",
    "get_active_camera_semantics",
    "has_camera_swap",
    "set_active_camera_semantics",
]
