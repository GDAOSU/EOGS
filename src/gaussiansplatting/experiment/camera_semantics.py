#
# Active camera semantics for EOGS experiments.
#

from __future__ import annotations

from typing import Optional

from .config import CameraSemanticMode, CameraSemanticsConfig, ExperimentConfig, ShadowSemantics

_ACTIVE_CAMERA_SEMANTICS: Optional[CameraSemanticsConfig] = None


def set_active_camera_semantics(config: CameraSemanticsConfig) -> None:
    global _ACTIVE_CAMERA_SEMANTICS
    _ACTIVE_CAMERA_SEMANTICS = config


def get_active_camera_semantics() -> CameraSemanticsConfig:
    if _ACTIVE_CAMERA_SEMANTICS is not None:
        return _ACTIVE_CAMERA_SEMANTICS
    return ExperimentConfig.from_env().camera


def active_shadow_semantics() -> ShadowSemantics:
    return get_active_camera_semantics().shadow


def active_camera_swaps() -> set[str]:
    config = get_active_camera_semantics()
    swaps = {swap.strip().lower() for swap in config.swaps if swap.strip()}

    if config.mode == CameraSemanticMode.CHART:
        swaps.update({"sun", "random"})
    elif config.mode == CameraSemanticMode.REPROJECTION:
        swaps.update({"main_reproj_dst"})
    elif config.mode == CameraSemanticMode.INVERT_Z:
        swaps.update({"main_reproj_dst", "sun", "random"})

    return swaps


def has_camera_swap(*names: str) -> bool:
    swaps = active_camera_swaps()
    return any(name in swaps for name in names)
